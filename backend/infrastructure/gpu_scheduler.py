"""GPU-aware admission control (V2 spec §28; P0 remediation).

The V2 engines share ONE GPU with production (no container memory isolation — spec §6),
so GPU-intensive stages (ASR, pyannote diarization on CUDA, SpeechBrain LID on CUDA, and
the dedicated-Ollama inference) are serialized through a single in-process lock and gated
on real free VRAM. This is BEST-EFFORT cooperative sharing — it CANNOT guarantee hard
isolation from the production GPU workload. Nighttime testing on verified-idle periods,
sequential execution, and the production watchdog remain mandatory.

P0 change: admission now FAILS CLOSED. If the free-VRAM check cannot be completed
(nvidia-smi missing) or the reserve can't be met within the timeout, admission is REJECTED
(raises GpuAdmissionError) instead of silently proceeding — unless V2_GPU_FAIL_OPEN=1 is
explicitly set (off by default). Rejections carry a reason for observability.
"""
from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import threading
import time

log = logging.getLogger(__name__)

GPU_RESERVE_MB = int(os.getenv("V2_GPU_RESERVE_MB", "2000"))   # keep this much free for prod
MAX_WAIT_S = float(os.getenv("V2_GPU_MAX_WAIT_S", "120"))
FAIL_OPEN = os.getenv("V2_GPU_FAIL_OPEN", "false").strip().lower() in {"1", "true", "yes", "on"}
# If a callable estimator raises, assume the worst (model not resident) so we never under-reserve.
ESTIMATOR_FALLBACK_MB = int(os.getenv("V2_GPU_ESTIMATOR_FALLBACK_MB", "5600"))
_POLL_S = 2.0
_lock = threading.RLock()

# Optional reclaim hook (model_manager registers it) invoked when admission is short on VRAM: it evicts
# idle, UNPINNED V2 engines + releases the allocator cache, then returns MB freed. Lets admission recover
# memory held by an idle model BEFORE giving up — and, since we hold the only GPU slot, lets us refuse
# PROMPTLY (no 120s wait) when reclaim can free nothing more (P0.14 Priority 2 / #4). Never evicts pinned
# (Core), active, or production V1 models.
_reclaimer = None

# Phase-1 instrumentation: per-label GPU-lock wait + hold telemetry (the central perf metric — the lock
# is held 83-95% of a call). Lightweight (monotonic-clock diffs), bounded by distinct labels (capped),
# no sensitive content. Read via lock_stats(); zero via reset_lock_stats().
_LOCK_STATS_CAP = 128
_lock_stats: dict[str, dict] = {}


def _stat_key(label: str) -> str:
    # collapse per-batch/per-recovery suffixes so the dict stays bounded (indic_core:gen16 → indic_core:gen)
    base = (label or "unlabeled").split(":")
    return base[0] if len(base) == 1 else f"{base[0]}:{base[1].rstrip('0123456789') or base[1]}"


def _record_lock(label: str, wait_ms: float, hold_ms: float, admitted: bool) -> None:
    k = _stat_key(label)
    s = _lock_stats.get(k)
    if s is None:
        if len(_lock_stats) >= _LOCK_STATS_CAP:
            return
        s = _lock_stats[k] = {"n": 0, "admitted": 0, "wait_ms_total": 0.0, "wait_ms_max": 0.0,
                              "hold_ms_total": 0.0, "hold_ms_max": 0.0}
    s["n"] += 1
    s["admitted"] += 1 if admitted else 0
    s["wait_ms_total"] += wait_ms
    s["wait_ms_max"] = max(s["wait_ms_max"], wait_ms)
    s["hold_ms_total"] += hold_ms
    s["hold_ms_max"] = max(s["hold_ms_max"], hold_ms)


def lock_stats() -> dict:
    """Snapshot of per-label GPU-lock wait/hold aggregates (ms). Admin/telemetry-safe (no content)."""
    return {k: dict(v) for k, v in _lock_stats.items()}


def reset_lock_stats() -> None:
    _lock_stats.clear()


def register_reclaimer(fn) -> None:
    """fn(label:str) -> freed_mb. Registered once by model_manager; keeps gpu_scheduler import-cycle free."""
    global _reclaimer
    _reclaimer = fn


def _safe_reclaim(label: str) -> float:
    if _reclaimer is None:
        return 0.0
    try:
        return float(_reclaimer(label) or 0.0)
    except Exception as e:
        log.warning("gpu_slot[%s]: reclaim hook failed (%s)", label, e)
        return 0.0


def _resolve_est(est_vram_mb):
    """Resolve an estimate to (mb, reason). `est_vram_mb` may be a number OR a callable that returns
    an int or an (int, reason) tuple (e.g. _env.ollama_incremental_est_mb). A callable is evaluated
    HERE — i.e. after the lock / on each poll — so a stale pre-lock estimate can't reject a call that
    is now admissible (the model became resident while it waited). Estimator errors are conservative."""
    if callable(est_vram_mb):
        try:
            v = est_vram_mb()
        except Exception as e:
            return ESTIMATOR_FALLBACK_MB, f"estimator_error:{type(e).__name__}"
        if isinstance(v, tuple):
            return int(v[0]), (str(v[1]) if len(v) > 1 else "")
        return int(v), ""
    return int(est_vram_mb), ""


class GpuAdmissionError(RuntimeError):
    """Raised when GPU admission is rejected (fail-closed). The caller records this against
    the stage/engine and degrades per policy — it must NOT bypass admission to run anyway."""


class GpuBusyError(GpuAdmissionError):
    """C3: admission was refused purely by CONTENTION — the serialization lock couldn't be acquired in
    time, NOT a genuine VRAM shortfall. Subclasses GpuAdmissionError so every existing `except
    GpuAdmissionError` still catches it; callers that want to treat 'busy' differently (bounded
    contention requeue, separate from the OOM retry budget) catch GpuBusyError first."""


# --- free-VRAM query: in-process NVML (init once) with a nvidia-smi subprocess fallback. The old
# per-chunk subprocess cost ~240ms INSIDE the GPU lock (2x the ~120ms inference) → the pipeline was
# lock/subprocess-bound at 15-17% GPU util. NVML (nvmlDeviceGetMemoryInfo) is sub-millisecond and
# keeps the lock short, while preserving a REAL memory read (never a stale cache) and fail-closed.
_GPU_INDEX = int(os.getenv("V2_GPU_INDEX", "0"))
_nvml = {"tried": False, "ok": False, "lib": None, "handle": None}
_nvml_lock = threading.Lock()
_last_query_ms: float | None = None      # measured separately from lock-wait + inference (observability)


def _init_nvml() -> bool:
    with _nvml_lock:
        if _nvml["tried"]:
            return _nvml["ok"]
        _nvml["tried"] = True
        try:
            import pynvml                               # nvidia-ml-py; in-process, no subprocess
            pynvml.nvmlInit()
            _nvml["lib"] = pynvml
            _nvml["handle"] = pynvml.nvmlDeviceGetHandleByIndex(_GPU_INDEX)
            _nvml["ok"] = True
            log.info("gpu_scheduler: NVML initialised (in-process VRAM queries, device %d)", _GPU_INDEX)
        except Exception as e:                          # not installed / no driver → fall back
            log.warning("gpu_scheduler: NVML unavailable (%s) — using nvidia-smi fallback", e)
            _nvml["ok"] = False
        return _nvml["ok"]


def _free_vram_nvml() -> int | None:
    if not _init_nvml():
        return None
    try:
        mi = _nvml["lib"].nvmlDeviceGetMemoryInfo(_nvml["handle"])
        return int(mi.free) // (1024 * 1024)
    except Exception:
        return None


def _free_vram_nvidia_smi() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits", "-i", str(_GPU_INDEX)],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except Exception:
        return None


def free_vram_mb() -> int | None:
    """Real free VRAM (MiB) via NVML (fast, in-process), falling back to nvidia-smi. Returns None only
    when BOTH are unavailable → gpu_slot then fails CLOSED. Records the query latency separately."""
    global _last_query_ms
    t0 = time.monotonic()
    v = _free_vram_nvml()
    if v is None:
        v = _free_vram_nvidia_smi()
    _last_query_ms = round((time.monotonic() - t0) * 1000, 2)
    return v


def last_query_latency_ms() -> float | None:
    """Latency of the most recent free_vram_mb() call — so memory-query time is measurable apart from
    lock-wait and inference."""
    return _last_query_ms


@contextlib.contextmanager
def gpu_slot(est_vram_mb=0, label: str = "", fail_open: bool | None = None):
    """Serialize GPU work and gate on free VRAM. FAILS CLOSED by default: raises GpuAdmissionError if
    VRAM can't be verified or the reserve can't be met in time.

    `est_vram_mb` may be a number OR a CALLABLE estimator (int or (int, reason)). A callable is
    evaluated AFTER the lock is held and RE-EVALUATED on every admission poll, so an estimate can't go
    stale while a call waits for the lock (e.g. the model becomes resident meanwhile → the next poll
    sees the smaller estimate and admits). Numeric estimates behave exactly as before. est 0 → lock
    only (no VRAM precondition). The 2000 MiB reserve, 120s deadline and fail-closed behavior are
    unchanged; an estimator timeout/failure is conservative and never extends the deadline."""
    fo = FAIL_OPEN if fail_open is None else fail_open
    _wait0 = time.monotonic()
    if not _lock.acquire(timeout=MAX_WAIT_S):
        # C3: pure CONTENTION (couldn't get the serialization lock in time) — a distinct GpuBusyError, so
        # the caller requeues under a bounded contention policy WITHOUT spending the OOM retry budget.
        _record_lock(label, (time.monotonic() - _wait0) * 1000.0, 0.0, admitted=False)
        raise GpuBusyError(f"gpu_slot[{label}]: lock wait exceeded {MAX_WAIT_S}s (busy, not OOM)")
    _wait_ms = (time.monotonic() - _wait0) * 1000.0
    _hold0 = time.monotonic()
    try:
        est, reason = _resolve_est(est_vram_mb)       # resolved AFTER acquiring the lock
        if est:
            deadline = time.time() + MAX_WAIT_S        # fixed deadline — estimator cost can't extend it
            tried_reclaim = False
            while True:
                need = est + GPU_RESERVE_MB
                free = free_vram_mb()
                if free is None:
                    if fo:
                        log.warning("gpu_slot[%s]: nvidia-smi unavailable — proceeding (FAIL_OPEN)", label)
                        break
                    raise GpuAdmissionError(
                        f"gpu_slot[{label}]: cannot verify VRAM (nvidia-smi unavailable) — rejected")
                if free >= need:
                    break
                # Short on VRAM: FIRST try to reclaim idle, unpinned V2 engines + the allocator cache
                # (the stall was admission waiting for memory that only frees once the idle model is
                # evicted). Try reclaim exactly once, then recheck IN PLACE.
                if _reclaimer is not None and not tried_reclaim:
                    tried_reclaim = True
                    freed = _safe_reclaim(label)
                    est, reason = _resolve_est(est_vram_mb)   # refresh (model may now be the only resident)
                    need = est + GPU_RESERVE_MB
                    free = free_vram_mb()
                    if free is not None and free >= need:
                        log.info("gpu_slot[%s]: reclaimed ~%dMB — admitting", label, int(freed))
                        break
                    # Reclaim ran but we're STILL short — whether it freed nothing OR freed some but not
                    # enough (PARTIAL). We hold the ONLY GPU slot, so no other V2 work will release more,
                    # and the remainder is structural (pinned Core / external V1). Refuse PROMPTLY rather
                    # than block the worker for the full deadline (Box review of 0a0ec7d; Priority 2 #5).
                    if fo:
                        log.warning("gpu_slot[%s]: low VRAM (free=%s need=%s) reclaim freed ~%dMB but still "
                                    "insufficient — proceeding (FAIL_OPEN)", label, free, need, int(freed))
                        break
                    raise GpuAdmissionError(
                        f"gpu_slot[{label}]: insufficient VRAM (free={free}MB need={need}MB est={est}MB "
                        f"reason={reason}); reclaim freed ~{int(freed)}MB, still short — rejected promptly "
                        f"(no further idle V2 memory to free; held by pinned/V1)")
                if time.time() > deadline:
                    if fo:
                        log.warning("gpu_slot[%s]: low VRAM (free=%s need=%s est=%s:%s) — proceeding "
                                    "(FAIL_OPEN)", label, free, need, est, reason)
                        break
                    raise GpuAdmissionError(
                        f"gpu_slot[{label}]: insufficient VRAM (free={free}MB need={need}MB "
                        f"est={est}MB reason={reason}) after {MAX_WAIT_S}s — rejected")
                time.sleep(_POLL_S)
                est, reason = _resolve_est(est_vram_mb)   # REFRESH: model may now be resident
        yield
    finally:
        _record_lock(label, _wait_ms, (time.monotonic() - _hold0) * 1000.0, admitted=True)
        _lock.release()
