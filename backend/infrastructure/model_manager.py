"""Model lifecycle / residency (V2 spec §27).

Thin coordinator over the ASR registry that keeps a bounded set of engines resident and
evicts the least-recently-used when loading another would exceed the VRAM budget. Avoids
reloading a model per call AND avoids loading every model at once. Thread-safe. The actual
load/unload lives in the engines (registry); this decides WHAT stays resident.

Budget is advisory (we can't perfectly predict an engine's footprint); combined with the
gpu_scheduler's free-VRAM gate it keeps V2 from starving production.
"""
from __future__ import annotations

import logging
import os
import threading
import time

from ..engines.asr import registry

log = logging.getLogger(__name__)

MAX_RESIDENT = int(os.getenv("V2_MAX_RESIDENT_ENGINES", "2"))   # how many ASR engines stay loaded
# PINNED engines are NEVER evicted — Indic Core is the primary Malayalam workload, so with 3 ASR
# engines competing for 2 slots it was being LRU-evicted and reloaded repeatedly (Box: 5x in 43 min).
# Pinning keeps it resident; eviction only considers UNPINNED engines. Capacity is NOT increased
# (VRAM budget unchanged); the gpu_scheduler free-VRAM gate still guards actual admission. Configurable.
PINNED = {s.strip() for s in os.getenv("V2_PINNED_ENGINES", "indic_core").split(",") if s.strip()}
_lock = threading.RLock()
_last_used: dict[str, float] = {}
# Phase-1 instrumentation: model residency telemetry (loads/evicts/load-time). Lightweight, no content.
_stats = {"loads": 0, "evicts": 0, "load_seconds": 0.0}


def load_stats() -> dict:
    """Snapshot of ASR-engine load/eviction counters — telemetry-safe (no content)."""
    with _lock:
        return {**_stats, "resident": sorted(_last_used)}


def reset_load_stats() -> None:
    with _lock:
        _stats.update(loads=0, evicts=0, load_seconds=0.0)


def get_asr(name: str):
    """Return a loaded ASR engine, evicting the LRU UNPINNED engine first if we're at the resident
    cap. A pinned engine (Indic Core) is never evicted → no reload thrash. Returns None if the engine
    is unavailable (load failed / unregistered)."""
    with _lock:
        was_resident = name in _last_used
        if name not in _last_used and len(_last_used) >= MAX_RESIDENT:
            # candidates = resident engines that are evictable (not pinned, not the one we're loading)
            candidates = {n: t for n, t in _last_used.items() if n not in PINNED and n != name}
            if candidates:
                lru = min(candidates, key=candidates.get)
                log.info("model_manager: evicting LRU unpinned engine %s to make room for %s", lru, name)
                registry.evict(lru)
                _last_used.pop(lru, None)
                _stats["evicts"] += 1
            else:
                # everything resident is pinned → keep them; load above the soft cap rather than evict
                # a pinned primary engine (VRAM still gated by the scheduler).
                log.info("model_manager: resident cap reached but all resident engines are pinned; "
                         "loading %s above the soft cap (pinned=%s)", name, sorted(PINNED))
        _t0 = time.monotonic()
        eng = registry.get(name)
        if eng is not None:
            if not was_resident:                       # count only an actual (cold) load, not a cache hit
                _stats["loads"] += 1
                _stats["load_seconds"] += time.monotonic() - _t0
            _last_used[name] = time.time()
        return eng


def touch(name: str) -> None:
    with _lock:
        if name in _last_used:
            _last_used[name] = time.time()


def unload_all() -> None:
    with _lock:
        for n in list(_last_used):
            registry.evict(n)
        _last_used.clear()


def resident() -> list[str]:
    with _lock:
        return sorted(_last_used)


def release_cache() -> None:
    """Free the CUDA allocator's cached (unused) blocks back to the driver without evicting any model.
    Safe to call between stages (e.g. after the batch pre-pass) to hand memory back to admission/V1."""
    try:
        import gc

        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:                               # torch absent (CPU/tests) or no CUDA — no-op
        log.debug("release_cache no-op: %s", e)


def _engine_from_label(label: str) -> str | None:
    """The engine a gpu_slot is admitting, parsed from its label, so reclaim never evicts it. Labels look
    like 'asr:<name>' or 'asr:<name>:recovery' or 'indic_core:gen16' — strip the prefix AND any suffix
    (P0.18 #6: 'asr:whisper_turbo:recovery' must resolve to 'whisper_turbo', not 'whisper_turbo:recovery')."""
    if not label:
        return None
    if label.startswith("asr:"):
        return label[4:].split(":", 1)[0]
    if label.startswith("indic_core"):
        return "indic_core"
    return None


RECLAIM_LOCK_WAIT_S = float(os.getenv("V2_RECLAIM_LOCK_WAIT_S", "5"))


def reclaim_idle(label: str = "") -> float:
    """gpu_scheduler reclaim hook: evict idle, UNPINNED V2 engines (NEVER pinned Core, NEVER the engine
    we're admitting, NEVER production V1 — which isn't managed here) and release the allocator cache.
    Called while the caller HOLDS the gpu_scheduler lock, so no engine is mid-inference → every resident
    unpinned engine is genuinely idle. Returns MB freed (best-effort).

    Lock-ordering safety: the normal load path is get_asr (holds this _lock) → registry.get → load() →
    gpu_slot (wants the gpu lock), i.e. mm→gpu; this reclaim path is gpu_slot (holds gpu) → reclaim
    (wants mm), i.e. gpu→mm. To avoid an AB-BA deadlock we acquire _lock with a BOUNDED timeout here and
    simply skip reclaim (return 0 → admission refuses promptly) if it can't be taken in time."""
    from .gpu_scheduler import free_vram_mb
    protect = _engine_from_label(label)
    if not _lock.acquire(timeout=RECLAIM_LOCK_WAIT_S):
        log.warning("reclaim: model_manager lock busy >%.0fs — skipping reclaim (avoids lock inversion)",
                    RECLAIM_LOCK_WAIT_S)
        return 0.0
    try:
        before = free_vram_mb() or 0
        victims = [n for n in list(_last_used) if n not in PINNED and n != protect]
        for n in victims:
            log.info("reclaim: evicting idle unpinned engine %s (admitting %s)", n, protect or label)
            registry.evict(n)
            _last_used.pop(n, None)
            _stats["evicts"] += 1
        release_cache()
        after = free_vram_mb() or 0
    finally:
        _lock.release()
    return max(0.0, after - before)


# Wire reclaim into the GPU scheduler so admission can free idle engines before giving up (one-time).
from . import gpu_scheduler as _gpu_scheduler  # noqa: E402
_gpu_scheduler.register_reclaimer(reclaim_idle)
