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
_POLL_S = 2.0
_lock = threading.RLock()


class GpuAdmissionError(RuntimeError):
    """Raised when GPU admission is rejected (fail-closed). The caller records this against
    the stage/engine and degrades per policy — it must NOT bypass admission to run anyway."""


def free_vram_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except Exception:
        return None


@contextlib.contextmanager
def gpu_slot(est_vram_mb: int = 0, label: str = "", fail_open: bool | None = None):
    """Serialize GPU work and gate on free VRAM. FAILS CLOSED by default: raises
    GpuAdmissionError if VRAM can't be verified or the reserve can't be met in time.
    est_vram_mb=0 only takes the lock (no VRAM precondition) — use a real estimate for any
    stage that loads/uses a GPU model. `fail_open` overrides the module default per call."""
    fo = FAIL_OPEN if fail_open is None else fail_open
    if not _lock.acquire(timeout=MAX_WAIT_S):
        raise GpuAdmissionError(f"gpu_slot[{label}]: lock wait exceeded {MAX_WAIT_S}s")
    try:
        if est_vram_mb:
            need = est_vram_mb + GPU_RESERVE_MB
            deadline = time.time() + MAX_WAIT_S
            while True:
                free = free_vram_mb()
                if free is None:
                    if fo:
                        log.warning("gpu_slot[%s]: nvidia-smi unavailable — proceeding (FAIL_OPEN)", label)
                        break
                    raise GpuAdmissionError(
                        f"gpu_slot[{label}]: cannot verify VRAM (nvidia-smi unavailable) — rejected")
                if free >= need:
                    break
                if time.time() > deadline:
                    if fo:
                        log.warning("gpu_slot[%s]: low VRAM (free=%s need=%s) — proceeding (FAIL_OPEN)",
                                    label, free, need)
                        break
                    raise GpuAdmissionError(
                        f"gpu_slot[{label}]: insufficient VRAM (free={free}MB need={need}MB) "
                        f"after {MAX_WAIT_S}s — rejected")
                time.sleep(_POLL_S)
        yield
    finally:
        _lock.release()
