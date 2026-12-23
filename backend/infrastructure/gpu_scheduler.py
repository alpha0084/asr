"""GPU-aware scheduling (V2 spec §28).

The V2 engines share ONE GPU with production (no container memory isolation — spec §6),
so inference is serialized through a single GPU lock and gated on real free VRAM. This
keeps Core/Whisper/pyannote/LID/translation from over-subscribing the card and starving
the live V1 pipeline. Transcription takes priority over non-critical work.

Pragmatic, not a full scheduler: a reentrant GPU lock + a free-VRAM precondition with a
bounded wait. Env-configurable; falls open (proceeds) if nvidia-smi is unavailable so a
non-GPU host still runs.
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
_POLL_S = 2.0
_lock = threading.RLock()


def free_vram_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except Exception:
        return None


@contextlib.contextmanager
def gpu_slot(est_vram_mb: int = 0, label: str = ""):
    """Serialize GPU work and wait (bounded) until est_vram_mb + reserve is free. The lock
    makes inference sequential (spec §6: load one engine, run, release). est_vram_mb=0 just
    takes the lock without a VRAM precondition."""
    acquired = _lock.acquire(timeout=MAX_WAIT_S)
    if not acquired:
        raise TimeoutError(f"gpu_slot: lock wait exceeded {MAX_WAIT_S}s ({label})")
    try:
        if est_vram_mb:
            deadline = time.time() + MAX_WAIT_S
            while True:
                free = free_vram_mb()
                if free is None or free >= est_vram_mb + GPU_RESERVE_MB:
                    break
                if time.time() > deadline:
                    log.warning("gpu_slot: proceeding despite low VRAM (free=%s need=%s+%s) %s",
                                free, est_vram_mb, GPU_RESERVE_MB, label)
                    break
                time.sleep(_POLL_S)
        yield
    finally:
        _lock.release()
