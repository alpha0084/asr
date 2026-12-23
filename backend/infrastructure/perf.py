"""Per-stage performance capture (V2 spec §29).

A tiny stopwatch the V2 runner uses to record real measured per-stage milliseconds, peak
VRAM, and the real-time factor. No fabricated numbers — a stage not run stays null.
"""
from __future__ import annotations

import subprocess
import time


class Perf:
    def __init__(self):
        self._marks: dict[str, float] = {}
        self._t0 = time.time()
        self._last = self._t0
        self._peak_vram = None

    def mark(self, stage: str) -> None:
        now = time.time()
        self._marks[f"{stage}Ms"] = round((now - self._last) * 1000, 1)
        self._last = now
        self._sample_vram()

    def _sample_vram(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                  "--format=csv,noheader,nounits", "-i", "0"],
                                 capture_output=True, text=True).stdout.strip().splitlines()
            used = int(out[0]) if out else None
            if used is not None:
                self._peak_vram = used if self._peak_vram is None else max(self._peak_vram, used)
        except Exception:
            pass

    def finalize(self, audio_duration_s: float | None) -> dict:
        total_ms = round((time.time() - self._t0) * 1000, 1)
        rtf = None
        if audio_duration_s and audio_duration_s > 0:
            rtf = round((total_ms / 1000) / audio_duration_s, 3)
        return {**self._marks, "totalProcessingMs": total_ms,
                "peakGpuMemoryMb": self._peak_vram, "realTimeFactor": rtf}
