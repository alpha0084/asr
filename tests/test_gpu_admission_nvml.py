"""P0.8: in-process NVML VRAM query + fallback + fail-closed admission + latency measurement."""
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.infrastructure import gpu_scheduler as gs  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_free_vram_prefers_nvml_then_falls_back():
    with mock.patch.object(gs, "_free_vram_nvml", return_value=9000), \
         mock.patch.object(gs, "_free_vram_nvidia_smi", return_value=1234) as smi:
        ck(gs.free_vram_mb() == 9000, "NVML value used when available")
        ck(not smi.called, "nvidia-smi NOT called when NVML works (no subprocess in the hot path)")
    with mock.patch.object(gs, "_free_vram_nvml", return_value=None), \
         mock.patch.object(gs, "_free_vram_nvidia_smi", return_value=1234):
        ck(gs.free_vram_mb() == 1234, "falls back to nvidia-smi when NVML unavailable")
    ck(gs.last_query_latency_ms() is not None, "query latency measured separately")


def test_fail_closed_when_no_monitoring():
    # BOTH sources unavailable → free is None → admission REJECTS (fail-closed), never proceeds.
    with mock.patch.object(gs, "_free_vram_nvml", return_value=None), \
         mock.patch.object(gs, "_free_vram_nvidia_smi", return_value=None):
        raised = False
        try:
            with gs.gpu_slot(est_vram_mb=100, label="t"):
                pass
        except gs.GpuAdmissionError:
            raised = True
        ck(raised, "no VRAM monitoring → fail-closed rejection")


def test_insufficient_memory_rejects_and_sufficient_admits():
    saved = (gs.MAX_WAIT_S, gs._POLL_S)
    gs.MAX_WAIT_S, gs._POLL_S = 0.2, 0.01
    try:
        with mock.patch.object(gs, "free_vram_mb", return_value=2500):   # < 100+2000 reserve? no; < est?
            # est 1000 + reserve 2000 = 3000 > 2500 → reject
            raised = False
            try:
                with gs.gpu_slot(est_vram_mb=1000, label="t"):
                    pass
            except gs.GpuAdmissionError:
                raised = True
            ck(raised, "insufficient VRAM rejected")
        with mock.patch.object(gs, "free_vram_mb", return_value=9000):   # 1000+2000 <= 9000 → admit
            entered = False
            with gs.gpu_slot(est_vram_mb=1000, label="t"):
                entered = True
            ck(entered, "sufficient VRAM admits")
    finally:
        gs.MAX_WAIT_S, gs._POLL_S = saved


def test_failed_inference_releases_lock():
    # the body raising must still release the lock (finally) so the next acquirer proceeds.
    with mock.patch.object(gs, "free_vram_mb", return_value=9000):
        try:
            with gs.gpu_slot(est_vram_mb=100, label="t"):
                raise RuntimeError("inference blew up")
        except RuntimeError:
            pass
        entered = False
        with gs.gpu_slot(est_vram_mb=100, label="t"):
            entered = True
        ck(entered, "lock released after a failed inference → next slot admits")


if __name__ == "__main__":
    test_free_vram_prefers_nvml_then_falls_back()
    test_fail_closed_when_no_monitoring()
    test_insufficient_memory_rejects_and_sufficient_admits()
    test_failed_inference_releases_lock()
    print("gpu admission nvml tests OK")
