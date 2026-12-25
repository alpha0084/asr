"""Regression tests for gpu_slot's callable estimator (post-lock, refreshed-each-poll).

Deterministic + offline: free VRAM is stubbed, the deadline/poll are shrunk. No GPU, no sleep waits.
"""
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.infrastructure import gpu_scheduler as gs  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


@contextmanager
def _env(free_mb, max_wait=0.3, poll=0.005):
    """Stub free VRAM + shrink timings for fast deterministic admission tests."""
    saved = (gs.free_vram_mb, gs.MAX_WAIT_S, gs._POLL_S)
    gs.free_vram_mb = (free_mb if callable(free_mb) else (lambda: free_mb))
    gs.MAX_WAIT_S, gs._POLL_S = max_wait, poll
    try:
        yield
    finally:
        gs.free_vram_mb, gs.MAX_WAIT_S, gs._POLL_S = saved


def _admits(est, free_mb) -> bool:
    """Run gpu_slot(est) against stubbed free VRAM; True if admitted, False if rejected."""
    with _env(free_mb):
        try:
            with gs.gpu_slot(est_vram_mb=est, label="t"):
                return True
        except gs.GpuAdmissionError:
            return False


def test_becomes_resident_while_waiting_admits():
    # stale 5600 (need 7600 > 6430) on first poll, then 400 (need 2400 <= 6430) once "resident":
    # the refresh must flip rejection → admission within the SAME wait.
    seq = iter([(5600, "model_not_resident"), (400, "resident_full_ctx_ok")])
    last = [(400, "resident_full_ctx_ok")]
    def est():
        try:
            last[0] = next(seq)
        except StopIteration:
            pass
        return last[0]
    ck(_admits(est, 6430) is True, "call waiting while Qwen becomes resident must be admitted")


def test_unloaded_and_low_vram_rejects():
    # Qwen not resident (always 5600) and free below need → fail-closed rejection after the deadline.
    ck(_admits(lambda: (5600, "model_not_resident"), 6430) is False, "unloaded + low VRAM → rejected")


def test_qwen_unloads_before_admission():
    # estimator reports unloaded (5600) and free can't cover it → rejected (no stale 400 admits it).
    ck(_admits(lambda: (5600, "unloaded"), 3000) is False, "unloaded before admission → rejected")
    # but if resident (400) with the same low free, 2400 <= 3000 → admitted
    ck(_admits(lambda: (400, "resident"), 3000) is True, "resident fits low free → admitted")


def test_estimator_failure_is_conservative():
    def boom():
        raise RuntimeError("ps exploded")
    # estimator error → ESTIMATOR_FALLBACK_MB (5600) conservative: admit only if free covers the worst case
    ck(_admits(boom, gs.ESTIMATOR_FALLBACK_MB + gs.GPU_RESERVE_MB + 10) is True, "estimator fail: admit when free covers worst case")
    ck(_admits(boom, 6430) is False, "estimator fail: reject when free can't cover conservative est")


def test_numeric_estimate_backward_compatible():
    ck(_admits(400, 6430) is True, "numeric 400 admits with 6430 free")
    ck(_admits(5600, 6430) is False, "numeric 5600 rejected with 6430 free")
    ck(_admits(0, 100) is True, "numeric 0 → lock only, no VRAM precondition")
    # bare-int callable (no reason tuple) also works
    ck(_admits(lambda: 400, 6430) is True, "bare-int callable estimator admits")


if __name__ == "__main__":
    for fn in (test_becomes_resident_while_waiting_admits, test_unloaded_and_low_vram_rejects,
               test_qwen_unloads_before_admission, test_estimator_failure_is_conservative,
               test_numeric_estimate_backward_compatible):
        fn()
    print("gpu_slot estimator regression tests OK")
