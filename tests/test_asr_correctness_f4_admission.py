"""F4: model-specific GPU admission for the translate stage. Verifies the estimate is IndicTrans2-sized for
Arm E and Qwen-sized otherwise; the Qwen recovery is admitted under Qwen's estimate via a nested reentrant
slot (no deadlock); the 2000 MB reserve + fail-closed behaviour are preserved; and the lock is released on
every path. CPU-only — nvidia-smi + translators are stubbed."""
import os
import sys
import threading
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
import numpy  # noqa: E402,F401  (ensure REAL numpy before anything stubs it)
from backend import config  # noqa: E402
from backend.pipeline import runner_v2  # noqa: E402
from backend.infrastructure import gpu_scheduler as gs  # noqa: E402
from backend.infrastructure.gpu_scheduler import GpuAdmissionError  # noqa: E402
from backend.engines.translation import router  # noqa: E402
from backend.engines.translation.base import TranslationItem, TranslationOut  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- estimate selection (_translate_admission) ----
def test_primary_admission_estimate_by_translator():
    sentinel = lambda: (123, "qwen-est")                 # stands in for _env.ollama_incremental_est_mb
    with mock.patch.object(runner_v2._env, "ollama_incremental_est_mb", sentinel), \
         mock.patch.object(config, "V2_INDICTRANS2_VRAM_MB", 4500):
        with mock.patch.object(config, "candidate_config", lambda: {"translator": "indictrans2"}):
            est, fb = runner_v2._translate_admission(gpu_slot=lambda **k: None)
            ck(est == 4500, f"Arm E translate uses the IndicTrans2 estimate (non-zero): {est}")
            ck(callable(fb), "Arm E provides a Qwen-estimate fallback admitter")
        with mock.patch.object(config, "candidate_config", lambda: {"translator": "qwen"}):
            est, fb = runner_v2._translate_admission(gpu_slot=lambda **k: None)
            ck(est is sentinel, "Qwen translate uses the live resident-aware Qwen estimator")
            ck(fb is None, "no separate fallback admitter when Qwen is primary")


def test_indictrans2_estimate_is_nonzero():
    ck(config.V2_INDICTRANS2_VRAM_MB > 0, "resident sidecar is NOT assumed to need zero incremental memory")


# ---- fallback admitted under Qwen estimate (nested, reentrant) ----
def test_qwen_recovery_runs_under_fallback_admit():
    entered = {"n": 0}
    import contextlib

    @contextlib.contextmanager
    def _admit():
        entered["n"] += 1
        yield

    items = [TranslationItem(i=0, text="നമസ്കാരം", src_lang="ml")]
    it2 = [TranslationOut(i=0, text="", engine="indictrans2",
                          warnings=["translation_unresolved:quality:repetition"])]
    qwen = [TranslationOut(i=0, text="hello", engine="ollama_qwen")]
    with mock.patch.object(router._TRANSLATORS["indictrans2"], "translate", return_value=it2), \
         mock.patch.object(router._TRANSLATORS["ollama_qwen"], "translate", return_value=qwen):
        out = router.translate_items(items, overrides={"_default": "indictrans2"}, fallback_admit=_admit)
    ck(entered["n"] == 1, "the Qwen recovery ran INSIDE the fallback admission context")
    ck(out[0].text == "hello" and out[0].engine == "ollama_qwen_fallback", "recovered under admission")


def test_nested_reentrant_slot_no_deadlock_and_releases():
    # mimic the real nesting: translate slot (IndicTrans2 est) → fallback slot (Qwen est). Reentrant RLock.
    with mock.patch.object(gs, "free_vram_mb", lambda: 40000):   # plenty of VRAM → both admit
        with gs.gpu_slot(est_vram_mb=4500, label="translate"):
            with gs.gpu_slot(est_vram_mb=5600, label="translate_fallback"):
                pass
    ck(gs._lock.acquire(blocking=False), "RLock fully released after nested slots (no leak/deadlock)")
    gs._lock.release()


# ---- fail-closed + 2000 MB reserve preserved ----
def test_insufficient_vram_fails_closed_with_reserve():
    seen = {}
    def _free():
        return 5000                                      # 5000 free
    orig = gs.MAX_WAIT_S
    try:
        gs.MAX_WAIT_S = 0.05                              # don't wait the full deadline in the test
        with mock.patch.object(gs, "free_vram_mb", _free), \
             mock.patch.object(gs, "_reclaimer", None), \
             mock.patch("time.sleep", lambda *a: None):
            try:
                with gs.gpu_slot(est_vram_mb=4000, label="translate"):  # need = 4000 + 2000 reserve = 6000 > 5000
                    raise AssertionError("should not admit")
            except GpuAdmissionError as e:
                seen["msg"] = str(e)
    finally:
        gs.MAX_WAIT_S = orig
    ck("need=6000" in seen["msg"], f"2000MB reserve enforced in the need (4000+2000): {seen['msg']}")
    ck(gs._lock.acquire(blocking=False), "lock released even on a fail-closed rejection")
    gs._lock.release()


def test_lock_released_when_enclosed_call_raises():
    with mock.patch.object(gs, "free_vram_mb", lambda: 40000):
        try:
            with gs.gpu_slot(est_vram_mb=4500, label="translate"):
                raise RuntimeError("sidecar boom")       # a failure inside the held slot (e.g. timeout)
        except RuntimeError:
            pass
    ck(gs._lock.acquire(blocking=False), "lock released after an exception inside the slot (no leak)")
    gs._lock.release()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("F4 admission tests OK")
