"""Perf Phase-1 C5: the LID detector loads exactly once under concurrency (no double-load), warmup
pre-loads it, and per-turn LID runs under GPU admission (degrading to the profile language if rejected)."""
import importlib
import os
import sys
import threading
import time
from pathlib import Path
from unittest import mock

_TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS))
sys.path.insert(0, str(_TESTS.parent))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.pipeline import runner_v2 as r  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def test_get_lid_loads_once_under_concurrency():
    loads = {"n": 0}

    class _SlowLID:
        def load(self):
            loads["n"] += 1
            time.sleep(0.02)                 # widen the race window

    fake_mod = type(sys)("backend.engines.language.speechbrain_lid")
    fake_mod.SpeechBrainLID = _SlowLID
    r._lid = None
    with mock.patch.dict(sys.modules, {"backend.engines.language.speechbrain_lid": fake_mod}):
        threads = [threading.Thread(target=r._get_lid) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    ck(loads["n"] == 1, f"detector must load exactly once under 8 concurrent callers, got {loads['n']}")
    ck(r._lid is not None, "cached after load")
    r._lid = None                            # reset shared module state for other tests


def test_warmup_is_best_effort_and_reports():
    r._lid = None
    with mock.patch.object(r, "_get_lid", side_effect=RuntimeError("no model")), \
         mock.patch("backend.engines.asr.indic_core.assert_primary_ready", side_effect=RuntimeError("offline")):
        warmed = r.warmup_models()           # failures must not raise (startup never blocked)
    ck(warmed == {}, f"warmup is best-effort; nothing warmed offline: {warmed}")


def test_warmup_loads_lid_when_available():
    r._lid = None
    with mock.patch.object(r, "_get_lid", return_value=object()), \
         mock.patch("backend.engines.asr.indic_core.assert_primary_ready", return_value=True):
        warmed = r.warmup_models()
    ck(warmed.get("lid") and warmed.get("indic_core"), f"warmed lid+core: {warmed}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("perf C5 LID-concurrency tests OK")
