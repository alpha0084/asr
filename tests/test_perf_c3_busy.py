"""Perf Phase-1 C3: GPU-lock CONTENTION (busy) is distinguished from an OOM/VRAM shortfall. A busy
refusal requeues under a SEPARATE bounded budget (never spending the OOM admission budget) and can never
requeue forever; OOM keeps its own budget. Both are bounded — no indefinite starvation."""
import os
import sys
import time
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import jobs  # noqa: E402
from backend.infrastructure import gpu_scheduler as gs  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- class hierarchy: busy IS-A admission error (so old handlers still catch), but distinguishable ----
def test_busy_is_distinct_but_catchable_as_admission():
    ck(issubclass(gs.GpuBusyError, gs.GpuAdmissionError), "GpuBusyError subclasses GpuAdmissionError")
    ck(not issubclass(gs.GpuAdmissionError, gs.GpuBusyError), "a plain OOM admission error is NOT busy")


def test_lock_contention_raises_busy_not_oom():
    import threading
    # hold the lock in ANOTHER thread (RLock is reentrant, so same-thread wouldn't block) → acquire times
    # out → GpuBusyError, never reaching the VRAM check.
    orig = gs.MAX_WAIT_S
    gs.MAX_WAIT_S = 0.05
    held = threading.Event()
    release = threading.Event()

    def _holder():
        gs._lock.acquire()
        held.set()
        release.wait(2)
        gs._lock.release()

    t = threading.Thread(target=_holder)
    t.start()
    try:
        held.wait(2)
        raised = None
        try:
            with gs.gpu_slot(est_vram_mb=100, label="x"):
                pass
        except gs.GpuBusyError as e:
            raised = e
        ck(raised is not None and "busy" in str(raised).lower(), "lock-wait timeout → GpuBusyError")
    finally:
        release.set()
        t.join()
        gs.MAX_WAIT_S = orig


# ---- jobs: busy requeue uses a SEPARATE bounded budget, OOM budget untouched ----
def _run(exc, params):
    claim = {"id": "j1", "source": "http://rec.invalid/a.wav", "local_path": None, "request_params": params}
    calls = {"set": [], "emit": []}
    with mock.patch.dict(os.environ, {"ASR_PIPELINE_VERSION": "v2", "ASR_V2_ENABLED": "true"}), \
         mock.patch("backend.pipeline.runner_v2.transcribe_only_v2", side_effect=exc), \
         mock.patch.object(jobs.db, "set_recording", side_effect=lambda jid, **kw: calls["set"].append(kw)), \
         mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs, "_clear_live"), \
         mock.patch.object(jobs.webhooks, "emit", side_effect=lambda job, ev: calls["emit"].append(ev)), \
         mock.patch.object(jobs, "_wake", types.SimpleNamespace(set=lambda: None)):
        jobs._run_transcribe(claim)
    last = [c for c in calls["set"] if "status" in c][-1]
    return last, calls["emit"]


def test_busy_requeue_separate_bounded_budget():
    last, emit = _run(gs.GpuBusyError("lock wait exceeded (busy, not OOM)"), {})
    ck(last["status"] == "queued", f"busy → requeue: {last}")
    ck(last["request_params"]["_busy_attempts"] == 1, "busy uses its OWN counter")
    ck("_admission_attempts" not in last["request_params"], "busy does NOT spend the OOM admission budget")
    ck(emit == [], "no error event on a bounded busy requeue")


def test_busy_requeue_is_bounded():
    # already at the cap-1 → next busy becomes an explicit error (never requeues forever)
    last, emit = _run(gs.GpuBusyError("busy"),
                      {"_busy_attempts": jobs.config.V2_BUSY_MAX_REQUEUES - 1})
    ck(last["status"] == "error" and "gpu_busy" in last["error"], f"bounded → error: {last}")
    ck(emit == ["error"], "explicit error only after the bounded busy budget is exhausted")


def test_oom_still_uses_admission_budget_not_busy():
    last, _ = _run(gs.GpuAdmissionError("insufficient VRAM"), {})
    ck(last["status"] == "queued" and last["request_params"]["_admission_attempts"] == 1,
       "a genuine OOM still uses the OOM budget")
    ck("_busy_attempts" not in last["request_params"], "OOM does not touch the busy budget")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("perf C3 busy-vs-oom tests OK")
