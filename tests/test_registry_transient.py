"""Critical: a TRANSIENT GPU-admission failure during load() must NOT permanently disable an ASR engine.

registry.get() used to store any load exception in _failed forever; a GpuAdmissionError (temporary memory
shortage) then disabled the engine for the whole process. It must stay available and load on a later
attempt once memory frees — no process restart.
"""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)

from backend.engines.asr import registry  # noqa: E402
from backend.infrastructure.gpu_scheduler import GpuAdmissionError  # noqa: E402


class _Engine:
    def __init__(self, gate):
        self._gate = gate
    def load(self):
        if self._gate["fail"]:
            raise GpuAdmissionError("insufficient GPU memory")   # transient
    def transcribe(self, *a, **k):
        return "ok"


def test_transient_admission_does_not_permanently_disable():
    name = "ut_core"
    gate = {"fail": True}
    registry.reset_failed(name)
    registry._instances.pop(name, None)
    registry.register(name, lambda: _Engine(gate))

    # 1) refuse loading due to insufficient GPU memory → get() raises (propagates for requeue)
    raised = False
    try:
        registry.get(name)
    except GpuAdmissionError:
        raised = True
    assert raised, "transient admission failure must propagate, not be swallowed"

    # 2) the engine must NOT be marked permanently failed
    assert name not in registry._failed, "transient admission must not enter the permanent failed registry"
    assert registry.is_available(name), "engine stays available for a later attempt"

    # 3) restore GPU memory and request the SAME engine again — same process, no restart
    gate["fail"] = False
    eng = registry.get(name)

    # 4) verify successful initialization
    assert eng is not None and eng.transcribe() == "ok", "engine loads successfully once memory frees"
    assert registry._instances.get(name) is eng, "now cached as a live instance"


def test_nontransient_load_failure_still_marks_failed():
    name = "ut_broken"
    registry.reset_failed(name)
    registry._instances.pop(name, None)

    def _boom():
        raise RuntimeError("missing weights")
    registry.register(name, _boom)
    assert registry.get(name) is None, "a genuine load failure returns None (routing signal)"
    assert name in registry._failed, "non-transient failures are still recorded (no retry storm)"
    assert not registry.is_available(name)


if __name__ == "__main__":
    test_transient_admission_does_not_permanently_disable()
    test_nontransient_load_failure_still_marks_failed()
    print("registry transient tests OK")
