"""Perf Phase-1 C1: a role-slot GPU-admission timeout must NOT be silently delivered as a finished call
with blank roles. While retry budget remains it requeues (raises); once exhausted it delivers with a
DISTINCT source + warning that marks a RESOURCE-admission failure, kept separate from genuine role
ambiguity. Native transcript + completeness preserved. Effective worker count is unchanged (no scaling)."""
import importlib
import os
import sys
from pathlib import Path
from unittest import mock

_TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS))
sys.path.insert(0, str(_TESTS.parent))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")

H = importlib.import_module("test_runner_v2_integration")   # reuse the mocked end-to-end harness
from backend.infrastructure.gpu_scheduler import GpuAdmissionError  # noqa: E402
from backend.pipeline import runner_v2  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _roles_admission():
    # the role step hits a GPU-admission timeout (simulated at resolve_roles, inside the `roles` slot try)
    return mock.patch("backend.engines.speaker.role_resolver.resolve_roles",
                      side_effect=GpuAdmissionError("roles slot busy"))


def test_role_admission_raises_while_budget_remains():
    with H._patched(), _roles_admission():
        try:
            runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", allow_admission_retry=True)
            raise AssertionError("role-slot admission must raise for a bounded requeue, not deliver silently")
        except GpuAdmissionError:
            pass


def test_role_admission_exhausted_is_distinct_not_silent():
    with H._patched(), _roles_admission():
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", allow_admission_retry=False)
    ck(r["role_assignment_source"] == "gpu_admission_exhausted",
       f"distinct admission source (not a genuine 'unavailable'): {r['role_assignment_source']}")
    ck("roles_unavailable:gpu_admission_exhausted" in r["warnings"], f"warning surfaced: {r['warnings']}")
    ck(r["full_text"], "native transcript preserved")                 # completeness not sacrificed
    ck(all(t["role"] == "UNKNOWN" for t in r["turns"]), "roles blank but flagged, not silently 'done-clean'")


def test_genuine_role_failure_stays_distinct():
    with H._patched(roles_raises=True):                                # resolver raises a non-admission error
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", allow_admission_retry=False)
    ck(r["role_assignment_source"] == "unavailable",
       f"genuine failure is 'unavailable', distinct from 'gpu_admission_exhausted': {r['role_assignment_source']}")
    ck(any(w.startswith("role_resolution_failed") for w in r["warnings"]), "genuine failure flagged distinctly")


def test_happy_path_roles_unchanged():
    with H._patched():
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t")
    ck(r["role_assignment_source"] == "llm_inferred", "normal role resolution unchanged")
    ck(r["roles"] == {"agent": "SPEAKER_00", "customer": "SPEAKER_01"}, "agent/customer mapping unchanged")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("perf C1 role-admission tests OK")
