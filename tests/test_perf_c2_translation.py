"""Perf Phase-1 C2: a translation-slot GPU admission/contention failure preserves the NATIVE transcript
(speech already succeeded) — only the English side is deferred, flagged distinctly as a resource deferral
and marked transient (bounded retry via the completeness gate). Full translation-only retry (no speech
re-run) is deferred to the Phase-8 pipeline split; here we only guarantee native is never lost."""
import importlib
import os
import sys
from pathlib import Path
from unittest import mock

_TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS))
sys.path.insert(0, str(_TESTS.parent))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")

H = importlib.import_module("test_runner_v2_integration")
from backend.infrastructure.gpu_scheduler import GpuAdmissionError, GpuBusyError  # noqa: E402
from backend.pipeline import runner_v2  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _run_with_translation_error(exc):
    with H._patched(), mock.patch("backend.pipeline.runner_v2._translate_turns", side_effect=exc):
        return runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", allow_admission_retry=False)


def test_translation_admission_preserves_native_transcript():
    r = _run_with_translation_error(GpuAdmissionError("qwen slot refused"))
    ck(r["full_text"], "native full_text preserved")
    ck(all(t["text"] for t in r["turns"]), "every turn keeps its native text")
    ck(all(t["text_translated"] == "" for t in r["turns"]), "English deferred (empty), not fabricated")
    tr = r["translation"]
    ck(tr["complete"] is False and tr["transient_failure"] is True, f"incomplete + transient: {tr}")
    ck(tr["admission_deferred"] is True, "flagged as a RESOURCE deferral, not a content failure")
    ck(any("translation_deferred:gpu_admission" in w for w in r["warnings"]), f"recording warning: {r['warnings']}")


def test_translation_busy_is_also_deferred_not_lost():
    r = _run_with_translation_error(GpuBusyError("qwen lock busy"))     # busy subclass handled the same
    ck(r["full_text"] and all(t["text"] for t in r["turns"]), "native preserved on contention too")
    ck(r["translation"]["admission_deferred"] is True and r["translation"]["transient_failure"] is True,
       "busy translation → deferred + transient, native kept")


def test_happy_translation_unchanged():
    with H._patched():
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t")
    ck(r["translation"]["admission_deferred"] is False, "no deferral on the happy path")
    ck(r["full_text_translated"], "English present on success")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("perf C2 translation-native-preservation tests OK")
