"""P0.11: V2 won't activate without a ready primary (Indic Core); runtime fallback is never silent."""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
if "dotenv" not in sys.modules:
    sys.modules["dotenv"] = types.ModuleType("dotenv")
sys.modules["dotenv"].load_dotenv = lambda *a, **k: None
from backend.engines.asr import indic_core as ic  # noqa: E402
from backend.pipeline.runner_v2 import _fallback_warning  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---- startup readiness (prevents activation if the primary is unusable) ----
def _fake_pkg(ok=True):
    """Install/remove the custom package so the import inside assert_primary_ready succeeds/fails."""
    if ok:
        it = types.ModuleType("indic_transcribe"); it.IndicTranscribe = object
        lf = types.ModuleType("long_form"); lf.transcribe_long = lambda *a: None; lf.identify_long = lambda *a: None
        sys.modules["indic_transcribe"] = it; sys.modules["long_form"] = lf
    else:
        sys.modules.pop("indic_transcribe", None); sys.modules.pop("long_form", None)


def test_ready_when_snapshot_and_package_present():
    _fake_pkg(ok=True)
    with mock.patch.object(ic._IndicTranscribeEngine, "_resolve_snapshot", return_value="/snap"):
        ck(ic.assert_primary_ready(full=False) is True, "ready when snapshot + package present")


def test_missing_snapshot_blocks_activation():
    with mock.patch.object(ic._IndicTranscribeEngine, "_resolve_snapshot",
                           side_effect=RuntimeError("no local snapshot and offline")):
        raised = False
        try:
            ic.assert_primary_ready()
        except RuntimeError:
            raised = True
        ck(raised, "missing snapshot → not ready (activation blocked)")


def test_corrupted_package_blocks_activation():
    _fake_pkg(ok=False)                            # snapshot resolves but package import fails
    with mock.patch.object(ic._IndicTranscribeEngine, "_resolve_snapshot", return_value="/snap"):
        raised = False
        try:
            ic.assert_primary_ready()
        except RuntimeError as e:
            raised = "missing/invalid" in str(e)
        ck(raised, "corrupted/missing package → not ready")


def test_initialization_failure_blocks_activation_full():
    _fake_pkg(ok=True)
    with mock.patch.object(ic._IndicTranscribeEngine, "_resolve_snapshot", return_value="/snap"), \
         mock.patch.object(ic._IndicTranscribeEngine, "load", side_effect=RuntimeError("CUDA init failed")):
        raised = False
        try:
            ic.assert_primary_ready(full=True)     # full load → init failure surfaces
        except RuntimeError:
            raised = True
        ck(raised, "weights init failure → not ready (full check)")


# ---- runtime fallback exposure (never silent) ----
def test_fallback_warning_exposes_non_primary_engine():
    attempts = [{"engine": "indic_core", "status": "unavailable"},
                {"engine": "whisper_large_v3", "status": "ok"}]
    w = _fallback_warning("indic_core", "whisper_large_v3", attempts)
    ck(w == "fallback_from_primary:indic_core->whisper_large_v3:unavailable", f"exposes reason: {w}")


def test_fallback_warning_quality_reason():
    attempts = [{"engine": "indic_core", "status": "retry_recommended", "retry_reason": "script_mismatch"},
                {"engine": "whisper_large_v3", "status": "ok"}]
    w = _fallback_warning("indic_core", "whisper_large_v3", attempts)
    ck(w and "script_mismatch" in w or "retry_recommended" in w, f"quality fallback reason exposed: {w}")


def test_no_warning_when_primary_used():
    ck(_fallback_warning("indic_core", "indic_core", [{"engine": "indic_core", "status": "ok"}]) is None,
       "no fallback warning when the primary engine produced the result")


if __name__ == "__main__":
    for fn in (test_ready_when_snapshot_and_package_present, test_missing_snapshot_blocks_activation,
               test_corrupted_package_blocks_activation, test_initialization_failure_blocks_activation_full,
               test_fallback_warning_exposes_non_primary_engine, test_fallback_warning_quality_reason,
               test_no_warning_when_primary_used):
        fn()
    print("primary engine guard tests OK")
