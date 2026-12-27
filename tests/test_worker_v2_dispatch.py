"""P0.1: the production worker invokes V2 iff the flags select it; V1 otherwise (offline, mocked)."""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


# Stub native/third-party deps that backend.jobs/db import at load, so this CPU-only test runs on any
# machine (the real deps live in the production image). Every function used is mocked below.
def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("numpy")
_stub("soundfile")
_stub("faster_whisper")
_stub("faster_whisper.vad", VadOptions=object, get_speech_timestamps=lambda *a, **k: [])
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import jobs  # noqa: E402

_CLAIM = {"id": "j1", "source": "http://rec.invalid/a.wav", "local_path": None,
          "request_params": {"target_language": "English", "language": None}}


def test_worker_dispatches_to_v2_when_flags_on():
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", True), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v2"), \
         mock.patch("backend.pipeline.runner_v2.transcribe_only_v2",
                    return_value={"params": {}, "pipeline_version": "v2"}) as v2, \
         mock.patch("backend.pipeline.runner.transcribe_only") as v1, \
         mock.patch.object(jobs.db, "set_recording"), \
         mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs.webhooks, "emit"), \
         mock.patch.object(jobs.gemini_quota, "try_reserve", return_value=False):
        jobs._run_transcribe(_CLAIM)
    assert v2.called, "V2 pipeline must be invoked when flags select it"
    assert not v1.called, "V1 must NOT run when V2 is active (no pipeline mixing)"


def test_worker_uses_v1_when_flags_off():
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", False), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v1"), \
         mock.patch("backend.pipeline.runner_v2.transcribe_only_v2") as v2, \
         mock.patch("backend.pipeline.runner.transcribe_only", return_value={"params": {}}) as v1, \
         mock.patch.object(jobs.db, "set_recording"), \
         mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs.webhooks, "emit"), \
         mock.patch.object(jobs.gemini_quota, "try_reserve", return_value=False):
        jobs._run_transcribe(_CLAIM)
    assert v1.called, "V1 pipeline runs when V2 is off (production default)"
    assert not v2.called, "V2 must stay dormant when flags are off"


def test_v2_failure_is_visible_error_not_v1_fallback():
    with mock.patch.object(jobs.config, "ASR_V2_ENABLED", True), \
         mock.patch.object(jobs.config, "ASR_PIPELINE_VERSION", "v2"), \
         mock.patch("backend.pipeline.runner_v2.transcribe_only_v2", side_effect=RuntimeError("boom")), \
         mock.patch("backend.pipeline.runner.transcribe_only") as v1, \
         mock.patch.object(jobs.db, "set_recording") as setrec, \
         mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs.webhooks, "emit") as emit, \
         mock.patch.object(jobs.gemini_quota, "try_reserve", return_value=False):
        jobs._run_transcribe(_CLAIM)
    assert not v1.called, "a V2 failure must NOT silently fall back to V1"
    setrec.assert_any_call("j1", status="error", error=mock.ANY)   # job marked error (visible)
    assert any(a.args[1:] == ("error",) for a in emit.call_args_list), "error webhook fired"


if __name__ == "__main__":
    test_worker_dispatches_to_v2_when_flags_on()
    test_worker_uses_v1_when_flags_off()
    test_v2_failure_is_visible_error_not_v1_fallback()
    print("worker v2 dispatch tests OK")
