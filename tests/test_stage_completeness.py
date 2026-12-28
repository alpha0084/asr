"""P0.15: a failed/timed-out summary or scorecard must NOT be marked done or emit a success event.

add_summary/add_analytics swallow LLM failures into result["summary"|"analytics"] = {"error": ...} and
never re-raise, so _run_stage must inspect the payload. The transcription result stays preserved and the
stage stays repeatable.
"""
import os
import sys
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


def _claim():
    return {"id": "j1", "result_json": {"turns": [{"text": "hi"}], "full_text": "hi"},
            "request_params": {}}


def _run(stage, add_effect):
    calls = {"set": [], "emit": [], "run": []}
    target = "add_summary" if stage == "summary" else "add_analytics"
    with mock.patch.object(jobs.runner, target, side_effect=add_effect), \
         mock.patch.object(jobs.db, "set_recording", side_effect=lambda jid, **kw: calls["set"].append(kw)), \
         mock.patch.object(jobs, "_record_run", side_effect=lambda *a, **k: calls["run"].append(a)), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs, "_clear_live"), \
         mock.patch.object(jobs, "_set_live"), \
         mock.patch.object(jobs.webhooks, "emit", side_effect=lambda job, ev: calls["emit"].append(ev)), \
         mock.patch.object(jobs, "_wake", types.SimpleNamespace(set=lambda: None)):
        jobs._run_stage(_claim(), stage)
    return calls


def _status(calls, stage):
    vals = [c[f"{stage}_status"] for c in calls["set"] if f"{stage}_status" in c]
    return vals[-1] if vals else None


def _ok_summary(result, **kw):
    result["summary"] = {"headline": "all good", "roles": {}}
    result["summary_params"] = {"ollama_model": "qwen"}


def _failed_summary(result, **kw):
    result["summary"] = {"error": "ReadTimeout: timed out"}      # swallowed failure
    result["summary_params"] = {"ollama_model": "qwen"}


def _ok_analytics(result, **kw):
    result["analytics"] = {"total_score": 82}
    result["analytics_params"] = {"ollama_model": "qwen"}


def _failed_analytics(result, **kw):
    result["analytics"] = {"error": "ReadTimeout: timed out"}
    result["analytics_params"] = {"ollama_model": "qwen"}


def test_failed_summary_is_error_no_success_event():
    calls = _run("summary", _failed_summary)
    st = _status(calls, "summary")
    assert st and st.startswith("error:") and "ReadTimeout" in st, st
    assert "summarized" not in calls["emit"], "no success event on a failed summary"
    assert not calls["run"], "no run row recorded for a failed stage"
    # transcription result preserved alongside the error
    assert any(c.get("result", {}).get("full_text") == "hi" for c in calls["set"])


def test_successful_summary_marks_done_and_emits():
    calls = _run("summary", _ok_summary)
    assert _status(calls, "summary") == "done"
    assert calls["emit"] == ["summarized"]
    assert calls["run"], "run row recorded on success"


def test_failed_analytics_is_error_no_success_event():
    calls = _run("analytics", _failed_analytics)
    st = _status(calls, "analytics")
    assert st and st.startswith("error:"), st
    assert "analyzed" not in calls["emit"]


def test_successful_analytics_marks_done():
    calls = _run("analytics", _ok_analytics)
    assert _status(calls, "analytics") == "done"
    assert calls["emit"] == ["analyzed"]


def test_empty_output_is_error():
    def _empty(result, **kw):
        result["summary"] = {}
        result["summary_params"] = {}
    calls = _run("summary", _empty)
    assert (_status(calls, "summary") or "").startswith("error:")
    assert "summarized" not in calls["emit"]


def test_output_validator():
    assert jobs._stage_output_error({"error": "x"}) == "x"
    assert jobs._stage_output_error({}) == "empty output"
    assert jobs._stage_output_error(None) == "empty output"
    assert jobs._stage_output_error({"headline": "ok"}) is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("stage completeness tests OK")
