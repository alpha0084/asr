"""P0.14: a V2 recording with incomplete REQUIRED English is never a false "transcribed" success.

Covers timeout / unavailable server (transient → bounded requeue → exhausted → error), partial
translation (non-transient → explicit error), and successful recovery (→ done + transcribed). Native
text is preserved in every branch.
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
from backend.pipeline import runner_v2  # noqa: E402
from backend.infrastructure.gpu_scheduler import GpuAdmissionError  # noqa: E402

_V2ENV = {"ASR_PIPELINE_VERSION": "v2", "ASR_V2_ENABLED": "true"}


def _result(translation, native="vанakkam"):
    # a result carrying native text (always preserved) + the translation completeness block
    return {"params": {"pipeline": "v2"}, "pipeline_version": "v2",
            "turns": [{"speaker": "S1", "text": native, "text_translated": ""}],
            "full_text": native, "translation": translation}


def _run(result, params):
    claim = {"id": "j1", "source": "http://rec.invalid/a.wav", "local_path": None, "request_params": params}
    calls = {"set": [], "emit": []}
    with mock.patch.dict(os.environ, _V2ENV), \
         mock.patch("backend.pipeline.runner_v2.transcribe_only_v2", return_value=result), \
         mock.patch.object(jobs.db, "set_recording", side_effect=lambda jid, **kw: calls["set"].append(kw)), \
         mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs, "_clear_live"), \
         mock.patch.object(jobs.webhooks, "emit", side_effect=lambda job, ev: calls["emit"].append(ev)), \
         mock.patch.object(jobs, "_wake", types.SimpleNamespace(set=lambda: None)):
        jobs._run_transcribe(claim)
    return calls


def _last_status(calls):
    sets = [c for c in calls["set"] if "status" in c]
    return sets[-1] if sets else {}


# ---------------- runner-level completeness summary ----------------
def test_translate_turns_timeout_is_transient():
    turns = [{"speaker": "S1", "text": "x", "language": "ml", "quality_warnings": []}]
    class ReadTimeout(Exception):
        pass
    with mock.patch("backend.engines.translation.router.translate_items", side_effect=ReadTimeout("frozen")):
        info = runner_v2._translate_turns(turns)
    assert info == {"required": 1, "translated": 0, "transient": True, "ml_appam_fix_turns": []}, info
    assert turns[0]["text"] == "x", "native text preserved on failure"


def test_translate_turns_partial_is_not_transient():
    turns = [{"speaker": "S1", "text": "a", "language": "ml", "quality_warnings": []},
             {"speaker": "S2", "text": "b", "language": "ml", "quality_warnings": []}]
    out = [types.SimpleNamespace(i=0, text="A", warnings=[]), types.SimpleNamespace(i=1, text="", warnings=[])]
    with mock.patch("backend.engines.translation.router.translate_items", return_value=out):
        info = runner_v2._translate_turns(turns)
    # one ML turn translated, one not → server IS producing output → content partial, not transient
    assert info == {"required": 2, "translated": 1, "transient": False, "ml_appam_fix_turns": []}, info


def test_translate_turns_mixed_language_server_outage_is_transient():
    # gap 1: English passthrough succeeds, but the ml turn carries a :transient unresolved window (server
    # timeout/budget) → transient, so it retries — the passthrough no longer masks the outage.
    turns = [{"speaker": "S1", "text": "hello", "language": "en", "quality_warnings": []},
             {"speaker": "S2", "text": "vanakkam", "language": "ml", "quality_warnings": []}]
    out = [types.SimpleNamespace(i=0, text="hello", warnings=[]),
           types.SimpleNamespace(i=1, text="", warnings=["translation_unresolved:window_0:transient"])]
    with mock.patch("backend.engines.translation.router.translate_items", return_value=out):
        info = runner_v2._translate_turns(turns)
    assert info["transient"] is True, f"mixed-language ml-outage must be transient: {info}"
    assert info["translated"] == 1, info


def test_translate_turns_half_translated_long_turn_is_incomplete():
    # gap 2: a long turn with SOME text but an unresolved window must NOT count as fully translated.
    turns = [{"speaker": "S1", "text": "a very long turn", "language": "ml", "quality_warnings": []}]
    out = [types.SimpleNamespace(i=0, text="partial english",
                                 warnings=["translation_unresolved:window_2:transient"])]
    with mock.patch("backend.engines.translation.router.translate_items", return_value=out):
        info = runner_v2._translate_turns(turns)
    assert info["translated"] == 0, f"half-translated turn is incomplete: {info}"
    assert info["transient"] is True, info


def test_translate_turns_hard_unresolved_is_not_transient():
    # a content-cause (:hard) unresolved window is incomplete but NOT retry-worthy (won't spin forever).
    turns = [{"speaker": "S1", "text": "x", "language": "ml", "quality_warnings": []}]
    out = [types.SimpleNamespace(i=0, text="", warnings=["translation_unresolved:window_0:hard"])]
    with mock.patch("backend.engines.translation.router.translate_items", return_value=out):
        info = runner_v2._translate_turns(turns)
    assert info["translated"] == 0 and info["transient"] is False, info


def test_indictrans2_outage_is_transient_retry_worthy():
    # N2: IndicTrans2 emits 'translation_unresolved:transient:URLError' (transient as a MIDDLE tag). The
    # runner must recognise it as transient so an IndicTrans2 outage bounded-retries like a Qwen outage.
    turns = [{"speaker": "S1", "text": "x", "language": "ml", "quality_warnings": []}]
    out = [types.SimpleNamespace(i=0, text="", warnings=["translation_unresolved:transient:URLError"])]
    with mock.patch("backend.engines.translation.router.translate_items", return_value=out):
        info = runner_v2._translate_turns(turns)
    assert info["transient"] is True, f"IndicTrans2 outage must be retry-worthy: {info}"


# ---------------- lifecycle gate ----------------
def test_complete_translation_marks_done_and_emits_transcribed():
    tr = {"required": True, "complete": True, "missing": 0, "transient_failure": False}
    calls = _run(_result(tr), {"target_language": "English"})
    done = _last_status(calls)
    assert done["status"] == "done"
    assert done["error"] is None, "gap 4: a successful (re)try clears any stale error message"
    assert calls["emit"] == ["transcribed"]


def test_incomplete_transient_requeues_without_success_event():
    tr = {"required": True, "complete": False, "missing": 1, "transient_failure": True}
    calls = _run(_result(tr), {"target_language": "English"})
    last = _last_status(calls)
    assert last["status"] == "queued", last
    assert last["request_params"]["_translate_attempts"] == 1
    assert last["result"]["full_text"], "native text preserved in the requeued result"
    assert calls["emit"] == [], "NO transcribed/error event on a bounded requeue"


def test_exhausted_retries_material_becomes_explicit_error():
    # exhausted transient retries on a MATERIAL shortfall (nothing translated) → explicit error (unchanged).
    tr = {"required": True, "complete": False, "missing": 2, "turns_requiring": 2, "turns_translated": 0,
          "transient_failure": True}
    calls = _run(_result(tr), {"target_language": "English", "_translate_attempts": 2})  # 3rd == max
    last = _last_status(calls)
    assert last["status"] == "error" and "translation_incomplete" in last["error"], last
    assert last["result"]["full_text"], "native text preserved on final error"
    assert calls["emit"] == ["error"], "explicit error event, never transcribed"


def test_material_nontransient_errors_immediately():
    # a MATERIAL non-transient shortfall (>=50% missing) still errors at once — no weakening.
    tr = {"required": True, "complete": False, "missing": 2, "turns_requiring": 4, "turns_translated": 2,
          "transient_failure": False}
    calls = _run(_result(tr), {"target_language": "English"})
    last = _last_status(calls)
    assert last["status"] == "error", last
    assert calls["emit"] == ["error"]


def test_isolated_nontransient_delivers_with_warning_not_error():
    # M8: an ISOLATED non-transient untranslated turn (1 of 10) must NOT fail the recording — it is
    # delivered (done + transcribed), native preserved, translation.complete stays false.
    tr = {"required": True, "complete": False, "missing": 1, "turns_requiring": 10, "turns_translated": 9,
          "transient_failure": False}
    calls = _run(_result(tr), {"target_language": "English"})
    last = _last_status(calls)
    assert last["status"] == "done", last
    assert calls["emit"] == ["transcribed"], "isolated shortfall is delivered, not errored"
    assert last["result"]["translation"]["complete"] is False, "completeness stays honestly false"
    assert last["result"]["full_text"], "native text preserved"


def test_not_required_passes_through():
    tr = {"required": False, "complete": True, "missing": 0, "transient_failure": False}
    calls = _run(_result(tr), {"target_language": "English"})
    assert _last_status(calls)["status"] == "done"
    assert calls["emit"] == ["transcribed"]


def _run_raises(exc, params):
    claim = {"id": "j1", "source": "http://rec.invalid/a.wav", "local_path": None, "request_params": params}
    calls = {"set": [], "emit": []}
    with mock.patch.dict(os.environ, _V2ENV), \
         mock.patch("backend.pipeline.runner_v2.transcribe_only_v2", side_effect=exc), \
         mock.patch.object(jobs.db, "set_recording", side_effect=lambda jid, **kw: calls["set"].append(kw)), \
         mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs, "_clear_live"), \
         mock.patch.object(jobs.webhooks, "emit", side_effect=lambda job, ev: calls["emit"].append(ev)), \
         mock.patch.object(jobs, "_wake", types.SimpleNamespace(set=lambda: None)):
        jobs._run_transcribe(claim)
    return calls


def test_primary_admission_transient_requeues_bounded():
    # a transient primary GPU-admission failure must requeue (no error event, no Whisper substitution)
    calls = _run_raises(GpuAdmissionError("no vram"), {"target_language": "English"})
    last = _last_status(calls)
    assert last["status"] == "queued" and last["request_params"]["_admission_attempts"] == 1, last
    assert calls["emit"] == [], "no success/error event while waiting for GPU memory"


def test_primary_admission_exhausted_errors():
    calls = _run_raises(GpuAdmissionError("no vram"), {"target_language": "English", "_admission_attempts": 9})
    last = _last_status(calls)
    assert last["status"] == "error" and "gpu_admission" in last["error"], last
    assert calls["emit"] == ["error"], "explicit error only after the bounded requeues are exhausted"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("translation completeness tests OK")
