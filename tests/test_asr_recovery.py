"""P0.16: targeted alternate-engine recovery for failed/rejected speech chunks + the completeness gate.

Offline, synthetic — no real audio/models. Verifies:
  - a chunk whose only primary engine CRASHES is recovered by an alternate engine chosen from the call's
    in-call language evidence (not a forced guess), and speech is never silently discarded;
  - a clean-empty chunk (engine ran, found silence) is NOT flagged as a failure;
  - a hard ASR failure IS flagged, and the job lifecycle refuses to mark it a clean success.
"""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.pipeline import runner_v2 as r  # noqa: E402
from backend.engines.asr.base import ASRResult  # noqa: E402


def _res(text, lang="ml"):
    return ASRResult(native_text=text, language=lang, language_scores=None, segments=[],
                     timestamp_source="audio_chunk", model_name="m", model_revision=None,
                     inference_seconds=0.0, quality={}, warnings=[])


def _run_chunk(seg_lang, alt_langs, routes, engines, validate=None):
    """engines: {name: callable(opts)->ASRResult or raises}. routes: {lang: [names]}."""
    import contextlib
    val = validate or (lambda text, **kw: types.SimpleNamespace(
        status=("ok" if text.strip() else "retry_recommended"), retry_reason=None, warnings=[]))

    @contextlib.contextmanager
    def slot(*a, **k):
        yield

    def get_asr(name):
        fn = engines.get(name)
        if fn is None:
            return None
        return types.SimpleNamespace(transcribe=lambda audio, opts: fn(opts))

    with mock.patch("backend.engines.asr.router.route", side_effect=lambda l: routes.get(l, [])), \
         mock.patch("backend.engines.asr.registry.is_available", side_effect=lambda n: n in engines), \
         mock.patch("backend.infrastructure.model_manager.get_asr", side_effect=get_asr), \
         mock.patch("backend.infrastructure.model_manager.resident", return_value=[]), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", slot), \
         mock.patch("backend.engines.asr.quality_validator.validate", side_effect=val):
        return r._transcribe_chunk([0.0] * 16000, seg_lang, 1.0, alt_langs=alt_langs)


def test_unknown_chunk_recovered_by_alt_engine_after_crash():
    # unknown → only Whisper, which CRASHES. Recovery uses the call's in-call 'ml' evidence → Indic Core.
    def whisper_crash(opts):
        raise RuntimeError("CUDA error")
    def core_ok(opts):
        return _res("recovered text", lang="ml")
    res, engine, attempts = _run_chunk(
        seg_lang="unknown", alt_langs=["ml"],
        routes={"unknown": ["whisper_large_v3"], "ml": ["indic_core"]},
        engines={"whisper_large_v3": whisper_crash, "indic_core": core_ok})
    assert res is not None and res.native_text == "recovered text", "speech recovered, not discarded"
    assert engine == "indic_core", f"recovered by the alternate engine: {engine}"
    assert any(a.get("recovery") for a in attempts), "recovery attempt recorded in metadata"
    assert "asr_recovery_used" in res.warnings, "recovery surfaced as a warning"


def test_no_alt_evidence_no_forced_guess():
    # unknown with NO in-call evidence (alt_langs empty) and Whisper crashes → no recovery, returns None
    # (never invents a language). The caller flags it; nothing is silently discarded.
    def whisper_crash(opts):
        raise RuntimeError("boom")
    res, engine, attempts = _run_chunk(
        seg_lang="unknown", alt_langs=[],
        routes={"unknown": ["whisper_large_v3"]}, engines={"whisper_large_v3": whisper_crash})
    assert res is None and engine is None, "no forced guess without in-call evidence"
    assert any(str(a.get("status", "")).startswith("error:") for a in attempts), "crash recorded"


def test_recovery_not_run_when_primary_ok():
    core_calls = {"n": 0}
    def core_ok(opts):
        core_calls["n"] += 1
        return _res("clean", lang="ml")
    res, engine, attempts = _run_chunk(
        seg_lang="ml", alt_langs=["ml", "hi"],
        routes={"ml": ["indic_core"], "hi": ["indic_core"]}, engines={"indic_core": core_ok})
    assert res.native_text == "clean" and engine == "indic_core"
    assert core_calls["n"] == 1, "no wasted recovery attempts when the primary already passed"
    assert not any(a.get("recovery") for a in attempts)


# ---- completeness gate (jobs) ----
def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)
_stub("faster_whisper")
_stub("faster_whisper.vad", VadOptions=object, get_speech_timestamps=lambda *a, **k: [])
from backend import jobs  # noqa: E402


def _run_job(transcription):
    result = {"params": {"pipeline": "v2"}, "pipeline_version": "v2",
              "full_text": "some native text", "turns": [{"speaker": "S1", "text": "x"}],
              "translation": {"required": False, "complete": True},
              "transcription": transcription}
    claim = {"id": "j1", "source": "http://x.invalid/a.wav", "local_path": None, "request_params": {}}
    calls = {"set": [], "emit": []}
    with mock.patch.dict(os.environ, {"ASR_PIPELINE_VERSION": "v2", "ASR_V2_ENABLED": "true"}), \
         mock.patch("backend.pipeline.runner_v2.transcribe_only_v2", return_value=result), \
         mock.patch.object(jobs.db, "set_recording", side_effect=lambda jid, **kw: calls["set"].append(kw)), \
         mock.patch.object(jobs, "_record_run"), \
         mock.patch.object(jobs, "get_job", return_value={}), \
         mock.patch.object(jobs, "_clear_live"), \
         mock.patch.object(jobs.webhooks, "emit", side_effect=lambda job, ev: calls["emit"].append(ev)), \
         mock.patch.object(jobs, "_wake", types.SimpleNamespace(set=lambda: None)):
        jobs._run_transcribe(claim)
    status = [c for c in calls["set"] if "status" in c][-1]
    return status, calls["emit"]


def test_incomplete_transcription_is_error_not_transcribed():
    status, emit = _run_job({"complete": False, "failed_chunks": 3, "speech_chunks": 49})
    assert status["status"] == "error" and "transcription_incomplete" in status["error"], status
    assert status["result"]["full_text"], "native text preserved on the incomplete error"
    assert emit == ["error"], "no false transcribed event when speech chunks were lost"


def test_complete_transcription_marks_done():
    status, emit = _run_job({"complete": True, "failed_chunks": 0, "speech_chunks": 49})
    assert status["status"] == "done"
    assert emit == ["transcribed"]


# ---- P0.18 (follow-up): clean-execution primary signal; VAD only secondary ----
def _ok(): return {"engine": "indic_core", "status": "retry_recommended"}       # engine ran, empty
def _crash(): return {"engine": "whisper_large_v3", "status": "error:IndexError"}
def _refused(): return {"engine": "whisper_large_v3", "status": "gpu_admission_rejected"}


def test_clean_empty_with_speech_and_refused_fallback_retries():
    # Box defect 1: Core runs clean-empty, VAD says speech, Whisper fallback REFUSED → the refused engine
    # is an untried capability → admission retry (NOT deliver-immediately).
    assert r._classify_empty_chunk(5.0, [_ok(), _refused()]) == "admission"


def test_clean_empty_never_hard_crashes():
    # a clean execution means the chunk is never a hard crash; VAD + admission choose the class.
    assert r._classify_empty_chunk(0.0, [_ok(), _crash()]) == "empty_no_speech"   # low VAD
    assert r._classify_empty_chunk(5.0, [_ok(), _crash()]) == "unresolved"        # speech, no admission


def test_low_vad_clean_empty_is_empty_no_speech_not_confirmed_silence():
    # #1/#3: low VAD on a clean empty → empty_no_speech (ambiguous), NOT a confirmed-silence hard pass.
    assert r._classify_empty_chunk(0.1, [_ok()]) == "empty_no_speech"


def test_vad_unavailable_clean_empty_is_unresolved():
    # #4: VAD unavailable (speech_stats fail-opens to inf) → treated as speech → unresolved, not silence.
    assert r._classify_empty_chunk(float("inf"), [_ok()]) == "unresolved"


def test_admission_with_speech_defers_to_retry():
    # #5/#8: a GPU admission refusal on a chunk with speech → bounded delayed retry.
    assert r._classify_empty_chunk(5.0, [_refused()]) == "admission"
    # low-VAD + refused-only (no clean read) → ambiguous empty, not a retry on probable silence.
    assert r._classify_empty_chunk(0.0, [_refused()]) == "empty_no_speech"


def test_crashed_speech_is_explicit_failure():
    # #9: no clean execution, speech present, all crashed → hard failure (material).
    assert r._classify_empty_chunk(5.0, [_crash()]) == "crashed"
    assert r._classify_empty_chunk(5.0, [_crash(), _crash()]) == "crashed"
    # low-VAD crash (no clean read) → ambiguous empty, not material.
    assert r._classify_empty_chunk(0.0, [_crash()]) == "empty_no_speech"


def test_material_ratio_rounding_boundaries():
    # defect 2: direct float comparison, no int(round()).
    assert r._material_incomplete(crashed=0, unresolved=2, transcribed=3) is False   # 2 >= 2.5? no
    assert r._material_incomplete(crashed=0, unresolved=2, transcribed=2) is True    # 2 >= 2.0
    assert r._material_incomplete(crashed=0, unresolved=3, transcribed=2) is True    # 3 >= 2.5
    assert r._material_incomplete(crashed=0, unresolved=23, transcribed=1) is True   # 23 >= 12


def test_material_incompleteness_decision():
    # #6: isolated ambiguous empties among transcribed turns → NOT material (delivered with warnings).
    assert r._material_incomplete(crashed=0, unresolved=2, transcribed=22) is False   # the 2/24 repro
    assert r._material_incomplete(crashed=0, unresolved=0, transcribed=24) is False
    # speech lost to crashes → material; no usable transcript at all while speech present → material.
    assert r._material_incomplete(crashed=1, unresolved=0, transcribed=23) is True
    assert r._material_incomplete(crashed=0, unresolved=5, transcribed=0) is True
    # all-silence recording (no crashes, nothing unresolved) → not material.
    assert r._material_incomplete(crashed=0, unresolved=0, transcribed=0) is False


def test_engine_from_label_strips_recovery_suffix():
    from backend.infrastructure.model_manager import _engine_from_label
    assert _engine_from_label("asr:whisper_turbo:recovery") == "whisper_turbo"
    assert _engine_from_label("asr:whisper_large_v3") == "whisper_large_v3"
    assert _engine_from_label("indic_core:gen16") == "indic_core"
    assert _engine_from_label("translate") is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("asr recovery tests OK")
