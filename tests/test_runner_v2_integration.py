"""Mocked end-to-end tests for transcribe_only_v2 (P1-10).

Every heavy dependency (ingest/preprocess/VAD/diarization/LID/ASR/translation/roles/GPU) is
patched, so these run on CPU with NO models, NO GPU, NO network. They exercise the
orchestration's control flow + the V1-compatible output contract, and assert that no path
can invoke Gemini or production Ollama.
"""
import contextlib
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")   # satisfy the V2 ollama guard

# Stub native/third-party deps that preprocess/vad/config import at module load, so these
# CPU-only tests run on any machine (the real deps live in requirements-v2.txt / the box
# image). Every function that would USE them is mock-patched below, so the stubs are inert.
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

from backend.pipeline import runner_v2
from backend.engines.speaker.diarization import DiarResult
from backend.engines.language.base import LanguageProfile, LanguageResult


def _res(native, lang="ml", warnings=None):
    r = types.SimpleNamespace(native_text=native, language=lang, warnings=warnings or [],
                              model_revision=None, model_name="fake", inference_seconds=0.1,
                              segments=None, timestamp_source="audio_chunk", language_scores=None,
                              quality={})
    return r


@contextlib.contextmanager
def _patched(*, diar=None, diar_raises=False, lid_raises=False, seg_lang="ml",
             chunk_fn=None, translate_fn=None, roles=None, roles_raises=False,
             gpu_reject=False, speech_sec=30.0):
    diar = diar or DiarResult(speakers=["SPEAKER_00", "SPEAKER_01"],
                              segments=[{"speaker": "SPEAKER_00", "start": 0.0, "end": 8.0},
                                        {"speaker": "SPEAKER_01", "start": 8.2, "end": 16.0}],
                              overlapping_speech=[])

    def _diar(*a, **k):
        if diar_raises:
            raise RuntimeError("no HF_TOKEN")
        return diar

    def _lid():
        if lid_raises:
            raise RuntimeError("speechbrain load failed")
        return object()

    def _chunk(audio, lang, dur, alt_langs=None, force_language=True):
        return (chunk_fn or (lambda: (_res(" നമസ്കാരം"), "indic_core",
                [{"engine": "indic_core", "status": "ok"}])))()

    def _translate(turns, fallback_admit=None, default_lang=None):   # runner passes fallback admitter + default src lang
        if translate_fn:
            translate_fn(turns)
        else:
            for t in turns:
                t["text_translated"] = "hello" if t["text"] else ""

    def _resolve(turns, speakers=None):
        if roles_raises:
            raise RuntimeError("ollama down")
        return {"speakerRoles": roles if roles is not None
                else {"SPEAKER_00": "AGENT", "SPEAKER_01": "CUSTOMER"},
                "assignmentSource": "llm_inferred", "confidence": None}

    @contextlib.contextmanager
    def _slot(*a, **k):
        if gpu_reject:
            from backend.infrastructure.gpu_scheduler import GpuAdmissionError
            raise GpuAdmissionError("rejected (test)")
        yield

    prof = LanguageProfile(primary="ml", detected=["ml", "en"], is_multilingual=False,
                           speaker_languages={})
    with mock.patch("backend.pipeline.ingest.resolve_input", return_value=Path("/tmp/x.wav")), \
         mock.patch("backend.pipeline.preprocess.probe", return_value={"duration": 16.0}), \
         mock.patch("backend.pipeline.preprocess.to_wav", return_value=Path("/tmp/x16.wav")), \
         mock.patch("backend.pipeline.preprocess.load_waveform", return_value=([0.0] * (16000 * 16), 16000)), \
         mock.patch("backend.pipeline.vad.speech_stats", return_value=(speech_sec, 5)), \
         mock.patch("backend.engines.speaker.diarization.diarize", side_effect=_diar), \
         mock.patch("backend.pipeline.runner_v2._get_lid", side_effect=_lid), \
         mock.patch("backend.engines.language.language_profile.build_recording_profile", return_value=prof), \
         mock.patch("backend.engines.language.language_profile.segment_language",
                    return_value=LanguageResult(code=seg_lang)), \
         mock.patch("backend.pipeline.runner_v2._transcribe_chunk", side_effect=_chunk), \
         mock.patch("backend.pipeline.runner_v2._translate_turns", side_effect=_translate), \
         mock.patch("backend.engines.speaker.role_resolver.resolve_roles", side_effect=_resolve), \
         mock.patch("backend.engines._env.ollama_incremental_est_mb", return_value=(5600, "test")), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", _slot):
        yield


def _run(**kw):
    with _patched(**kw):
        return runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t")


# ---- cases ----
def test_success_malayalam():
    r = _run()
    assert r["pipeline_version"] == "v2"
    assert r["full_text"] and r["turns"]
    assert r["roles"] == {"agent": "SPEAKER_00", "customer": "SPEAKER_01"}   # V1 shape
    assert r["speaker_roles"]["SPEAKER_00"] == "AGENT"                        # rich map


def test_success_english():
    r = _run(seg_lang="en", chunk_fn=lambda: (_res("hello how are you", "en"), "whisper_turbo",
                                              [{"engine": "whisper_turbo", "status": "ok"}]))
    assert r["turns"][0]["language"] == "en"


def test_unknown_language():
    r = _run(seg_lang="unknown", chunk_fn=lambda: (_res("...", "unknown"), "whisper_large_v3", []))
    assert r["language"] == "ml"   # profile primary still ml here; routing used seg_lang


def test_lid_failure_graceful():
    r = _run(lid_raises=True)
    assert any(w.startswith("lid_failed") for w in r["warnings"])
    assert r["full_text"]          # still transcribes


def test_diarization_failure_graceful():
    r = _run(diar_raises=True)
    assert any(w.startswith("diarization_failed") for w in r["warnings"])
    assert r["speaker_attribution_available"] is False
    assert r["role_assignment_source"] == "diarization_unavailable"
    assert r["roles"] == {}        # no invented roles
    assert r["full_text"]          # native transcript still produced


def test_primary_asr_failure_all_engines():
    r = _run(chunk_fn=lambda: (None, None, [{"engine": "indic_core", "status": "error:X"}]))
    assert r["turns"][0]["text"] == ""
    assert "all_engines_failed" in r["turns"][0]["quality_warnings"]


def test_wrong_script_warning_surfaced():
    r = _run(chunk_fn=lambda: (_res("sir hello", "ml", ["latin_dominant_for_ml"]), "whisper_large_v3",
                               [{"engine": "indic_core", "status": "retry_recommended",
                                 "retry_reason": "script_mismatch"}]))
    assert "latin_dominant_for_ml" in r["turns"][0]["quality_warnings"]


def test_translation_failure_keeps_native():
    def _boom(turns):
        for t in turns:
            t["quality_warnings"].append("translation_failed:RuntimeError")
    r = _run(translate_fn=_boom)
    # A (E1): native is preserved INTERNALLY (text_native); the delivered English `text` is blank on a
    # failed translation — we never substitute untranslated native into the English output.
    assert r["turns"][0]["text_native"]          # native preserved internally
    assert r["turns"][0]["text"] == ""           # delivered English blank (no native fallback)
    assert r["full_text_native"]                 # native join preserved internally
    assert r["full_text_translated"] == ""       # translation empty, not fabricated
    assert r["full_text"] == ""                  # delivered English empty, not native


def test_role_resolution_failure_unknown():
    r = _run(roles_raises=True)
    assert all(t["role"] == "UNKNOWN" for t in r["turns"])


def test_gpu_admission_rejection_is_fatal_for_stage():
    # a stage-level admission rejection (diarization) must raise, not silently proceed
    from backend.infrastructure.gpu_scheduler import GpuAdmissionError
    try:
        _run(gpu_reject=True)
        assert False, "expected GpuAdmissionError"
    except GpuAdmissionError:
        pass


def test_no_speech_response():
    r = _run(speech_sec=0.1)
    assert r.get("no_speech") is True and r["turns"] == []


def test_v1_compatible_serialization():
    # the V2 result must flow through the V1 public serializer with roles resolving correctly AND
    # with V1-compatible EXTERNAL speaker labels (P0 compat): internal diarization ids never leak.
    import re

    from backend import public
    r = _run()
    job = {"id": "t", "status": "done", "result": r}
    pub = public.public_result(job)
    sw = pub["speaker_wise"]
    assert sw and sw[0]["role"] in ("agent", "customer")   # NOT null — contract holds
    # roles + every external speaker identity are V1 display labels, not SPEAKER_00/01
    assert pub["roles"] == {"agent": "Agent", "customer": "Customer"}, pub["roles"]
    assert sw[0]["speaker"] == ("Agent" if sw[0]["role"] == "agent" else "Customer")
    assert set(pub["speakers"]) <= {"Agent", "Customer"}, pub["speakers"]
    blob = str(pub["roles"]) + str(list(pub["speakers"])) + str([t["speaker"] for t in sw])
    assert not re.search(r"SPEAKER_?\d", blob), f"no internal id may leak: {blob}"


def test_registry_populated_by_importing_runner():
    # regression: importing runner_v2 must populate the ASR registry via adapter registration
    # side effects (the empty-registry bug that made every transcript come back empty).
    from backend.engines.asr import registry
    names = set(registry.available_names())
    assert {"whisper_turbo", "whisper_large_v3", "indic_core", "indic_flex"} <= names, names


def test_no_gemini_or_prod_ollama_invoked():
    # the whole V2 module graph must contain no gemini import and no prod-ollama default
    import backend.pipeline.runner_v2 as rv
    src = Path(rv.__file__).read_text()
    # no executable gemini path (an explanatory comment with the word "Gemini" is fine)
    assert "gemini_fallback" not in src and "gemini_client" not in src and "gemini_quota" not in src
    import_lines = [ln for ln in src.splitlines() if ln.strip().startswith(("import ", "from "))]
    assert not any("gemini" in ln.lower() for ln in import_lines)
    # runner never hardcodes an ollama endpoint (host comes from the guarded _env)
    assert "11434" not in src


# ---- P0.18 follow-up: completeness through ACTUAL result construction (transcribe_only_v2) ----
def _diar_n(n):
    segs = [{"speaker": "S%d" % (i % 2), "start": float(i * 4), "end": float(i * 4 + 3)} for i in range(n)]
    return DiarResult(speakers=["S0", "S1"], segments=segs, overlapping_speech=[])


def _seq(outcomes):
    st = {"i": 0}
    def fn():
        o = outcomes[min(st["i"], len(outcomes) - 1)]
        st["i"] += 1
        return o
    return fn


def _transcribed():
    return (_res("some native text"), "indic_core", [{"engine": "indic_core", "status": "ok"}])
def _unresolved():                                   # clean engine run, empty text
    return (_res(""), "indic_core", [{"engine": "indic_core", "status": "retry_recommended"}])
def _crashed():                                      # no clean execution
    return (None, None, [{"engine": "whisper_large_v3", "status": "error:IndexError"}])
def _admission():
    return (None, None, [{"engine": "whisper_large_v3", "status": "gpu_admission_rejected"}])


def test_complete_four_turn_recording_is_complete():
    r = _run(diar=_diar_n(4), chunk_fn=_seq([_transcribed()] * 4), speech_sec=30.0)
    assert len(r["turns"]) == 4
    assert r["transcription"]["complete"] is True
    assert r["transcription"]["transcribed_chunks"] == 4 and r["transcription"]["failed_chunks"] == 0
    assert "transcription_incomplete" not in r["warnings"]


def test_isolated_ambiguous_empty_is_complete_with_warning():
    r = _run(diar=_diar_n(4),
             chunk_fn=_seq([_transcribed(), _transcribed(), _transcribed(), _unresolved()]), speech_sec=30.0)
    assert r["transcription"]["complete"] is True                      # the 2/24-style case
    assert r["transcription"]["unresolved_chunks"] == 1
    assert "transcription_ambiguous_empty" in r["warnings"]


def test_one_transcribed_many_unresolved_is_incomplete():
    r = _run(diar=_diar_n(24), chunk_fn=_seq([_transcribed()] + [_unresolved() for _ in range(23)]),
             speech_sec=30.0)
    assert r["transcription"]["transcribed_chunks"] == 1 and r["transcription"]["unresolved_chunks"] == 23
    assert r["transcription"]["complete"] is False
    assert "transcription_incomplete" in r["warnings"]


def test_equal_unresolved_and_transcribed_is_incomplete():
    r = _run(diar=_diar_n(4),
             chunk_fn=_seq([_transcribed(), _transcribed(), _unresolved(), _unresolved()]), speech_sec=30.0)
    assert r["transcription"]["complete"] is False                     # unresolved >= transcribed (50%)


def _second_look(outcomes):
    """A call that only the ring-safe detector let through (V2_RING_SAFE_VAD)."""
    from backend import config
    with mock.patch.object(config, "V2_RING_SAFE_VAD", True), \
         mock.patch("backend.pipeline.vad.ring_safe_speech", return_value=([(0.0, 16.0)], {"speech_seconds": 5.0})), \
         mock.patch("backend.pipeline.runner_v2._classify_empty_chunk",
                    side_effect=lambda sec, att: "crashed" if att and att[0]["status"].startswith("error") else "unresolved"):
        return _run(diar=_diar_n(len(outcomes)), chunk_fn=_seq(outcomes), speech_sec=0.1)


def test_second_look_unreadable_speech_is_not_a_failure():
    r = _second_look([_transcribed(), _unresolved(), _unresolved()])
    assert r["transcription"]["complete"] is True and not r.get("no_speech"), r["transcription"]
    assert "transcription_ambiguous_empty" in r["warnings"] and "transcription_incomplete" not in r["warnings"]
    r = _second_look([_unresolved(), _unresolved()])
    assert r["no_speech"] is True and r["speech_check"]["verdict"] == "uncertain" and r["transcription"]["complete"] is True


def test_second_look_engine_crash_is_still_a_failure():
    assert _second_look([_transcribed(), _crashed()])["transcription"]["complete"] is False


def test_all_crashed_speech_is_incomplete():
    r = _run(diar=_diar_n(3), chunk_fn=_seq([_crashed(), _crashed(), _crashed()]), speech_sec=30.0)
    assert r["transcription"]["complete"] is False
    assert r["transcription"]["failed_chunks"] == 3


def test_admission_refusal_raises_for_delayed_retry():
    from backend.infrastructure.gpu_scheduler import GpuAdmissionError
    try:
        _run(diar=_diar_n(2), chunk_fn=_seq([_transcribed(), _admission()]), speech_sec=30.0)
        assert False, "expected GpuAdmissionError (→ bounded delayed retry)"
    except GpuAdmissionError:
        pass


def test_admission_exhausted_completes_and_gates_isolated():
    # P0.18 defect 1: on the LAST allowed attempt (allow_admission_retry=False) the runner does NOT raise;
    # the admission chunk becomes unresolved and the completeness safeguard decides. 3 transcribed + 1
    # admission → isolated → complete=True with warnings; native preserved.
    with _patched(diar=_diar_n(4),
                  chunk_fn=_seq([_transcribed(), _transcribed(), _transcribed(), _admission()]),
                  speech_sec=30.0):
        res = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", allow_admission_retry=False)
    assert res["transcription"]["complete"] is True
    assert res["transcription"]["unresolved_chunks"] == 1
    assert any("asr_admission_retry_exhausted" in t["quality_warnings"] for t in res["turns"])
    assert res["turns"][0]["text"]                       # native preserved


def test_admission_exhausted_material_is_incomplete():
    # 1 transcribed + 3 admission(exhausted→unresolved) → unresolved >= transcribed → materially incomplete.
    with _patched(diar=_diar_n(4),
                  chunk_fn=_seq([_transcribed(), _admission(), _admission(), _admission()]),
                  speech_sec=30.0):
        res = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t", allow_admission_retry=False)
    assert res["transcription"]["complete"] is False


def test_successful_retry_completes_normally():
    # a re-run (the retry) that transcribes everything completes with no incompleteness warning.
    r = _run(diar=_diar_n(4), chunk_fn=_seq([_transcribed()] * 4), speech_sec=30.0)
    assert r["transcription"]["complete"] is True
    assert not any(w.startswith("transcription_") for w in r["warnings"])


def test_completeness_exposed_in_public_and_webhook():
    import backend.public as public
    r = _run(diar=_diar_n(4),
             chunk_fn=_seq([_transcribed(), _transcribed(), _transcribed(), _unresolved()]), speech_sec=30.0)
    job = {"id": "j1", "status": "done", "stage": "Done", "result": r}
    pub = public.public_result(job)
    assert pub["completeness"]["transcription"]["complete"] is True
    assert pub["completeness"]["transcription"]["unresolved_chunks"] == 1
    assert "transcription_ambiguous_empty" in pub["warnings"]
    wh = public.webhook_result(job)                   # camelCased contract with rhymecall
    assert wh["completeness"]["transcription"]["unresolvedChunks"] == 1
    assert wh["completeness"]["transcription"]["complete"] is True


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("runner_v2 integration tests OK")
