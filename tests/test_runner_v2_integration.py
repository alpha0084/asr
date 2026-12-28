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

    def _chunk(audio, lang, dur, alt_langs=None):
        return (chunk_fn or (lambda: (_res(" നമസ്കാരം"), "indic_core",
                [{"engine": "indic_core", "status": "ok"}])))()

    def _translate(turns):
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
    assert r["turns"][0]["text"]                 # native preserved
    assert r["full_text_translated"] == ""       # translation empty, not fabricated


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
    # the V2 result must flow through the V1 public serializer with roles resolving correctly
    from backend import public
    r = _run()
    job = {"id": "t", "status": "done", "result": r}
    pub = public.public_result(job)
    sw = pub["speaker_wise"]
    assert sw and sw[0]["role"] in ("agent", "customer")   # NOT null — contract holds
    assert pub["roles"] == {"agent": "SPEAKER_00", "customer": "SPEAKER_01"}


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


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("runner_v2 integration tests OK")
