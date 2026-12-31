"""M1 + readiness: run EVERY candidate arm A–E through the ACTUAL transcribe_only_v2 pipeline with
stand-in inference models. The chunker, LID backend selection, translation router/overrides and result
assembly are REAL; only the heavy inference boundaries (ingest/preprocess/VAD/diarization/Core-identify/
per-chunk ASR/translator network/role LLM/GPU) are stubbed.

This catches what per-component unit tests miss: arms C/D/E crashed in the real runner because the
playground chunker received a speech-segment COUNT instead of intervals (M1). Each arm also asserts its
intended configuration is GENUINELY ACTIVATED — the real chunker for its mode ran, the real LID backend
class was built, and the real translator for its arm was invoked. No GPU/model/network."""
import contextlib
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")

if "dotenv" not in sys.modules:          # the only import-time dep we must satisfy on a bare CPU box
    _d = types.ModuleType("dotenv"); _d.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = _d

import numpy as np  # noqa: E402 (real numpy — chunker energy + LID need it)
from backend import config  # noqa: E402
from backend.pipeline import runner_v2  # noqa: E402
from backend.engines.speaker.diarization import DiarResult  # noqa: E402
from backend.engines.language.base import LanguageProfile  # noqa: E402
from backend.engines.translation.base import TranslationOut  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# a 3-speaker call with natural pauses (so the chunker has real work), 40s of audio
DIAR = DiarResult(speakers=["S0", "S1", "S2"], overlapping_speech=[],
                  segments=[{"speaker": "S0", "start": 0.0, "end": 6.0},
                            {"speaker": "S1", "start": 6.5, "end": 12.0},
                            {"speaker": "S0", "start": 12.3, "end": 18.0},
                            {"speaker": "S2", "start": 18.4, "end": 25.0},
                            {"speaker": "S1", "start": 25.2, "end": 31.0},
                            {"speaker": "S0", "start": 31.5, "end": 39.0}])
SPEECH = [(s["start"], s["end"]) for s in DIAR.segments]      # real VAD-style intervals (seconds)
WAVE = np.zeros(16000 * 40, dtype="float32")


class _FakeCoreModel:                  # stand-in Core MODEL object: identify is a METHOD (Box-verified)
    def identify(self, audio, topk=5, allowed_langs=None):
        return ("ml", 0.88)            # confident Malayalam, in-candidate


class _FakeCore:                       # stand-in Indic-Core ENGINE wrapper (exposes the model as ._asr)
    def __init__(self):
        self._asr = _FakeCoreModel()


@contextlib.contextmanager
def _patched(spy):
    prof = LanguageProfile(primary="ml", detected=["ml", "en"], is_multilingual=True,
                           speaker_languages={"S0": ["ml"], "S1": ["ml"], "S2": ["ml"]})

    def _chunk(audio, lang, dur, alt_langs=None, force_language=True):
        spy.setdefault("asr_langs", []).append(lang)
        native = "hello world" if lang == "en" else "നമസ്കാരം"
        r = types.SimpleNamespace(native_text=native, language=lang, warnings=[], model_revision=None,
                                  model_name="stub", inference_seconds=0.01, segments=None,
                                  timestamp_source="audio_chunk", language_scores=None, quality={})
        return (r, "indic_core", [{"engine": "indic_core", "status": "ok"}])

    def _oqt(self, items, tgt_lang="en"):
        spy["translator"] = "ollama_qwen"
        return [TranslationOut(i=it.i, text="hello", engine="ollama_qwen") for it in items]

    def _it2(self, items, tgt_lang="en"):
        spy["translator"] = "indictrans2"
        return [TranslationOut(i=it.i, text="hello", engine="indictrans2") for it in items]

    def _resolve(turns, speakers=None):
        return {"speakerRoles": {"S0": "AGENT", "S1": "CUSTOMER", "S2": "OTHER"},
                "assignmentSource": "llm_inferred", "confidence": None}

    @contextlib.contextmanager
    def _slot(*a, **k):
        yield

    # LID backend: wrap the REAL _get_lid so we record which detector class each arm built, with the
    # heavy model loads stubbed (SpeechBrain not installed; Core shares the resident model).
    real_get_lid = runner_v2._get_lid
    def _spy_get_lid(backend=None):
        from backend.engines.language import core_lid, speechbrain_lid
        with mock.patch.object(core_lid.CoreLID, "load", lambda s: setattr(s, "_asr", _FakeCoreModel())), \
             mock.patch.object(speechbrain_lid.SpeechBrainLID, "load", lambda s: None), \
             mock.patch.object(speechbrain_lid.SpeechBrainLID, "detect",
                               lambda s, a: __import__("backend.engines.language.base", fromlist=["LanguageResult"]).LanguageResult(code="ml", source="lid")):
            d = real_get_lid(backend)
            spy.setdefault("lid", []).append(d.__class__.__name__)
            return d

    chunk_spy = {"speaker_v2": 0, "playground": 0}
    from backend.pipeline import speaker_chunker as sc
    real_v2, real_pg = sc.chunk_speakers, sc.chunk_speakers_playground
    def _spy_v2(*a, **k):
        chunk_spy["speaker_v2"] += 1; return real_v2(*a, **k)
    def _spy_pg(*a, **k):
        chunk_spy["playground"] += 1
        ck(not isinstance(k.get("speech_segments"), int), "M1: chunker must receive intervals, not a count")
        return real_pg(*a, **k)
    spy["chunk_calls"] = chunk_spy

    from backend.engines.translation import ollama_translator, indictrans2 as it2mod
    with mock.patch("backend.pipeline.ingest.resolve_input", return_value=Path("/tmp/x.wav")), \
         mock.patch("backend.pipeline.preprocess.probe", return_value={"duration": 40.0}), \
         mock.patch("backend.pipeline.preprocess.to_wav", return_value=Path("/tmp/x16.wav")), \
         mock.patch("backend.pipeline.preprocess.load_waveform", return_value=(WAVE, 16000)), \
         mock.patch("backend.pipeline.vad.speech_stats", return_value=(40.0, len(SPEECH))), \
         mock.patch("backend.pipeline.vad.speech_intervals", return_value=SPEECH), \
         mock.patch("backend.engines.speaker.diarization.diarize", return_value=DIAR), \
         mock.patch("backend.pipeline.runner_v2._get_lid", side_effect=_spy_get_lid), \
         mock.patch("backend.engines.language.language_profile.build_recording_profile", return_value=prof), \
         mock.patch("backend.pipeline.runner_v2.chunk_speakers", side_effect=_spy_v2), \
         mock.patch("backend.pipeline.speaker_chunker.chunk_speakers_playground", side_effect=_spy_pg), \
         mock.patch("backend.pipeline.runner_v2._transcribe_chunk", side_effect=_chunk), \
         mock.patch.object(ollama_translator.OllamaTranslator, "translate", _oqt), \
         mock.patch.object(it2mod.IndicTrans2Translator, "translate", _it2), \
         mock.patch("backend.engines.translation.indictrans2.IndicTrans2Translator.load", lambda s: None), \
         mock.patch("backend.engines.speaker.role_resolver.resolve_roles", side_effect=_resolve), \
         mock.patch("backend.engines._env.ollama_incremental_est_mb", return_value=(5600, "test")), \
         mock.patch("backend.infrastructure.gpu_scheduler.gpu_slot", _slot):
        yield


def _run_arm(arm):
    spy = {}
    saved = config.V2_CANDIDATE
    config.V2_CANDIDATE = arm
    runner_v2._lid_cache.clear()
    try:
        with _patched(spy):
            r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id=f"arm{arm}",
                                             target_language="English")
    finally:
        config.V2_CANDIDATE = saved
        runner_v2._lid_cache.clear()
    return r, spy


# (chunk_mode, LID class, translator ENGINE name the router invokes for non-English)
_EXPECT = {"A": ("speaker_v2", "SpeechBrainLID", "ollama_qwen"),
           "B": ("speaker_v2", "CoreLID", "ollama_qwen"),
           "C": ("playground", "SpeechBrainLID", "ollama_qwen"),
           "D": ("playground", "CoreLID", "ollama_qwen"),
           "E": ("playground", "CoreLID", "indictrans2")}


def _check_arm(arm):
    chunk_mode, lid_cls, translator = _EXPECT[arm]
    r, spy = _run_arm(arm)
    # 1. it RAN end-to-end and produced a valid V1-compatible result
    ck(r["pipeline_version"] == "v2" and r["turns"] and r["full_text"], f"arm {arm}: no result")
    ck(r["v2_config"]["candidate"] == arm, f"arm {arm}: config echo wrong")
    # 2. the intended CHUNKER genuinely ran (and, for playground, received intervals not a count — M1)
    ck(spy["chunk_calls"][chunk_mode] >= 1, f"arm {arm}: {chunk_mode} chunker did not run: {spy['chunk_calls']}")
    other = "playground" if chunk_mode == "speaker_v2" else "speaker_v2"
    ck(spy["chunk_calls"][other] == 0, f"arm {arm}: wrong chunker ran: {spy['chunk_calls']}")
    # 3. the intended LID backend class was genuinely built
    ck(lid_cls in (spy.get("lid") or []), f"arm {arm}: LID backend not {lid_cls}: {spy.get('lid')}")
    ck(all(d["lid_backend"] == ("core" if lid_cls == "CoreLID" else "speechbrain")
           for d in r["language_decisions"]), f"arm {arm}: diagnostics backend mismatch")
    # 3b. N1 regression — verify ACTUAL engine selection, not just the flag. For Core-LID arms the detector
    # must actually ANSWER (source=core, real code) and route to Core — never silently fall through to
    # Whisper (the N1 symptom was unknown→whisper_large_v3 on every chunk).
    if lid_cls == "CoreLID":
        core_ans = [d for d in r["language_decisions"] if d["detection_source"] == "core" and d["code"] != "unknown"]
        ck(core_ans, f"arm {arm}: Core gave NO answers — would benchmark Whisper as Core (N1): {r['language_decisions'][:2]}")
        ck(all(d["engine"] == "indic_core" for d in core_ans),
           f"arm {arm}: Core-detected chunks did not route to Core: {[d['engine'] for d in core_ans][:3]}")
    # 4. the intended TRANSLATOR genuinely ran (real router + candidate-E override)
    ck(spy.get("translator") == translator, f"arm {arm}: translator was {spy.get('translator')}, want {translator}")
    return r, spy


def test_arm_A():
    _check_arm("A")
def test_arm_B():
    _check_arm("B")
def test_arm_C():
    _check_arm("C")
def test_arm_D():
    _check_arm("D")
def test_arm_E():
    _check_arm("E")


def test_default_equals_arm_A_behaviour():
    # no candidate selected → deployed defaults → speaker_v2 + speechbrain + qwen (A's shape)
    spy = {}
    saved = config.V2_CANDIDATE; config.V2_CANDIDATE = ""
    runner_v2._lid_cache.clear()
    try:
        with _patched(spy):
            r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="def", target_language="English")
    finally:
        config.V2_CANDIDATE = saved; runner_v2._lid_cache.clear()
    ck(spy["chunk_calls"]["speaker_v2"] >= 1 and spy["chunk_calls"]["playground"] == 0, "default uses speaker_v2")
    ck(r["v2_config"]["lid_backend"] == "speechbrain" and r["v2_config"]["translator"] == "qwen", "default A-shape")


def test_playground_arms_do_not_crash_on_intervals():
    # the exact M1 regression: C/D/E must complete without the 'int object is not iterable' crash
    for arm in ("C", "D", "E"):
        r, _ = _run_arm(arm)
        ck(r["turns"], f"arm {arm} produced no turns (M1 regression?)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("candidate A–E end-to-end tests OK")
