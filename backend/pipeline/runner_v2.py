"""V2 pipeline orchestrator (spec §6) — dormant behind the version flag.

Flow: ingest -> preprocess (denoise per ASR_V2_AUDIO_CLEANUP, default OFF) -> VAD no-speech
gate -> acoustic diarization -> recording/speaker language profile -> speaker-aware chunking
-> per-chunk segment-LID -> language-aware ASR router (walk candidates with the quality
validator + one retry) -> native assembly -> translation router (held-constant Qwen for now)
-> call-level role resolution -> talk-stats. Produces a V1-COMPATIBLE result dict (so the
existing public API / webhook / admin need no change) plus additive V2 fields.

Not wired into jobs.py — invoked only when a caller explicitly selects V2 (shadow/bench).
Reuses V1 ingest/preprocess/vad/assemble (don't rewrite working components). Heavy deps are
imported lazily so importing this module never requires GPU libraries.
"""
from __future__ import annotations

import logging
import time

from ..config import ASR_V2_AUDIO_CLEANUP, DATA_DIR, MIN_SPEECH_SECONDS, VAD_GATE_ENABLED
from . import assemble, ingest, preprocess, vad
from .speaker_chunker import chunk_speakers

log = logging.getLogger(__name__)
_SR = 16000
STAGES = ["Ingesting", "Preprocessing", "Checking speech", "Diarizing",
          "Profiling language", "Chunking", "Transcribing", "Translating", "Assembling"]

_lid = None   # SpeechBrain detector cached across calls
# Rough per-engine load VRAM estimates (MB) for the gpu_slot free-VRAM gate; conservative.
_VRAM_EST = {"indic_core": 4000, "indic_flex": 4000,
             "whisper_large_v3": 4000, "whisper_turbo": 2500}


def _get_lid():
    global _lid
    if _lid is None:
        from ..engines.language.speechbrain_lid import SpeechBrainLID
        d = SpeechBrainLID()
        d.load()
        _lid = d
    return _lid


def _slice(waveform, start_s, end_s):
    return waveform[int(start_s * _SR):int(end_s * _SR)]


def _transcribe_chunk(chunk_audio, seg_lang, duration_s):
    """Walk the router's candidates: transcribe, validate, accept on ok/last, else retry the
    next engine (one real retry). Returns (ASRResult-or-None, chosen_engine, attempts).
    Engines are acquired via the model manager (bounded residency) and run under the GPU
    slot (serialized, VRAM-gated so production isn't starved)."""
    from ..engines.asr.base import TranscribeOptions
    from ..engines.asr.quality_validator import validate
    from ..engines.asr.router import route
    from ..infrastructure import model_manager
    from ..infrastructure.gpu_scheduler import gpu_slot

    candidates = route(seg_lang)
    attempts = []
    best = None
    for name in candidates[:2]:                 # primary + one fallback (bounded retry)
        # Gate full model VRAM only when it isn't already resident; an already-loaded engine
        # just needs a small inference working set. Load + inference both happen under the
        # slot so they're serialized and the free-VRAM wait actually runs (protects prod).
        newly = name not in model_manager.resident()
        est = (_VRAM_EST.get(name, 4000) if newly else 400)
        try:
            with gpu_slot(est_vram_mb=est, label=f"asr:{name}"):
                eng = model_manager.get_asr(name)
                if eng is None:
                    attempts.append({"engine": name, "status": "unavailable"})
                    continue
                res = eng.transcribe(chunk_audio, TranscribeOptions(language=seg_lang, task="transcribe"))
        except Exception as e:
            attempts.append({"engine": name, "status": f"error:{type(e).__name__}"})
            continue
        v = validate(res.native_text, expected_lang=seg_lang, detected_lang=res.language,
                     duration_s=duration_s, had_speech=True)
        attempts.append({"engine": name, "status": v.status, "retry_reason": v.retry_reason})
        if best is None:
            best = (res, name, v)
        if v.status == "ok":
            return res, name, attempts
    if best is not None:                        # nothing passed clean -> keep the first result
        return best[0], best[1], attempts
    return None, None, attempts


def transcribe_only_v2(src, language=None, speakers=None, target_language="English",
                       on_stage=None, on_progress=None, work_id=None,
                       tenant_allows_cloud=False) -> dict:
    import numpy as np  # noqa: F401  (ensures numpy present; preprocess returns ndarray)

    from ..infrastructure.perf import Perf
    perf = Perf()
    _prev = {"name": None}

    def stage(n):
        if _prev["name"]:
            perf.mark(_prev["name"])     # close out the previous stage with its real duration
        _prev["name"] = n
        if on_stage:
            on_stage(n)

    t0 = time.time()
    timings = {}

    stage("Ingesting")
    audio_path = ingest.resolve_input(src)

    stage("Preprocessing")
    meta = preprocess.probe(audio_path)
    work_dir = DATA_DIR / (work_id or audio_path.stem)
    wav = preprocess.to_wav(audio_path, work_dir / "audio16k.wav", clean=ASR_V2_AUDIO_CLEANUP)
    waveform, sr = preprocess.load_waveform(wav)
    duration = meta.get("duration", len(waveform) / _SR) or (len(waveform) / _SR)

    if VAD_GATE_ENABLED:
        stage("Checking speech")
        speech_sec, speech_segs = vad.speech_stats(waveform, sr)
        if speech_sec < MIN_SPEECH_SECONDS:
            return _no_speech_result(audio_path, duration, speech_sec, t0)

    stage("Diarizing")
    _t = time.time()
    from ..engines.speaker.diarization import diarize as v2_diarize
    diar = v2_diarize(waveform, sr, num_speakers=speakers)
    timings["diarize"] = round(time.time() - _t, 1)

    stage("Profiling language")
    _t = time.time()
    detector = _get_lid()
    from ..engines.language.language_profile import build_recording_profile, segment_language
    speech_intervals = [(s["start"], s["end"]) for s in diar.segments]
    profile = build_recording_profile(detector, waveform, speech_intervals, diar.segments)
    timings["language_profile"] = round(time.time() - _t, 1)

    stage("Chunking")
    chunks = chunk_speakers(diar.segments, duration)

    stage("Transcribing")
    _t = time.time()
    turns = []
    model_attempts = []
    for ch in chunks:
        audio = _slice(waveform, ch.start, ch.end)
        seg_lang = (language or segment_language(detector, audio, profile=profile,
                                                 speaker=ch.speaker).code)
        res, engine, attempts = _transcribe_chunk(audio, seg_lang, ch.end - ch.start)
        model_attempts.append({"chunk": ch.chunk_id, "attempts": attempts})
        text = res.native_text if res else ""
        warns = (res.warnings if res else []) + (["all_engines_failed"] if res is None else [])
        turns.append({"speaker": ch.speaker, "start": ch.start, "end": ch.end,
                      "text": text, "text_translated": "",
                      "language": (res.language if res else seg_lang),
                      "asr_engine": engine, "timestamp_source": "audio_chunk",
                      "has_overlap": ch.has_overlap, "quality_warnings": warns})
    timings["transcribe"] = round(time.time() - _t, 1)

    stage("Translating")
    _t = time.time()
    _translate_turns(turns)
    timings["translate"] = round(time.time() - _t, 1)

    stage("Assembling")
    from ..engines.speaker.role_resolver import resolve_roles
    role_info = resolve_roles(turns, speakers=diar.speakers)
    roles_map = role_info["speakerRoles"]
    for t in turns:
        t["role"] = roles_map.get(t["speaker"], "UNKNOWN")

    stats = assemble.talk_stats(
        [{"start": s["start"], "end": s["end"], "speaker": s["speaker"]} for s in diar.segments],
        duration)

    if _prev["name"]:
        perf.mark(_prev["name"])          # close the final stage
    performance = perf.finalize(duration)

    full_text = " ".join(t["text"] for t in turns if t["text"]).strip()
    full_text_tr = " ".join(t["text_translated"] for t in turns if t["text_translated"]).strip()

    result = {
        "input": str(audio_path), "filename": audio_path.name,
        "language": profile.primary, "language_probability": None,
        "target_language": target_language,
        "duration_seconds": round(duration, 1),
        "stats": stats, "roles": roles_map, "turns": turns,
        "full_text": full_text, "full_text_translated": full_text_tr,
        "summary": {}, "analytics": {},
        "elapsed_seconds": round(time.time() - t0, 1),
        # --- additive V2 fields (ignored by V1 consumers) ---
        "pipeline_version": "v2",
        "language_profile": {"primary": profile.primary, "detected": profile.detected,
                             "is_multilingual": profile.is_multilingual,
                             "speaker_languages": profile.speaker_languages},
        "speakers": diar.speakers, "overlapping_speech": diar.overlapping_speech,
        "role_assignment_source": role_info["assignmentSource"],
        "model_attempts": model_attempts,
        "performance": performance,
        "params": {"pipeline": "v2", "audio_cleanup": ASR_V2_AUDIO_CLEANUP,
                   "stage_timings": timings, "target_language": target_language},
    }

    # Local-first Gemini fallback (spec §26): escalate ONLY if local quality is insufficient
    # AND the tenant permits cloud AND quota remains. Off unless GEMINI_ROUTING_MODE opts in.
    from .gemini_fallback import escalate, should_escalate
    esc, reason = should_escalate(result, tenant_allows_cloud=tenant_allows_cloud)
    result["gemini_decision"] = {"escalated": esc, "reason": reason}
    if esc:
        g = escalate(src, duration)
        if g is not None:
            g["pipeline_version"] = "v2+gemini"
            g["gemini_decision"] = {"escalated": True, "reason": reason}
            return g
        result["gemini_decision"]["reason"] = reason + "+gemini_unavailable"
    return result


def _translate_turns(turns):
    """Attach text_translated via the translation router (held-constant Qwen). English
    turns pass through. Failures leave text_translated empty with a turn warning."""
    from ..engines.translation.base import TranslationItem
    from ..engines.translation.router import translate_items
    items, idx = [], []
    for i, t in enumerate(turns):
        if t["text"].strip():
            items.append(TranslationItem(i=len(items), text=t["text"],
                                         src_lang=(t.get("language") or "ml"), speaker=t["speaker"]))
            idx.append(i)
    if not items:
        return
    try:
        out = {o.i: o for o in translate_items(items, tgt_lang="en")}
        for j, ti in enumerate(idx):
            o = out.get(j)
            turns[ti]["text_translated"] = o.text if o else ""
            if o and o.warnings:
                turns[ti]["quality_warnings"].append("translation_partial")
    except Exception as e:
        for ti in idx:
            turns[ti]["quality_warnings"].append(f"translation_failed:{type(e).__name__}")


def _no_speech_result(audio_path, duration, speech_sec, t0) -> dict:
    return {
        "input": str(audio_path), "filename": audio_path.name,
        "language": None, "language_probability": 0.0, "target_language": None,
        "duration_seconds": round(duration, 1),
        "stats": {"duration_seconds": round(duration, 1), "speech_seconds": round(speech_sec, 1),
                  "silence_seconds": round(max(0.0, duration - speech_sec), 1),
                  "num_speakers": 0, "per_speaker": {}},
        "roles": {}, "turns": [], "full_text": "", "full_text_translated": "",
        "summary": {}, "analytics": {}, "no_speech": True, "speech_seconds": round(speech_sec, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
        "pipeline_version": "v2", "params": {"pipeline": "v2", "vad_gate": True},
    }
