"""Shared orchestration.

Split into stages so the web UI can run them on demand:
  transcribe_only()  -> speaker-wise transcript + full text (+ translation). No LLM QA.
  add_summary()      -> attach the conversation summary to an existing result.
  add_analytics()    -> attach the QA scorecard to an existing result.
  process()          -> all-in-one (used by the public API / CLI).
"""
import json
import time

import logging
import os

from .. import settings
from ..config import (AUDIO_CLEANUP, AUDIO_CLEANUP_FILTERS, DATA_DIR,
                      MIN_SPEECH_SECONDS, MIN_SPEECH_SEGMENTS, SPEAKER_PAUSE_GAP,
                      VAD_GATE_ENABLED)
from ..utils import fmt_ts, speaker_label
from . import (analyze, assemble, diarize, ingest, preprocess, refine_speakers,
               summarize, transcribe, translate, vad)

log = logging.getLogger(__name__)

# Stages for the first (transcribe) pass; summary/analytics run separately.
STAGES = ["Ingesting", "Preprocessing", "Transcribing", "Diarizing", "Assembling", "Translating"]


def _no_speech_result(audio_path, meta, speech_sec, model, spk_mode, t0) -> dict:
    """A completed transcript result for a recording the VAD gate found blank: empty transcript,
    flagged `no_speech` so the webhook/consumer can mark it skipped instead of transcribed.
    Same shape as a normal result so the status/webhook/admin paths need no special-casing."""
    dur = meta.get("duration", 0.0)
    return {
        "input": str(audio_path), "filename": audio_path.name,
        "language": None, "language_probability": 0.0, "target_language": None,
        "duration_seconds": dur,
        "stats": {"duration_seconds": round(dur, 1), "speech_seconds": round(speech_sec, 1),
                  "silence_seconds": round(max(0.0, dur - speech_sec), 1),
                  "num_speakers": 0, "per_speaker": {}},
        "roles": {}, "turns": [],
        "full_text": "", "full_text_translated": "",
        "summary": {}, "analytics": {},
        "no_speech": True, "speech_seconds": round(speech_sec, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
        "params": {"whisper_model": model, "speaker_mode": spk_mode, "vad_gate": True,
                   "min_speech_seconds": MIN_SPEECH_SECONDS},
    }


def transcribe_only(src, model=None, language=None, speakers=None,
                    target_language=None, on_stage=None, on_progress=None,
                    work_id=None) -> dict:
    """Ingest → preprocess → transcribe → diarize → assemble → translate.

    Returns speaker-wise turns + full text (+ translation). No summary/analytics.
    `work_id` (the job id) isolates each run's scratch dir so concurrent workers
    never collide, even on the same recording.
    """
    model = model or settings.whisper_model()
    spk_mode = settings.speaker_mode()
    target_language = (target_language or settings.default_target_language() or "").strip() or None

    def stage(name):
        if on_stage:
            on_stage(name)

    def progress(detail):
        if on_progress:
            on_progress(detail)

    t0 = time.time()
    timings: dict = {}  # per-stage wall seconds, for capacity profiling

    stage("Ingesting")
    audio_path = ingest.resolve_input(src)

    stage("Preprocessing")
    _t = time.time()
    meta = preprocess.probe(audio_path)
    work_dir = DATA_DIR / (work_id or audio_path.stem)
    wav = preprocess.to_wav(audio_path, work_dir / "audio16k.wav",
                            clean=AUDIO_CLEANUP, filters=AUDIO_CLEANUP_FILTERS)
    waveform, sr = preprocess.load_waveform(wav)
    timings["preprocess"] = round(time.time() - _t, 1)

    # No-speech gate: a blank / dead-air / voicemail recording has (almost) no speech, so a cheap
    # VAD pass skips the whole GPU pipeline for it instead of transcribing silence.
    if VAD_GATE_ENABLED:
        stage("Checking speech")
        speech_sec, speech_segs = vad.speech_stats(waveform, sr)
        if speech_sec < MIN_SPEECH_SECONDS or speech_segs < MIN_SPEECH_SEGMENTS:
            log.info("no-speech gate: %.2fs speech / %d segments (< %.1fs / %d) — skipping pipeline",
                     speech_sec, speech_segs, MIN_SPEECH_SECONDS, MIN_SPEECH_SEGMENTS)
            return _no_speech_result(audio_path, meta, speech_sec, model, spk_mode, t0)

    stage("Transcribing")
    _t = time.time()
    tr = transcribe.transcribe(
        waveform, sr, model_name=model, language=language,
        on_progress=lambda frac, cur, tot: progress(f"{fmt_ts(cur)} / {fmt_ts(tot)} ({int(frac*100)}%)"),
    )
    timings["transcribe"] = round(time.time() - _t, 1)

    stage("Diarizing")
    turns = None
    roles: dict = {}
    stats = None

    # Mode "llm": split the transcript into sentences and label each agent/customer
    # with the LLM. Finest splits (no acoustic dependency) but per-line labels can
    # wobble on garbled audio.
    if spk_mode == "llm":
        try:
            _t = time.time()
            relabelled = refine_speakers.llm_relabel(tr["segments"])
            timings["llm_relabel"] = round(time.time() - _t, 1)
            if relabelled:
                display = {"agent": "Agent", "customer": "Customer"}
                turns = [
                    {"speaker_raw": t["speaker"],
                     "speaker": display.get(t["speaker"], t["speaker"]),
                     "start": t["start"], "end": t["end"], "text": t["text"]}
                    for t in relabelled
                ]
                roles = {"agent": "Agent", "customer": "Customer"}
                stage("Assembling")
                stats = assemble.talk_stats(turns, meta["duration"])
        except Exception as e:
            log.warning("LLM speaker labeling failed (%s) — falling back to acoustic", e)
            turns = None

    # Modes "hybrid" and "acoustic" (also the fallback for "llm"): pyannote + word-
    # level overlap. "hybrid" then names the clusters Agent/Customer with ONE global
    # LLM decision — no per-line wobble.
    if turns is None:
        _t = time.time()
        dia = diarize.diarize(waveform, sr, num_speakers=speakers)
        timings["diarize"] = round(time.time() - _t, 1)
        stage("Assembling")
        segs = assemble.assign_speakers(tr["segments"], dia)
        raw_turns = assemble.build_turns(segs)
        stats = assemble.talk_stats(dia, meta["duration"])

        label_map: dict = {}
        name_of = lambda raw: speaker_label(raw, label_map)   # default: Speaker 1/2/…

        if spk_mode == "hybrid":
            by_speaker: dict = {}
            for t in raw_turns:
                by_speaker.setdefault(t["speaker"], []).append(t["text"])
            try:
                _t = time.time()
                mapping = refine_speakers.orient(by_speaker)   # {raw: Agent|Customer|Speaker N}
                timings["orient"] = round(time.time() - _t, 1)
            except Exception as e:
                log.warning("speaker orientation failed (%s) — using generic labels", e)
                mapping = {}
            if mapping:
                name_of = lambda raw: mapping.get(raw) or speaker_label(raw, label_map)
                names = set(mapping.values())
                if "Agent" in names:
                    roles["agent"] = "Agent"
                if "Customer" in names:
                    roles["customer"] = "Customer"

        turns = [
            {**t, "speaker_raw": t["speaker"], "speaker": name_of(t["speaker"])}
            for t in raw_turns
        ]
        stats["per_speaker"] = {name_of(k): v for k, v in stats["per_speaker"].items()}

    if target_language and translate.same_language(tr["language"], target_language):
        target_language = None      # already in target language — skip
    if target_language:
        stage("Translating")
        _t = time.time()
        try:
            turns = translate.translate_turns(
                turns, target_language,
                on_progress=lambda i, n: progress(f"batch {i}/{n}"),
            )
        except Exception as e:
            target_language = f"{target_language} (failed: {type(e).__name__})"
        timings["translate"] = round(time.time() - _t, 1)

    timings["total"] = round(time.time() - t0, 1)
    log.info("stage timings (s): %s", " ".join(f"{k}={v}" for k, v in timings.items()))

    result = {
        "input": str(audio_path),
        "filename": audio_path.name,
        "language": tr["language"],
        "language_probability": tr["language_probability"],
        "target_language": target_language,
        "duration_seconds": meta["duration"],
        "stats": stats,
        "roles": roles,
        "turns": turns,
        "full_text": " ".join(t["text"] for t in turns),
        "full_text_translated":
            " ".join(t.get("text_translated", "") for t in turns) if target_language else "",
        "summary": {},
        "analytics": {},
        "elapsed_seconds": round(time.time() - t0, 1),
        # Provenance: the exact settings that produced this transcript, so a run
        # can be reproduced/verified later.
        "params": {
            "whisper_model": model,
            "asr_backend": settings.asr_backend(),
            "speaker_mode": spk_mode,
            "speaker_pause_gap": SPEAKER_PAUSE_GAP,
            "audio_cleanup": AUDIO_CLEANUP,
            "audio_cleanup_filters": AUDIO_CLEANUP_FILTERS if AUDIO_CLEANUP else None,
            "language": language or "auto",
            "target_language": target_language,
            "stage_timings": timings,
        },
    }
    _save(work_dir, result)
    return result


def transcribe_with_gemini(src, on_stage=None, on_progress=None, work_id=None) -> dict:
    """Live-routing alternative to transcribe_only(): sends the audio to Gemini (any
    language, auto-detected, no upfront routing needed) instead of the Whisper+
    diarization pipeline. Returns the EXACT SAME result shape transcribe_only produces,
    so nothing downstream (stats, summary, analytics, the API response) needs to know
    which engine ran. Raises on any failure -- the caller (jobs.py) catches it and
    falls back to transcribe_only() unchanged; this function never partially succeeds
    into a half-built result."""
    from .. import gemini_client

    def stage(name):
        if on_stage:
            on_stage(name)

    t0 = time.time()
    stage("Ingesting")
    audio_path = ingest.resolve_input(src)

    stage("Preprocessing")
    meta = preprocess.probe(audio_path)
    duration = meta["duration"]

    stage("Transcribing (Gemini)")
    mime_type = gemini_client.mime_for(audio_path)
    turns, raw = gemini_client.transcribe_call(audio_path.read_bytes(), mime_type, duration)
    if on_progress:
        on_progress(f"{len(turns)} turns")

    stage("Assembling")
    names = {t["speaker"] for t in turns}
    roles = {}
    if "Agent" in names:
        roles["agent"] = "Agent"
    if "Customer" in names:
        roles["customer"] = "Customer"
    stats = assemble.talk_stats(turns, duration)

    result = {
        "input": str(audio_path),
        "filename": audio_path.name,
        "language": "auto",
        "language_probability": None,
        "target_language": "en",
        "duration_seconds": duration,
        "stats": stats,
        "roles": roles,
        "turns": turns,
        "full_text": " ".join(t["text"] for t in turns),
        "full_text_translated": " ".join(t.get("text_translated", "") for t in turns),
        "summary": {}, "analytics": {},
        "elapsed_seconds": round(time.time() - t0, 1),
        "params": {
            "engine": "gemini", "gemini_model": gemini_client.DEFAULT_MODEL,
            "language": "auto", "target_language": "en",
        },
    }
    work_dir = DATA_DIR / (work_id or audio_path.stem)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "gemini_raw.txt").write_text(raw, encoding="utf-8")
    _save(work_dir, result)
    return result


def add_summary(result: dict, summary_spec: dict | None = None, on_stage=None) -> dict:
    """Run the conversation summary on an existing transcript result (in place).

    `summary_spec` (optional) is a per-tenant override; omit to use the ASR default."""
    if on_stage:
        on_stage("Summarizing")
    try:
        summary = summarize.summarize(result["turns"], cfg=summary_spec)
    except Exception as e:
        summary = {"error": f"{type(e).__name__}: {e}"}
    result["summary"] = summary
    result["summary_params"] = {
        "ollama_model": settings.summary_model(),
        "ollama_host": os.environ.get("OLLAMA_HOST", ""),
        "summary_spec_source": "tenant" if summary_spec else "default",
    }
    # Do NOT let the summary LLM's role guess overwrite ALREADY-VALIDATED V2 roles (speaker_roles is
    # authoritative). For V1 results (no speaker_roles) the summary still sets roles as before.
    if summary.get("roles") and not result.get("speaker_roles"):
        result["roles"] = summary["roles"]
    _resave(result)
    return result


def add_analytics(result: dict, scorecard=None, scorecard_version=None,
                  on_stage=None, on_progress=None) -> dict:
    """Run the QA scorecard on an existing transcript result (in place)."""
    if on_stage:
        on_stage("Analyzing")
    # Reuse roles from a prior summary if present; otherwise infer them cheaply. NEVER re-infer when
    # V2 already resolved authoritative roles (speaker_roles) — use the validated assignment.
    roles = result.get("roles") or (result.get("summary") or {}).get("roles")
    if not roles and not result.get("speaker_roles"):
        try:
            roles = summarize.infer_roles(result["turns"])
            result["roles"] = roles
        except Exception:
            roles = {}
    try:
        qa = analyze.analyze(
            result["turns"], roles=roles,
            scorecard=scorecard, scorecard_version=scorecard_version,
            on_progress=(lambda i, n, cat: on_progress(f"category {i}/{n}: {cat}")) if on_progress else None,
        )
    except Exception as e:
        qa = {"error": f"{type(e).__name__}: {e}"}
    result["analytics"] = qa
    result["analytics_params"] = {
        "ollama_model": settings.analytics_model(),
        "ollama_host": os.environ.get("OLLAMA_HOST", ""),
        "scorecard_categories": len(scorecard if scorecard else (settings.scorecard() or [])),
        "scorecard_source": "tenant" if scorecard else "default",
    }
    _resave(result)
    return result


def process(src, model=None, language=None, speakers=None, target_language=None,
            analytics=True, on_stage=None, on_progress=None) -> dict:
    """All-in-one: transcript + (optionally) summary + QA. Used by the public API/CLI."""
    result = transcribe_only(src, model=model, language=language, speakers=speakers,
                             target_language=target_language, on_stage=on_stage, on_progress=on_progress)
    if analytics:
        add_summary(result, on_stage=on_stage)
        add_analytics(result, on_stage=on_stage, on_progress=on_progress)
    return result


def _save(work_dir, result):
    out_json = work_dir / "transcript.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    result["out_json"] = str(out_json)


def _resave(result):
    if result.get("out_json"):
        from pathlib import Path
        Path(result["out_json"]).write_text(json.dumps(
            {k: v for k, v in result.items() if k != "out_json"}, indent=2, ensure_ascii=False))
