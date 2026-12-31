"""Per-stage diagnostic trace for a single recording — the evidence backbone for the ASR-accuracy
investigation. Dumps each pipeline stage's INTERMEDIATE output as JSON so a failure (ring transcribed,
speech merged/duplicated, wrong speaker, wrong language route) can be pinned to the exact stage it
originates in, and production can be compared to the playground chunker on IDENTICAL audio.

RUNS ON THE BOX (GPU, inside the V2 container) — it loads the real diarization / LID models. It does NOT
run on the Mac. Author-reviewed; not Mac-executable (no GPU/audio here).

Usage (box):
    python -m benchmarks.stage_trace /path/to/9de58ec85bb8_...mp3 --speakers 2 --lid --out trace.json
    # --speakers 2 is REQUIRED for production-equivalence (production always supplies speakers=2).

Covers the EARLY/MID stages (ringing, VAD, diarization, ringback suppression, chunk construction,
coverage, per-chunk language routing). The LATE stages (native ASR text, translation, role assignment)
are already captured verbatim in the normal pipeline RESULT for the same recording — capture that result
JSON alongside (admin detail / runs table) for the full end-to-end picture. Each stage is isolated in a
try/except so one failure never loses the rest of the trace.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _section(trace, name, fn):
    try:
        trace[name] = fn()
    except Exception as e:
        trace[name] = {"error": f"{type(e).__name__}: {e}"}


def _chunks_to_json(chunks):
    return [{"chunk_id": c.chunk_id, "speaker": c.speaker, "start": c.start, "end": c.end,
             "duration": c.duration, "has_overlap": c.has_overlap,
             "source_intervals": c.source_intervals} for c in chunks]


def _span_seconds(segs):
    return round(sum(max(0.0, s["end"] - s["start"]) for s in segs), 2)


def trace_recording(audio_path: str, speakers: int = 2, with_lid: bool = False) -> dict:
    from backend import config
    from backend.pipeline import preprocess, vad, toneguard
    from backend.pipeline.speaker_chunker import (chunk_speakers, chunk_speakers_playground,
                                                  coverage_loss)
    from backend.engines.speaker.diarization import diarize as v2_diarize, recover_short_overlaps

    trace: dict = {"audio": audio_path, "speakers_arg": speakers,
                   "config": config.candidate_config(),
                   "switches": {"ringback_suppress": config.V2_RINGBACK_SUPPRESS,
                                "exclusive_diarization": config.V2_EXCLUSIVE_DIARIZATION,
                                "short_turn_lang_guard": config.V2_SHORT_TURN_LANG_GUARD,
                                "pause_aware_split": config.V2_PAUSE_AWARE_SPLIT,
                                "keep_short_overlap_s": config.V2_EXCLUSIVE_KEEP_SHORT_OVERLAP_S}}

    work = Path(config.DATA_DIR) / "_stage_trace"
    wav = preprocess.to_wav(Path(audio_path), work / "a16k.wav",
                            clean=config.ASR_V2_AUDIO_CLEANUP, filters="")
    waveform, sr = preprocess.load_waveform(wav)
    meta = preprocess.probe(Path(audio_path))
    duration = meta.get("duration") or (len(waveform) / 16000)
    trace["duration_s"] = round(duration, 2)

    # 1. ringing / tone detection
    _section(trace, "tone_intervals", lambda: {
        "intervals": toneguard.tone_intervals(waveform, sr),
        "total_s": _span_seconds([{"start": s, "end": e} for s, e in toneguard.tone_intervals(waveform, sr)])})

    # 2. VAD
    def _vad():
        iv = vad.speech_intervals(waveform, sr)
        sec, cnt = vad.speech_stats(waveform, sr)
        return {"intervals": iv, "count": cnt, "speech_seconds": round(sec, 2)}
    _section(trace, "vad", _vad)

    # 3. diarization (regular + exclusive + overlap) — speakers pinned for production-equivalence
    diar_holder = {}

    def _diar():
        d = v2_diarize(waveform, sr, num_speakers=speakers or None)
        diar_holder["d"] = d
        return {"speakers": d.speakers, "regular": d.segments,
                "regular_total_s": _span_seconds(d.segments),
                "exclusive": d.exclusive_segments,
                "exclusive_total_s": _span_seconds(d.exclusive_segments or []),
                "overlapping_speech": d.overlapping_speech,
                "overlap_total_s": _span_seconds([{"start": o["start"], "end": o["end"]}
                                                  for o in d.overlapping_speech])}
    _section(trace, "diarization", _diar)
    d = diar_holder.get("d")

    # 4. ringback suppression effect (on the segments that will feed chunking)
    def _ring():
        base = (d.exclusive_segments if (config.V2_EXCLUSIVE_DIARIZATION and d.exclusive_segments)
                else d.segments)
        speech_iv = vad.speech_intervals(waveform, sr)
        kept, info = toneguard.suppress_ringback(base, waveform, sr, speech_iv,
                                                 confirm_tone=config.V2_RINGBACK_CONFIRM_TONE)
        return {**info, "segments_before": len(base), "segments_after": len(kept)}
    if d:
        _section(trace, "ringback_suppression", _ring)

    # 5. chunk construction — BOTH chunkers on identical segments, for production-vs-playground compare
    def _chunks():
        base = (d.exclusive_segments if (config.V2_EXCLUSIVE_DIARIZATION and d.exclusive_segments)
                else d.segments)
        if config.V2_RINGBACK_SUPPRESS:
            base, _ = toneguard.suppress_ringback(base, waveform, sr, vad.speech_intervals(waveform, sr), confirm_tone=config.V2_RINGBACK_CONFIRM_TONE)
        use_excl = bool(config.V2_EXCLUSIVE_DIARIZATION and d.exclusive_segments)
        speech_iv = vad.speech_intervals(waveform, sr)
        pg = chunk_speakers_playground(base, duration, speech_segments=speech_iv, waveform=waveform,
                                       sr=sr, strict_boundaries=use_excl)
        sv = chunk_speakers(base, duration, strict_boundaries=use_excl)
        return {"production_playground": _chunks_to_json(pg),
                "comparison_speaker_v2": _chunks_to_json(sv),
                "playground_coverage_loss_s": coverage_loss(base, pg),
                "speaker_v2_coverage_loss_s": coverage_loss(base, sv),
                "playground_chunk_count": len(pg), "speaker_v2_chunk_count": len(sv)}
    if d:
        _section(trace, "chunks", _chunks)

    # 6. per-chunk language routing (LID decision + engine route) — the one-language-per-chunk assumption
    if with_lid and d:
        def _lid():
            from backend.engines.language.language_profile import build_recording_profile, segment_language
            from backend.engines.asr.router import route
            from backend.pipeline.runner_v2 import _get_lid, _slice
            det = _get_lid()
            intervals = [(s["start"], s["end"]) for s in d.segments]
            prof = build_recording_profile(det, waveform, intervals, d.segments)
            base = d.segments
            if config.V2_RINGBACK_SUPPRESS:
                base, _ = toneguard.suppress_ringback(base, waveform, sr, vad.speech_intervals(waveform, sr), confirm_tone=config.V2_RINGBACK_CONFIRM_TONE)
            chunks = chunk_speakers_playground(base, duration, speech_segments=vad.speech_intervals(waveform, sr),
                                               waveform=waveform, sr=sr)
            out = []
            for ch in chunks:
                lr = segment_language(det, _slice(waveform, ch.start, ch.end), profile=prof, speaker=ch.speaker)
                out.append({"chunk_id": ch.chunk_id, "speaker": ch.speaker,
                            "start": ch.start, "end": ch.end, "dur": round(ch.end - ch.start, 2),
                            "lid_code": lr.code, "lid_source": lr.source,
                            "routed_engines": route(lr.code)})
            return {"profile_primary": prof.primary, "profile_detected": prof.detected,
                    "speaker_languages": prof.speaker_languages, "per_chunk": out,
                    "note": "ONE language per chunk — a code-switched utterance is routed wholly to one engine"}
        _section(trace, "language_routing", _lid)

    trace["late_stages_note"] = ("native ASR text, translation and role assignment are in the normal "
                                 "pipeline RESULT for this recording (admin detail / runs table) — "
                                 "capture it alongside for the full end-to-end trace.")
    return trace


def main():
    ap = argparse.ArgumentParser(description="Per-stage ASR diagnostic trace (box/GPU).")
    ap.add_argument("audio")
    ap.add_argument("--speakers", type=int, default=2, help="pin diarization speaker count (prod=2)")
    ap.add_argument("--lid", action="store_true", help="also run per-chunk language routing (loads LID)")
    ap.add_argument("--out", default="stage_trace.json")
    a = ap.parse_args()
    t = trace_recording(a.audio, speakers=a.speakers, with_lid=a.lid)
    Path(a.out).write_text(json.dumps(t, indent=2, default=str))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
