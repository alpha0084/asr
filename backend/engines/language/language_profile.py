"""Recording / speaker / segment language profiling (V2 spec §13).

Builds on any BaseLanguageDetector. Samples MULTIPLE speech windows (never just the
first seconds), aggregates to a recording profile, derives per-speaker languages from
representative turns, and resolves per-segment codes with context fallback so short or
low-confidence chunks inherit the speaker/recording language instead of a bad guess.
"""
from __future__ import annotations

from collections import Counter

from .base import UNKNOWN, BaseLanguageDetector, LanguageProfile, LanguageResult

_SR = 16000
_WINDOW_S = 6.0          # per-sample window
_MAX_SAMPLES = 8         # cap LID calls per recording
_MIN_SEG_S = 1.5         # below this, don't trust a standalone segment LID


def _slice(waveform, start_s, end_s):
    return waveform[int(start_s * _SR):int(end_s * _SR)]


def build_recording_profile(detector: BaseLanguageDetector, waveform, speech_intervals,
                            diar_segments=None) -> LanguageProfile:
    """speech_intervals: [(start,end)] from VAD. Samples up to _MAX_SAMPLES windows
    spread across speech, votes the primary, lists all detected. Optional diar_segments
    [{start,end,speaker}] adds per-speaker languages."""
    picks = _spread_windows(speech_intervals, _MAX_SAMPLES)
    votes: Counter[str] = Counter()
    for (s, e) in picks:
        r = detector.detect(_slice(waveform, s, min(e, s + _WINDOW_S)))
        if r.code != UNKNOWN:
            votes[r.code] += 1
    detected = [c for c, _ in votes.most_common()]
    primary = detected[0] if detected else UNKNOWN
    spk_langs: dict[str, list[str]] = {}
    if diar_segments:
        spk_langs = _speaker_profile(detector, waveform, diar_segments)
    return LanguageProfile(primary=primary, detected=detected,
                           is_multilingual=len(detected) > 1, speaker_languages=spk_langs)


def _speaker_profile(detector, waveform, diar_segments) -> dict[str, list[str]]:
    by_spk: dict[str, Counter] = {}
    reps: dict[str, list] = {}
    for seg in diar_segments:                    # pick a few longest turns per speaker
        reps.setdefault(seg["speaker"], []).append(seg)
    for spk, segs in reps.items():
        segs = sorted(segs, key=lambda s: s["end"] - s["start"], reverse=True)[:3]
        c: Counter[str] = Counter()
        for seg in segs:
            if seg["end"] - seg["start"] < _MIN_SEG_S:
                continue
            r = detector.detect(_slice(waveform, seg["start"], min(seg["end"], seg["start"] + _WINDOW_S)))
            if r.code != UNKNOWN:
                c[r.code] += 1
        by_spk[spk] = c
    return {spk: [code for code, _ in c.most_common()] for spk, c in by_spk.items()}


def segment_language(detector, chunk_audio, *, profile: LanguageProfile | None = None,
                     speaker: str | None = None) -> LanguageResult:
    """Per-chunk code with context fallback: a confident LID wins; otherwise inherit the
    speaker's dominant language, then the recording primary, then UNKNOWN."""
    dur = len(chunk_audio) / _SR
    if dur >= _MIN_SEG_S:
        r = detector.detect(chunk_audio)
        if r.code != UNKNOWN:
            return r
    # fallback chain
    if profile and speaker and profile.speaker_languages.get(speaker):
        return LanguageResult(code=profile.speaker_languages[speaker][0], source="context")
    if profile and profile.primary != UNKNOWN:
        return LanguageResult(code=profile.primary, source="context")
    return LanguageResult(code=UNKNOWN, source="unknown")


def _spread_windows(intervals, n):
    """Pick up to n windows spread across the speech timeline (not just the start)."""
    if not intervals:
        return []
    merged = sorted(intervals)
    total = sum(e - s for s, e in merged)
    if total <= 0:
        return merged[:n]
    step = total / n
    out, acc, target = [], 0.0, step / 2
    i = 0
    for s, e in merged:
        length = e - s
        while target <= acc + length and len(out) < n:
            out.append((s + (target - acc), e))
            target += step
        acc += length
        i += 1
    return out or merged[:n]
