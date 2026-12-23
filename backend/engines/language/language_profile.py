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
    """speech_intervals: [(start,end)] from VAD/diarization. Samples up to _MAX_SAMPLES
    fixed-length (>=_WINDOW_S) windows spread across speech, votes the primary, lists all
    detected. Optional diar_segments [{start,end,speaker}] adds per-speaker languages."""
    picks = _spread_windows(speech_intervals, _MAX_SAMPLES)
    votes: Counter[str] = Counter()
    for (s, e) in picks:
        r = detector.detect(_slice(waveform, s, e))   # _spread_windows guarantees a real window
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
    """Per-chunk code with context fallback. A confident chunk LID wins ONLY if it agrees
    with what the whole call/speaker actually showed — a lone chunk claiming Telugu/Swahili
    on a Malayalam call (observed: spurious 90%+ hits) is rejected in favour of the
    speaker's, then the recording's, dominant language. Prevents routing a chunk to an
    engine for a language the call never contained."""
    dur = len(chunk_audio) / _SR
    spk_langs = (profile.speaker_languages.get(speaker) if (profile and speaker) else None) or []
    if dur >= _MIN_SEG_S:
        r = detector.detect(chunk_audio)
        if r.code != UNKNOWN:
            seen = set(spk_langs) | set(profile.detected if profile else [])
            if not seen or r.code in seen:
                return r
            # confident but out-of-profile -> treat as a misdetection, fall through to context
    if spk_langs:
        return LanguageResult(code=spk_langs[0], source="context")
    if profile and profile.primary != UNKNOWN:
        return LanguageResult(code=profile.primary, source="context")
    return LanguageResult(code=UNKNOWN, source="unknown")


def _spread_windows(intervals, n):
    """Pick up to n fixed-length (_WINDOW_S) windows spread across the speech timeline.
    Only intervals long enough to hold a real window are used; each returned (start,end)
    is a genuine >= min(_WINDOW_S, interval) slice — never a millisecond sliver (which
    crashed SpeechBrain). If no interval is long enough, use the single longest one."""
    usable = sorted(((s, e) for s, e in intervals if (e - s) >= 1.0), key=lambda x: x[0])
    if not usable:
        longest = max(intervals, key=lambda x: x[1] - x[0], default=None)
        return [longest] if longest and (longest[1] - longest[0]) >= 0.5 else []
    if len(usable) <= n:
        picks = usable
    else:
        stride = len(usable) / n
        picks = [usable[min(len(usable) - 1, int(i * stride))] for i in range(n)]
    out = []
    for s, e in picks:
        end = min(e, s + _WINDOW_S)
        if end - s >= 0.5:
            out.append((s, end))
    return out
