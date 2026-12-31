"""Recording / speaker / segment language profiling (V2 spec §13).

Builds on any BaseLanguageDetector. Samples MULTIPLE speech windows (never just the
first seconds), aggregates to a recording profile, derives per-speaker languages from
representative turns, and resolves per-segment codes with context fallback so short or
low-confidence chunks inherit the speaker/recording language instead of a bad guess.
"""
from __future__ import annotations

import os
from collections import Counter

from .base import UNKNOWN, BaseLanguageDetector, LanguageProfile, LanguageResult

_SR = 16000
_WINDOW_S = 6.0          # per-sample window
_MAX_SAMPLES = 8         # cap LID calls per recording
_MIN_SEG_S = 1.5         # below this, don't trust a standalone segment LID

# Languages this product actually serves. The LID model (VoxLingua107) can CONFIDENTLY emit many
# languages we never handle (e.g. Macedonian 'mk', Faroese 'fo') — on our Indic/English/Arabic calls
# those are misdetections. An out-of-set prediction must NOT become an authoritative transcription
# language: it is dropped to UNKNOWN so routing falls back to automatic detection, never to a bogus
# forced language. This preserves auto-detect, genuine multilingual (within the set), English
# code-switching and future Arabic — and does NOT hardcode any single language. Configurable.
SUPPORTED_LANGS = {s.strip().lower() for s in os.getenv(
    "V2_SUPPORTED_LANGS",
    "ml,hi,ta,te,kn,bn,mr,gu,pa,or,as,ur,ne,sa,en,ar").split(",") if s.strip()}


def _supported(code: str) -> bool:
    return bool(code) and code != UNKNOWN and code in SUPPORTED_LANGS


def _short_turn_guard() -> bool:
    """P0-C flag, read live so it can be toggled per A/B arm. Default off ⇒ routing unchanged."""
    try:
        from ... import config
        return bool(config.V2_SHORT_TURN_LANG_GUARD)
    except Exception:
        return False


def _slice(waveform, start_s, end_s):
    return waveform[int(start_s * _SR):int(end_s * _SR)]


def build_recording_profile(detector: BaseLanguageDetector, waveform, speech_intervals,
                            diar_segments=None) -> LanguageProfile:
    """speech_intervals: [(start,end)] from VAD/diarization. Samples up to _MAX_SAMPLES
    fixed-length (>=_WINDOW_S) windows spread across speech, votes the primary, lists all
    detected. Optional diar_segments [{start,end,speaker}] adds per-speaker languages."""
    picks = _spread_windows(speech_intervals, _MAX_SAMPLES)
    votes: Counter[str] = Counter()
    out_of_scope = 0
    for (s, e) in picks:
        r = detector.detect(_slice(waveform, s, e))   # _spread_windows guarantees a real window
        if r.code == UNKNOWN:
            continue
        if _supported(r.code):
            votes[r.code] += 1
        else:
            out_of_scope += 1                         # unsupported prediction → never authoritative
    total = sum(votes.values())
    primary = votes.most_common(1)[0][0] if votes else UNKNOWN
    # ACCEPTED = languages we trust enough to route a chunk to. The primary always counts;
    # English always counts (these calls genuinely code-mix English); any OTHER language
    # must win >=2 samples AND >=25% share — one spurious early guess (e.g. a speaker
    # mislabeled Telugu) no longer opens the gate. Everything else routes to the call's
    # dominant language.
    accepted = set()
    if primary != UNKNOWN:
        accepted.add(primary)
        accepted.add("en")                 # free-pass for code-mix ONLY alongside a known call language
    if votes.get("en", 0) >= 1:
        accepted.add("en")                 # ...or when English actually earned a vote
    for lang, c in votes.items():
        if c >= 2 and total and (c / total) >= 0.25:
            accepted.add(lang)
    # When the recording language is UNKNOWN (no votes at all), do NOT inject a misleading English-only
    # profile — leave it empty so confident chunk-level predictions (e.g. Malayalam) are trusted, not
    # forced to English (segment_language handles that).
    spk_langs: dict[str, list[str]] = {}
    if diar_segments:
        spk_langs = _speaker_profile(detector, waveform, diar_segments)
    # drop per-speaker languages that didn't clear the call-level bar (kills the Telugu leak)
    spk_langs = {s: [l for l in langs if l in accepted] for s, langs in spk_langs.items()}
    detected = sorted(accepted)
    # multilingual = more than one genuinely-present language. English only counts toward
    # "multilingual" if it actually earned a real vote share (not the free-pass we give it
    # for routing), so an all-Malayalam call isn't mislabeled multilingual.
    real = {l for l in accepted if l != "en"}
    if total and votes.get("en", 0) / total >= 0.25:
        real.add("en")
    multilingual = len(real) > 1
    return LanguageProfile(primary=primary, detected=detected,
                           is_multilingual=multilingual, speaker_languages=spk_langs)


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
        # Only an in-SCOPE confident code may win — an unsupported prediction (e.g. mk/fo) is a
        # misdetection on our calls and must never become the authoritative routing language.
        if r.code != UNKNOWN and _supported(r.code):
            # No INFORMATIVE call profile (recording LID gave no primary) → TRUST the confident chunk
            # instead of forcing English. Only reject an out-of-profile detection when we actually have
            # a known call language to contradict it (kills the spurious Telugu/Swahili leak).
            if profile is None or profile.primary == UNKNOWN:
                return r
            seen = set(spk_langs) | set(profile.detected or [])
            if r.code in seen:
                return r
            # confident but out-of-profile vs a KNOWN call -> treat as misdetection, fall to context
    # Context fallback — reached by a SHORT turn (dur < _MIN_SEG_S, chunk LID skipped) or an UNCERTAIN
    # one (chunk LID unknown/out-of-profile). P0-C: do NOT route to the English engine purely because the
    # speaker's inherited language is English on a non-English-primary call — that mis-sends short Indic
    # turns to Whisper-English. Fall back to automatic detection (UNKNOWN → router auto), which still
    # recognises a genuine short English phrase. Genuine English-primary calls keep English (no forcing).
    ctx = spk_langs[0] if spk_langs else (profile.primary if (profile and profile.primary != UNKNOWN)
                                          else None)
    if _short_turn_guard() and ctx == "en":
        call_primary = profile.primary if profile else UNKNOWN
        if call_primary != "en":
            return LanguageResult(code=UNKNOWN, source="short_turn_autodetect")
    if spk_langs:
        return LanguageResult(code=spk_langs[0], source="context")
    if profile and profile.primary != UNKNOWN:
        return LanguageResult(code=profile.primary, source="context")
    return LanguageResult(code=UNKNOWN, source="unknown")


def _spread_windows(intervals, n):
    """Pick up to n fixed-length (_WINDOW_S) windows spread across the speech timeline. Each returned
    (start,end) is a genuine >= min(_WINDOW_S, interval) slice — never a millisecond sliver (which
    crashed SpeechBrain).

    Crucially, a single LONG interval is sampled ACROSS its whole span, not just its first seconds —
    so when diarization fails and the recording collapses to one long (0, duration) segment, LID still
    samples throughout (not just the opening), and a non-English call isn't mislabeled from its intro."""
    usable = sorted(((s, e) for s, e in intervals if (e - s) >= 1.0), key=lambda x: x[0])
    if not usable:
        longest = max(intervals, key=lambda x: x[1] - x[0], default=None)
        if longest and (longest[1] - longest[0]) >= 0.5:
            return [(longest[0], min(longest[1], longest[0] + _WINDOW_S))]
        return []
    # Build candidate windows spread WITHIN each interval: a long interval yields several, placed at
    # an even stride across its span, so coverage follows total speech time rather than interval count.
    cands = []
    for s, e in usable:
        span = e - s
        k = max(1, int(span // _WINDOW_S))       # how many non-overlapping windows fit
        if k == 1:
            cands.append((s, min(e, s + _WINDOW_S)))
        else:
            step = span / k
            for i in range(k):
                ws = s + i * step
                cands.append((ws, min(e, ws + _WINDOW_S)))
    if len(cands) <= n:
        picks = cands
    else:
        stride = len(cands) / n                  # pick n evenly across the candidate timeline
        picks = [cands[min(len(cands) - 1, int(i * stride))] for i in range(n)]
    return [(s, e) for (s, e) in picks if e - s >= 0.5]
