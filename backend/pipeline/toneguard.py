"""P0-B telephony tone (ringback) detection + suppression.

Production recordings start DURING ringing, and the default chunker passes those intervals to ASR,
which hallucinates 'speech'. This detects call-progress tones (narrowband ~400-450 Hz, spectrally
peaky) per frame, and removes ONLY the spans that are tonal AND carry NO detected VAD speech — so a
greeting / first spoken word / IVR prompt is never trimmed. No fixed-duration trimming; original
timestamps are preserved (segments are trimmed/split, not shifted). Fail-open: any error → no change.

numpy is imported lazily so importing this module never pulls numpy at collection time.
"""
from __future__ import annotations

from .. import config

_FRAME_S = 0.032
_HOP_S = 0.016
_MIN_TONE_RUN_S = 0.20          # ignore sub-200ms tonal blips (not a ring cadence)


def tone_intervals(waveform, sr) -> list[tuple[float, float]]:
    """Spans where the audio is a narrowband peaky tone (ringback/call-progress). Pure numpy, fail-open."""
    try:
        import numpy as np
        w = np.asarray(waveform, dtype="float32").reshape(-1)
    except Exception:
        return []
    if sr is None or len(w) < int(_FRAME_S * sr) or sr <= 0:
        return []
    lo_hz, hi_hz = config.V2_TONE_BAND_LOW_HZ, config.V2_TONE_BAND_HIGH_HZ
    emin, fmax = config.V2_TONE_BAND_ENERGY_MIN, config.V2_TONE_FLATNESS_MAX
    frame = int(_FRAME_S * sr)
    hop = max(1, int(_HOP_S * sr))
    freqs = np.fft.rfftfreq(frame, d=1.0 / sr)
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    win = np.hanning(frame).astype("float32")
    tonal = []                                    # (start_s, end_s) per tonal frame
    for i in range(0, len(w) - frame + 1, hop):
        seg = w[i:i + frame]
        if float(np.mean(seg * seg)) < 1e-7:      # silence, not a tone
            continue
        mag = np.abs(np.fft.rfft(seg * win)) + 1e-12
        power = mag * mag
        band_ratio = float(power[band].sum() / power.sum())
        # spectral flatness: geometric/arithmetic mean of the magnitude spectrum (low = peaky/tonal)
        flatness = float(np.exp(np.mean(np.log(mag))) / np.mean(mag))
        if band_ratio >= emin and flatness <= fmax:
            tonal.append((i / sr, (i + frame) / sr))
    return _merge_runs(tonal, max_gap=_HOP_S * 1.5, min_len=_MIN_TONE_RUN_S)


def _merge_runs(spans, *, max_gap, min_len):
    if not spans:
        return []
    spans.sort()
    out = [list(spans[0])]
    for s, e in spans[1:]:
        if s - out[-1][1] <= max_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in out if (e - s) >= min_len]


def _subtract(seg_start, seg_end, cuts):
    """Return seg [start,end] with every `cuts` span removed — may split into 0..n pieces."""
    pieces = [(seg_start, seg_end)]
    for cs, ce in cuts:
        nxt = []
        for ps, pe in pieces:
            if ce <= ps or cs >= pe:              # no overlap
                nxt.append((ps, pe))
                continue
            if cs > ps:
                nxt.append((ps, min(cs, pe)))     # keep the part before the cut
            if ce < pe:
                nxt.append((max(ce, ps), pe))     # keep the part after the cut
        pieces = nxt
    return [(round(s, 3), round(e, 3)) for s, e in pieces if e - s > 1e-3]


def _overlaps_speech(start, end, speech):
    return any(e > start and s < end for s, e in (speech or []))


def _bridge_no_speech(ring, speech, max_gap):
    """Merge consecutive ring spans across an intervening gap when that gap carries NO VAD speech and is
    <= max_gap — so a tone·silence·tone ring cadence becomes ONE region to remove, not several (which
    would leave the inter-ring silences as separate fragments → extra hallucinated turns)."""
    if not ring:
        return []
    ring = sorted(ring)
    out = [list(ring[0])]
    for s, e in ring[1:]:
        gap_s, gap_e = out[-1][1], s
        if gap_e - gap_s <= max_gap and not _overlaps_speech(gap_s, gap_e, speech):
            out[-1][1] = max(out[-1][1], e)       # bridge: swallow the silent gap into the ring region
        else:
            out.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in out]


def suppress_ringback(diar_segments, waveform, sr, speech_intervals):
    """Remove CONFIRMED-ring spans (tonal AND no VAD speech) from diar segments before chunking.

    Returns (filtered_segments, removed_seconds). A segment entirely inside a confirmed-ring span is
    dropped (the 25 false ring turns); a partially-ring segment keeps its non-ring portion with ORIGINAL
    timestamps. Tonal spans that overlap VAD speech are kept (never trim a greeting/IVR). Fail-open:
    on any error returns the segments unchanged with 0 removed."""
    try:
        tones = tone_intervals(waveform, sr)
        if not tones:
            return list(diar_segments), 0.0
        # confirmed ring = tonal span with NO detected human speech
        ring = [(s, e) for (s, e) in tones if not _overlaps_speech(s, e, speech_intervals)]
        if not ring:
            return list(diar_segments), 0.0
        # bridge the ring cadence (tone·silence·tone) into whole regions so we don't fragment it
        ring = _bridge_no_speech(ring, speech_intervals, config.V2_RING_MAX_BRIDGE_S)
        out = []
        removed = 0.0
        for seg in diar_segments:
            kept = _subtract(seg["start"], seg["end"], ring)
            removed += (seg["end"] - seg["start"]) - sum(e - s for s, e in kept)
            for s, e in kept:
                out.append({"speaker": seg["speaker"], "start": s, "end": e})
        return out, round(max(0.0, removed), 2)
    except Exception:
        return list(diar_segments), 0.0
