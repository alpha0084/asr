"""P0-B telephony tone (ringback) detection + suppression.

Production recordings start DURING ringing, and the default chunker passes those intervals to ASR,
which hallucinates 'speech'. This detects call-progress tones (narrowband, spectrally peaky) per frame,
and removes ONLY spans that are tonal AND carry NO detected VAD speech — so a greeting / first spoken
word / IVR prompt is never trimmed. No fixed-duration trimming; original timestamps preserved (segments
trimmed/split, not shifted). Fail-open: any error → no change.

R1 (Box, behind V2_RINGBACK_CONFIRM_TONE, default off): before cutting, CONFIRM a tone span is really a
ring — at least V2_RING_MIN_CONFIRM_S long, or within V2_RING_NEAR_S of such a span at a similar pitch
(<= V2_RING_PITCH_TOL_HZ). Unconfirmed spans are left untouched (fixed cutting genuine 0.21-0.28s
voice/background). After subtraction, a leftover piece is dropped only if it is shorter than
V2_RING_LEFTOVER_MAX_S AND one edge is a subtraction-created (ring) edge AND it overlaps no speech.
Thresholds are configurable and NOT universally validated.

numpy is imported lazily so importing this module never pulls numpy at collection time.
"""
from __future__ import annotations

from .. import config

_FRAME_S = 0.032
_HOP_S = 0.016
_MIN_TONE_RUN_S = 0.20          # ignore sub-200ms tonal blips below the detector's own floor


def _tonal_spans(waveform, sr):
    """Merged tonal runs as [(start, end, pitch_hz)] — pitch is the dominant in-frame peak frequency,
    averaged over the run. Pure numpy, fail-open (returns [])."""
    try:
        import numpy as np
        w = np.asarray(waveform, dtype="float32").reshape(-1)
    except Exception:
        return []
    if sr is None or sr <= 0 or len(w) < int(_FRAME_S * sr):
        return []
    lo_hz, hi_hz = config.V2_TONE_BAND_LOW_HZ, config.V2_TONE_BAND_HIGH_HZ
    emin, fmax = config.V2_TONE_BAND_ENERGY_MIN, config.V2_TONE_FLATNESS_MAX
    frame = int(_FRAME_S * sr)
    hop = max(1, int(_HOP_S * sr))
    freqs = np.fft.rfftfreq(frame, d=1.0 / sr)
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    win = np.hanning(frame).astype("float32")
    frames = []
    for i in range(0, len(w) - frame + 1, hop):
        seg = w[i:i + frame]
        if float(np.mean(seg * seg)) < 1e-7:
            continue
        mag = np.abs(np.fft.rfft(seg * win)) + 1e-12
        power = mag * mag
        band_ratio = float(power[band].sum() / power.sum())
        if band_ratio >= emin and float(np.exp(np.mean(np.log(mag))) / np.mean(mag)) <= fmax:
            frames.append((i / sr, (i + frame) / sr))
    return _merge_frames(frames, max_gap=_HOP_S * 1.5, min_len=_MIN_TONE_RUN_S)


def _merge_frames(frames, *, max_gap, min_len):
    """Merge adjacent tonal frames into candidate spans [(start, end)]. (Candidate detection only — the
    R1b confirmation recomputes purity + pitch on each span's own audio.)"""
    if not frames:
        return []
    frames.sort()
    runs = [list(frames[0])]
    for s, e in frames[1:]:
        if s - runs[-1][1] <= max_gap:
            runs[-1][1] = max(runs[-1][1], e)
        else:
            runs.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in runs if (e - s) >= min_len]


def tone_intervals(waveform, sr):
    """Candidate tonal spans as [(start, end)]. Used by the stage-trace harness."""
    return list(_tonal_spans(waveform, sr))


def _overlaps_speech(start, end, speech):
    return any(e > start and s < end for s, e in (speech or []))


def _purity_and_pitch(w, sr, start, end):
    """R1b (Box's VALIDATED measure): on the span's own audio, (median in-band energy share, median
    dominant pitch). Share = energy in 360-500 Hz over energy >100 Hz; pitch from bins >150 Hz. 50ms
    window / 10ms hop / 1024-FFT. Returns (0.0, 0.0) when the span is too short / silent."""
    import numpy as np
    y = np.asarray(w, dtype="float32").reshape(-1)[int(start * sr):int(end * sr)]
    n, hop, nfft = int(0.050 * sr), int(0.010 * sr), 1024
    if len(y) < n:
        return 0.0, 0.0
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    win = np.hanning(n)
    shares, pitches = [], []
    band = (f >= 360) & (f <= 500)
    denom = f > 100
    pm = f > 150
    for i in range(0, len(y) - n + 1, hop):
        z = y[i:i + n] * win
        if float((z ** 2).mean()) < 1e-7:
            continue
        p = np.abs(np.fft.rfft(z, nfft)) ** 2
        shares.append(float(p[band].sum() / (p[denom].sum() + 1e-12)))
        pitches.append(float(f[pm][int(np.argmax(p[pm]))]))
    if not shares:
        return 0.0, 0.0
    return float(np.median(shares)), float(np.median(pitches))


def _confirm_rings(spans, waveform, sr):
    """R1b: split no-speech candidate spans into (confirmed_rings, unconfirmed) by MEDIAN spectral PURITY
    measured on the span itself (not pitch spread). anchor = length >= V2_RING_MIN_CONFIRM_S AND purity >=
    V2_RING_PURITY_MIN; also-confirmed = purity >= V2_RING_NEAR_PURITY_MIN AND within V2_RING_NEAR_S and
    V2_RING_PITCH_TOL_HZ of an anchor; everything else is left untouched. This keeps dual-frequency
    (400+450) and warbling rings (which a pitch-spread test wrongly rejected) while preserving voice."""
    min_s, near_s, tol = config.V2_RING_MIN_CONFIRM_S, config.V2_RING_NEAR_S, config.V2_RING_PITCH_TOL_HZ
    pmin, near_pmin = config.V2_RING_PURITY_MIN, config.V2_RING_NEAR_PURITY_MIN
    stats = [(s, e, *_purity_and_pitch(waveform, sr, s, e)) for (s, e) in spans]   # (s,e,purity,pitch)
    anchors = [(s, e, pur, pit) for (s, e, pur, pit) in stats if (e - s) >= min_s and pur >= pmin]
    confirmed, unconfirmed = [], []
    for (s, e, pur, pit) in stats:
        if (e - s) >= min_s and pur >= pmin:
            confirmed.append((s, e))                    # anchor
            continue
        near = pur >= near_pmin and any(
            max(0.0, max(s - ae, as_ - e)) <= near_s and abs(pit - apit) <= tol
            for (as_, ae, apur, apit) in anchors)
        (confirmed if near else unconfirmed).append((s, e))
    return confirmed, unconfirmed


def confirmed_rings(waveform, sr):
    """Every confirmed ring in the recording as [(start, end)], whatever the speech detector says. Fail-open: []."""
    try:
        spans = _tonal_spans(waveform, sr)
        return sorted(_confirm_rings(spans, waveform, sr)[0]) if spans else []
    except Exception:
        return []


def _subtract(seg_start, seg_end, cuts):
    pieces = [(seg_start, seg_end)]
    for cs, ce in cuts:
        nxt = []
        for ps, pe in pieces:
            if ce <= ps or cs >= pe:
                nxt.append((ps, pe))
                continue
            if cs > ps:
                nxt.append((ps, min(cs, pe)))
            if ce < pe:
                nxt.append((max(ce, ps), pe))
        pieces = nxt
    return [(round(s, 3), round(e, 3)) for s, e in pieces if e - s > 1e-3]


def _bridge_no_speech(ring, speech, max_gap):
    """Merge consecutive ring spans across an intervening no-speech gap <= max_gap, so a tone·silence·tone
    cadence is removed as ONE region (not fragmented into extra hallucinated turns)."""
    if not ring:
        return []
    ring = sorted(ring)
    out = [list(ring[0])]
    for s, e in ring[1:]:
        if s - out[-1][1] <= max_gap and not _overlaps_speech(out[-1][1], s, speech):
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in out]


def _near_cut_edge(ps, pe, ring, tol):
    """True if the piece's start or end coincides (within tol) with a confirmed-ring boundary — i.e. an
    edge CREATED by subtracting a ring (R1.3), not an original segment edge."""
    for rs, re in ring:
        if abs(ps - re) <= tol or abs(pe - rs) <= tol:
            return True
    return False


_EMPTY = {"removed_seconds": 0.0, "confirmed_rings": [], "unconfirmed_spans": [], "dropped_pieces": []}


def suppress_ringback(diar_segments, waveform, sr, speech_intervals, confirm_tone=False):
    """Remove confirmed-ring spans from diar segments before chunking.

    Returns (filtered_segments, info). info carries removed_seconds + the R1.6 diagnostics
    (confirmed_rings, unconfirmed_spans, dropped_pieces with times). Fail-open: on any error returns the
    segments unchanged with the empty info. When confirm_tone is False, every no-speech tonal span is a
    ring (prior behaviour); when True, R1 confirmation + leftover-drop rules apply."""
    try:
        spans = _tonal_spans(waveform, sr)                      # [(s,e,pitch)]
        if not spans:
            return list(diar_segments), dict(_EMPTY)
        nospeech = [(s, e) for (s, e) in spans if not _overlaps_speech(s, e, speech_intervals)]
        if not nospeech:
            return list(diar_segments), dict(_EMPTY)
        if confirm_tone:
            confirmed, unconfirmed = _confirm_rings(nospeech, waveform, sr)   # R1b purity, BEFORE bridging
        else:
            confirmed, unconfirmed = list(nospeech), []
        if not confirmed:
            return list(diar_segments), {**dict(_EMPTY), "unconfirmed_spans": unconfirmed}
        ring = _bridge_no_speech(confirmed, speech_intervals, config.V2_RING_MAX_BRIDGE_S)
        out, removed, dropped = [], 0.0, []
        for seg in diar_segments:
            kept = _subtract(seg["start"], seg["end"], ring)
            removed += (seg["end"] - seg["start"]) - sum(e - s for s, e in kept)
            for (ps, pe) in kept:
                if confirm_tone and (pe - ps) < config.V2_RING_LEFTOVER_MAX_S \
                        and _near_cut_edge(ps, pe, ring, config.V2_RING_EDGE_TOL_S) \
                        and not _overlaps_speech(ps, pe, speech_intervals):
                    dropped.append((ps, pe))         # R1.3: tiny residual touching a ring, no speech
                    removed += pe - ps
                    continue
                out.append({"speaker": seg["speaker"], "start": ps, "end": pe})
        return out, {"removed_seconds": round(max(0.0, removed), 2), "confirmed_rings": ring,
                     "unconfirmed_spans": unconfirmed, "dropped_pieces": dropped}
    except Exception:
        return list(diar_segments), dict(_EMPTY)
