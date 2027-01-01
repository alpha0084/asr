"""Cheap voice-activity pre-check — skip the GPU pipeline on blank / no-speech recordings.

Uses the Silero VAD that ships with faster-whisper (CPU, milliseconds, no model download), so a
dead-air / voicemail / hold-music recording never pays for Whisper + pyannote + the LLM. Runs on
the already-cleaned 16 kHz mono waveform, AFTER the loudness/denoise pass, so quiet-but-real
speech isn't mistaken for silence.
"""
from faster_whisper.vad import VadOptions, get_speech_timestamps


def speech_stats(waveform, sr) -> tuple[float, int]:
    """(total detected speech seconds, number of speech segments) in the waveform.

    Fail-OPEN: if the VAD itself errors we report 'infinite' speech so the gate never drops a
    real call — the worst case is we transcribe a blank one, never that we skip a good one.
    """
    try:
        ts = get_speech_timestamps(waveform, VadOptions(), sampling_rate=sr) or []
    except Exception:
        return (float("inf"), 1)
    total = sum((t["end"] - t["start"]) for t in ts) / float(sr or 16000)
    return (total, len(ts))


def _merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _outside(intervals, cuts):
    """The parts of `intervals` that lie outside `cuts`."""
    out = []
    for piece in intervals:
        parts = [piece]
        for cs, ce in cuts:
            parts = [p for s, e in parts for p in ((s, min(e, cs)), (max(s, ce), e)) if p[1] > p[0]]
        out += parts
    return out


def _seconds(intervals):
    return float(sum(e - s for s, e in intervals))


MIN_STRETCH_S = 0.3


def ring_safe_speech(waveform, sr):
    """Speech detection that ringing cannot blind. Returns (intervals, info), or (None, info) when the detector fails.

    Silero carries state from one moment to the next, and loud ringback leaves it deaf to the speech that follows.
    So the confirmed rings (toneguard's purity test, which speech mixed with ringing does not pass) are cut out and
    each stretch between them is examined on its own, at its original time. The plain result is always kept as well:
    this can only ADD speech. info["speech_seconds"] counts nothing inside a confirmed ring."""
    plain = speech_intervals(waveform, sr)
    if plain is None:
        return None, {"speech_seconds": None, "plain_seconds": None, "ring_seconds": 0.0}
    from . import toneguard
    rings = toneguard.confirmed_rings(waveform, sr)
    found = []
    if rings:
        cur, end = 0.0, len(waveform) / float(sr)
        for rs, re_ in sorted(rings) + [(end, end)]:
            if rs - cur >= MIN_STRETCH_S:
                part = speech_intervals(waveform[int(cur * sr):int(rs * sr)], sr)
                if part is None:
                    return None, {"speech_seconds": None, "plain_seconds": round(_seconds(plain), 2),
                                  "ring_seconds": round(_seconds(rings), 2)}
                found += [(s + cur, e + cur) for s, e in part]
            cur = max(cur, re_)
    clear = _merge(_outside(plain, rings) + found)
    return _merge(list(plain) + found), {"speech_seconds": round(_seconds(clear), 2),
                                         "plain_seconds": round(_seconds(plain), 2),
                                         "ring_seconds": round(_seconds(rings), 2)}


UNCERTAIN_MIN_S = 0.5


def no_speech_verdict(speech_s) -> str:
    """Why a call was skipped: 'confirmed' (next to no speech found) or 'uncertain' (some, but under the gate)."""
    return "confirmed" if speech_s < UNCERTAIN_MIN_S else "uncertain"


def speech_intervals(waveform, sr):
    """Detected speech regions as [(start_s, end_s), …] in SECONDS — the shape the playground-inspired
    chunker needs to clamp chunks onto real speech. get_speech_timestamps yields SAMPLE offsets, so we
    divide by the sample rate here (never pass raw sample counts to the chunker — that was the M1 crash).

    Returns None when the VAD is unavailable/errors (fail-open): the chunker treats None as 'no speech
    map' and keeps its padded bounds rather than clamping to nothing."""
    try:
        ts = get_speech_timestamps(waveform, VadOptions(), sampling_rate=sr) or []
    except Exception:
        return None
    r = float(sr or 16000)
    return [(t["start"] / r, t["end"] / r) for t in ts]
