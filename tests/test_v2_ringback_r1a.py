"""R1 + R1a (Box): confirmed-tone ringing suppression (behind V2_RINGBACK_CONFIRM_TONE).

Duration alone is UNSAFE — a confirmed ring must be a PURE TONE (stable pitch, energy concentrated
in-band). Genuine short voice (0.30s / 0.53s) has harmonics + pitch movement → NOT a pure tone → kept.
Residual fragments are dropped only when tiny AND touching a confirmed ring AND no speech. Padding must
not re-enter a confirmed ring. NO claim of complete preservation: speech mixed with loud ringing can
still be lost. Pure CPU, synthetic audio."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("V2_TONE_BAND_LOW_HZ", "380")
os.environ.setdefault("V2_TONE_BAND_HIGH_HZ", "480")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)

import numpy as np  # noqa: E402

from backend.pipeline import toneguard  # noqa: E402
from backend.pipeline.speaker_chunker import chunk_speakers_playground  # noqa: E402

SR = 16000


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _tone(freq, secs):
    """A PURE tone (constant single frequency) — a real ring."""
    t = np.arange(int(secs * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype("float32")


def _voice(freq, secs):
    """Voice-like: a wobbling fundamental (pitch movement) + harmonics (out-of-band energy). Passes the
    loose tonal detector but FAILS the pure-tone gate → must be preserved (R1a)."""
    t = np.arange(int(secs * SR)) / SR
    fm = freq + 25.0 * np.sin(2 * np.pi * 5.0 * t)          # ±25 Hz pitch wobble
    phase = 2 * np.pi * np.cumsum(fm) / SR
    sig = 0.5 * np.sin(phase) + 0.22 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)
    return sig.astype("float32")


def _sr(segs, wav, speech=()):
    return toneguard.suppress_ringback(segs, wav, SR, list(speech), confirm_tone=True)


def _removed_span(seg_end, out):
    """Total of [0,seg_end] NOT covered by any kept piece."""
    kept = sorted((s["start"], s["end"]) for s in out)
    cov, cur = 0.0, 0.0
    for s, e in kept:
        cov += max(0.0, e - max(s, cur)); cur = max(cur, e)
    return seg_end - cov


# ---- pure-tone confirmation ----
def test_pure_long_tone_is_cut():
    wav = _tone(400, 0.42)
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.42}], wav)
    ck(info["confirmed_rings"], "a 0.42s pure 400Hz tone is a confirmed ring")
    ck(_removed_span(0.42, out) > 0.3, f"it is cut: {out}")


def test_genuine_voice_030s_kept():
    wav = _voice(430, 0.30)
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.30}], wav)
    ck(not info["confirmed_rings"], f"0.30s voice must NOT be confirmed a ring: {info}")
    ck(_removed_span(0.30, out) < 0.05, "0.30s genuine voice is preserved (R1a)")


def test_genuine_voice_053s_kept():
    wav = _voice(430, 0.53)
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.53}], wav)
    ck(not info["confirmed_rings"], f"0.53s voice must NOT be confirmed a ring: {info}")
    ck(_removed_span(0.53, out) < 0.05, "0.53s genuine voice is preserved (R1a)")


def test_short_pure_tone_alone_is_kept():
    # 0.25s pure tone, not near any long tone → unconfirmed (duration insufficient) → kept
    wav = _tone(450, 0.25)
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.25}], wav)
    ck(not info["confirmed_rings"] and _removed_span(0.25, out) < 0.05,
       f"isolated 0.25s tone kept (under min, not near a long ring): {info}")


def test_short_tone_near_long_tone_is_cut():
    # 0.42s tone, 1s gap, then 0.27s tone at the same pitch → the short one is confirmed by proximity
    wav = np.concatenate([_tone(400, 0.42), np.zeros(int(1.0 * SR), "float32"), _tone(400, 0.27)])
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 1.69}], wav)
    rings = info["confirmed_rings"]
    ck(any(abs(s - 1.42) < 0.1 for s, e in rings) or any(e > 1.4 for s, e in rings),
       f"the 0.27s tone 1s after a 0.42s tone is confirmed: {rings}")


# ---- residual-fragment rule (R1.3) ----
def test_tiny_fragment_touching_ring_dropped():
    # segment 0..0.47 over a confirmed 0.42s ring → 0.05s leftover whose start is a cut edge → dropped
    wav = np.concatenate([_tone(400, 0.42), _tone(400, 0.05)])  # all tone; leftover touches the ring edge
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.47}], wav)
    ck(info["dropped_pieces"], f"a <0.10s residual touching a ring is dropped: {info}")


def test_tiny_fragment_not_touching_ring_kept():
    # a 0.05s voiced piece far from any ring → kept (no global minimum duration)
    wav = np.concatenate([_tone(400, 0.42), np.zeros(int(1.0 * SR), "float32"), _voice(430, 0.05)])
    out, info = _sr([{"speaker": "A", "start": 1.42, "end": 1.47}], wav)
    ck(any(abs(s["start"] - 1.42) < 0.05 for s in out), f"short piece not touching a ring is kept: {out}")


def test_tiny_fragment_touching_ring_but_speech_kept():
    wav = np.concatenate([_tone(400, 0.42), _tone(400, 0.05)])
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.47}], wav, speech=[(0.42, 0.47)])
    ck(any(s["end"] > 0.42 for s in out), "a residual overlapping detected speech is kept")


def test_speech_right_after_ring_keeps_first_100ms():
    # 0.42s ring then speech 0.42..2.0 (VAD speech there) → ring cut, first 0.1s of speech kept
    wav = np.concatenate([_tone(400, 0.42), _voice(200, 1.58)])
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 2.0}], wav, speech=[(0.42, 2.0)])
    first = min(s["start"] for s in out)
    ck(first <= 0.52, f"a 'hello' right after a ring keeps its first 0.1s: start={first}")


# ---- R1.5: padding cannot re-enter a confirmed ring ----
def test_padding_does_not_reenter_ring():
    # speaker B at 0.5..2.0; a confirmed ring at 0.0..0.42 just before it. B's leading pad must not reach <0.42
    segs = [{"speaker": "B", "start": 0.5, "end": 2.0}]
    chunks = chunk_speakers_playground(segs, 2.0, forbidden=[(0.0, 0.42)])
    b = chunks[0]
    ck(b.start >= 0.42 - 1e-6, f"padding must not extend back into the confirmed ring: {b.start}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("R1/R1a confirmed-tone ringing tests OK")
