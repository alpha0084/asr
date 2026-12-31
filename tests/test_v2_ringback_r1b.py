"""R1b (Box's three new tests): a confirmed ring is decided by MEDIAN spectral PURITY on the span, not
pitch spread — so dual-frequency (400+450) and warbling (AM) rings are cut, while a voiced note with
harmonics is kept. These fail on 1e1f2cc (the pitch-spread test). Pure CPU, synthetic audio."""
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

SR = 16000


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _t(secs):
    return np.arange(int(secs * SR)) / SR


def _removed(seg_end, out):
    kept = sorted((s["start"], s["end"]) for s in out)
    cov, cur = 0.0, 0.0
    for s, e in kept:
        cov += max(0.0, e - max(s, cur)); cur = max(cur, e)
    return seg_end - cov


def _sr(segs, wav, speech=()):
    return toneguard.suppress_ringback(segs, wav, SR, list(speech), confirm_tone=True)


def test_dual_frequency_ring_cut():
    # 400+450 Hz sum, 0.42 on / 0.2 off / 0.42 on → BOTH tones are confirmed rings and cut
    on1 = 0.4 * (np.sin(2 * np.pi * 400 * _t(0.42)) + np.sin(2 * np.pi * 450 * _t(0.42)))
    off = np.zeros(int(0.2 * SR), "float32")
    on2 = 0.4 * (np.sin(2 * np.pi * 400 * _t(0.42)) + np.sin(2 * np.pi * 450 * _t(0.42)))
    wav = np.concatenate([on1, off, on2]).astype("float32")
    total = len(wav) / SR
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": round(total, 3)}], wav)
    ck(len(info["confirmed_rings"]) >= 1, f"dual-frequency ring confirmed: {info['confirmed_rings']}")
    ck(_removed(total, out) > 0.7, f"both dual-frequency tones cut: removed={_removed(total, out):.2f}")


def test_warbling_am_ring_cut():
    # 413 Hz amplitude-modulated at ~25 Hz (sidebands ~388 & ~438 Hz), 0.45 s → cut
    t = _t(0.45)
    wav = ((1.0 + 0.8 * np.sin(2 * np.pi * 25 * t)) * np.sin(2 * np.pi * 413 * t) * 0.4).astype("float32")
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.45}], wav)
    ck(info["confirmed_rings"], f"warbling AM ring confirmed: {info}")
    ck(_removed(0.45, out) > 0.3, f"warbling ring cut: removed={_removed(0.45, out):.2f}")


def test_voiced_note_with_harmonics_kept():
    # 432 Hz voiced note with harmonics (out-of-band energy lowers purity below 0.95), 0.34 s → kept
    t = _t(0.34)
    wav = (0.5 * np.sin(2 * np.pi * 432 * t) + 0.25 * np.sin(2 * np.pi * 864 * t)
           + 0.15 * np.sin(2 * np.pi * 1296 * t)).astype("float32")
    out, info = _sr([{"speaker": "A", "start": 0.0, "end": 0.34}], wav)
    ck(not info["confirmed_rings"], f"voiced note must NOT be confirmed a ring: {info}")
    ck(_removed(0.34, out) < 0.05, "voiced note with harmonics is preserved")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("R1b dual-frequency / warble / voiced tests OK")
