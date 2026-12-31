"""P0-B: ringback suppression. A narrowband call-progress tone with NO VAD speech is detected and
removed from diarization segments before chunking; a greeting / IVR / first word (tone overlapping VAD
speech, or plain speech) is PRESERVED with original timestamps. No fixed-duration trim; fail-open."""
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


def _tone(freq, secs):
    t = np.arange(int(secs * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype("float32")


def _noise(secs):
    rng = np.random.RandomState(0)
    return (0.3 * rng.randn(int(secs * SR))).astype("float32")


def test_detects_ring_tone_not_noise():
    wav = np.concatenate([_tone(425, 2.0), _noise(2.0)])
    iv = toneguard.tone_intervals(wav, SR)
    ck(iv, "a 425 Hz ring tone must be detected")
    # the detected tonal span is in the first 2s, not the noise half
    ck(all(s < 2.1 for s, e in iv), f"tone only in the first 2s: {iv}")
    ck(max(e for _, e in iv) <= 2.2, "noise region is not flagged tonal")


def test_ring_only_segment_removed():
    wav = np.concatenate([_tone(425, 3.0), _noise(3.0)])
    segs = [{"speaker": "A", "start": 0.0, "end": 3.0}]      # a pure-ring 'turn'
    out, _i = toneguard.suppress_ringback(segs, wav, SR, speech_intervals=[])
    removed = _i["removed_seconds"]
    ck(removed > 1.0, f"most of the ring turn removed: {removed}")
    ck(not out or all(e - s < 1.0 for seg in out for s, e in [(seg['start'], seg['end'])]),
       f"ring-only turn effectively dropped: {out}")


def test_speech_segment_preserved_even_if_flagged():
    # tone present 0-2, speech 2-5; VAD reports speech 2-5 → that span must survive untouched
    wav = np.concatenate([_tone(425, 2.0), _noise(3.0)])
    segs = [{"speaker": "A", "start": 0.0, "end": 5.0}]
    out, _i = toneguard.suppress_ringback(segs, wav, SR, speech_intervals=[(2.0, 5.0)])
    removed = _i["removed_seconds"]
    ck(out, "the speech portion must be preserved")
    kept_end = max(e for seg in out for e in [seg["end"]])
    ck(abs(kept_end - 5.0) < 0.05, f"original end timestamp preserved: {kept_end}")
    # the leading ring (0-2, no speech) is trimmed, the 2-5 speech kept
    kept_start = min(seg["start"] for seg in out)
    ck(kept_start >= 1.5, f"leading ring trimmed, first words kept: {kept_start}")


def test_tone_overlapping_speech_is_kept():
    # a short greeting during the tone: VAD speech overlaps the tone → not 'confirmed ring' → kept
    wav = _tone(425, 2.0)
    segs = [{"speaker": "A", "start": 0.0, "end": 2.0}]
    out, _i = toneguard.suppress_ringback(segs, wav, SR, speech_intervals=[(0.5, 1.5)])
    removed = _i["removed_seconds"]
    ck(removed == 0.0 and out, "tonal span overlapping VAD speech is never trimmed")


def test_fail_open_on_bad_input():
    segs = [{"speaker": "A", "start": 0.0, "end": 2.0}]
    out, _i = toneguard.suppress_ringback(segs, None, SR, speech_intervals=None)
    removed = _i["removed_seconds"]
    ck(out == segs and removed == 0.0, "bad input → segments unchanged (never drop real audio on error)")


def test_unanswered_all_ring_dropped():
    wav = _tone(440, 6.0)                                    # 6s of ringing, nobody answered
    segs = [{"speaker": "A", "start": 0.0, "end": 6.0}]
    out, _i = toneguard.suppress_ringback(segs, wav, SR, speech_intervals=[])
    removed = _i["removed_seconds"]
    ck(removed > 4.0, f"unanswered ring largely removed: {removed}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("P0-B ringback-suppression tests OK")
