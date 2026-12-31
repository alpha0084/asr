"""P0-D: pause-aware splitting. An over-long single-speaker run is pre-split at the QUIETEST instant
(reusing the playground quiet-cut) instead of a fixed boundary, so cuts avoid landing mid-word, while
respecting speaker boundaries and the ASR duration limit. Default (flag off) = fixed-cut baseline."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)

import numpy as np  # noqa: E402

from backend.pipeline.speaker_chunker import chunk_speakers, PREF_MAX_S  # noqa: E402

SR = 16000


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _wave_with_quiet_dip(total_s, dip_lo, dip_hi):
    """Loud everywhere except a quiet dip in [dip_lo, dip_hi] — the natural place to split."""
    w = (0.4 * np.random.RandomState(1).randn(int(total_s * SR))).astype("float32")
    w[int(dip_lo * SR):int(dip_hi * SR)] = 0.0
    return w


def test_pause_aware_cuts_at_quiet_point():
    # one 40s speaker run; quiet dip at 24.0–24.3s sits inside the [20,25] search window
    segs = [{"speaker": "A", "start": 0.0, "end": 40.0}]
    wav = _wave_with_quiet_dip(40.0, 24.0, 24.3)
    chunks = chunk_speakers(segs, 40.0, pause_aware=True, waveform=wav, sr=SR)
    first_end = chunks[0].source_intervals[0][1]
    ck(23.5 <= first_end <= 24.6, f"cut lands in the quiet dip, not the fixed 25s: {first_end}")


def test_fixed_split_is_baseline():
    segs = [{"speaker": "A", "start": 0.0, "end": 40.0}]
    wav = _wave_with_quiet_dip(40.0, 24.0, 24.3)
    chunks = chunk_speakers(segs, 40.0, pause_aware=False, waveform=wav, sr=SR)
    first_end = chunks[0].source_intervals[0][1]
    ck(abs(first_end - PREF_MAX_S) < 0.01, f"default = fixed {PREF_MAX_S}s cut: {first_end}")


def test_respects_speaker_boundaries():
    # two speakers; pause-aware must never merge/cut across the speaker change
    segs = [{"speaker": "A", "start": 0.0, "end": 10.0},
            {"speaker": "B", "start": 10.0, "end": 20.0}]
    wav = _wave_with_quiet_dip(20.0, 9.9, 10.1)
    chunks = chunk_speakers(segs, 20.0, pause_aware=True, waveform=wav, sr=SR)
    ck({c.speaker for c in chunks} == {"A", "B"}, "both speakers preserved")
    for c in chunks:
        ck(c.duration <= PREF_MAX_S + 0.5, f"no chunk exceeds the ASR limit: {c.duration}")


def test_all_pieces_within_limit():
    segs = [{"speaker": "A", "start": 0.0, "end": 70.0}]        # needs multiple splits
    wav = _wave_with_quiet_dip(70.0, 24.0, 24.3)
    chunks = chunk_speakers(segs, 70.0, pause_aware=True, waveform=wav, sr=SR)
    for c in chunks:
        ck(c.duration <= PREF_MAX_S + 0.5, f"every piece within the Core input limit: {c.duration}")
    ck(len(chunks) >= 3, f"a 70s run splits into multiple pieces: {len(chunks)}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("P0-D pause-aware-split tests OK")
