"""NO-GO regression fixes verified against the ACTUAL production path (V2_CANDIDATE=E = playground +
core + indictrans2):
  P0  effective-config resolution + corrections wired to the playground chunker (strict boundaries).
  P1  ringback cadence (tone·silence·tone) collapses to ONE removed region — no fragmentation.
  P2  exclusive short-utterance DROP is measured; bounded recovery restores genuine short backchannels.
  P3  the production (playground) splitter cuts at quiet points, distinct from the fixed speaker_v2 cut.
CPU + chunk-level only; no GPU, no models."""
import os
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

from backend import config  # noqa: E402
from backend.pipeline import toneguard  # noqa: E402
from backend.pipeline.speaker_chunker import (chunk_speakers, chunk_speakers_playground,  # noqa: E402
                                              _overlaps, PREF_MAX_S)
from backend.engines.speaker.diarization import recover_short_overlaps  # noqa: E402

SR = 16000


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _cross(chunks):
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            a, b = chunks[i], chunks[j]
            if a.speaker != b.speaker and _overlaps((a.start, a.end), (b.start, b.end)):
                return True
    return False


# ---- P0: effective config under candidate E is the production path ----
def test_candidate_E_resolves_to_production_path():
    prev = config.V2_CANDIDATE
    try:
        config.V2_CANDIDATE = "E"
        cfg = config.candidate_config()
        ck(cfg["chunk_mode"] == "playground", f"E uses the playground chunker: {cfg}")
        ck(cfg["lid_backend"] == "core" and cfg["translator"] == "indictrans2", f"E = core+indictrans2: {cfg}")
    finally:
        config.V2_CANDIDATE = prev


def test_playground_strict_removes_cross_speaker_overlap():
    # exclusive (non-overlapping) segments through the PRODUCTION chunker with strict boundaries
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0}, {"speaker": "B", "start": 5.0, "end": 10.0}]
    chunks = chunk_speakers_playground(excl, 10.0, strict_boundaries=True)
    ck(not _cross(chunks), "production (playground) strict mode: no interval under two speakers")


def test_playground_without_strict_is_baseline():
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0}, {"speaker": "B", "start": 5.0, "end": 10.0}]
    # strict off = original playground behaviour (unchanged default)
    chunks = chunk_speakers_playground(excl, 10.0, strict_boundaries=False)
    ck(len(chunks) == 2, "baseline playground still produces one chunk per speaker group")


# ---- P1: ringback cadence collapses to one region ----
def _tone(freq, secs):
    t = np.arange(int(secs * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype("float32")


def _silence(secs):
    return np.zeros(int(secs * SR), dtype="float32")


def test_ring_cadence_not_fragmented():
    # tone 0-1.5, silence 1.5-3.5, tone 3.5-5 (classic ring cadence), no speech
    wav = np.concatenate([_tone(425, 1.5), _silence(2.0), _tone(425, 1.5)])
    segs = [{"speaker": "A", "start": 0.0, "end": 5.0}]
    out, info = toneguard.suppress_ringback(segs, wav, SR, speech_intervals=[])
    # the whole 0-5 ring region is removed as one block → at most one tiny remnant, not many fragments
    ck(len(out) <= 1, f"ring cadence must NOT fragment into multiple kept segments: {out}")
    ck(info["removed_seconds"] > 3.5, f"most of the ring region removed (bridged): {info['removed_seconds']}")


def test_ring_bridge_respects_speech_gap():
    # tone, then SPEECH in the gap, then tone → must NOT bridge across the speech (keep the speech)
    wav = np.concatenate([_tone(425, 1.5), _silence(2.0), _tone(425, 1.5)])
    segs = [{"speaker": "A", "start": 0.0, "end": 5.0}]
    out, info = toneguard.suppress_ringback(segs, wav, SR, speech_intervals=[(2.0, 3.0)])
    kept = [(s["start"], s["end"]) for s in out]
    ck(any(s <= 2.0 and e >= 3.0 for s, e in kept), f"speech between rings is preserved: {kept}")


# ---- P2: exclusive short-utterance drop measured + bounded recovery ----
def test_short_overlap_drop_is_measured():
    regular = [{"speaker": "A", "start": 0.0, "end": 10.0},
               {"speaker": "B", "start": 4.0, "end": 4.6}]     # a 0.6s backchannel during A
    exclusive = [{"speaker": "A", "start": 0.0, "end": 10.0}]   # exclusive gave it all to A
    segs, dropped, recovered = recover_short_overlaps(exclusive, regular, 0.0)
    ck(dropped == 1 and recovered == 0, f"drop measured, nothing restored when off: {dropped},{recovered}")
    ck(segs == exclusive, "max_s=0 leaves the exclusive partition unchanged (no blind restore)")


def test_short_overlap_recovered_when_enabled():
    regular = [{"speaker": "A", "start": 0.0, "end": 10.0},
               {"speaker": "B", "start": 4.0, "end": 4.6}]
    exclusive = [{"speaker": "A", "start": 0.0, "end": 10.0}]
    segs, dropped, recovered = recover_short_overlaps(exclusive, regular, 1.5)
    ck(recovered == 1, "the short B backchannel is recovered as its own segment")
    ck(any(s["speaker"] == "B" for s in segs), "recovered segment carries B's identity")


def test_long_overlap_not_recovered():
    regular = [{"speaker": "A", "start": 0.0, "end": 10.0},
               {"speaker": "B", "start": 3.0, "end": 9.0}]      # a 6s overlap — NOT a backchannel
    exclusive = [{"speaker": "A", "start": 0.0, "end": 10.0}]
    segs, dropped, recovered = recover_short_overlaps(exclusive, regular, 1.5)
    ck(recovered == 0, "a long overlap is never re-duplicated by the bounded recovery")


# ---- P3: production splitter cuts at quiet point, distinct from fixed ----
def _wave_quiet_dip(total_s, lo, hi):
    w = (0.4 * np.random.RandomState(2).randn(int(total_s * SR))).astype("float32")
    w[int(lo * SR):int(hi * SR)] = 0.0
    return w


def test_production_splitter_quiet_vs_fixed():
    segs = [{"speaker": "A", "start": 0.0, "end": 40.0}]
    wav = _wave_quiet_dip(40.0, 24.0, 24.3)
    pg = chunk_speakers_playground(segs, 40.0, waveform=wav, sr=SR)       # production (candidate E) splitter
    fixed = chunk_speakers(segs, 40.0, pause_aware=False)                 # speaker_v2 fixed cut
    pg_cut = pg[0].source_intervals[0][1]
    fixed_cut = fixed[0].source_intervals[0][1]
    ck(23.5 <= pg_cut <= 24.9, f"production splitter cuts at the quiet point: {pg_cut}")
    ck(abs(fixed_cut - PREF_MAX_S) < 0.01, f"fixed speaker_v2 cut at {PREF_MAX_S}s: {fixed_cut}")
    ck(abs(pg_cut - fixed_cut) > 0.3, "the chunk-mode switch demonstrably changes boundaries")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("P0–P3 quality-regression tests OK")
