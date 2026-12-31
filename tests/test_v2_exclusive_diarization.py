"""P0-A: exclusive diarization + chunk attribution. With the exclusive (non-overlapping) partition
driving chunking and strict boundaries, NO audio interval is transcribed under two speaker IDs, and
padding/grouping never pulls in a neighbour's speech. The regular diarization is kept for overlap
diagnostics. Pure chunker + adapter tests — no GPU, no models."""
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

from backend.pipeline.speaker_chunker import chunk_speakers, _overlaps  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _cross_speaker_overlap(chunks):
    """Any pair of chunks with DIFFERENT speakers whose [start,end] ranges overlap = a duplicated span."""
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            a, b = chunks[i], chunks[j]
            if a.speaker != b.speaker and _overlaps((a.start, a.end), (b.start, b.end)):
                return (a, b)
    return None


def test_exclusive_partition_no_cross_speaker_overlap():
    # exclusive diarization = a clean partition (no two segments share time)
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0},
            {"speaker": "B", "start": 5.0, "end": 10.0},
            {"speaker": "A", "start": 10.0, "end": 15.0}]
    chunks = chunk_speakers(excl, 15.0, strict_boundaries=True)
    ck(_cross_speaker_overlap(chunks) is None,
       "no interval may be covered by two different-speaker chunks")


def test_strict_padding_does_not_cross_boundary():
    # 0.1s gap between speakers; the 0.2s pad would cross into B without the strict clamp
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0},
            {"speaker": "B", "start": 5.1, "end": 10.0}]
    chunks = chunk_speakers(excl, 10.0, strict_boundaries=True)
    a = next(c for c in chunks if c.speaker == "A")
    b = next(c for c in chunks if c.speaker == "B")
    ck(a.end <= b.start, f"A chunk must not pad into B's span: A.end={a.end} B.start={b.start}")


def test_regular_overlap_duplicates_without_fix():
    # documents the B1 bug: time-overlapping segments → both chunks cover the shared 4–6s span
    overlapping = [{"speaker": "A", "start": 0.0, "end": 6.0},
                   {"speaker": "B", "start": 4.0, "end": 10.0}]
    chunks = chunk_speakers(overlapping, 10.0)                 # no exclusive, no strict = current default
    ck(_cross_speaker_overlap(chunks) is not None,
       "baseline reproduces the duplication the fix removes")


def test_timestamps_and_identities_preserved():
    excl = [{"speaker": "A", "start": 1.0, "end": 4.0},
            {"speaker": "B", "start": 4.0, "end": 9.0}]
    chunks = chunk_speakers(excl, 9.0, strict_boundaries=True)
    ck({c.speaker for c in chunks} == {"A", "B"}, "distinct speaker identities preserved")
    ck(all(c.end > c.start for c in chunks), "every chunk keeps real timestamps")


def test_adapter_surfaces_exclusive_and_overlap_diag():
    # stub the pyannote call so the adapter is exercised without a model: regular overlaps, exclusive doesn't
    reg = [{"speaker": "A", "start": 0.0, "end": 6.0}, {"speaker": "B", "start": 4.0, "end": 10.0}]
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0}, {"speaker": "B", "start": 5.0, "end": 10.0}]
    fake = types.ModuleType("backend.pipeline.diarize")
    fake.diarize_both = lambda *a, **k: (reg, excl)
    sys.modules["backend.pipeline.diarize"] = fake
    from backend.engines.speaker.diarization import diarize
    d = diarize(waveform=None, sr=16000)
    ck(d.exclusive_segments and len(d.exclusive_segments) == 2, "exclusive_segments surfaced")
    ck(d.overlapping_speech and d.overlapping_speech[0]["speakers"] == ["A", "B"],
       "overlap diagnostics computed from the REGULAR segments")
    ck(len(d.segments) == 2, "regular segments retained")


def test_adapter_none_exclusive_when_unavailable():
    reg = [{"speaker": "A", "start": 0.0, "end": 6.0}]
    fake = types.ModuleType("backend.pipeline.diarize")
    fake.diarize_both = lambda *a, **k: (reg, None)
    sys.modules["backend.pipeline.diarize"] = fake
    from backend.engines.speaker.diarization import diarize
    d = diarize(waveform=None, sr=16000)
    ck(d.exclusive_segments is None, "older pyannote without exclusive output → None (runner falls back)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("P0-A exclusive-diarization tests OK")
