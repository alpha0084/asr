"""Unit tests for the speaker-aware chunker (pure logic, no models)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pipeline.speaker_chunker import chunk_speakers


def test_merges_same_speaker_small_gap():
    diar = [{"start": 0.0, "end": 8.0, "speaker": "A"},
            {"start": 8.3, "end": 15.0, "speaker": "A"}]      # gap 0.3 <= 0.4 -> merge
    chunks = chunk_speakers(diar, duration=20.0)
    assert len(chunks) == 1
    assert chunks[0].speaker == "A"
    assert len(chunks[0].source_intervals) == 2


def test_does_not_merge_across_speaker():
    diar = [{"start": 0.0, "end": 5.0, "speaker": "A"},
            {"start": 5.1, "end": 10.0, "speaker": "B"}]
    chunks = chunk_speakers(diar, duration=12.0)
    assert [c.speaker for c in chunks] == ["A", "B"]


def test_large_same_speaker_gap_splits():
    diar = [{"start": 0.0, "end": 5.0, "speaker": "A"},
            {"start": 7.0, "end": 12.0, "speaker": "A"}]      # gap 2.0 > 0.4 -> separate
    chunks = chunk_speakers(diar, duration=15.0)
    assert len(chunks) == 2


def test_hard_max_duration_enforced():
    diar = [{"start": 0.0, "end": 45.0, "speaker": "A"}]      # 45s > 30 hard cap
    chunks = chunk_speakers(diar, duration=50.0)
    assert all(c.duration <= 30.0 + 0.5 for c in chunks)      # +pad tolerance


def test_overlap_flagged_not_merged():
    diar = [{"start": 0.0, "end": 6.0, "speaker": "A"},
            {"start": 5.0, "end": 9.0, "speaker": "B"}]       # A and B overlap 5-6
    chunks = chunk_speakers(diar, duration=10.0)
    assert any(c.has_overlap for c in chunks)


def test_short_utterance_preserved():
    diar = [{"start": 0.0, "end": 0.8, "speaker": "A"}]       # "hello?" ~0.8s
    chunks = chunk_speakers(diar, duration=2.0)
    assert len(chunks) == 1 and chunks[0].speaker == "A"


def test_chronological_order():
    diar = [{"start": 10.0, "end": 12.0, "speaker": "B"},
            {"start": 0.0, "end": 3.0, "speaker": "A"}]
    chunks = chunk_speakers(diar, duration=15.0)
    assert chunks[0].start < chunks[1].start


def test_empty_input():
    assert chunk_speakers([], duration=10.0) == []


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print("chunker tests OK")
