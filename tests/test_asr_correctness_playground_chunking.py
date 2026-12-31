"""V2 correctness (playground restoration): playground-inspired speaker-aware chunking. Verifies the
new rules (join larger gaps, cut long speech at the quietest instant, clamp to VAD speech, 28s Core
cap) WITHOUT regressing the invariants (speaker-pure, never merge across speakers, preserve timestamps
+ short utterances, flag overlap). Pure CPU, synthetic diarization/waveform — no GPU/model."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
import numpy as np  # noqa: E402
from backend.pipeline.speaker_chunker import (  # noqa: E402
    chunk_speakers, chunk_speakers_playground, _quietest_cut, PLAYGROUND_MAX_S)


def ck(c, m):
    if not c:
        raise AssertionError(m)


def seg(s, e, spk):
    return {"start": s, "end": e, "speaker": spk}


def test_joins_larger_gap_than_default():
    # a 0.6s gap: the default (0.4 merge-gap) splits; playground (0.8) joins into one chunk
    diar = [seg(0.0, 2.0, "A"), seg(2.6, 4.0, "A")]
    ck(len(chunk_speakers(diar, 5.0)) == 2, "default splits a 0.6s gap")
    pg = chunk_speakers_playground(diar, 5.0)
    ck(len(pg) == 1 and pg[0].speaker == "A", "playground joins a <=0.8s same-speaker gap")


def test_never_merges_across_speakers():
    diar = [seg(0.0, 2.0, "A"), seg(2.1, 4.0, "B"), seg(4.1, 6.0, "A")]
    pg = chunk_speakers_playground(diar, 7.0)
    ck([c.speaker for c in pg] == ["A", "B", "A"], f"speaker-pure, order preserved: {[c.speaker for c in pg]}")
    for c in pg:
        ck(len(set(s for _, _, s in [(c.start, c.end, c.speaker)])) == 1, "each chunk one speaker")


def test_caps_at_core_limit():
    diar = [seg(0.0, 70.0, "A")]                       # 70s continuous → must be cut to <=28s pieces
    pg = chunk_speakers_playground(diar, 70.0)
    ck(all(c.duration <= PLAYGROUND_MAX_S + 0.3 for c in pg), f"all <=28s: {[c.duration for c in pg]}")
    ck(len(pg) >= 3, "70s split into multiple pieces")
    # contiguous coverage, chronological, timestamps preserved
    ck(pg[0].start == 0.0 and abs(pg[-1].end - 70.0) < 0.5, "spans the whole region")


def test_cuts_at_quietest_moment():
    sr = 16000
    # loud everywhere except a silent valley at ~26s — the long-region cut should land in the valley
    w = (np.ones(int(30 * sr), dtype="float32") * 0.5)
    w[int(25.5 * sr):int(26.5 * sr)] = 0.0
    t = _quietest_cut(w, sr, 22.4, 28.0)
    ck(25.4 <= t <= 26.6, f"cut lands in the silent valley, got {t}")


def test_quietest_cut_without_audio_is_deterministic():
    ck(_quietest_cut(None, None, 10.0, 28.0) == 28.0, "no audio → fixed fallback cut (search_hi)")


def test_padding_clamps_to_speech_but_interval_preserved():
    # Padding beyond the diarized interval is trimmed to detected speech (no silence annexed), but the
    # diarized interval itself is ALWAYS fully covered — clamping may only remove padding (Rev-3 fix).
    diar = [seg(2.0, 4.0, "A")]
    pg = chunk_speakers_playground(diar, 10.0, speech_segments=[(2.0, 4.0)])  # speech == the turn only
    ck(pg[0].start >= 2.0 - 0.21 and pg[0].start <= 2.0 + 1e-6, f"leading pad trimmed to speech: {pg[0].start}")
    ck(pg[0].end <= 4.0 + 0.21 and pg[0].end >= 4.0 - 1e-6, f"trailing pad trimmed to speech: {pg[0].end}")


def test_quiet_edges_of_a_turn_are_not_trimmed():
    # diarized turn 2..4, but VAD only detects the loud MIDDLE 2.5..3.5 — the quiet edges must NOT be
    # clamped away (that was the ~35s production speech-loss defect).
    diar = [seg(2.0, 4.0, "A")]
    pg = chunk_speakers_playground(diar, 10.0, speech_segments=[(2.5, 3.5)])
    ck(pg[0].start <= 2.0 and pg[0].end >= 4.0, f"whole diarized turn kept, quiet edges intact: {pg[0].start},{pg[0].end}")


def test_short_utterance_not_dropped():
    # a 0.3s utterance with NO overlapping VAD speech must still survive (fall back to its own span)
    diar = [seg(5.0, 5.3, "B")]
    pg = chunk_speakers_playground(diar, 10.0, speech_segments=[(0.0, 1.0)])
    ck(len(pg) == 1 and pg[0].end > pg[0].start, "short utterance preserved despite no matching VAD speech")


def test_overlap_flagged_and_timestamps_preserved():
    diar = [seg(0.0, 3.0, "A"), seg(2.5, 5.0, "B")]    # A and B overlap 2.5..3.0
    pg = chunk_speakers_playground(diar, 6.0)
    ck(any(c.has_overlap for c in pg), "overlap flagged")
    for c in pg:
        ck(c.source_intervals and all(isinstance(x, tuple) for x in c.source_intervals), "source intervals kept")


def test_empty_diarization():
    ck(chunk_speakers_playground([], 10.0) == [], "no segments → no chunks")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("playground chunking tests OK")
