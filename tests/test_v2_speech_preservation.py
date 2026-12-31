"""Rev-3 critical: exclusive diarization was removing quiet-speaker audio during CHUNK CONSTRUCTION
(the passage exists in exclusive output but VAD-clamping pulled the chunk bound inside the diarized
interval). The coverage invariant guarantees clamping only trims PADDING, never a detected speaker
interval — preserving quiet speech + short greetings while keeping zero cross-speaker duplication.
Pure chunker tests; no GPU."""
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

from backend.pipeline.speaker_chunker import (chunk_speakers_playground, chunk_speakers,  # noqa: E402
                                              coverage_loss, _covered, _overlaps)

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


def test_quiet_speaker_not_trimmed_by_vad_clamp():
    # A loud 0-5; B QUIET 5-9. Global VAD only sees A + a little bleed to 5.3 — nothing on B's quiet span.
    # Before the fix, _clamp_to_speech pulled B's chunk to [5,5.3], dropping 3.7s of real speaker audio.
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0}, {"speaker": "B", "start": 5.0, "end": 9.0}]
    vad = [(0.2, 5.3)]                                   # VAD misses the quiet speaker
    chunks = chunk_speakers_playground(excl, 9.0, speech_segments=vad, strict_boundaries=True)
    b = next(c for c in chunks if c.speaker == "B")
    ck(b.start <= 5.0 and b.end >= 9.0, f"B's quiet interval [5,9] must be fully covered: [{b.start},{b.end}]")
    ck(coverage_loss(excl, chunks) == 0.0, "no diarized speech lost in chunk construction")
    ck(not _cross(chunks), "still zero cross-speaker overlap")


def test_short_quiet_greeting_preserved():
    # a 0.5s quiet greeting by B at the very start, before A; VAD misses it
    excl = [{"speaker": "B", "start": 0.0, "end": 0.5}, {"speaker": "A", "start": 0.5, "end": 6.0}]
    chunks = chunk_speakers_playground(excl, 6.0, speech_segments=[(0.5, 6.0)], strict_boundaries=True)
    b = next(c for c in chunks if c.speaker == "B")
    ck(b.start <= 0.0 and b.end >= 0.5, f"short quiet greeting kept: [{b.start},{b.end}]")
    ck(coverage_loss(excl, chunks) == 0.0, "greeting not dropped")


def test_speaker_v2_path_also_preserves():
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0}, {"speaker": "B", "start": 5.0, "end": 9.0}]
    chunks = chunk_speakers(excl, 9.0, strict_boundaries=True)
    ck(coverage_loss(excl, chunks) == 0.0, "speaker_v2 chunker also covers every interval")


def test_coverage_loss_detects_dropped_interval():
    # a fabricated chunk set that drops B entirely → coverage_loss reports the lost seconds
    from backend.pipeline.speaker_chunker import Chunk
    excl = [{"speaker": "A", "start": 0.0, "end": 5.0}, {"speaker": "B", "start": 5.0, "end": 9.0}]
    only_a = [Chunk(chunk_id="c0", speaker="A", start=0.0, end=5.0)]
    ck(coverage_loss(excl, only_a) == 4.0, "4s of B is reported as unexplained loss")


def test_covered_union_math():
    ck(_covered(0.0, 10.0, [(0.0, 3.0), (2.0, 5.0), (8.0, 9.0)]) == 6.0, "union coverage = 5 + 1")
    ck(_covered(0.0, 10.0, []) == 0.0, "no intervals → zero covered")


def test_coverage_within_hard_max():
    # a full-length interval at the hard limit stays covered and bounded
    excl = [{"speaker": "A", "start": 0.0, "end": 28.0}]
    chunks = chunk_speakers_playground(excl, 28.0, strict_boundaries=True)
    ck(coverage_loss(excl, chunks) == 0.0, "28s interval fully covered")
    ck(all(c.end - c.start <= 28.0 + 0.01 for c in chunks), "chunks stay within the ASR input limit")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("Rev-3 speech-preservation + coverage-invariant tests OK")
