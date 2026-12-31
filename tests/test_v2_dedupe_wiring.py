"""R3 wiring: pyannote's own voiceprints reach the duplicate gate, aligned to labels, conservatively. CPU, fake model."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "dotenv" not in sys.modules:
    m = types.ModuleType("dotenv"); m.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = m

import numpy as np  # noqa: E402

from backend import config  # noqa: E402
from backend.engines.speaker import dedupe, diarization  # noqa: E402
from backend.pipeline import diarize as dz  # noqa: E402

SR = 16000


class _Ann:
    def __init__(self, tracks): self.t = tracks
    def labels(self): return sorted({s for _, _, s in self.t})
    def itertracks(self, yield_label=True):
        for a, b, s in self.t:
            yield types.SimpleNamespace(start=a, end=b), None, s


def _out(rows, tracks=((0.0, 5.0, "SPEAKER_00"), (3.0, 4.0, "SPEAKER_01"))):
    a = _Ann(list(tracks))
    return types.SimpleNamespace(speaker_diarization=a, exclusive_speaker_diarization=a,
                                 speaker_embeddings=None if rows is None else np.array(rows, dtype="float32"))


def test_rows_follow_labels():
    v = dz._voiceprints_from(_out([[1, 0], [0, 1]]))
    assert list(v["SPEAKER_00"]) == [1, 0] and list(v["SPEAKER_01"]) == [0, 1]


def test_padded_nan_or_misaligned_rows_are_not_evidence():
    assert set(dz._voiceprints_from(_out([[1, 0], [0, 0]]))) == {"SPEAKER_00"}
    assert set(dz._voiceprints_from(_out([[1, 0], [float("nan"), 1]]))) == {"SPEAKER_00"}
    assert dz._voiceprints_from(_out([[1, 0]])) == {} and dz._voiceprints_from(_out(None)) == {}


def test_missing_other_voiceprint_keeps_turn():
    m = dedupe.make_voice_margin(lambda t: [1.0, 0.0], {"SPEAKER_00": np.array([1.0, 0.0])})
    assert m({"speaker": "SPEAKER_01"}) is None and m({"speaker": "SPEAKER_00"}) is None
    z = dedupe.make_voice_margin(lambda t: [1.0, 0.0], {"a": [0.0, 0.0], "b": [1.0, 0.0]})
    assert z({"speaker": "a"}) is None and z({"speaker": "b"}) is None


def _with(flag, rows):
    old = config.V2_DEDUPE_OVERLAP_TURNS, dz._run_pipeline
    config.V2_DEDUPE_OVERLAP_TURNS = flag; dz._run_pipeline = lambda *a: _out(rows)
    try:
        return diarization.diarize(np.zeros(SR * 6, "float32"), SR, num_speakers=2)
    finally:
        config.V2_DEDUPE_OVERLAP_TURNS, dz._run_pipeline = old


def test_flag_off_carries_nothing_and_segments_match():
    off, on = _with(False, [[1, 0], [0, 1]]), _with(True, [[1, 0], [0, 1]])
    assert off.speaker_embeddings is None and off.embed_turn is None
    assert set(on.speaker_embeddings) == {"SPEAKER_00", "SPEAKER_01"} and callable(on.embed_turn)
    assert off.segments == on.segments and off.exclusive_segments == on.exclusive_segments


def test_embed_span_uses_loaded_model_only():
    old = dz._pipeline
    try:
        dz._pipeline = None
        assert dz.embed_span(np.zeros(SR, "float32"), SR, 0, 1) is None        # nothing is loaded here
        import torch  # noqa: F401
        class M:
            sample_rate, min_num_samples = SR, 1000
            def __call__(self, x): return np.array([[float(x.shape[-1]), 1.0]])
        dz._pipeline = types.SimpleNamespace(_embedding=M())
        w = np.ones(SR * 2, "float32")
        assert dz.embed_span(w, SR, 0.5, 1.0)[0] == SR // 2
        assert dz.embed_span(w, SR, 0.5, 0.51) is None and dz.embed_span(w, 8000, 0, 1) is None
    finally:
        dz._pipeline = old


def test_longer_turn_that_is_itself_dropped_cannot_justify_a_drop():
    t = [dict(speaker="A", start=0.0, end=9.0, text="a b c d e f"), dict(speaker="B", start=1.0, end=4.0, text="a b c"),
         dict(speaker="A", start=1.5, end=3.0, text="a b")]
    ex = [dict(speaker="A", start=0.0, end=9.0)]
    kept, dropped = dedupe.reconcile_duplicates(t, exclusive_segments=ex, voice_favor_own=lambda x: -0.5)
    assert [d["index"] for d in dropped] == [1] and len(kept) == 2


def test_scattered_words_and_short_replies_are_kept():
    long = "good morning my friend is it true that isn't how we met but that is my old name sir"
    ex = [dict(speaker="A", start=0.0, end=9.0)]
    for text in ("isn't that my name", "okay sir", "no"):
        t = [dict(speaker="A", start=0.0, end=9.0, text=long + " okay sir no"), dict(speaker="B", start=1.0, end=3.0, text=text)]
        assert dedupe.reconcile_duplicates(t, exclusive_segments=ex, voice_favor_own=lambda x: -0.5)[1] == [], text
    t = [dict(speaker="A", start=0.0, end=9.0, text=long), dict(speaker="B", start=1.0, end=3.0, text="That is my old name.")]
    assert len(dedupe.reconcile_duplicates(t, exclusive_segments=ex, voice_favor_own=lambda x: -0.5)[1]) == 1
    assert dedupe.reconcile_duplicates(t, exclusive_segments=ex, voice_favor_own=lambda x: -0.04)[1] == []
    assert dedupe.reconcile_duplicates(t, exclusive_segments=ex, voice_favor_own=lambda x: None)[1] == []


def test_talk_time_loses_only_the_dropped_spans():
    segs = [dict(speaker="A", start=0.0, end=4.0), dict(speaker="B", start=1.0, end=3.0), dict(speaker="B", start=5.0, end=6.0),
            dict(speaker="A", start=8.0, end=9.0)]
    got = dedupe.without_dropped(segs, [dict(speaker="B", start=1.0, end=2.5)])
    assert [(g["speaker"], g["start"], g["end"]) for g in got] == [("A", 0.0, 4.0), ("B", 2.5, 3.0), ("B", 5.0, 6.0), ("A", 8.0, 9.0)]
    mid = dedupe.without_dropped(segs, [dict(speaker="A", start=1.0, end=2.0)])
    assert [(g["start"], g["end"]) for g in mid if g["speaker"] == "A"] == [(0.0, 1.0), (2.0, 4.0), (8.0, 9.0)]
    assert dedupe.without_dropped(segs, []) == segs


def test_missing_no_or_number_keeps_the_turn():
    ex = [dict(speaker="A", start=0.0, end=9.0)]
    def dropped(short, long):
        t = [dict(speaker="A", start=0.0, end=9.0, text=long), dict(speaker="B", start=1.0, end=3.0, text=short)]
        return len(dedupe.reconcile_duplicates(t, exclusive_segments=ex, voice_favor_own=lambda x: -0.5)[1])
    assert dropped("are you available in whatsapp sir? No.", "okay are you available in whatsapp sir") == 0
    assert dropped("are you available in whatsapp sir? No.", "no no sorry are you available in whatsapp sir thank you so much bye bye") == 0
    assert dropped("please send it before today 500", "please send it before today") == 0
    assert dropped("\u0905\u092d\u0940 \u092c\u093e\u0924 \u0915\u0930 \u0938\u0915\u0924\u0947 \u0928\u0939\u0940\u0902", "\u0905\u092d\u0940 \u092c\u093e\u0924 \u0915\u0930 \u0938\u0915\u0924\u0947 \u0939\u0948\u0902") == 0
    assert dropped("no I am not interested", "sir no I am not interested today") == 1


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("ok", n)
    print("R3 wiring tests OK")
