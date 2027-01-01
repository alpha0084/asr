"""R3: duplicate-speech reconciliation. Drops the shorter turn ONLY when all four conditions hold —
temporal overlap, in-order word similarity, exclusive-track ownership, AND an INDEPENDENT voice margin
that does not favour the turn's own label. Preserves backchannels, simultaneous speech, repeated phrases,
sub-0.5s turns, and anything with missing/uncertain voice evidence. Pure; no GPU/model.

NOTE: the voice margin here is INJECTED synthetically to exercise condition 4 — this is NOT independent
proof of production correctness (the real margin comes from the diarization embeddings on the box)."""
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

from backend.engines.speaker import dedupe  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _t(spk, s, e, text):
    return {"speaker": spk, "start": s, "end": e, "text": text}


# A long A turn 0..6 "hello how are you doing today"; a short B turn 2..3 that DUPLICATES part of it.
def _dup_case():
    turns = [_t("A", 0.0, 6.0, "hello how are you doing today"),
             _t("B", 2.0, 3.0, "how are you")]
    excl = [{"speaker": "A", "start": 0.0, "end": 6.0}]      # exclusive gives B's span to A
    return turns, excl


def test_all_conditions_plus_voice_drops_duplicate():
    turns, excl = _dup_case()
    # voice margin -0.2 → clearly favours the OTHER label → eligible to drop
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: -0.2)
    ck(len(dropped) == 1 and dropped[0]["speaker"] == "B", f"the duplicate B turn is dropped: {dropped}")
    ck(all(x["speaker"] == "A" for x in kept), "only the owning A turn remains")


def test_voice_unavailable_keeps_both():
    turns, excl = _dup_case()
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=None)
    ck(not dropped and len(kept) == 2, "voice evidence unavailable → preserve both (R3 blocker)")


def test_voice_favours_own_keeps_both():
    turns, excl = _dup_case()
    # margin 0.3 > 0.10 → voice strongly favours B's own label → genuine → keep
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: 0.3)
    ck(not dropped and len(kept) == 2, "voice favouring own label → keep both")


def test_different_words_backchannel_kept():
    turns = [_t("A", 0.0, 6.0, "hello how are you doing today"),
             _t("B", 2.0, 3.0, "mm hmm yes")]               # overlapping backchannel, DIFFERENT words
    excl = [{"speaker": "A", "start": 0.0, "end": 6.0}]
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: -0.2)
    ck(not dropped, "a backchannel with different words is not a duplicate → kept")


def test_no_time_overlap_repeated_phrase_kept():
    # same words but NO temporal overlap → genuine repetition, not duplicate recognition
    turns = [_t("A", 0.0, 3.0, "how are you"),
             _t("B", 10.0, 11.0, "how are you")]
    excl = [{"speaker": "A", "start": 0.0, "end": 3.0}, {"speaker": "B", "start": 10.0, "end": 11.0}]
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: -0.2)
    ck(not dropped, "repeated phrase with no time overlap is kept")


def test_sub_half_second_turn_kept():
    turns = [_t("A", 0.0, 6.0, "hello how are you doing today"),
             _t("B", 2.0, 2.4, "how are you")]              # 0.4s < MIN_DUR → not voice-tested
    excl = [{"speaker": "A", "start": 0.0, "end": 6.0}]
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: -0.2)
    ck(not dropped, "sub-0.5s turn is never dropped (not voice-tested)")


def test_exclusive_ownership_required():
    turns, _ = _dup_case()
    excl_b = [{"speaker": "B", "start": 2.0, "end": 3.0}]   # exclusive gives B's span to B → not owned by A
    kept, dropped = dedupe.reconcile_duplicates(turns, excl_b, voice_favor_own=lambda t: -0.2)
    ck(not dropped, "if the exclusive track does NOT give the span to the other speaker → keep")


def test_word_order_ratio():
    ck(dedupe._word_order_ratio(["a", "b"], ["x", "a", "y", "b"]) == 1.0, "in-order subsequence = 1.0")
    ck(dedupe._word_order_ratio(["b", "a"], ["a", "b"]) == 0.5, "out of order → partial")


# ---- P1: voice margin from pyannote voiceprints ----
def test_voice_margin_favours_own_positive():
    # a B turn whose embedding matches B's centroid, not A's → positive margin (favours own → keep)
    cents = {"A": [1.0, 0.0], "B": [0.0, 1.0]}
    m = dedupe.make_voice_margin(lambda t: [0.0, 1.0], cents)
    ck(m({"speaker": "B"}) > 0.5, "voiceprint matching own label → large positive margin")


def test_voice_margin_favours_other_negative():
    # a B turn whose embedding actually matches A → negative margin (does NOT favour own → droppable)
    cents = {"A": [1.0, 0.0], "B": [0.0, 1.0]}
    m = dedupe.make_voice_margin(lambda t: [1.0, 0.0], cents)
    ck(m({"speaker": "B"}) < 0.0, "voiceprint matching the OTHER label → negative margin")


def test_voice_margin_none_when_centroid_missing():
    m = dedupe.make_voice_margin(lambda t: [1.0, 0.0], {"A": [1.0, 0.0]})  # no B centroid, no 'other'
    ck(m({"speaker": "A"}) is None, "missing comparison centroid → None (uncertain → keep)")


def test_voice_margin_none_on_embed_failure():
    def _boom(t):
        raise RuntimeError("no model")
    m = dedupe.make_voice_margin(_boom, {"A": [1.0, 0.0], "B": [0.0, 1.0]})
    ck(m({"speaker": "B"}) is None, "embed failure → None (uncertain → keep)")


def test_margin_integrates_with_reconcile_drop():
    turns, excl = _dup_case()
    # B's voiceprint matches A (margin negative ≤ 0.10) AND all structural conditions hold → drop
    cents = {"A": [1.0, 0.0], "B": [0.0, 1.0]}
    voice = dedupe.make_voice_margin(lambda t: [1.0, 0.0], cents)   # the suspect B sounds like A
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=voice)
    ck(len(dropped) == 1, "real negative voice margin + structure → duplicate dropped")


def test_kept_repeats_are_explained_and_decide_nothing():
    turns = [{"speaker": "A", "start": 0.0, "end": 4.0, "text": "please send the form today sir"},
             {"speaker": "B", "start": 1.0, "end": 3.0, "text": "send the form today"}]
    for excl, margin, why in (([{"speaker": "B", "start": 1.0, "end": 3.0}], -0.3, "speaker_track_favours_own"),
                              ([{"speaker": "A", "start": 0.0, "end": 4.0}], 0.2, "voice_favours_own"),
                              ([{"speaker": "A", "start": 0.0, "end": 4.0}], None, "voice_evidence_unavailable")):
        log = []
        with_log = dedupe.reconcile_duplicates(turns, excl, lambda t: margin, kept_log=log)
        assert with_log == dedupe.reconcile_duplicates(turns, excl, lambda t: margin) and with_log[1] == []
        assert [x["kept"] for x in log] == [why], (why, log)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("R3 duplicate-reconciliation tests OK")
