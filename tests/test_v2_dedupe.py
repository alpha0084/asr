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
    # voice margin 0.0 ≤ 0.10 → does NOT favour its own label → eligible to drop
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: 0.0)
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
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: 0.0)
    ck(not dropped, "a backchannel with different words is not a duplicate → kept")


def test_no_time_overlap_repeated_phrase_kept():
    # same words but NO temporal overlap → genuine repetition, not duplicate recognition
    turns = [_t("A", 0.0, 3.0, "how are you"),
             _t("B", 10.0, 11.0, "how are you")]
    excl = [{"speaker": "A", "start": 0.0, "end": 3.0}, {"speaker": "B", "start": 10.0, "end": 11.0}]
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: 0.0)
    ck(not dropped, "repeated phrase with no time overlap is kept")


def test_sub_half_second_turn_kept():
    turns = [_t("A", 0.0, 6.0, "hello how are you doing today"),
             _t("B", 2.0, 2.4, "how are you")]              # 0.4s < MIN_DUR → not voice-tested
    excl = [{"speaker": "A", "start": 0.0, "end": 6.0}]
    kept, dropped = dedupe.reconcile_duplicates(turns, excl, voice_favor_own=lambda t: 0.0)
    ck(not dropped, "sub-0.5s turn is never dropped (not voice-tested)")


def test_exclusive_ownership_required():
    turns, _ = _dup_case()
    excl_b = [{"speaker": "B", "start": 2.0, "end": 3.0}]   # exclusive gives B's span to B → not owned by A
    kept, dropped = dedupe.reconcile_duplicates(turns, excl_b, voice_favor_own=lambda t: 0.0)
    ck(not dropped, "if the exclusive track does NOT give the span to the other speaker → keep")


def test_word_order_ratio():
    ck(dedupe._word_order_ratio(["a", "b"], ["x", "a", "y", "b"]) == 1.0, "in-order subsequence = 1.0")
    ck(dedupe._word_order_ratio(["b", "a"], ["a", "b"]) == 0.5, "out of order → partial")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("R3 duplicate-reconciliation tests OK")
