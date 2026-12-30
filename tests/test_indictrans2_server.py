"""F1: IndicTrans2 service — the PURE text-splitting + item-assembly logic (no torch/model). Verifies the
documented tested behaviour: split at sentence boundaries → ≤40 words → recursively ≤256 tokens, pieces
re-joined per item, request ids + ordering preserved, items never dropped."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation import indictrans2_server as S  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


_words = lambda s: len(s.split())


def test_sentence_split():
    ps = S.pieces_for("Hello there. How are you? Fine! नमस्ते।", lambda s: 1)
    ck(ps == ["Hello there.", "How are you?", "Fine!", "नमस्ते।"], f"split on .?! and danda: {ps}")


def test_word_cap_40():
    sent = " ".join(["w%d" % i for i in range(95)])        # one 95-word sentence, no boundary
    ps = S.pieces_for(sent, lambda s: 1)                   # token count tiny → only the word cap applies
    ck(len(ps) == 3 and all(_words(p) <= 40 for p in ps), f"≤40 words per piece: {[_words(p) for p in ps]}")


def test_recursive_token_split():
    # a 30-word piece (under the word cap) but "over 256 tokens" per the fake counter → recursively halved
    sent = " ".join(["tok"] * 30)
    count = lambda s: _words(s) * 20                       # 30 words = 600 "tokens" > 256
    ps = S.pieces_for(sent, count, max_tokens=256)
    ck(len(ps) > 1 and all(count(p) <= 256 for p in ps), f"recursively ≤256 tokens: {[count(p) for p in ps]}")
    ck(sum(_words(p) for p in ps) == 30, "no words lost in the recursive split")


def test_single_overlong_token_not_dropped():
    ps = S.pieces_for("supercalifragilistic", lambda s: 9999)   # one token over the limit, unsplittable
    ck(ps == ["supercalifragilistic"], f"an unsplittable over-long token is kept, not dropped: {ps}")


def test_empty_item_yields_no_pieces():
    ck(S.pieces_for("", lambda s: 1) == [], "empty text → no pieces")
    ck(S.pieces_for("   ", lambda s: 1) == [], "whitespace → no pieces")


def test_translate_items_preserves_ids_order_and_rejoins():
    tr = S.Translator()
    tr._count_tokens = lambda s: 1                         # stub tokenizer (no model)
    # stub the GPU piece-translator: uppercase each piece, prefixed by its src lang
    tr._translate_pieces = lambda pieces, src, tgt: [f"{src}:{p.upper()}" for p in pieces]
    items = [{"i": 0, "text": "one. two.", "src_lang": "mal_Mlym"},
             {"i": 1, "text": "", "src_lang": "mal_Mlym"},        # empty → blank, still present
             {"i": 2, "text": "three", "src_lang": "hin_Deva"}]
    out = tr.translate_items(items, "eng_Latn")
    ck([o["i"] for o in out] == [0, 1, 2], "ids + order preserved")
    ck(out[0]["text"] == "mal_Mlym:ONE. mal_Mlym:TWO.", f"item0 pieces re-joined: {out[0]}")
    ck(out[1]["text"] == "", "empty item stays blank, not dropped")
    ck(out[2]["text"] == "hin_Deva:THREE", "per-item src_lang respected")


def test_missing_src_lang_yields_blank_not_crash():
    tr = S.Translator()
    tr._count_tokens = lambda s: 1
    tr._translate_pieces = lambda pieces, src, tgt: [p for p in pieces]
    out = tr.translate_items([{"i": 0, "text": "hello", "src_lang": ""}], "eng_Latn")
    ck(out == [{"i": 0, "text": ""}], f"no src_lang → blank (client maps FLORES; honest empty): {out}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("IndicTrans2 service (F1) split/assembly tests OK")
