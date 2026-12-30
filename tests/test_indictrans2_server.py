"""IndicTrans2 service — reconciled + runtime-defect (S1–S6) coverage at the ACTUAL service boundaries.
S1: FastAPI TestClient POST /translate (real request validation). S2: token-length inspection drives
individual/recursive splitting via a realistic (non-permissive) tokenizer stub, never truncating. S3:
JSON readiness health check. S4/S5: near-equal splitting, grouping-by-src, length-sorted batching, order
preservation, reassembly. Heavy model generate is stubbed; the preprocess+tokenize LENGTH path is real."""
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


# ======== S4: pure splitting ========
def test_sentence_split():
    ps = S.pieces_for("Hello there. How are you? Fine! നമസ്തേ।")
    ck(ps == ["Hello there.", "How are you?", "Fine!", "നമസ്തേ।"], f"split on .?! + danda: {ps}")


def test_near_equal_word_windows_no_tiny_trailing():
    sent = " ".join("w%d" % i for i in range(95))          # 95 words, max 40
    ps = S.pieces_for(sent, max_words=40)
    sizes = [_words(p) for p in ps]
    ck(len(ps) == 3 and max(sizes) - min(sizes) <= 1, f"near-equal, no tiny trailing: {sizes}")
    ck(sum(sizes) == 95, "no words lost")
    # 41 words → 2 near-equal windows (21,20), NOT 40+1
    ck([_words(p) for p in S.pieces_for(" ".join("x" for _ in range(41)), max_words=40)] == [21, 20],
       "41/40 balances to 21+20, not 40+1")


def test_empty_item_yields_no_pieces():
    ck(S.pieces_for("") == [] and S.pieces_for("   ") == [], "empty/whitespace → no pieces")


# ======== translate control flow (model generate stubbed; token path real-ish) ========
def _tr(gen_impl, tok_per_word=1):
    t = S.Translator()
    t._ip = type("IP", (), {"preprocess_batch": staticmethod(lambda texts, src_lang, tgt_lang: list(texts))})()
    # REALISTIC tokenizer stub: returns actual input_ids lists whose length scales with the text — drives
    # the real length-inspection logic (NOT a permissive no-op). tok_per_word subwords per word.
    t._tok = lambda enc, **k: {"input_ids": [[0] * (max(1, _words(x)) * tok_per_word) for x in enc]}
    t._generate_batch = gen_impl
    return t


def test_sort_by_length_and_restore_order():
    seen = []
    def gen(texts, src, tgt):
        seen.append(list(texts)); return [x.upper() for x in texts]
    out = _tr(gen)._translate_pieces(["wwww", "w", "www", "ww"], "mal_Mlym", "eng_Latn")
    ck(seen[0] == ["w", "ww", "www", "wwww"], f"batched ascending by char length: {seen}")
    ck(out == ["WWWW", "W", "WWW", "WW"], f"results restored to ORIGINAL order: {out}")


def test_batch_failure_retries_individually():
    def gen(texts, src, tgt):
        if len(texts) > 1:
            raise RuntimeError("batch failed")
        return [texts[0].upper()]
    out = _tr(gen)._translate_pieces(["aa", "bb", "cc"], "mal_Mlym", "eng_Latn")
    ck(out == ["AA", "BB", "CC"], f"failed batch recovered item-by-item: {out}")


# ======== S2: token-length inspection drives splitting, never truncates ========
def test_oversized_batch_split_individually_by_token_length():
    gen_inputs = []
    def gen(texts, src, tgt):
        gen_inputs.extend(texts); return [x.upper() for x in texts]
    # 8 subword tokens/word → a 40-word piece = 320 tokens > 256 → must be split, never generated whole
    t = _tr(gen, tok_per_word=8)
    piece = " ".join("w%d" % i for i in range(40))          # 40 words = 320 tokens
    out = t._translate_pieces([piece], "mal_Mlym", "eng_Latn")
    ck(all(t._token_len([g], "mal_Mlym", "eng_Latn") <= S.MAX_TOKENS for g in gen_inputs),
       f"every generated piece is within MAX_TOKENS (no truncation): {[_words(g) for g in gen_inputs]}")
    # no words lost across the recursive split (silent truncation would drop some)
    ck(" ".join(gen_inputs).split().__len__() == 40, "all 40 words translated across the split, none dropped")
    ck(out[0] and out[0] == out[0].upper(), f"item still produced a (joined) translation: {out}")


def test_single_long_item_recursively_halved_not_truncated():
    gen_inputs = []
    def gen(texts, src, tgt):
        gen_inputs.extend(texts); return [x.upper() for x in texts]
    t = _tr(gen, tok_per_word=8)
    r = t._translate_one(" ".join("z%d" % i for i in range(40)), "mal_Mlym", "eng_Latn")
    ck(all(t._token_len([g], "m", "e") <= S.MAX_TOKENS for g in gen_inputs), "halved to within the token limit")
    ck(r, "produced a joined translation, not a truncated/blank one")


# ======== S5: grouping + reassembly ========
def test_translate_items_groups_by_src_and_reassembles():
    calls = []
    def gen(texts, src, tgt):
        calls.append(src); return [f"{src}:{x.upper()}" for x in texts]
    items = [{"i": 0, "text": "one. two.", "src_lang": "mal_Mlym"},
             {"i": 1, "text": "", "src_lang": "mal_Mlym"},
             {"i": 2, "text": "three", "src_lang": "hin_Deva"}]
    out = _tr(gen).translate_items(items, "eng_Latn")
    ck([o["i"] for o in out] == [0, 1, 2], "ids + order preserved")
    ck(out[0]["text"] == "mal_Mlym:ONE. mal_Mlym:TWO.", f"item0 re-joined: {out[0]}")
    ck(out[1]["text"] == "", "empty item stays blank")
    ck(out[2]["text"] == "hin_Deva:THREE", "per-item src respected")
    ck(calls.count("mal_Mlym") == 1, "grouped by src across the WHOLE request (one ml batch)")


# ======== S1: FastAPI request validation (real HTTP boundary) ========
def _client():
    from fastapi.testclient import TestClient

    class _Stub:
        ready = True
        def load(self):
            pass
        def translate_items(self, items, tgt_lang):
            return [{"i": it["i"], "text": (it["text"] or "").upper()} for it in items]
    return TestClient(S.create_app(translator=_Stub(), load_on_startup=False))


def test_post_translate_valid_production_json():
    c = _client()
    body = {"tgt_lang": "eng_Latn",
            "items": [{"i": 0, "text": " onnu", "src_lang": "mal_Mlym"},
                      {"i": 1, "text": "randu", "src_lang": "mal_Mlym"}]}
    r = c.post("/translate", json=body)
    ck(r.status_code == 200, f"valid request must be 200 (not 422): {r.status_code} {r.text}")
    data = r.json()
    ck([x["i"] for x in data["items"]] == [0, 1], f"ids + order preserved in response: {data}")
    ck(data["items"][0]["text"].strip() == "ONNU", f"response structure: {data}")


def test_post_translate_rejects_invalid():
    c = _client()
    r = c.post("/translate", json={"items": [{"text": "no id"}]})   # missing required int `i`
    ck(r.status_code == 422, f"invalid request rejected: {r.status_code}")


def test_health_endpoint_reports_ready_boolean():
    c = _client()
    d = c.get("/health").json()
    ck(d["ready"] is True, f"/health ready is boolean true: {d}")


# ======== S3: JSON readiness logic ========
def test_readiness_ok_json_not_string():
    ck(S.readiness_ok({"ready": True}) is True, "boolean true → ready")
    ck(S.readiness_ok({"ready": "true"}) is False, "string 'true' is NOT ready (no string matching)")
    ck(S.readiness_ok({"ready": False}) is False and S.readiness_ok({}) is False, "false/absent → not ready")


def test_check_health_paths():
    import io

    class _R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def _opener_ready(u, timeout=5): return _R(b'{"status":"ok","ready":true}')
    def _opener_notready(u, timeout=5): return _R(b'{"status":"loading","ready":false}')
    def _opener_malformed(u, timeout=5): return _R(b'not json <<<')
    def _opener_down(u, timeout=5): raise OSError("connection refused")
    ck(S.check_health("http://x", _opener_ready) is True, "ready JSON → True")
    ck(S.check_health("http://x", _opener_notready) is False, "not ready → False")
    ck(S.check_health("http://x", _opener_malformed) is False, "malformed JSON → False")
    ck(S.check_health("http://x", _opener_down) is False, "unreachable → False")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("IndicTrans2 service S1–S5 tests OK")
