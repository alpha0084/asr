"""S9: HTTP error classification at the real service boundary (FastAPI TestClient + real Translator, only
the model faked). (1) infra/CUDA-OOM → 503, not blank 200; (2) execution deadline → 503; (3) deadline
while waiting for the lock → 503, no inference; (4) unknown source language → 200 with ONLY that item
blank, others translated, ids/order preserved. Plus: a successful request AFTER a failure."""
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation import indictrans2_server as S  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _tr(gen=None):
    t = S.Translator()
    t.ready = True
    t._ip = type("IP", (), {"preprocess_batch": staticmethod(lambda texts, src_lang, tgt_lang: list(texts)),
                            "postprocess_batch": staticmethod(lambda texts, lang: list(texts))})()
    t._tok = lambda enc, **k: {"input_ids": [[0] * max(1, len(x.split())) for x in enc]}
    t._generate_batch = gen or (lambda texts, src, tgt: [x.upper() for x in texts])
    return t


def _client(t):
    from fastapi.testclient import TestClient
    return TestClient(S.create_app(translator=t, load_on_startup=False), raise_server_exceptions=False)


_ML = "mal_Mlym"


# ---- (1) infrastructure failure → 503, never blank 200 ----
def test_cuda_oom_returns_503_not_blank():
    def _oom(texts, src, tgt):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    c = _client(_tr(_oom))
    r = c.post("/translate", json={"tgt_lang": "eng_Latn", "items": [{"i": 0, "text": "onnu", "src_lang": _ML}]})
    ck(r.status_code == 503, f"CUDA OOM must be 503 (transient), not 200+blank: {r.status_code} {r.text}")


def test_is_infra_error_classification():
    ck(S._is_infra_error(RuntimeError("CUDA out of memory")) is True, "CUDA OOM is infra")
    ck(S._is_infra_error(ValueError("unknown language token")) is False, "a content error is NOT infra")


# ---- (2) execution deadline exceeded → 503 ----
def test_execution_deadline_returns_503():
    # deadline passes during execution → _translate_pieces raises DeadlineExceeded → 503 (not partial 200)
    def _slow(texts, src, tgt):
        time.sleep(0.1)                               # each batch takes 0.1s; deadline trips before batch 2
        return [x.upper() for x in texts]
    t = _tr(_slow)
    old = S.REQUEST_DEADLINE_S
    S.REQUEST_DEADLINE_S = 0.05
    try:
        c = _client(t)
        # 12 same-src items → 12 pieces → 2 batches (8 + 4); the deadline check before batch 2 fires.
        r = c.post("/translate", json={"tgt_lang": "eng_Latn",
                                       "items": [{"i": i, "text": "a b c", "src_lang": _ML} for i in range(12)]})
    finally:
        S.REQUEST_DEADLINE_S = old
    ck(r.status_code == 503, f"execution deadline exceeded → 503: {r.status_code} {r.text}")


# ---- (3) deadline while waiting for the lock → 503, no inference ----
def test_deadline_waiting_for_lock_returns_503_no_inference():
    inferred = {"n": 0}
    def _gen(texts, src, tgt):
        inferred["n"] += 1
        return [x.upper() for x in texts]
    t = _tr(_gen)
    old = S.REQUEST_DEADLINE_S
    S.REQUEST_DEADLINE_S = 0.05
    try:
        go = threading.Event()
        def holder():
            with t._lock:
                go.set(); time.sleep(0.4)
        h = threading.Thread(target=holder); h.start(); go.wait()
        c = _client(t)
        r = c.post("/translate", json={"tgt_lang": "eng_Latn", "items": [{"i": 0, "text": "hi", "src_lang": _ML}]})
        h.join(timeout=5)
    finally:
        S.REQUEST_DEADLINE_S = old
    ck(r.status_code == 503, f"expired waiting for the lock → 503: {r.status_code}")
    ck(inferred["n"] == 0, "an expired-queued request must NOT start inference")


# ---- (4) unknown source language → 200, only that item blank ----
def test_unknown_source_language_blanks_only_that_item():
    c = _client(_tr())
    body = {"tgt_lang": "eng_Latn",
            "items": [{"i": 0, "text": "onnu", "src_lang": _ML},            # valid
                      {"i": 1, "text": "mystery", "src_lang": "zzz_Zzzz"},   # unknown → blank, NOT 500
                      {"i": 2, "text": "randu", "src_lang": "hin_Deva"}]}    # valid
    r = c.post("/translate", json=body)
    ck(r.status_code == 200, f"unknown src must NOT 500 the whole request: {r.status_code} {r.text}")
    items = {x["i"]: x["text"] for x in r.json()["items"]}
    ck([x["i"] for x in r.json()["items"]] == [0, 1, 2], "ids + order preserved")
    ck(items[0] and items[2], "valid items translated")
    ck(items[1] == "", "the unsupported item is blank")


# ---- successful request after a failure (processor reset + lock free) ----
def test_success_after_failure():
    state = {"fail": True}
    def _gen(texts, src, tgt):
        if state["fail"]:
            raise RuntimeError("CUDA out of memory")
        return [x.upper() for x in texts]
    t = _tr(_gen)
    c = _client(t)
    r1 = c.post("/translate", json={"tgt_lang": "eng_Latn", "items": [{"i": 0, "text": "x", "src_lang": _ML}]})
    ck(r1.status_code == 503, f"first request fails 503: {r1.status_code}")
    state["fail"] = False
    r2 = c.post("/translate", json={"tgt_lang": "eng_Latn", "items": [{"i": 0, "text": "y", "src_lang": _ML}]})
    ck(r2.status_code == 200 and r2.json()["items"][0]["text"].strip() == "Y",
       f"subsequent request succeeds after a failure (lock free, processor clean): {r2.status_code} {r2.text}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("IndicTrans2 error-classification (S9) tests OK")
