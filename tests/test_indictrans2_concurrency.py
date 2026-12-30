"""S8: the shared IndicProcessor is NOT concurrency-safe, so the WHOLE request must be serialized — not
just generate(). These tests drive the REAL Translator.translate_items (only the model faked) from many
threads and assert the IndicProcessor is never entered concurrently; plus deadline-bounded lock acquisition,
post-acquire deadline recheck, lock release on exception, and processor rebuild after an exception. Also an
actual HTTP (FastAPI TestClient) concurrency check through the endpoint."""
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


class _ProbeIP:
    """Stand-in IndicProcessor that RECORDS concurrent entry — the exact state S8 says isn't thread-safe."""
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self._l = threading.Lock()

    def _enter(self):
        with self._l:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def _exit(self):
        with self._l:
            self.active -= 1

    def preprocess_batch(self, texts, src_lang, tgt_lang):
        self._enter(); time.sleep(0.01); self._exit()
        return list(texts)

    def postprocess_batch(self, texts, lang):
        self._enter(); time.sleep(0.005); self._exit()
        return list(texts)


def _tr(probe=None):
    t = S.Translator()
    t._ip = probe or _ProbeIP()
    t._tok = lambda enc, **k: {"input_ids": [[0] * max(1, len(x.split())) for x in enc]}
    # fake model generate: exercise BOTH IndicProcessor methods (pre via _encode in real path; here we call
    # pre+post directly so the probe sees the full request's processor use).
    def _gen(texts, src, tgt):
        enc = t._ip.preprocess_batch(texts, src_lang=src, tgt_lang=tgt)
        return t._ip.postprocess_batch([x.upper() for x in enc], tgt)
    t._generate_batch = _gen
    return t


def test_concurrent_requests_serialize_whole_request():
    t = _tr()
    items = [{"i": 0, "text": "one two three", "src_lang": "mal_Mlym"},
             {"i": 1, "text": "four five", "src_lang": "hin_Deva"}]
    errors = []
    def worker():
        try:
            t.translate_items([dict(x) for x in items], "eng_Latn")
        except Exception as e:  # noqa
            errors.append(e)
    threads = [threading.Thread(target=worker) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10)
    ck(not errors, f"no request errored/hung: {errors}")
    ck(t._ip.max_active == 1, f"IndicProcessor NEVER entered concurrently (whole request serialized): "
                              f"max_active={t._ip.max_active}")


def test_expired_queued_request_does_not_infer(monkeypatched=None):
    t = _tr()
    inferred = {"n": 0}
    orig = t._generate_batch
    def _count(*a, **k):
        inferred["n"] += 1
        return orig(*a, **k)
    t._generate_batch = _count
    # hold the lock so a second request must queue; give requests a tiny deadline so the queued one expires.
    old = S.REQUEST_DEADLINE_S
    S.REQUEST_DEADLINE_S = 0.05
    try:
        holder_go = threading.Event()
        def holder():
            with t._lock:
                holder_go.set()
                time.sleep(0.4)                     # hold well past the 0.05s deadline
        h = threading.Thread(target=holder); h.start(); holder_go.wait()
        raised = None
        try:
            t.translate_items([{"i": 0, "text": "hello", "src_lang": "mal_Mlym"}], "eng_Latn")
        except S.DeadlineExceeded as e:
            raised = e
        h.join(timeout=5)
    finally:
        S.REQUEST_DEADLINE_S = old
    # S9: an expired-queued request raises DeadlineExceeded (→ 503, transient), not a silent blank 200.
    ck(raised is not None, "expired queued request raises DeadlineExceeded (→503)")
    ck(inferred["n"] == 0, "an expired queued request MUST NOT begin inference")


def test_deadline_disabled_translates_normally():
    # REQUEST_DEADLINE_S <= 0 DISABLES the deadline (no bound) — the request still runs normally.
    t = _tr()
    old = S.REQUEST_DEADLINE_S
    S.REQUEST_DEADLINE_S = 0
    try:
        out = t.translate_items([{"i": 5, "text": "hi there", "src_lang": "mal_Mlym"}], "eng_Latn")
    finally:
        S.REQUEST_DEADLINE_S = old
    ck(out[0]["i"] == 5 and out[0]["text"], f"disabled deadline → normal translation: {out}")


def test_lock_released_and_processor_rebuilt_on_exception():
    t = _tr()
    rebuilt = {"n": 0}
    def _factory():
        rebuilt["n"] += 1
        return _ProbeIP()
    t._ip_factory = _factory
    def _boom(items, tgt, deadline):
        raise RuntimeError("inference boom")
    t._translate_locked = _boom
    try:
        t.translate_items([{"i": 0, "text": "x", "src_lang": "mal_Mlym"}], "eng_Latn")
        raise AssertionError("expected the exception to propagate")
    except RuntimeError:
        pass
    ck(t._lock.acquire(blocking=False), "lock released after an exception (no leak / deadlock)")
    t._lock.release()
    ck(rebuilt["n"] == 1, "IndicProcessor rebuilt after the exception so the next request starts clean")


def test_lock_released_on_success():
    t = _tr()
    t.translate_items([{"i": 0, "text": "ok", "src_lang": "mal_Mlym"}], "eng_Latn")
    ck(t._lock.acquire(blocking=False), "lock released on the success path")
    t._lock.release()


def test_http_concurrent_requests_through_endpoint():
    from fastapi.testclient import TestClient
    t = _tr()
    t.ready = True
    app = S.create_app(translator=t, load_on_startup=False)
    client = TestClient(app)
    results = []
    def worker(i):
        r = client.post("/translate", json={"tgt_lang": "eng_Latn",
                                            "items": [{"i": i, "text": "alpha beta", "src_lang": "mal_Mlym"}]})
        results.append(r.status_code)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10)
    ck(results == [200] * 6, f"all concurrent HTTP requests completed 200 (no hang): {results}")
    ck(t._ip.max_active == 1, f"endpoint path also serialized the processor: {t._ip.max_active}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("IndicTrans2 concurrency (S8) tests OK")
