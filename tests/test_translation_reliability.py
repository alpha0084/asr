"""Regression tests for translation reliability (offline — stubbed Qwen responses, no Ollama).

Covers the diarization-failure data loss: truncated/malformed JSON, missing IDs, duplicate IDs,
partial-batch failure, and total failure — asserting valid translations are preserved, missing ones
are retried smaller/singly, and unresolved segments carry an explicit warning (never fabricated).
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation.base import TranslationItem  # noqa: E402
from backend.engines.translation.ollama_translator import OllamaTranslator, _est_output_tokens  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _ids(prompt):
    # E5: the payload is now JSON ("i": k); accept the old repr form too for robustness.
    return [int(m) for m in re.findall(r"['\"]i['\"]:\s*(\d+)", prompt)]


def _translator(policy):
    t = OllamaTranslator()
    t._client = object()                       # skip load()
    t._chat_json = lambda prompt: policy(_ids(prompt))
    return t


def _items(n):
    return [TranslationItem(i=10 + k, text=f"word{k}", src_lang="ml") for k in range(n)]


def _ok(ids, drop=(), empty=(), dup=False):
    items = [{"i": k, "text": f"T{k}"} for k in ids if k not in drop]
    for k in empty:
        if k in ids:
            items.append({"i": k, "text": ""})
    if dup and ids:
        items.append({"i": ids[0], "text": "DUP"})
    return {"items": items}


def test_truncation_retries_down_to_singletons():
    # a too-big batch "truncates" (raises); singletons succeed → everything resolves via split-retry.
    def policy(ids):
        if len(ids) > 1:
            raise ValueError("truncated JSON")
        return _ok(ids)
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(all(out[i].text.startswith("T") for i in (10, 11, 12)), f"all resolved via retry: {out}")
    ck(all(not out[i].warnings for i in (10, 11, 12)), "no warnings when fully resolved")


def test_total_failure_no_fabrication():
    def policy(ids):
        raise ValueError("malformed")
    out = {o.i: o for o in _translator(policy).translate(_items(2))}
    for i in (10, 11):
        ck(out[i].text == "", f"no fabricated translation on total failure: {out[i]}")
        ck(any("translation_unresolved" in w for w in out[i].warnings), f"explicit warning: {out[i]}")


def test_missing_ids_retried():
    # the multi-batch response omits sub id 1; the singleton retry returns it.
    def policy(ids):
        return _ok(ids, drop=() if len(ids) == 1 else (1,))
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(out[11].text == "T1" and not out[11].warnings, f"missing id recovered by retry: {out[11]}")


def test_duplicate_ids_ignored():
    def policy(ids):
        return _ok(ids, dup=True)
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(out[10].text == "T0", f"duplicate id → first kept, no crash: {out[10]}")
    ck(all(not out[i].warnings for i in (10, 11, 12)), "no warnings with dup present")


def test_partial_batch_preserved_and_completed():
    # first multi call returns 0 and 2 valid but 1 EMPTY (missing); singleton retry fills 1.
    def policy(ids):
        if len(ids) == 1:
            return _ok(ids)
        return _ok([k for k in ids if k != 1], empty=(1,) if 1 in ids else ())
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(out[10].text == "T0" and out[12].text == "T2", "valid segments preserved from partial response")
    ck(out[11].text == "T1" and not out[11].warnings, "missing/empty segment retried and completed")


def test_output_token_budget_splits_batches():
    # est output-token budget forces multiple batches even under the window-count cap.
    big = "x " * 2000                          # ~4000 chars → est output tokens well over budget
    subs = [(k, k, 0, big) for k in range(5)]
    batches = list(OllamaTranslator()._batches(subs))
    ck(len(batches) > 1, f"large outputs split into multiple batches: {[len(b) for b in batches]}")
    ck(_est_output_tokens(big) > 0, "output-token estimate is positive")


def test_unicode_safe_oversized_splitting():
    from backend.engines.translation import ollama_translator as ot
    # a long no-whitespace string (e.g. scriptio continua) must split into bounded Unicode-safe windows
    s = "മലയാളം" * 500                         # no spaces, multi-byte codepoints, >> MAX_WINDOW_CHARS
    wins = ot._windows(s)
    ck(len(wins) > 1, "oversized no-space text splits into multiple windows")
    ck(all(len(w) <= ot.MAX_WINDOW_CHARS for w in wins), "each window within the char cap")
    ck("".join(wins) == s, "codepoints preserved exactly (no mojibake / lost text)")


def test_truncation_done_reason_detected():
    from backend.engines.translation.ollama_translator import TranslationTruncated

    class _Client:
        def __init__(self, reason):
            self._r = reason
        def chat(self, **kw):
            return {"done_reason": self._r, "message": {"content": '{"items":[]}'}}
        def close(self):
            pass
    t = OllamaTranslator()
    t._client = object()
    t._host = "http://fake"
    t._deadline = None
    t._make_client = lambda cap: _Client("length")
    raised = False
    try:
        t._chat_json("p")
    except TranslationTruncated:
        raised = True
    ck(raised, "done_reason=length → TranslationTruncated even with valid JSON")
    t._make_client = lambda cap: _Client("stop")
    ck(t._chat_json("p") == {"items": []}, "done_reason=stop → parsed normally")


def test_repetition_detected_and_retried():
    from backend.engines.translation import ollama_translator as ot
    ck(ot._looks_repetitive("na " * 50) is True, "pathological repeat loop detected")
    ck(ot._looks_repetitive("this is a normal faithful sentence with some words") is False,
       "normal text not flagged")
    loop = "na " * 50

    def policy(ids):
        if len(ids) > 1:                          # batch returns a repetition loop → must be rejected
            return {"items": [{"i": k, "text": loop} for k in ids]}
        return _ok(ids)                           # singleton retry returns a clean translation
    out = {o.i: o for o in _translator(policy).translate(_items(3))}
    ck(all(out[i].text.startswith("T") for i in (10, 11, 12)), f"looping output rejected + retried: {out}")


def test_singleton_transient_retry():
    state = {}

    def policy(ids):
        if len(ids) > 1:
            raise ValueError("batch fail")       # force split to singletons
        k = ids[0]
        state[k] = state.get(k, 0) + 1
        if state[k] == 1:
            raise ValueError("transient")        # first singleton attempt fails...
        return _ok(ids)                           # ...bounded retry succeeds
    out = {o.i: o for o in _translator(policy).translate(_items(2))}
    ck(all(out[i].text.startswith("T") and not out[i].warnings for i in (10, 11)),
       f"transient singleton failure recovered by bounded retry: {out}")


def test_call_budget_bounds_retries():
    from backend.engines.translation import ollama_translator as ot
    saved = (ot.TRANSLATION_MAX_CALLS_FLOOR, ot.TRANSLATION_CALLS_PER_BATCH)
    ot.TRANSLATION_MAX_CALLS_FLOOR, ot.TRANSLATION_CALLS_PER_BATCH = 2, 1
    calls = {"n": 0}

    def policy(ids):
        calls["n"] += 1
        raise ValueError("always fails")
    try:
        out = {o.i: o for o in _translator(policy).translate(_items(6))}
    finally:
        ot.TRANSLATION_MAX_CALLS_FLOOR, ot.TRANSLATION_CALLS_PER_BATCH = saved
    ck(calls["n"] <= 3, f"model calls bounded by the per-recording budget: {calls['n']}")
    ck(all(o.text == "" and o.warnings for o in out.values()), "unresolved items flagged, none fabricated")


class _FakeReadTimeout(Exception):            # name contains "Timeout" → _is_timeout() True
    pass


class _FakeConnError(Exception):              # name contains "Conn" → _is_transient_conn() True
    pass


class _Fake5xx(Exception):
    status_code = 503


class _FakeClient:
    """Stands in for ollama.Client: records its per-call timeout + whether it was closed."""
    created: list = []

    def __init__(self, timeout, behavior="timeout"):
        self.timeout = timeout
        self.behavior = behavior
        self.closed = False
        _FakeClient.created.append(self)

    def chat(self, **kw):
        if self.behavior == "timeout":
            raise _FakeReadTimeout("read operation timed out")
        if self.behavior == "conn":
            raise _FakeConnError("[Errno 111] Connection refused")
        return {"done_reason": "stop", "message": {"content": '{"items":[{"i":0,"text":"T0"}]}'}}

    def close(self):
        self.closed = True


def _timeout_translator(behavior="timeout"):
    _FakeClient.created = []
    t = OllamaTranslator()
    t._client = object()                      # skip load()
    t._host = "http://fake"
    t._make_client = lambda cap: _FakeClient(cap, behavior)
    return t


def test_per_request_timeout_equals_remaining_and_closes():
    # the HTTP client is built with timeout == remaining deadline, and closed after the call.
    import time as _t
    from backend.engines.translation.ollama_translator import TranslationTimeout
    t = _timeout_translator("timeout")
    t._deadline = _t.monotonic() + 0.3
    raised = False
    try:
        t._chat_json("p")
    except TranslationTimeout:
        raised = True
    ck(raised, "timeout error → TranslationTimeout")
    c = _FakeClient.created[-1]
    ck(0 < c.timeout <= 0.3 + 0.05, f"per-request timeout == remaining deadline: {c.timeout}")
    ck(c.closed is True, "connection actively closed on timeout")


def test_success_path_closes_connection():
    t = _timeout_translator("ok")
    t._deadline = None
    t._chat_json("p")
    ck(_FakeClient.created[-1].closed is True, "connection closed on the success path too")


def test_hanging_endpoint_whole_translate_bounded_and_no_thread_accumulation():
    # repeated timeouts: whole translate() returns bounded, every client closed, NO threads abandoned
    # or accumulating (the fix is synchronous — there are no worker threads at all).
    import threading
    import time as _t
    from backend.engines.translation import ollama_translator as ot
    saved = (ot.TRANSLATION_DEADLINE_FLOOR_S, ot.TRANSLATION_DEADLINE_PER_BATCH_S)
    ot.TRANSLATION_DEADLINE_FLOOR_S, ot.TRANSLATION_DEADLINE_PER_BATCH_S = 0.5, 0.5
    before = threading.active_count()
    try:
        start = _t.monotonic()
        for _ in range(4):                        # repeated recordings all timing out
            t = _timeout_translator("timeout")
            out = {o.i: o for o in t.translate(_items(2))}
            ck(all(out[i].text == "" and out[i].warnings for i in (10, 11)),
               "hung endpoint → unresolved+flagged, never fabricated")
            ck(all(c.closed for c in _FakeClient.created), "every per-call client closed (no orphans)")
        el = _t.monotonic() - start
    finally:
        ot.TRANSLATION_DEADLINE_FLOOR_S, ot.TRANSLATION_DEADLINE_PER_BATCH_S = saved
    ck(el < 10.0, f"repeated hung recordings stay bounded ({el:.2f}s)")
    ck(threading.active_count() <= before, "no worker threads abandoned/accumulated")


def test_budgets_scale_with_recording_length():
    # a long recording (many batches) must NOT be cut off by the floor budget — budgets scale with n.
    from backend.engines.translation import ollama_translator as ot
    saved = ot._OUTPUT_TOKEN_BUDGET
    ot._OUTPUT_TOKEN_BUDGET = 1                   # force one window per batch → 50 batches
    try:
        out = {o.i: o for o in _translator(lambda ids: _ok(ids)).translate(_items(50))}
    finally:
        ot._OUTPUT_TOKEN_BUDGET = saved
    ck(all(out[10 + k].text.startswith("T") and not out[10 + k].warnings for k in range(50)),
       "50-batch recording fully translated (budget scaled, not capped at the 40-call floor)")


def test_transient_conn_classifier():
    # Box 0a0ec7d review #2: connection-refused/reset and HTTP 5xx are RETRYABLE, not hard parse failures.
    cls = OllamaTranslator._is_transient_conn
    ck(cls(_FakeConnError("Connection refused")) is True, "connection error → transient")
    ck(cls(_Fake5xx("bad gateway")) is True, "HTTP 5xx → transient")
    ck(cls(ValueError("bad json")) is False, "genuine parse/content error → NOT transient")


def test_conn_error_tagged_transient_not_hard():
    # a connection failure must leave the window unresolved+flagged, tagged :transient so the lifecycle
    # retries (not :hard, which would never retry).
    out = {o.i: o for o in _timeout_translator("conn").translate(_items(1))}
    w = out[10].warnings
    ck(out[10].text == "" and w, f"unresolved + flagged on connection failure: {w}")
    ck(any(x.endswith(":transient") for x in w), f"connection failure tagged :transient (retryable): {w}")
    ck(not any(x.endswith(":hard") for x in w), "connection failure must NOT be tagged :hard")


if __name__ == "__main__":
    for fn in (test_transient_conn_classifier, test_conn_error_tagged_transient_not_hard,
               test_truncation_retries_down_to_singletons, test_total_failure_no_fabrication,
               test_missing_ids_retried, test_duplicate_ids_ignored,
               test_partial_batch_preserved_and_completed, test_output_token_budget_splits_batches,
               test_unicode_safe_oversized_splitting, test_truncation_done_reason_detected,
               test_repetition_detected_and_retried, test_singleton_transient_retry,
               test_call_budget_bounds_retries, test_per_request_timeout_equals_remaining_and_closes,
               test_success_path_closes_connection,
               test_hanging_endpoint_whole_translate_bounded_and_no_thread_accumulation,
               test_budgets_scale_with_recording_length):
        fn()
    print("translation reliability regression tests OK")
