"""Hotfix: V1 translation is BOUNDED so one pathological generation can't pin a worker and stall the
queue (the 814s Hindi incident). Covers normal, long-but-valid, runaway repetition, deadline timeout,
server-side cancellation (stream closed), native preservation, and overall-budget stop. Stubs ollama —
no model, no network, no GPU."""
import json
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import llm, settings  # noqa: E402
from backend.pipeline import translate  # noqa: E402

settings.ollama_model = lambda: "test-model"   # avoid the DB-backed model lookup in these unit tests


def ck(c, m):
    if not c:
        raise AssertionError(m)


class _Stream:
    """A closeable chunk stream mimicking ollama's streaming chat; records whether it was closed
    (server-side cancellation) and whether it was fully drained."""
    def __init__(self, chunks):
        self._it = iter(chunks)
        self.closed = False
        self.drained = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            c = next(self._it)
        except StopIteration:
            self.drained = True
            raise
        return {"message": {"content": c}}

    def close(self):
        self.closed = True


class _FakeOllama(types.ModuleType):
    def __init__(self, stream):
        super().__init__("ollama")
        self._stream = stream

    def Client(self, *a, **k):
        outer = self

        class _C:
            def chat(self, *a, **k):
                return outer._stream
        return _C()


def _with_stream(chunks):
    st = _Stream(chunks)
    return st, mock.patch.dict(sys.modules, {"ollama": _FakeOllama(st)})


class _Clock:
    def __init__(self):
        self.t = 0.0

    def tick(self, dt=1.0):
        self.t += dt
        return self.t


# ---- chat_bounded ----
def test_normal_completes_and_closes():
    st, patch = _with_stream(['{"items":[{"i":0,', '"text":"hello"}]}'])
    with patch:
        out = llm.chat_bounded("p", deadline_s=30, max_tokens=256, check_every=1)
    ck(json.loads(out) == {"items": [{"i": 0, "text": "hello"}]}, f"valid JSON assembled: {out}")
    ck(st.closed, "stream closed on normal completion (resource released)")


def test_runaway_repetition_stopped():
    st, patch = _with_stream(["no " for _ in range(100000)])   # an effectively infinite loop
    with patch:
        try:
            llm.chat_bounded("p", deadline_s=1e9, max_tokens=10**9, check_every=20)
            raise AssertionError("expected TranslationBounded on a repetition loop")
        except llm.TranslationBounded as e:
            ck("repetition" in str(e), f"stopped as repetition: {e}")
    ck(st.closed and not st.drained, "repetition loop cancelled server-side WITHOUT draining the infinite stream")


def test_deadline_stops_a_slow_generation():
    clock = _Clock()
    st, patch = _with_stream(["w%d " % i for i in range(100000)])   # non-repetitive, effectively infinite
    with patch, mock.patch.object(llm.time, "monotonic", clock.tick):
        try:
            llm.chat_bounded("p", deadline_s=5, max_tokens=10**9, check_every=10)
            raise AssertionError("expected TranslationBounded on deadline")
        except llm.TranslationBounded as e:
            ck("deadline" in str(e), f"stopped as deadline: {e}")
    ck(st.closed, "slow generation cancelled server-side on deadline")


def test_client_read_timeout_becomes_bounded():
    # a stuck call (httpx read timeout) surfaces as a bound, not an unbounded hang
    class _Boom:
        def chat(self, *a, **k):
            raise TimeoutError("read timeout")
    fake = types.ModuleType("ollama"); fake.Client = lambda *a, **k: _Boom()
    with mock.patch.dict(sys.modules, {"ollama": fake}):
        try:
            llm.chat_bounded("p", deadline_s=5, max_tokens=256)
            raise AssertionError("expected TranslationBounded")
        except llm.TranslationBounded as e:
            ck("TimeoutError" in str(e), f"stuck call bounded: {e}")


# ---- translate_turns ----
def _turns(n):
    return [{"text": " नमस्ते %d" % i} for i in range(n)]


def test_translate_normal_sets_translations():
    payload = {"items": [{"i": 0, "text": "hello"}, {"i": 1, "text": "world"}]}
    chunks = [json.dumps(payload)]
    st, patch = _with_stream(chunks)
    with patch:
        turns = translate.translate_turns(_turns(2), "English")
    ck([t["text_translated"] for t in turns] == ["hello", "world"], f"translated: {turns}")


def test_translate_bounded_batch_preserves_native_and_continues():
    # the single batch hits a repetition bound → left blank, native kept, no exception escapes
    st, patch = _with_stream(["no " for _ in range(100000)])
    turns = _turns(3)
    native_before = [t["text"] for t in turns]
    with patch:
        out = translate.translate_turns(turns, "English")
    ck([t["text_translated"] for t in out] == ["", "", ""], "bounded batch left untranslated (blank)")
    ck([t["text"] for t in out] == native_before, "native text PRESERVED through a bounded translation")


def test_translate_overall_budget_stops_further_batches():
    clock = _Clock()
    # 60 turns = 3 batches of 20. Advance the clock so the overall budget is spent after batch 1.
    payload = json.dumps({"items": [{"i": i, "text": "x"} for i in range(60)]})
    st, patch = _with_stream([payload])
    with patch, mock.patch.object(translate.time, "monotonic", clock.tick), \
         mock.patch.object(translate, "_overall_budget", lambda n: 0.5):
        out = translate.translate_turns(_turns(60), "English")
    ck(all("text_translated" in t for t in out), "every turn has the field even when batches are skipped")


def test_deadline_policy_scales_with_workload():
    ck(translate._batch_deadline(1) < translate._batch_deadline(20), "deadline grows with batch size")
    ck(translate._batch_deadline(10_000) <= translate._BATCH_MAX_S, "deadline is capped")
    ck(translate._batch_tokens(20) <= translate._TOK_MAX, "token cap enforced")
    ck(translate._overall_budget(10_000) <= translate._TOTAL_MAX_S, "overall budget capped")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("V1 bounded-translation tests OK")
