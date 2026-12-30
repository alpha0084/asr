"""F5: summary/scorecard token-repeat-limit recovery. chat_json applies a V2 repeat penalty and does ONE
bounded retry (stronger penalty) ONLY on the 'token repeat limit reached' abort. Successful recovery,
repeated failure, and unrelated errors are all covered. Stubs ollama — no net/model."""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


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

from backend import llm, settings, config  # noqa: E402

settings.ollama_model = lambda: "test-model"


def ck(c, m):
    if not c:
        raise AssertionError(m)


class _FakeOllama(types.ModuleType):
    """ollama stub whose Client.chat is scripted per call; records the options each call received."""
    def __init__(self, script):
        super().__init__("ollama")
        self._script = list(script)
        self.calls = []

    def Client(self, *a, **k):
        outer = self

        class _C:
            def chat(self, model, messages, options, format):
                outer.calls.append(options)
                action = outer._script[min(len(outer.calls) - 1, len(outer._script) - 1)]
                if isinstance(action, Exception):
                    raise action
                return {"message": {"content": action}}
        return _C()


def _run(script, v2=True):
    # F5 is RUNTIME-scoped to V2: patch resolved_pipeline so _v2_active() reflects the runtime under test,
    # NOT merely which image ships llm.py.
    fake = _FakeOllama(script)
    pipeline = ("v2", True) if v2 else ("v1", False)
    with mock.patch.dict(sys.modules, {"ollama": fake}), \
         mock.patch.object(config, "resolved_pipeline", lambda: pipeline):
        try:
            res = llm.chat_json("p", system="s")
            return res, fake, None
        except Exception as e:
            return None, fake, e


_REPEAT_ERR = RuntimeError("prediction aborted, token repeat limit reached")


def test_default_repeat_penalty_applied():
    res, fake, err = _run(['{"ok": true}'])
    ck(err is None and res == {"ok": True}, f"normal call: {res} {err}")
    ck(abs(fake.calls[0]["repeat_penalty"] - llm._REPEAT_PENALTY) < 1e-9, "default repeat_penalty 1.1 applied")


def test_repeat_limit_recovered_on_bounded_retry():
    res, fake, err = _run([_REPEAT_ERR, '{"ok": 1}'])     # first aborts, retry succeeds
    ck(err is None and res == {"ok": 1}, f"recovered on retry: {res} {err}")
    ck(len(fake.calls) == 2, "exactly one extra attempt")
    ck(fake.calls[1]["repeat_penalty"] == llm._REPEAT_PENALTY_RETRY, "retry uses the STRONGER penalty")


def test_repeat_limit_repeated_failure_propagates():
    res, fake, err = _run([_REPEAT_ERR, _REPEAT_ERR])     # retry ALSO aborts
    ck(res is None and isinstance(err, RuntimeError) and "repeat limit" in str(err), f"propagates: {err}")
    ck(len(fake.calls) == 2, "bounded: no unlimited retries (exactly 2 attempts)")


def test_unrelated_error_propagates_without_retry():
    res, fake, err = _run([RuntimeError("connection refused")])
    ck(res is None and "connection refused" in str(err), f"unrelated error propagates: {err}")
    ck(len(fake.calls) == 1, "unrelated error is NOT retried")


def test_v1_runtime_no_penalty_and_no_retry():
    # RUNTIME-scoped: under a V1 runtime the repeat penalty is NOT added and the repeat-limit abort is NOT
    # retried — V1 defaults unchanged, regardless of this module shipping in whatever image.
    res, fake, err = _run(['{"ok": true}'], v2=False)
    ck(err is None and "repeat_penalty" not in fake.calls[0], "V1 runtime: no repeat_penalty option added")
    res2, fake2, err2 = _run([_REPEAT_ERR, '{"ok": 1}'], v2=False)
    ck(res2 is None and err2 is _REPEAT_ERR and len(fake2.calls) == 1,
       "V1 runtime: repeat-limit error propagates WITHOUT the F5 retry")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("F5 repeat-recovery tests OK")
