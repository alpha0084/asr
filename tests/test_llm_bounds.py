"""P0.5: summary/scorecard LLM calls are BOUNDED (num_predict cap + request timeout). Offline."""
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
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

_captured = {}


class _FakeClient:
    def __init__(self, **kw):
        _captured["timeout"] = kw.get("timeout")

    def chat(self, **kw):
        _captured["options"] = kw.get("options")
        _captured["format"] = kw.get("format")
        return {"message": {"content": '{"ok": true}'}}


_ollama = types.ModuleType("ollama")
_ollama.Client = _FakeClient
_ollama.chat = lambda **k: {"message": {"content": "should-not-be-used"}}   # module-level must NOT be used
sys.modules["ollama"] = _ollama

from backend import llm, settings  # noqa: E402

settings.ollama_model = lambda: "qwen2.5:7b"   # avoid the DB lookup in these offline tests


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_llm_chat_is_bounded():
    out = llm.chat("summarize this call", system="sys")
    ck(out == '{"ok": true}', "chat returns the model content")
    ck(_captured["timeout"] == llm._TIMEOUT and llm._TIMEOUT > 0, f"request timeout applied: {_captured}")
    ck(_captured["options"].get("num_predict") == llm._NUM_PREDICT and llm._NUM_PREDICT > 0,
       f"num_predict cap applied (no unbounded generation): {_captured['options']}")


def test_chat_json_bounded_and_parsed():
    d = llm.chat_json("make json", system="sys")
    ck(d == {"ok": True}, f"chat_json parses: {d}")
    ck(_captured["options"].get("num_predict") == llm._NUM_PREDICT, "num_predict applied via chat_json too")


if __name__ == "__main__":
    test_llm_chat_is_bounded()
    test_chat_json_bounded_and_parsed()
    print("llm bounds tests OK")
