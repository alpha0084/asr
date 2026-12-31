"""Evidence-backed fix (req #5): a turn whose LID is unknown must NOT be translated as Malayalam source
just because the code hardcoded src_lang='ml'. It now uses the turn's own language, then the recording's
dominant language, then 'ml' only as a last resort — so English/Hindi turns stop being mistranslated
from a forced Malayalam source. Captures the src_lang handed to the translator; no GPU/model."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)

from backend.pipeline import runner_v2  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _src_langs(turns, default_lang):
    """Run _translate_turns with the real router replaced by a capture stub; return src_lang per item."""
    captured = []
    fake = types.ModuleType("backend.engines.translation.router")
    fake.translate_items = lambda items, **kw: captured.extend(items) or []
    sys.modules["backend.engines.translation.router"] = fake
    runner_v2._translate_turns(turns, default_lang=default_lang)
    return [it.src_lang for it in captured]


def _turn(lang, text="hello"):
    return {"text": text, "language": lang, "speaker": "A"}


def test_turn_language_wins():
    ck(_src_langs([_turn("en")], default_lang="ml") == ["en"], "an English turn → src_lang en, not ml")
    ck(_src_langs([_turn("hi")], default_lang="ml") == ["hi"], "a Hindi turn → src_lang hi, not ml")


def test_unknown_turn_uses_recording_primary_not_ml():
    # THE BUG: unknown-LID turn on an English-dominant call was forced to 'ml'. Now → recording primary.
    ck(_src_langs([_turn("unknown")], default_lang="en") == ["en"], "unknown turn on en call → en, not ml")
    ck(_src_langs([_turn(None)], default_lang="hi") == ["hi"], "None language → recording primary hi")


def test_unknown_everywhere_last_resort_ml():
    ck(_src_langs([_turn("unknown")], default_lang="unknown") == ["ml"], "nothing known → ml last resort")
    ck(_src_langs([_turn(None)], default_lang=None) == ["ml"], "no evidence at all → ml last resort")


def test_malayalam_call_still_ml():
    ck(_src_langs([_turn("unknown")], default_lang="ml") == ["ml"], "ml-dominant call unknown turn stays ml")
    ck(_src_langs([_turn("ml")], default_lang="en") == ["ml"], "an explicit ml turn stays ml")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("translation src_lang fix tests OK")
