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


def test_unknown_turn_no_script_uses_recording_primary():
    # unknown LID AND no script signal (digits only) → recording primary, not the old hardcoded ml
    ck(_src_langs([_turn("unknown", "123 456")], default_lang="hi") == ["hi"],
       "no-script unknown turn → recording primary hi, not ml")


def test_unknown_everywhere_last_resort_ml():
    ck(_src_langs([_turn("unknown", "123 456")], default_lang="unknown") == ["ml"], "nothing known → ml last resort")
    ck(_src_langs([_turn(None, "00:00")], default_lang=None) == ["ml"], "no evidence at all → ml last resort")


def test_malayalam_call_still_ml():
    ck(_src_langs([_turn("unknown", "123 456")], default_lang="ml") == ["ml"], "ml-dominant no-script turn stays ml")
    ck(_src_langs([_turn("ml")], default_lang="en") == ["ml"], "an explicit ml turn stays ml")


def test_script_beats_recording_primary_for_unknown_turn():
    # unknown LID, but the NATIVE TEXT is Malayalam script → ml, even on an English-primary call
    ck(_src_langs([_turn("unknown", "നമസ്കാരം സുഖമാണോ")], default_lang="en") == ["ml"],
       "Malayalam script wins over recording-primary en")
    # unknown LID, Devanagari native text → hi
    ck(_src_langs([_turn("unknown", "नमस्ते कैसे हैं आप")], default_lang="ml") == ["hi"],
       "Devanagari script → hi, not the ml recording-primary")


def test_confident_english_text_not_force_translated():
    # unknown LID, Latin native text → en → router passthrough (no needless en→en mistranslation)
    ck(_src_langs([_turn("unknown", "hello how can i help you today")], default_lang="ml") == ["en"],
       "Latin/English native text resolves to en, not the ml recording-primary")


def test_script_helper_direct():
    from backend.pipeline.runner_v2 import _script_lang
    ck(_script_lang("നമസ്കാരം") == "ml", "Malayalam block → ml")
    ck(_script_lang("नमस्ते") == "hi", "Devanagari block → hi")
    ck(_script_lang("hello world") == "en", "Latin → en")
    ck(_script_lang("12345 ...") is None, "no letters → inconclusive")
    ck(_script_lang("ok നമസ്കാരം") == "ml", "mixed: Indic script wins when >= Latin")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("translation src_lang fix tests OK")
