"""V2 correctness B — translation-quality validation (E2) + JSON prompt (E5). Invented text, no GPU/net/
model. Rejected output → window UNRESOLVED (existing bounded retry + material-incompleteness policy,
unchanged). Preserves native transcripts and does NOT over-reject legit names / numbers / code-switch."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.translation.base import TranslationItem  # noqa: E402
from backend.engines.translation.ollama_translator import OllamaTranslator  # noqa: E402
# quality signals are now shared across translators (M6); import from the shared module.
from backend.engines.translation.quality import (  # noqa: E402
    _numbers_preserved, translation_quality as _translation_quality)

NATIVE = "നമസ്കാരം"


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- quality signals ----
def test_quality_rejects_the_real_defects():
    ck(_translation_quality(NATIVE, NATIVE)[1] == "unchanged", "echoed source rejected")
    ck(_translation_quality("x", "Every马克 set")[1] == "mixed_script", "CJK in English rejected")
    ck(_translation_quality("x", "Здравствуйте друзья")[1] == "mixed_script", "Cyrillic rejected")
    ck(_translation_quality("25 rupees", "15 rupees")[1] == "numeric_mismatch", "25→15 corruption rejected")
    ck(_translation_quality(NATIVE, "")[1] == "empty", "empty rejected")


def test_quality_accepts_legitimate_english():
    for s, o in [("നന്ദി", "Thank you"), ("x", "His name is José"), ("രവി", "Ravi called"),
                 ("Call 25 times", "Call them twenty-five times"), ("Pay 500", "Pay 500 rupees"),
                 ("x", "Account number 9to5 confirmed")]:
        ok, reason = _translation_quality(s, o)
        ck(ok, f"legit English must pass, got reject={reason} for {o!r}")


def test_numbers_preserved_normalizes_words():
    ck(_numbers_preserved("Call 25", "Call twenty-five"), "25 == twenty-five")
    ck(_numbers_preserved("Pay 500", "Pay 500 now"), "digits kept")
    ck(not _numbers_preserved("25 rupees", "15 rupees"), "25 vs 15 → not preserved")
    ck(_numbers_preserved("no numbers here", "nothing numeric"), "no source digits → trivially ok")


# ---- _attempt / translate integration ----
def _tr(reply):
    t = OllamaTranslator()
    t._client = True
    t._chat_json = lambda prompt, reply=reply: {"items": [{"i": 0, "text": reply}]}
    return t


def test_bad_output_becomes_unresolved_not_accepted():
    for reply in (NATIVE, "Every马克 set"):
        o = _tr(reply).translate([TranslationItem(i=0, text=NATIVE, src_lang="ml", speaker="S0")])[0]
        ck(o.text == "" and o.warnings, f"bad translation → empty + warning, not accepted: {o.text!r}")
        ck(any("translation_unresolved" in w for w in o.warnings), f"flagged unresolved: {o.warnings}")


def test_good_output_accepted():
    o = _tr("Thank you everyone").translate(
        [TranslationItem(i=0, text=NATIVE, src_lang="ml", speaker="S0")])[0]
    ck(o.text == "Thank you everyone" and not o.warnings, f"good translation accepted: {o.text!r}")


def test_prompt_is_json_not_python_repr():
    seen = []
    t = OllamaTranslator()
    t._client = True
    t._chat_json = lambda p: (seen.append(p), {"items": [{"i": 0, "text": "Hello"}]})[1]
    t.translate([TranslationItem(i=0, text="abc", src_lang="ml", speaker="S0")])
    ck('{"i": 0' in seen[0] and "{'i': 0" not in seen[0], f"prompt must be JSON: {seen[0].splitlines()[-1]}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("V2 correctness translation tests OK")
