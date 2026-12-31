"""R2: Malayalam "appam/then" translator-input correction. The stand-alone word അപ്പം → അപ്പോൾ for the
translator ONLY (native untouched), unless a reviewed food cue is in this/adjacent turns. Whole-word /
word-beginning cue match (never inside a word, so 'difficulty' ending in 'egg' is not a cue). Suffixed
forms and non-stand-alone occurrences are untouched. Pure, deterministic, no model."""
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

from backend.engines.translation import ml_corrections as mc  # noqa: E402
from backend.engines.translation.ml_corrections import APPAM, APPOL  # noqa: E402

EGG = "മുട്ട"              # മുട്ട (egg)
BUDHI = "ബുദ്ധി"       # ബുദ്ധി (prefix)
DIFFICULTY = BUDHI + EGG                             # ബുദ്ധിമുട്ട — ends with 'egg', does NOT start with it
APPAM_SUFFIXED = APPAM + "വും"        # അപ്പംവും — appam + suffix (longer word)


def ck(c, m):
    if not c:
        raise AssertionError(m)


def test_standalone_appam_replaced_native_untouched():
    native = f"{APPAM} parcel cheythu"
    out, applied = mc.correct_translator_text(native, [], cues=[])
    ck(applied and APPOL in out and APPAM not in out.split()[0], f"appam→appol for translator: {out}")
    ck(native.startswith(APPAM), "the ORIGINAL native string is unchanged (caller stores it)")


def test_food_cue_same_turn_keeps_original():
    native = f"{EGG} {APPAM}"                         # 'egg appam' → genuine food → keep
    out, applied = mc.correct_translator_text(native, [], cues=[EGG])
    ck(not applied and out == native, "food cue in the same turn → unchanged (ambiguous → keep)")


def test_food_cue_in_neighbour_keeps_original():
    out, applied = mc.correct_translator_text(APPAM, [f"{EGG} vேண்டും", ""], cues=[EGG])
    ck(not applied, "food cue in the previous turn → keep original")


def test_difficulty_is_not_a_cue():
    # the difficulty word ENDS with 'egg' but does not START with it → NOT a cue → appam still corrected
    native = f"{DIFFICULTY} {APPAM}"
    out, applied = mc.correct_translator_text(native, [], cues=[EGG])
    ck(applied and APPOL in out, f"'difficulty' must not protect appam (never match inside a word): {out}")


def test_suffixed_form_untouched():
    native = f"{APPAM_SUFFIXED} vந்து"
    out, applied = mc.correct_translator_text(native, [], cues=[])
    ck(not applied and out == native, "a suffixed/longer word containing appam is NOT replaced")


def test_edge_punctuation_ignored():
    native = f"{APPAM}."
    out, applied = mc.correct_translator_text(native, [], cues=[])
    ck(applied and out == f"{APPOL}.", f"edge punctuation preserved, core replaced: {out}")


def test_no_appam_no_change():
    native = "hello " + EGG
    out, applied = mc.correct_translator_text(native, [], cues=[EGG])
    ck(not applied and out == native, "no appam → no change")


def test_cue_whole_word_and_word_beginning_only():
    ck(mc.has_food_cue([EGG], cues=[EGG]), "whole-word cue matches")
    ck(mc.has_food_cue([EGG + "്"], cues=[EGG]), "word-beginning cue matches")
    ck(not mc.has_food_cue([BUDHI + EGG], cues=[EGG]), "cue inside/at end of a word does NOT match")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("R2 Malayalam appam-fix tests OK")
