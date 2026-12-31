"""R2: Malayalam translator-input correction (behind V2_ML_APPAM_FIX, default off).

Core writes the spoken word "then" as അപ്പം, which also spells the food "appam"; IndicTrans2 then reads
it as food. This changes ONLY the text handed to the translator — the stored/returned NATIVE transcript
stays byte-identical. The exact stand-alone word (edge punctuation ignored) → അപ്പോൾ ("then"), UNLESS a
reviewed food cue is present in the same turn or the one directly before/after (then it is genuinely
food and is left unchanged). Matches whole words or word-beginnings only — never inside a longer word or
a suffixed form. If the meaning is ambiguous (a cue nearby), the original wording is preserved.

NOT production-ready: the food-cue list must be completed + reviewed by a Malayalam speaker (Box protects
only 6/10 genuine food cases). Pure, deterministic, no model.
"""
from __future__ import annotations

import unicodedata

from ... import config

# exact codepoints from the Box spec
APPAM = "അപ്പം"           # അപ്പം  ("then" as Core writes it / also the food)
APPOL = "അപ്പോൾ"     # അപ്പോൾ ("then", unambiguous for the translator)

_EDGE = " \t\r\n.,!?;:\"'()[]{}…—-‌‍"    # edge punctuation stripped before matching


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def _core(tok: str) -> str:
    return _norm(tok).strip(_EDGE)


def _cues(cues=None):
    if cues is not None:
        return [c for c in cues if c]
    raw = config.V2_ML_FOOD_CUES
    return [_norm(c.strip()) for c in raw.split(",") if c.strip()]


def has_food_cue(texts, cues=None) -> bool:
    """A reviewed cue matches a token as a WHOLE WORD or WORD-BEGINNING (never inside a word, so the word
    for 'difficulty' that ends in the word for 'egg' is not a cue)."""
    cue_list = _cues(cues)
    if not cue_list:
        return False
    for t in texts:
        for tok in (t or "").split():
            c = _core(tok)
            if any(c == cue or c.startswith(cue) for cue in cue_list):
                return True
    return False


def correct_translator_text(native_text: str, neighbour_texts=(), cues=None):
    """Return (text_for_translator, applied). Replaces each stand-alone അപ്പം with അപ്പോൾ unless a food
    cue is present in native_text or a neighbour. The caller must NOT mutate the stored native text."""
    if not native_text or APPAM not in _norm(native_text):
        return native_text, False
    if has_food_cue([native_text, *neighbour_texts], cues):
        return native_text, False                      # food cue nearby → ambiguous → keep original
    out, applied = [], False
    for tok in native_text.split():
        if _core(tok) == APPAM:                        # exact stand-alone word (edge punct ignored)
            out.append(_norm(tok).replace(APPAM, APPOL))
            applied = True
        else:
            out.append(tok)                            # longer word / suffixed form → untouched
    return (" ".join(out) if applied else native_text), applied
