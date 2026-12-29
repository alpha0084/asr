"""Shared translation-quality signals — used by EVERY translator (Qwen + IndicTrans2) so arms are
evaluated consistently (M6). English output should be Latin-script and must not echo an untranslated
NON-Latin source, be wrong-script, or drop/corrupt the source's numbers.

These are SIGNALS, not proof of accuracy. They are deliberately conservative: legitimate names, identifiers,
code-switched terms, and valid numeric *formatting* must pass (M7) — only genuine loss/corruption fails.
"""
from __future__ import annotations

import os
import re

NONLATIN_MAX = float(os.getenv("V2_TR_NONLATIN_MAX", "0.30"))     # >30% non-Latin letters ⇒ wrong script

_ONES = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
     "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_SCALES = {"thousand": 1000, "lakh": 100000, "lakhs": 100000, "crore": 10000000, "crores": 10000000,
           "million": 1000000, "billion": 1000000000}
_NUMWORD = set(_ONES) | set(_TENS) | {"hundred"} | set(_SCALES) | {"and"}


def _nonlatin_letters(text: str) -> int:
    # letters beyond Latin Extended-B (>0x24F) are a non-Latin SCRIPT (CJK/Indic/Arabic/Cyrillic…).
    # Latin diacritics (é, ñ, ü, ç … all ≤0x24F) are NOT counted, so legitimate names pass.
    return sum(1 for c in text if c.isalpha() and ord(c) > 0x24F)


def _is_nonlatin_source(src: str) -> bool:
    """True if the source still carries real non-Latin script (so there was something to translate).
    An already-Latin source — English or romanized, e.g. 'OK sir' — returning unchanged is NOT a failure."""
    letters = [c for c in src if c.isalpha()]
    if not letters:
        return False
    nl = sum(1 for c in letters if ord(c) > 0x24F)
    return nl >= 2 or nl / len(letters) > NONLATIN_MAX


def _spoken_values(text: str) -> set[int]:
    """Set of integer values spelled out as words in `text`. Splits into maximal number-word runs so
    multiple separate numbers each resolve ('fifty thousand' → 50000; 'forty-seven' → 47)."""
    toks = re.split(r"[^a-z]+", text.lower())
    out: set[int] = set()
    run: list[str] = []

    def _flush():
        if not run:
            return
        result, current, seen = 0, 0, False
        for w in run:
            if w == "and":
                continue
            if w in _ONES:
                current += _ONES[w]; seen = True
            elif w in _TENS:
                current += _TENS[w]; seen = True
            elif w == "hundred":
                current = (current or 1) * 100; seen = True
            elif w in _SCALES:
                result += (current or 1) * _SCALES[w]; current = 0; seen = True
        if seen:
            out.add(result + current)

    for t in toks:
        if t in _NUMWORD:
            run.append(t)
        else:
            _flush(); run = []
    _flush()
    return out


def _numbers_preserved(src: str, out: str) -> bool:
    """Every DIGIT group in the source must survive in the output — as the same digits (ignoring thousands
    separators so 9847 ⇄ 9,847 ⇄ 1,23,456 pass) OR spelled out ('fifty thousand' for 50000). Only
    digit-bearing sources are checked; separators, currency symbols and date/phone punctuation don't count
    as corruption. Genuine corruption (9847 → 9834, or a dropped number) still fails."""
    # drop separators that sit BETWEEN digits on BOTH sides, so differing formatting of the same number
    # matches: 9,847 ⇄ 9847, 1,23,456 ⇄ 123456, 98765 43210 ⇄ 9876543210, 12 05 2026 ⇄ 12/05/2026.
    _sep = lambda s: re.sub(r"(?<=\d)[,\s/.\-](?=\d)", "", s)
    src_digits, out_digits = _sep(src), _sep(out)
    spoken = None
    for g in re.findall(r"\d+", src_digits):
        if g in out_digits:                                   # same digits survive (any surrounding punct)
            continue
        if spoken is None:
            spoken = _spoken_values(out)
        try:
            if int(g) in spoken:                              # spelled-out equivalent present
                continue
        except (ValueError, OverflowError):
            pass
        return False
    return True


def translation_quality(src: str, out: str):
    """Return (ok, reason). Rejects: empty, an untranslated echo of a NON-Latin source, wrong-script
    (mixed) output, and dropped/corrupted numbers. A reject marks the window UNRESOLVED so the caller's
    bounded retry / honest-incompleteness policy applies. reason ∈ {empty, unchanged, mixed_script,
    numeric_mismatch} or None when ok."""
    s, o = (src or "").strip(), (out or "").strip()
    if not o:
        return False, "empty"
    # echo is only a failure when the source had non-Latin content to translate; an already-Latin source
    # ('OK sir', 'Ravi called') legitimately comes back unchanged (M7).
    if o == s and _is_nonlatin_source(s):
        return False, "unchanged"
    letters = [c for c in o if c.isalpha()]
    if letters:
        nonlatin = sum(1 for c in letters if ord(c) > 0x24F)
        if nonlatin >= 2 or nonlatin / len(letters) > NONLATIN_MAX:
            return False, "mixed_script"
    if not _numbers_preserved(s, o):
        return False, "numeric_mismatch"
    # residual gap (unchanged from before): a pure romanization of a non-Latin source is not reliably
    # detectable without a lexicon; we DO NOT guess here — that's left to the reference/semantic eval.
    return True, None
