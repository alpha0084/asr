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


def looks_repetitive(text: str) -> bool:
    """True only for PATHOLOGICAL model-loop output (N3) — applied to BOTH translators. Catches a short
    TOKEN run repeated ('no no no …'), one token dominating a long output, AND a repeated PHRASE ('the bill
    is ready' ×40). Conservative: needs a long output and a dominant share, so a few legitimate repeats
    never trip it."""
    toks = text.split()
    n = len(toks)
    if n < 12:
        return False
    longest = run = 1                                         # longest run of one repeated token
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        longest = max(longest, run)
    if longest >= 12:
        return True
    from collections import Counter
    top, cnt = Counter(toks).most_common(1)[0]
    if n >= 40 and cnt / n > 0.5:                            # a single token >50% of a long output
        return True
    # repeated PHRASE: an n-gram covering most of a long output (e.g. a 3-word phrase ×many).
    if n >= 12:
        for size in (2, 3, 4, 5):
            if n < size * 4:                                 # need enough room for several repeats
                continue
            grams = Counter(tuple(toks[i:i + size]) for i in range(n - size + 1))
            g, c = grams.most_common(1)[0]
            if c >= 4 and (c * size) / n > 0.6:
                return True
    return False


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


def _digit_values(text: str):
    """Numeric VALUES written as digits, TOKEN-aware. Only comma grouping INSIDE a number is normalised
    (9,847→9847, 1,23,456→123456); every other separator ('.', ':', '-', '/', space) is a token boundary,
    so 9.30 / 9:30 / 5-10 / 12 05 2026 each yield SEPARATE values. Unicode/script digits (Devanagari …)
    are handled by int(). Returns a list (multiset)."""
    t = re.sub(r"(?<=\d),(?=\d)", "", text)                   # drop thousands/lakh grouping only
    vals = []
    for g in re.findall(r"\d+", t):
        try:
            vals.append(int(g))                               # int() parses script digits too
        except (ValueError, OverflowError):
            pass
    return vals


# A bounded, closed month-number↔English-name equivalence (NOT a general language rule) — covers the
# common 12/05/2026 → "12 May 2026" reformatting. Non-English month names are an unsupported case.
_MONTHS = {1: ("january", "jan"), 2: ("february", "feb"), 3: ("march", "mar"), 4: ("april", "apr"),
           5: ("may",), 6: ("june", "jun"), 7: ("july", "jul"), 8: ("august", "aug"),
           9: ("september", "sep", "sept"), 10: ("october", "oct"), 11: ("november", "nov"),
           12: ("december", "dec")}


def _numbers_preserved(src: str, out: str) -> bool:
    """TOKEN-aware (not substring): every numeric VALUE in the source must appear in the output as the same
    value — written as digits, spelled out, or (for 1–12) an English month name. This distinguishes
    equivalent FORMATTING (9.30⇄9:30, 5-10⇄'5 to 10', 9,847⇄9847, 50000⇄'fifty thousand', 12/05⇄12 May)
    from actual numerical CHANGE (5→15, 50→500, 10.5→105 are now correctly rejected — a value is matched
    as a whole token, never as a substring of another number).

    Known unsupported cases (documented, not guessed): non-English month names; native-language spoken
    numbers (Core often writes numbers as Malayalam/Hindi words — parsing those needs a per-language
    lexicon we deliberately do NOT add). When the source carries no parseable digits the check is a no-op."""
    src_vals = _digit_values(src)
    if not src_vals:
        return True
    out_vals = set(_digit_values(out)) | _spoken_values(out)
    out_lower = out.lower()
    for v in src_vals:
        if v in out_vals:
            continue
        months = _MONTHS.get(v)
        if months and any(re.search(r"\b" + m + r"\b", out_lower) for m in months):
            continue                                          # 05 ⇄ "May" in a date — bounded equivalence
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
    if looks_repetitive(o):                 # N3: pathological model-loop output — applies to BOTH engines
        return False, "repetition"
    if not _numbers_preserved(s, o):
        return False, "numeric_mismatch"
    # residual gap (unchanged from before): a pure romanization of a non-Latin source is not reliably
    # detectable without a lexicon; we DO NOT guess here — that's left to the reference/semantic eval.
    return True, None
