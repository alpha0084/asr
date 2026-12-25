"""ASR quality validator (V2 spec §20).

Heuristic checks on a native transcript — NOT a guarantee of accuracy, a trigger for
selective retry/fallback. Catches the failure modes we've actually seen on this data:
empty-despite-speech, repetition loops, implausible length, and WRONG SCRIPT for the
expected language (the Whisper-emits-Punjabi-for-Malayalam bug), plus LID disagreement.

Returns a structured verdict; the router walks to the fallback engine on
`retry_recommended`/`failed`. All thresholds are conservative and configurable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Unicode script blocks we care about on this data.
_SCRIPTS = {
    "latin": re.compile(r"[A-Za-z]"),
    "malayalam": re.compile(r"[ഀ-ൿ]"),
    "devanagari": re.compile(r"[ऀ-ॿ]"),   # hi/mr
    "tamil": re.compile(r"[஀-௿]"),
    "telugu": re.compile(r"[ఀ-౿]"),
    "kannada": re.compile(r"[ಀ-೿]"),
    "gurmukhi": re.compile(r"[਀-੿]"),      # Punjabi — the known misdetection
    "arabic": re.compile(r"[؀-ۿ]"),
    "bengali": re.compile(r"[ঀ-৿]"),
    "gujarati": re.compile(r"[઀-૿]"),
    "oriya": re.compile(r"[଀-୿]"),
    # scripts this product NEVER produces — their presence means a misrouted/mis-transcribed language
    # (the Macedonian→Cyrillic / implausible-LID failures). Detected so we can flag + recover.
    "cyrillic": re.compile(r"[Ѐ-ӿ]"),
    "greek": re.compile(r"[Ͱ-Ͽ΄-ώ]"),
    "cjk": re.compile(r"[一-鿿]"),
    "hangul": re.compile(r"[가-힣]"),
    "kana": re.compile(r"[ぁ-ゟ゠-ヿ]"),
    "hebrew": re.compile(r"[֐-׿]"),
    "thai": re.compile(r"[฀-๿]"),
}
# Scripts the product legitimately produces (Indic + Latin for code-mix/en + Arabic). A transcript
# whose DOMINANT script is outside this set is implausible regardless of the routed language.
_PRODUCT_SCRIPTS = {"latin", "malayalam", "devanagari", "tamil", "telugu", "kannada", "gurmukhi",
                    "arabic", "bengali", "gujarati", "oriya"}
_IMPLAUSIBLE_SHARE = 0.30     # dominant implausible script beyond this → flag + retry
# Which scripts are acceptable for a given internal language code (Latin always allowed —
# code-mixed English words and romanized tokens are legitimate).
_LANG_SCRIPTS = {
    "ml": {"malayalam", "latin"}, "hi": {"devanagari", "latin"},
    "ta": {"tamil", "latin"}, "te": {"telugu", "latin"}, "kn": {"kannada", "latin"},
    "bn": {"bengali", "latin"}, "mr": {"devanagari", "latin"},
    "en": {"latin"}, "ar": {"arabic", "latin"},
}
MAX_CPS = 35.0      # chars/sec above this is implausible (timing collapse / loop)
MIN_SPEECH_FOR_EMPTY = 1.5
# For an Indic language, Latin is allowed (code-mixed English, names, numbers) — but if the
# output is OVERWHELMINGLY Latin with almost no native script, the ASR likely romanized/
# mis-recognized the whole utterance (the Whisper-emits-Latin-for-Malayalam failure). These
# thresholds separate legitimate code-mix from a romanized-whole-transcript. UNCALIBRATED —
# configurable; tune against the benchmark.
LATIN_DOMINANT_SHARE = 0.60   # Latin must dominate this much to be suspect
MIN_NATIVE_SHARE = 0.15       # ...AND native script nearly absent
# Indic codes whose native script we expect to see at least a little of.
_INDIC_NATIVE = {"ml": "malayalam", "hi": "devanagari", "ta": "tamil", "te": "telugu",
                 "kn": "kannada", "bn": "bengali", "mr": "devanagari"}


@dataclass
class Verdict:
    status: str = "ok"                       # ok | retry_recommended | failed
    warnings: list[str] = field(default_factory=list)
    retry_reason: str | None = None
    dominant_script: str | None = None
    script_mix: dict[str, float] = field(default_factory=dict)


def _script_mix(text: str) -> dict[str, float]:
    counts = {name: len(rx.findall(text)) for name, rx in _SCRIPTS.items()}
    total = sum(counts.values())
    if not total:
        return {}
    return {k: round(v / total, 3) for k, v in counts.items() if v}


def _repetitive(text: str) -> bool:
    w = text.split()
    for n in (3, 4, 5):
        for i in range(len(w) - n * 4):
            g = w[i:i + n]
            if all(w[i + k * n:i + (k + 1) * n] == g for k in range(4)):
                return True
    return False


def validate(native_text: str, *, expected_lang: str | None, detected_lang: str | None,
             duration_s: float, had_speech: bool = True) -> Verdict:
    """expected_lang = the routed/LID language; detected_lang = what the engine reported."""
    v = Verdict()
    text = (native_text or "").strip()

    if not text:
        if had_speech and duration_s >= MIN_SPEECH_FOR_EMPTY:
            v.status = "retry_recommended"; v.retry_reason = "empty_despite_speech"
            v.warnings.append("empty_transcript")
        return v

    mix = _script_mix(text)
    v.script_mix = mix
    v.dominant_script = max(mix, key=mix.get) if mix else None

    # PRODUCT-LEVEL script plausibility — independent of the routed language. A transcript dominated by
    # a script we never produce (Cyrillic/Greek/CJK/...) means the language was misdetected/misrouted
    # (the Macedonian/Faroese failures gave a Cyrillic transcript with NO warning because the old check
    # only ran for known expected languages). Flag + retry so it can't become silently authoritative.
    implausible = {k: s for k, s in mix.items() if k not in _PRODUCT_SCRIPTS}
    if implausible:
        worst = max(implausible, key=implausible.get)
        if implausible[worst] >= _IMPLAUSIBLE_SHARE:
            v.warnings.append(f"implausible_script:{worst}")
            v.status = "retry_recommended"
            v.retry_reason = "implausible_script"

    # WRONG SCRIPT for the expected language (the Punjabi-for-Malayalam failure).
    if expected_lang in _LANG_SCRIPTS and v.dominant_script:
        ok_scripts = _LANG_SCRIPTS[expected_lang]
        if v.dominant_script not in ok_scripts and mix.get(v.dominant_script, 0) > 0.4:
            v.status = "retry_recommended"
            v.retry_reason = "unexpected_script"
            v.warnings.append(f"unexpected_script:{v.dominant_script}_for_{expected_lang}")

    # LATIN-DOMINANT for an Indic language: Latin is "allowed" (code-mix) but a near-total
    # Latin transcript with almost no native script is a romanized/mis-recognized whole
    # utterance -> suspect, route to the Indic-capable fallback. Preserves original text +
    # all model_attempts (handled by the caller); only flags + recommends retry.
    native = _INDIC_NATIVE.get(expected_lang)
    if native and mix.get("latin", 0) >= LATIN_DOMINANT_SHARE and mix.get(native, 0) < MIN_NATIVE_SHARE:
        v.warnings.append(f"latin_dominant_for_{expected_lang}")
        if v.status == "ok":
            v.status = "retry_recommended"
            v.retry_reason = "script_mismatch"

    if _repetitive(text):
        v.warnings.append("repetitive_output")
        if v.status == "ok":
            v.status = "retry_recommended"; v.retry_reason = "repetitive_output"

    if duration_s > 0 and (len(text) / duration_s) > MAX_CPS:
        v.warnings.append("abnormal_length")
        if v.status == "ok":
            v.status = "retry_recommended"; v.retry_reason = "abnormal_length"

    if expected_lang and detected_lang and expected_lang != detected_lang:
        v.warnings.append(f"language_disagreement:{detected_lang}_vs_{expected_lang}")

    return v
