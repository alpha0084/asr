"""Language-aware ASR router (V2 spec §19 + the approved Phase-2 routing policy).

Maps an internal language code to an ordered list of engine candidates (primary first,
then fallbacks). The router returns a plan; the caller walks it, trying the next engine
when one is unavailable (registry load failure) or the quality validator rejects a result.
This is a candidate policy — the FINAL production routing is decided by benchmarks, not
by this table. Every route is overridable via config (settings/db), not hardcoded at the
call site.

Policy decisions NOT fully resolvable from language code alone, handled explicitly:
  - "Indian-accented English" vs plain English: the LID reports `en`; accent is not a
    separate LID class. We expose an `accented_en` route for when an upstream signal
    (speaker profile / low Whisper confidence) suggests it, defaulting plain `en` to turbo.
  - code-mixed Indic+English: routed by DOMINANT language (never per-word engine
    switching) — handled upstream in the chunker/LID, which emits one dominant code.
  - unknown: re-evaluate language first, then fall to Whisper large-v3.
"""
from __future__ import annotations

# Indic languages that route to Indic Core first.
INDIC_PRIMARY = {"ml", "hi", "ta", "te", "kn", "bn", "mr", "gu", "pa", "or", "as", "ur", "ne", "sa"}

DEFAULT_ROUTES: dict[str, list[str]] = {
    "ml": ["indic_core", "whisper_large_v3"],
    "hi": ["indic_core", "whisper_large_v3"],
    "hinglish": ["indic_core", "indic_flex", "whisper_large_v3"],
    "ta": ["indic_core", "whisper_large_v3"],
    "te": ["indic_core", "whisper_large_v3"],
    "kn": ["indic_core", "whisper_large_v3"],
    "en": ["whisper_turbo", "whisper_large_v3"],
    "accented_en": ["whisper_turbo", "indic_core"],
    "ar": ["whisper_large_v3"],              # + future Arabic-specific adapter
    "unknown": ["whisper_large_v3"],         # after a language re-evaluation pass
}

# Anything in INDIC_PRIMARY without an explicit row uses this.
_INDIC_DEFAULT = ["indic_core", "whisper_large_v3"]
# Anything else entirely (unsupported / non-Indic / non-en / non-ar).
_GLOBAL_DEFAULT = ["whisper_large_v3"]


def _english_on_core() -> bool:
    """M5: read the independently-configurable English-on-Core flag live (so it can be toggled per
    benchmark run / test). Default off ⇒ English routing unchanged."""
    try:
        from ... import config
        return bool(config.V2_ENGLISH_ON_CORE)
    except Exception:
        return False


def route(language: str | None, *, overrides: dict[str, list[str]] | None = None) -> list[str]:
    """Ordered engine candidates for a (dominant) language code. `overrides` merges over
    DEFAULT_ROUTES so deployments can re-point any route without code changes."""
    table = {**DEFAULT_ROUTES, **(overrides or {})}
    code = (language or "unknown").strip().lower()
    # M5: optional playground-style English-on-Core — only when enabled AND the caller hasn't explicitly
    # overridden this code. Reproduces the playground's choice to keep en on Core for a controlled compare.
    if code in ("en", "accented_en") and not (overrides and code in overrides) and _english_on_core():
        return ["indic_core", "whisper_large_v3"] if code == "en" else ["indic_core", "whisper_turbo"]
    if code in table:
        return list(table[code])
    if code in INDIC_PRIMARY:
        return list(_INDIC_DEFAULT)
    return list(_GLOBAL_DEFAULT)
