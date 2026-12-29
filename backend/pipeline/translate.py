"""Stage 3 (optional) — translate turns into a target language via the local LLM."""
import os
import time

from .. import llm

SYSTEM = (
    "You are a professional translator. Translate faithfully and naturally, "
    "preserving meaning and tone. Return only valid JSON."
)

_BATCH = 20   # turns per LLM call, to stay well within context

# --- Bounded-translation policy (hotfix) ---------------------------------------------------------------
# One pathological Hindi call looped for 814s inside a single un-bounded ollama call, holding a worker and
# stalling the queue (backlog 190). Translation is now bounded per batch AND per recording so a single bad
# generation is stopped in seconds and the worker is freed. Deadlines scale with the ACTUAL batch workload.
#   per-batch deadline = BASE + PER_TURN * turns_in_batch, capped at BATCH_MAX
#   per-batch token cap = min(TOK_MAX, TOK_BASE + TOK_PER_TURN * turns_in_batch)   (hard server-side stop)
#   overall per-recording budget = min(TOTAL_MAX, TOTAL_BASE + TOTAL_PER_TURN * total_turns)
# All overridable via env for tuning without a redeploy. A bound stops THAT batch (native text is always
# preserved); the recording's existing translation failure-handling then delivers with native intact.
_BATCH_BASE_S = float(os.getenv("V1_TRANSLATE_BATCH_BASE_S", "20"))
_BATCH_PER_TURN_S = float(os.getenv("V1_TRANSLATE_BATCH_PER_TURN_S", "4"))
_BATCH_MAX_S = float(os.getenv("V1_TRANSLATE_BATCH_MAX_S", "150"))
_TOK_BASE = int(os.getenv("V1_TRANSLATE_TOK_BASE", "128"))
_TOK_PER_TURN = int(os.getenv("V1_TRANSLATE_TOK_PER_TURN", "48"))
_TOK_MAX = int(os.getenv("V1_TRANSLATE_TOK_MAX", "2048"))
_TOTAL_BASE_S = float(os.getenv("V1_TRANSLATE_TOTAL_BASE_S", "30"))
_TOTAL_PER_TURN_S = float(os.getenv("V1_TRANSLATE_TOTAL_PER_TURN_S", "3"))
_TOTAL_MAX_S = float(os.getenv("V1_TRANSLATE_TOTAL_MAX_S", "600"))


def _batch_deadline(n):
    return min(_BATCH_MAX_S, _BATCH_BASE_S + _BATCH_PER_TURN_S * n)


def _batch_tokens(n):
    return min(_TOK_MAX, _TOK_BASE + _TOK_PER_TURN * n)


def _overall_budget(n):
    return min(_TOTAL_MAX_S, _TOTAL_BASE_S + _TOTAL_PER_TURN_S * n)

# Common language name/code aliases -> ISO code, to detect "already in target language".
LANG_ALIASES = {
    "en": "en", "english": "en", "hi": "hi", "hindi": "hi", "es": "es", "spanish": "es",
    "fr": "fr", "french": "fr", "de": "de", "german": "de", "pa": "pa", "punjabi": "pa",
    "ur": "ur", "urdu": "ur", "ar": "ar", "arabic": "ar", "pt": "pt", "portuguese": "pt",
    "zh": "zh", "chinese": "zh", "mandarin": "zh", "ru": "ru", "russian": "ru",
    "ja": "ja", "japanese": "ja", "it": "it", "italian": "it", "bn": "bn", "bengali": "bn",
    "ta": "ta", "tamil": "ta", "te": "te", "telugu": "te", "mr": "mr", "marathi": "mr",
    "gu": "gu", "gujarati": "gu", "kn": "kn", "kannada": "kn", "ml": "ml", "malayalam": "ml",
}


def norm_lang(x: str | None) -> str | None:
    return LANG_ALIASES.get((x or "").strip().lower())


def same_language(detected_code: str | None, target: str | None) -> bool:
    """True if the source is already in the requested target language (so skip translation)."""
    a, b = norm_lang(detected_code), norm_lang(target)
    return bool(a and b and a == b)


def translate_turns(turns: list, target_language: str, on_progress=None) -> list:
    """Add a `text_translated` field to each turn. No-op if target_language is empty.

    Bounded (hotfix): each batch runs under a workload-scaled deadline + token cap; the whole recording
    runs under an overall budget. A batch that hits a bound (deadline / token cap / repetition loop) is
    STOPPED — its generation is cancelled server-side, the worker is freed — and left untranslated (native
    text in `text` is untouched); the remaining batches still run until the overall budget is spent. One
    pathological batch can no longer block this recording or the workers behind it."""
    if not turns or not target_language:
        return turns

    for t in turns:
        t.setdefault("text_translated", "")              # every turn carries the field; a skipped/bounded
                                                         # batch simply leaves it blank (native untouched)
    n_batches = (len(turns) + _BATCH - 1) // _BATCH
    budget = _overall_budget(len(turns))
    t0 = time.monotonic()
    for bi, start in enumerate(range(0, len(turns), _BATCH), 1):
        if on_progress:
            on_progress(bi, n_batches)
        batch = turns[start:start + _BATCH]
        if time.monotonic() - t0 >= budget:              # overall budget spent → stop, keep native + partial
            break
        remaining = max(1.0, budget - (time.monotonic() - t0))
        deadline = min(_batch_deadline(len(batch)), remaining)
        payload = [{"i": start + k, "text": t["text"]} for k, t in enumerate(batch)]
        prompt = (
            f"Translate each item's `text` into {target_language}.\n"
            f'Return JSON: {{"items":[{{"i":<same index>,"text":"<translation>"}}]}}\n'
            f"Keep the same indices. Translate only; add no commentary.\n\n"
            f"{payload}"
        )
        try:
            out = llm.chat_json_bounded(prompt, system=SYSTEM, deadline_s=deadline,
                                        max_tokens=_batch_tokens(len(batch)))
        except llm.TranslationBounded:
            continue                                     # batch stopped at a bound; native preserved, move on
        by_i = {item["i"]: item.get("text", "") for item in out.get("items", [])}
        for k, t in enumerate(batch):
            t["text_translated"] = by_i.get(start + k, "")
    return turns
