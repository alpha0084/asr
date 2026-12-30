"""Translation router (V2 spec §21).

Phase-2 default = Option B: everything non-English goes to the Ollama Qwen translator;
English is passthrough (no model call). IndicTrans2 / Whisper-direct are selectable via
config for the Phase-5 benchmark but are NOT the default until results justify a switch.
"""
from __future__ import annotations

import os

from .base import TranslationItem, TranslationOut
from .indictrans2 import IndicTrans2Translator
from .ollama_translator import OllamaTranslator
from .quality import translation_quality

# F3: cap how many primary-engine rejects we hand to the Qwen fallback in one recovery pass (Qwen batches +
# budgets internally too). A huge reject count usually means the service is unhealthy, not isolated rejects.
_FALLBACK_MAX = int(os.getenv("V2_FALLBACK_MAX_ITEMS", "400"))

# src language -> translator engine name. Overridable via config.
DEFAULT_TRANSLATION_ROUTES: dict[str, str] = {
    "en": "passthrough",
    # all Indic + unknown default to the LLM in Phase 2
    "_default": "ollama_qwen",
}

# Lazy: translators load on first use (translate() self-loads), so importing this module
# doesn't require the ollama client/package unless translation actually runs. IndicTrans2 is
# registered as a SELECTABLE alternative (candidate E) but Qwen stays the default route.
_TRANSLATORS = {"ollama_qwen": OllamaTranslator(), "indictrans2": IndicTrans2Translator()}


def translate_items(items: list[TranslationItem], tgt_lang: str = "en",
                    overrides: dict[str, str] | None = None, fallback_admit=None) -> list[TranslationOut]:
    """Group items by chosen engine and translate. English passthrough copies native text
    across (no model call), per spec §21 'don't call a translation model for English'.

    fallback_admit (F4): optional GPU-admission context-manager factory wrapped around the Qwen recovery
    so the fallback is admitted under QWEN's estimate (reentrant with the caller's slot). None → no gating
    (CPU tests / Qwen-primary)."""
    table = {**DEFAULT_TRANSLATION_ROUTES, **(overrides or {})}
    out: list[TranslationOut] = []
    groups: dict[str, list[TranslationItem]] = {}
    for it in items:
        engine = table.get(it.src_lang, table.get("_default", "ollama_qwen"))
        groups.setdefault(engine, []).append(it)
    primary_engine = None
    for engine, group in groups.items():
        if engine == "passthrough":
            out.extend(TranslationOut(i=it.i, text=it.text, engine="passthrough") for it in group)
            continue
        if engine != "ollama_qwen":
            primary_engine = engine                  # the non-Qwen primary (e.g. indictrans2 on arm E)
        translator = _TRANSLATORS.get(engine) or _TRANSLATORS["ollama_qwen"]
        out.extend(translator.translate(group, tgt_lang=tgt_lang))
    out = _recover_via_qwen(items, out, tgt_lang, primary_engine, fallback_admit)
    return sorted(out, key=lambda o: o.i)


def _is_transient(o: TranslationOut) -> bool:
    # a service outage marker (':transient') — must be RETRIED on the primary, not masked by Qwen.
    return any("transient" in w.split(":") for w in (o.warnings or []))


def _is_recoverable_reject(o: TranslationOut, primary_engine: str | None) -> bool:
    """A NON-transient reject from the non-Qwen primary: empty English carrying an unresolved marker (the
    105 repetition / 75 mixed-script / 1 unsupported rejects). Excludes transient outages and anything Qwen
    already produced."""
    if primary_engine is None or o.engine != primary_engine:
        return False
    if (o.text or "").strip():
        return False
    if _is_transient(o):
        return False
    return any("translation_unresolved" in w for w in (o.warnings or []))


def _recover_via_qwen(items, out, tgt_lang, primary_engine, fallback_admit=None):
    """F3: recover non-transient primary rejects through the EXISTING Qwen translator. IndicTrans2 stays
    primary; only its non-transient rejects are re-tried on Qwen, Qwen's output is quality-validated, and
    valid results are merged by original item id (order + ids preserved → speaker/timestamps, which the
    caller keys by id, are untouched). Anything Qwen also fails stays honestly unresolved. Never silent:
    a recovered item is tagged translation_recovered:indictrans2->qwen. The Qwen call is run under
    fallback_admit (F4) so it is GPU-admitted with Qwen's own estimate (reentrant with the caller's slot)."""
    import contextlib
    reject_ids = [o.i for o in out if _is_recoverable_reject(o, primary_engine)]
    if not reject_ids:
        return out
    src_by_i = {it.i: it for it in items}
    recover = [src_by_i[i] for i in reject_ids[:_FALLBACK_MAX] if i in src_by_i]
    admit = fallback_admit if callable(fallback_admit) else (lambda: contextlib.nullcontext())
    try:
        with admit():                                # F4: Qwen fallback admitted under Qwen's estimate
            qout = {o.i: o for o in _TRANSLATORS["ollama_qwen"].translate(recover, tgt_lang=tgt_lang)}
    except Exception:
        return out                                   # recovery is best-effort; originals (unresolved) stand
    merged = []
    for o in out:
        if o.i not in reject_ids:
            merged.append(o)
            continue
        q = qout.get(o.i)
        qtext = (q.text if q else "") or ""
        # apply the EXISTING quality gate to Qwen's output (Qwen already self-gates; this is explicit).
        ok = bool(qtext.strip()) and translation_quality(src_by_i[o.i].text, qtext)[0]
        if ok:
            merged.append(TranslationOut(i=o.i, text=qtext, engine="ollama_qwen_fallback",
                                         warnings=["translation_recovered:indictrans2->qwen"]))
        else:
            merged.append(o)                         # Qwen also failed → keep the honest unresolved reject
    return merged
