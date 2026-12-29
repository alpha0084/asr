"""Translation router (V2 spec §21).

Phase-2 default = Option B: everything non-English goes to the Ollama Qwen translator;
English is passthrough (no model call). IndicTrans2 / Whisper-direct are selectable via
config for the Phase-5 benchmark but are NOT the default until results justify a switch.
"""
from __future__ import annotations

from .base import TranslationItem, TranslationOut
from .indictrans2 import IndicTrans2Translator
from .ollama_translator import OllamaTranslator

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
                    overrides: dict[str, str] | None = None) -> list[TranslationOut]:
    """Group items by chosen engine and translate. English passthrough copies native text
    across (no model call), per spec §21 'don't call a translation model for English'."""
    table = {**DEFAULT_TRANSLATION_ROUTES, **(overrides or {})}
    out: list[TranslationOut] = []
    groups: dict[str, list[TranslationItem]] = {}
    for it in items:
        engine = table.get(it.src_lang, table.get("_default", "ollama_qwen"))
        groups.setdefault(engine, []).append(it)
    for engine, group in groups.items():
        if engine == "passthrough":
            out.extend(TranslationOut(i=it.i, text=it.text, engine="passthrough") for it in group)
            continue
        translator = _TRANSLATORS.get(engine) or _TRANSLATORS["ollama_qwen"]
        out.extend(translator.translate(group, tgt_lang=tgt_lang))
    return sorted(out, key=lambda o: o.i)
