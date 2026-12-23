"""Ollama Qwen 2.5 7B text translator — the Phase-2 DEFAULT (Option B).

Same model/approach as the V1 pipeline (backend/pipeline/translate.py), re-expressed as
a translation engine. Batched; indices echoed back and verified; a missing index yields
"" WITH a warning (V1 silently returned "" — the V2 contract flags it). Native text is
never touched here.
"""
from __future__ import annotations

from ... import llm
from .base import BaseTranslator, TranslationItem, TranslationOut

_BATCH = 20
_SYSTEM = ("You are a professional translator. Translate faithfully and naturally, "
           "preserving meaning, names, numbers and tone. Return only valid JSON.")


class OllamaTranslator(BaseTranslator):
    name = "ollama_qwen"
    kind = "text"

    def load(self) -> None:
        return  # Ollama is a running service; nothing to preload here

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        out: list[TranslationOut] = []
        for b in range(0, len(items), _BATCH):
            batch = items[b:b + _BATCH]
            payload = [{"i": it.i, "text": it.text} for it in batch]
            prompt = (f"Translate each item's `text` into {tgt_lang}.\n"
                      f'Return JSON: {{"items":[{{"i":<same index>,"text":"<translation>"}}]}}\n'
                      f"Keep the same indices. Translate only; add no commentary.\n{payload}")
            try:
                resp = llm.chat_json(prompt, system=_SYSTEM)
                by_i = {int(x["i"]): str(x.get("text", "")) for x in resp.get("items", [])}
            except Exception as e:
                for it in batch:
                    out.append(TranslationOut(i=it.i, text="", engine=self.name,
                                              warnings=[f"translate failed: {type(e).__name__}"]))
                continue
            for it in batch:
                txt = by_i.get(it.i, "")
                w = [] if txt else ["missing translation for index (model omitted it)"]
                out.append(TranslationOut(i=it.i, text=txt, engine=self.name, warnings=w))
        return out
