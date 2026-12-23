"""Ollama Qwen 2.5 7B text translator — the Phase-2 DEFAULT (Option B).

Same model/approach as the V1 pipeline (backend/pipeline/translate.py), re-expressed as a
translation engine, but HARDENED so a long item can't overflow the model context:
  - each item's text is split into <=MAX_WORDS word windows;
  - windows are batched by a CHARACTER budget (not a fixed count of 20 whole calls — that
    was ~120k chars against an 8k context and produced garbage);
  - windows are translated with echoed indices, then re-joined per original item in order.
A missing window yields "" WITH a warning (never a silent fake). Native text is untouched.
"""
from __future__ import annotations

from ... import llm
from .base import BaseTranslator, TranslationItem, TranslationOut

MAX_WORDS = 60          # window size; ASR output is unpunctuated, so sentence-sized windows
CHAR_BUDGET = 5000      # per-prompt char cap (well under qwen2.5:7b num_ctx=8192)
MAX_WINDOWS_PER_BATCH = 25
_SYSTEM = ("You are a professional translator. Translate faithfully and naturally, "
           "preserving meaning, names, numbers and tone. Return only valid JSON.")


def _windows(text: str):
    w = text.split()
    if not w:
        return [""]
    return [" ".join(w[i:i + MAX_WORDS]) for i in range(0, len(w), MAX_WORDS)]


class OllamaTranslator(BaseTranslator):
    name = "ollama_qwen"
    kind = "text"

    def load(self) -> None:
        return  # Ollama is a running service; nothing to preload here

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        # expand to windowed sub-items, each tagged with its origin item + order
        subs = []   # (sub_index, orig_i, order, text)
        counts: dict[int, int] = {}
        for it in items:
            for order, win in enumerate(_windows(it.text)):
                subs.append((len(subs), it.i, order, win))
            counts[it.i] = counts.get(it.i, 0) + len(_windows(it.text))

        pieces: dict[int, dict[int, str]] = {it.i: {} for it in items}
        warn: dict[int, list[str]] = {it.i: [] for it in items}

        batch: list[tuple] = []
        budget = 0

        def flush(bt):
            if not bt:
                return
            payload = [{"i": s[0], "text": s[3]} for s in bt]
            prompt = (f"Translate each item's `text` into {tgt_lang}.\n"
                      f'Return JSON: {{"items":[{{"i":<same index>,"text":"<translation>"}}]}}\n'
                      f"Keep the same indices. Translate only; add no commentary.\n{payload}")
            try:
                resp = llm.chat_json(prompt, system=_SYSTEM)
                by_i = {int(x["i"]): str(x.get("text", "")) for x in resp.get("items", [])}
            except Exception as e:
                for s in bt:
                    warn[s[1]].append(f"translate failed: {type(e).__name__}")
                return
            for s in bt:
                sub_idx, orig_i, order, _ = s
                txt = by_i.get(sub_idx, "")
                pieces[orig_i][order] = txt
                if not txt:
                    warn[orig_i].append(f"missing window {order}")

        for s in subs:
            c = len(s[3])
            if batch and (budget + c > CHAR_BUDGET or len(batch) >= MAX_WINDOWS_PER_BATCH):
                flush(batch)
                batch, budget = [], 0
            batch.append(s)
            budget += c
        flush(batch)

        out = []
        for it in items:
            ordered = [pieces[it.i].get(k, "") for k in range(counts[it.i])]
            out.append(TranslationOut(i=it.i, text=" ".join(p for p in ordered if p).strip(),
                                      engine=self.name, warnings=warn[it.i]))
        return out
