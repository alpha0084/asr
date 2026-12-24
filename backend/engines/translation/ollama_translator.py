"""Ollama Qwen 2.5 7B text translator — the Phase-2 DEFAULT (Option B).

Decoupled from the V1 backend.llm/settings (which resolve the model from Postgres) — V2
runs with no DB, so this calls the `ollama` client directly with model/host from ENV.
HARDENED against context overflow: each item's text is split into <=MAX_WORDS windows,
windows are batched by a CHARACTER budget (qwen2.5:7b has num_ctx 8192; the box measured
~3000 chars ~ 4k tokens, leaving room for the English output in the same window — 5000
chars reached ~6.9k input tokens and risked truncation), then re-joined per item in order.
A missing window yields "" WITH a warning (never a silent fake). Native text is untouched.
"""
from __future__ import annotations

import json
import os

from .. import _env
from .base import BaseTranslator, TranslationItem, TranslationOut

MAX_WORDS = 60
CHAR_BUDGET = 3000          # per-prompt input cap; box-measured safe against the 8192 ctx
MAX_WINDOWS_PER_BATCH = 20
# Cap output so a runaway/looping generation can't pin the GPU indefinitely (a live test
# with no cap stalled the shared Ollama ~60s). A translation batch can't legitimately need
# more than this; a batch that hits the cap or the timeout is recorded as a FAILURE.
NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "2500"))
REQUEST_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
_SYSTEM = ("You are a professional translator. Translate faithfully and naturally, "
           "preserving meaning, names, numbers and tone. Return only valid JSON.")


def _windows(text: str):
    w = text.split()
    if not w:
        return [""]
    return [" ".join(w[i:i + MAX_WORDS]) for i in range(0, len(w), MAX_WORDS)]


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


class OllamaTranslator(BaseTranslator):
    name = "ollama_qwen"
    kind = "text"

    def __init__(self):
        self._client = None
        self._model = _env.ollama_model()

    def load(self) -> None:
        import ollama
        # require_v2_ollama() FAILS CLOSED if the host is missing or a known production
        # endpoint — V2 can never reach prod Ollama (the ~60s reload-stall incident). timeout
        # bounds a hung request.
        self._client = ollama.Client(host=f"http://{_env.require_v2_ollama()}", timeout=REQUEST_TIMEOUT)

    def _chat_json(self, prompt: str) -> dict:
        resp = self._client.chat(
            model=self._model, format="json",
            messages=[{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_ctx": 8192, "num_predict": NUM_PREDICT})
        return json.loads(_strip_fences(resp["message"]["content"]))

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        if self._client is None:
            self.load()
        subs = []                 # (sub_index, orig_i, order, text)
        counts: dict[int, int] = {}
        for it in items:
            wins = _windows(it.text)
            for order, win in enumerate(wins):
                subs.append((len(subs), it.i, order, win))
            counts[it.i] = len(wins)

        pieces: dict[int, dict[int, str]] = {it.i: {} for it in items}
        warn: dict[int, list[str]] = {it.i: [] for it in items}

        def flush(bt):
            if not bt:
                return
            payload = [{"i": s[0], "text": s[3]} for s in bt]
            prompt = (f"Translate each item's `text` into {tgt_lang}.\n"
                      f'Return JSON: {{"items":[{{"i":<same index>,"text":"<translation>"}}]}}\n'
                      f"Keep the same indices. Translate only; add no commentary.\n{payload}")
            try:
                resp = self._chat_json(prompt)
                by_i = {int(x["i"]): str(x.get("text", "")) for x in resp.get("items", [])}
            except Exception as e:
                for s in bt:
                    warn[s[1]].append(f"translate failed: {type(e).__name__}")
                return
            for sub_idx, orig_i, order, _ in bt:
                txt = by_i.get(sub_idx, "")
                pieces[orig_i][order] = txt
                if not txt:
                    warn[orig_i].append(f"missing window {order}")

        batch, budget = [], 0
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
