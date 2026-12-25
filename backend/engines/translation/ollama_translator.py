"""Ollama Qwen 2.5 7B text translator — the Phase-2 DEFAULT (Option B).

Decoupled from V1 backend.llm/settings (no DB) — calls the `ollama` client directly with model/host
from ENV. HARDENED for reliability (the diarization-failure batches that lost translations):

- each item's text is split into <=MAX_WORDS windows (context-overflow guard);
- windows are batched by BOTH an input CHAR budget AND an estimated OUTPUT-token budget (so a batch's
  JSON response can't exceed num_predict and get truncated into invalid JSON);
- a response is parsed per-segment: integer ids validated against the batch, duplicates/unknown ids
  ignored, empty/missing translations treated as not-done;
- VALID segments are kept even when part of a response fails (no whole-batch discard);
- missing/invalid segments are RETRIED with smaller batches (recursive halving) down to a single
  segment — the bounded local fallback. A segment unresolved after that carries an explicit warning
  and empty translation (NEVER a fabricated/fake translation, never a dropped native transcript).

Native text / speaker / timestamps live on the turn and are untouched here.
"""
from __future__ import annotations

import json
import logging
import os

from .. import _env
from .base import BaseTranslator, TranslationItem, TranslationOut

log = logging.getLogger(__name__)

MAX_WORDS = 60
CHAR_BUDGET = 3000            # per-prompt INPUT cap; box-measured safe against the 8192 ctx
MAX_WINDOWS_PER_BATCH = 20
NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "2500"))
REQUEST_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
# Keep a batch's ESTIMATED output comfortably under num_predict so the JSON response can't truncate.
# English output ≈ input length; ~4 chars/token; +JSON overhead per item. Use 85% of num_predict.
_OUTPUT_TOKEN_BUDGET = int(NUM_PREDICT * 0.85)
_CHARS_PER_TOKEN = 4
_JSON_OVERHEAD_TOKENS = 8     # {"i":N,"text":"..."} scaffolding per item
MAX_RETRY_DEPTH = 4          # bounded split-retry (halving) before single-segment fallback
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


def _est_output_tokens(text: str) -> int:
    return len(text) // _CHARS_PER_TOKEN + _JSON_OVERHEAD_TOKENS


class OllamaTranslator(BaseTranslator):
    name = "ollama_qwen"
    kind = "text"

    def __init__(self):
        self._client = None
        self._model = _env.ollama_model()

    def load(self) -> None:
        import ollama
        # require_v2_ollama() FAILS CLOSED if the host is missing or a known production endpoint.
        self._client = ollama.Client(host=f"http://{_env.require_v2_ollama()}", timeout=REQUEST_TIMEOUT)

    def _chat_json(self, prompt: str) -> dict:
        resp = self._client.chat(
            model=self._model, format="json",
            messages=[{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_ctx": 8192, "num_predict": NUM_PREDICT})
        return json.loads(_strip_fences(resp["message"]["content"]))

    # ---- batching: bound by input chars AND estimated output tokens AND window count ----
    def _batches(self, subs):
        batch, in_chars, out_tok = [], 0, 0
        for s in subs:
            c = len(s[3])
            ot = _est_output_tokens(s[3])
            if batch and (in_chars + c > CHAR_BUDGET or out_tok + ot > _OUTPUT_TOKEN_BUDGET
                          or len(batch) >= MAX_WINDOWS_PER_BATCH):
                yield batch
                batch, in_chars, out_tok = [], 0, 0
            batch.append(s)
            in_chars += c
            out_tok += ot
        if batch:
            yield batch

    def _attempt(self, subs, tgt_lang, stats):
        """One model call for `subs`. Returns (got {sub_idx: text}, missing [subs]). Validates ids
        (int, in this batch, non-duplicate) and content (non-empty str). Parse/truncation error →
        everything missing (so it is retried smaller, not discarded)."""
        stats["calls"] += 1
        payload = [{"i": s[0], "text": s[3]} for s in subs]
        prompt = (f"Translate each item's `text` into {tgt_lang}.\n"
                  f'Return JSON: {{"items":[{{"i":<same index>,"text":"<translation>"}}]}}\n'
                  f"Keep the same indices. Translate only; add no commentary.\n{payload}")
        try:
            resp = self._chat_json(prompt)
        except Exception as e:
            stats["parse_failures"] += 1
            return {}, list(subs)
        allowed = {s[0] for s in subs}
        got: dict[int, str] = {}
        for x in (resp.get("items") or []):
            try:
                idx = int(x["i"])
            except (KeyError, ValueError, TypeError):
                continue
            if idx not in allowed or idx in got:        # unknown or DUPLICATE id → ignore
                continue
            txt = x.get("text")
            if isinstance(txt, str) and txt.strip():
                got[idx] = txt
        missing = [s for s in subs if s[0] not in got]
        return got, missing

    def _resolve(self, subs, tgt_lang, out_pieces, stats, depth=0):
        """Resolve `subs` into out_pieces[sub_idx]=text. Keep valid, retry missing with smaller
        batches (halving) down to singletons. Unresolved singletons stay absent (caller warns)."""
        if not subs:
            return
        got, missing = self._attempt(subs, tgt_lang, stats)
        out_pieces.update(got)
        if not missing:
            return
        if len(subs) == 1:                               # single segment already failed its own call
            stats["unresolved"] += 1                     # bounded local fallback exhausted
            return
        if depth >= MAX_RETRY_DEPTH:                     # stop halving → try each missing alone, once
            for s in missing:
                self._resolve([s], tgt_lang, out_pieces, stats, depth + 1)
            return
        stats["retries"] += 1
        mid = len(missing) // 2 or 1
        self._resolve(missing[:mid], tgt_lang, out_pieces, stats, depth + 1)
        self._resolve(missing[mid:], tgt_lang, out_pieces, stats, depth + 1)

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        if self._client is None:
            self.load()
        subs = []                                        # (sub_idx, orig_i, order, text) — NON-empty windows
        counts: dict[int, int] = {}
        pieces: dict[int, dict[int, str]] = {it.i: {} for it in items}
        for it in items:
            wins = _windows(it.text)
            counts[it.i] = len(wins)
            for order, win in enumerate(wins):
                if win.strip():
                    subs.append((len(subs), it.i, order, win))
                else:
                    pieces[it.i][order] = ""             # empty window → no model call needed

        resolved: dict[int, str] = {}
        stats = {"calls": 0, "retries": 0, "parse_failures": 0, "unresolved": 0}
        for batch in self._batches(subs):
            self._resolve(batch, tgt_lang, resolved, stats)

        # map resolved sub texts back to (orig_i, order); flag any window still unresolved
        sub_meta = {s[0]: (s[1], s[2]) for s in subs}
        warn: dict[int, list[str]] = {it.i: [] for it in items}
        for sidx, (orig_i, order) in sub_meta.items():
            if sidx in resolved:
                pieces[orig_i][order] = resolved[sidx]
            else:
                pieces[orig_i][order] = ""
                warn[orig_i].append(f"translation_unresolved:window_{order}")

        if stats["parse_failures"] or stats["unresolved"]:
            log.warning("translate: %d items, %d model calls (%d retries, %d parse-failures, "
                        "%d unresolved windows)", len(items), stats["calls"], stats["retries"],
                        stats["parse_failures"], stats["unresolved"])
        out = []
        for it in items:
            ordered = [pieces[it.i].get(k, "") for k in range(counts[it.i])]
            out.append(TranslationOut(i=it.i, text=" ".join(p for p in ordered if p).strip(),
                                      engine=self.name, warnings=warn[it.i]))
        return out
