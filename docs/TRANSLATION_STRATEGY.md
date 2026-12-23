# TRANSLATION_STRATEGY

- **Independent of ASR.** Native transcript is canonical; English is a separate representation and never overwrites native text (spec §21).
- **Phase-2 default = Option B (Qwen).** `engines/translation/ollama_translator.py` via a **dedicated V2 Ollama** (never production's). Hardened: text windowed (≤60 words), char-budget batches (`CHAR_BUDGET=3000` against the 8192 ctx), `num_predict=2500` output cap, request timeout; a capped/timed-out/missing-window batch is a recorded failure (never a silent fake).
- **Router (`engines/translation/router.py`):** English → passthrough (no model call); Indic/unknown → Qwen. Overridable.
- **Benchmark candidates (Phase 5, not default):** IndicTrans2 (`indictrans2.py`) in an **isolated tf-4.38.2 sidecar** (hard conflict with Core's tf5) — needs `IndicProcessor` + FLORES codes, no LID; Whisper-large-v3 direct speech-translate (`whisper_translate.py`) — audio-level, doesn't word-align with native. Final engine chosen by results, not assumption.
- **Decision to isolate ASR first:** swap only the ASR engine (translation held constant = Qwen) so the Experiment-B English delta reflects ASR, then benchmark translators separately (Experiment E).
- **Known IndicTrans2 caveat to measure:** mangles the honorific "sir"→"ZAR"/"czar" and can corrupt numbers.
