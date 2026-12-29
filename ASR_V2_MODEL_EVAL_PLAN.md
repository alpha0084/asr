# V2 Speech→English — Model Evaluation Benchmark Plan (PREP ONLY)

Goal: choose the most accurate + efficient **fully-local** speech-to-English pipeline from **measured**
results. Prep only — **no large-model downloads onto Box, no GPU workloads without approval.** No Gemini,
no paid APIs, no new production architecture, no Rhymecall change. Reuse existing engines + the existing
benchmark harness.

## Candidates
| | Native ASR | →English | Notes |
|---|---|---|---|
| **A** (current) | IndicTranscribe Core | Qwen 2.5 7B (text MT, `ollama_translator`) | today's baseline |
| **B** | IndicTranscribe Core | **IndicTrans2 Indic→En** (dedicated MT) | swap only the MT stage |
| **C** | — | **Whisper large-v3 `task="translate"`** (direct speech→English) | one model, no separate MT |

- **A vs B** isolate **translation-model quality**: run B on the **identical native transcripts** A produced
  (same Core output in → different MT), so only the MT model differs.
- **End-to-end A/B/C** use the **identical audio + identical speaker-aware chunks** (A/B share Core chunks;
  C consumes the same chunk audio with Whisper translate).

## Evaluation dimensions (per candidate, vs verified references)
Accuracy: English transcription (English-only speech), ML→En semantic accuracy, ML-En code-switching;
preservation of numbers/amounts/dates/names; hallucinations + omitted speech; translation completeness;
speaker-attribution compatibility (roles still map). Efficiency: processing time, real-time factor, GPU
peak memory, sustained throughput. Metrics: chrF++/BLEU/COMET vs references + the B-fix quality signals
(unchanged/mixed-script/numeric) as regression tripwires — **references, not script heuristics, decide
accuracy.**

## Dataset (reuse Box's 120-recording set + references)
100 length-matched, 10 long, 10 multilingual/fallback; the **English-heavy + code-switched + Arabic-labelled
slices from the audit** added so the regression is actually exercised (prior benchmark was 54/56 Malayalam
→ missed E1-E3). Human-verified English references for the accuracy dimensions. Copies only; checksummed.

## Harness (Mac builds; CPU-only prep now)
- Reuse `engines/translation/router` + `ollama_translator` (A), add an `indictrans2` translation engine
  behind the SAME `TranslationEngine` interface (B) and a Whisper-`translate` path via the existing
  `FasterWhisperEngine` (C). **A/B/C selectable by config/flag, default = A; no production default change.**
- A/B isolation harness: feed stored native transcripts → MT only → score. End-to-end harness: audio →
  chunks → each candidate → score. Three repeats/config; warm vs cold separated; **no GPU run until the
  approved isolated window** (same safeguards as the perf benchmark: isolated DB/Ollama/network, ≥9 GB
  free, stop on a production call).

## Model availability / licensing / deployment (to confirm before any download — desk check first)
| Model | License | Local deploy | GPU fit (RTX 5090 32 GB) |
|---|---|---|---|
| IndicTrans2 Indic→En | open (verify exact variant + terms) | HF snapshot; distilled vs full size TBD | confirm VRAM alongside resident Core/Whisper + the 2000 MB reserve |
| Whisper large-v3 | MIT (already in the stack) | already present | already profiled |
- Deliverable before download: a desk check of IndicTrans2 variant/size/license/tokenizer + transformers
  version compatibility (note the historical IndicTrans2 tf4.x vs Core tf5 conflict — must be resolved in
  an isolated env, not by changing production).

## Acceptance (Box, in the approved GPU window)
Pick the candidate that maximizes verified English accuracy (esp. English + code-switched calls where V2
regressed) **without** worsening Malayalam, within the GPU memory + throughput envelope, fully local. The
B translation-correctness fix + A's English-output fix land regardless; this benchmark decides whether the
**translation model** (A→B) or the **direct translate path** (C) replaces the current MT.

## Status
PREP ONLY. No downloads, no GPU, no production/Rhymecall changes. Engine scaffolding + harness are the next
implementable step on approval; execution waits for the GPU window.
