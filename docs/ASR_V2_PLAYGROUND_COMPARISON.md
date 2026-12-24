# ASR_V2_PLAYGROUND_COMPARISON

Commit `4bec7dd`, Dec 2026. **Experiments A–E have NOT been run** — the nighttime idle window hasn't opened (box idle gate failed during production hours). This doc records the plan + the box-reported playground config; the results table is all NOT_STARTED and must be filled by the box run. **No WER/CER will be reported** (call_1 has an English reference only, no verified native Malayalam reference → qualitative vs playground output).

## Playground config (as reported by the box reading `D:\project\indic-asr-playground`; not re-inspected on the Mac)
| Aspect | Playground | V2 (`4bec7dd`) |
|---|---|---|
| Core revision | `e083ab7d…` | same |
| Precision | bfloat16 (auto) | library default (confirm on box) |
| Denoise / normalize | off / off | off / off (default) |
| Resample | torchaudio | ffmpeg |
| Segmentation | Silero VAD, ≤28s, merge gaps ≤0.8s, **cut at quietest point** | speaker-turn chunks, ≤25s, merge ≤0.4s, **fixed 25s cut (may be mid-word)** |
| Diarization | off by default (pyannote optional) | always pyannote |
| Language | auto via **Core's own** detector; unclear chunks → call's main language | auto via **SpeechBrain**; out-of-profile rejected to context |
| Core call | `transcribe_long`, native | same |
| **Translation** | **IndicTrans2 1B (5 beams, ≤40-word pieces, no prompt)** | **Qwen 2.5 7B (JSON prompt)** |
| Postprocessing | join segments only | quality-validate + large_v3 retry |

**CRITICAL:** the playground's accurate *English* came from **IndicTrans2**, a separate translator — **not** from Indic Core (Core emits native only). So experiment E's English is **not a like-for-like translator comparison** with the playground; the ASR (native) comparison is the clean one, and translation differences (Qwen vs IndicTrans2) must be attributed separately. The `--ref-ceiling` run contextualizes Qwen.

**Prime degradation suspects (what A→E is designed to isolate):** (1) speaker-turn 25s fixed-cut chunks vs playground VAD 28s cut-at-quietest; (2) SpeechBrain LID vs Core's own; (3) Qwen vs IndicTrans2 translation.

## Known-good recording
**call_1, 409s**, English ref only. Playground ran Core on it 3× successfully (32 segments, fastest 39.5s, peak ~2.5 GB). Confirm the saved playground output + its checksum on the box.

## Results — NOT_STARTED (to fill from the box run; save per experiment: audio sha256, model revision, effective config, chunk boundaries, native + English transcript, language decisions, model_attempts, quality warnings, latency, peak VRAM)
| Metric | A: Playground | B: Core adapter | C: +Chunking | D: +Auto LID | E: Full V2 |
|---|---|---|---|---|---|
| Completion status | NOT_STARTED | NOT_STARTED | NOT_STARTED | NOT_STARTED | NOT_STARTED |
| Native transcription | | | | | |
| English translation | | | | | |
| Missing words | | | | | |
| Hallucinations | | | | | |
| Language detection | | | | | |
| Speaker attribution | | | | | |
| WER | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| CER | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| Processing time | | | | | |
| Peak VRAM | | | | | |

**First degrading stage:** NOT_VERIFIED. **Does full V2 reproduce the playground result:** NOT_VERIFIED.
