# ASR V2 — A–E Candidate Benchmark (Playground Accuracy Restoration)

**Audience:** Box operator (GPU host). **Status:** prepared on `fix/asr-v2-correctness`, **NOT executed** —
this is a GPU workload and runs only on the Box, inside the isolated V2 container, after approval.

The RCA (`PLAYGROUND_VS_V2_RCA.md`) showed the playground reconstructed Indian-accented English and segmented
phone audio differently from deployed V2. To decide whether any of that should become the default, we run the
**same recordings** through the pipeline under five selectable configurations and compare accuracy on real
audio. **Nothing here changes the deployed default** — the runner reads these flags, and the defaults resolve
to today's behaviour (arm A).

## The five arms

| arm | chunking | LID backend | translator | what it isolates |
|---|---|---|---|---|
| **A** | `speaker_v2` | `speechbrain` | `qwen` | **baseline = current deployed default** |
| **B** | `speaker_v2` | `core` | `qwen` | Core-native LID only |
| **C** | `playground` | `speechbrain` | `qwen` | playground chunking only |
| **D** | `playground` | `core` | `qwen` | chunking + Core LID |
| **E** | `playground` | `core` | `indictrans2` | chunking + Core LID + IndicTrans2 |

Each dimension is an independent flag (`V2_CHUNK_MODE`, `V2_LID_BACKEND`, `V2_TRANSLATOR`); `V2_CANDIDATE=A..E`
selects a named arm. `config.candidate_config()` resolves the effective triple and it is recorded in every
result (`v2_config`) plus per-chunk routing diagnostics (`language_decisions`).

## How to run (on the Box, in the V2 container)

```bash
# full dataset, all arms, with translation scored against ref_en
python -m benchmarks.candidate_bench --data /data/dataset.json --translate

# a subset of arms or ids
python -m benchmarks.candidate_bench --data /data/dataset.json --translate --arms A,C,D
python -m benchmarks.candidate_bench --data /data/dataset.json --translate --ids call_03,call_54
```

Dataset format is the existing `pipeline_bench` schema: `[{id, audio, ref_en?, ref_native?, ref_native_flagged?}]`.
Scoring reuses `pipeline_bench.run_v2` verbatim — translation **chrF/BLEU** vs `ref_en`, Malayalam-safe native
**WER/CER** vs `ref_native` (clean vs flagged cohorts kept separate), plus per-call provenance
(`audio_sha256`, `engines_used`, effective preprocessing). Output: `benchmarks/out/candidate_bench.{json,md}`.

### Arm E prerequisite — IndicTrans2 sidecar
IndicTrans2 needs transformers 4.x and **cannot** share the Core process (transformers 5). It runs in its own
tf-4.x sidecar; the in-pipeline adapter is a thin HTTP client. Before arm E:

```bash
export INDICTRANS2_SIDECAR_URL=http://indictrans2:8081    # the tf-4.x sidecar
# optional: INDICTRANS2_SIDECAR_TIMEOUT=120
```

Weights are **local** (already accepted/downloaded for the sidecar) — the benchmark downloads nothing. If
`INDICTRANS2_SIDECAR_URL` is unset, **arm E is skipped and logged** — it is never silently run as Qwen.

The sidecar must expose `POST /translate` accepting
`{"tgt_lang":"eng_Latn","items":[{"i":0,"text":"...","src_lang":"mal_Mlym"}]}` and returning
`{"items":[{"i":0,"text":"..."}]}` (index-aligned). FLORES codes are produced by the adapter.

## Reading the result — the bar for changing the default

The `.md` table puts arm A first. **Do not promote an arm on one metric.** An arm replaces the default only if it
beats A on **both** translation chrF **and** native clean-cohort WER, **with no failure regression**, on real audio.

Specific cautions carried from the RCA:
- **Core LID (B/D) is not universally better.** It recovered Indian-accented English the SpeechBrain backend
  missed, but its published detection is **weak for Hindi/Urdu**. Inspect per-chunk `language_decisions` on
  Hindi/Telugu calls before trusting B/D there.
- **Playground chunking (C/D/E)** changes segment boundaries; confirm it does not fragment turns or inflate
  Core-input failures (watch `failures` and `quality_warnings`).
- **IndicTrans2 (E)** has documented quirks (honorific "sir"→"ZAR", number corruption) — read the English, don't
  trust chrF alone.
- The current ~60.3 score is **not** a sufficiency bar; it is the number to beat.

## Extra controlled comparisons (prepared for Box, default-off)

- **English routing (M5):** the playground kept English chunks on Core; the candidate routes them to
  Whisper. Set `V2_ENGLISH_ON_CORE=1` to reproduce the playground choice and compare Core-English vs
  Whisper-English on identical segments. Default off ⇒ routing unchanged. Pair with any arm.
- **Translation-only (M8/§7):** translate a prior arm's saved native transcripts without re-running ASR,
  so Qwen and IndicTrans2 run over identical native input and the GPU never holds both models at once:
  ```bash
  python -m benchmarks.translate_only --data arm_D_native.json --engine qwen
  python -m benchmarks.translate_only --data arm_D_native.json --engine indictrans2
  ```
  This isolates translation quality; it is NOT proof of integrated production readiness.
- **Chunk fragmentation (M4):** `python -m benchmarks.chunk_diag --data diar.json` prints a stage-by-stage
  chunk count + duration distribution for both chunk modes on a saved diarization. See
  `ASR_V2_CHUNK_FRAGMENTATION.md`.
- **Unresolved speech:** `pipeline_bench` now records `unresolved_speech_s` per call (how much speech an
  arm left untranslated) as a diagnostic.

## What is NOT included here
No reprocessing of production recordings, no webhook redelivery, no Gemini, no default change, no merge. The
benchmark restores `config.V2_CANDIDATE` to its prior value on exit so a run never leaves a non-default arm active.
