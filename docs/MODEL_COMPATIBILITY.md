# MODEL_COMPATIBILITY

**Status:** Phase 0 research, December 2026. Sourced from each model's HF card / GitHub. Items not confirmable from a primary source are marked **unverified**. No APIs or licenses were invented. License verification for commercial use is a Phase-2 gate ([MODEL_LICENSES.md] to be produced before any production activation).

---

## 0. The load-bearing constraint: the transformers split

Two required V2 pieces pull transformers in **opposite directions** and **cannot share one Python process**:

| Needs transformers **4.x** | Needs transformers **5.x-ish / trust_remote_code** |
|---|---|
| **IndicTrans2** (confirmed: breaks on ≥4.51 & 5.x; 4.38.2 documented-working) | **Indic-Transcribe Core / Flex** (gated; 5.x status **unverified, must test**) |

Everything else is transformers-independent at runtime and safe alongside either: **faster-whisper** (CTranslate2, never imports transformers), **pyannote community-1** (transformers optional, unused for diarization). **SpeechBrain LID** conflicts only at *install* (1.1.0 pins `<5.0`); its ECAPA model doesn't import transformers at runtime.

**Design consequence:** translation (IndicTrans2) must run in a **separate process/env/container** from Indic ASR, OR translation stays on the LLM. This is the single biggest architectural decision in V2 (see ASR_V2_IMPLEMENTATION_PLAN §Translation).

```mermaid
flowchart LR
    subgraph P1[Process A — transformers 5.x / remote code]
      C[Indic-Transcribe Core/Flex]
    end
    subgraph P2[Process B — transformers 4.38.2]
      IT[IndicTrans2 + IndicTransToolkit]
    end
    subgraph P0[transformers-independent — any env]
      FW[faster-whisper]
      PY[pyannote community-1]
      SB[SpeechBrain LID*]
    end
    C -. native text .-> IT
    SB -. install-time &lt;5.0 only .-> P0
```

---

## 1. Summary table

| Model | License | Commercial | Gated | transformers | Timestamps | Own LID | Verdict for V2 |
|---|---|---|---|---|---|---|---|
| bodhan-ai/indic-transcribe-core | Indic Open Model License v1.0 | Yes (<500M MAU / <$250M rev) | **Yes** | **unverified** (trust_remote_code) | **No** | Yes (uneven on Hindi-belt) | Primary Indic ASR candidate — **5.x compat MUST be tested** |
| bodhan-ai/indic-transcribe-flex | Indic Open Model License v1.0 | Yes (same) | **Yes** | **unverified** | **No** | Yes + `mode` (native/mixed/romanized) + `return_lid` | Code-switching candidate; the only one with mixed-script modes |
| pyannote/speaker-diarization-community-1 | CC-BY-4.0 | Yes | **Yes** | optional-only, unused | **Yes** (+ exclusive output) | n/a | **Already in production**; keep |
| speechbrain/lang-id-voxlingua107-ecapa | Apache-2.0 | Yes | No | install `<5.0` on 1.1.0; runtime none | No (utterance-level) | — (it *is* LID) | LID engine; covers ml/hi/ta/te/ar ✅ |
| ai4bharat/indictrans2-indic-en-1B | MIT | Yes | **Yes** | **4.x only** (4.38.2 OK) | n/a | **No** (needs explicit FLORES codes) | Indic→EN MT — **isolate at tf 4.x** |
| whisper-large-v3 (faster-whisper) | Apache-2.0 / MIT | Yes | No | **none at runtime** | Yes (word) | Yes | English/Arabic/fallback + the only translate-capable Whisper |
| whisper-large-v3-turbo (faster-whisper) | MIT / MIT | Yes | No | **none at runtime** | Yes (word) | Yes | English transcribe only — **cannot translate** |
| nvidia Sortformer diar_4spk-v1 (NeMo) | **CC-BY-NC-4.0** | **NO** | No | NeMo needs transformers (pin unverified) | Yes | n/a | **BLOCKED — non-commercial** |

---

## 2. Per-model notes (key facts only; full sourcing in the Phase-0 research record)

### Indic-Transcribe Core — `bodhan-ai/indic-transcribe-core`
Built on `nvidia/canary-1b-v2` (~1.2B). 25 languages incl. ml/hi/ta/te/kn. **Gated (401)** — needs license acceptance + HF token. API: `snapshot_download` then `from indic_transcribe import IndicTranscribe; asr = IndicTranscribe.from_pretrained(dir); asr(wav, lang=...)`; `long_form.py` chunks at pauses/30 s; **transcribe_long/identify_long live in `long_form.py`** (confirmed by our own finetune integration). **No timestamps.** Optional auto-LID (`lang="auto"`), card warns it's uneven for Hindi-belt. 16 kHz mono, single-speaker, ~45 s/pass. License v1.0 allows commercial under thresholds; hosted-service resale may need written sign-off — **verify before production**.

### Indic-Transcribe Flex — `bodhan-ai/indic-transcribe-flex`
Same base/license/gating. 27 languages (adds Haryanvi, Chhattisgarhi). **Differentiator: `mode` = native / mixed (Latin English+numerals, ITN) / romanized**, plus `return_lid=True` and `asr.identify()`. This is where mixed-script code-switching output lives — **not** in Core (confirmed earlier: Core's `mode` flag is a no-op). No timestamps.

### pyannote community-1
CC-BY-4.0, gated (accept conditions + HF token). pyannote.audio **4.x**, `torch>=2.8`. Supersedes 3.1 with better speaker counting and a new **`exclusive_speaker_diarization`** output (easier ASR reconciliation). transformers only an optional `separation` extra, unused for diarization → safe with tf 5.x. **Already the production model.** Distinct from paid `precision-2` (pyannoteAI API key).

### SpeechBrain VoxLingua107 ECAPA — `speechbrain/lang-id-voxlingua107-ecapa`
Apache-2.0, **ungated**. `EncoderClassifier.from_hparams(...).classify_batch(signal)`, import `speechbrain.inference.*` (1.x). **Covers Malayalam, Hindi, Tamil, Telugu, Arabic** (all confirmed in the 107-lang list). Utterance-level (no timestamps). Install-time only: speechbrain 1.1.0 pins `transformers>=4.45,<5.0` — resolvable (isolate or use a develop/newer build; runtime doesn't need transformers). ~6.7% error on VoxLingua107 dev — telephony/8 kHz performance **unverified, must eval**.

### IndicTrans2 — `ai4bharat/indictrans2-indic-en-1B` + `VarunGumma/IndicTransToolkit`
**MIT**, gated (accept + token). `AutoModelForSeq2SeqLM`/`AutoTokenizer` with `trust_remote_code=True` + **`IndicProcessor(inference=True)`** pre/post. FLORES-200 codes (`hin_Deva`, `eng_Latn` confirmed; `mal_Mlym`/`tam_Taml`/`tel_Telu` format-confirmed). **No LID — must be given src_lang.** **transformers 4.x only — CONFIRMED** via IndicTransToolkit issue #29 (recommends 4.38.2), PR #31 (v5 fix unreleased), and transformers PR #51695 (adding native support because remote code "breaks on recent releases"). *Our own finetune work independently hit these exact breaks and pinned 4.46.3.* Known real-world failure: mangles the honorific "sir"→"ZAR"/"czar" and corrupts numbers — a translation-quality caveat, not just a dependency one.

### faster-whisper large-v3 / large-v3-turbo
Ungated, MIT/Apache. CTranslate2; **transformers not a runtime dep** → safe with anything. Watch `ctranslate2<5, tokenizers<1, onnxruntime<2`. **large-v3 supports `task="translate"` (X→English); turbo does NOT** (fine-tuned transcription-only, 4 decoder layers; returns source language for translate — confirmed by OpenAI discussion #2363 and faster-whisper issue #1237). Word timestamps via `word_timestamps=True`.

### NVIDIA Sortformer / NeMo
`nvidia/diar_sortformer_4spk-v1` is **CC-BY-NC-4.0 → non-commercial → BLOCKED** for this product. Heavy NeMo toolkit; NeMo depends on transformers (pin unverified). Max 4 speakers. Not a V2 candidate unless a commercially-licensed NeMo diarizer is identified.

---

## 3. Gated repos needing an accepted-license HF token
Both bodhan-ai models, pyannote community-1, and IndicTrans2. Production needs a single HF token whose account has accepted all four. **The token used during finetune work was exposed in chat and must be rotated** before reuse.

## 4. Open items to verify before Phase 2 build
1. **Core/Flex transformers-5.x runtime status** — test with an accepted-license token on the box; capture exact `requirements.txt` pins (currently 401-gated).
2. **SpeechBrain on telephony 8 kHz** — eval LID accuracy on real calls, not just VoxLingua107 dev.
3. **Core/Flex commercial terms** for a hosted service — confirm no written sign-off needed at our scale.
4. **Gemini endpoint validity** — live smoke test of `v1beta/interactions` / `gemini-3.1-flash-lite`.
5. **IndicTrans2 isolation mechanism** — decide process-vs-container (see implementation plan).
