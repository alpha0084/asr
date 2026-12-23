# ASR_V2_ARCHITECTURE

The implemented V2 design (code-complete, pending GPU validation). All under `backend/engines/*` + `backend/pipeline/runner_v2.py`, dormant behind `ASR_PIPELINE_VERSION`/`ASR_V2_ENABLED`. V1 untouched.

## Flow
```mermaid
flowchart TD
  A[recording URL] --> B[ingest.resolve_input]
  B --> C[preprocess: 16k mono, denoise OFF default]
  C --> D{VAD no-speech gate}
  D -->|silent| Z[no_speech result]
  D --> E[acoustic diarization — engines/speaker/diarization wraps pyannote community-1]
  E --> F[language profile — SpeechBrain LID, recording+speaker]
  F --> G[speaker-aware chunk — pipeline/speaker_chunker]
  G --> H[per-chunk segment LID]
  H --> I[ASR router — engines/asr/router]
  I --> J[engine via model_manager + gpu_slot]
  J --> K[quality_validator]
  K -->|retry_recommended| I
  K -->|ok/exhausted| L[native turn]
  L --> M[translation router — Qwen default, windowed]
  M --> N[call-level role resolver — one LLM call]
  N --> O[talk-stats + perf]
  O --> R[V1-compatible result + V2 fields]
```

**Fully self-hosted — no cloud/Gemini path.** Local failures are handled entirely by the
per-chunk fallback walk + quality validator (stage 8); a chunk with no usable transcript
returns empty text + warnings, never leaving the box.

## Components (file → role)
- `engines/asr/base.py` — `BaseASREngine`/`ASRResult`/`EngineCapabilities`/`TranscribeOptions`.
- `engines/asr/registry.py` — lazy load, fallback-on-failure, `evict`.
- `engines/asr/whisper_engine.py` — `whisper_turbo` (transcribe-only), `whisper_large_v3` (translate-capable).
- `engines/asr/indic_core.py` — `indic_core`/`indic_flex` (gated, pinned revision, `.nemo`-skipped).
- `engines/asr/router.py` — language→engine candidate policy (configurable).
- `engines/asr/quality_validator.py` — empty/repetition/length/**wrong-script**/LID-disagreement → retry verdict.
- `engines/language/*` — SpeechBrain LID + recording/speaker/segment profiling.
- `engines/speaker/diarization.py` — pyannote adapter + overlap detection.
- `engines/speaker/role_resolver.py` — call-level Agent/Customer/IVR/UNKNOWN (one LLM call).
- `engines/translation/*` — abstraction + Qwen default (windowed) + IndicTrans2/Whisper-translate stubs + router.
- `infrastructure/{gpu_scheduler,model_manager,perf}.py` — serialized VRAM-gated GPU slot, bounded residency, per-stage metrics.
- `pipeline/runner_v2.py` — the orchestrator; `pipeline/shadow.py` — compare-only runner. (No Gemini module — V2 is self-hosted.)

## Result contract
V1-compatible keys (so API/webhook/admin need no change) + additive: `pipeline_version`, `language_profile`, `speakers`, `overlapping_speech`, per-turn `language/asr_engine/timestamp_source/quality_warnings/has_overlap`, `model_attempts`, `performance`. (No `gemini_decision` — removed with the cloud path.)
