# ASR_V2_PROGRESS

Living development log (spec §42). Branch `feat/asr-v2` off `development`. No production changes; V1 stays default behind the version flag.

## Decisions locked
- **Translation = Option B**: keep Ollama Qwen as default; introduce a translation abstraction so IndicTrans2 / Whisper-direct can be benchmarked later (Phase 5). Don't change ASR and translation at once.
- **ASR = language-aware multi-model**: Indic-Transcribe Core primary for supported Indic langs, Whisper (turbo for English, large-v3 for Arabic/unknown/fallback). Independent SpeechBrain LID decides routing.
- **Isolation**: V2 engines run in a **separate container** (`deploy/Dockerfile.v2` + `docker-compose.v2.yml`), never the live V1 image. IndicTrans2 gets its own tf-4.38.2 sidecar.
- **Benchmarking**: reuse+extend the finetune eval (chrF/BLEU) with WER/CER via the V2 registry (`benchmarks/asr_bench.py`).
- **Gemini**: FINAL DECISION — V2 is fully self-hosted, Gemini REMOVED from V2 entirely (module deleted, no cloud path, no V2 Gemini config/env). V1's own Gemini is untouched.
- **Denoise**: OFF by default in V2 (`ASR_V2_AUDIO_CLEANUP=false`); V1 unchanged; benchmark raw vs denoised.
- **Safety**: no silent cuda→CPU fallback (registry marks engine unavailable); turbo refuses translate; HF token from env only, never source/log/commit.

## Completed (Phase 2 so far)
- ASR engine contract + registry: `backend/engines/asr/{base,registry}.py`.
- Adapters: `whisper_engine.py` (whisper_turbo, whisper_large_v3), `indic_core.py` (indic_core, indic_flex).
- Language-aware router: `asr/router.py`.
- Independent LID: `engines/language/{base,speechbrain_lid,language_profile}.py`.
- Speaker-aware chunker: `pipeline/speaker_chunker.py`.
- Translation abstraction: `engines/translation/{base,ollama_translator,router}.py` + stubs `indictrans2.py`, `whisper_translate.py`.
- Config flags: `ASR_PIPELINE_VERSION`, `ASR_V2_ENABLED`, `ASR_SHADOW_MODE`, `ASR_V2_AUDIO_CLEANUP`. (The two V2 Gemini vars were removed when Gemini was dropped from V2.)
- Isolated packaging: `requirements-v2.txt`, `requirements-indictrans2.txt`, `deploy/Dockerfile.v2`, `deploy/Dockerfile.indictrans2`, `deploy/docker-compose.v2.yml`.
- Benchmark harness: `benchmarks/asr_bench.py` (Experiment B).

## Validation audit (4bec7dd) — VERIFIED-ONLY status
- VERIFIED (Mac, code + CPU tests): baseline `4bec7dd`; V1 untouched (0 diff on jobs/runner/public/db/server/prod-compose); V2 dormant (no jobs.py hook); 47/47 CPU tests pass; Gemini absent from V2 graph (comment only); engine-registry blocker fixed; P0/P1 code markers all present; P2 NOT implemented (ingest.py 0-diff, no activation hook, no lock file, diar revision unpinned).
- NOT_STARTED / NOT_VERIFIED (needs the box, nighttime): real-model smoke, experiments A–E, playground reproduction, Indic-Core-selected-at-runtime, LID accuracy, production-safety-during-test metrics, dataset counts on the box, container-commit match. All accuracy = NOT_MEASURED.
- Full audit: docs/ASR_V2_VALIDATION_AUDIT.md, ASR_V2_COMPLETION_MATRIX.md, ASR_V2_PLAYGROUND_COMPARISON.md, ASR_V2_RUNTIME_VALIDATION.md.

## P0+P1 remediation DONE (b491de3) — approved post-audit
GPU admission fail-closed + diar/LID/translation/roles gated; dedicated-ollama code guard; wrong-script validator; configurable ASR attempt budget; sustained-evidence language decision; graceful diarization/LID failure (no invented roles); V1-compatible roles contract (+ rich `speaker_roles`); denoise flag fixed; shared Malayalam-safe benchmark metrics + provenance + clean/flagged cohorts; mocked end-to-end tests (14 cases). 5 unit/integration suites green. V1 untouched; V2 dormant. P2 (ingest SSRF/timeout, overlap talk-stats, lock file, pinned diar revision, shadow integration, rollback drill) remain rollout blockers. NEXT = nighttime GPU smoke (2-3 calls) → approval gate → Experiment B. Also pending: playground-vs-V2 controlled comparison (A-E) to confirm V2 doesn't degrade the known-good Indic-Core playground output.

## Phases 3-8 authored (code-complete, pending GPU validation — benchmark run deferred by user)
- **Phase 3/4/5** wired into `pipeline/runner_v2.py` (the V2 orchestrator): diarize-first → SpeechBrain LID profile → speaker-aware chunk → per-chunk route → quality-gated ASR (1 retry) → translation router → call-level roles → V1-compatible result + additive V2 fields.
- **Phase 6:** `infrastructure/gpu_scheduler.py` (serialized VRAM-gated slot), `model_manager.py` (bounded ASR residency, LRU evict), `perf.py` (real per-stage ms + peak VRAM + RTF); `engines/asr/quality_validator.py` (8 unit tests, auto-catches wrong-script).
- **Phase 7:** REMOVED — V2 is fully self-hosted. `pipeline/gemini_fallback.py` deleted; the runner_v2 escalation hook, `tenant_allows_cloud` param, `gemini_decision` field, and the two V2 Gemini config/env/compose entries are all gone. No V2 path reaches any paid API. (V1 Gemini untouched.)
- **Phase 8:** `pipeline/shadow.py` (compare-only, never touches live jobs/webhooks), `benchmarks/pipeline_bench.py` (V1-vs-V2 end-to-end), docs ASR_V2_ARCHITECTURE / DIARIZATION_STRATEGY / TRANSLATION_STRATEGY / GPU_MANAGEMENT / PRODUCTION_ROLLOUT / ROLLBACK_GUIDE / KNOWN_LIMITATIONS / MODEL_LICENSES / BENCHMARK_RESULTS(template).
- Unit tests green: router, chunker, quality_validator. Nothing GPU-run end-to-end yet — that is the remaining validation (Phase-8 dev run → benchmark → shadow).

## Pending (needs the box + approvals)
- **Hardware report** (read-only diagnostics prompt issued) to confirm prod GPU/CUDA/VRAM and set the Dockerfile base tag + residency.
- **Model-download approval** (gated): build `app-v2`, validate gated access with the fresh HF_TOKEN, pull Core/Flex/SpeechBrain/pyannote weights, pin verified revisions.
- **Verify Core/Flex under transformers 5.x on the box**; capture exact pins into `requirements-v2.txt`.
- **Run Experiment B** (Core vs whisper_turbo vs whisper_large_v3) on the 56-call labeled set → first real like-for-like ASR number.
- ModelManager/GPU scheduler (Phase 6), quality validator + retry (Phase 6), role resolver (Phase 5), V2 runner wiring behind the flag + shadow mode (Phase 8), real-model integration tests.

## Blockers / open items
- Core/Flex tf5 runtime status unverified (gated) — first box load decides.
- SpeechBrain telephony/8 kHz LID accuracy unverified — eval before it drives routing.
- (Gemini endpoint smoke test is no longer a V2 concern — V2 has no Gemini path; it remains only a V1 matter.)
- HF token: BOTH tokens shared so far were exposed in chat. Phase-2 blocked on a THIRD,
  never-shared token placed by the user directly in the box `.env` (all 4 gated licenses
  accepted). Rotate it after validation too.

## Pinned model revisions (validated on the box, 2026-12-23)
- indic_core  `e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537` (repo 9.78 GB; ~5 GB is the .nemo copy we skip)
- indic_flex  `ecba9bac9013c0340fe814b336897ee51ed80be9` (9.78 GB, same .nemo skip)
- pyannote community-1 `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee` (0.03 GB) — pin when the V2 diarization adapter is built (Phase 4); V1 diarize.py untouched
- ai4bharat/indictrans2-indic-en-1B `ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a` (8.19 GB) — Phase 5 sidecar, access validated, NOT downloaded
Engines now pin these by default (override `{NAME}_REVISION`) and skip `*.nemo` (override `{NAME}_DOWNLOAD_NEMO=1`). Core already cached on the box at the pinned revision → reused.

## Box findings (2026-12-23, hardware + pre-build review — nothing built/downloaded yet)
- **Hardware:** RTX 5090, 32,607 MiB VRAM (~16 GB free with V1+ollama loaded), driver
  610.88 / CUDA 13.3, Ryzen 9 9950X3D 16c / 61.6 GB RAM (10.4 free), C: 528 GB / D: 654 GB
  free, Docker 29.9.2 with working GPU passthrough. Ollama qwen2.5:7b holds 5.6 GB on GPU.
- **Base image corrected → `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`** (pyannote 4
  won't install on torch 2.7.1; box V1 already runs 2.8.0). Dockerfile.v2 updated.
- **SpeechBrain 1.1.2 resolves with transformers 5.23.0** — NO separate env needed for LID
  (supersedes the earlier `<5.0` concern in MODEL_COMPATIBILITY §4).
- **Dataset integrity (CORRECTED):** 52 of 56 calls DO have native Malayalam references
  (inside each call's turns — initially missed). Native WER/CER IS computable for those 52;
  references are imperfect (CER spread 9-112% → some incomplete/mismatched). A separate
  dataset copy with `ref_native` lives at `D:\project\asr-v2-data` (47 clean / 5 flagged);
  original unchanged. Audio resolves with ft-data mounted at /data (464 min total).

## Production incidents during V2 setup (2026-12-23) — both mitigated, V1 never restarted
- **~4 min tunnel outage:** V2 weight downloads saturated the uplink shared with cloudflared,
  dropping `asr.cnits.co` connections (recovered 41s after stop). Mitigation: throttle +
  off-peak downloads, stop on first tunnel error. (A pyannote-pin requirements change also
  forces a full uncached rebuild that re-downloads everything → the box now adds new code to
  the existing image offline instead.)
- **~1 min Ollama stall:** a V2 translation request hit PRODUCTION's Ollama; the V2 ctx
  (8192) differed from prod's (16384), forcing a model reload, and with no output cap the
  generation ran long. Mitigation: dedicated `ollama-v2` container + `num_predict=2500` cap +
  request timeout. Confirmed fixed — V2 translations now run on ollama-v2 with no prod impact.
- Off-peak window: prod Ollama busy ~05:00-14:00 UTC, near-idle after 15:00 UTC.
- **Contamination:** the 56 calls were used in earlier *eval/model-selection* (translate_eval)
  → treat as a DEV set, not held-out test. The Nov-20 LoRA (`model-v1`) trained on 100 clips
  from 7 OTHER calls — no text overlap with these 56. Core/Whisper are zero-shot here.
- **Early Core check (throwaway container, cached weights e083ab7):** 2×~28 s clips → Malayalam
  script on GPU, ~3 s each, 14-15 s load, ~2.5 GB peak VRAM. (Not app-v2; indicative only.)
- **Packaging fixes applied:** requirements-v2.txt / requirements-indictrans2.txt committed
  (were missing from the pushed tree); Dockerfile.v2 no longer COPYs finetune/ (dataset
  mounted at runtime); compose.v2 isolated to project `asr-v2`, mounts ft-data→/data, joins
  the external ollama network.
- **Harness bugs fixed (this commit):** (1) auto-mode dead-instance — engines now load once,
  run all modes, then unload+`registry.evict`; (2) translation ctx overflow — Qwen translator
  windows text (≤60 words) + char-budgeted batches; (3) VRAM now read via nvidia-smi delta
  (captures CTranslate2); (4) Core auto-LID passed a path to identify_long — now passes audio.
