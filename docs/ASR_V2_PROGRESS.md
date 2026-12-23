# ASR_V2_PROGRESS

Living development log (spec §42). Branch `feat/asr-v2` off `development`. No production changes; V1 stays default behind the version flag.

## Decisions locked
- **Translation = Option B**: keep Ollama Qwen as default; introduce a translation abstraction so IndicTrans2 / Whisper-direct can be benchmarked later (Phase 5). Don't change ASR and translation at once.
- **ASR = language-aware multi-model**: Indic-Transcribe Core primary for supported Indic langs, Whisper (turbo for English, large-v3 for Arabic/unknown/fallback). Independent SpeechBrain LID decides routing.
- **Isolation**: V2 engines run in a **separate container** (`deploy/Dockerfile.v2` + `docker-compose.v2.yml`), never the live V1 image. IndicTrans2 gets its own tf-4.38.2 sidecar.
- **Benchmarking**: reuse+extend the finetune eval (chrF/BLEU) with WER/CER via the V2 registry (`benchmarks/asr_bench.py`).
- **Gemini**: keep V1 capacity-first live; V2 target is quality-fallback; **disabled during Phase-2 benchmarking**.
- **Denoise**: OFF by default in V2 (`ASR_V2_AUDIO_CLEANUP=false`); V1 unchanged; benchmark raw vs denoised.
- **Safety**: no silent cuda→CPU fallback (registry marks engine unavailable); turbo refuses translate; HF token from env only, never source/log/commit.

## Completed (Phase 2 so far)
- ASR engine contract + registry: `backend/engines/asr/{base,registry}.py`.
- Adapters: `whisper_engine.py` (whisper_turbo, whisper_large_v3), `indic_core.py` (indic_core, indic_flex).
- Language-aware router: `asr/router.py`.
- Independent LID: `engines/language/{base,speechbrain_lid,language_profile}.py`.
- Speaker-aware chunker: `pipeline/speaker_chunker.py`.
- Translation abstraction: `engines/translation/{base,ollama_translator,router}.py` + stubs `indictrans2.py`, `whisper_translate.py`.
- Config flags: `ASR_PIPELINE_VERSION`, `ASR_V2_ENABLED`, `ASR_SHADOW_MODE`, `ASR_V2_AUDIO_CLEANUP`, `GEMINI_ROUTING_MODE`, `GEMINI_REQUIRE_CLOUD_PERMISSION`.
- Isolated packaging: `requirements-v2.txt`, `requirements-indictrans2.txt`, `deploy/Dockerfile.v2`, `deploy/Dockerfile.indictrans2`, `deploy/docker-compose.v2.yml`.
- Benchmark harness: `benchmarks/asr_bench.py` (Experiment B).

## Pending (needs the box + approvals)
- **Hardware report** (read-only diagnostics prompt issued) to confirm prod GPU/CUDA/VRAM and set the Dockerfile base tag + residency.
- **Model-download approval** (gated): build `app-v2`, validate gated access with the fresh HF_TOKEN, pull Core/Flex/SpeechBrain/pyannote weights, pin verified revisions.
- **Verify Core/Flex under transformers 5.x on the box**; capture exact pins into `requirements-v2.txt`.
- **Run Experiment B** (Core vs whisper_turbo vs whisper_large_v3) on the 56-call labeled set → first real like-for-like ASR number.
- ModelManager/GPU scheduler (Phase 6), quality validator + retry (Phase 6), role resolver (Phase 5), V2 runner wiring behind the flag + shadow mode (Phase 8), real-model integration tests.

## Blockers / open items
- Core/Flex tf5 runtime status unverified (gated) — first box load decides.
- SpeechBrain telephony/8 kHz LID accuracy unverified — eval before it drives routing.
- Gemini endpoint shape (`v1beta/interactions`) needs a live smoke test.
- Fresh HF_TOKEN provided (box env); **rotate after Phase-2 validation** (exposed in chat).
