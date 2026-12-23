# ASR_V2_IMPLEMENTATION_AUDIT

**Branch:** `feat/asr-v2` @ `c2cda15` · **Baseline:** `origin/development` · **Method:** read-only full-file inspection by 5 parallel auditors, Dec 2026. Every claim carries `file:line`. **No benchmark artifacts exist on this machine** (`benchmarks/out/` is gitignored and lives on the GPU box) → every accuracy/latency/VRAM figure is **NOT_MEASURED** here; none fabricated.

## Repository state (§1)
- Working tree clean except untracked `finetune/` (belongs to a different branch; not part of V2).
- Diff vs `development`: **57 files, +3356/−0**, of which only **two are modified** — `.gitignore` and `backend/config.py` — both purely additive. **No V1 pipeline file changed** (`jobs.py`, `runner.py`, `public.py`, `db.py`, `server.py` byte-identical to development; verified by `git diff --name-status`).
- `config.py` change = one appended block (`config.py:144-161`): `ASR_PIPELINE_VERSION="v1"`, `ASR_V2_ENABLED=false`, `ASR_SHADOW_MODE=false`, `ASR_V2_AUDIO_CLEANUP=false`. Read only by V2 code; no V1 branch inspects them → **cannot affect V1 when V2 is off.** Gemini V1 vars untouched (`config.py:127,134,142`).

## Component implementation matrix (§2)
Status vocabulary per the audit spec. "NOT_MEASURED" appended where real-model behaviour can't be verified in-repo.

| Component | File | Status | Evidence / note |
|---|---|---|---|
| V2 config flags | `config.py:144-161` | **IMPLEMENTED** | safe OFF/`v1` defaults verified |
| ASR engine contract | `engines/asr/base.py` | **IMPLEMENTED** | `base.py:15-106` |
| ASR registry (lazy/evict/fallback-on-load-fail) | `engines/asr/registry.py` | **IMPLEMENTED** | `registry.py:38-92` |
| ASR router | `engines/asr/router.py` | **UNIT_TESTED** | `tests/test_router.py` (6) |
| Speaker chunker | `pipeline/speaker_chunker.py` | **UNIT_TESTED** | `tests/test_chunker.py` (8) |
| Quality validator | `engines/asr/quality_validator.py` | **UNIT_TESTED** | `tests/test_quality_validator.py` (8) |
| Whisper engine (turbo/large_v3) | `engines/asr/whisper_engine.py` | **INTEGRATED_NOT_TESTED / NOT_MEASURED** | real faster-whisper; smoke-passed on box per prior reports, not in-repo |
| Indic Core/Flex | `engines/asr/indic_core.py` | **INTEGRATED_NOT_TESTED / NOT_MEASURED** | real gated API; tf5 compat **UNVERIFIED** (`indic_core.py:117`); Flex effectively unrouted |
| SpeechBrain LID | `engines/language/speechbrain_lid.py` | **INTEGRATED_NOT_TESTED / NOT_MEASURED** | 8 kHz accuracy **UNVERIFIED** (`:8-10`) |
| Language profiling | `engines/language/language_profile.py` | **INTEGRATED_NOT_TESTED** | accept-rule + context fallback present, no unit test |
| Diarization adapter | `engines/speaker/diarization.py` | **INTEGRATED_NOT_TESTED** | wraps prod-proven V1 pyannote; adds overlap detect |
| Role resolver | `engines/speaker/role_resolver.py` | **INTEGRATED_NOT_TESTED** | one-shot Ollama, fail-safe UNKNOWN |
| Ollama Qwen translator | `engines/translation/ollama_translator.py` | **INTEGRATED_NOT_TESTED / NOT_MEASURED** | windowed + capped |
| Translation router | `engines/translation/router.py` | **IMPLEMENTED** | en passthrough; only Qwen wired (`:21`) |
| IndicTrans2 client | `engines/translation/indictrans2.py` | **STUB_ONLY** | `NotImplementedError` (`:43`), Phase 5 |
| Whisper speech-translate | `engines/translation/whisper_translate.py` | **STUB_ONLY** | `NotImplementedError` (`:27`) |
| Model manager (LRU residency) | `infrastructure/model_manager.py` | **INTEGRATED_NOT_TESTED** | real evict; `touch()` unused |
| GPU scheduler | `infrastructure/gpu_scheduler.py` | **INTEGRATED_NOT_TESTED** | ASR-only, in-process, falls open |
| Perf capture | `infrastructure/perf.py` | **INTEGRATED_NOT_TESTED** | real stopwatch + nvidia-smi |
| V2 orchestrator | `pipeline/runner_v2.py` | **INTEGRATED_NOT_TESTED / NOT_MEASURED** | not wired to jobs; only shadow/bench call it |
| Shadow runner | `pipeline/shadow.py` | **IMPLEMENTED_NOT_INTEGRATED** | zero callers |
| ASR benchmark | `benchmarks/asr_bench.py` | **IMPLEMENTED; NOT_MEASURED** | well-formed Experiment B |
| Pipeline benchmark | `benchmarks/pipeline_bench.py` | **IMPLEMENTED; NOT_MEASURED** | gaps: unnormalized WER, no cache/rev/checksum |

## Verified functionality (real, correct in code)
- **Production isolation** (§20): V2 is dead code to the worker; `jobs.py` only calls `runner.transcribe_only`/`transcribe_with_gemini` (V1). Activation needs a deliberate, not-yet-written `jobs.py` edit.
- **Gemini fully removed from V2** (§17): `gemini_fallback.py` deleted (`c2cda15`); no gemini import/call/flag in the V2 graph (only a comment, `runner_v2.py:205`); V1 Gemini intact. **No blocker.**
- **Fixes confirmed:** `speaker`/`speakerId` key consistent across all readers; SpeechBrain short-audio crash guard (`speechbrain_lid.py:41-42`); `_spread_windows` sliver-free; language accept-rule + out-of-profile rejection; Malayalam-safe `_norm` (preserves vowel signs, strips ZW joiners); turbo cannot translate (guard `whisper_engine.py:58-61`); native transcript survives translation failure; role resolution once-per-call, never mutates transcript, prompt-injection guard present.
- **Dependency isolation** (§19): separate images/requirements/compose-project/volumes/Ollama. tf5 (V2) vs tf4.38.2 (IndicTrans2 sidecar) hard split across two Dockerfiles.

## Partially implemented
- `talk_stats` (§16): computes duration/speech/silence/per-speaker, but **no talk ratio (despite docstring), no overlap handling (double-counts), no agent/customer split, no turn count** (`assemble.py:207-226`).
- Ingest (§4): works for local + https/presigned-S3, but **no timeout / size cap / SSRF / redirect validation** (`ingest.py:49-51`).
- GPU scheduler (§18): gates **ASR only**; diarization, LID, Ollama bypass; in-process lock, no V1 coordination, falls open on low VRAM / missing nvidia-smi.

## Stub-only
- `indictrans2.py`, `whisper_translate.py` — `NotImplementedError` (benchmark Phase 5).

## Missing (not implemented)
- Pause-aware / hybrid chunking (planned; pre-split is a blind time cut, `speaker_chunker.py:46`).
- Cross-model confidence arbitration (final pick is first-ok-else-first-produced; `language_scores` recorded, never compared).
- Shadow→worker integration; end-to-end / adapter / LID / contract tests.

## Critical defects
1. **ROLES CONTRACT BREAK (§24):** V2 emits `roles = {speaker_id: "AGENT"/"CUSTOMER"/...}` (`runner_v2.py:167`), but `public._role_of` expects `{"agent": speaker_label}` (`public.py:4-9`). A raw V2→`public_result` path **nulls every `speaker_wise[].role`** and returns the wrong `roles` shape. Must be reconciled before any shadow-to-API or rollout. (The per-turn `role` V2 sets at `runner_v2.py:170` is correct but `public.py` ignores it.)
2. **Validator blind spot vs the Whisper-Latin bug:** Latin is an always-allowed script for `ml` (`quality_validator.py:33,84-89`), so romanized-Malayalam Whisper output passes `ok` and never triggers the fallback retry — the exact reported failure is not caught.
3. **Denoise flag inert:** `runner_v2.py:114` omits `filters=`; `to_wav` needs `clean AND filters` (`preprocess.py:44`) → `ASR_V2_AUDIO_CLEANUP=true` does nothing. (Harmless today since denoise is off by design, but blocks any future A/B.)
4. **`candidates[:2]` truncation** (`runner_v2.py:62`): 3rd route candidate unreachable (hinglish→`whisper_large_v3`), diverging from the router contract + its unit test.
5. **Hard, fallback-less deps:** missing `HF_TOKEN` (diarization) or failed LID load **aborts the whole V2 job** (no try/except), unlike the graceful per-chunk ASR/translation/role paths.

## Production safety findings
- **SAFE:** only `config.py`+`.gitignore` changed (additive, OFF defaults); V1 untouched; V2 unreachable from the worker; V2 Ollama isolated to `ollama-v2` via compose.
- **Caveats:** prod-Ollama isolation is **config-only** (code default `127.0.0.1:11434`, no host guard); **ingest security gaps are shared with live V1**; **no lock file** and the committed `Dockerfile.v2` would re-download (not a byte reproduction of the offline-patched box image); GPU protection is best-effort, not isolation, and doesn't coordinate with V1.
