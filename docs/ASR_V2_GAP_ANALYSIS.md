# ASR_V2_GAP_ANALYSIS

Prioritized gaps, Dec 2026. Priority = when it must be fixed. Each cites evidence; no unnecessary rewrites — minimum change to reach each milestone.

## REMEDIATION STATUS — P0 + P1 RESOLVED in `b491de3` (approved review)
- **P0-1 GPU admission:** `gpu_scheduler` now FAILS CLOSED (`GpuAdmissionError`) unless `V2_GPU_FAIL_OPEN=1`; diarization, LID, translation, roles are admission-gated with VRAM estimates; stage-level admission rejection is fatal (not bypassed); ASR-chunk rejection degrades. Documented as best-effort, not hard isolation.
- **P0-2 Ollama guard:** `_env.require_v2_ollama()` rejects a missing or known-production endpoint in CODE (not just compose); translator + role resolver use it; `tests/test_env_ollama_guard.py` proves prod hosts are refused.
- **P1-3 wrong-script:** validator flags Latin-dominant Indic output (`script_mismatch`) while allowing code-mix; representative tests (ml/romanized-ml/mixed/hi/ta/te) added.
- **P1-4 routing budget:** `candidates[:2]` → `V2_MAX_ASR_ATTEMPTS`; unavailable/admission-rejected engines don't consume the budget; load- vs inference-failure distinguished; all attempts recorded.
- **P1-5 language decision:** context fallback retained; chunk LID accepted only with profile/speaker support (short-segment distrust); explicit override preserved; thresholds marked uncalibrated.
- **P1-6 graceful failure:** diarization failure → single-speaker fallback (attribution unavailable, no invented roles); LID failure → explicit/unknown; both recoverable; admission rejection stays fatal.
- **P1-7 roles contract:** result `roles` now emits the V1 `{"agent":id,"customer":id}` shape (so `public._role_of` resolves); rich map in additive `speaker_roles`; contract test via `public.public_result` added.
- **P1-8 denoise:** `_effective_filters()` passes `ASR_V2_AUDIO_CLEANUP_FILTERS` to `to_wav`; default off; effective config recorded in `params`.
- **P1-9 benchmark reproducibility:** shared `benchmarks/metrics.py` (Malayalam-safe) used by both benches; provenance (audio sha256, engines used, effective preprocessing); clean (47) vs flagged (5) native cohorts; failures counted, not dropped.
- **P1-10 tests:** `tests/test_runner_v2_integration.py` — 14 mocked end-to-end cases incl. V1-serialization contract and no-Gemini/no-prod-Ollama assertions. All suites green.

Everything below remains as originally assessed; **P2+ are still open** (rollout blockers / deferred).

## P0 — Blocker before the next GPU smoke test
**None.** The 2–3 call smoke runs `runner_v2` on the box where `HF_TOKEN` + models are present, reads the raw result dict (not `public_result`), and denoise is off — so no identified defect blocks it. The smoke IS the next validation action. (Proceed on `c2cda15`.)

## P1 — Required before the FULL Experiment B benchmark
1. **Validator Latin-script blind spot** (`quality_validator.py:33,84-89`): romanized-Malayalam Whisper output passes `ok` and won't trigger fallback — the exact failure the benchmark is meant to expose. Fix: for an Indic `expected_lang`, treat a *dominant-Latin* transcript as suspect (e.g. only allow Latin up to a share, or require some native-script presence) so it routes to Core. Otherwise Whisper's translation chrF can look deceptively fine.
2. **`pipeline_bench` WER/CER unnormalized + no ZW strip** (`pipeline_bench.py:26-28`) — not comparable to `asr_bench`'s Malayalam-safe numbers. Fix: reuse `asr_bench._norm`/`_wer_cer`. Also add resume-cache + raw-transcript + model-revision + dataset-checksum (currently missing) so the full run is reproducible and auditable.
3. **Hard, fallback-less deps abort the whole job** (`runner_v2.py:124-136`): a missing `HF_TOKEN` (diarization) or LID load failure kills the run with no graceful degrade. Fix: wrap diarization + LID in try/except that falls back (e.g. single-speaker whole-file chunk + forced/primary language) so one dependency hiccup doesn't void a benchmark call.
4. **No end-to-end / adapter / LID / contract tests** — only 3 pure-logic suites. Add at least a mocked end-to-end `runner_v2` test and a V2→`public_result` contract test (would have caught the roles break).
5. Accuracy/latency/VRAM are **NOT_MEASURED** — Experiment B itself closes this (it's the deliverable).

## P2 — Required before production rollout / shadow-to-API
1. **ROLES CONTRACT BREAK** (`runner_v2.py:167` vs `public._role_of` `public.py:4-9`): V2 `{speaker_id:"ROLE"}` ≠ V1 `{"agent":label}` → nulls all speaker roles through the public API. Fix: emit a V1-shaped `roles` (or add an adapter at the activation point) before any shadow-to-API or rollout.
2. **Ingest SSRF / timeout / size** (`ingest.py:49-51`) — **shared with live V1**, so a standing production exposure, not just dormant-V2. Add timeout, max-size, private-IP/redirect validation (spec §7).
3. **GPU protection is partial** (`gpu_scheduler.py`): only ASR gated; diarization/LID/Ollama bypass; in-process, no V1 coordination, falls open. Route diarization + LID through `gpu_slot`; decide whether ollama-v2 participates; measure behaviour under real production contention.
4. **talk_stats under-delivers §16** (`assemble.py:207-226`): add talk ratio, agent/customer split (from resolved roles), turn count, and overlap-aware speech time (currently double-counts).
5. **Reproducible build:** no lock file; committed `Dockerfile.v2` re-downloads (≠ offline-patched box image). Produce a `pip freeze` lock and verify a clean build reproduces the tested image.
6. **Prod-Ollama isolation is config-only:** add a code guard refusing a prod Ollama host, so isolation doesn't rest solely on `docker-compose.v2.yml:21`.
7. **Diarization revision not pinned** (`diarize.py:30`) — pin a commit for reproducibility (V2-scoped so V1 is untouched).
8. **Shadow not integrated** (`shadow.py` zero callers): add the guarded post-webhook hook in `jobs.py` (behind `ASR_SHADOW_MODE`) for the shadow milestone.
9. **Rollback drill** untested — exercise the `ASR_PIPELINE_VERSION=v1` kill-switch + compose teardown once.

## P3 — Benchmark-dependent improvements
1. **Denoise flag inert** (`runner_v2.py:114` omits `filters=`) — fix only if the benchmark shows denoise helps (spec §8 wants raw-vs-denoised A/B; today it can't A/B).
2. **`candidates[:2]` truncation** (`runner_v2.py:62`) + unreachable `hinglish`/`indic_flex` — reconcile the router contract with the walk (either raise the cap or trim the table) once benchmarks say whether Flex is worth routing.
3. **No cross-model confidence arbitration** — if the benchmark shows the fallback often beats a kept-but-poor primary, add selection logic (currently first-ok-else-first-produced).
4. **Genuine brief language switch suppressed** (trace D) — revisit the out-of-profile rejection threshold if real calls need mid-call switching.
5. **`MIN_SPEECH_SEGMENTS` unenforced in V2** (`runner_v2.py:120`) — restore parity with V1 if it matters.
6. **`en` always in `detected`** surfaces a misleading `language_profile` on unknown-only calls — cosmetic; fix the surfaced field.
7. **`failed` verdict dead code**; `language_disagreement` warn-only — wire or remove.

## P4 — Future optimization
1. Pause-aware / hybrid chunking (currently blind time-cut pre-split).
2. IndicTrans2 sidecar + Whisper-direct translation (stubs) — Phase-5 translation benchmark.
3. Forced alignment for real word timestamps (Indic Core gives chunk boundaries only).
4. Remove remaining dead code (`on_progress`, `STAGES`, `model_manager.touch`, stale `__pycache__/gemini_fallback.pyc`).

## Minimum path to the next milestone (GPU smoke → full Experiment B)
- **Smoke now:** no code change required (P0 empty).
- **Before full Experiment B:** P1-1 (validator Latin) + P1-2 (pipeline_bench normalization/reproducibility) + P1-3 (graceful diar/LID fallback). Everything else is P2+ and does not block measurement.
