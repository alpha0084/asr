# ASR_V2_VALIDATION_AUDIT

**Verification (not implementation), Dec 2026.** Baseline `feat/asr-v2` @ **`4bec7dd`** (= `a4a161e` + the engine-registry blocker fix `4bec7dd` + the read-only ingest assessment `ac88f4d`). Evidence = git + CPU test runs + code reads on this Mac. **No GPU here and no access to the box container → every runtime/accuracy item is NOT verifiable from here and is reported NOT_STARTED / NOT_VERIFIED, not fabricated.**

Status legend: COMPLETED_AND_VERIFIED · IMPLEMENTED_NOT_RUNTIME_VERIFIED · PARTIALLY_COMPLETED · NOT_STARTED · FAILED · BLOCKED · DEFERRED_AS_APPROVED.

## §1 Repository / deployment state
- Branch `feat/asr-v2`; HEAD **`4bec7dd`**. Working tree clean except untracked `finetune/` (other branch). Commits after `a4a161e`: `ac88f4d` (docs), `4bec7dd` (blocker fix).
- **V1 untouched (VERIFIED):** `git diff origin/development..HEAD` on `jobs.py`, `runner.py`, `public.py`, `db.py`, `server.py`, prod `docker-compose.yml`/`Dockerfile` → **empty**. Only `backend/config.py` + `.gitignore` changed vs development (additive).
- **V2 dormant (VERIFIED):** `grep` of `jobs.py` for `runner_v2|transcribe_only_v2|ASR_V2_ENABLED|run_shadow` → **0**. No activation hook exists.
- **Container commit / image match: NOT_VERIFIED** (no box access from here; the box reported it rebuilds to the target commit via an offline-patched image — confirm on the box).
- No unapproved deploy/architecture change found in-repo.

## §3 P0 — IMPLEMENTED_NOT_RUNTIME_VERIFIED
- **GPU admission fails closed:** `gpu_scheduler.GpuAdmissionError` raised when VRAM can't be read or reserve unmet, unless `V2_GPU_FAIL_OPEN` (default false) — `gpu_scheduler.py:28-31,46-72`. Reserve `V2_GPU_RESERVE_MB=2000`, timeout `V2_GPU_MAX_WAIT_S=120`. Estimates (`runner_v2._VRAM_EST`): core/flex 4000, large_v3 4000, turbo 2500, diarization 1500, lid 600, ollama 5600; resident engine → 400 working-set.
- **Stages gated:** diarization, LID, translation, roles each wrapped in `gpu_slot(...)` (`runner_v2.py` Diarizing/Profiling/Translating/Assembling); ASR per-chunk gated (`_transcribe_chunk`). Stage-level admission rejection is fatal (re-raised); ASR-chunk rejection recorded + degrades. Admission failures recorded in `model_attempts`/`warnings`.
- **Not bypassed via fallback:** the fallback path (single-speaker diar) runs only on *diarization exceptions*, not on `GpuAdmissionError` (which re-raises) — `runner_v2.py` Diarizing block.
- **Unload releases:** `model_manager.evict → registry.evict → eng.unload()` (verified in code). Actual VRAM release is runtime-only → **NOT_RUNTIME_VERIFIED**.
- **Dedicated Ollama guard:** `_env.require_v2_ollama()` rejects empty + known prod hosts (`ollama:11434`/`127.0.0.1:11434`/`localhost:11434`, configurable) — `_env.py`. Used by translator (`ollama_translator.py load()`) and role resolver (`role_resolver.py`). `OLLAMA_HOST=ollama-v2:11434` in `docker-compose.v2.yml`. num_ctx 8192 / num_predict 2500 / timeout 120 set. Prod-Ollama untouched by code; **runtime "prod Ollama got zero V2 hits" = NOT_VERIFIED** (needs the box run).
- **Hard isolation from V1: explicitly NOT claimed** (in-process lock + free-VRAM gate on a shared card).

## §4 P1 — IMPLEMENTED_NOT_RUNTIME_VERIFIED (code present; CPU-tested where pure logic)
- **Quality validator:** `latin_dominant_for_<lang>` → `script_mismatch` retry while allowing code-mix (`quality_validator.py`); covered by `test_quality_validator.py` (13 tests incl. romanized-ml, mixed, hi/ta/te). `failed` status still unused; cross-model confidences not compared (first-ok-else-first-produced) — unchanged by design.
- **Routing:** `candidates[:2]` → `V2_MAX_ASR_ATTEMPTS` (default 2); unavailable/admission-rejected ≠ inference attempt; load vs inference failure distinguished (`runner_v2._transcribe_chunk`). Effective table (`router.py`): ml/hi/ta/te/kn → [indic_core, whisper_large_v3]; hinglish → [indic_core, indic_flex, whisper_large_v3]; en → [whisper_turbo, whisper_large_v3]; ar → [whisper_large_v3]; unknown → [whisper_large_v3]. Flex only reachable via hinglish (LID never emits "hinglish" → effectively unrouted; documented, not advertised as validated).
- **LID:** short-audio guard (`speechbrain_lid.py:41-42`); recording/speaker/segment profiling (`language_profile.py`); out-of-profile chunk language falls to context (not permanent reject); explicit `language` override honored first (`runner_v2` seg_lang); LID failure → explicit/unknown fallback.
- **Diarization fallback:** on failure → `_fallback_diar` single `SPEAKER_00`, `speaker_attribution_available=False`, roles left UNKNOWN (no invented speakers/roles) — `runner_v2.py`. Verified by `test_runner_v2_integration.test_diarization_failure_graceful`.
- **Roles contract:** result `roles` = V1 `{"agent":id,"customer":id}` via `_v1_roles`; rich map in `speaker_roles`; `test_runner_v2_integration.test_v1_compatible_serialization` runs the real `public.public_result` and asserts roles resolve (not null).
- **Denoise:** `_effective_filters()` passes `ASR_V2_AUDIO_CLEANUP_FILTERS` only when `ASR_V2_AUDIO_CLEANUP` (default false); effective config in `params`. V1 preprocessing unchanged (V1 files untouched).
- **Benchmark correctness:** shared `benchmarks/metrics.py` (Malayalam-safe `norm`, ZW-strip, `wer_cer`) imported by both benches; `file_sha256` provenance; clean/flagged native cohorts; failures counted. **Dataset counts (56/52/47/5/4): NOT_VERIFIED here** — the `ref_native` dataset copy lives on the box (`D:\project\asr-v2-data`), not in-repo.

## §5 Automated tests — COMPLETED_AND_VERIFIED (CPU/mocked)
Command: `python3 tests/test_<name>.py` per file, commit `4bec7dd`, python 3.14.7 (Mac). Result: **47 collected, 47 passed, 0 failed, 0 skipped** (router 6, chunker 8, quality_validator 13, env_ollama_guard 6, runner_v2_integration 14). `test_runner_v2_integration` is **MOCKED** (ingest/preprocess/VAD/diarization/LID/ASR/translation/roles/GPU all patched) — it validates orchestration + the V1 contract + no-Gemini/no-prod-Ollama, **NOT** real-model behaviour. Untested-critical: real engine inference, real LID, real translation quality, real GPU admission — all pending the box run.

## §6 Gemini removal — COMPLETED_AND_VERIFIED
`gemini_fallback.py` deleted; the only "gemini" token in the V2 graph is a comment (`runner_v2.py:325`); no gemini import/call/credential/flag/cloud-endpoint in `backend/engines`, `runner_v2`, `shadow`, `infrastructure`, `benchmarks`. V1 `gemini_client.py`/`gemini_quota.py` + V1 config intact (not removed).

## §7 Nighttime smoke — NOT_STARTED
Per the box's last report: the "production idle" gate FAILED (daytime, 8 tasks/30min); nothing built or run. An idle-gated check is queued for 18:00 UTC to fire after 30 min quiet. **No smoke artifacts exist.** All per-recording runtime fields = NOT_VERIFIED.

## §8 Playground config — PARTIALLY (reported by box, source not inspected here)
From the box's read of `D:\project\indic-asr-playground` (not re-inspectable from the Mac): Core `e083ab7d`, bf16, denoise off, torchaudio resample, Silero VAD ≤28s (cut at quietest), diarization off by default, auto LID via Core's own detector, `transcribe_long` native. **English translation = IndicTrans2 1B (5 beams, ≤40-word pieces, no prompt) — a SEPARATE translator, NOT Core itself.** Known-good recording = **call_1 (409s)**, English ref only (no native ref) → WER/CER NOT_MEASURABLE, qualitative only. Full source inspection + saved-output hash = **to confirm on the box**.

## §9 Experiments A–E — NOT_STARTED (none run)
## §10 Production safety during testing — N/A (no testing ran); code-level V1 isolation VERIFIED, runtime metrics NOT_VERIFIED
## §11 Full Experiment B — NOT_STARTED (correctly gated; do not start)
## §12 P2 scope — DEFERRED_AS_APPROVED (none implemented): `ingest.py` unchanged (0 diff), no jobs.py activation hook (0), no lock file (0), diarization revision still unpinned (0 `revision=` in `diarize.py`), overlap/role stats + shadow integration + rollback impl absent. Only the read-only `docs/INGEST_SECURITY_ASSESSMENT.md` was added (allowed).
