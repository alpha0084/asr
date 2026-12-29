# ASR V2 Performance — Implementation Plan

**Track:** `feat/asr-v2-perf` (+ `fix/asr-job-fairness`), off production baseline **`85c2dc1`**. Primary reference: `V2_PERFORMANCE_PLAN.md` (Box, 28 Dec 2026).
**Status:** DESIGN ONLY — awaiting approval. No functional implementation, no production change, no Rhymecall change, no model/param change, no new container, no deploy. Every step ships behind an **off-by-default** flag whose rollback is turning it off.

**Isolation:** separate branches/worktrees — `feat/asr-admin-v2` (dashboard/security, in progress), `feat/asr-v2-perf` (this), `fix/asr-job-fairness` (Phase 2). All shared-file edits go through `docs/ADMIN_TRACK_LEDGER.md` (shared with the admin track) + the per-track table below.

## 0a. Rhymecall backward compatibility — NON-NEGOTIABLE (applies to every phase)
All performance work is **internal and transparent to Rhymecall**. Unchanged and asserted by regression:
public API endpoints/methods/payloads/field names/types/validation, response structures + semantics,
HTTP status + error formats, API-key auth, task submission/ID/status/polling, recording-URL
submit+download, webhook URLs/events/payloads, **webhook signing + signature algorithm**, transcription/
translation response formats, agent/customer role mapping, speaker stats, summary/scorecard structures,
and legitimate recording playback.
- No new **mandatory** request params or response fields Rhymecall must consume; no webhook-handler
  changes; no secret/signing change; no new mandatory auth on existing endpoints; no URL refresh; no S3;
  no new Rhymecall env/config; no coordinated Rhymecall deploy.
- Existing **approved** additive response metadata (e.g. `completeness`, `warnings` already shipped on
  the V2 track) MAY remain — Rhymecall is never required to consume it. **No further public response
  changes without explicit approval.** Every phase here is internal-only or admin-only.
- **Mandatory compatibility testing (gating):** capture the current production API + webhook contracts
  as a golden regression (`tests/test_rhymecall_contract.py`) — exact request schema acceptance, response
  shape/field names/types, status codes, error-body shape, and a **byte-identical `X-ASR-Signature`
  HMAC** sample over a fixed payload+secret. Every phase must pass it unchanged before acceptance. (Mac
  builds it from `backend/public.py` + `backend/webhooks.py` + `backend/schemas.py` at `85c2dc1`.)

## 0c. Telemetry fields (Phase-1 instrumentation; coordinated with Admin V2)
Accessors (telemetry-safe, no content) the Admin dashboard reads — DO NOT rename without updating both:
- `gpu_scheduler.lock_stats()` → `{label: {n, admitted, wait_ms_total, wait_ms_max, hold_ms_total, hold_ms_max}}`
  (per-batch/recovery labels collapse to one bounded key; `reset_lock_stats()`).
- `model_manager.load_stats()` → `{loads, evicts, load_seconds, resident[]}` (`reset_load_stats()`).
- **Remaining Phase-1 sub-item (not yet done):** per-translation-request token/retry/cause telemetry
  (`prompt_eval_count`/`eval_count`/`done_reason`/retry-cause) + the <1% overhead benchmark — needs
  Ollama response-field plumbing through the translator; will land as a follow-up before Phase-6.

## 0b. Live production baseline — authoritative (V2_LIVE_REPORT_1800.md, 16:22–18:00 IST, `85c2dc1`)
Real production numbers to anchor W1 and the quality gates (not estimates):
- **Throughput 15.3x** real-time (14.8x → 15.6x across the two hours); **1 effective worker, ~98% busy**.
- **Demand ~36% over capacity** (17:00–18:00: 20.95 audio-h in, 15.39 out); **queue 372 calls / 740 min**,
  oldest 31.5 min; ~48 min to drain if arrivals stopped. → the gap is real; translation+worker levers matter.
- **Time split (authoritative): Translation 46%, Transcription 35%, Speaker 10%, other 9%** → Phases 3/4/7/8
  (translation) are the highest-leverage; a worker bump alone won't close 36% (matches the 1.05–1.20x model).
- **Health:** 686 finished, **0 failed, 0 retries, 0 OOM, 0 duplicates**, 686/686 webhooks first-attempt;
  lowest free GPU 9.4 GB (brief). Processing p50/p95/p99 = 5.3 / 25.3 / 52.2 s.
- **Quality baseline for gates:** of 32,533 turns, 1,462 (4.5%) no-text (mostly likely-silence; **18 speech
  unresolved**); 1,386 turn warnings across 53 calls = language disagreement; 15 recording warnings, all
  `transcription_ambiguous_empty`; **0 materially incomplete**. → benchmark "turns-with-text / missing-English
  / role-labels no worse than W1" must hold against THESE counts, and the C1 gate (role-skipped-by-lock = 0)
  is tested against a run that currently shows 0.
- **Post-processing starvation confirmed:** 5 scorecards/summaries waiting, oldest since 15:11 → Phase 2 need.

## 0. Baseline verification (done)
Repo at `85c2dc1`; all Box findings re-checked against the actual code (anchors below are from this commit). CPU suite green (194). Confirmed: one GPU lock (`gpu_scheduler.py` `gpu_slot`), `V2_WORKER_CONCURRENCY=1` ceiling (`config.py:113`, `jobs.py` `_hard_ceiling`), translation serialized (`ollama_translator.py` per-call client), models shared single-copy (`model_manager.py`).

## 1. The five concurrency defects — verified, with fixes + tests

### C1 — Silent speaker-role degradation on a role-slot admission timeout  ✅ verified
- **Where:** `backend/pipeline/runner_v2.py:603-607`. A `GpuAdmissionError` from the `roles` `gpu_slot` is caught and sets `role_info = {"speakerRoles": {}, "assignmentSource":"gpu_admission_skipped"}`; every turn then falls to `role="UNKNOWN"` (`:616-617`) and the call is **delivered `done`** — indistinguishable from a genuine "couldn't determine roles."
- **Fix:** distinguish *resource-admission failure* from *genuine inability*. On role-slot `GpuAdmissionError`: do **not** deliver silently — bounded-retry the **role step only** (reuse the P0.14 `next_attempt_at` requeue plumbing; a new `_role_attempts` counter, `V2_ROLE_MAX_ATTEMPTS`, default 3) or, on exhaustion, surface an explicit warning `roles_unavailable:gpu_admission` + `assignmentSource="gpu_admission_exhausted"` so the UI/consumer can tell it apart from `"unavailable"` (genuine). Native/English text + completeness unchanged.
- **Tests:** role-slot admission → requeue (not silent done); exhaustion → explicit source + warning, transcript preserved; genuine resolver failure still → `assignmentSource="unavailable"` (distinct).

### C2 — A translation-slot admission/timeout requeues the WHOLE call  ✅ verified
- **Where:** `runner_v2.py:574` (translate `gpu_slot` → `GpuAdmissionError`) + the P0.14 completeness/requeue path: speech work (diarize/LID/ASR) is repeated on retry.
- **Fix:** persist the native result and retry **translation only** (depends on Phase-7 split-point `:563`; until then, record that a translation-admission requeue re-runs speech and keep it bounded). Interim: keep the P0.14 transient requeue but tag it so the benchmark measures wasted speech re-runs.
- **Tests:** translation admission → native preserved, only translation re-attempted (post-Phase-7); bounded; completeness gate unchanged.

### C3 — Lock-wait and memory-shortage raise the SAME error; waiting isn't FCFS  ✅ verified
- **Where:** `gpu_scheduler.py` — lock acquire timeout and reserve-shortfall both raise `GpuAdmissionError`; the admission requeue consumes the 10-retry budget (`V2_ADMISSION_MAX_REQUEUES`).
- **Fix:** a distinct `GpuBusyError` (subclass, so existing `except GpuAdmissionError` still catches both) for "lock busy / wait exceeded" vs genuine VRAM shortfall; a "busy" outcome does **not** consume the admission retry budget and is requeued with a short backoff; add FCFS ordering to the lock wait (ticket/queue) so a busy slot can't starve.
- **Tests:** busy vs OOM classified distinctly; busy doesn't decrement the retry budget; FCFS ordering under contention (two waiters served in arrival order).

### C4 — Whisper VRAM estimate computed BEFORE the lock  ✅ verified
- **Where:** `runner_v2.py:217` and `:266` compute `est = _VRAM_EST.get(name,4000) if newly else 400` *before* `with gpu_slot(est_vram_mb=est, ...)` (`:219`, `:268`). With 2+ workers another worker can evict the model between estimate and admission → a ~4000 MB load is admitted as 400 MB.
- **Fix:** pass a **callable** estimator (as translation already does) that re-reads residency under the lock (`lambda: 400 if name in model_manager.resident() else _VRAM_EST.get(name,4000)`).
- **Tests:** estimator re-evaluated after lock acquisition; eviction-between-estimate-and-admit no longer under-books (simulated with a fake scheduler recording the resolved estimate).

### C5 — Per-turn LID + first load of Core/detector run OUTSIDE the lock  ✅ verified
- **Where:** `runner_v2.py:472` `segment_language(...)` (GPU LID per turn, unlocked); `_get_lid()` (`:78`) + Indic-Core first load can happen off-lock; the detector can double-load if two workers hit `:78` together.
- **Fix:** (a) **warm-load** Core + Whisper + the LID detector at startup (reuse `assert_primary_ready(full=True)` + a detector warmup) so first-use never races; (b) guard per-turn LID GPU use with the model-manager/admission path; (c) make `_get_lid()` load idempotent under `model_manager._lock`.
- **Tests:** concurrent `_get_lid()` loads once (no double-load); per-turn LID runs under admission; warmup path covered.

> Also (not a C-defect): `performance.peakGpuMemoryMb` is process-wide → wrong per-call with 2+ workers. Phase-1 instrumentation will record it per-slot/label instead.

## 2. Phased plan (approved order from the Box plan)

| Phase | Deliverable | Flag(s) (default) | Shared files |
|---|---|---|---|
| **1** | Instrumentation + **C1–C5 fixes** (at 1 worker) | none new for fixes; `V2_PERF_INSTRUMENTATION` (off→log-only) | `runner_v2.py`, `gpu_scheduler.py`, `ollama_translator.py`, `model_manager.py` ⚠ |
| **2** | Fair scheduling (`fix/asr-job-fairness`) | `V2_FAIR_SCHED` (off) | `jobs.py`, `db.py` (new nullable `stage_requested_at`) ⚠ |
| **3** | Translation: valid JSON, batch-local IDs, retry-all-missing-once, list-reply guard | `V2_TRANSLATE_JSON_PROMPT` (off) | `ollama_translator.py` |
| **4** | Compact keyed replies + strict-ID schema (fallback to old) | `V2_TRANSLATE_COMPACT` (off) | `ollama_translator.py` |
| **5** | Both Whisper models resident | `V2_MAX_RESIDENT_ENGINES=3` (default stays 2) | `model_manager.py` config |
| **6** | Two workers | `V2_WORKER_CONCURRENCY` (default **1**) | `config.py`, `jobs.py` |
| **7** | Parallel Qwen (per-call `_deadline`/`stats`) | `OLLAMA_NUM_PARALLEL` 1/2/4 (default 1) | `ollama_translator.py` |
| **8** | Pipeline overlap (speech → "awaiting_translation" → translate) | `V2_PIPELINE_OVERLAP` (off) | `runner_v2.py`, `jobs.py`, `db.py` ⚠ |
| **9** | Test-env Docker network isolation | n/a (compose only) | `deploy/` validation project |

**Dependencies:** C1–C5 **block** Phase 6 (two workers). Phase 2 is independent (fairness, 1 worker). Phase 3 blocks 4. Phase 7 benefits from 3/4. Phase 8 depends on 6+7 and the split at `runner_v2.py:563`. Phase 5 independent.

## 3. Phase 3 — translation correctness (highest-value, low-risk)
- `ollama_translator.py:217-220`: payload is a **Python `repr` of a list** (single quotes) while asking for JSON → `json.dumps(payload, ensure_ascii=False)`.
- Batch-local IDs 0..N with a map back to global turn IDs (preserve **strict turn-ID mapping**).
- Retry all missing turns **together once** before halving; a list-shaped reply (`:237`) treated as invalid JSON; dup IDs rejected via `object_pairs_hook`.
- **Preserve:** completeness validation, bounded retries, valid results from prior attempts, `:transient`/`:hard` tagging (P0.14).
- **Acceptance:** retries ≥ halved; **no** new missing/shifted/worse translations; semantic quality (chrF vs W1) no worse — measured before acceptance.

## 4. Shared-backend coordination
⚠ files touched by BOTH tracks → coordinate every edit via `docs/ADMIN_TRACK_LEDGER.md`:
- `db.py` — perf adds nullable `stage_requested_at` (Phase 2) + overlap status (Phase 8); admin adds read-only analytics queries/indexes. **Additive, `IF NOT EXISTS`, no destructive migration.**
- `jobs.py` — perf owns scheduler/worker changes; admin only reads queue state. Perf is primary here.
- `runner_v2.py`, `gpu_scheduler.py`, `model_manager.py`, `ollama_translator.py` — perf-owned; admin must not touch.
- `server.py` — admin-owned (audio auth S7); perf must not touch.
Rule: perf never edits admin-only files and vice-versa; the ledger records each shared touch with commit + rationale.

## 5. Config flags & safe defaults (all off / unchanged in prod)
`V2_PERF_INSTRUMENTATION=false`, `V2_FAIR_SCHED=false`, `V2_TRANSLATE_JSON_PROMPT=false`, `V2_TRANSLATE_COMPACT=false`, `V2_MAX_RESIDENT_ENGINES=2` (3 is the candidate), `V2_WORKER_CONCURRENCY=1` (ceiling unchanged — **do not remove**), `OLLAMA_NUM_PARALLEL=1`, `V2_PIPELINE_OVERLAP=false`. The 2000 MB reserve + fail-closed admission are **never** weakened.

## 6. Benchmark acceptance criteria (GPU window, Box-executed, separately approved)
- **Harness (Mac builds):** 120 fixed recordings (100 length-matched, 10 long, 10 multilingual/fallback) + 8 scorecards/4 summaries at fixed points; 3 repeats per config; warm/cold separated; order rotated. Runs W1(1)/W2(2)/W3(3)/W4(4); W6/W8 only if W4 ≥5% over W3 and no lock-wait >60 s; Q2/Q4 after Phase 7; P = paced 21x/25x.
- **Gates (hard):** lost/repeated calls = 0; extra webhooks = 0; OOM = 0; **role-check-skipped-by-lock finished calls = 0** (C1); turns-with-text & missing-English no worse than W1 variance; refusals-from-lock-wait = 0; lowest free GPU ≥ 9 GB; accept a higher worker count only at ≥8% (2 workers) / ≥5% (each further). Then repeat chosen config under kill/stop-ollama/stop-db/pause.

## 7. Rollback
Per-step: turn its flag off (no restart except residency/worker-count/overlap → app restart only). Worker rollback: autoscale off → set 1 (no restart) or `V2_WORKER_CONCURRENCY=1` (app restart, current call requeues). Full: previous image (V1 rollback remains). **Roll back on:** any lost/repeated/incomplete call, OOM, 3 failed calls/30 min, lock refusals, <9 GB free for 5 min, or no gain after a full calling day.

## 8. What Mac delivers vs Box
- **Mac:** code behind flags, CPU regression tests (concurrency/contention simulated with fakes), PostgreSQL integration tests, the benchmark harness + dataset selection script. No GPU runs.
- **Box:** real-GPU benchmarks in the isolated window only; executes the gates.

## 9. Open items to confirm before Phase 6
- Prove "V2 loses text above concurrency 1" is obsolete (the current code requeues, not drops) — benchmark must demonstrate zero loss.
- Audit HuggingFace `generate` (Indic Core) + `suppress_stderr` (`utils.py:8`, pyannote) + CTranslate2 thread-safety before un-serializing GPU work.
