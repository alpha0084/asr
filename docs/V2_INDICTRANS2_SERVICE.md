# IndicTrans2 translation service (Arm E) — F1/F2/F3

Arm E was selected by the GPU benchmark (English chrF 53.5 vs rolled-back V2 49.2; improved 51/55; numbers
422/533 vs 291/533). This documents the service that makes it deployable.

## Components
- **F1 service** — `backend/engines/translation/indictrans2_server.py`: FastAPI `POST /translate` + `GET
  /health`, the real implementation behind the existing client (`indictrans2.py`). Runs ONLY in the
  isolated tf-4.46.3 sidecar.
- **F2 deployment** — `deploy/Dockerfile.indictrans2`, `requirements-indictrans2.txt`, the `indictrans2`
  service in `deploy/docker-compose.v2-prod.yml` (profile `arm-e`), the `_assert_translation_service_ready`
  startup gate, and idempotent seeding in `deploy/seed_v2_models.sh`.
- **F3 recovery** — `router.py` recovers IndicTrans2's non-transient rejects via the existing Qwen
  translator (quality-validated, tagged, honest-unresolved on double failure).

## Tested inference behaviour reproduced
fp16 · 5 beams · batch 8 · max generation length 256 · split at sentence boundaries then ≤40 words ·
recursively split any piece >256 tokens · pieces re-joined per item · request ids + ordering preserved ·
GPU inference serialized · offline load · pinned snapshot `ai4bharat/indictrans2-indic-en-1B @ ac3daf0e`.

## Contract
```
POST /translate  {"tgt_lang":"eng_Latn","items":[{"i":0,"text":"…","src_lang":"mal_Mlym"}]}
             ->  {"items":[{"i":0,"text":"English"}]}
GET  /health     ->  {"status":"ok","ready":true}   # ready ONLY after model load + warm-up
```

## Deploy (Arm E)
```bash
# seed the pinned snapshot once (no overwrite), then bring the stack up WITH the arm-e profile:
SEED_INDICTRANS2=true INDICTRANS2_HF_CACHE=/host/hf-cache bash deploy/seed_v2_models.sh
ASR_PIPELINE_VERSION=v2 ASR_V2_ENABLED=true V2_CANDIDATE=E INDICTRANS2_HF_CACHE=/host/hf-cache \
  docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml --profile arm-e up -d
```
The app fails closed until the sidecar `/health` reports ready (that is the Arm-E readiness dependency).

**Rollback** — stop the sidecar FIRST so its GPU memory is freed, then restore V1:
```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml --profile arm-e stop indictrans2
ASR_V2_ENABLED=false ASR_PIPELINE_VERSION=v1 \
  docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d app
```
Rollback needs neither the arm-e profile nor the sidecar; the base V1 app path is unchanged.

## F4 — model-specific GPU admission
The translate stage reserves VRAM by the resolved translator: Arm E uses `V2_INDICTRANS2_VRAM_MB`
(conservative, non-zero; the sidecar's residency is already in live free-VRAM, this covers the inference
spike), and the Qwen recovery is admitted separately under Qwen's own estimate as a nested **reentrant**
slot (shared RLock → no deadlock). The 2000 MB reserve + fail-closed behaviour are unchanged; speaker-role
assignment keeps the existing Qwen admission. **Box must validate the actual VRAM numbers and the sidecar
timeout-recovery behaviour on the GPU host.** The sidecar bounds its own inference (serialized generate,
max_length 256), so no inference continues unboundedly after a client timeout; the app holds the translate
slot for the whole sidecar call and releases it only as that call unwinds.

## Reference reconciliation (checklist-driven) + runtime defects S1–S7

Reconciled `indictrans2_server.py` against Box's 14-point reference checklist and fixed the runtime defects
real Docker-image CPU validation found:

| # | Finding | Resolution |
|---|---|---|
| S1 | POST /translate returned 422 (Pydantic models defined inside create_app) | `TranslateItem`/`TranslateRequest` moved to MODULE scope; FastAPI TestClient test asserts 200 + ids/order + 422 on invalid |
| S2 | `_count_tokens` fed raw text to the tokenizer | removed; `_encode`/`_token_len` run IndicProcessor.preprocess_batch → tokenizer (padding='longest', truncation=FALSE, attention masks); batch/item token length INSPECTED; oversize → retried individually → recursively halved; never truncated |
| S3 | Health check string-matched `"ready": true` (spacing) | `readiness_ok`/`check_health` PARSE JSON (`ready is True`); Dockerfile + compose call `--healthcheck` (exit 0/1); tests cover ready/not-ready/malformed/unreachable |
| S4 | 178 turns split differently | near-equal windows ≤40 words (no tiny trailing: 41→21+20), sentence+danda regex |
| S5 | batching/generation | group by src across the whole request, sort pieces by char length, batch 8, original order restored, per-item reassembly, gen params (use_cache=True, min_length=0, max_length=256, num_beams=5, num_return_sequences=1), inference_mode, fp16; honest per-item failures (one bad piece → blank, request not failed) |
| S6 | fresh read-only model volume failed (trust_remote_code needs to write modules) | model snapshot stays READ-ONLY; separate WRITABLE `HF_MODULES_CACHE=/app/modules` (+ `indictrans2_modules` volume) so remote code populates offline from the pinned snapshot |
| S7 | sidecar deps unpinned | pinned Box's env (transformers 4.46.3, tokenizers 0.20.3, sentencepiece 0.2.3, IndicTransToolkit 1.1.1, indic-nlp-library-itt 0.1.1, sacremoses 0.2.0, huggingface_hub 0.36.2, safetensors 0.8.0, numpy 2.2.6) + service pins (fastapi 0.115.6, uvicorn 0.32.1, pydantic 2.10.4). Main ASR env untouched |
| S8 | concurrent requests corrupt the shared IndicProcessor's pre/post queue state and hang (only generate() was locked; reproduced 6/6 over HTTP) | ONE reentrant lock serializes the WHOLE request (split → preprocess → tokenize → generate → postprocess → assemble); `_generate_batch` re-acquires it reentrantly (no nested-lock deadlock). Deadline starts at ARRIVAL; lock acquisition is bounded by the remaining deadline; deadline rechecked after acquire. Lock released on success/exception/deadline; the processor is rebuilt after an exception so the next request starts clean. Matches the reference's whole-request serialization (no new scheduler). |
| S9 | error misclassification — infra/OOM, deadline and bad-language all returned the wrong HTTP status | **Infrastructure (CUDA OOM / device / allocator)** now PROPAGATE (not swallowed to blank) → `_is_infra_error` → **HTTP 503** so the client's existing transient-retry handles it. **Execution deadline** → the `_translate_pieces` deadline break raises `DeadlineExceeded` → **503**. **Deadline while waiting for the lock** (arrival / acquire-timeout / post-acquire recheck) → `DeadlineExceeded` → **503**, never starting inference. **Unknown source language** → only THAT item is left blank (unsupported src → 0 pieces); valid items still translate, ids/order preserved → **HTTP 200** (no 500). Per-item CONTENT failures still blank at 200. S8 serialization / processor-reset / lock-release preserved. Client retry mechanism, retry counts and deadlines unchanged. |

Intentionally retained differences from the benchmark's minimal server (per instruction): the production
FastAPI service, readiness gate, validation, logging and GPU-safety improvements are kept; honest per-item
failure handling replaces the reference's "one malformed item fails the whole request".

**Still pending the raw `.py` files:** reconciliation was done against the 14-point checklist (the raw
`sidecar.py`/adapter were not in the attachment). The exact FLORES table and sentence-boundary regex should
be byte-diffed against the sources when provided.

## GPU timeout safety (findings)
**Confirmed:** the app's `gpu_slot` RLock serializes the APP's own GPU work; it does NOT govern the sidecar
process, and a client read-timeout releases the app slot while the sidecar's `generate` may still run (the
reference lock likewise does not cancel on disconnect). **Termination is NOT guaranteed by the app.** Cross-
process VRAM safety is provided by the app's LIVE free-VRAM admission gate (nvidia-smi reflects the sidecar's
real usage) + the 2000 MB reserve, which stays fail-closed — the app never assumes the GPU is free just
because a request timed out. **Smallest bounded correction (existing architecture):** a sidecar per-request
wall-clock deadline (`INDICTRANS2_REQUEST_DEADLINE_S`, checked between batches) bounds the sidecar's GPU
occupancy; the client timeout (`INDICTRANS2_SIDECAR_TIMEOUT`) is set ABOVE that deadline so a client timeout
means a genuinely stuck server (→ transient retry), not abandonment of legitimate long inference. **Requires
real-GPU verification** that the free-VRAM reading has no allocation-timing race with the sidecar's spike.

## GPU admission estimate
G1: Box MEASURED on the GPU (44-min call, 958 turns, batch≤8) — resident model 2,614 MB + incremental peak
6,180 MB ≈ 8,800 MB total. `V2_INDICTRANS2_VRAM_MB` is raised to Box's recommended **7,000 MB** (+ 2,000 MB
reserve = 9,000), configurable. Fail-closed + reserve + timeout safety preserved.

## G1 — CUDA allocator cleanup
After EVERY completed or failed translation request, the sidecar runs `gc.collect()` + `torch.cuda.empty_cache()`
(`_cuda_cleanup`) WITHIN the whole-request serialization and AFTER request tensors go out of scope, releasing
the allocator's unused cache while keeping the resident model. Cleanup runs while the request is still
counted "executing" (busy). Best-effort — we do not assume empty_cache frees live tensors or a specific
amount. Does not touch weights/precision/batch/splitting/generation. **Box verifies actual release + overhead
on the GPU.**

## G2 — cross-process GPU timeout synchronisation
A client timeout releases the app lock (`gpu_scheduler`), but the sidecar's inference in the OTHER process may
still be running (reproduced: 97 s after a forced timeout); an app crash/restart also bypasses the app-local
lock. Fix, using the existing admission architecture:
- Sidecar exposes **`GET /status`** — `{ready, accepted, queued, executing, busy}` — tracked on a FAST lock
  (not the execution lock), so it answers during inference; busy spans accept→queued→executing→**cleanup**.
- `gpu_scheduler.register_external_busy(probe)` + an **external-busy wait** in `gpu_slot`: before admitting any
  app GPU stage it waits (bounded by `MAX_WAIT_S`) until the sidecar is confirmed idle; a bounded wait that
  expires **rejects (fail-closed)** — never silently admits. Skipped only for the translate stage itself
  (it drives the sidecar; the VRAM gate covers translate-vs-abandoned).
- The app's probe (`jobs._translation_service_busy`) hits `/status`; **unreachable/uncertain → busy
  (fail-closed)**. Registered in `jobs.start()` only when Arm E is active.
- Startup/restart gate: before starting V2 workers, `_assert_translation_service_ready` now also waits for the
  sidecar to be **idle** (no executing/queued) — fail-closed — so a request left running by a crashed app
  can't overlap new GPU work.
- API + durable ingestion stay operational while GPU admission is blocked (separate pools). S8 serialization
  and S9 transient handling preserved; worker concurrency unchanged.

## D1–D3 — GPU synchronisation
- **D1 (readiness no longer blocks API startup):** `start()` no longer blocks/raises on sidecar readiness
  or idle — the public API + durable acquisition come up immediately. GPU TRANSCRIPTION is gated at claim
  time by `_transcription_gpu_ready()` (Arm E needs the sidecar ready AND idle): non-blocking, bounded,
  **fail-closed**, non-terminating — workers just retry. Only the transcribe claim is gated, so queued
  summary/analytics and ingestion are never blocked; autoscaling can't bypass it (gate is at the claim path).
  Maintenance pause / restart recovery unchanged.
- **D2 (summary/scorecard admission):** V2 summary + scorecard run inside a `gpu_slot` labelled
  `summary`/`analytics` (Qwen estimate) → subject to the external-busy gate, so neither can start while the
  sidecar is busy/uncertain. Single non-nested acquisition (no deadlock). **V1 is unchanged** (no gpu_slot);
  prompts / generation params / result formats untouched.
- **D2 recovery (auto-recover from temporary admission refusal):** a GPU-admission refusal (sidecar busy/
  unavailable past the 120 s wait) is now distinguished from a genuine execution failure. `_run_stage`
  catches `GpuAdmissionError` and returns the stage to **`queued` with a persisted backoff delay**
  (`next_attempt_at`, via `_retry_at`) and a SEPARATE bounded counter (`_{stage}_gpu_retries`, max
  `V2_STAGE_GPU_MAX_RETRIES`=60) in the preserved request params — so it **auto-recovers** when the GPU
  frees, **survives restart**, and emits **no premature error/success webhook**. `claim_stage` now honours
  `next_attempt_at` (no tight loop; SKIP LOCKED + status flip prevent duplicates); `_process_one` also
  pre-gates stage claims on the sidecar being idle (avoids claim→refuse churn) while the `gpu_slot` gate
  still re-checks at execution. Genuine execution failures still error immediately (own path, not the
  GPU-retry budget); the normal completion webhook fires on success; maintenance pause preserved.
- **D3 (strict idle):** `_translation_service_busy` treats the sidecar as idle ONLY when `ready is True`
  AND `busy is False` (both explicit booleans). `{}`, missing fields, wrong types, malformed JSON, HTTP
  failure and unreachable all **fail closed (busy)**.
- **Exemption refinement:** the external-busy gate now exempts ONLY the exact `translate` label (the
  IndicTrans2 op that drives the sidecar). The Qwen fallback (`translate_fallback`), summary, scorecard and
  ASR are NOT exempt — they wait for an abandoned IndicTrans2 request to finish. S8 serialization, S9
  transient handling, G1 cache cleanup and the 2000 MB reserve preserved.

## ⚠ Reconcile before the production run
The F1 service was written to the **documented spec + the repo client contract** because Box's reference
files are not on the authoring machine. Before deploying, diff it against the sanitized sources and confirm
the IndicProcessor calls / splitting match:
- `D:\project\asr-v2-data\bench_e7dd819\sidecar.py`
- `D:\project\indic-asr-playground\app\models\adapters\indictrans2.py`

Please pass those sanitized files back if any behaviour differs from the benchmark's tested stand-in.

## Constraints honoured
No Rhymecall / public-API / webhook / V1 changes; no Gemini/paid services; durable ingestion, Postgres
queue, maintenance controls and speaker separation retained; quality validation + GPU safety not weakened;
not merged, not deployed.
