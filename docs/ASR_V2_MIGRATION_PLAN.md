# ASR_V2_MIGRATION_PLAN

**Plan for approval — no code changed, no migration authorized.** V2 activates ONLY after explicit approval AND a clean validation (smoke + A–E + accuracy/compat/reliability/perf). Depends on `ASR_MAINTENANCE_MODE.md` + `ASR_QUEUE_DURABILITY.md`.

## Preconditions (all must hold before activation)
- Smoke + experiments A–E complete and reviewed; V2 reproduces the playground Malayalam→English quality (or an approved acceptable delta).
- P2 rollout blockers resolved or explicitly accepted: ingest SSRF/timeout (shared w/ V1), recording-URL-expiry mitigation (§5), overlap/role talk-stats, dependency lock file, pinned diarization revision, rollback drill, full API-consumer check.
- The **roles output contract** verified against `public.public_result` on real V2 output (code + test done; confirm on a real result).
- Explicit migration approval obtained.

## Activation procedure (§10B)
V1 and V2 share the same `recordings` table and the atomic `FOR UPDATE SKIP LOCKED` claim — so **exactly one worker set may be active at a time** to avoid double-claim. Sequence:
1. Enter maintenance: `transcription_paused=true`; confirm 0 `running`; optionally release V1 GPU caches.
2. Deploy V2 as the worker: the minimal activation is a `jobs.py` branch that dispatches to `runner_v2.transcribe_only_v2` when `ASR_PIPELINE_VERSION=v2`/`ASR_V2_ENABLED=true` (this hook does NOT exist yet — it is the one deliberate activation edit, to be written + reviewed at migration time). V2 must emit the V1-compatible result (roles already shaped by `_v1_roles`).
3. Ensure V1 is no longer claiming (same process: the version flag routes all claims to V2; there is no second worker set).
4. `transcription_paused=false` → V2 drains the backlog + serves new jobs.
5. Preserve existing API + webhook contracts (unchanged — V2 result is V1-shaped + additive fields).

**Do not auto-migrate because a smoke passed** — approval is mandatory and separate.

## §11 Backlog processing
- Drain in the existing FIFO-by-`created_at` order (`claim_transcribe` ORDER BY created_at) — preserves fairness; **new arrivals don't starve old** because the claim is oldest-first. (If priority tiers are later needed, add to the claim ORDER BY — not now.)
- Tenant isolation via `api_key_id` provenance; duplicate-claim prevented by the atomic claim.
- Controlled concurrency: `WORKER_CONCURRENCY` (3) baseline, autoscale ≤12, but **V2's `gpu_slot` serializes GPU stages** — so effective GPU concurrency is ~1 heavy stage at a time; set baseline conservatively to avoid OOM on the shared card.
- Persist result **before** webhook (existing order); bounded retries (webhooks max 5); failed jobs kept as `error` for investigation.
- Monitor drainage + new-arrival rate; report progress.

## Max maintenance window + backlog capacity
- **Binding constraint = recording-URL TTL**, not queue size (Postgres holds effectively unbounded `queued` rows). Until §5 (download-at-acceptance / durable ref / refresh) is implemented, the window must stay **under the shortest presigned-URL lifetime**, else queued jobs become unprocessable on resume.
- **Backlog drain estimate (formula, not a fabricated number):** `drain_time ≈ pending × mean_processing_seconds / effective_concurrency`. `mean_processing_seconds` and `effective_concurrency` are **NOT_MEASURED for V2** — fill from the smoke/A–E (the box smoke suggested ~1 min for a ~7-min call, single-stream, but that's indicative, not a committed rate). Compute the real capacity after measurement before committing a window length.

## GPU release / handover
On maintenance-enter, release V1 model caches (hook in `ASR_MAINTENANCE_MODE §1`). V2 loads its own engines under `gpu_slot`; `ollama-v2` is a separate service. Confirm free VRAM supports V2's resident set before un-pausing.
