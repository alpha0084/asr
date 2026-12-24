# ASR_QUEUE_DURABILITY

**Plan for approval — no code changed.** Evidence from live V1 code, Dec 2026.

## §4 Persistence mechanism (VERIFIED)
- The queue **is** the Postgres `recordings` table (`db.py:50-55`): `id, filename, source, status, stage, summary_status, analytics_status, error, created_at, updated_at, result_json, request_params`. Postgres (`postgres:18`, named volume `pgdata`) — survives API/worker/container/server restarts per Postgres durability.
- **Enqueue is synchronous and precedes the success response:** `create_task` → `jobs.create_job` (`jobs.py:68-91`) → `db.enqueue_recording(jid, filename, src, params)` INSERT (`db.py:170-175`) → **then** `202`. So an accepted job is durable before the client is told "queued."
- **`request_params` captured** (`jobs.py:81-87`): `model, language, speakers, target_language, callback_url, api_key_id, include_summary, include_analytics, final_stage`. Tenant = `api_key_id`. **Gaps vs the §4 wish-list:** no explicit tenant_id beyond the API key, no idempotency key, no retry-count column (retries are webhook-only), and **the recording is stored as a URL string, not a durable object reference** (see §5).
- **Atomic claim, no double-processing:** `claim_transcribe` (`db.py:239-248`) `UPDATE ... WHERE id=(SELECT ... status='queued' ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1) RETURNING`. Safe across threads/machines.
- **Interrupted-job recovery:** `requeue_running()` on startup flips `running→queued` (`db.py:285-290`). **No heartbeat/lease reaper** for a worker that hangs without a restart (known gap).
- **Webhooks durable:** `webhook_events` table, exp backoff, max 5 attempts, terminal `exhausted` (`webhooks.py:96-124`); resumed on startup.
- **No in-memory-only queue** anywhere — satisfies §4's durability requirement.

## §5 Recording-URL expiration — CRITICAL RISK
- **Recordings are referenced by URL only; the download happens at PROCESS time, not acceptance time.** `create_task` stores `source` (the URL); `ingest.resolve_input` is called later inside `runner.transcribe_only` (`runner.py:75`) when the worker runs the job. `ingest` supports local paths + **http(s), including presigned/public S3** (`ingest.py:9-19`); private `s3://` is rejected.
- **⇒ If a job is accepted during maintenance and processed after a long pause, a presigned/temporary URL may EXPIRE before processing → the download fails → the recording is effectively lost.** This directly threatens the non-negotiable requirement. The current code has **no** acceptance-time persistence and **no** URL-refresh.
- **Options (propose; pick with the data owner):**
  1. **Download-at-acceptance** into durable local/object storage, store that reference in `request_params` (decouples the maintenance window from URL TTL). Must then enforce storage cap, download timeout, **SSRF protection** (see `INGEST_SECURITY_ASSESSMENT.md` — currently missing), access controls, retention, tenant isolation. No recordings/credentials in Git.
  2. **Store a durable object reference** (e.g. the caller provides an S3 key + we hold credentials) and fetch at process time.
  3. **Refresh presigned URLs** via an authorized upstream mechanism before expiry.
  4. **Bound the maintenance window** to safely under the shortest URL TTL (stopgap only).
- **Do not assume a stored URL guarantees future availability.** Until one of 1–3 is in place, the max maintenance window is TTL-bound (§ Maintenance duration).

## §6 Job-state model
Existing states: `queued → running → done → error` (strings, no DB CHECK). During maintenance, new jobs stay `queued` and — because workers simply stop claiming — they are **not** marked failed, **don't** consume retries (transcribe has no auto-retry; `error` is set once), **don't** fire failure webhooks, and **aren't** deleted (no auto-cleanup/TTL on `queued`). The only stale handling is startup `requeue_running` (running→queued). **No new internal state is required** — the plain `queued` state already satisfies §6. (If a distinct "maintenance-queued" marker is ever wanted, keep it internal to `request_params`/a side column so the public `status` stays `queued` and clients are unaffected.)

## §7 Idempotency (honest)
- Job ids are random `uuid4().hex[:12]` (`jobs.py:78`); **nothing keys off the recording URL** → resubmitting the same recording creates a **duplicate job**. There is **no idempotency contract today** — do not claim one. Stage triggers are idempotent-ish (claim only `done` rows).
- V1↔V2 double-claim is prevented by the single atomic `FOR UPDATE SKIP LOCKED` claim **provided both read the same table** — so during migration, **only one worker set may be active at a time** (enforce: V1 paused before V2 activated; see migration plan). **Do not claim exactly-once** — the honest guarantee is *at-least-once with idempotent result persistence* (`save()` upserts on `id`, COALESCE-preserves result).

## §14 Durability test plan (to run in an ISOLATED env before real maintenance — NOT yet executed)
`NOT_RUN` here (needs Postgres + the stack; not available on this Mac, and not authorized on the box without approval). Scenarios:
1. Submit while paused → row `queued`, `202` returned. 2. Restart API → row still `queued` (Postgres). 3. Resume → completes. 4. Webhook delivered. 5. Duplicate submit → two jobs (documents the no-idempotency reality). 6. Pause while running → in-flight finishes + persists. 7. Kill worker mid-job → `requeue_running` on restart returns it to `queued`. 8. Expired URL → download error (demonstrates §5 risk → validates the chosen mitigation). 9. Simulated V2-validation-failure → V1 resumes, backlog drains. 10. Approved-migration sim → V2 processes queued jobs. 11. Rollback sim V2→V1. Report actual results in this doc once run.
