# ASR_DURABLE_INGESTION — Strategy A (download-at-acceptance)

**Timestamp:** 2026-12-24 · **Branch:** `feat/asr-v2` · **Commits:** `73bcaed` (primitive), `f831b8c` (DB+worker+wiring), + tests/docs (this commit)
**Flag:** `V2_DURABLE_INGEST` (default **off**). Off ⇒ behavior byte-identical to today (lazy download at process time). The frozen ASR baseline `4bec7dd` is not modified.

## Problem
Recordings arrive as **signed URLs** with a **~6 h TTL** and **no re-sign** path on our box. V1
downloads only when a worker claims the job, so if a maintenance pause + backlog outlives the
URL, accepted audio becomes unfetchable — violating "every accepted recording remains recoverable."

## Strategy A
Capture the audio to durable local storage **at acceptance**, before the URL can expire; transcribe
from the local file. Acquisition is a distinct queue stage that is **not** blocked by the
maintenance pause, so recordings keep being preserved while transcription is paused.

## Lifecycle (`recordings.ingest_status`)
```
accept (flag on, URL) → ingest_status='queued'
   claim_ingest (any worker, pause-independent) → 'running'
      acquire() ok   → 'done'  (+ local_path, audio_sha256, audio_bytes) → transcribable
      acquire() fail → 'error' (+ ingest_error reason; status='error', not discarded)
   restart mid-acquire → requeue_running() returns 'running' → 'queued'
legacy/lazy row (flag off) → ingest_status NULL → claimed+downloaded at process time (unchanged)
```
`claim_transcribe` claims only rows that are **audio-ready**: `ingest_status IS NULL` (legacy) or
`='done'`. A row still acquiring is never transcribed against a possibly-expiring URL.

## Acquisition primitive (`backend/pipeline/recording_store.py`)
- **SSRF**: http(s) only; each host (initial + every manually-followed redirect hop) DNS-resolved
  and rejected if any address is private/loopback/link-local/reserved/multicast. Escape hatch
  `INGEST_ALLOW_PRIVATE_HOSTS` for isolated tests only. *Residual:* a DNS-vs-connect TOCTOU gap
  (future hardening: pinned-IP opener).
- **Limits**: streaming read with a hard byte cap (`INGEST_MAX_BYTES`, abort mid-stream), socket
  timeout, max redirects. sha256 computed while streaming; atomic temp→final rename.
- **Failure classification** (reason codes persisted): transient = connect/read timeout, connection
  reset, HTTP 429/502/503/504 → bounded **exponential full-jitter** retry (`INGEST_MAX_RETRIES`),
  never sleeping past the URL's remaining TTL. Permanent = 401/403/404, oversize, empty,
  ssrf_rejected, too_many_redirects, `url_expired` (fails fast, zero attempts if already expired).
- **No silent discard**: every failure ends as a visible `error` with a reason code.

## Storage
`RECORDING_STORE_DIR = data/recordings/<tenant>/` (per-tenant subdir isolation). Tenant derived
from the submitting api-key id, sanitized to a safe dirname. Retention target
`INGEST_RETENTION_DAYS=14` (a reaper to enforce it + storage-capacity accounting = open P2 items).

## Observability
`maintenance_status()` / `queue_counts()` now report `ingest_queued`, `ingest_running`,
`ingest_error`, and `fully_quiescent` (drained AND no acquisition running). The autoscaler scales
to the ingestion backlog too, including during a pause.

## Validation status
- **Acquisition logic**: 12 offline unit checks (injected opener/sleep/RNG) — PASS on Mac.
- **Real-HTTP end-to-end**: opt-in `INGEST_HTTP_TEST=1` localhost test (stream+checksum+file) —
  PASS locally; also runnable on the box.
- **DB lifecycle on real Postgres**: scenarios 12–16 in `tests/test_maintenance_integration.py`
  (ingest gate, claim-under-pause, requeue, done→transcribable+local_path, paused_* truthfulness)
  — **PENDING the box run** (skips without TEST_DATABASE_URL).
- **End-to-end with the flag on against the real provider**: NOT RUN (needs the box; flag stays off).

## Open items (tracked in ASR_V2_REMAINING_TASKS.md)
- Provider facts (retention / reissue-from-id) — `PROVIDER_CLARIFICATION_DRAFT.md`, awaiting send auth.
- Retention reaper + storage-capacity accounting + interrupted-download cleanup sweep (P2).
- Time-spread re-drive of transient-exhausted acquisitions across the TTL window (currently a single
  bounded burst inside `acquire`; a longer-horizon reaper is the enhancement).
- Decision 9 capacity measurements (arrival rate, sizes, disk) — box status-request prompt pending.
