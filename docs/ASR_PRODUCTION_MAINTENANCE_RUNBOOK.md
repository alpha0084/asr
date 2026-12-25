# ASR_PRODUCTION_MAINTENANCE_RUNBOOK — Dec 25–26 (owner-authorized)

**Commit:** `c13ee74` on `feat/asr-v2` (all validated ingestion/routing/admission fixes). **Uses the
existing maintenance-mode + durable-ingestion implementation — no new architecture.** The box executes;
Mac-side authored this. Times/commands are a gated sequence — **do not skip a gate**.

## Non-negotiables
- **No recording may be silently lost.** If acquisition fails or preservation can't be assured → **ABORT**
  (disable the flag, unpause) and restore normal V1 processing immediately.
- **Do NOT pause transcription until durable acquisition is INDEPENDENTLY VERIFIED on production** (Phase 2 gate).
- Public API, auth, Postgres, recording acquisition stay ONLINE throughout.
- No Rhymecall/S3/new-endpoint/paid-inference/Gemini changes. V2 transcription (`ASR_V2_ENABLED`,
  `ASR_PIPELINE_VERSION`) stays OFF until a separate migration approval.
- **Deadline rule:** if V2 isn't ready by end of Dec 26, restore V1 and let it drain the backlog — no indefinite backlog.

## Flags this runbook touches
`V2_DURABLE_INGEST` (off→on in Phase 1) · maintenance pause via `PUT /admin/api/maintenance?paused=`
(Phase 3). Everything else stays default. `$TOK` = an admin bearer token. `<box deploy dir>` = the
Docker compose dir on the box.

---

## Phase 0 — Deploy the maintenance-infra release (flags OFF, zero behavior change)
```
cd <box deploy dir>
git fetch && git checkout feat/asr-v2 && git pull            # HEAD == c13ee74
# backup first (recovery point)
pg_dump "$DATABASE_URL" > /backups/asr_pgdata_$(date -u +%Y%m%dT%H%M%SZ).sql   # verify it restores into a scratch db
# build + recreate ONLY the app (additive IF-NOT-EXISTS migration runs in init_db on boot)
docker compose build app && docker compose up -d app
# sanity: flags still OFF this phase
docker compose exec app printenv | grep -E 'V2_DURABLE_INGEST|ASR_V2_ENABLED|ASR_PIPELINE_VERSION' || true
python -m pytest -q tests/ --ignore=tests/test_maintenance_integration.py        # expect 60 passed
```
Verify (V1 still processing normally):
```
curl -s localhost:5530/healthz ; curl -s -H "Authorization: Bearer $TOK" localhost:5530/admin/api/maintenance   # paused:false
curl -s -H "Authorization: Bearer $TOK" localhost:5530/admin/api/ingest/monitor                                 # responds; lifecycle sums
```
**Gate 0:** /healthz ok, a test job returns a V1-shaped result + one webhook, V1 throughput unchanged. If not → rollback (§Rollback).

## Phase 1 — Enable durable acquisition (transcription STILL running V1)
```
# set V2_DURABLE_INGEST=true in the app's env/compose, then recreate the app so jobs.start() spawns
# the dedicated ingestion pool (it only starts when the flag is on). Transcription keeps running.
#   (edit compose/env: V2_DURABLE_INGEST=true ; leave V2_SYNC_ACQUIRE_AT_ACCEPT=false)
docker compose up -d app
docker compose logs --since=2m app | grep -E 'ingestion pool started|worker pool started'
```
Now: new accepted recordings are acquired to `/app/data/recordings/<tenant>/` and transcribed from the
local file; the ingest pool runs independently of transcription. Legacy already-queued rows
(`ingest_status` NULL) keep working the old way (lazy download) — recoverable as before.

## Phase 2 — INDEPENDENT acquisition verification on PRODUCTION (the hard gate)
Watch real incoming traffic for a sustained window (e.g. 15–30 min):
```
watch -n 15 'curl -s -H "Authorization: Bearer $TOK" localhost:5530/admin/api/ingest/monitor'
```
Confirm on REAL recordings (read-only):
- `durably_stored` climbs as new jobs arrive; `awaiting_acquisition` + `acquisition_running` stay bounded.
- files exist on disk and are associated with their DB rows + checksummed:
  `psql "$DATABASE_URL" -c "select id, (local_path is not null) has_file, audio_sha256 is not null has_sha, audio_bytes, ingest_status from recordings where created_at > now()-interval '20 min' order by created_at desc limit 20;"`
  spot-check a few: `ls -l <local_path>` exists and size == audio_bytes.
- `ingest_error` / `unrecoverable_source` stay ~0; `stranded_acquisition` == 0; `missing_files_in_sample` == 0.
- storage healthy: `/admin/api/ingest/storage` level == ok, disk_free well above reserve.
- existing queued recordings recoverable: pick a queued row, confirm it is either `ingest_status='done'`
  (has local file) or legacy NULL with a still-valid source — none stuck `ingest_status='error'`.
- reconciliation: `lifecycle_counts` sum == `_total` (no lost/double-counted rows).

**GATE 2 (MANDATORY):** proceed to Phase 3 ONLY if, over the window, acquisition success ≈ 100%,
zero silent loss, storage healthy, reconciliation balances. **If acquisition is failing or preservation
is uncertain → ABORT:** set `V2_DURABLE_INGEST=false`, recreate app, confirm V1 processing normal. Do NOT pause.

## Phase 3 — Drain active V1 jobs, then pause new transcription claims
```
# 1) let in-flight V1 transcriptions finish (do NOT pause yet):
watch -n 10 'curl -s -H "Authorization: Bearer $TOK" localhost:5530/admin/api/maintenance'   # wait running==0
# 2) pause transcription claims (acquisition is NOT pause-gated → keeps running):
curl -s -X PUT -H "Authorization: Bearer $TOK" 'localhost:5530/admin/api/maintenance?paused=true'
curl -s -H "Authorization: Bearer $TOK" localhost:5530/admin/api/maintenance    # paused:true, drained:true, fully_quiescent:true
```
After pause: API still accepts + durably acquires recordings; the transcription backlog accumulates as
durable `queued` rows (audio already on disk). Acquisition continues.

## Phase 4 — Release V1 GPU for validation (API + acquisition stay up)
V1 transcription is paused+drained, so it is not actively using the GPU. To free VRAM for V2 validation:
- **Qwen (prod Ollama):** frees itself after `KEEP_ALIVE` (10 min idle) — no action, do NOT touch prod Ollama config.
- **Whisper (in the V1 app process):** stays resident but IDLE. The GPU admission (reserve 2000, serialized,
  resident-aware estimate) lets V2 validation run in the remaining VRAM without unloading it.
- **Do NOT restart the app to force-unload Whisper** (that would blip the API + acquisition, violating req 7).
  If the box finds V2 validation genuinely VRAM-starved by resident Whisper, report the numbers — a brief,
  acquisition-safe app recreate (acquisition resumes via `requeue_running`, API blip ~seconds) is a
  decision for the owner, not an automatic step.
Confirm free VRAM for validation: `nvidia-smi --query-gpu=memory.free --format=csv,noheader`.

## Phase 5 — V2 validation + consuming the accumulated queue (migration-gated)
V2 validation (smoke/A–E/accuracy/throughput) runs on the freed GPU per the existing plan. **Activating
V2 to consume the production backlog is a SEPARATE migration approval** — when granted:
- flip `ASR_PIPELINE_VERSION=v2` / `ASR_V2_ENABLED=true`, unpause; V2 claims the accumulated durable
  `queued` rows and transcribes from `local_path` using the existing public API + webhook contracts
  (roles already V1-shaped; results additive-compatible). Verify a few end-to-end: result shape, one
  webhook each, no duplicates (`save()` upserts on id; `webhook_events` dedup).

## Rollback / ABORT (any phase)
```
# stop V2 claiming (if activated) + restore V1:
curl -s -X PUT -H "Authorization: Bearer $TOK" 'localhost:5530/admin/api/maintenance?paused=true'   # halt claims
#   set ASR_PIPELINE_VERSION=v1 / ASR_V2_ENABLED=false (if they were flipped); keep V2_DURABLE_INGEST as desired
docker compose up -d app        # startup requeue_running returns any running->queued (transcribe AND ingest)
curl -s -X PUT -H "Authorization: Bearer $TOK" 'localhost:5530/admin/api/maintenance?paused=false'  # V1 drains backlog
```
- **V1 processes the accumulated backlog** from the same `recordings` table; rows with `local_path` are
  transcribed from the preserved local file (the transcribe exists-guard falls back to source URL if a
  file is missing). No stranded jobs (`requeue_running` + ingest-aware `requeue_failed`); no duplicate
  results. **Locally preserved recordings are processable by V1 on rollback.**
- Full image rollback: `docker compose up -d app` from the pre-maintenance image digest (recorded in Phase 0);
  additive columns are ignored by the old image.
- **Deadline:** if not ready by end of Dec 26 → execute this rollback, V1 drains, done.

## Continuous monitoring (whole window)
`GET /admin/api/ingest/monitor` every ~15 s — track: accepted (`lifecycle._total`), durably_stored,
awaiting/running acquisition, retry-scheduled, unrecoverable_source, stranded_acquisition,
missing_files_in_sample, transcription_backlog, storage level/disk_free, maintenance paused/drained.
**Abort triggers:** any silent-loss signal (missing_files>0 you can't explain, unrecoverable climbing),
storage critical, acquisition backlog growing unbounded, reconciliation imbalance, or V1/tunnel unhealthy.
