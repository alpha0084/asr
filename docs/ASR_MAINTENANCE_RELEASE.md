# ASR_MAINTENANCE_RELEASE — maintenance-infra release, GPU window, rollback (review §6/§7/§2E)

**Timestamp:** 2026-12-24 · Branch `feat/asr-v2` · **PREPARATION ONLY — no deploy without approval.**
This release is the SHARED stack (V1 engine + maintenance/ingestion infra). It does NOT activate V2
transcription; `V2_DURABLE_INGEST` and `ASR_V2_ENABLED` stay OFF.

## 1. Release contents (§6)
- V1 transcription engine (unchanged — `runner.transcribe_only`).
- Maintenance pause (durable, admin endpoints, restart-safe).
- Durable recording acquisition (Strategy A) + optional sync-acquire-at-accept.
- Persistent retry scheduling (next_attempt_at, restart-surviving).
- Storage protection (admission + reaper).
- Recording reconciliation + monitoring endpoints.
All additive and flag-gated OFF → shipping them does not change live behavior until explicitly enabled.

## 2. Additive DB migration plan
All schema changes are `ALTER TABLE … ADD COLUMN IF NOT EXISTS` + `CREATE INDEX IF NOT EXISTS`, run by
`db.init_db()` on startup (idempotent). New columns: local_path, audio_sha256, audio_bytes,
ingest_status, ingest_attempts, ingest_error, url_expires_at, tenant, next_attempt_at, last_attempt_at,
acquire_deadline, ingest_failure_category. **No column drops, no type changes, no backfill** → V1 reads
ignore them. Down-migration is unnecessary (leaving the columns is harmless).

## 3. Backup procedure (before the migration)
- `pg_dump` the `pgdata` volume to an off-box location; verify the dump restores into a scratch DB.
- Snapshot the `appdata` volume (model cache + `_downloads`); the new `recordings/` dir is created lazily.
- Record current image digest + commit for instant image rollback.

## 4. Deployment commands (box; off-peak)
```
# on the box, in the deploy dir
git fetch && git checkout feat/asr-v2 && git pull         # the maintenance-infra commit
docker compose build app
docker compose up -d app                                   # init_db() runs the additive ALTERs
# flags stay OFF this release: V2_DURABLE_INGEST=false, V2_SYNC_ACQUIRE_AT_ACCEPT=false, ASR_V2_ENABLED=false
```
Expected interruption: one `app` container recreate (~seconds). Postgres is NOT restarted. The API is
briefly unavailable during the recreate — see §7 acceptance protection.

## 5. Configuration changes (this release)
Default-off flags present but unset. To later EXERCISE durable ingestion in an isolated test only:
`V2_DURABLE_INGEST=true` (+ optionally `V2_SYNC_ACQUIRE_AT_ACCEPT=true`, `INGEST_REAP_ENABLED=true`).
Capacity defaults already encode the measured numbers (50 MiB/download, 50 GB budget, 50 GiB reserve).

## 6. Public API continuity (§2D)
- Auth, submission contract, job status, native/English transcript, speaker turns, roles, timestamps,
  talk-stats, summary/analytics, webhook payloads — all unchanged (V1 path runs; roles already V1-shaped;
  new fields are additive and not serialized to the public response). Contract covered by the existing
  V1-roles serialization test (`test_runner_v2_integration`). **TODO:** a dedicated public-serializer
  snapshot test (P2-9) before cutover.

## 7. Production verification checklist (post-deploy, flags OFF)
- `/healthz` ok locally + via tunnel; a test job returns a V1-shaped result; webhook fires once.
- `GET /admin/api/maintenance` → `paused:false`; `GET /admin/api/ingest/monitor` responds (all zero).
- queue draining; no stale `running`; V1 throughput unchanged vs baseline.
- Acceptance protection during the recreate: in-flight HTTP submits may fail during the brief recreate
  → Rhymecall must retry on connection error. **Verify Rhymecall retries** (see RHYMECALL doc #6), or
  schedule the recreate in a quiet minute.

## 8. Rollback commands + runbook (§2E)
- **Instant kill of maintenance behavior:** flags default off; nothing to undo unless enabled.
- **Image rollback:** `docker compose up -d app` from the prior image digest (recorded in §3). Additive
  columns remain and are ignored by the old image.
- **No stranded jobs:** `requeue_running()` on startup returns `running`→`queued` (transcription AND
  ingestion); `requeue_failed()` is ingest-aware (no unclaimable rows); durable audio is reused via
  `local_path` (exists-guard falls back to URL). **No duplicate results:** `save()` upserts on id;
  webhook dedup via `webhook_events`.
- **V1 drains maintenance-era jobs:** rows accepted during a pause are plain `queued` (+ possibly
  durable `local_path`); V1 reads the same table and processes them (it ignores V2 columns; if
  `local_path` is set V1's lazy download simply isn't needed — but V1 doesn't read `local_path`, so it
  re-downloads from `source` — acceptable, and the URL is fresh for recently-accepted jobs). **TODO
  (P2-10):** teach V1's resolve to prefer `local_path` so maintenance-era audio is reused on rollback
  even after URL expiry — small, additive.
- **Rollback drill:** NOT_RUN — must be exercised in the isolated sandbox before trusting it (box).

## 9. GPU maintenance window estimate (§7)
With exhaustive model comparisons CANCELLED (Core is the chosen primary), the dedicated-GPU need shrinks
to the **validation** sequence only (smoke → A–E → 56-call Core run → targeted multilingual → speaker/
long-recording → throughput). Dominated by the 56-call Core pass + throughput test.
- **Rough estimate (to refine with the smoke's measured RTF):** validation GPU time on the order of a
  few hours, not 24–48 h. A **single off-peak night** likely suffices; a 24 h window is ample contingency.
- During the window: **API online, Postgres online, acquisition continues, V1 drains, new transcription
  claims stop (pause), GPU released for validation.**
- **Abort/recovery conditions:** abort if V1/tunnel unhealthy, VRAM uncertain, acquisition backlog
  growing faster than it drains, storage pressure, or any durability check fails → unpause, V1 resumes,
  drains backlog. **Do not pause until recording preservation is verified** (sync-acquire or Rhymecall
  re-sign in place + durability tests green).

## 10. Open preparation TODOs (not blockers to this prep)
- Rollback drill on the box (P2-3). Public-serializer snapshot test (P2-9). V1 prefer-local_path on
  rollback (P2-10). Dependency lockfile generation (needs the box). Diarization revision pin +
  overlap-aware talk-stats are **validation-gated pipeline changes** held until after tonight's A–E so
  the frozen `4bec7dd` comparison stays clean.
