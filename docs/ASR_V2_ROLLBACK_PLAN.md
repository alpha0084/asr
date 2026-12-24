# ASR_V2_ROLLBACK_PLAN

**Plan for approval — no code changed.** Rollback must lose **no** recording or request.

## Pre-activation verification (§12)
Before activating V2 confirm: V1 can be restored (it's the same codebase, selected by the version flag — no separate deploy to resurrect); V2 can stop claiming (flip the flag); in-flight V2 jobs can finish or be recovered (`requeue_running` on restart returns `running→queued`); pending jobs stay durable (Postgres `queued`); DB records stay compatible (V2 writes the V1-shaped result + additive keys — same `recordings` schema, additive-only); completed results remain available (immutable `runs` + `result_json`); webhooks not duplicated unnecessarily (durable `webhook_events` + `save()` upsert on `id`).

## Rollback procedure (if V2 fails after activation) (§12)
1. **Stop V2 admission:** set `transcription_paused=true` (workers stop claiming).
2. **Drain/recover in-flight V2 jobs:** let current jobs finish + persist; for any stuck `running`, restart the `app` process → startup `requeue_running` returns them to `queued` (no manual status edits).
3. **Release V2 GPU:** stop `ollama-v2` + the V2 engine container if used; V2 model caches freed on process restart.
4. **Restore V1:** set `ASR_PIPELINE_VERSION=v1`/`ASR_V2_ENABLED=false` (recreate the app container — this is the instant kill-switch; V1 is the default path, V2 code is dormant when off).
5. `transcription_paused=false` → **V1 processes the pending backlog** (same `queued` rows; V1 reads the same table). Recordings/requests preserved throughout (durable in Postgres; subject to §5 URL-TTL — another reason to resolve URL expiry before migration).
6. Verify: `/healthz` ok, a test job returns a V1-shaped result, webhook fires once, queue draining, no `running` stragglers.

## Non-destructive guarantees
- **No destructive DB migration** — V2 added only additive result fields; rollback needs no down-migration; any V2-written rows are readable by V1's public serializer (roles already V1-shaped). Leftover additive fields are ignored by V1 consumers.
- **Instant switch** via the version flag + container recreate; no data transform.
- **Durability unaffected** — `queued` rows and `webhook_events` persist across the switch.

## Residual risks to close before relying on this
- **Recording-URL expiry (§5)** — the biggest rollback-time hazard: if the window (V2 attempt + rollback + V1 drain) outlives the URL TTL, queued recordings become unfetchable. Resolve via download-at-acceptance / durable ref before migration.
- **No stale-`running` reaper** — recovery of a hung worker still needs a process restart; acceptable but document the manual step.
- **Rollback drill NOT_RUN** — must be exercised in an isolated env (per `ASR_QUEUE_DURABILITY §14` scenario 11) before trusting it in production.
