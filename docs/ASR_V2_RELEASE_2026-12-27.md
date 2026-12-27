# ASR_V2_RELEASE — production cutover runbook (night of 2026-12-27)

**Release candidate commit: `c9f0521`** (feat/asr-v2, synced; 96/96 CPU tests; Gemini absent; V1 output
byte-identical when V2 flags off). Includes the production-integration work: worker wired to
runner_v2 (P0.1), production V2 image `deploy/Dockerfile.v2-prod` + override `deploy/docker-compose.v2-prod.yml`
(P0.2), bounded summary/scorecard LLM (P0.5), lifecycle/persistence/rollback coverage (P0.3/P0.4).
Business calling stopped → owner authorizes maintenance/restarts/GPU testing/deploy tonight, **subject
to the critical gates below**. Box executes on the GPU host.

Deploy builds the prod V2 image via the override (reuses pgdata/appdata → backlog+caches carry over):
`docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml up -d --build app ollama-v2`
— activation is env-gated (default-off); step 1 vs step 2 below set the flags.

## Product requirements (must hold once V2 is live)
Indic Core primary for supported Indic langs · automatic language detection · native + English
transcripts · speaker attribution preserved · local Qwen for translation/summaries/analytics · NO
Gemini/paid dependency · existing Rhymecall integration + public API/webhook contract unchanged.

## CRITICAL RELEASE GATES — all must PASS before flipping V2 on (Box provides evidence)
- **G1 Recording preservation (non-negotiable):** with `V2_DURABLE_INGEST=true`, real incoming +
  existing `queued` recordings are durably stored (file + sha256 + DB row); `/admin/api/ingest/monitor`
  shows 0 unrecoverable/stranded/missing, reconciliation balances. No accepted recording may be lost.
- **G2 Language (P1 @ 274352c):** the 8/72 implausible-language recordings no longer route to an
  unsupported language; auto-detect works; Indic Core is selected for ml; no silent Cyrillic/Latin
  authoritative transcript (implausible_script flagged).
- **G3 Role accuracy (P3 @ 2a3e576 / P2 @ 8581ce4):** two-speaker restored to ~89.6% (NO regression),
  3+-speaker ≥ ~72.4%, overall toward ≥90%; the ~501 previously-lost agent/customer turns now carry
  their role; no previously-correct call (incl. call_40/call_9) regresses.
- **G4 Translation:** native + English produced via local Qwen; no orphaned/hung request; call_40/54
  fully translated.
- **G5 End-to-end + contract:** a real-call smoke produces native + English + speaker roles; public
  API shape, auth, webhook payload, summary, scorecard, analytics all intact (V1-compatible).
- **G6 Throughput:** V2 clears the accumulated production queue at an acceptable RTF (no unbounded backlog).
- **G7 Rollback:** the V1-restore path is confirmed executable (below).

If any gate FAILS: fix immediately, or **retain/restore V1**. Never flip V2 on a failed gate.

## Pre-deploy (record the rollback point)
```
cd <box deploy dir>
git fetch && git checkout feat/asr-v2 && git pull            # HEAD == 2a3e576
docker image inspect <current app image> --format '{{.Id}}'  # RECORD: rollback image digest
pg_dump "$DATABASE_URL" > /backups/asr_pre_v2_$(date -u +%Y%m%dT%H%M%SZ).sql   # verify it restores
python -m pytest -q tests/ --ignore=tests/test_maintenance_integration.py      # expect 88 passed
```

## Deploy step 1 — ship the prod V2 image + durable ingestion (V2 ASR still OFF)
```
C="-f deploy/docker-compose.yml -f deploy/docker-compose.v2-prod.yml"
# build the prod V2 image + dedicated ollama-v2; durable ingestion ON, V2 ASR OFF (V1 still transcribing):
V2_DURABLE_INGEST=true V2_SYNC_ACQUIRE_AT_ACCEPT=false ASR_PIPELINE_VERSION=v1 ASR_V2_ENABLED=false \
  docker compose $C up -d --build app ollama-v2
docker compose $C exec ollama-v2 ollama pull qwen2.5:7b        # dedicated V2 model
docker compose $C logs --since=2m app | grep -E 'ingestion pool started|worker pool started'
```
Verify **G1** now (durable acquisition on real/queued recordings) and that V1 still transcribes. **Gate here.**

## Deploy step 2 — activate V2 (only after G1–G7 pass)
```
# flip V2 on (durable-ingest stays ON):
ASR_PIPELINE_VERSION=v2 ASR_V2_ENABLED=true V2_DURABLE_INGEST=true V2_SYNC_ACQUIRE_AT_ACCEPT=false \
  docker compose $C up -d app
# verify on a few real/queued recordings:
#   native + English transcript, speaker roles present, Indic Core used for ml,
#   public API shape + webhook + summary/scorecard/analytics intact, no Gemini/paid call.
```
V2 then consumes the accumulated `queued` backlog (transcribing from the durable local file). Monitor
`/admin/api/ingest/monitor` + `/admin/api/queue` + GPU VRAM + tunnel/health throughout.

## Rollback to the working V1 (any time)
```
curl -s -X PUT -H "Authorization: Bearer $TOK" 'http://<app>/admin/api/maintenance?paused=true'  # halt claims
# restore V1 (durable audio stays; keep V2_DURABLE_INGEST as desired):
ASR_PIPELINE_VERSION=v1 ASR_V2_ENABLED=false docker compose $C up -d app   # requeue_running recovers in-flight
curl -s -X PUT -H "Authorization: Bearer $TOK" 'http://<app>/admin/api/maintenance?paused=false'  # V1 drains
# OR full image rollback: docker compose up -d app from the recorded pre-deploy image digest.
```
V1 drains the same `queued` table, transcribing durable `local_path` (exists-guard falls back to URL).
No stranded jobs (`requeue_running` + ingest-aware `requeue_failed`); no duplicate results (`save()`
upsert on id; `webhook_events` dedup). Additive DB columns are ignored by V1.

## Post-cutover watch
Health/tunnel green; backlog draining; webhooks firing once; summaries/scorecards/analytics produced;
no implausible-language/orphaned-translation warnings spiking; GPU stable. If anything degrades →
rollback above.
