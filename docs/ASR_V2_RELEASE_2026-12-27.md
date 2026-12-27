# ASR_V2_RELEASE — production cutover runbook (night of 2026-12-27)

**Release candidate commit: `2a3e576`** (feat/asr-v2, synced with origin; 88/88 CPU tests pass; Gemini
absent from the V2 graph; V1 output byte-identical when V2 flags are off). Business calling stopped →
owner authorizes maintenance/restarts/GPU testing/deploy tonight, **subject to the critical gates below**.
Box executes on the GPU host; this is the exact sequence + config + rollback.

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

## Deploy step 1 — ship the code + durable ingestion (V2 ASR still OFF)
```
# build + recreate app at 2a3e576 with durable ingestion ON but V2 ASR OFF:
#   V2_DURABLE_INGEST=true  V2_SYNC_ACQUIRE_AT_ACCEPT=true
#   ASR_PIPELINE_VERSION=v1  ASR_V2_ENABLED=false   (V1 still transcribing)
#   OLLAMA_HOST=<dedicated ollama-v2>  OLLAMA_MODEL=qwen2.5:7b   (NOT prod ollama)
#   V2_GPU_FAIL_OPEN unset (fail-closed)
docker compose build app && docker compose up -d app
docker compose logs --since=2m app | grep -E 'ingestion pool started|worker pool started'
```
Verify **G1** now (durable acquisition on real/queued recordings) and that V1 still works. **Gate here.**

## Deploy step 2 — activate V2 (only after G1–G7 pass)
```
# flip V2 on: ASR_PIPELINE_VERSION=v2  ASR_V2_ENABLED=true   (keep durable-ingest ON)
docker compose up -d app
# verify on a few real/queued recordings:
#   native + English transcript, speaker roles present, Indic Core used for ml,
#   public API shape + webhook + summary/scorecard/analytics intact, no Gemini/paid call.
```
V2 then consumes the accumulated `queued` backlog (transcribing from the durable local file). Monitor
`/admin/api/ingest/monitor` + `/admin/api/queue` + GPU VRAM + tunnel/health throughout.

## Rollback to the working V1 (any time)
```
curl -s -X PUT -H "Authorization: Bearer $TOK" 'http://<app>/admin/api/maintenance?paused=true'  # halt claims
# set ASR_PIPELINE_VERSION=v1  ASR_V2_ENABLED=false   (keep V2_DURABLE_INGEST as desired)
docker compose up -d app          # startup requeue_running returns running->queued (transcribe + ingest)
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
