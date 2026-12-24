# ASR_V2_PRODUCTION_READINESS

**Timestamp:** 2026-12-24 · **Baseline:** code `e63201a`, frozen arch `4bec7dd`
Status vocabulary: **READY** · **PARTIAL** · **NOT_READY** · **NOT_VERIFIED**. No fabricated runtime values.

## §4 Component readiness ladder
Columns: Code / Unit / Mock-integ / Real-model / E2E / Accuracy-bench / Prod-ready.

| Component | Code | Unit | Mock | Real | E2E | Acc. | Prod |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| V2 architecture (registry/router/orchestrator) | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Indic Core adapter | ✅ | ➖ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Indic Flex adapter | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| Whisper turbo | ✅ | ➖ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Whisper large-v3 | ✅ | ➖ | ✅ | ❌ | ❌ | ❌ | ❌ |
| SpeechBrain LID | ✅ | ➖ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Rec / speaker / segment language profiling | ✅ | ➖ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Pyannote diarization + fallback | ✅ | ✅(logic) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Speaker-aware chunking | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Local ASR fallback / attempt budget | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Quality validation + wrong-script | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Qwen translation + dedicated-Ollama guard | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Role resolution + V1-compatible roles | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| GPU admission fail-closed | ✅ | ➖ | ✅ | ❌ | ❌ | — | ❌ |
| Model manager / residency | ✅ | ➖ | ➖ | ❌ | ❌ | — | ❌ |
| Benchmark normalization + provenance | ✅ | ➖ | ✅ | — | — | ❌ | — |
| Gemini removal | ✅ | — | — | — | — | — | ✅ |
| Production isolation (V2 dormant) | ✅ | — | — | — | — | — | ✅ |
| Maintenance pause | ✅ | ✅ | ✅ | ✅(real-PG) | ➖ | — | PARTIAL |

✅ done · ❌ not done · ➖ n/a or indirect. Note: no component is **real-model** validated yet — that is the gate.

## §6 Maintenance-mode item status (source-verified, not doc-verified)
| Item | Status | Evidence |
|---|---|---|
| Durable `transcription_paused` setting | IMPLEMENTED | `db.py set_transcription_paused` → settings key 'maintenance' |
| Authorized maintenance controls | IMPLEMENTED | `admin_api.py GET/PUT /admin/api/maintenance` (admin-auth) |
| Worker claim prevention | IMPLEMENTED + real-PG tested | `_NOT_PAUSED` in claim SQL; integration scenarios 2/3 |
| Atomic pause+claim (no race) | IMPLEMENTED + real-PG tested | folded into claim WHERE; concurrency-under-pause scenario |
| Autoscaler pause behaviour | IMPLEMENTED | `jobs.py _autoscaler_loop` demand=0 when paused |
| Graceful in-flight draining | IMPLEMENTED (reflected) | running-untouched scenario; `drained` flag |
| Queue persistence | IMPLEMENTED + real-PG tested | durable-while-paused scenario; Postgres `queued` |
| Admin endpoints (HTTP, auth) | IMPLEMENTED + sandbox-verified | Agent B 2026-12-24: GET/PUT 200 w/ token, **401 without**; pause/resume round-trip |
| Restart durability (app + Postgres) | IMPLEMENTED + sandbox-verified | Agent B: paused+3 queued survived app **and** Postgres restart; workers recovered all 3 on resume |
| Webhook continuity | IMPLEMENTED (design intact) | durable `webhook_events`; not re-tested this round |
| GPU model unloading | NOT_IMPLEMENTED (manual) | rollback plan step 3 is manual (stop ollama-v2) |
| Maintenance observability / backlog monitor | IMPLEMENTED | `maintenance_status()` counts + oldest-queued age + drained |
| Maintenance exit | IMPLEMENTED + tested | resume-FIFO scenario |
| V1 recovery | IMPLEMENTED (requeue) | `requeue_running` + restart-recovery scenario |
| Status field naming | FIXED 2026-12-24 | `paused_at`/`paused_by` → `changed_at`/`changed_by` (truthful after a resume) |
| Admin session survives restart | KNOWN LIMIT (ops) | Agent B: admin must re-login after an app restart to resume — operational, not a data risk |
| **Shipped to shared prod stack** | **NOT_READY** | pause code lives in shared `db.py`/`jobs.py`; needs a V1 deploy to activate (not V2-dormant) |

## §7 Durable recording ingestion status
| Item | Status |
|---|---|
| Production URL type | **Signed URLs** (`exp`+`sig`), not X-Amz |
| Known expiry | **~6 h** (359–375 min / 51,805 jobs) |
| Stable object ref | Probable `<tenant>/<date>/<uuid>.mp3`; **reissue unconfirmed** |
| Authorized refresh | **None on the box** |
| Selected strategy | **Strategy A — download-at-acceptance** (data-driven) |
| Strategy implemented | **NO** (NOT_STARTED) |
| Ingestion during pause | NO (download still at process time) |
| Survives URL expiry | NO (until Strategy A) |
| Survives app/container restart | Partial — V1 already retains downloads (~0.5 GB/day), but not tied to acceptance |
| Checksums / tenant isolation / retention | NOT_IMPLEMENTED |
| Interrupted-download recovery | NOT_IMPLEMENTED |
| SSRF / timeout / max-size | NOT_IMPLEMENTED (assessment only) |
| API compatibility | Maintained (acceptance contract unchanged) |

**Exact remaining blockers before a production pause is safe:** P0-1 (Strategy A) + P0-2 (hardening). Until both land, a pause longer than ~6 h loses waiting audio.

## §8 Queue-durability test coverage (real PostgreSQL)
| Scenario | Covered? | Where |
|---|---|---|
| Job acceptance while paused | ✅ real-PG | scenario 4 |
| Queue persistence after reconnect | ✅ real-PG | durable-while-paused |
| Pause-state persistence | ✅ real-PG | status after pause |
| Simultaneous pause + claim | ✅ real-PG | concurrency-under-pause |
| Graceful worker draining | ✅ real-PG | running-untouched + drained |
| Resume + FIFO backlog | ✅ real-PG | resume scenario |
| Restart recovery (requeue) | ✅ real-PG | requeue scenario |
| Admin endpoints (HTTP) + auth | ✅ sandbox | Agent B 2026-12-24: 200 w/ token, 401 without |
| Full app + Postgres process restart | ✅ sandbox | Agent B 2026-12-24: paused+3 queued survived, recovered on resume |
| Recording ingestion during maintenance | ❌ | Strategy A not built |
| Expired-URL recovery | ❌ | Strategy A not built |
| Interrupted download | ❌ | Strategy A not built |
| Storage exhaustion | ❌ | Strategy A not built |
| Unauthorized maintenance access | ❌ | endpoint is admin-authed; not explicitly tested |
| SSRF protection | ❌ | not built |
| V2 processing of queued jobs | ❌ | needs real-model run |
| Webhook recovery / rollback | ❌ | rollback drill not run |

**Command:** `TEST_DATABASE_URL='<isolated>' python tests/test_maintenance_integration.py` → expect `maintenance integration tests OK — 11 scenarios`. Mocked DB tests are **not** counted as durability proof.

## §18 Migration-step readiness
| Step | Ready? |
|---|---|
| 1 Accuracy validation | NO |
| 2 Maintenance + durability impl | PARTIAL (pause ✅, durability ❌) |
| 3 Isolated queue + rollback tests | PARTIAL (queue ✅, rollback ❌) |
| 4 Approve prod maintenance | NO (user) |
| 5 Pause V1 workers | code READY, not deployed to shared stack |
| 6 Continue accepting + durably preserving | NO (needs P0-1) |
| 7 Drain in-flight | logic READY |
| 8 Release GPU | manual |
| 9 Final readiness checks | NO |
| 10 Migration approval | NO (user) |
| 11 Activate V2 workers | NO (unvalidated) |
| 12 Process accumulated | NO |
| 13 Process new | NO |
| 14 Monitor | NO |
| 15 Retire V1 | NO |

**Safety invariant:** if V2 is not ready within an approved window, V1 resumes and drains the backlog; no accepted recording is discarded. This holds **only once P0-1 (durable ingestion) ships** — otherwise a long pause risks URL expiry.
