# ASR_V2_MASTER_STATUS — Single Source of Truth

**Report timestamp:** 2026-12-24
**Code baseline (HEAD, feat/asr-v2):** `e63201a` — in sync with `origin/feat/asr-v2` (0 ahead / 0 behind)
**Frozen architecture under validation:** `4bec7dd` (V2 ASR pipeline is **byte-identical** between `4bec7dd` and `e63201a` — verified: `git diff 4bec7dd..e63201a` touches only `db.py`, `jobs.py`, `admin_api.py`, tests, docs)
**Evidence basis:** live git inspection, 47-test CPU run, source greps, Agent-B reports relayed in-session. No fabricated runtime/accuracy values.

---

## Executive summary (plain language)

ASR V2 is **code-complete and CPU-test-green**, but it is **not runtime-validated**. Every component exists in source, 47 automated tests pass, Gemini is gone from V2, and the live V1 service is unaffected by the V2 pipeline. The maintenance-pause feature is implemented and now **proven on real PostgreSQL** by Agent B (11-scenario integration test). What does **not** yet exist: a single real-model GPU run of the V2 pipeline, any accuracy measurement, confirmation that V2 reproduces the known-good playground Malayalam result, and the durable recording-ingestion that must precede any production pause. **The single biggest blocker is that accuracy is entirely unmeasured** — we cannot set a production date on an unvalidated model. A production date is therefore **not yet dateable**; the earliest *validation* milestone depends on tonight's idle-gated GPU smoke.

---

## Agent A (Mac development agent) — status

**Currently:** Not executing a long-running task at report time. Just completed and pushed the maintenance-mode workstream and this audit. Active branch `feat/asr-v2` @ `e63201a`, clean working tree (only untracked `finetune/`, unrelated).

**Completed since last report:**
- Durable maintenance pause (`ecec353`): pause folded into claim SQL (race-free), `transcription_paused`/`set_transcription_paused`/`maintenance_status` helpers, autoscaler pause guard, `GET/PUT /admin/api/maintenance`.
- Bug fix (`ee616be`): `_now()` is text, not a datetime — caught by Agent B's real-PG run.
- Expanded real-PG integration harness (`e63201a`): 11 scenarios (stage pause, FIFO order, running-untouched, concurrency no-loss/no-dup, concurrency-under-pause, requeue recovery).
- This audit + 5 status docs.

**Remaining for Agent A (code):** durable recording ingestion (Strategy A, download-at-acceptance) + ingest security hardening; overlap-aware talk-stats; dependency lock/model-revision pinning; wiring to fill the A–E / benchmark docs from Agent B's measured values.

**Blockers:** durable-ingestion build is gated on 2 provider facts (origin retention; can a link be reissued from the recording id) — these go to the recording provider, not Agent B. Not blocking the pause core.

**Dependency on Agent B:** all runtime/accuracy evidence (smoke, A–E, benchmark, VRAM/RTF) comes only from the box.

## Agent B (remote GPU agent) — status

**Direct contact:** Agent A **cannot** call Agent B directly. Status below is from Agent B's in-session reports; a fresh self-contained status-request prompt is in `ASR_V2_AGENT_COORDINATION.md` §"Agent B status request".

**Last confirmed (this session):**
- **Maintenance pause fully validated on `e63201a`** (2026-12-24): 11-scenario integration test exit 0; admin endpoints 200 with token / 401 without, pause→resume round-trip; **app + Postgres restart** with paused+3 queued jobs surviving and recovered on resume. Isolated sandbox (no GPU/internet/prod settings), removed after; V1 healthy.
- Status snapshot 06:48 UTC: V2 idle; idle-gate `gate.sh` PID 403992 **sleeping** until 18:00 UTC (gives up 02:00 UTC); sandbox clean @ `e63201a`; V2 image still built from `c2cda15` (rebuilds from `4bec7dd` tonight); no V2 containers running; RTX 5090 1% util, 14.8 GB free, V1 Qwen 7B loaded. V1 up 25.5 h, 0 restarts, 599 jobs/last-hour 0 failures, tunnel clean.
- Produced the recording-URL facts: links are **signed, ~6 h TTL** (359–375 min across 51,805 jobs/14 days), **no re-sign credential on the box**, probable stable object path `<tenant>/<date>/<uuid>.mp3` (unconfirmed reissue), origin retention **unknown** (404s ambiguous).
- Idle-gate shell running for the **18:00 UTC** smoke window (expected behaviour: sleeps, no output until the window opens; check-only, will not auto-run Experiment B).

**In progress / queued on the box:** the re-run of the expanded 11-scenario test on `e63201a`; the 18:00 UTC idle-gated GPU smoke (2–3 calls) + playground A–E on `4bec7dd`.

**Not started on the box:** any real-model V2 run, A–E, full benchmark, multilingual validation.

---

## Completed work (evidence-backed)

| Area | Status | Evidence |
|---|---|---|
| V2 engine abstraction (base/registry/capabilities) | CODE + UNIT | `engines/asr/{base,registry}.py`; `test_router` 6/6 |
| Indic Core adapter | CODE, NOT real-model-run in V2 | `engines/asr/indic_core.py`; registered via runner import (`4bec7dd`) |
| Indic Flex adapter | CODE only | `indic_core.py` (flex variant); never validated |
| Whisper turbo / large-v3 adapters | CODE | `engines/asr/whisper_engine.py` |
| SpeechBrain LID + language profiling (rec/speaker/segment) | CODE | `engines/language/*`; routing in `runner_v2.py` |
| Pyannote diarization + graceful fallback | CODE + logic-test | `engines/speaker/diarization.py`; no invented roles |
| Speaker-aware chunking | CODE + UNIT | `pipeline/speaker_chunker.py`; `test_chunker` 8/8 |
| Local ASR fallback / attempt budget | CODE + UNIT | `V2_MAX_ASR_ATTEMPTS`; `test_router` |
| Quality validation + wrong-script detect | CODE + UNIT | `quality_validator.py`; `test_quality_validator` 13/13 |
| Qwen translation via dedicated Ollama guard | CODE + UNIT | `engines/_env.py require_v2_ollama`; `test_env_ollama_guard` 6/6 |
| Role resolution + **V1-compatible** roles serialization | CODE + CONTRACT TEST | `runner_v2._v1_roles` + `speaker_roles`; `test_runner_v2_integration` 14/14 |
| GPU admission fail-closed | CODE, NOT runtime-verified | `infrastructure/gpu_scheduler.py` (`FAIL_OPEN` default false) |
| Model manager / residency / perf | CODE | `infrastructure/{model_manager,perf}.py` |
| Benchmark normalization + provenance | CODE | `benchmarks/metrics.py`, `asr_bench.py`, `pipeline_bench.py` |
| Gemini removal from V2 | VERIFIED | grep: no gemini/genai refs in `engines/`+`runner_v2` |
| Production isolation (V2 pipeline dormant) | VERIFIED | `git diff origin/development..origin/feat/asr-v2`: V1 hot files `server.py`/`public.py`/`runner.py`/`pipeline/jobs.py` identical |
| Maintenance pause (durable, race-free) | CODE + **REAL-PG + SANDBOX-APP VERIFIED** | `db.py`/`jobs.py`/`admin_api.py`; Agent B 2026-12-24: 11-scenario pass **+ admin endpoints (200/401) + app&Postgres restart durability** |
| 47 CPU tests | PASS (Mac, 2026-12-24) | `.venv` pytest: `47 passed` |

## Durable ingestion — review round 3: 4 reproduced defects + persistent retry (2026-12-24, 319b47d/c72c84e)
Fixed all four defects the remote agent reproduced on d255d52, each with a regression test:
**(1)** requeue-failed left jobs unclaimable → `requeue_failed` is now ingest-aware (durable→done,
re-acquirable→queued, legacy→plain); **(2)** truncated download accepted → Content-Length validated,
short body = incomplete_read; **(3)** mid-stream reset/EOF not retried → now caught as transient,
partial temp removed, never appended; **(4)** temporary DNS failure → now `dns_failure` (transient),
SSRF stays permanent. Added **persistent long-horizon retry** (§2): short in-claim burst + DB
reschedule (`next_attempt_at`, capped jittered backoff) across the URL TTL, restart-surviving, no
thread held; terminal only past the acquisition deadline. Added **automatic retention** (§3, opt-in,
advisory-lock single-owner) and **capacity-based defaults** (§4: 50 MiB/download, 50 GB budget, 50 GiB
reserve, 80/90% levels). **§5 async-exposure evaluated** (`ASR_INGESTION_CAPACITY.md`): at measured
traffic the accept→durable window is minutes vs a 6 h TTL → no-loss met without an API-contract change;
irreducible residuals surface as visible errors. Tests: recording_store 20 offline + real-HTTP;
real-PG scenarios now 19. 48/48 CPU tests pass.

## Durable ingestion — review-remediation round 2 (2026-12-24, commits c25fd8f/ef65b26/6462288)
Addressed the implementation-review items: **§6 SSRF** now pins the connection to a validated public
IP (closes TOCTOU/DNS-rebinding), ignores env proxies, blocks the metadata endpoint + IPv6 ULA,
re-validates every redirect, and adds a whole-download wall-clock timeout; **§5 crash-consistency**
fsyncs + atomically publishes before marking done, with a transcribe-time file-exists fallback;
**§2 starvation** fixed via a DEDICATED ingestion thread pool (expiry-first ordering) separate from
transcription; **§1 visibility** permanent ingest failures now emit the "error" webhook; **§3 storage**
admission backpressure (free-disk reserve + optional cap) with `GET /admin/api/ingest/storage`;
**§4 retention** reaper with dry-run + stats at `POST /admin/api/ingest/reap`; **§8** confirmed
`data/` → durable `appdata` Docker volume; **§1** classified as asynchronous durable ingestion
(durable from set_ingest_result('done'), not at HTTP 202). Tests: 16 offline primitive checks +
real-HTTP e2e; real-PG scenarios now 17 (adds reaper). All 48 CPU tests pass.

## Durable ingestion (Strategy A) — progress 2026-12-24
Approved for immediate parallel build. Implemented flag-gated (`V2_DURABLE_INGEST`, default off; V1/`4bec7dd` untouched) in three reviewable commits: `73bcaed` acquisition primitive (SSRF/redirect/size/timeout/checksum + transient-vs-permanent bounded-retry respecting URL TTL), `f831b8c` DB lifecycle + `claim_ingest` (pause-independent) + audio-ready transcribe gate + acceptance wiring + autoscaler, and the tests/docs commit. **Validated:** 12 offline unit checks + real-HTTP end-to-end on Mac. **Pending box:** real-PG DB scenarios 12–16; full flag-on run against the real provider. Design: `ASR_DURABLE_INGESTION.md`. Open: provider facts (`PROVIDER_CLARIFICATION_DRAFT.md`, awaiting send auth), retention reaper + capacity (P2), Decision-9 capacity measurements (box).

## Work in progress (actually executing)
- **Agent B:** idle-gate shell waiting for the 18:00 UTC window; pending re-run of the 11-scenario test on `e63201a`.
- **Agent A:** none long-running at report time (audit just completed).

## Pending work (mandatory before production)
See `ASR_V2_REMAINING_TASKS.md` for the P0–P3 classification. Headlines:
- **Real-model GPU smoke** + **playground A–E reproduction** (P1 — accuracy gate).
- **Full Malayalam benchmark** vs Whisper turbo/large-v3/Core (P1, approval-gated).
- **Durable recording ingestion (Strategy A)** + ingest SSRF/size/timeout hardening (P0 — data-loss risk before any pause).
- Dependency lock + diarization revision pin; overlap-aware talk-stats; rollback drill; production monitoring/watchdog metrics (P2).

## Blockers
- **Accuracy unmeasured (P1, top blocker)** — no real-model run has happened; idle gate failed in production hours, queued for 18:00 UTC.
- **Recording durability (P0)** — ~6 h signed-URL TTL + no re-sign means a long pause loses waiting audio until download-at-acceptance ships. 2 provider facts open.
- **Coordination** — Agent A cannot query Agent B live; depends on relayed reports.

## Final verdict
| Question | Answer |
|---|---|
| V2 code-complete? | **YES** (all components in source; 47 tests green) |
| V2 GPU-validated? | **NO** (no real-model run yet) |
| Indic Core accuracy verified? | **NO** (NOT_MEASURED) |
| Malayalam→English quality verified? | **NO** |
| Multilingual routing verified? | **NO** (code only; only ml dataset exists) |
| Maintenance mode implemented? | **YES** (code + real-PG tested) |
| Recording durability verified? | **NO** (Strategy A selected, not built) |
| Queue safe during maintenance? | **PARTIAL** — pause/claim/drain proven on real PG; but audio not durable yet |
| Can V2 process accumulated recordings? | **NO** (unvalidated pipeline + no durable ingestion) |
| V2 production-ready? | **NO** |
| Single biggest blocker? | **Unmeasured accuracy** (closely followed by recording durability) |
| Realistic go-live? | **Not yet dateable** — see `ASR_V2_PRODUCTION_TIMELINE.md`; earliest validation milestone hinges on tonight's smoke |
