# ASR_V2_AGENT_COORDINATION

**Timestamp:** 2026-12-24 · **Baseline:** code `e63201a`, frozen arch `4bec7dd`

Agent A (Mac) coordinates execution order. Agent B (GPU box) executes runtime work under A's supervision. A **cannot** call B directly; coordination is via relayed prompts (below).

## Responsibility matrix

| Task | Owner | Status | Actual progress | Blocker | Dependency | Remaining effort | Expected |
|---|---|---|---|---|---|---|---|
| V2 pipeline source | A | DONE | code-complete @4bec7dd | — | — | 0 | done |
| 47 CPU tests | A | DONE | 47/47 pass 2026-12-24 | — | — | 0 | done |
| Maintenance pause code | A | DONE | @e63201a | — | — | 0 | done |
| Maintenance real-PG tests | B | DONE (core) / re-run pending | 11-scenario pass on prior commit; re-run on e63201a queued | box time | A pushed e63201a | <15 min | next box turn |
| Recording-URL facts | B | DONE | signed, ~6h TTL, no re-sign | — | — | 0 | done |
| Provider facts (retention, reissue) | **user** | OPEN | 2 questions | provider reply | — | email + reply | ext. |
| Durable ingestion (Strategy A) | A | NOT_STARTED | — | provider facts helpful, not blocking | — | ~1–2 dev sessions | after smoke |
| Ingest SSRF/size/timeout | A | NOT_STARTED | assessment doc only | — | pairs with ingestion | ~0.5 session | with ingestion |
| GPU smoke (2–3 calls) | B | QUEUED | idle-gate waiting 18:00 UTC | prod must be idle ≥30 min | 4bec7dd on box | ~20–40 min run | tonight |
| Playground A–E | B | NOT_STARTED | — | runs after smoke | call_1 + playground output | ~1–2 h | tonight/next window |
| Full Malayalam benchmark | B | NOT_STARTED | — | **explicit approval gate** | dataset + engines | hours | on approval |
| Multilingual validation | B | NOT_STARTED | only ml dataset exists | no non-ml data | datasets | unknown | post-ml |
| Overlap-aware talk-stats | A | NOT_STARTED | — | — | — | ~0.5 session | P2 window |
| Dep lock + diar revision pin | A | NOT_STARTED | diar unpinned | — | — | ~0.5 session | P2 window |
| Rollback drill (isolated) | A+B | NOT_STARTED | plan only | needs isolated env | maintenance+ingestion | ~1 session | pre-migration |
| Production monitoring/watchdog | B | PARTIAL | watchdog planned for smoke | — | smoke | with smoke | tonight+ |

## Parallelizable vs sequential

**Can run in parallel now:**
- (A) durable-ingestion + ingest hardening  ‖  (B) tonight's GPU smoke + A–E.
- (A) overlap talk-stats / dep-lock / diar-pin  ‖  (B) any runtime work.

**Must be sequential:**
1. GPU smoke → A–E → (approval) → full benchmark. Accuracy gates everything downstream.
2. Durable ingestion must exist **before** any production transcription pause (else a >6 h pause loses audio).
3. Rollback drill requires maintenance + durable ingestion in place first.
4. Migration (pause→drain→activate) requires: validated accuracy **and** durable ingestion **and** rollback drill **and** explicit approval.

**Who waits on whom:**
- A waits on B for all accuracy/runtime numbers (fills A–E + benchmark docs).
- B waits on A only for pushed commits (already current at e63201a).
- The **user** owns the full-benchmark approval and the production-pause approval; both block the critical path.

**Duplication to avoid:** A must not attempt GPU/real-model work (no GPU on Mac); B must not edit tracked source (ops-only, code flows repo→push→pull). Maintenance tests are authored by A, executed by B — no overlap.

## Next 24-hour execution plan

**Agent A:**
1. Hold durable-ingestion build until tonight's smoke result is in (avoid stacking unproven code), unless the user says build in parallel.
2. Draft the provider email (retention + reissue-from-id) if the user wants it.
3. On B's smoke/A–E report: fill `ASR_V2_PLAYGROUND_COMPARISON.md` + `ASR_V2_RUNTIME_VALIDATION.md` with measured values; update this matrix.

**Agent B (prompt already issued):**
1. Re-run the 11-scenario integration test on `e63201a` (isolated Postgres) → paste stdout.
2. At 18:00 UTC idle window: GPU smoke on `4bec7dd` (2–3 calls) with watchdog; then A–E on call_1; STOP; report measured values. Do **not** start the full benchmark.

## Agent B status request (self-contained — send to the box)
```
Read-only status report for the ASR V2 master audit. Do NOT start new workloads.
Report, with evidence:
- Current task / process, its start time and elapsed time; whether working/waiting/blocked/idle.
- git branch + commit in the sandbox checkout; does it match e63201a?
- Running Docker containers; the source revision baked into the V2 container (if built).
- GPU model, current utilization, used/free VRAM (nvidia-smi); loaded models.
- Idle-gate shell: is it sleeping pre-window or active? current UTC time; last log line.
- Any active benchmark/smoke process; recordings done vs remaining; ETA.
- Current errors/blockers. Production V1 health (uptime, restarts, /healthz, tunnel).
Then STOP. No deploy, no benchmark, no V2 activation.
```
