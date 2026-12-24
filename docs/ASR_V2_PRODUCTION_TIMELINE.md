# ASR_V2_PRODUCTION_TIMELINE

**Timestamp:** 2026-12-24 · **Baseline:** `e63201a` (arch `4bec7dd`)

Durations are session/elapsed estimates, not percentages. Where a measured time exists it is noted; RTF/benchmark durations are explicitly unknown until the smoke measures them.

## Critical path (dependency-ordered)

```
P1-1 GPU smoke ──▶ P1-2 A–E ──▶ [USER: benchmark approval] ──▶ P1-3 full benchmark ──▶ accuracy verdict
                                                                                           │
P0-1 durable ingestion ‖ P0-2 hardening  (parallel with the accuracy track) ──────────────┤
                                                                                           ▼
                                      P2-3 rollback drill ──▶ [USER: migration approval] ──▶ migration (pause→drain→activate→drain backlog)
```

The **accuracy track** (P1-1→P1-2→approval→P1-3) and the **durability track** (P0-1‖P0-2) run in parallel; the critical path is whichever finishes later **plus** rollback drill + migration. Today, the accuracy track dominates because P1-3 is approval- and RTF-gated and could expose accuracy fixes.

## Per-task estimates

| Task | Best | Expected | Worst | Agent | Depends on | Acceptance criteria |
|---|---|---|---|---|---|---|
| P0-3 re-run maint test | 10 min | 15 min | 1 box window | B | e63201a pushed | "11 scenarios OK" exit 0 on e63201a |
| P1-1 GPU smoke | 20 min | 40 min | several nights (idle gate keeps failing in prod hours) | B | prod idle ≥30 min | 2–3 calls produce native + English + roles; measured RTF/VRAM; zero prod impact |
| P1-2 A–E | 1 h | 2 h | 1–2 nights | B | P1-1 | V2 native transcript ≈ playground on call_1; first degrading stage identified |
| P0-1 durable ingestion | 1 session | 2 sessions | 3 (provider complications) | A | (provider facts help) | accepted recording's audio survives URL expiry + app/container restart; checksum; tenant-isolated |
| P0-2 ingest hardening | 0.5 session | 1 session | 1.5 | A | with P0-1 | SSRF blocked, timeout + size cap enforced, interrupted download recovers |
| P1-3 full benchmark | — | hours (RTF×56 calls ×N engines) | 1–2 days | B | user approval + measured RTF | native WER/CER per engine; accuracy decision recorded |
| P2-3 rollback drill | 1 session | 1 session | 2 | A+B | maintenance + P0-1 | V2→V1 switch loses no job; backlog drains under V1 |
| P2-1/2 dep-lock/talk-stats | 0.5 ea | 1 session total | 2 | A | — | reproducible image; overlap stats match V1 contract |
| Migration | 1 window | 1 window | 2 (rollback) | A+B | ALL above + approvals | accumulated + new recordings processed by V2; stable |

## Production ETAs

**These are validation-milestone estimates, not an accuracy promise. No production date can be fixed before P1-3 reports accuracy.**

- **Earliest possible:** gated by (a) tonight's idle window actually opening, (b) A–E showing no material degradation, (c) a clean benchmark with no accuracy fixes, (d) durable ingestion landing in parallel, (e) prompt approvals. If all break favourably, a **validated, migration-ready** state is ~**several days to ~1.5 weeks** out; a cautious production cut-over would follow a short stability watch.
- **Expected:** idle windows and an approval cycle, plus likely 1 accuracy-tuning iteration after A–E/benchmark, plus durable-ingestion + rollback drill ⇒ **~2–4 weeks** to a confident migration.
- **Conservative:** repeated idle-gate misses, an accuracy gap requiring real fixes (chunking/LID/translation), provider delays on durability facts, and a cautious stability period ⇒ **~5–8 weeks**.

## Assumptions & what would move each date
- Mac agent available on demand; GPU box only safe to use in off-peak idle windows (historically after ~15:00 UTC).
- Production traffic continues; smoke/benchmark must not run in busy hours.
- **The dominant uncertainty is accuracy** — if A–E/benchmark expose degradation, add one or more tuning cycles (VAD-style chunking vs 25 s fixed cut; SpeechBrain vs Core LID; Qwen vs IndicTrans2). That risk is why no firm date is promised.
- Approvals (benchmark, production pause, migration) are user-owned and on the critical path.

## Missing information that blocks a reliable date
1. Measured V2 RTF and peak VRAM (from P1-1) — sizes the benchmark and migration windows.
2. A–E accuracy delta vs playground — determines whether tuning cycles are needed.
3. Provider retention + reissue facts — determines durable-ingestion scope.
4. Benchmark approval timing — user-owned.
