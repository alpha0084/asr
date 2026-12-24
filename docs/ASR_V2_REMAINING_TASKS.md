# ASR_V2_REMAINING_TASKS

**Timestamp:** 2026-12-24 · **Baseline:** `e63201a` (arch frozen @ `4bec7dd`)

Classification: **P0** blocks safe testing / risks data loss · **P1** blocks accuracy validation · **P2** blocks production migration · **P3** optional post-production. Evidence-based; optional features are **not** marked mandatory.

## P0 — safe testing / data-loss risk
| # | Task | Owner | Status | Why P0 | Effort |
|---|---|---|---|---|---|
| P0-1 | Durable recording ingestion (Strategy A: download-at-acceptance → durable store, path on `recordings`, runner resolves local-first) | A | NOT_STARTED | ~6 h signed-URL TTL + no re-sign ⇒ a pause/backlog >6 h loses accepted audio. Violates "every accepted request recoverable". | 1–2 sessions |
| P0-2 | Ingest hardening: SSRF guard (block private/link-local), download timeout, max-size cap, interrupted-download recovery, checksum | A | NOT_STARTED (assessment only: `INGEST_SECURITY_ASSESSMENT.md`) | Download-at-acceptance fetches attacker-influenceable URLs on the server. | 0.5 session, pairs with P0-1 |
| P0-3 | Re-run 11-scenario maintenance integration test on `e63201a` | B | QUEUED | Confirms the fix commit didn't regress; pause core must be green on current HEAD. | <15 min |

## P1 — accuracy validation
| # | Task | Owner | Status | Why P1 | Effort |
|---|---|---|---|---|---|
| P1-1 | Real-model GPU smoke (2–3 calls, `4bec7dd`, watchdog) | B | QUEUED (18:00 UTC idle gate) | First proof the full V2 pipeline runs on real models at all. | 20–40 min run |
| P1-2 | Playground A–E reproduction on call_1 | B | NOT_STARTED | Confirms V2 reproduces the known-good Indic-Core Malayalam result; isolates the first degrading stage. | 1–2 h |
| P1-3 | Full Malayalam benchmark (turbo/large-v3/Core; native WER/CER; forced vs auto LID) | B | NOT_STARTED, **approval-gated** | The accuracy decision for ml→en. | hours (measure RTF in smoke first) |
| P1-4 | Fill measured values into PLAYGROUND_COMPARISON + RUNTIME_VALIDATION | A | BLOCKED on P1-1/2 | Turns "NOT_MEASURED" into evidence. | <0.5 session |

## P2 — production migration
| # | Task | Owner | Status | Why P2 | Effort |
|---|---|---|---|---|---|
| P2-1 | Dependency lock (reproducible V2 image) + pin pyannote/diarization revision | A | NOT_STARTED (diar unpinned) | Reproducible, auditable production image. | 0.5 session |
| P2-2 | Overlap-aware talk statistics + role-based stats | A | NOT_STARTED | Parity with V1 analytics expectations. | 0.5 session |
| P2-3 | Rollback drill in isolated env (V2→V1, no lost jobs) | A+B | NOT_STARTED (plan only) | Rollback must be exercised before trusted. | 1 session |
| P2-4 | Production monitoring/watchdog metrics (before/during/after) | B | PARTIAL (watchdog for smoke) | Prove zero prod impact during maintenance. | with smoke |
| P2-5 | Shadow integration (if required) | A+B | NOT_STARTED | Optional de-risking; decide after A–E. | 1 session if chosen |
| P2-6 | Maintenance mode shipped to shared stack (requires a V1 deploy — pause code is in shared `db.py`/`jobs.py`, not V2-dormant) | A+B | NOT_STARTED | Pause can't be used in prod until the shared stack carries it. | deploy window |

## P3 — optional post-production
| # | Task | Owner | Status | Note |
|---|---|---|---|---|
| P3-1 | IndicTrans2 translation sidecar vs Qwen | A+B | STUB | Only if A–E shows Qwen under-translates vs IndicTrans2. Not a blocker. |
| P3-2 | Whisper-direct translation path | A | STUB | Optional optimization. |
| P3-3 | Multilingual (hi/ta/te/kn/ar) measured support | B | NOT_STARTED | No non-ml datasets exist; planned ≠ measured. Post-ml. |
| P3-4 | Idempotency hardening beyond `save()` upsert | A | KNOWN LIMIT | Document; revisit post-production. |

## Explicitly NOT mandatory blockers (evidence)
- IndicTrans2 / Whisper-direct translation — Qwen is the measured default; switch only if A–E data demands it.
- Multilingual support — no datasets; cannot be a ml-launch blocker.
- Shadow mode — de-risking aid, not required if A–E + benchmark are clean.
