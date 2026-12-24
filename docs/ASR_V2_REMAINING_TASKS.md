# ASR_V2_REMAINING_TASKS

**Timestamp:** 2026-12-24 · **Baseline:** `e63201a` (arch frozen @ `4bec7dd`)

Classification: **P0** blocks safe testing / risks data loss · **P1** blocks accuracy validation · **P2** blocks production migration · **P3** optional post-production. Evidence-based; optional features are **not** marked mandatory.

## P0 — safe testing / data-loss risk
| # | Task | Owner | Status | Why P0 | Effort |
|---|---|---|---|---|---|
| P0-1 | Durable recording ingestion (Strategy A: download-at-acceptance → durable store, path on `recordings`, runner resolves local-first) | A | **IMPLEMENTED (flag-gated), real-PG DB tests PENDING box** | ~6 h signed-URL TTL + no re-sign ⇒ a pause/backlog >6 h loses accepted audio. Violates "every accepted request recoverable". | commits 73bcaed/f831b8c; box to run scenarios 12–16 |

**P0-1 design constraints surfaced by Agent B's sandbox restart test (2026-12-24):**
- **Current behaviour is fail-fast:** on resume, the 3 fake-URL jobs went to `error` within ~10 s — a failed download is **not retried**. An expired link today behaves the same way, so a post-pause backlog could be lost quickly. This is the concrete reason Strategy A is P0.
- **Must distinguish transient vs hard failures:** production logged **40 `502 Bad Gateway`** download errors in 14 days. Strategy A must **retry transient failures** (502/timeout/connection-reset) with bounded backoff, and only **reject** on hard, non-retryable responses (404/403/expired-signature).
- **Open decision (user):** on a non-retryable download failure, does the job go to `error` (reject) or stay `queued` for a later attempt/manual re-drive? Recommendation: bounded retry for transient → then `error` with a distinct reason code (`download_failed:<status>`), not silent requeue, so the backlog can't loop forever.
- Download-at-acceptance also removes the TTL race entirely for accepted jobs (audio is captured before the link can expire).
| P0-2 | Ingest hardening: SSRF guard (block private/link-local), download timeout, max-size cap, interrupted-download recovery, checksum | A | **IMPLEMENTED** in `recording_store` (SSRF+redirect-revalidation, timeout, byte-cap, sha256, atomic temp cleanup); retention reaper + capacity accounting remain P2 | Download-at-acceptance fetches attacker-influenceable URLs on the server. | commit 73bcaed |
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
| P2-7 | Scheduled long-horizon re-drive of transient-exhausted acquisitions (persisted next-retry ts, spread across the 6 h TTL) | A | NOT_STARTED | Current: bounded burst within one claim + restart re-claim. Enhancement reduces loss on sustained provider flakiness. | 0.5 session |
| P2-8 | Auto-schedule the retention reaper (daily timer) once capacity numbers are in | A | NOT_STARTED (manual endpoint exists) | Hands-off retention. | small |

**Durable-ingestion review items — status after commits c25fd8f/ef65b26/6462288:** §1 async flow + failure webhooks DONE; §2 dedicated pool + expiry-priority DONE; §3 storage admission DONE (reaper-swept partials); §4 retention reaper + dry-run DONE; §5 fsync/atomic-publish + exists-guard DONE; §6 pinned-IP/anti-rebind/anti-proxy/metadata/IPv6/wall-timeout DONE; §7 retry across restarts DONE (scheduled re-drive = P2-7); §8 durable volume CONFIRMED. Real-PG scenarios 12–17 + real-HTTP = **PENDING box**.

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
