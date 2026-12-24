# ASR_INGESTION_CAPACITY — measured numbers, config, async-exposure evaluation

**Timestamp:** 2026-12-24 · Source: remote GPU agent Decision-9 measurements (prod, read-only).
V2 transcription throughput + backlog clearance remain **NOT_MEASURED**.

## Measured production traffic
| Metric | Value |
|---|---|
| 7-day accepted jobs | 26,561 |
| Mean / peak / p95 hourly arrivals | 158.1 / 973 / 702 (782 active-hours) |
| Mean / peak daily recordings | 3,827 / 5,572 |
| Mean / p95 / max recording size | 257,808 B / 669,600 B / 8,040,960 B |
| Mean / p95 / max duration | 2.15 / 5.58 / 67.01 min |
| Persistent volume | `asr_appdata` @ `/app/data`, 269 GiB total, 31 GiB legacy `_downloads` |
| 14-day retention estimate | 13.8 GB (mean) … 20.1 GB (peak daily) |

Highest 30-day maintenance backlog: 1h 976 · 2h 1,702 · 4h 3,205 · 6h 3,850 · 8h 5,235 recordings.

## Configured defaults (all env-overridable)
| Setting | Default | Basis |
|---|---|---|
| `INGEST_MAX_BYTES` | 50 MiB / download | max observed 8.0 MB → generous headroom (provider to confirm) |
| `INGEST_MAX_STORAGE_BYTES` | 50 GB budget | > 14-day peak estimate (20.1 GB) with margin |
| `INGEST_MIN_FREE_DISK_BYTES` | 50 GiB reserve | large floor on a 269 GiB volume |
| warn / critical | 80% / 90% | observability levels in `storage_status()` |
| `INGEST_RETENTION_DAYS` | 14 | completed-recording retention |
| `INGEST_WORKERS` | 3 | dedicated acquisition threads |

## Capacity math
- **Storage:** worst-case 8h backlog = 5,235 recordings × p95 0.67 MB ≈ **3.5 GB** (≈1.35 GB at mean).
  14-day steady-state ≈ 14–20 GB. Both well under the 50 GB budget and the 50 GiB free reserve on a
  269 GiB volume. Headroom is ample; the budget is a guardrail, not a binding constraint at current traffic.
- **Ingestion throughput:** peak arrival 973/h ≈ 0.27/s. Recordings are small (p95 0.67 MB) → each
  acquisition is sub-second on a healthy link. 3 workers clear even the 8h peak backlog (5,235) in
  **~minutes**, not hours. So the accept→durable window stays far inside the ~6 h URL TTL.
- **V2 transcription throughput / backlog clearance:** **NOT_MEASURED** — depends on GPU RTF, which the
  smoke/benchmark will establish. This gates the *maintenance-window* math, not the durability math.

## Durability assessment (review §1 — CORRECTED)
**Retraction of the earlier overclaim.** A prior report said the no-loss requirement was "met" because
failures are visible. That was wrong: a visible `url_expired` error + "error" webhook prevent *silent*
failure but do **not recover missing audio**. The requirement is recording *preservation*, not merely
failure *visibility*. Corrected analysis below.

**Four distinct states (do not conflate):**
1. *Accepted job metadata* — the `recordings` row exists (durable in Postgres from HTTP 202).
2. *Durably acquired audio* — `ingest_status='done'`, bytes fsync'd on the `appdata` volume.
3. *Recoverable source audio* — not yet stored, but the signed URL is still valid → we can still fetch.
4. *Permanently unrecoverable audio* — URL expired/invalid AND no provider re-sign → **lost**.

**Minimum reliable preservation per failure mode:**
| Failure at/after acceptance | Current V2 behavior | Preserved? |
|---|---|---|
| URL near expiry when accepted | **sync-acquire-at-accept** (opt-in) grabs it before 202; else expiry-first async | Yes if sync-acquire on/fast; else race |
| Provider briefly unavailable | persistent retry across the URL TTL (restart-surviving) | Yes if provider recovers before TTL |
| Provider outage **>** remaining TTL | retries exhaust at the deadline → terminal `url_expired` | **NO — unrecoverable without provider re-sign** |
| Local storage unavailable | storage admission backpressure; rows stay `queued` | Yes if storage returns before TTL; else as above |
| Restart mid-acquisition | `requeue_running` → `queued`; schedule persists | Yes |

**Honest conclusion:** V2 **substantially** closes the window (sync-at-accept → ~0 for the common case;
persistent retry covers transient blips; reconciliation makes any gap *detectable*), but V2 **alone**
cannot guarantee preservation when an outage exceeds the remaining URL lifetime — because the ASR side
has no re-sign / direct-object access.

**Key fact (2026-12-24): recordings live in AWS S3; Rhymecall (our own app) presigns the URLs.** A URL
expiring does NOT delete the S3 object — Rhymecall can regenerate a fresh presigned URL. So
**recoverability is bounded by S3 object retention, not the 6 h URL TTL** — the TTL limits one fetch
attempt, not preservation. This makes even a 24–48 h pause safe *if S3 keeps the objects*. Details +
the exact Rhymecall checks: `RHYMECALL_RECORDING_RECOVERY.md`.

**Minimum mechanisms, in preference order:**
1. **Rhymecall regenerates a presigned URL for the EXISTING ASR job** (S3 object persists) — the real
   zero-loss backstop, bounded only by S3 retention. Needs one approval-gated affordance (optional
   `recording_id` persist, or a refresh-URL-for-job hook) — flagged, NOT built.
2. **Sync-acquire-at-accept** (implemented, opt-in, no contract change) — removes the common-case race.
3. Confirm **S3 lifecycle retention ≥ maintenance+recovery window** — the single gating fact for a safe
   extended pause (investigation #6 in the Rhymecall doc).

We will **not** claim guaranteed zero-loss until (3) is confirmed and (1) wired/approved; durable
ingestion + reconciliation already make any gap **rare and detectable**. (2) shrinks the window to ~0
for the common case.
