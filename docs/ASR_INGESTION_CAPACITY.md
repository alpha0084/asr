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

## Async-exposure evaluation (review §5)
**Architecture:** HTTP 202 is returned at acceptance, BEFORE durable acquisition — so the recording
is durable only from `ingest_status='done'`, not at 202. We do **not** claim durability at 202.

**Is the residual accept→durable window acceptably controlled?** The controls:
- **Dedicated ingestion pool** — keeps acquiring during a transcription pause / GPU stall / backlog.
- **Expiry-first scheduling** — soonest-expiring URLs acquired first.
- **Persistent retry** across the full URL TTL (not a one-shot burst), surviving restarts.
- **Storage admission** — backpressure instead of disk exhaustion.
- **Visible failure reporting** — permanent/expired failures become `status='error'` + "error" webhook.

**Conclusion:** at measured traffic (peak 973/h, worst 8h backlog 5,235) the window is **minutes**,
vs a ~6 h TTL — the "every accepted recording remains recoverable" requirement is met **without a
public-API contract change**, provided (a) ingestion workers run, (b) storage admits, (c) the URL is
still valid when received. Irreducible residuals — a URL already at/near expiry when accepted, an
ingestion outage longer than the TTL, or storage exhaustion — surface as **visible** `url_expired`/
error states (+ webhook), never silent loss.

**If stricter "durable at HTTP 202" is ever required** (not currently requested), the minimum contract
change would be either synchronous acquisition before 202 (adds request latency + couples accept to
provider availability) or a two-phase accept (202 now + a later `recording.durable` webhook). **Not
implemented — flagged for approval; the public API contract is unchanged.**
