# RHYMECALL_RECORDING_RECOVERY — S3-backed recovery for zero recording loss

**Timestamp:** 2026-12-24. **Supersedes** the external-provider email (cancelled). The recording source
is **AWS S3**; **Rhymecall** (our own app, the sole ASR client) uploads call recordings to S3 and sends
**presigned URLs** to `asr.cnits.co`.

## The key fact that changes everything
A presigned URL expiring (~6 h) does **NOT** delete the S3 object. As long as the object exists and
Rhymecall retains S3 permissions, Rhymecall can **generate a fresh presigned URL** for the same object.
Therefore **recoverability is bounded by S3 object retention, not by the URL TTL.** The 6 h TTL only
limits a *single fetch attempt*; it does not imply recording loss. This makes even an extended (24–48 h)
transcription pause safe for preservation — provided (a) S3 lifecycle rules don't delete objects within
the maintenance+recovery window, and (b) Rhymecall can regenerate a URL for an existing ASR job.

## Required investigation (verify in the Rhymecall repo — not checked out here; NestJS+Mongoose, stage-only)
1. **Permanent identifier at submit** — does the ASR submission already carry a permanent recording id /
   call UUID / CDR id? (Check the ASR-submit call in Rhymecall and the ASR `create_job`/submit contract.)
2. **Persisted with the ASR job** — is that identifier stored against the ASR job on the Rhymecall side
   (recording→asr_job_id mapping in Mongo)?
3. **S3 object key resolvable** — can Rhymecall resolve the S3 bucket+key from that identifier?
   (Observed key shape `<tenant>/<date>/<uuid>.mp3`.)
4. **Fresh-URL generation exists** — does Rhymecall already have code to presign an S3 object (the same
   call it uses at submit)? Re-presigning an existing key is typically the same `getSignedUrl` call.
5. **Retry without duplicate ASR jobs** — can a failed transcription be retried by refreshing the URL on
   the **existing** ASR job id, rather than submitting a new job? (We must NOT create duplicate jobs.)
6. **S3 lifecycle rules** — are there lifecycle/expiry rules that could delete recordings during the
   maintenance+recovery period? This is the ONE thing that could still cause true loss — confirm the
   retention comfortably exceeds any pause window (target ≥ several days).

## Recovery design (minimum integration; reuse existing identifiers/APIs)
For an **expired URL with no durable local audio**, the minimum path is: **Rhymecall regenerates a fresh
presigned URL for the existing ASR job** — no new job, no duplicate, no AWS creds on the ASR server.

Two options (both reuse existing mechanisms; neither adds AWS access to ASR):
- **A — Rhymecall-driven (no ASR API change):** ASR already emits the **"error" webhook** on a terminal
  acquisition failure. Rhymecall listens, regenerates the URL for that job's recording, and re-drives it.
  The only requirement to avoid a duplicate job is an ASR affordance to **refresh the source URL of an
  existing job id** — which today would need a small endpoint (**approval required**, see below). If
  Rhymecall instead resubmits, ASR must **dedupe by recording id** to keep one job.
- **B — ASR-pull (needs the identifier + an outbound call):** if ASR persists the `recording_id`, on a
  near-deadline transient failure ASR calls a Rhymecall endpoint `GET /recordings/:id/signed-url` and
  continues on the SAME job. Keeps everything on the existing ASR job id.

Both need **one** of: an additive optional `recording_id` on the ASR submission, OR an ASR "refresh
URL for job" affordance. **Both are flagged for approval — NOT built** (the directive forbids new
endpoints / API-contract changes without approval). ASR-side readiness is otherwise complete.

## Maintenance-readiness conclusion
**Verified S3 retention + URL regeneration CAN satisfy zero-loss during an extended pause**, because the
object (not the URL) is the source of truth. Conditions to confirm before pausing:
1. S3 lifecycle retention ≥ the maintenance+recovery window (investigation #6) — **the gating fact.**
2. A regeneration path for an existing job (option A or B) exists or is approved+wired.
3. Durable ingestion + reconciliation (already built) catch and report any gap.
Until #1 and #2 are confirmed, we rely on durable ingestion + sync-acquire-at-accept to make loss rare
and **detectable** (reconciliation), and we do **not** claim guaranteed zero-loss.

## ASR-side readiness (already implemented)
- Error webhook on terminal acquisition failure; reconcile + monitor endpoints; durable acquisition +
  persistent retry + sync-acquire-at-accept. Pending (approval-gated): persist optional `recording_id`
  + the refresh-URL affordance.
