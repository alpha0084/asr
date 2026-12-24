# Provider clarification — recording URL lifecycle (CANCELLED)

**Status: CANCELLED (2026-12-24).** The "provider" is **Rhymecall**, our own project — not an external
vendor. There is nobody to email. Recording-recovery requirements are now tracked internally in
`RHYMECALL_RECORDING_RECOVERY.md` (intake-side verification + integration). The questions below are kept
only for history; act on the Rhymecall doc instead.
Purpose: confirm the recording-delivery guarantees so we can finalize durable storage/retention.
Our own measurements (14 days, 51,805 jobs) show signed URLs with a ~6 h validity and no
re-sign path on our side — this note asks the provider to confirm/correct that and answer the
retention/reissue questions that determine how long we must store audio ourselves.

---

Subject: Recording URL validity and retention — a few integration questions

Hi [provider contact],

We're hardening how our transcription service ingests the call recordings you deliver, so that
we never lose an accepted recording even during a maintenance window. To size this correctly,
could you confirm the following about the recording download links and the underlying files?

1. **Signed-URL validity period** — what is the exact validity (TTL) of the signed download URLs
   you provide? We currently observe roughly 6 hours; is that the contractual value?
2. **Per-recording variation** — can that validity vary by recording, tenant, or endpoint, or is
   it a single fixed value?
3. **Original retention** — how long is the original recording retained and downloadable at
   source after it is first made available?
4. **Stable identifier retrieval** — can a recording be retrieved using a stable recording
   identifier (e.g. the object path `<tenant>/<date>/<uuid>`), independent of a specific signed URL?
5. **Re-issuing links** — after a signed URL expires, can a new one be generated for the same
   recording (via API or request), and if so how?
6. **Direct object-storage access** — is authorized direct object-storage access (e.g. scoped S3
   credentials or an API) available to us as an alternative to signed URLs?
7. **Independent deletion** — can a recording be deleted at source independently of the signed
   URL's expiry (i.e. could the file be gone before or after the link expires)?

A short note on each would let us finalize our retention and recovery design. Thank you!

[name / team]

---

## Why each question matters (internal)
- **1/2** set the retry deadline inside `recording_store.acquire` (we never retry past expiry).
- **3/7** decide our **local retention floor**: if the origin keeps files long and can re-issue
  links, we can store audio for a shorter window; if not, we must hold it for the full job lifetime.
- **4/5/6** would let us **re-fetch instead of store** — a cheaper durability strategy than keeping
  bytes. Until confirmed, we assume none are available and keep Strategy A (download-at-acceptance).
