# INGEST_SECURITY_ASSESSMENT

**Status:** read-only assessment + remediation PROPOSAL (P2 §7 exception), Dec 2026 @ `a4a161e`. **No code changed.** `backend/pipeline/ingest.py` is **shared with the live V1 service** (`backend/pipeline/runner.py` calls `resolve_input`), so these gaps are a **current production exposure**, not dormant-V2 only. Any fix here touches production and needs **separate explicit approval** before modification/deploy.

## Scope
`resolve_input()` (`ingest.py:9-30`) → `_download()` (`ingest.py:33-58`). The recording `src` is attacker-influenced (a URL submitted via the public Tasks API).

## Findings (verified, file:line)
1. **SSRF — no destination validation (HIGH).** `urllib.request.urlopen(Request(url))` (`ingest.py:47-49`) fetches any `http(s)` URL with no host allowlist and no blocking of private/loopback/link-local ranges. A submitted URL like `http://169.254.169.254/latest/meta-data/…` (cloud metadata), `http://127.0.0.1:…`, or `http://10./172.16./192.168.` reaches internal services and the response is written to disk (and later decoded/transcribed), i.e. an exfiltration/той SSRF primitive on the box.
2. **Redirect SSRF amplifier (HIGH).** `urllib` follows 3xx automatically with no re-validation (`ingest.py:49`); a public URL can 302 to an internal address, bypassing any host check done only on the original URL.
3. **No network timeout (MEDIUM, availability).** `urlopen(req)` has no `timeout=` (`ingest.py:49`); a slow/hung server blocks a worker thread indefinitely (slowloris) — can stall the shared V1 worker pool.
4. **No max download size / disk guard (MEDIUM).** The read loop writes 1 MB chunks until EOF (`ingest.py:50-51`); no byte cap, no free-disk check → disk-fill DoS; duration is only known after the full file lands.
5. **No content-type / magic-byte validation (LOW).** Bytes go straight to ffmpeg; ffmpeg is the only guard.
6. **Dedup cache collision (LOW).** `dest` is the URL basename (`ingest.py:38-39`); two different recordings sharing a basename (`audio.wav`) collide and the second silently reuses the first's bytes (cross-content, potentially cross-tenant).
7. **Download dir unbounded (LOW).** `DOWNLOAD_DIR` cached files are never TTL/size-bounded.

## Proposed minimal remediation (NOT applied — needs approval; shared with V1)
Keep the change small and behavior-preserving for legitimate presigned-S3/HTTPS inputs:
1. **SSRF guard:** resolve the host to IPs and reject private/loopback/link-local/metadata ranges (`ipaddress` stdlib); enforce an optional allowlist (`INGEST_ALLOWED_HOSTS`); apply the same check on every redirect hop (custom `HTTPRedirectHandler` that re-validates the target, or `requests` with manual redirect handling). Default-deny private ranges.
2. **Timeout:** `urlopen(req, timeout=INGEST_TIMEOUT_S)` (default ~30s), raise a structured download error.
3. **Size cap:** stop + error past `INGEST_MAX_MB` (default e.g. 500) using the running byte count and, if present, the `Content-Length` header; check free disk before starting.
4. **Dedup fix:** key the cache on a hash of the full URL (or URL path incl. a short digest), not just the basename.
5. Optional: lightweight content-type/extension sanity before ffmpeg; a TTL/size sweep for `DOWNLOAD_DIR`.

All thresholds via env, defaults conservative. **Because this edits a V1-shared module, it must be validated against real presigned-S3 production URLs and approved separately before any deploy** — it is NOT part of the frozen V2 validation baseline.

## Recommendation
Treat #1–#3 (SSRF + redirects + timeout) as the priority production hardening, scheduled as its own approved change (not bundled with V2 validation). V2's own use of `resolve_input` inherits the fix automatically once applied.
