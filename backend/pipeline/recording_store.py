"""Durable recording acquisition (Strategy A, spec §5/§6/§7).

Capture a recording to durable local storage the moment it is accepted — before its signed URL
(~6 h TTL, no re-sign) can expire — so a maintenance pause or backlog can never outlive the link
and lose accepted audio. This module is the acquisition PRIMITIVE: SSRF-guarded, size-capped,
timed-out, checksummed download with failure classification and bounded retry. It does NOT touch
the DB or the queue (jobs.py wires it in); that separation keeps it unit-testable without network.

Security posture (urllib-only, no new deps):
- scheme restricted to http/https;
- every host (initial + each redirect hop) is DNS-resolved and rejected if ANY resolved address
  is private/loopback/link-local/reserved/multicast (unless INGEST_ALLOW_PRIVATE_HOSTS — tests only);
- redirects are followed MANUALLY (auto-redirect disabled) up to a cap, re-validating each hop;
- streaming read with a hard byte cap (abort mid-stream on oversize);
- a single socket timeout governs connect+read (urllib limitation; documented).
Residual: a TOCTOU gap exists between DNS validation and urllib's own resolve. Acceptable for a
first version against a known provider; a pinned-IP opener is the future hardening.

The network opener, sleep and RNG are injectable so acquire() can be driven deterministically in
tests with no real HTTP, no real waiting, and reproducible jitter.
"""
import hashlib
import ipaddress
import socket
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlparse

from .. import config

# Failure reason codes (persisted verbatim so an operator can see WHY a job didn't acquire).
TRANSIENT_HTTP = {429, 502, 503, 504}

# These classify as retryable; everything else is permanent (fail fast, don't loop forever).
_TRANSIENT_REASONS = {
    "connect_timeout", "read_timeout", "connection_reset",
    "http_429", "http_502", "http_503", "http_504",
}


class AcquireResult:
    """Outcome of an acquisition attempt sequence. `ok` → path+sha256+bytes are set."""
    def __init__(self, ok, *, path=None, sha256=None, nbytes=0, reason=None,
                 detail=None, attempts=0, transient=False):
        self.ok = ok
        self.path = path
        self.sha256 = sha256
        self.nbytes = nbytes
        self.reason = reason              # None on success, else a reason code above
        self.detail = detail              # human-readable context
        self.attempts = attempts
        self.transient = transient        # last failure was transient (exhausted retries)

    def as_dict(self):
        return {"ok": self.ok, "path": str(self.path) if self.path else None,
                "sha256": self.sha256, "bytes": self.nbytes, "reason": self.reason,
                "detail": self.detail, "attempts": self.attempts, "transient": self.transient}


# ---------------------------------------------------------------- URL expiry
def parse_url_expiry(url: str) -> datetime | None:
    """Best-effort absolute expiry of a signed URL (tz-aware UTC), or None if unknown.

    Handles the provider's `exp=<epoch>` plus common S3 forms (`Expires=<epoch>`,
    `X-Amz-Date` + `X-Amz-Expires`). Returns None rather than guessing when absent."""
    q = parse_qs(urlparse(url).query)

    def _first_int(key):
        v = q.get(key) or q.get(key.lower()) or q.get(key.upper())
        if not v:
            return None
        try:
            return int(v[0])
        except (ValueError, TypeError):
            return None

    for key in ("exp", "Expires"):
        epoch = _first_int(key)
        if epoch:
            return datetime.fromtimestamp(epoch, tz=timezone.utc)

    amz_date = (q.get("X-Amz-Date") or [None])[0]
    amz_exp = _first_int("X-Amz-Expires")
    if amz_date and amz_exp:
        try:
            base = datetime.strptime(amz_date, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            return datetime.fromtimestamp(base.timestamp() + amz_exp, tz=timezone.utc)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------- SSRF guard
def _host_is_safe(host: str) -> tuple[bool, str]:
    """True iff `host` resolves ONLY to public, routable addresses. Fail-closed on resolve error."""
    if config.INGEST_ALLOW_PRIVATE_HOSTS:
        return True, ""
    if not host:
        return False, "empty host"
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        return False, f"dns resolution failed: {e}"
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr.split("%")[0])  # strip scope id
        except ValueError:
            return False, f"unparseable address {addr}"
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            return False, f"host resolves to non-public address {ip}"
    return True, ""


def _validate_url(url: str) -> tuple[bool, str]:
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        return False, f"scheme not allowed: {p.scheme or '(none)'}"
    ok, why = _host_is_safe(p.hostname or "")
    return ok, why


# ---------------------------------------------------------------- default network opener
def _default_opener(url: str, timeout: float):
    """Open `url` WITHOUT following redirects. Returns an http.client.HTTPResponse-like object
    exposing .status, .headers, .read(n). Raises urllib.error.HTTPError for >=400."""
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": "asr-ingest/1.0"})
    return opener.open(req, timeout=timeout)


def _classify_http(code: int) -> tuple[str, bool]:
    if code in TRANSIENT_HTTP:
        return f"http_{code}", True
    if code in (401, 403):
        return "http_403_unauthorized" if code == 403 else "http_401_unauthorized", False
    if code == 404:
        return "http_404_not_found", False
    return f"http_{code}", False


def _attempt_once(url, dest_dir, job_id, opener) -> AcquireResult:
    """One acquisition attempt through up to INGEST_MAX_REDIRECTS manual, re-validated hops."""
    current = url
    for _hop in range(config.INGEST_MAX_REDIRECTS + 1):
        ok, why = _validate_url(current)
        if not ok:
            return AcquireResult(False, reason="ssrf_rejected", detail=why, transient=False)
        try:
            resp = opener(current, config.INGEST_READ_TIMEOUT)
        except urllib.error.HTTPError as e:
            # Redirect (handler returns None → urllib raises HTTPError for 3xx here).
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers.get("Location") if e.headers else None
                if not loc:
                    return AcquireResult(False, reason="redirect_rejected",
                                         detail="3xx without Location", transient=False)
                current = urljoin(current, loc)
                continue
            reason, transient = _classify_http(e.code)
            return AcquireResult(False, reason=reason, detail=f"HTTP {e.code}", transient=transient)
        except socket.timeout:
            return AcquireResult(False, reason="read_timeout", detail="socket timeout", transient=True)
        except urllib.error.URLError as e:
            r = getattr(e, "reason", e)
            if isinstance(r, socket.timeout):
                return AcquireResult(False, reason="connect_timeout", detail=str(r), transient=True)
            if isinstance(r, ConnectionResetError):
                return AcquireResult(False, reason="connection_reset", detail=str(r), transient=True)
            return AcquireResult(False, reason="network_error", detail=str(r), transient=True)

        # Got a 2xx response — stream it to a temp file under the byte cap, checksumming as we go.
        status = getattr(resp, "status", 200) or 200
        if status >= 400:
            reason, transient = _classify_http(status)
            return AcquireResult(False, reason=reason, detail=f"HTTP {status}", transient=transient)
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        tmp = Path(dest_dir) / f".{job_id}.{uuid.uuid4().hex}.part"
        sha = hashlib.sha256()
        total = 0
        try:
            with open(tmp, "wb") as f:
                while True:
                    try:
                        chunk = resp.read(1 << 20)
                    except socket.timeout:
                        return AcquireResult(False, reason="read_timeout",
                                             detail="timeout mid-stream", transient=True)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > config.INGEST_MAX_BYTES:
                        return AcquireResult(False, reason="oversize",
                                             detail=f">{config.INGEST_MAX_BYTES} bytes", transient=False)
                    sha.update(chunk)
                    f.write(chunk)
            if total == 0:
                return AcquireResult(False, reason="empty_file", detail="0 bytes", transient=False)
            name = Path(unquote(urlparse(url).path)).name or "recording"
            final = Path(dest_dir) / f"{job_id}_{name}"
            tmp.replace(final)
            tmp = None
            return AcquireResult(True, path=final, sha256=sha.hexdigest(), nbytes=total)
        finally:
            if tmp is not None and Path(tmp).exists():
                Path(tmp).unlink(missing_ok=True)
    return AcquireResult(False, reason="too_many_redirects",
                         detail=f">{config.INGEST_MAX_REDIRECTS}", transient=False)


def _backoff_seconds(attempt: int, rng) -> float:
    """Exponential backoff with full jitter, capped. `attempt` is 1-based."""
    raw = min(config.INGEST_BACKOFF_CAP, config.INGEST_BACKOFF_BASE ** attempt)
    return rng.uniform(0, raw)   # full jitter


def acquire(url: str, dest_dir, job_id: str, *, remaining_ttl_s: float | None = None,
            opener=_default_opener, sleep=time.sleep, rng=None) -> AcquireResult:
    """Acquire `url` into `dest_dir` as `<job_id>_<name>`, with bounded retry on transient failures.

    - Permanent failures (403/404/oversize/ssrf/expired) fail fast, no retry.
    - Transient failures (timeouts, resets, 429/502/503/504) retry with exponential full-jitter
      backoff up to INGEST_MAX_RETRIES, and NEVER sleep past the URL's remaining TTL (a retry that
      can't complete before expiry is pointless and risks losing the window).
    - Pre-flight: if the URL is already expired, fail fast with `url_expired` (no attempt).
    Returns AcquireResult; the caller persists reason/attempts and decides queue disposition.
    """
    import random
    rng = rng or random.Random(job_id)   # seeded by job_id → reproducible, no global RNG

    if remaining_ttl_s is not None and remaining_ttl_s <= 0:
        return AcquireResult(False, reason="url_expired", detail="URL already expired",
                             transient=False, attempts=0)

    attempts = 0
    deadline = (time.monotonic() + remaining_ttl_s) if remaining_ttl_s is not None else None
    last = AcquireResult(False, reason="not_attempted")
    while attempts <= config.INGEST_MAX_RETRIES:
        attempts += 1
        last = _attempt_once(url, dest_dir, job_id, opener)
        last.attempts = attempts
        if last.ok or not last.transient:
            return last
        if attempts > config.INGEST_MAX_RETRIES:
            break
        wait = _backoff_seconds(attempts, rng)
        if deadline is not None and (time.monotonic() + wait) >= deadline:
            last.detail = f"{last.detail}; stopped: backoff would pass URL expiry"
            break
        sleep(wait)
    return last
