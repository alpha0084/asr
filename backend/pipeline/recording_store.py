"""Durable recording acquisition (Strategy A, spec §5/§6/§7).

Capture a recording to durable local storage the moment it is accepted — before its signed URL
(~6 h TTL, no re-sign) can expire — so a maintenance pause or backlog can never outlive the link
and lose accepted audio. This is the acquisition PRIMITIVE: SSRF-hardened, size-capped, timed-out,
checksummed download with failure classification and bounded retry. It does NOT touch the DB or the
queue (jobs.py wires it in); that separation keeps it unit-testable without network.

Security posture (stdlib only, no new deps):
- scheme restricted to http/https; no proxies honored (http.client direct — env proxies ignored);
- the host is DNS-resolved to a PUBLIC address and the connection is PINNED to that exact IP
  (http.client subclass), while TLS still validates the certificate against the original hostname
  (SNI). This closes the validate-then-reconnect TOCTOU and DNS-rebinding: urllib never re-resolves.
- every redirect hop is followed MANUALLY and independently re-resolved/re-pinned/re-validated;
- IPv4 and IPv6 private/loopback/link-local/reserved/multicast/ULA are rejected (covers the cloud
  metadata endpoint 169.254.169.254 and fd00::/8);
- streaming read with a hard byte cap (abort mid-stream) + a per-op socket timeout + a whole-download
  WALL-CLOCK timeout (a slow-loris trickle can't hold a worker forever);
- audio is published atomically: temp file is fsync'd, renamed into place, and the directory fsync'd,
  so ingest_status='done' is only ever set after the bytes are durably on disk.
`INGEST_ALLOW_PRIVATE_HOSTS` relaxes the IP checks for isolated loopback tests ONLY — never in prod.

The network opener / sleep / RNG are injectable so acquire() runs deterministically in tests with no
real HTTP, no real waiting, and reproducible jitter.
"""
import hashlib
import http.client
import ipaddress
import os
import shutil
import socket
import ssl
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlparse

from .. import config

TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}   # incl. request-timeout(408) + server-error(500)
_REDIRECT_CODES = {301, 302, 303, 307, 308}


class SSRFError(Exception):
    """A URL/host is PERMANENTLY prohibited (bad scheme, or resolves to a non-public address)."""


class DNSError(Exception):
    """DNS resolution failed TEMPORARILY (e.g. EAI_AGAIN) — retryable, NOT a security rejection."""


class AcquireResult:
    """Outcome of an acquisition attempt sequence. `ok` → path+sha256+bytes are set."""
    def __init__(self, ok, *, path=None, sha256=None, nbytes=0, reason=None,
                 detail=None, attempts=0, transient=False):
        self.ok = ok
        self.path = path
        self.sha256 = sha256
        self.nbytes = nbytes
        self.reason = reason
        self.detail = detail
        self.attempts = attempts
        self.transient = transient

    def as_dict(self):
        return {"ok": self.ok, "path": str(self.path) if self.path else None,
                "sha256": self.sha256, "bytes": self.nbytes, "reason": self.reason,
                "detail": self.detail, "attempts": self.attempts, "transient": self.transient}


# ---------------------------------------------------------------- storage admission
def _dir_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


import threading as _threading

_store_cache = {"at": -1e9, "bytes": None}
_acct_lock = _threading.Lock()
_reserved = 0            # in-flight downloads, each reserves one worst-case per_download
_added_since_walk = 0    # ACTUAL bytes landed since the last store walk (fixes stale under-counting)


def reserve_download():
    """Call before starting a download so concurrent admissions account for it immediately."""
    global _reserved
    with _acct_lock:
        _reserved += 1


def release_download(nbytes: int = 0, ok: bool = False):
    """Call when a download finishes; on success its bytes count against the budget at once (no
    waiting for the next cache walk — this is what prevented the budget overrun under load)."""
    global _reserved, _added_since_walk
    with _acct_lock:
        _reserved = max(0, _reserved - 1)
        if ok and nbytes:
            _added_since_walk += nbytes


def _store_bytes_cached(root: Path) -> int:
    """Store-size walk, cached for INGEST_STORE_WALK_CACHE_S so the per-claim check stays cheap. The
    walk counts everything on disk, so reset the added-since-walk delta when it refreshes."""
    global _added_since_walk
    now = time.monotonic()
    if _store_cache["bytes"] is None or now - _store_cache["at"] > config.INGEST_STORE_WALK_CACHE_S:
        _store_cache["bytes"] = _dir_bytes(root)
        _store_cache["at"] = now
        with _acct_lock:
            _added_since_walk = 0
    return _store_cache["bytes"]


def storage_status(root=None, *, count_store_bytes: bool = False) -> dict:
    """Disk + capacity view for admission + observability. `admit` is False under free-disk or
    budget pressure. `level` ∈ ok|warn|critical from the configured thresholds. `count_store_bytes`
    uses the cached store walk to enforce the INGEST_MAX_STORAGE_BYTES budget."""
    root = Path(root or config.RECORDING_STORE_DIR)
    probe = root                                          # disk_usage needs an existing path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    du = shutil.disk_usage(str(probe))
    reserve = config.INGEST_MIN_FREE_DISK_BYTES
    per_download = config.INGEST_MAX_BYTES
    cap = config.INGEST_MAX_STORAGE_BYTES
    with _acct_lock:
        reserved_n = _reserved
        added = _added_since_walk
    # account for in-flight reservations + THIS prospective download (worst-case per_download each)
    inflight_reserve = (reserved_n + 1) * per_download
    admit, reason = True, ""
    if du.free - inflight_reserve < reserve:
        admit, reason = False, f"free {du.free} - {inflight_reserve} (in-flight+1) < reserve {reserve}"
    store_bytes = None
    used_pct = None
    if count_store_bytes and cap > 0:
        # current usage = last walk + actual bytes landed since (no stale under-count)
        store_bytes = _store_bytes_cached(root) + added
        used_pct = round(store_bytes / cap * 100, 1)
        if store_bytes + inflight_reserve > cap:
            admit, reason = False, f"store {store_bytes} + {inflight_reserve} (in-flight+1) > budget {cap}"
    level = "ok"
    if used_pct is not None:
        if used_pct >= config.INGEST_STORAGE_CRIT_PCT:
            level = "critical"
        elif used_pct >= config.INGEST_STORAGE_WARN_PCT:
            level = "warn"
    return {"admit": admit, "reason": reason, "level": level, "disk_total": du.total,
            "disk_free": du.free, "reserve": reserve, "store_cap": cap, "store_bytes": store_bytes,
            "store_used_pct": used_pct, "per_download_max": per_download,
            "warn_pct": config.INGEST_STORAGE_WARN_PCT, "crit_pct": config.INGEST_STORAGE_CRIT_PCT}


# ---------------------------------------------------------------- retention / cleanup
def reap(*, dry_run: bool = True, retention_days: int | None = None, now=None) -> dict:
    """Delete audio no longer needed: (a) terminal recordings older than retention (via the DB
    safety-boundary query — never a pending/running/recoverable job), (b) ORPHAN files on disk with
    no matching DB row, (c) stale partial '.part' downloads. dry_run=True reports what WOULD go
    without touching anything. Returns observable stats.

    Concurrency-safe (fixes the stress-test data loss): reap holds the Postgres advisory lock for its
    whole run, so manual and automatic cleanup are mutually exclusive and single-owner; and the disk
    sweep NEVER touches a file younger than INGEST_REAP_GRACE_S, protecting in-flight '.part' downloads
    and just-published audio whose DB local_path write is still in flight. Active jobs are additionally
    excluded by the candidate query, and the transcribe exists-guard tolerates a reaped file."""
    from .. import db
    days = config.INGEST_RETENTION_DAYS if retention_days is None else retention_days
    now = now or datetime.now(timezone.utc)
    cutoff = (now - _timedelta_days(days)).isoformat()
    root = Path(config.RECORDING_STORE_DIR)
    stats = {"dry_run": dry_run, "retention_days": days, "cutoff": cutoff,
             "retained_deleted": 0, "retained_bytes": 0, "orphans_deleted": 0,
             "orphans_bytes": 0, "partials_deleted": 0, "skipped_young": 0, "errors": 0,
             "examples": []}

    # single-owner: hold the advisory lock for the whole run (manual AND automatic go through here)
    lock_conn = None if dry_run else db.acquire_reap_lock()
    if not dry_run and lock_conn is None:
        return {**stats, "skipped": "another cleanup already holds the reap lock"}
    grace_cutoff = time.time() - config.INGEST_REAP_GRACE_S
    try:
        _reap_body(db, root, cutoff, grace_cutoff, dry_run, stats)
    finally:
        if lock_conn is not None:
            lock_conn.close()                      # release the advisory lock
    return stats


def _reap_body(db, root, cutoff, grace_cutoff, dry_run, stats):
    # (a) retention: terminal + aged-out recordings. Deletion is ATOMICALLY re-validated (reap_claim)
    # so a job that becomes active/retryable AFTER candidate selection is never deleted out from under.
    for row in db.ingest_reap_candidates(cutoff):
        p = row.get("local_path")
        try:
            size = Path(p).stat().st_size if p and Path(p).exists() else 0
        except OSError:
            size = 0
        if dry_run:
            stats["retained_deleted"] += 1
            stats["retained_bytes"] += size
            if len(stats["examples"]) < 10:
                stats["examples"].append({"id": row["id"], "path": p, "bytes": size})
            continue
        # atomic: only unlink if the row is STILL eligible at delete time (re-checked in SQL)
        if not db.reap_claim(row["id"], cutoff):
            stats["skipped_reactivated"] = stats.get("skipped_reactivated", 0) + 1
            continue
        stats["retained_deleted"] += 1
        stats["retained_bytes"] += size
        try:
            if p and Path(p).exists():
                Path(p).unlink()
        except OSError:
            stats["errors"] += 1

    # (b)/(c) disk sweep: orphan files (no DB row references them) + stale partials — NEVER a file
    # younger than the grace window, and NEVER a '.part' owned by a currently-RUNNING acquisition
    # (active temp, protected regardless of age). known_local_paths()/running fetched fresh here.
    if root.exists():
        live = db.known_local_paths()
        running = db.running_ingest_ids()
        for f in root.rglob("*"):
            try:
                if not f.is_file():
                    continue
                if f.name.endswith(".part"):
                    owner = f.name.split(".")[1] if f.name.count(".") >= 2 else None
                    if owner in running:               # active download — protect regardless of age
                        stats["skipped_active_part"] = stats.get("skipped_active_part", 0) + 1
                        continue
                try:
                    if f.stat().st_mtime > grace_cutoff:   # too young to safely delete
                        stats["skipped_young"] += 1
                        continue
                except OSError:
                    continue
                if f.name.endswith(".part"):
                    stats["partials_deleted"] += 1
                    if not dry_run:
                        f.unlink(missing_ok=True)
                    continue
                if str(f) not in live:
                    try:
                        size = f.stat().st_size
                    except OSError:
                        size = 0
                    stats["orphans_deleted"] += 1
                    stats["orphans_bytes"] += size
                    if not dry_run:
                        f.unlink(missing_ok=True)
            except OSError:
                stats["errors"] += 1


def _timedelta_days(days):
    from datetime import timedelta
    return timedelta(days=days)


# ---------------------------------------------------------------- URL expiry
def parse_url_expiry(url: str) -> datetime | None:
    """Best-effort absolute expiry of a signed URL (tz-aware UTC), or None if unknown."""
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
_EXTRA_BLOCKED = [
    ipaddress.ip_network("100.64.0.0/10"),    # CGNAT / shared address space (RFC6598) — not always is_private
    ipaddress.ip_network("192.0.0.0/24"),     # IETF protocol assignments
    ipaddress.ip_network("::ffff:0:0/96"),    # IPv4-mapped IPv6 (avoid bypass via mapping)
]


def _ip_is_public(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str.split("%")[0])   # strip scope id
    except ValueError:
        return False
    if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
            or ip.is_multicast or ip.is_unspecified):
        return False
    return not any(ip in net for net in _EXTRA_BLOCKED)


def _resolve_and_validate(host: str, port: int) -> str:
    """Resolve `host` and return a single address to connect to. Raises SSRFError (PERMANENT) for a
    non-public address, DNSError (TRANSIENT) if resolution itself fails. Prefers IPv4 for a stable pin."""
    if not host:
        raise SSRFError("empty host")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise DNSError(f"dns resolution failed: {e}")   # temporary → retryable, NOT ssrf
    addrs = [info[4][0] for info in infos]
    if not addrs:
        raise DNSError("no addresses resolved")
    if not config.INGEST_ALLOW_PRIVATE_HOSTS:
        for a in addrs:
            if not _ip_is_public(a):
                raise SSRFError(f"host resolves to non-public address {a}")   # permanent
    # pin one address; prefer IPv4 for connection stability
    v4 = [a for a in addrs if ":" not in a]
    return (v4 or addrs)[0]


def _preflight(url: str):
    """Validate scheme + resolve/validate host. Raises SSRFError (permanent) or DNSError (transient)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise SSRFError(f"scheme not allowed: {p.scheme or '(none)'}")
    _resolve_and_validate(p.hostname or "", p.port or (443 if p.scheme == "https" else 80))


# ---------------------------------------------------------------- pinned-IP opener (no proxies)
class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, ip, **kw):
        super().__init__(host, **kw)
        self._ip = ip
        self._retained_sock = None       # survives http.client clearing self.sock (Connection: close)

    def connect(self):
        self.sock = socket.create_connection((self._ip, self.port), self.timeout)
        self._retained_sock = self.sock


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, ip, **kw):
        super().__init__(host, **kw)
        self._ip = ip
        self._retained_sock = None

    def connect(self):
        sock = socket.create_connection((self._ip, self.port), self.timeout)
        # validate the cert against the real hostname (SNI), but stay connected to the pinned IP
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        self._retained_sock = self.sock  # the wrapped TLS socket; shutdown works on it too


class _DeadlineResponse:
    """Wraps an http.client response + its connection + a watchdog timer. The timer closes the socket
    at the HARD deadline, so a blocked getresponse()/read() raises instead of hanging forever. Delegates
    .status/.getheader/.read; close() cancels the timer and shuts the connection. `deadline_fired()`
    reports whether the watchdog tripped — the caller MUST check it before treating a forced EOF (e.g.
    a no-Content-Length body whose read() returned b'' because we shut the socket) as success."""
    def __init__(self, resp, conn, timer, expired):
        self._resp, self._conn, self._timer, self._expired = resp, conn, timer, expired
        self.status = getattr(resp, "status", 200)

    def getheader(self, name, default=None):
        return self._resp.getheader(name, default)

    def read(self, n=-1):
        return self._resp.read(n)

    def deadline_fired(self) -> bool:
        return self._expired.is_set()

    def close(self):
        try:
            self._timer.cancel()
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass


def _pinned_opener(url: str, timeout: float):
    """Open `url` with NO auto-redirect and NO proxy, pinned to a validated public IP, under a HARD
    end-to-end deadline (a watchdog closes the socket at INGEST_ATTEMPT_DEADLINE_S). Returns a
    _DeadlineResponse. Raises SSRFError / DNSError / OSError / http.client.HTTPException."""
    import threading
    p = urlparse(url)
    host, scheme = p.hostname, p.scheme
    port = p.port or (443 if scheme == "https" else 80)
    ip = _resolve_and_validate(host, port)
    path = p.path or "/"
    if p.query:
        path += "?" + p.query
    deadline = config.INGEST_ATTEMPT_DEADLINE_S
    # connect/op socket timeout is the min of the read timeout and the hard deadline
    sock_timeout = min(timeout, deadline) if deadline else timeout
    if scheme == "https":
        conn = _PinnedHTTPSConnection(host, ip, port=port, timeout=sock_timeout,
                                      context=ssl.create_default_context())
    else:
        conn = _PinnedHTTPConnection(host, ip, port=port, timeout=sock_timeout)
    # Arm the watchdog BEFORE request/getresponse so hung headers are cut too; it stays armed through
    # the body read and is cancelled by _DeadlineResponse.close() when the caller is done. The timer
    # SETS `expired` before shutting the socket, so a forced EOF can't be mistaken for success.
    expired = threading.Event()
    timer = threading.Timer(deadline, _on_deadline, args=(conn, expired)) if deadline else None
    if timer:
        timer.daemon = True
        timer.start()
    try:
        conn.request("GET", path, headers={"User-Agent": "asr-ingest/1.0", "Host": host})
        resp = conn.getresponse()
    except Exception:
        if timer:
            timer.cancel()
        conn.close()
        raise
    return _DeadlineResponse(resp, conn, timer, expired) if timer else resp


def _on_deadline(conn, expired):
    expired.set()                        # flag FIRST, then interrupt — so the reader can't publish
    _force_shutdown(conn)


def _force_shutdown(conn):
    """Interrupt a BLOCKED socket read at the deadline. conn.close() alone does NOT unblock a thread
    stuck in recv() — socket.shutdown(SHUT_RDWR) does (Box-verified). Use the RETAINED socket captured
    at connect, because http.client sets conn.sock=None after reading Connection:close / HTTP/1.0
    headers (then a trickling body would hang undetectably). Works for the wrapped TLS socket too.
    Guard AttributeError (never connected) and OSError (already closed/not connected)."""
    try:
        sock = getattr(conn, "_retained_sock", None) or getattr(conn, "sock", None)
        if sock is not None:
            sock.shutdown(socket.SHUT_RDWR)
    except (OSError, AttributeError):
        pass


def _safe_close(resp):
    try:
        if resp is not None and hasattr(resp, "close"):
            resp.close()
    except Exception:
        pass


def _classify_http(code: int) -> tuple[str, bool]:
    if code in TRANSIENT_HTTP:
        return f"http_{code}", True
    if code == 403:
        return "http_403_unauthorized", False
    if code == 401:
        return "http_401_unauthorized", False
    if code == 404:
        return "http_404_not_found", False
    return f"http_{code}", False


def _attempt_once(url, dest_dir, job_id, opener) -> AcquireResult:
    """One acquisition attempt through up to INGEST_MAX_REDIRECTS manual, re-validated hops."""
    current = url
    attempt_started = time.monotonic()                    # wall budget spans connect AND read
    for _hop in range(config.INGEST_MAX_REDIRECTS + 1):
        if time.monotonic() - attempt_started > config.INGEST_WALL_TIMEOUT:
            return AcquireResult(False, reason="read_timeout",
                                 detail="wall timeout before response", transient=True)
        try:                                              # SSRF = permanent, DNS = transient (defect 4)
            _preflight(current)
        except SSRFError as e:
            return AcquireResult(False, reason="ssrf_rejected", detail=str(e), transient=False)
        except DNSError as e:
            return AcquireResult(False, reason="dns_failure", detail=str(e), transient=True)
        try:
            resp = opener(current, config.INGEST_READ_TIMEOUT)
        except SSRFError as e:
            return AcquireResult(False, reason="ssrf_rejected", detail=str(e), transient=False)
        except DNSError as e:
            return AcquireResult(False, reason="dns_failure", detail=str(e), transient=True)
        except socket.timeout:
            return AcquireResult(False, reason="connect_timeout", detail="socket timeout", transient=True)
        except (ConnectionResetError, ConnectionError) as e:
            return AcquireResult(False, reason="connection_reset", detail=str(e), transient=True)
        except http.client.HTTPException as e:            # BadStatusLine / malformed response
            return AcquireResult(False, reason="malformed_response",
                                 detail=f"{type(e).__name__}: {e}", transient=True)
        except OSError as e:
            return AcquireResult(False, reason="network_error", detail=str(e), transient=True)

        status = int(getattr(resp, "status", 200) or 200)
        if status in _REDIRECT_CODES:
            loc = resp.getheader("Location") if hasattr(resp, "getheader") else None
            _safe_close(resp)                             # cancel the watchdog before the next hop
            if not loc:
                return AcquireResult(False, reason="redirect_rejected",
                                     detail="3xx without Location", transient=False)
            current = urljoin(current, loc)
            continue
        if status >= 400:
            _safe_close(resp)
            reason, transient = _classify_http(status)
            return AcquireResult(False, reason=reason, detail=f"HTTP {status}", transient=transient)

        # expected size from Content-Length (when present + not chunked) — for completeness checks.
        expected = None
        cl = resp.getheader("Content-Length") if hasattr(resp, "getheader") else None
        enc = (resp.getheader("Transfer-Encoding") if hasattr(resp, "getheader") else None) or ""
        if cl is not None and "chunked" not in enc.lower():
            try:
                expected = int(cl)
            except (TypeError, ValueError):
                expected = None

        # 2xx → stream to a NEW temp file (never appended) under the byte cap + wall timeout.
        try:                                              # folder creation can fail transiently (defect 4)
            Path(dest_dir).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            _safe_close(resp)
            return AcquireResult(False, reason="fs_error", detail=f"mkdir: {e}", transient=True)
        tmp = Path(dest_dir) / f".{job_id}.{uuid.uuid4().hex}.part"
        sha = hashlib.sha256()
        total = 0
        try:
            with open(tmp, "wb") as f:
                while True:
                    if time.monotonic() - attempt_started > config.INGEST_WALL_TIMEOUT:
                        return AcquireResult(False, reason="read_timeout",
                                             detail="whole-download wall timeout", transient=True)
                    try:
                        chunk = resp.read(1 << 20)
                    except socket.timeout:
                        return AcquireResult(False, reason="read_timeout",
                                             detail="timeout mid-stream", transient=True)
                    except http.client.IncompleteRead as e:
                        # premature EOF on a chunked / CL response (defects 2+3)
                        return AcquireResult(False, reason="incomplete_read",
                                             detail=f"IncompleteRead: {e}", transient=True)
                    except (ConnectionResetError, ConnectionError) as e:
                        return AcquireResult(False, reason="connection_reset",
                                             detail=f"mid-stream: {e}", transient=True)
                    except http.client.HTTPException as e:
                        return AcquireResult(False, reason="malformed_response",
                                             detail=f"mid-stream {type(e).__name__}: {e}", transient=True)
                    except OSError as e:
                        return AcquireResult(False, reason="network_error",
                                             detail=f"mid-stream read: {e}", transient=True)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > config.INGEST_MAX_BYTES:
                        return AcquireResult(False, reason="oversize",
                                             detail=f">{config.INGEST_MAX_BYTES} bytes", transient=False)
                    sha.update(chunk)
                    try:
                        f.write(chunk)
                    except OSError as e:                  # disk full / FS failure mid-write → retryable
                        return AcquireResult(False, reason="disk_error",
                                             detail=f"write: {e}", transient=True)
                try:
                    f.flush()
                    os.fsync(f.fileno())                  # bytes durable before we publish
                except OSError as e:
                    return AcquireResult(False, reason="disk_error",
                                         detail=f"fsync: {e}", transient=True)
            # DEADLINE/COMPLETION race: if the watchdog fired, read() may have returned b'' (forced
            # EOF) on a no-Content-Length body — that is NOT a complete download. Check the flag
            # BEFORE any success path and discard the partial. (transient → retried)
            if getattr(resp, "deadline_fired", lambda: False)():
                return AcquireResult(False, reason="read_timeout",
                                     detail="deadline fired mid-body (forced EOF)", transient=True)
            if total == 0:
                return AcquireResult(False, reason="empty_file", detail="0 bytes", transient=False)
            # completeness: a short body vs advertised Content-Length is a truncated download (defect 2)
            if expected is not None and total != expected:
                return AcquireResult(False, reason="incomplete_read",
                                     detail=f"got {total} of {expected} bytes", transient=True)
            name = Path(unquote(urlparse(url).path)).name or "recording"
            final = Path(dest_dir) / f"{job_id}_{name}"
            try:
                os.replace(tmp, final)                    # atomic publish
            except OSError as e:                          # rename/permission failure → retryable (defect 4)
                return AcquireResult(False, reason="fs_error", detail=f"rename: {e}", transient=True)
            tmp = None
            try:                                          # fsync the directory entry too
                dfd = os.open(str(dest_dir), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass                                      # best-effort (not all FS/platforms)
            return AcquireResult(True, path=final, sha256=sha.hexdigest(), nbytes=total)
        finally:
            _safe_close(resp)                             # cancel the watchdog + close the socket
            if tmp is not None and Path(tmp).exists():
                Path(tmp).unlink(missing_ok=True)
    return AcquireResult(False, reason="too_many_redirects",
                         detail=f">{config.INGEST_MAX_REDIRECTS}", transient=False)


def _backoff_seconds(attempt: int, rng, cap: float | None = None) -> float:
    """Exponential backoff with full jitter, capped. `attempt` is 1-based."""
    cap = config.INGEST_BACKOFF_CAP if cap is None else cap
    raw = min(cap, config.INGEST_BACKOFF_BASE ** attempt)
    return rng.uniform(0, raw)


def next_retry_interval(cumulative_attempts: int, rng) -> float:
    """DB-reschedule interval for persistent long-horizon retry: exponential in the cumulative
    attempt count, full-jitter, capped at INGEST_RETRY_MAX_INTERVAL. Used across the URL TTL window
    without holding a worker thread."""
    raw = min(config.INGEST_RETRY_MAX_INTERVAL, config.INGEST_BACKOFF_BASE ** cumulative_attempts)
    return rng.uniform(raw / 2, raw)      # jittered, but never trivially small


def acquire(url: str, dest_dir, job_id: str, *, remaining_ttl_s: float | None = None,
            opener=_pinned_opener, sleep=time.sleep, rng=None,
            max_retries: int | None = None, backoff_cap: float | None = None) -> AcquireResult:
    """Acquire `url` into `dest_dir` as `<job_id>_<name>`, with bounded retry on transient failures.

    - Permanent failures (401/403/404/oversize/ssrf/expired/redirect) fail fast — no retry.
    - Transient failures (timeouts, resets, 429/502/503/504) retry with exponential full-jitter
      backoff up to INGEST_MAX_RETRIES, NEVER sleeping past the URL's remaining TTL.
    - Pre-flight: an already-expired URL fails fast with `url_expired`, zero attempts.
    Returns AcquireResult; the caller persists reason/attempts and decides queue disposition.
    """
    import random
    rng = rng or random.Random(job_id)      # seeded by job_id → reproducible, no global RNG

    if remaining_ttl_s is not None and remaining_ttl_s <= 0:
        return AcquireResult(False, reason="url_expired", detail="URL already expired",
                             transient=False, attempts=0)

    max_retries = config.INGEST_MAX_RETRIES if max_retries is None else max_retries
    attempts = 0
    deadline = (time.monotonic() + remaining_ttl_s) if remaining_ttl_s is not None else None
    last = AcquireResult(False, reason="not_attempted")
    while attempts <= max_retries:
        attempts += 1
        last = _attempt_once(url, dest_dir, job_id, opener)
        last.attempts = attempts
        if last.ok or not last.transient:
            return last
        if attempts > max_retries:
            break
        wait = _backoff_seconds(attempts, rng, backoff_cap)
        if deadline is not None and (time.monotonic() + wait) >= deadline:
            last.detail = f"{last.detail}; stopped: backoff would pass URL expiry"
            break
        sleep(wait)
    return last
