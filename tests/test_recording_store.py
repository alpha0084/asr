"""Unit tests for the durable recording acquisition primitive (offline — no real HTTP/sleep)."""
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("INGEST_ALLOW_PRIVATE_HOSTS", "false")
from backend import config  # noqa: E402
from backend.pipeline import recording_store as rs  # noqa: E402

# ---- fake network (new opener contract: returns a response with .status/.getheader/.read) ----
class _FakeResp:
    def __init__(self, data=b"", status=200, headers=None):
        self._data = data
        self.status = status
        self.headers = headers or {}
        self._pos = 0

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, n=-1):
        if self._pos >= len(self._data):
            return b""
        chunk = self._data[self._pos:self._pos + (len(self._data) if n < 0 else n)]
        self._pos += len(chunk)
        return chunk


def _ok_opener(payload=b"AUDIODATA"):
    return lambda url, timeout: _FakeResp(payload)


def _http_error_opener(code):
    return lambda url, timeout: _FakeResp(b"", code)


def _flaky_opener(fail_times, code=502, payload=b"AUDIO"):
    state = {"n": 0}
    def opener(url, timeout):
        if state["n"] < fail_times:
            state["n"] += 1
            return _FakeResp(b"", code)
        return _FakeResp(payload)
    return opener


def _redirect_opener(target, payload=b"REDIRECTED"):
    state = {"n": 0}
    def opener(url, timeout):
        if state["n"] == 0:
            state["n"] += 1
            return _FakeResp(b"", 302, {"Location": target})
        return _FakeResp(payload)
    return opener


class _RaiseOnReadResp:
    """A 2xx response whose body read raises mid-stream (connection reset / incomplete)."""
    def __init__(self, exc, status=200, headers=None):
        self.status = status
        self.headers = headers or {}
        self._exc = exc

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, n=-1):
        raise self._exc


def _midstream_fail_opener(exc, fail_times, payload=b"GOODAUDIO"):
    state = {"n": 0}
    def opener(url, timeout):
        if state["n"] < fail_times:
            state["n"] += 1
            return _RaiseOnReadResp(exc)
        return _FakeResp(payload)
    return opener


NOSLEEP = lambda s: None
RNG = random.Random(42)
GOOD = "https://provider.example.com/path/rec.mp3?exp=9999999999&sig=abc"


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _install_fake_dns():
    """Offline resolver: literal IPs pass through (so loopback stays loopback → rejected);
    any hostname resolves to a fixed PUBLIC IP (so the known provider host passes the guard)."""
    import ipaddress
    def fake(host, *a, **k):
        port = a[0] if a else 0                       # preserve port so real connections still work
        try:
            ip = str(ipaddress.ip_address(host))      # literal → keep it (incl. 127.0.0.1)
        except ValueError:
            ip = "93.184.216.34"                      # hostname → public
        return [(2, 1, 6, "", (ip, port or 0))]
    rs.socket.getaddrinfo = fake


def main(tmp):
    _install_fake_dns()
    # 1: happy path → ok + checksum + bytes
    r = rs.acquire(GOOD, tmp, "job1", opener=_ok_opener(b"HELLO"), sleep=NOSLEEP, rng=RNG)
    check(r.ok and r.nbytes == 5 and r.sha256 and r.attempts == 1, f"1 happy: {r.as_dict()}")
    check(Path(r.path).exists(), "1 file written")

    # 2: permanent 404 → fail fast, no retry
    r = rs.acquire(GOOD, tmp, "job2", opener=_http_error_opener(404), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "http_404_not_found" and r.attempts == 1, f"2 404: {r.as_dict()}")

    # 3: permanent 403 → fail fast
    r = rs.acquire(GOOD, tmp, "job3", opener=_http_error_opener(403), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "http_403_unauthorized" and r.attempts == 1, f"3 403: {r.as_dict()}")

    # 4: transient 502 then success → retried, ok
    r = rs.acquire(GOOD, tmp, "job4", opener=_flaky_opener(2, 502), sleep=NOSLEEP, rng=RNG)
    check(r.ok and r.attempts == 3, f"4 retry-then-ok: {r.as_dict()}")

    # 5: transient forever → exhaust retries, transient flag set
    r = rs.acquire(GOOD, tmp, "job5", opener=_http_error_opener(503), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "http_503" and r.transient
          and r.attempts == config.INGEST_MAX_RETRIES + 1, f"5 exhaust: {r.as_dict()}")

    # 6: oversize → aborted mid-stream, permanent
    big = b"x" * (config.INGEST_MAX_BYTES + 10)
    r = rs.acquire(GOOD, tmp, "job6", opener=_ok_opener(big), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "oversize", f"6 oversize: {r.as_dict()}")

    # 7: SSRF — private host rejected (ALLOW_PRIVATE off)
    r = rs.acquire("http://127.0.0.1/rec.mp3", tmp, "job7", opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "ssrf_rejected", f"7 ssrf loopback: {r.as_dict()}")

    # 8: SSRF — non-http scheme rejected
    r = rs.acquire("file:///etc/passwd", tmp, "job8", opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "ssrf_rejected", f"8 scheme: {r.as_dict()}")

    # 9: already-expired URL → fail fast url_expired, zero attempts
    r = rs.acquire(GOOD, tmp, "job9", remaining_ttl_s=-1, opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "url_expired" and r.attempts == 0, f"9 expired: {r.as_dict()}")

    # 10: backoff never sleeps past the remaining TTL (deadline stops retries)
    slept = []
    r = rs.acquire(GOOD, tmp, "job10", remaining_ttl_s=0.0001,
                   opener=_http_error_opener(502), sleep=lambda s: slept.append(s), rng=RNG)
    check((not r.ok) and r.transient and "URL expiry" in (r.detail or ""), f"10 ttl-cap: {r.as_dict()}")

    # 11: URL expiry parsing — exp epoch
    exp = rs.parse_url_expiry("https://h/x?exp=1700000000&sig=z")
    check(exp == datetime.fromtimestamp(1700000000, tz=timezone.utc), f"11 exp parse: {exp}")
    check(rs.parse_url_expiry("https://h/x?sig=z") is None, "11 no-exp → None")

    # 12: empty body → empty_file permanent
    r = rs.acquire(GOOD, tmp, "job12", opener=_ok_opener(b""), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "empty_file", f"12 empty: {r.as_dict()}")

    # 13: redirect to a valid target is followed and acquired
    r = rs.acquire(GOOD, tmp, "job13",
                   opener=_redirect_opener("https://cdn.example.com/rec.mp3", b"VIA302"),
                   sleep=NOSLEEP, rng=RNG)
    check(r.ok and r.nbytes == 6, f"13 redirect-follow: {r.as_dict()}")

    # 14: SSRF — cloud metadata endpoint (link-local) rejected
    r = rs.acquire("http://169.254.169.254/latest/meta-data/", tmp, "job14",
                   opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "ssrf_rejected", f"14 metadata: {r.as_dict()}")

    # 15: DNS-rebind style — a hostname resolving to a PRIVATE address is rejected
    saved = rs.socket.getaddrinfo
    rs.socket.getaddrinfo = lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", a[1] if len(a) > 1 else 0))]
    try:
        r = rs.acquire("https://rebind.example.com/rec.mp3", tmp, "job15",
                       opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    finally:
        rs.socket.getaddrinfo = saved
    check((not r.ok) and r.reason == "ssrf_rejected", f"15 rebind-private: {r.as_dict()}")

    # 16: IPv6 ULA (private) literal rejected
    r = rs.acquire("http://[fd00::1]/rec.mp3", tmp, "job16", opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "ssrf_rejected", f"16 ipv6-ula: {r.as_dict()}")

    # 17 (defect 2): Content-Length 10 but 4 bytes delivered → incomplete_read, NEVER published
    r = rs.acquire(GOOD, tmp, "job17",
                   opener=lambda u, t: _FakeResp(b"ABCD", 200, {"Content-Length": "10"}),
                   sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "incomplete_read" and r.transient, f"17 short-CL: {r.as_dict()}")

    # 18 (defect 3): mid-stream connection reset is retried, then succeeds
    r = rs.acquire(GOOD, tmp, "job18",
                   opener=_midstream_fail_opener(ConnectionResetError("reset"), 2),
                   sleep=NOSLEEP, rng=RNG)
    check(r.ok and r.attempts == 3, f"18 midstream-reset-retry: {r.as_dict()}")

    # 18b (defect 2/3): premature EOF (IncompleteRead) classified transient
    import http.client
    r = rs.acquire(GOOD, tmp, "job18b",
                   opener=lambda u, t: _RaiseOnReadResp(http.client.IncompleteRead(b"partial")),
                   sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "incomplete_read" and r.transient, f"18b incomplete: {r.as_dict()}")

    # 19 (defect 4): a TEMPORARY DNS failure is transient (dns_failure), NOT permanent ssrf_rejected
    saved = rs.socket.getaddrinfo
    rs.socket.getaddrinfo = lambda *a, **k: (_ for _ in ()).throw(rs.socket.gaierror(-3, "Temporary failure"))
    try:
        r = rs.acquire("https://provider.example.com/r.mp3", tmp, "job19",
                       opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    finally:
        rs.socket.getaddrinfo = saved
        _install_fake_dns()
    check((not r.ok) and r.reason == "dns_failure" and r.transient
          and r.attempts == config.INGEST_MAX_RETRIES + 1, f"19 dns-transient: {r.as_dict()}")

    import http.client as _hc
    # 20 (P1): CGNAT 100.64.0.0/10 rejected as non-public
    r = rs.acquire("http://100.64.0.1/rec.mp3", tmp, "job20", opener=_ok_opener(), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "ssrf_rejected", f"20 cgnat: {r.as_dict()}")

    # 21 (P1): HTTP 408 is transient → retried then succeeds
    r = rs.acquire(GOOD, tmp, "job21", opener=_flaky_opener(2, 408), sleep=NOSLEEP, rng=RNG)
    check(r.ok and r.attempts == 3, f"21 http408 retry: {r.as_dict()}")

    # 22 (P1): HTTP 500 is transient (exhausts → transient flag set)
    r = rs.acquire(GOOD, tmp, "job22", opener=_http_error_opener(500), sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "http_500" and r.transient, f"22 http500: {r.as_dict()}")

    # 23 (P1): malformed response (BadStatusLine) is transient, not a crash
    def _malformed(u, t):
        raise _hc.BadStatusLine("garbage")
    r = rs.acquire(GOOD, tmp, "job23", opener=_malformed, sleep=NOSLEEP, rng=RNG)
    check((not r.ok) and r.reason == "malformed_response" and r.transient, f"23 malformed: {r.as_dict()}")

    # 24 (P1 defect 5): storage accounting — budget enforced via live reservations + added bytes,
    # not a stale cache. per_download 1 MB, budget 10 MB.
    _saved = (config.INGEST_MAX_BYTES, config.INGEST_MAX_STORAGE_BYTES,
              config.INGEST_MIN_FREE_DISK_BYTES, config.RECORDING_STORE_DIR)
    config.INGEST_MAX_BYTES = 1 * 1024 * 1024
    config.INGEST_MAX_STORAGE_BYTES = 10 * 1024 * 1024
    config.INGEST_MIN_FREE_DISK_BYTES = 1024          # tiny so only the budget gates
    config.RECORDING_STORE_DIR = rs.Path(tmp)
    rs._store_cache["bytes"] = None                   # force a fresh walk
    with rs._acct_lock:
        rs._reserved = 0
        rs._added_since_walk = 0
    try:
        check(rs.storage_status(count_store_bytes=True)["admit"] is True, "24 empty admits")
        for _ in range(10):                           # 10 in-flight × 1 MB == budget → next denied
            rs.reserve_download()
        s = rs.storage_status(count_store_bytes=True)
        check(s["admit"] is False and "budget" in s["reason"], f"24 concurrent reservations gate: {s}")
        for _ in range(10):
            rs.release_download(nbytes=1024 * 1024, ok=True)   # they all landed
        s = rs.storage_status(count_store_bytes=True)
        check(s["admit"] is False and s["store_bytes"] >= 10 * 1024 * 1024,
              f"24 landed bytes counted immediately (no stale under-count): {s}")
    finally:
        (config.INGEST_MAX_BYTES, config.INGEST_MAX_STORAGE_BYTES,
         config.INGEST_MIN_FREE_DISK_BYTES, config.RECORDING_STORE_DIR) = _saved
        with rs._acct_lock:
            rs._reserved = 0
            rs._added_since_walk = 0
        rs._store_cache["bytes"] = None

    print("recording_store unit tests OK — 25 checks")


def _https_deadline_case(tmp):
    """HTTPS Connection:close trickle cut at the deadline, with certificate validation KEPT ON
    (client trusts only the generated test cert; hostname verified). Skipped if openssl is absent."""
    import http.server
    import shutil
    import ssl
    import subprocess
    import threading
    import time as _t3

    if not shutil.which("openssl"):
        print("  (https deadline case skipped — openssl not available)")
        return
    certdir = os.path.join(tmp, "tls")
    os.makedirs(certdir, exist_ok=True)
    cert = os.path.join(certdir, "cert.pem")
    key = os.path.join(certdir, "key.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-keyout", key, "-out", cert,
                    "-days", "1", "-nodes", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost"],
                   check=True, capture_output=True)

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000000")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(b"x" * 16); self.wfile.flush()
            except OSError:
                return
            _t3.sleep(30)
        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    sctx.load_cert_chain(cert, key)
    srv.socket = sctx.wrap_socket(srv.socket, server_side=True)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    # client context trusts ONLY our test cert, hostname check stays ON (proves validation intact)
    trust = ssl.create_default_context(cafile=cert)
    _orig = rs.ssl.create_default_context
    rs.ssl.create_default_context = lambda *a, **k: trust
    _saved_dl = config.INGEST_ATTEMPT_DEADLINE_S
    config.INGEST_ATTEMPT_DEADLINE_S = 1.0
    try:
        t0 = _t3.monotonic()
        r = rs.acquire(f"https://localhost:{port}/rec.mp3", tmp, "https-trickle",
                       max_retries=0, sleep=lambda s: None, rng=random.Random(1))
        el = _t3.monotonic() - t0
        check((not r.ok) and r.transient and el < 5,
              f"https conn-close trickle cut at deadline ({el:.1f}s): {r.as_dict()}")
        # cert validation still enforced: a context that does NOT trust the cert must fail (not hang)
        rs.ssl.create_default_context = _orig
        r2 = rs.acquire(f"https://localhost:{port}/rec.mp3", tmp, "https-badcert",
                        max_retries=0, sleep=lambda s: None, rng=random.Random(1))
        check((not r2.ok), f"https cert validation enforced (untrusted cert rejected): {r2.as_dict()}")
    finally:
        rs.ssl.create_default_context = _orig
        config.INGEST_ATTEMPT_DEADLINE_S = _saved_dl
        srv.shutdown()


def test_recording_store(tmp_path):
    main(str(tmp_path))


def _real_http_test(tmp):
    """Opt-in (INGEST_HTTP_TEST=1): drive acquire() against a real localhost HTTP server through
    the real urllib opener, with INGEST_ALLOW_PRIVATE_HOSTS=1 so loopback is permitted. Verifies
    the actual socket/stream/checksum path end-to-end. Runs on the box, not in the default suite."""
    import http.server
    import threading
    payload = b"REALAUDIOBYTES" * 1000
    config.INGEST_ALLOW_PRIVATE_HOSTS = True

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    class Stall(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            import time as _t
            _t.sleep(10)                 # never respond within the deadline
        def log_message(self, *a):
            pass

    stall = http.server.HTTPServer(("127.0.0.1", 0), Stall)
    sport = stall.server_address[1]
    threading.Thread(target=stall.serve_forever, daemon=True).start()
    try:
        import hashlib
        import time as _t
        r = rs.acquire(f"http://127.0.0.1:{port}/rec.mp3", tmp, "realjob", sleep=NOSLEEP, rng=RNG)
        check(r.ok and r.nbytes == len(payload), f"real-http ok: {r.as_dict()}")
        check(r.sha256 == hashlib.sha256(payload).hexdigest(), "real-http checksum matches")
        check(Path(r.path).read_bytes() == payload, "real-http file bytes match")
        # DEADLINE (box defect 1): a silent/stalling server must be cut at the hard deadline, not hang.
        _saved_dl = config.INGEST_ATTEMPT_DEADLINE_S
        config.INGEST_ATTEMPT_DEADLINE_S = 1.0
        t0 = _t.monotonic()
        r = rs.acquire(f"http://127.0.0.1:{sport}/rec.mp3", tmp, "stalljob",
                       max_retries=0, sleep=NOSLEEP, rng=RNG)
        elapsed = _t.monotonic() - t0
        config.INGEST_ATTEMPT_DEADLINE_S = _saved_dl
        check((not r.ok) and r.transient and elapsed < 5,
              f"real-http deadline enforced ({elapsed:.1f}s, {r.reason}): {r.as_dict()}")

        # Connection:close / HTTP/1.0 trickle — http.client nulls conn.sock after these headers, so
        # the watchdog must shut down the RETAINED socket. Both must be cut at the deadline.
        import time as _t2

        def _trickle_handler(proto, close_hdr):
            class H2(http.server.BaseHTTPRequestHandler):
                protocol_version = proto
                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Content-Length", "1000000")
                    if close_hdr:
                        self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        self.wfile.write(b"x" * 16); self.wfile.flush()
                    except OSError:
                        return
                    _t2.sleep(30)                 # trickle: never send the rest
                def log_message(self, *a):
                    pass
            return H2

        for label, proto, close_hdr in [("http1.0-trickle", "HTTP/1.0", False),
                                        ("conn-close-trickle", "HTTP/1.1", True)]:
            sv = http.server.HTTPServer(("127.0.0.1", 0), _trickle_handler(proto, close_hdr))
            p = sv.server_address[1]
            threading.Thread(target=sv.serve_forever, daemon=True).start()
            config.INGEST_ATTEMPT_DEADLINE_S = 1.0
            t0 = _t2.monotonic()
            r = rs.acquire(f"http://127.0.0.1:{p}/rec.mp3", tmp, f"job-{label}",
                           max_retries=0, sleep=NOSLEEP, rng=RNG)
            el = _t2.monotonic() - t0
            config.INGEST_ATTEMPT_DEADLINE_S = _saved_dl
            sv.shutdown()
            check((not r.ok) and r.transient and el < 5, f"{label} cut at deadline ({el:.1f}s): {r.as_dict()}")

        # No-Content-Length EOF-delimited body: a watchdog-forced EOF must NOT be mistaken for a
        # complete download (the deadline flag is checked before publishing).
        class NoCLTrickle(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"          # EOF-delimited, no Content-Length
            def do_GET(self):
                self.send_response(200); self.end_headers()
                try:
                    self.wfile.write(b"x" * 16); self.wfile.flush()
                except OSError:
                    return
                _t2.sleep(30)
            def log_message(self, *a):
                pass
        sv = http.server.HTTPServer(("127.0.0.1", 0), NoCLTrickle)
        p = sv.server_address[1]
        threading.Thread(target=sv.serve_forever, daemon=True).start()
        config.INGEST_ATTEMPT_DEADLINE_S = 1.0
        r = rs.acquire(f"http://127.0.0.1:{p}/rec.mp3", tmp, "nocl-trickle",
                       max_retries=0, sleep=NOSLEEP, rng=RNG)
        config.INGEST_ATTEMPT_DEADLINE_S = _saved_dl
        sv.shutdown()
        check((not r.ok) and r.transient and r.path is None,
              f"no-CL forced EOF not published: {r.as_dict()}")

        # Legitimate EOF-delimited download (no Content-Length, full body then close) still succeeds.
        payload2 = b"COMPLETE" * 200
        class NoCLComplete(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"
            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(payload2)         # whole body, then return → connection close = EOF
            def log_message(self, *a):
                pass
        sv = http.server.HTTPServer(("127.0.0.1", 0), NoCLComplete)
        p = sv.server_address[1]
        threading.Thread(target=sv.serve_forever, daemon=True).start()
        r = rs.acquire(f"http://127.0.0.1:{p}/rec.mp3", tmp, "nocl-complete", sleep=NOSLEEP, rng=RNG)
        sv.shutdown()
        check(r.ok and r.nbytes == len(payload2), f"legit EOF-delimited succeeds: {r.as_dict()}")

        _https_deadline_case(tmp)                  # HTTPS trickle + cert-validation (openssl-guarded)
        print("recording_store REAL-HTTP test OK (deadline: silent/http1.0/conn-close/no-CL/https)")
    finally:
        srv.shutdown()
        stall.shutdown()
        config.INGEST_ALLOW_PRIVATE_HOSTS = False


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        main(d)
        if os.getenv("INGEST_HTTP_TEST", "").strip() in {"1", "true", "yes"}:
            _real_http_test(d)
