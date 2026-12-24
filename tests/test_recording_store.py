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

import urllib.error  # noqa: E402


# ---- fake network ----
class _FakeResp:
    def __init__(self, data, status=200):
        self._data = data
        self.status = status
        self.headers = {}
        self._pos = 0

    def read(self, n=-1):
        if self._pos >= len(self._data):
            return b""
        chunk = self._data[self._pos:self._pos + (len(self._data) if n < 0 else n)]
        self._pos += len(chunk)
        return chunk


def _ok_opener(payload=b"AUDIODATA"):
    def opener(url, timeout):
        return _FakeResp(payload)
    return opener


def _http_error_opener(code):
    def opener(url, timeout):
        raise urllib.error.HTTPError(url, code, f"HTTP {code}", {}, None)
    return opener


def _flaky_opener(fail_times, code=502, payload=b"AUDIO"):
    state = {"n": 0}
    def opener(url, timeout):
        if state["n"] < fail_times:
            state["n"] += 1
            raise urllib.error.HTTPError(url, code, f"HTTP {code}", {}, None)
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

    print("recording_store unit tests OK — 12 checks")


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
    try:
        import hashlib
        r = rs.acquire(f"http://127.0.0.1:{port}/rec.mp3", tmp, "realjob", sleep=NOSLEEP, rng=RNG)
        check(r.ok and r.nbytes == len(payload), f"real-http ok: {r.as_dict()}")
        check(r.sha256 == hashlib.sha256(payload).hexdigest(), "real-http checksum matches")
        check(Path(r.path).read_bytes() == payload, "real-http file bytes match")
        print("recording_store REAL-HTTP test OK")
    finally:
        srv.shutdown()
        config.INGEST_ALLOW_PRIVATE_HOSTS = False


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        main(d)
        if os.getenv("INGEST_HTTP_TEST", "").strip() in {"1", "true", "yes"}:
            _real_http_test(d)
