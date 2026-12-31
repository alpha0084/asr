"""Admin security S2: login rate-limit + bounded TEMPORARY lockout + trusted-proxy client IP (anti-spoof).
Guards only the admin /login — never the Rhymecall Tasks API / X-API-Key auth or public endpoints."""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import admin_api  # noqa: E402
from backend import admin_ratelimit as rl  # noqa: E402
from fastapi import HTTPException  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _req(peer, headers=None):
    return types.SimpleNamespace(client=types.SimpleNamespace(host=peer), headers=(headers or {}))


# ---- trusted-proxy client IP (anti-spoof) ----
def test_client_ip_trusts_cf_only_behind_trusted_peer():
    # behind the tunnel (loopback peer) → the Cloudflare header is the real client
    ip = rl.client_ip(_req("127.0.0.1", {"cf-connecting-ip": "203.0.113.9"}))
    ck(ip == "203.0.113.9", f"trusted peer → honour CF-Connecting-IP: {ip}")


def test_client_ip_ignores_spoofed_header_from_untrusted_peer():
    # a DIRECT client (untrusted peer) forging the header must NOT be able to spoof its key
    ip = rl.client_ip(_req("198.51.100.7", {"cf-connecting-ip": "127.0.0.1"}))
    ck(ip == "198.51.100.7", f"untrusted peer → ignore forged header, use the real peer: {ip}")


def test_client_ip_xff_leftmost_behind_trusted_peer():
    ip = rl.client_ip(_req("127.0.0.1", {"x-forwarded-for": "203.0.113.5, 10.0.0.1"}))
    ck(ip == "203.0.113.5", f"trusted peer → left-most XFF: {ip}")


# ---- bounded temporary lockout ----
def test_lockout_is_temporary_and_bounded():
    rl.reset()
    k = rl.rl_key("admin@x", "203.0.113.9")
    for _ in range(rl._MAX_FAILS):
        allowed, _ = rl.check(k)
        ck(allowed, "allowed until the threshold")
        rl.record_failure(k)
    allowed, retry = rl.check(k)
    ck(not allowed and 0 < retry <= rl._LOCKOUT_S, f"locked temporarily with Retry-After: {retry}")
    # simulate expiry → unlocked again (never permanent)
    rl._locked_until[k] = 0.0
    allowed, _ = rl.check(k)
    ck(allowed, "lockout expires on its own — never permanent")


def test_success_clears_failures():
    rl.reset()
    k = rl.rl_key("admin@x", "1.2.3.4")
    rl.record_failure(k); rl.record_failure(k)
    rl.record_success(k)
    ck(k not in rl._fails and k not in rl._locked_until, "a good login clears prior failures")


def test_no_account_lockout_dos_across_ips():
    rl.reset()
    victim = "admin@x"
    atk = rl.rl_key(victim, "198.51.100.7")       # attacker IP
    for _ in range(rl._MAX_FAILS):
        rl.record_failure(atk)
    locked, _ = rl.check(atk)
    ck(not locked, "attacker's (email,ip) is locked")
    legit, _ = rl.check(rl.rl_key(victim, "203.0.113.9"))   # victim's own IP
    ck(legit, "the real admin from their own IP is NOT locked out (no account-lockout DoS)")


def test_state_is_bounded():
    rl.reset()
    for i in range(rl._MAX_KEYS + 200):
        rl.record_failure(rl.rl_key(f"u{i}", f"10.0.0.{i % 255}"))
    ck(len(rl._fails) + len(rl._locked_until) <= rl._MAX_KEYS + 1, "rate-limit state stays bounded")


# ---- login endpoint integration ----
def _login(email="admin@x", ok=True, peer="127.0.0.1", headers=None, cookies=None):
    cookies = cookies if cookies is not None else []
    resp = types.SimpleNamespace(set_cookie=lambda *a, **k: cookies.append((a, k)))
    with mock.patch.object(admin_api.admin_auth, "login",
                           return_value=({"token": "t", "csrf": "csrf-tok", "email": email, "name": "A"} if ok else None)):
        return admin_api.login(admin_api.LoginBody(email=email, password="pw"),
                               _req(peer, headers), resp)


def test_login_locks_after_repeated_failures_then_429():
    rl.reset()
    for _ in range(rl._MAX_FAILS):
        try:
            _login(ok=False, headers={"cf-connecting-ip": "203.0.113.1"})
        except HTTPException as e:
            ck(e.status_code == 401, "failed logins are 401 until locked")
    try:
        _login(ok=True, headers={"cf-connecting-ip": "203.0.113.1"})   # even a correct pw is now rate-limited
        raise AssertionError("should be locked (429)")
    except HTTPException as e:
        ck(e.status_code == 429 and "Retry-After" in e.headers, f"locked → 429 + Retry-After: {e.headers}")


def test_login_success_resets_and_sets_cookie():
    rl.reset()
    cookies = []
    out = _login(ok=True, headers={"cf-connecting-ip": "203.0.113.1"}, cookies=cookies)
    ck(out["token"] == "t", "successful login returns the token")
    ck(rl.rl_key("admin@x", "203.0.113.1") not in rl._fails, "success cleared any prior failures")
    # S3/S4: session + CSRF cookies, both SameSite-hardened; session stays httponly, CSRF is readable
    names = {a[0]: k for a, k in cookies}
    ck("admin_session" in names and "admin_csrf" in names, f"both cookies set: {list(names)}")
    ck(names["admin_session"].get("httponly") is True, "session cookie httponly")
    ck(names["admin_csrf"].get("httponly") is False, "csrf cookie readable by the SPA")
    ck(names["admin_session"].get("samesite") == "strict", "session cookie SameSite=strict")
    ck(out["csrf"] == "csrf-tok", "csrf token returned to the SPA")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("admin rate-limit tests OK")
