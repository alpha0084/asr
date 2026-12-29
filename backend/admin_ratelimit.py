"""Admin login rate-limiting + bounded temporary lockout (S2). Admin-only; does NOT touch the Rhymecall
Tasks API / X-API-Key auth or any public endpoint.

Design:
- Key = (email, client-IP). Keying by IP too means an attacker from one IP can lock only (victim_email,
  attacker_ip) — it never locks the real admin out from their own IP → no account-lockout DoS. Lockouts
  are TEMPORARY (never permanent).
- Client IP honours Cloudflare / forwarded headers ONLY when the immediate peer is a TRUSTED proxy
  (loopback, where the tunnel terminates). A direct client's forged CF/XFF header is ignored → cannot
  spoof past the limit.
- State is in-memory and BOUNDED (capped key count + window/lockout expiry) — no unbounded growth.
"""
import math
import os
import threading
import time

_MAX_FAILS = int(os.getenv("ADMIN_LOGIN_MAX_FAILS", "5"))
_WINDOW_S = float(os.getenv("ADMIN_LOGIN_WINDOW_S", "300"))
_LOCKOUT_S = float(os.getenv("ADMIN_LOGIN_LOCKOUT_S", "300"))
_MAX_KEYS = int(os.getenv("ADMIN_RL_MAX_KEYS", "20000"))
_TRUSTED = {p.strip() for p in os.getenv("ADMIN_TRUSTED_PROXIES", "127.0.0.1,::1").split(",") if p.strip()}

_lock = threading.Lock()
_fails: dict[str, list] = {}          # key -> [failure epoch seconds] within the window
_locked_until: dict[str, float] = {}  # key -> epoch when the temporary lockout ends


def client_ip(request) -> str:
    """Resolve the client IP, trusting CF-Connecting-IP / X-Forwarded-For ONLY from a trusted peer."""
    peer = ""
    try:
        peer = (request.client.host or "") if request.client else ""
    except Exception:
        peer = ""
    if peer in _TRUSTED:
        hdr = request.headers
        cf = hdr.get("cf-connecting-ip")
        if cf:
            return cf.strip()
        xff = hdr.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()   # left-most = original client (Cloudflare sets this)
    return peer or "unknown"


def rl_key(email: str, ip: str) -> str:
    return f"{(email or '').strip().lower()}|{ip}"


def _prune_locked(now: float) -> None:
    for k in [k for k, t in _locked_until.items() if t <= now]:
        _locked_until.pop(k, None)


def _evict_if_full() -> None:
    # bounded memory: if we're at the cap, drop the oldest-expiring lock + an arbitrary fails entry
    if len(_fails) + len(_locked_until) <= _MAX_KEYS:
        return
    if _locked_until:
        _locked_until.pop(min(_locked_until, key=_locked_until.get), None)
    elif _fails:
        _fails.pop(next(iter(_fails)), None)


def check(key: str):
    """(allowed, retry_after_seconds). allowed=False while a temporary lockout is in effect."""
    now = time.time()
    with _lock:
        until = _locked_until.get(key)
        if until and until > now:
            return False, int(math.ceil(until - now))
        if until:
            _locked_until.pop(key, None)
        return True, 0


def record_failure(key: str):
    """Record a failed attempt; lock the key TEMPORARILY once MAX_FAILS happen within WINDOW."""
    now = time.time()
    with _lock:
        _prune_locked(now)
        _evict_if_full()
        hits = [t for t in _fails.get(key, []) if now - t < _WINDOW_S]
        hits.append(now)
        if len(hits) >= _MAX_FAILS:
            _locked_until[key] = now + _LOCKOUT_S     # temporary; expires on its own
            _fails.pop(key, None)
        else:
            _fails[key] = hits


def record_success(key: str):
    """A good login clears the key's failures + any lockout (so a legit admin isn't held back)."""
    with _lock:
        _fails.pop(key, None)
        _locked_until.pop(key, None)


def reset():
    with _lock:
        _fails.clear()
        _locked_until.clear()
