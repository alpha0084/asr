"""Dashboard Step4 security (S3/S4/S7): the double-submit CSRF guard blocks forged cookie-auth
writes while leaving safe methods, login, and Bearer API clients alone; the admin password policy
enforces a real floor on the portal path but stays tolerant for bootstrap; login mints a CSRF token."""
import os
import sys
import time
import types
from pathlib import Path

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

from fastapi import HTTPException  # noqa: E402

from backend import admin_api, admin_auth  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


class _URL:
    def __init__(self, path):
        self.path = path


class _Hdr(dict):
    def get(self, k, d=""):
        return super().get(k.lower(), d)


class _Req:
    def __init__(self, method, path, headers=None, cookies=None):
        self.method = method
        self.url = _URL(path)
        self.headers = _Hdr({k.lower(): v for k, v in (headers or {}).items()})
        self.cookies = cookies or {}


def _seed_session(csrf="good-token"):
    tok = "sess-" + csrf
    admin_auth._sessions[tok] = {"exp": time.time() + 9999, "id": "u1",
                                 "email": "a@b.c", "name": "A", "csrf": csrf}
    return tok


def _raises_403(req):
    try:
        admin_api._csrf_guard(req)
        return False
    except HTTPException as e:
        return e.status_code == 403


# ---- CSRF guard ----
def test_csrf_safe_methods_exempt():
    admin_api._csrf_guard(_Req("GET", "/admin/api/tasks"))          # must not raise
    admin_api._csrf_guard(_Req("HEAD", "/admin/api/metrics"))


def test_csrf_login_exempt():
    admin_api._csrf_guard(_Req("POST", "/admin/api/login"))         # no token needed to log in


def test_csrf_bearer_client_exempt():
    # a Bearer API client carries no ambient cookie → not a browser-CSRF vector
    admin_api._csrf_guard(_Req("POST", "/admin/api/tasks/x/rerun",
                               headers={"Authorization": "Bearer abc"}))


def test_csrf_blocks_cookie_write_without_header():
    tok = _seed_session("tkn1")
    ck(_raises_403(_Req("POST", "/admin/api/tasks/x/rerun", cookies={"admin_session": tok})),
       "cookie-auth write with no X-CSRF-Token must be 403")


def test_csrf_blocks_wrong_token():
    tok = _seed_session("tkn2")
    ck(_raises_403(_Req("DELETE", "/admin/api/tasks/x",
                        headers={"X-CSRF-Token": "WRONG"}, cookies={"admin_session": tok})),
       "mismatched CSRF token must be 403")


def test_csrf_allows_matching_token():
    tok = _seed_session("tkn3")
    admin_api._csrf_guard(_Req("POST", "/admin/api/tasks/x/rerun",
                               headers={"X-CSRF-Token": "tkn3"}, cookies={"admin_session": tok}))


def test_csrf_no_cookie_defers_to_auth():
    # no session cookie → guard passes (require_admin will 401 it), never a confusing 403
    admin_api._csrf_guard(_Req("POST", "/admin/api/tasks/x/rerun"))


# ---- password policy ----
def test_password_policy_enforces_min_len():
    from backend import config
    admin_auth.db.get_admin_by_email = lambda e: None
    try:
        admin_auth.create_admin("new@a.c", "short", "N")
        raise AssertionError("short password must be rejected")
    except ValueError as e:
        ck(str(config.ADMIN_PASSWORD_MIN_LEN) in str(e), f"policy message cites the floor: {e}")


def test_password_policy_rejects_all_digits():
    admin_auth.db.get_admin_by_email = lambda e: None
    try:
        admin_auth.create_admin("new@a.c", "1234567890123", "N")
        raise AssertionError("all-digit password must be rejected")
    except ValueError as e:
        ck("digit" in str(e).lower(), f"all-digit rejected: {e}")


def test_bootstrap_stays_tolerant():
    created = {}
    admin_auth.db.get_admin_by_email = lambda e: None
    admin_auth.db.add_admin_user = lambda *a, **k: created.update({"ok": True})
    admin_auth.db.set_admin_last_login = lambda *a, **k: None
    admin_auth.create_admin("seed@a.c", "sixchr", "Administrator", is_bootstrap=True)
    ck(created.get("ok"), "bootstrap must still seed a 6-char legacy password")


# ---- login mints a CSRF token ----
def test_login_returns_csrf_token():
    admin_auth.db.get_admin_by_email = lambda e: {"id": "u1", "email": "a@b.c",
                                                  "password_hash": "h", "name": "A"}
    admin_auth.verify_password = lambda p, h: True
    admin_auth.db.set_admin_last_login = lambda *a, **k: None
    res = admin_auth.login("a@b.c", "whatever")
    ck(res and res.get("csrf") and len(res["csrf"]) >= 20, f"login mints a CSRF token: {res}")
    ck(admin_auth._sessions[res["token"]]["csrf"] == res["csrf"], "token bound to the session")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("admin security (S3/S4/S7) tests OK")
