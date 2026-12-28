"""Admin security S1: webhook / API-key secrets are masked in responses and the mask never overwrites a
stored secret. The stored secret (used for HMAC signing) is untouched unless explicitly replaced/removed,
so Rhymecall webhook-signature compatibility is preserved and no secret is rotated by display."""
import os
import sys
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


# NB: do NOT stub numpy (it's installed and shared; stubbing it breaks other test modules that import
# real numpy, since pytest collects this file first alphabetically). Only stub the uninstalled deps.
_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import admin_api as a  # noqa: E402

MASK = a._SECRET_MASK


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- pure merge logic ----
def test_resolve_secret_semantics():
    ck(a._resolve_secret(a._ABSENT, "REAL") == "REAL", "absent → unchanged")
    ck(a._resolve_secret(None, "REAL") == "REAL", "null → unchanged")
    ck(a._resolve_secret(MASK, "REAL") == "REAL", "mask → unchanged (never store the mask)")
    ck(a._resolve_secret("", "REAL") == "", "empty string → explicitly removed")
    ck(a._resolve_secret("NEW", "REAL") == "NEW", "new value → replaced")
    ck(a._mask_secret("REAL") == MASK and a._mask_secret("") == "", "mask only when set")


# ---- global webhook ----
def _wh_store(secret="REALSECRET"):
    store = {"wh": {"enabled": True, "url": "http://x", "secret": secret, "events": ["transcribed"]}}
    a.settings.webhook = lambda: dict(store["wh"])
    a.db.set_setting = lambda k, v: store.__setitem__("wh", dict(v))
    return store


def test_get_webhook_masks_secret():
    _wh_store("REALSECRET")
    out = a.get_webhook()
    ck(out["secret"] == MASK and out["secret_set"] is True, f"secret masked + flagged: {out}")
    ck("REALSECRET" not in str(out), "plaintext secret never returned")


def test_put_webhook_mask_does_not_overwrite():
    store = _wh_store("REALSECRET")
    a.put_webhook({"url": "http://y", "secret": MASK})          # UI round-trips the mask
    ck(store["wh"]["secret"] == "REALSECRET", "mask must NOT overwrite the stored secret")
    ck(store["wh"]["url"] == "http://y", "other fields still update")


def test_put_webhook_replace_and_remove_and_unchanged():
    store = _wh_store("REALSECRET")
    a.put_webhook({"secret": "NEWSECRET"})
    ck(store["wh"]["secret"] == "NEWSECRET", "explicit new value replaces")
    a.put_webhook({"url": "http://z"})                           # secret absent
    ck(store["wh"]["secret"] == "NEWSECRET", "absent secret → unchanged")
    a.put_webhook({"secret": ""})
    ck(store["wh"]["secret"] == "", "empty string → explicitly removed")


# ---- per-key webhook ----
def test_list_keys_masks_webhook_secret():
    a.db.list_api_keys = lambda: [{"id": "k1", "label": "x", "webhook_url": "u", "webhook_secret": "KEYSEC"}]
    rows = a.list_keys()
    ck(rows[0]["webhook_secret"] == MASK and rows[0]["webhook_secret_set"] is True, rows)
    ck("KEYSEC" not in str(rows), "key secret never returned in full")


def test_set_key_webhook_merge():
    captured = {}
    a.db.key_webhook = lambda kid: {"url": "u", "secret": "KEYSEC", "events": ["transcribed"]}
    a.db.set_key_webhook = lambda kid, url, secret, events: captured.update(secret=secret, url=url) or True
    a.set_key_webhook("k1", a.KeyWebhookBody(url="u2", secret=MASK, events=["transcribed"]))
    ck(captured["secret"] == "KEYSEC", "mask → keep stored key secret")
    a.set_key_webhook("k1", a.KeyWebhookBody(url="u2", secret="NEWKEY", events=["transcribed"]))
    ck(captured["secret"] == "NEWKEY", "new value replaces")
    a.set_key_webhook("k1", a.KeyWebhookBody(url="u2", secret="", events=["transcribed"]))
    ck(captured["secret"] == "", "empty string removes")
    a.set_key_webhook("k1", a.KeyWebhookBody(url="u2", events=["transcribed"]))  # secret None/absent
    ck(captured["secret"] == "KEYSEC", "absent → unchanged")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("admin secret-masking tests OK")
