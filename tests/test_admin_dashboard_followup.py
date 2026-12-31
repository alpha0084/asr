"""Dashboard follow-up (Box review): P1 stored-XSS fix + confirmations, P2 tz-aware date filter /
V2-only capacity / recent-V2 overnight basis, P3 sargable date filter. Pure/static + stubbed-SQL;
real-PG assertions live in test_admin_postgres_integration.py."""
import os
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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

from backend import admin_api, db  # noqa: E402

HTML = (ROOT / "frontend" / "admin.html").read_text()


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- P1 security (static admin.html assertions) ----
def test_jsq_helper_defined():
    ck("function jsq(" in HTML, "a JS-string-safe escaper must exist")
    ck("replace(/'/g" in HTML, "jsq must escape single quotes")


def test_admin_delete_uses_jsq_not_esc():
    # the confirmed XSS vector: admin email inside a single-quoted onclick JS string
    ck("delAdmin('${jsq(a.id)}','${jsq(a.email)}')" in HTML, "delAdmin must jsq-escape id + email")
    ck("delAdmin('${a.id}','${esc(a.email)}')" not in HTML, "the vulnerable esc()-only form must be gone")


def test_no_raw_email_in_onclick():
    # no inline onclick may interpolate an email through esc() (quote-unsafe) — must use jsq
    bad = re.findall(r"onclick=\"[^\"]*esc\(\w*\.email\)[^\"]*\"", HTML)
    ck(not bad, f"no onclick may embed esc(...email...): {bad}")


def test_rerun_and_resend_confirm():
    ck("function rerun(id,stage){ if(!confirm(" in HTML, "rerun must confirm before overwriting")
    ck("function refire(id){ if(!confirm(" in HTML, "webhook resend must confirm")


# ---- P2.4 / P3: tz-aware + sargable date filter ----
def test_recordings_where_tz_is_sargable():
    where, params = db._recordings_where(date_from="2026-12-01", date_to="2026-12-07", tz="Asia/Kolkata")
    ck("created_at >= (" in where and "AT TIME ZONE %s)" in where, f"tz lower bound present: {where}")
    ck("created_at <" in where, "tz upper bound present")
    # SARGABLE: the function/AT TIME ZONE is on the LITERAL, never wrapped around the created_at column
    ck("(created_at AT TIME ZONE" not in where, "must not wrap created_at in a function (would kill the index)")
    ck(params == ["2026-12-01", "Asia/Kolkata", "2026-12-07", "Asia/Kolkata"], f"param order: {params}")


def test_recordings_where_legacy_without_tz_unchanged():
    where, params = db._recordings_where(date_from="2026-12-01")
    ck(where == "WHERE created_at >= %s" and params == ["2026-12-01"], f"legacy UTC form intact: {where}")


# ---- P2.7: V2-only capacity timings ----
def test_stage_timing_v2_only_filters_pipeline():
    seen = {}

    class _Cur:
        def execute(self, sql, args=None): seen["sql"] = sql
        def fetchall(self): return []
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class _Conn:
        def cursor(self, *a, **k): return _Cur()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    db._conn = lambda: _Conn()
    db.stage_timing_stats(v2_only=True)
    ck("pipeline_version'='v2'" in seen["sql"], f"v2_only must filter to V2 runs: {seen['sql']}")
    db.stage_timing_stats(v2_only=False)
    ck("pipeline_version" not in seen["sql"], "default (all) must not inject the V2 filter")


def test_capacity_endpoint_defaults_v2_only():
    captured = {}
    orig = db.stage_timing_stats
    db.stage_timing_stats = lambda **kw: captured.update(kw) or {"samples": 0, "avg": {}}
    try:
        admin_api.capacity_timings()
    finally:
        db.stage_timing_stats = orig                 # restore so other tests hit the real function
    ck(captured.get("v2_only") is True, f"capacity endpoint defaults to V2-only: {captured}")


# ---- P2.6: overnight estimate uses the recent-V2 window ----
def _live():
    return {"workers": 3, "configured_baseline": 2, "live_concurrency": 2, "effective_ceiling": 2,
            "pipeline_version": "v2", "counts": {"queued": 20, "running": 1}}


def test_overnight_uses_recent_v2_basis():
    raw = {"proc_recent": [(50, 120.0, 90.0)], "proc": [(10, 999.0, 900.0)]}
    s = admin_api._shape_v2_status(raw, _live())
    e = s["overnight_clearance_estimate"]
    ck(e["available"] and e["avg_processing_seconds"] == 120.0, f"uses recent-V2 avg, not range: {e}")
    ck(e["basis"] == "recent_v2_last_50", f"basis labelled recent: {e}")


def test_overnight_falls_back_to_range_when_no_recent():
    raw = {"proc_recent": [(0, None, None)], "proc": [(10, 300.0, 280.0)]}
    s = admin_api._shape_v2_status(raw, _live())
    e = s["overnight_clearance_estimate"]
    ck(e["available"] and e["avg_processing_seconds"] == 300.0 and e["basis"] == "selected_range",
       f"falls back to range proc when recent window empty: {e}")


def test_overnight_unavailable_not_zero_when_no_data():
    raw = {"proc_recent": None, "proc": None}
    s = admin_api._shape_v2_status(raw, _live())
    ck(s["overnight_clearance_estimate"]["available"] is False, "no proc → unavailable, never a 0-hour estimate")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("dashboard follow-up tests OK")
