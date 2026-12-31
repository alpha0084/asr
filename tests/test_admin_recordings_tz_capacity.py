"""Rev-3 dashboard fixes:
  (1) Recordings list + CSV/JSON export use the SAME tz-aware day boundaries as Analytics/V2 Status —
      threaded through list_recordings/count_recordings/list_tasks/export_tasks; IST vs UTC midnight
      boundaries differ and are sargable (no function on created_at).
  (2) V2 capacity uses a MEASURED per-job total (processing_seconds), never a stage sum; unavailable
      (not zero) when no measured duration exists; stays V2-specific.
Pure/shaping + SQL-construction tests; DB access stubbed."""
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


_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import admin_api, db, jobs  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- (1) recordings tz-aware boundaries ----
def test_recordings_where_tz_is_sargable_and_tz_specific():
    ist_sql, ist_p = db._recordings_where("2026-01-15", "2026-01-15", tz="Asia/Kolkata")
    utc_sql, utc_p = db._recordings_where("2026-01-15", "2026-01-15", tz="UTC")
    ck("AT TIME ZONE" in ist_sql, "tz bound uses AT TIME ZONE")
    ck("Asia/Kolkata" in ist_p and "UTC" in utc_p, "tz param carried through")
    # sargable: the function is on the literal bound, never wrapped around created_at
    ck("TIME ZONE %s)" in ist_sql and "AT TIME ZONE %s)" in ist_sql, "boundary function on the literal")
    ck(ist_p != utc_p, "IST and UTC day boundaries are distinct")


def test_recordings_where_none_tz_is_legacy_utc():
    sql, p = db._recordings_where("2026-01-15", None)
    ck("AT TIME ZONE" not in sql, "no tz → legacy UTC-instant comparison (unchanged)")


def test_list_tasks_threads_tz_to_count_and_jobs():
    seen = {}
    db.count_recordings = lambda *a, **k: (seen.update({"count_tz": k.get("tz")}) or 0)
    jobs.list_jobs = lambda **k: (seen.update({"jobs_tz": k.get("tz")}) or [])
    out = admin_api.list_tasks(tz="UTC")
    ck(seen["count_tz"] == "UTC" and seen["jobs_tz"] == "UTC", f"tz threaded to count+jobs: {seen}")
    ck(out["tz"] == "UTC", "endpoint echoes the tz")


def test_export_threads_tz_identically():
    seen = {}
    db.list_recordings = lambda **k: (seen.update({"tz": k.get("tz")}) or [])
    admin_api.export_tasks(fmt="csv", tz="Asia/Kolkata")
    ck(seen["tz"] == "Asia/Kolkata", "export uses the same tz-aware filter as the listing")


def test_list_tasks_default_tz_is_ist():
    seen = {}
    db.count_recordings = lambda *a, **k: (seen.update({"tz": k.get("tz")}) or 0)
    jobs.list_jobs = lambda **k: []
    admin_api.list_tasks()
    ck(seen["tz"] == "Asia/Kolkata", "default tz matches the IST-default UI")


# ---- (2) V2 capacity measured total ----
class _Cur:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, sql, params=None):
        self._sql = sql

    def fetchall(self):
        return self.rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Conn:
    def __init__(self, rows):
        self.rows = rows

    def cursor(self, *a, **k):
        return _Cur(self.rows)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_capacity_total_is_measured_not_stage_sum():
    # two V2 runs: stage timings that do NOT sum to the measured wall time (stages overlap)
    rows = [({"diarize": 3.0, "transcribe": 5.0, "translate": 4.0}, 20.0),
            ({"diarize": 3.0, "transcribe": 5.0, "translate": 4.0}, 22.0)]
    db._conn = lambda: _Conn(rows)
    s = db.stage_timing_stats(v2_only=True)
    ck(s["total_available"] is True, "measured total available when processing_seconds present")
    ck(s["total_seconds"] == 21.0, f"total = avg processing_seconds (21), not stage sum (12): {s['total_seconds']}")
    ck(s["total_source"] == "measured_processing_seconds", "total is the measured wall duration")


def test_capacity_total_unavailable_not_zero():
    rows = [({"diarize": 3.0, "transcribe": 5.0}, None), ({"diarize": 3.0}, None)]  # no measured durations
    db._conn = lambda: _Conn(rows)
    s = db.stage_timing_stats(v2_only=True)
    ck(s["total_available"] is False and s["total_seconds"] is None,
       f"no measured duration → unavailable, NEVER 0: {s}")
    ck(s["samples"] == 2 and s["avg"], "stage breakdown still returned")


def test_capacity_endpoint_defaults_v2_only():
    captured = {}
    orig = db.stage_timing_stats
    db.stage_timing_stats = lambda limit=200, v2_only=False: captured.update({"v2": v2_only}) or {}
    try:
        admin_api.capacity_timings()
    finally:
        db.stage_timing_stats = orig                 # restore so other tests use the real function
    ck(captured["v2"] is True, "capacity endpoint is V2-specific by default")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("Rev-3 recordings-tz + V2-capacity tests OK")
