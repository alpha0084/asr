"""Recording explorer server-side sorting: db.list_recordings whitelists the ORDER BY column
(unknown input falls back to created_at DESC — never interpolated raw, so no SQL injection), and
admin_api.list_tasks threads sort/direction through and echoes the resolved pair back to the UI."""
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

from backend import db  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


class _Cur:
    """Captures the executed SQL + params; returns no rows."""
    def __init__(self, sink):
        self.sink = sink

    def execute(self, sql, params=None):
        self.sink["sql"] = sql
        self.sink["params"] = params

    def fetchall(self):
        return []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Conn:
    def __init__(self, sink):
        self.sink = sink

    def cursor(self, *a, **k):
        return _Cur(self.sink)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _capture(**kwargs):
    sink = {}
    db._conn = lambda: _Conn(sink)        # monkeypatch the connection factory
    db.list_recordings(**kwargs)
    return sink["sql"]


def test_default_sort_is_created_at_desc():
    sql = _capture()
    ck("ORDER BY created_at DESC" in sql, f"default order: {sql}")


def test_whitelisted_column_and_asc():
    sql = _capture(sort="filename", direction="asc")
    ck("ORDER BY filename ASC" in sql, f"filename asc: {sql}")


def test_status_desc():
    sql = _capture(sort="status", direction="desc")
    ck("ORDER BY status DESC" in sql, f"status desc: {sql}")


def test_unknown_column_falls_back_safely():
    # an attempted injection / unknown column must NOT reach the SQL — falls back to created_at
    sql = _capture(sort="created_at; DROP TABLE recordings; --", direction="asc")
    ck("DROP TABLE" not in sql, "injection must never be interpolated into ORDER BY")
    ck("ORDER BY created_at ASC" in sql, f"unknown column → created_at: {sql}")


def test_unknown_direction_falls_back_to_desc():
    sql = _capture(sort="filename", direction="sideways")
    ck("ORDER BY filename DESC" in sql, f"bad direction → DESC: {sql}")


def test_stable_tiebreak_on_id():
    # a secondary id sort keeps pagination deterministic when the primary key ties
    sql = _capture(sort="status", direction="asc")
    ck("status ASC, id ASC" in sql, f"stable tiebreak: {sql}")


def test_endpoint_threads_and_echoes_sort():
    from backend import admin_api, jobs
    seen = {}
    jobs.list_jobs = lambda **kw: (seen.update(kw) or [])
    db.count_recordings = lambda *a, **k: 0
    out = admin_api.list_tasks(sort="filename", direction="asc")
    ck(seen.get("sort") == "filename" and seen.get("direction") == "asc", f"threaded to jobs: {seen}")
    ck(out["sort"] == "filename" and out["direction"] == "asc", f"echoed to UI: {out}")


def test_endpoint_blank_sort_defaults():
    from backend import admin_api, jobs
    seen = {}
    jobs.list_jobs = lambda **kw: (seen.update(kw) or [])
    db.count_recordings = lambda *a, **k: 0
    out = admin_api.list_tasks(sort="", direction="")
    ck(out["sort"] == "created_at" and out["direction"] == "desc", f"blank → default: {out}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("recording-sort tests OK")
