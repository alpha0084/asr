"""Dashboard Step2: system monitoring now includes CPU + disk (dependency-free, degrades off-Linux),
the per-stage queue breakdown splits acquisition/transcription/postprocessing/webhook, and the
recordings export honours filters in CSV + JSON. Pure/shaping logic; DB access stubbed."""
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

from backend import admin_api, db, jobs, metrics  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- monitoring: CPU + disk ----
def test_cpu_probe_degrades_gracefully():
    c = metrics._cpu()
    ck(c["cores"] >= 1, "cpu cores always reported")
    ck("util_pct" in c and "load1" in c, f"cpu shape: {c}")


def test_disk_probe_shape():
    d = metrics._disk()
    # shutil.disk_usage works on any OS, so this should populate (None only on hard failure)
    ck(d is None or {"total_gb", "used_gb", "free_gb", "used_pct"} <= set(d), f"disk shape: {d}")


def test_snapshot_includes_cpu_and_disk():
    # stub the heavier probes so snapshot() is cheap + deterministic here
    metrics._gpu = lambda: None
    metrics._ram = lambda: None
    metrics._ollama_loaded = lambda: []
    metrics._workers = lambda: {"concurrency": 1, "active": 0}
    metrics.headroom = lambda *a, **k: {}
    s = metrics.snapshot()
    ck("cpu" in s and "disk" in s, f"snapshot must carry cpu + disk: {sorted(s)}")


# ---- per-stage queue breakdown ----
class _StageCur:
    def __init__(self, data):
        self.data = data
        self._rows = []

    def execute(self, sql, params=None):
        if "ingest_status" in sql:
            self._rows = self.data["acq"]
        elif "summary_status" in sql:
            self._rows = self.data["summ"]
        elif "analytics_status" in sql:
            self._rows = self.data["anl"]
        elif "webhook_events" in sql:
            self._rows = self.data["wh"]
        elif "FROM recordings GROUP BY status" in sql:
            self._rows = self.data["trn"]
        else:
            self._rows = []

    def fetchall(self):
        return self._rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _StageConn:
    def __init__(self, data):
        self.data = data

    def cursor(self, *a, **k):
        return _StageCur(self.data)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_queue_stage_breakdown_splits_four_stages():
    data = {
        "acq": [("queued", 3), ("running", 1), ("done", 20)],
        "trn": [("queued", 5), ("running", 2), ("done", 18), ("error", 1)],
        "summ": [("queued", 2), ("done", 10), (None, 8)],
        "anl": [("running", 1), ("done", 9)],
        "wh": [("delivered", 40), ("failed", 3), ("pending", 2)],
    }
    db._conn = lambda: _StageConn(data)
    b = db.queue_stage_breakdown()
    ck(b["acquisition"]["backlog"] == 4 and b["acquisition"]["active"] == 1, f"acq: {b['acquisition']}")
    ck(b["transcription"]["backlog"] == 7 and b["transcription"]["counts"]["error"] == 1, f"trn: {b['transcription']}")
    ck(b["postprocessing"]["summary"]["counts"]["none"] == 8, "null summary_status buckets as 'none'")
    ck(b["postprocessing"]["analytics"]["active"] == 1, f"anl: {b['postprocessing']['analytics']}")
    ck(b["webhook"]["failed"] == 3 and b["webhook"]["backlog"] == 2 and b["webhook"]["delivered"] == 40,
       f"webhook: {b['webhook']}")


def test_queue_stages_endpoint_merges_live():
    db.queue_stage_breakdown = lambda: {"acquisition": {"backlog": 1}}
    jobs.queue_status = lambda: {"running": [{"id": "r1", "stage": "transcribe"}],
                                 "pipeline_version": "v2", "live_concurrency": 2}
    out = admin_api.queue_stages()
    ck(out["stages"]["acquisition"]["backlog"] == 1, "stage breakdown surfaced")
    ck(out["running"][0]["id"] == "r1" and out["effective_workers"] == 2, f"live merged: {out}")


# ---- authorized export ----
def _sample_rows():
    return [{"id": "task01", "filename": "a.wav", "source": "url", "status": "done", "stage": None,
             "summary_status": "done", "analytics_status": "done", "error": None,
             "created_at": "2026-12-30T10:00:00+00:00", "updated_at": "2026-12-30T10:05:00+00:00"}]


def test_export_csv_has_header_and_row():
    db.list_recordings = lambda **kw: _sample_rows()
    resp = admin_api.export_tasks(fmt="csv")
    body = resp.body.decode()
    ck(resp.media_type == "text/csv", "csv media type")
    ck("attachment; filename=" in resp.headers["content-disposition"], "download disposition")
    ck(body.splitlines()[0].startswith("id,filename,source,status"), f"csv header: {body[:60]}")
    ck("task01" in body and "a.wav" in body, "row data present")


def test_export_json_shape():
    db.list_recordings = lambda **kw: _sample_rows()
    resp = admin_api.export_tasks(fmt="json")
    import json
    d = json.loads(resp.body.decode())
    ck(resp.media_type == "application/json" and d["count"] == 1, f"json export: {d.get('count')}")
    ck(d["items"][0]["id"] == "task01", "json items present")


def test_export_passes_filters_and_caps_limit():
    seen = {}
    db.list_recordings = lambda **kw: (seen.update(kw) or [])
    admin_api.export_tasks(fmt="csv", status="error", search="foo", sort="filename",
                           direction="asc", limit=999999)
    ck(seen["status"] == "error" and seen["search"] == "foo", f"filters threaded: {seen}")
    ck(seen["sort"] == "filename" and seen["direction"] == "asc", "sort threaded")
    ck(seen["limit"] <= 50000, f"limit hard-capped: {seen['limit']}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("monitoring + queue-stages + export tests OK")
