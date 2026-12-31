"""Real-PostgreSQL integration for the admin dashboard's NEW db functions (Step2/Step3).

The Mac-side unit tests stub the DB and verify only the pure shaping logic. This drives the ACTUAL
SQL against a real Postgres so the Box can confirm the ORDER BY whitelist, the per-stage GROUP BYs,
and the V2 JSONB aggregates actually execute and return the documented shapes.

SKIPPED unless TEST_DATABASE_URL points at an ISOLATED test database (never production). On the box:

    TEST_DATABASE_URL='host=... port=... dbname=asr_test user=...' python tests/test_admin_postgres_integration.py

It seeds a handful of synthetic rows under a unique id prefix, runs the functions, and deletes only
its own rows. No real audio, no network, no production data.
"""
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

TEST_DB = os.getenv("TEST_DATABASE_URL", "").strip()
if not TEST_DB:
    print("SKIP: TEST_DATABASE_URL not set (real-Postgres integration; run on the box/isolated env)")
    sys.exit(0)

os.environ["DATABASE_URL"] = TEST_DB
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import db  # noqa: E402
from psycopg.types.json import Json  # noqa: E402

PFX = "itest-" + uuid.uuid4().hex[:8] + "-"


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _now():
    return datetime.now(timezone.utc)


def _seed():
    base = _now()
    rows = [
        # id,            filename,  source, status,  summary,   analytics, ingest,   created_offset_min
        (PFX + "a", "zebra.wav", "url", "done", "done", "done", "done", 30),
        (PFX + "b", "apple.wav", "url", "error", "none", "none", "done", 20),
        (PFX + "c", "mango.wav", "url", "queued", "queued", "none", "queued", 10),
    ]
    with db._conn() as c, c.cursor() as cur:
        for rid, fn, src, st, summ, anl, ing, off in rows:
            cur.execute(
                "INSERT INTO recordings (id, filename, source, status, summary_status, analytics_status, "
                "ingest_status, created_at, updated_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (rid, fn, src, st, summ, anl, ing, base - timedelta(minutes=off), base))
        # a V2 result_json recording for v2_metrics
        v2 = {"pipeline_version": "v2", "translation": {"complete": True},
              "turns": [{"asr_engine": "indic_core", "translation_engine": "indictrans2"},
                        {"asr_engine": "whisper_large_v3", "translation_engine": "ollama_qwen_fallback"}]}
        cur.execute(
            "INSERT INTO recordings (id, filename, source, status, created_at, updated_at, result_json) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (PFX + "v2", "v2call.wav", "url", "done", base, base, Json(v2)))
        # webhook events (one delivered, one failed) for the webhook stage
        for suf, status in (("wd", "delivered"), ("wf", "failed")):
            cur.execute(
                "INSERT INTO webhook_events (id, task_id, event_type, status, created_at, updated_at) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (PFX + suf, PFX + "a", "transcribed", status, base, base))


def _cleanup():
    with db._conn() as c, c.cursor() as cur:
        cur.execute("DELETE FROM recordings WHERE id LIKE %s", (PFX + "%",))
        cur.execute("DELETE FROM webhook_events WHERE id LIKE %s", (PFX + "%",))


def _mine(rows):
    return [r for r in rows if str(r["id"]).startswith(PFX)]


def test_list_recordings_sort_filename_asc():
    rows = _mine(db.list_recordings(limit=500, sort="filename", direction="asc"))
    names = [r["filename"] for r in rows]
    ck(names == sorted(names), f"filename ASC ordered: {names}")


def test_list_recordings_sort_created_desc():
    rows = _mine(db.list_recordings(limit=500, sort="created_at", direction="desc"))
    ids = [r["id"] for r in rows]
    # c (10m) newest → b (20m) → a (30m); v2 (now) is newest of all
    ck(ids.index(PFX + "c") < ids.index(PFX + "b") < ids.index(PFX + "a"), f"created DESC: {ids}")


def test_list_recordings_unknown_sort_is_safe():
    rows = _mine(db.list_recordings(limit=500, sort="filename); DROP TABLE recordings;--", direction="x"))
    ck(len(rows) >= 3, "unknown sort still returns rows (fell back, no SQL error)")


def test_count_recordings_matches_filter():
    total = db.count_recordings(status="error")
    ck(total >= 1, f"at least our one errored row counted: {total}")


def test_queue_stage_breakdown_executes():
    b = db.queue_stage_breakdown()
    for k in ("acquisition", "transcription", "postprocessing", "webhook"):
        ck(k in b, f"stage {k} present")
    ck(b["webhook"]["counts"].get("delivered", 0) >= 1, "our delivered webhook counted")
    ck(b["webhook"]["failed"] >= 1, "our failed webhook counted")
    ck(b["acquisition"]["counts"].get("queued", 0) >= 1, "our queued acquisition counted")


def test_v2_metrics_executes_and_shaped():
    m = db.v2_metrics()
    ck(isinstance(m, dict), "v2_metrics returns a dict")
    # the JSONB blocks must at least execute; engine usage should see our v2 row's engines
    eng = m.get("asr_engines")
    ck(eng is None or isinstance(eng, list), f"asr_engines block shape: {type(eng)}")


def test_analytics_aggregates_executes():
    a = db.analytics_aggregates()
    ck(isinstance(a, dict) and len(a) > 0, "analytics_aggregates returns a non-empty dict")


if __name__ == "__main__":
    db.init_db()
    _seed()
    try:
        failures = 0
        for name, fn in sorted(globals().items()):
            if name.startswith("test_") and callable(fn):
                try:
                    fn()
                    print("ok", name)
                except Exception as e:
                    failures += 1
                    print("FAIL", name, "->", e)
        if failures:
            raise SystemExit(f"{failures} integration test(s) failed")
        print("admin PostgreSQL integration tests OK")
    finally:
        _cleanup()
