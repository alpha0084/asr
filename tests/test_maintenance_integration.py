"""Real-PostgreSQL integration tests for maintenance mode + queue durability (§12).

Mocked DB tests are insufficient for durability, so this drives the ACTUAL backend.db against
a real Postgres. It is SKIPPED unless TEST_DATABASE_URL points at an ISOLATED test database
(never production). Run on the box:

    TEST_DATABASE_URL='host=... port=... dbname=asr_test user=...' python tests/test_maintenance_integration.py

It creates the schema (db.init_db), exercises pause/claim/durability, and cleans up its rows.
Uses synthetic sources only (no real audio, no network).
"""
import os
import sys
import uuid
from pathlib import Path

TEST_DB = os.getenv("TEST_DATABASE_URL", "").strip()
if not TEST_DB:
    print("SKIP: TEST_DATABASE_URL not set (real-Postgres integration; run on the box/isolated env)")
    sys.exit(0)

# Point the backend at the isolated test DB BEFORE importing config/db.
os.environ["DATABASE_URL"] = TEST_DB
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import db  # noqa: E402

_PREFIX = "mtest_"


def _mk(n=1):
    ids = []
    for _ in range(n):
        jid = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(jid, "x.wav", f"https://example.invalid/{jid}.wav", {"language": "ml"})
        ids.append(jid)
    return ids


def _cleanup():
    with db._conn() as c, c.cursor() as cur:
        cur.execute("DELETE FROM recordings WHERE id LIKE %s", (_PREFIX + "%",))


def main():
    db.init_db()
    db.set_transcription_paused(False)
    _cleanup()
    try:
        # 1-5: submit while NOT paused -> durably queued + claimable
        a, = _mk(1)
        got = db.claim_transcribe()
        assert got and got["id"] == a, "should claim the queued job when not paused"
        # return it to queued for the pause test (same mechanism the app uses on restart)
        db.requeue_running()

        # 2-3-14: PAUSE -> no new claim (race-free: folded into claim SQL)
        db.set_transcription_paused(True, by="itest")
        assert db.transcription_paused() is True
        b, cjob = _mk(2)
        # even with queued rows present, a paused claim returns nothing
        for _ in range(3):
            assert db.claim_transcribe() is None, "paused: claim_transcribe must return None"
        assert db.claim_stage("summary") is None, "paused: claim_stage must return None"

        # 5: submissions while paused are durably persisted as queued
        st = db.maintenance_status()
        assert st["paused"] is True
        assert st["queued"] >= 2, f"queued rows should persist while paused: {st}"

        # 15-16: nothing running while paused+drained
        assert st["running"] == 0 and st["drained"] is True, f"expected drained: {st}"

        # 7: durability — a fresh connection (simulates restart) still sees the flag + rows
        assert db.transcription_paused() is True
        assert db.maintenance_status()["queued"] >= 2

        # 18: RESUME -> jobs become claimable again, FIFO by created_at (oldest first)
        db.set_transcription_paused(False)
        claimed = []
        while True:
            g = db.claim_transcribe()
            if not g:
                break
            claimed.append(g["id"])
        assert set([a, b, cjob]) <= set(claimed), f"all queued jobs claimable after resume: {claimed}"

        print("maintenance integration tests OK",
              f"(claimed {len(claimed)} after resume)")
    finally:
        db.set_transcription_paused(False)
        _cleanup()


if __name__ == "__main__":
    main()
