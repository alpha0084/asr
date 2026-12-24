"""Real-PostgreSQL integration tests for maintenance mode + queue durability (§12).

Mocked DB tests are insufficient for durability, so this drives the ACTUAL backend.db against
a real Postgres. SKIPPED unless TEST_DATABASE_URL points at an ISOLATED test database
(never production). Run on the box:

    TEST_DATABASE_URL='host=... port=... dbname=asr_test user=...' python tests/test_maintenance_integration.py

It creates the schema (db.init_db), exercises the scenarios below, and cleans up its own rows.
Synthetic sources only (no real audio, no network).

Covered (all on real Postgres):
  1  not paused        -> a queued job is claimable
  2  transcribe pause  -> claim_transcribe() returns None even with queued rows
  3  stage pause       -> claim_stage('summary'|'analytics') returns None with eligible rows
  4  durable-while-paused -> rows submitted during a pause stay 'queued'
  5  status view       -> maintenance_status() reports counts + oldest-age with jobs waiting
  6  running untouched -> a job already 'running' is NOT reclaimed by the pause; drained reflects it
  7  resume transcribe -> all queued jobs claimable again, FIFO oldest-first (explicit order check)
  8  resume stages     -> summary & analytics stages claimable again
  9  concurrency       -> N threads claim M jobs: each job claimed exactly once (no double-claim)
 10  concurrency+pause -> N threads under pause all get None (no claim leaks through)
 11  restart recovery  -> requeue_running() returns a 'running' job to 'queued'
"""
import os
import sys
import threading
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


def _set_created(jid, iso):
    """Force a distinct created_at so FIFO ordering is deterministic (enqueue uses 1s resolution)."""
    db.set_recording(jid, created_at=iso)


def _mk_done_stage(summary=False, analytics=False):
    """A 'done' recording with a queued on-demand stage, so claim_stage has something eligible."""
    jid, = _mk(1)
    fields = {"status": "done"}
    if summary:
        fields["summary_status"] = "queued"
    if analytics:
        fields["analytics_status"] = "queued"
    db.set_recording(jid, **fields)
    return jid


def _cleanup():
    with db._conn() as c, c.cursor() as cur:
        cur.execute("DELETE FROM recordings WHERE id LIKE %s", (_PREFIX + "%",))


def _drain_transcribe():
    out = []
    while True:
        g = db.claim_transcribe()
        if not g:
            return out
        out.append(g["id"])


def main():
    db.init_db()
    db.set_transcription_paused(False)
    _cleanup()
    try:
        # --- 1: not paused -> claimable
        a, = _mk(1)
        _set_created(a, "2030-01-01T00:00:01+00:00")
        got = db.claim_transcribe()
        assert got and got["id"] == a, "1: queued job should be claimable when not paused"
        db.requeue_running()                       # back to queued for the pause tests

        # --- 2/3: PAUSE blocks BOTH transcribe and stage claims
        db.set_transcription_paused(True, by="itest")
        assert db.transcription_paused() is True
        b, cjob = _mk(2)
        _set_created(b, "2030-01-01T00:00:02+00:00")
        _set_created(cjob, "2030-01-01T00:00:03+00:00")
        s_job = _mk_done_stage(summary=True)
        an_job = _mk_done_stage(analytics=True)
        for _ in range(3):
            assert db.claim_transcribe() is None, "2: paused transcribe claim must be None"
        assert db.claim_stage("summary") is None, "3: paused summary claim must be None (eligible row exists)"
        assert db.claim_stage("analytics") is None, "3: paused analytics claim must be None (eligible row exists)"

        # --- 4/5: durable while paused + status view with jobs waiting
        st = db.maintenance_status()
        assert st["paused"] is True, f"5: {st}"
        assert st["queued"] == 3, f"4: a,b,c should be queued while paused: {st}"
        assert st["summary_queued"] == 1 and st["analytics_queued"] == 1, f"5: stage counts: {st}"
        assert st["oldest_queued_age_s"] is not None, f"5: oldest age should compute with jobs waiting: {st}"

        # --- 6: a job already running is NOT reclaimed/paused away; drained reflects it
        run_job, = _mk(1)
        db.set_recording(run_job, status="running")
        st = db.maintenance_status()
        assert st["running"] == 1, f"6: running job should persist under pause: {st}"
        assert st["drained"] is False, f"6: not drained while a job runs: {st}"
        db.set_recording(run_job, status="done")   # it finishes during the pause
        assert db.maintenance_status()["drained"] is True, "6: drained once nothing runs + paused"

        # --- 7: RESUME transcribe -> all claimable, FIFO oldest-first (explicit order)
        db.set_transcription_paused(False)
        order = _drain_transcribe()
        assert order == [a, b, cjob], f"7: FIFO oldest-first expected [a,b,c], got {order}"

        # --- 8: stages claimable again after resume (done rows, untouched by claim_transcribe)
        gs = db.claim_stage("summary")
        assert gs and gs["id"] == s_job, f"8: summary stage claimable after resume: {gs}"
        ga = db.claim_stage("analytics")
        assert ga and ga["id"] == an_job, f"8: analytics stage claimable after resume: {ga}"

        # --- 9: concurrency correctness -> N threads, M jobs, each claimed exactly once
        _cleanup()
        db.set_transcription_paused(False)
        jobs = set(_mk(12))
        claimed, lock = [], threading.Lock()

        def worker():
            while True:
                g = db.claim_transcribe()
                if not g:
                    return
                with lock:
                    claimed.append(g["id"])

        threads = [threading.Thread(target=worker) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted(claimed) == sorted(jobs), f"9: every job claimed once, no loss: {len(claimed)} vs {len(jobs)}"
        assert len(claimed) == len(set(claimed)), "9: no job claimed twice (SKIP LOCKED held)"

        # --- 10: concurrency UNDER pause -> nothing leaks through
        db.requeue_running()
        db.set_transcription_paused(True, by="itest")
        leaked, llock = [], threading.Lock()

        def pworker():
            g = db.claim_transcribe()
            if g:
                with llock:
                    leaked.append(g["id"])

        pts = [threading.Thread(target=pworker) for _ in range(8)]
        [t.start() for t in pts]
        [t.join() for t in pts]
        assert leaked == [], f"10: no claim may leak through a pause under concurrency: {leaked}"

        # --- 11: restart recovery -> requeue_running flips running back to queued
        db.set_transcription_paused(False)
        rj, = _mk(1)
        got = db.claim_transcribe()
        assert got, "11: should claim when not paused"
        assert db.maintenance_status()["running"] >= 1
        db.requeue_running()                       # simulates app restart recovery
        st = db.maintenance_status()
        assert st["running"] == 0, f"11: requeue_running clears running: {st}"
        assert st["queued"] >= 1, f"11: recovered jobs are queued again: {st}"

        print("maintenance integration tests OK — 11 scenarios "
              f"(FIFO order {order == [a, b, cjob]}, concurrency {len(jobs)} jobs no-loss/no-dup)")
    finally:
        db.set_transcription_paused(False)
        _cleanup()


if __name__ == "__main__":
    main()
