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
 12  ingest gate       -> a row awaiting acquisition is NOT transcribable yet
 13  ingest under pause-> claim_ingest proceeds while transcription is paused
 14  ingest requeue    -> requeue_running() returns an interrupted acquisition to 'queued'
 15  ingest done       -> set_ingest_result('done') makes the row transcribable + returns local_path
 16  pause field truth -> paused_at/paused_by additive, populated only while paused; changed_* always
"""
import os
import sys
import threading
import uuid
from datetime import datetime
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

        # --- 12: durable ingestion — a row awaiting acquisition is NOT transcribable yet
        _cleanup()
        db.set_transcription_paused(False)
        ij = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(ij, "r.mp3", "https://p.invalid/r.mp3", {"language": "ml"},
                             ingest_status="queued")
        assert db.claim_transcribe() is None, "12: audio-not-ready row must not be transcribable"

        # --- 13: claim_ingest works and is NOT blocked by the maintenance pause
        db.set_transcription_paused(True, by="itest")
        g = db.claim_ingest()
        assert g and g["id"] == ij, f"13: ingestion must proceed under pause: {g}"
        assert db.claim_transcribe() is None, "13: transcribe still paused"

        # --- 14: requeue returns an interrupted acquisition to the ingest queue
        db.requeue_running()
        st = db.maintenance_status()
        assert st["ingest_queued"] == 1 and st["ingest_running"] == 0, f"14: {st}"

        # --- 15: set_ingest_result('done') makes the row transcribable (after resume)
        db.set_transcription_paused(False)
        db.set_ingest_result(ij, ingest_status="done", local_path="/tmp/x.wav",
                             audio_sha256="deadbeef", audio_bytes=123, ingest_attempts=1)
        g = db.claim_transcribe()
        assert g and g["id"] == ij and g["local_path"] == "/tmp/x.wav", \
            f"15: acquired row transcribable, local_path returned: {g}"

        # --- 16: paused_at/paused_by additive + truthful (Decision 8)
        db.set_transcription_paused(True, by="opsuser")
        st = db.maintenance_status()
        assert st["paused_at"] and st["paused_by"] == "opsuser", f"16: paused_* set while paused: {st}"
        assert st["changed_by"] == "opsuser", f"16: changed_* set: {st}"
        db.set_transcription_paused(False, by="opsuser2")
        st = db.maintenance_status()
        assert st["paused_at"] is None and st["paused_by"] is None, f"16: paused_* null after resume: {st}"
        assert st["changed_by"] == "opsuser2", f"16: changed_* reflects resume: {st}"

        # --- 17: retention reaper deletes terminal aged audio, protects active/recoverable rows
        import tempfile
        from backend.pipeline import recording_store
        _cleanup()
        tmpd = tempfile.mkdtemp(prefix="mtest_reap_")
        # aged, done row with a real file → should be reaped
        old = _PREFIX + uuid.uuid4().hex[:10]
        fp = os.path.join(tmpd, f"{old}_r.wav")
        with open(fp, "wb") as fh:
            fh.write(b"x" * 100)
        db.enqueue_recording(old, "r.wav", "https://p.invalid/r.wav", {})
        db.set_recording(old, status="done", local_path=fp, created_at="2000-01-01T00:00:00+00:00")
        with db._conn() as c, c.cursor() as cur:   # force updated_at older than cutoff
            cur.execute("UPDATE recordings SET updated_at='2000-01-01T00:00:00+00:00' WHERE id=%s", (old,))
        # fresh, still-queued row with a file → must be PROTECTED
        fresh = _PREFIX + uuid.uuid4().hex[:10]
        fp2 = os.path.join(tmpd, f"{fresh}_r.wav")
        with open(fp2, "wb") as fh:
            fh.write(b"y" * 100)
        db.enqueue_recording(fresh, "r.wav", "https://p.invalid/r.wav", {}, ingest_status="queued")
        db.set_recording(fresh, local_path=fp2)

        dry = recording_store.reap(dry_run=True, retention_days=1)
        assert dry["retained_deleted"] == 1 and os.path.exists(fp), f"17 dry-run deletes nothing: {dry}"
        real = recording_store.reap(dry_run=False, retention_days=1)
        assert real["retained_deleted"] == 1 and not os.path.exists(fp), f"17 reaped aged file: {real}"
        assert os.path.exists(fp2), "17 protected the active/queued row's file"
        with db._conn() as c, c.cursor() as cur:
            cur.execute("SELECT local_path FROM recordings WHERE id=%s", (old,))
            assert cur.fetchone()[0] is None, "17 cleared local_path on reap"
        import shutil as _sh
        _sh.rmtree(tmpd, ignore_errors=True)

        # --- 18 (defect 1): requeue_failed leaves NO unclaimable job, by recoverability
        _cleanup()
        db.set_transcription_paused(False)
        # (a) errored WITH durable audio → should become transcribable (ingest_status->done)
        ea = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(ea, "r.wav", "https://p.invalid/a.wav", {}, ingest_status="error")
        db.set_recording(ea, status="error", local_path="/tmp/a.wav")
        # (b) errored, NO audio, URL remains → should re-acquire (ingest_status->queued)
        eb = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(eb, "r.wav", "https://p.invalid/b.wav", {}, ingest_status="error")
        db.set_recording(eb, status="error")
        # (c) legacy errored (never used durable ingest) → plain requeue
        ec = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(ec, "r.wav", "https://p.invalid/c.wav", {})
        db.set_recording(ec, status="error")
        db.requeue_failed()
        # (a) and (c) are transcribable; (b) is on the ingest queue — NONE stuck
        tclaimed = set()
        while (g := db.claim_transcribe()):
            tclaimed.add(g["id"])
        assert ea in tclaimed and ec in tclaimed, f"18 a/c transcribable after requeue: {tclaimed}"
        gi = db.claim_ingest()
        assert gi and gi["id"] == eb, f"18 b re-queued for acquisition: {gi}"
        with db._conn() as c, c.cursor() as cur:   # no job left unclaimable in error
            cur.execute("SELECT count(*) FROM recordings WHERE id LIKE %s AND status='error'", (_PREFIX + "%",))
            assert cur.fetchone()[0] == 0, "18 nothing left stuck in error"

        # --- 19 (persistent retry): a future next_attempt_at is NOT claimed; a due one IS
        _cleanup()
        rr = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(rr, "r.wav", "https://p.invalid/r.wav", {}, ingest_status="queued")
        future = datetime.fromisoformat("2999-01-01T00:00:00+00:00")
        db.reschedule_ingest(rr, next_attempt_at=future, ingest_attempts=2,
                             category="transient", ingest_error="http_502")
        assert db.claim_ingest() is None, "19 not-yet-due retry must not be claimed"
        past = datetime.fromisoformat("2000-01-01T00:00:00+00:00")
        db.reschedule_ingest(rr, next_attempt_at=past, ingest_attempts=2,
                             category="transient", ingest_error="http_502")
        g = db.claim_ingest()
        assert g and g["id"] == rr and (g.get("ingest_attempts") or 0) == 2, f"19 due retry claimed: {g}"

        # --- 20 (reconciliation §5): every accepted row lands in exactly ONE lifecycle bucket
        _cleanup()
        done_j, = _mk(1); db.set_recording(done_j, status="done")
        await_j = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(await_j, "r", "https://p.invalid/x", {}, ingest_status="queued")
        run_j = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(run_j, "r", "https://p.invalid/y", {}, ingest_status="queued")
        db.set_recording(run_j, ingest_status="running")
        lc = db.lifecycle_counts()
        assert lc["completed"] == 1 and lc["awaiting_acquisition"] == 1 and lc["acquisition_running"] == 1, lc
        bucket_sum = sum(v for k, v in lc.items() if not k.startswith("_") and k in (
            "completed", "awaiting_acquisition", "acquisition_running", "transcription_queued"))
        assert bucket_sum == lc["_total"], f"20 buckets sum to total (no double-count): {lc}"

        # --- 21 (reconciliation §5): find_unaccepted_sources flags intake we never received
        missing = db.find_unaccepted_sources(["https://p.invalid/x", "https://never.seen/z"])
        assert missing == ["https://never.seen/z"], f"21 missing intake detected: {missing}"

        # --- 22 (P0-3): retranscribe routes by recoverability — never strands in the transcribe queue
        _cleanup()
        db.set_transcription_paused(False)
        # errored, NO durable audio → retranscribe must send it back to ACQUISITION, not transcribe
        rt_a = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(rt_a, "r", "https://p.invalid/a", {}, ingest_status="error")
        db.set_recording(rt_a, status="error")
        assert db.reset_for_retranscribe(rt_a) is True
        assert db.claim_transcribe() is None, "22 no-audio retranscribe must NOT be transcribe-claimable"
        gi = db.claim_ingest()
        assert gi and gi["id"] == rt_a, f"22 no-audio retranscribe → acquisition queue: {gi}"
        # errored, WITH durable audio → retranscribe goes straight to transcription
        rt_b = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(rt_b, "r", "https://p.invalid/b", {}, ingest_status="error")
        db.set_recording(rt_b, status="error", local_path="/tmp/b.wav")
        db.reset_for_retranscribe(rt_b)
        gt = db.claim_transcribe()
        assert gt and gt["id"] == rt_b and gt["local_path"] == "/tmp/b.wav", f"22 audio retranscribe: {gt}"

        # --- 23 (P0-2): reap grace window protects young orphans/partials; deletes only aged ones
        import tempfile as _tf
        import time as _time
        from backend.pipeline import recording_store as _rs
        tmpd = _tf.mkdtemp(prefix="mtest_reapgrace_")
        _saved_root = _rs.config.RECORDING_STORE_DIR
        _rs.config.RECORDING_STORE_DIR = _rs.Path(tmpd)
        try:
            young = os.path.join(tmpd, "young_orphan.wav")
            part = os.path.join(tmpd, ".x.part")
            oldf = os.path.join(tmpd, "old_orphan.wav")
            for fp in (young, part, oldf):
                with open(fp, "wb") as fh:
                    fh.write(b"z" * 10)
            old_t = _time.time() - (_rs.config.INGEST_REAP_GRACE_S + 3600)
            os.utime(oldf, (old_t, old_t))
            st = _rs.reap(dry_run=False, retention_days=1)
            assert os.path.exists(young), f"23 young orphan protected by grace: {st}"
            assert os.path.exists(part), f"23 young .part protected by grace: {st}"
            assert not os.path.exists(oldf), f"23 aged orphan reaped: {st}"
            assert st.get("skipped_young", 0) >= 2, f"23 grace skip counted: {st}"
        finally:
            _rs.config.RECORDING_STORE_DIR = _saved_root
            __import__("shutil").rmtree(tmpd, ignore_errors=True)

        # --- 24 (P0-3 race): reap_claim revalidates atomically — a row reactivated after candidate
        # selection is NOT deleted (grace alone can't catch this).
        import tempfile as _tf2
        from backend.pipeline import recording_store as _rs2
        _cleanup()
        tmpd2 = _tf2.mkdtemp(prefix="mtest_reapclaim_")
        aged = _PREFIX + uuid.uuid4().hex[:10]
        fp = os.path.join(tmpd2, f"{aged}_r.wav")
        with open(fp, "wb") as fh:
            fh.write(b"q" * 10)
        db.enqueue_recording(aged, "r", "https://p.invalid/r", {})
        db.set_recording(aged, status="done", local_path=fp)
        with db._conn() as c, c.cursor() as cur:   # make it look aged-out
            cur.execute("UPDATE recordings SET updated_at='2000-01-01' WHERE id=%s", (aged,))
        cutoff = "2001-01-01T00:00:00+00:00"
        # simulate reactivation AFTER candidate selection: a retranscribe flips it back to active
        db.reset_for_retranscribe(aged)
        claimed = db.reap_claim(aged, cutoff)      # must refuse — row no longer terminal/aged
        assert claimed is False and os.path.exists(fp), "24 reactivated row NOT reaped (atomic revalidate)"
        __import__("shutil").rmtree(tmpd2, ignore_errors=True)

        # --- 25 (P0-3): an active '.part' (owner currently ingest_status='running') is protected
        _cleanup()
        act = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(act, "r", "https://p.invalid/r", {}, ingest_status="queued")
        db.set_recording(act, ingest_status="running")
        running = db.running_ingest_ids()
        assert act in running, f"25 running id reported: {running}"

        # --- 26 (P0.3/P0.4): a V2 result persists turns with AUTHORITATIVE roles, and the recording
        # stays rollback-claimable (no lost queued work on activate/rollback).
        _cleanup()
        v2j = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(v2j, "r.wav", "https://p.invalid/r.wav", {}, ingest_status="queued")
        db.set_ingest_result(v2j, ingest_status="done", local_path="/tmp/r.wav", audio_sha256="x", audio_bytes=1)
        db.set_recording(v2j, status="done")
        v2_result = {
            "roles": {"agent": "S1", "customer": "S2"},
            "speaker_roles": {"S1": "AGENT", "S2": "CUSTOMER", "S3": "AGENT"},   # S3 = agent fragment
            "turns": [{"speaker": "S1", "start": 0, "end": 2, "text": "a", "text_translated": "a"},
                      {"speaker": "S3", "start": 2, "end": 4, "text": "b", "text_translated": "b"}],
            "stats": {"per_speaker": {}}, "elapsed_seconds": 1.0,
        }
        db.record_run(v2j, "transcribe", {}, v2_result)
        with db._conn() as c, c.cursor() as cur:
            cur.execute("SELECT speaker, role FROM turns WHERE recording_id=%s ORDER BY idx", (v2j,))
            rows = dict(cur.fetchall())
        assert rows.get("S3") == "agent", f"26 fragment turn persisted with authoritative role: {rows}"
        # rollback safety: a still-queued durable recording is re-claimable (V1 or V2) with its local file
        rb = _PREFIX + uuid.uuid4().hex[:10]
        db.enqueue_recording(rb, "r.wav", "https://p.invalid/r.wav", {}, ingest_status="queued")
        db.set_ingest_result(rb, ingest_status="done", local_path="/tmp/rb.wav", audio_sha256="y", audio_bytes=1)
        db.requeue_running()                      # simulate a restart during activate/rollback
        g = db.claim_transcribe()
        assert g and g["id"] == rb and g["local_path"] == "/tmp/rb.wav", \
            f"26 durable queued recording re-claimable after restart (no loss): {g}"

        # --- 27 (P0.14 Priority 1): translation/admission requeue is DURABLE on real Postgres. The
        #     request_params dict must be adapted (a bare dict raised "cannot adapt type 'dict'", leaving
        #     the row stuck 'running' forever). Verify queued → running → retry(queued) → running → done,
        #     the counter persists across the requeue, and a stale error clears on success.
        _cleanup(); db.set_transcription_paused(False)
        r27, = _mk(1)
        g1 = db.claim_transcribe()
        assert g1 and g1["id"] == r27, "27 claim -> running"
        p2 = dict(g1.get("request_params") or {}); p2["_translate_attempts"] = 1
        db.set_recording(r27, status="queued", stage="Queued (translation retry)", request_params=p2,
                         error="translation_incomplete: retry 1/3")          # would crash pre-fix
        assert db.get_request_params(r27).get("_translate_attempts") == 1, "27 dict adapted + counter persisted"
        g2 = db.claim_transcribe()
        assert g2 and g2["id"] == r27, "27 requeued row re-claimable (running again) — not stuck"
        db.set_recording(r27, status="done", stage="Done", error=None)
        with db._conn() as c, c.cursor() as cur:
            cur.execute("SELECT status, error FROM recordings WHERE id=%s", (r27,))
            status27, error27 = cur.fetchone()
        assert status27 == "done" and error27 is None, f"27 done + stale error cleared: {status27}/{error27}"

        # --- 28 (P0.14 gap 4): a manual retranscribe resets BOTH bounded-retry counters so a fresh run
        #     starts with a full budget (not instantly exhausted by prior transient failures).
        _cleanup(); db.set_transcription_paused(False)
        r28, = _mk(1)
        db.merge_request_params(r28, {"_admission_attempts": 2, "_translate_attempts": 1, "language": "ml"})
        assert db.get_request_params(r28).get("_admission_attempts") == 2, "28 counters set"
        assert db.reset_for_retranscribe(r28) is True, "28 reset applied"
        rp28 = db.get_request_params(r28)
        assert "_admission_attempts" not in rp28 and "_translate_attempts" not in rp28, \
            f"28 both counters dropped on retranscribe: {rp28}"
        assert rp28.get("language") == "ml", "28 other request params preserved"

        # --- 29 (D2 recovery): requeue_stage_gpu on REAL Postgres — the jsonb || json operator fix, the
        #     atomic merge that PRESERVES a concurrently-set custom scorecard template, independent per-stage
        #     counters, queued status + persisted retry delay, and automatic recovery with no app restart.
        _cleanup(); db.set_transcription_paused(False)
        from datetime import timezone as _tz, timedelta as _td
        r29 = _mk_done_stage(summary=True)
        # a concurrently-supplied custom scorecard template lives in request_params; it must survive requeue.
        db.merge_request_params(r29, {"scorecard": [{"category": "Compliance", "weight": 5}],
                                      "scorecard_version": "tenantX-v3"})
        future = datetime.now(_tz.utc) + _td(seconds=30)
        db.requeue_stage_gpu(r29, "summary", next_attempt_at=future,
                             retry_key="_summary_gpu_retries", retry_val=1)      # would crash pre-fix (|| json)
        with db._conn() as c, c.cursor() as cur:
            cur.execute("SELECT summary_status, next_attempt_at FROM recordings WHERE id=%s", (r29,))
            ss29, na29 = cur.fetchone()
        rp29 = db.get_request_params(r29)
        assert ss29 == "queued", f"29 requeue sets summary_status=queued: {ss29}"
        assert na29 is not None and na29 > datetime.now(_tz.utc), "29 persisted future retry delay"
        assert rp29.get("_summary_gpu_retries") == 1, f"29 counter merged: {rp29}"
        assert rp29.get("scorecard") == [{"category": "Compliance", "weight": 5}] and \
            rp29.get("scorecard_version") == "tenantX-v3", f"29 custom scorecard template PRESERVED: {rp29}"
        # independent counters: a scorecard (analytics) requeue must not touch the summary counter
        db.set_recording(r29, analytics_status="queued")
        db.requeue_stage_gpu(r29, "analytics", next_attempt_at=future,
                             retry_key="_analytics_gpu_retries", retry_val=2)
        rp29b = db.get_request_params(r29)
        assert rp29b.get("_summary_gpu_retries") == 1 and rp29b.get("_analytics_gpu_retries") == 2, \
            f"29 independent per-stage counters: {rp29b}"
        assert rp29b.get("scorecard_version") == "tenantX-v3", "29 template still preserved after 2nd merge"
        # NOT claimable while the delay is in the future (no tight loop)...
        assert db.claim_stage("summary") is None, "29 delayed stage not claimed early"
        # ...auto-recovers once the delay passes — WITHOUT any app restart, via the normal claim loop.
        db.set_recording(r29, next_attempt_at=datetime.now(_tz.utc) - _td(seconds=1))
        g29 = db.claim_stage("summary")
        assert g29 and g29["id"] == r29, "29 stage auto-recovers (re-claimable) once the retry delay elapses"
        assert (db.get_request_params(r29) or {}).get("scorecard_version") == "tenantX-v3", \
            "29 template survives all the way to re-claim"

        print("maintenance integration tests OK — 29 scenarios "
              f"(FIFO order {order == [a, b, cjob]}, concurrency {len(jobs)} jobs no-loss/no-dup, "
              "durable-ingest claim/gate/requeue/resume, requeue dict-adapt + retranscribe reset, "
              "D2 requeue_stage_gpu jsonb-merge + template preservation + auto-recovery)")
    finally:
        db.set_transcription_paused(False)
        _cleanup()


if __name__ == "__main__":
    main()
