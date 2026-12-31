"""Durable, concurrent job runner backed by Postgres.

Recordings are enqueued to Postgres (status='queued'); a pool of worker threads
claims them with `SELECT … FOR UPDATE SKIP LOCKED` and runs the pipeline. Because
the queue lives in the DB, queued work survives restarts, and extra worker
machines can pull from the same `DATABASE_URL` — scale out by adding workers/GPUs
with no code change. Live progress (stage/detail) is kept in memory and merged
into status reads; the durable state (queued/running/done + result) is in Postgres.
"""
import json
import logging
import os
import shutil
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config, db, gemini_quota, public, webhooks
from .config import DATA_DIR, GEMINI_LIVE_ROUTING_ENABLED, WORKER_CONCURRENCY
from .pipeline import recording_store, runner

log = logging.getLogger(__name__)

_live: dict = {}                 # {jid: {"stage":..., "detail":...}} transient progress
_live_lock = threading.Lock()
_wake = threading.Event()        # nudges idle workers when new work is enqueued
_started = False
_start_lock = threading.Lock()

# Live-resizable pool. `_desired` is the LIVE target worker count (may be autoscaled above the
# baseline); `_live_count` is how many worker threads are actually alive. Growing spawns threads
# immediately; shrinking lets surplus workers retire after their current job. `_baseline` is the
# admin-set resting floor autoscaling returns to; `_autoscale` toggles the autoscaler.
_desired: int | None = None
_live_count = 0
_pool_lock = threading.Lock()
_baseline: int | None = None
_autoscale = False
_autoscale_max: int | None = None    # live ceiling a burst may reach (falls back to config.AUTOSCALE_MAX)
_autoscale_stop = threading.Event()
_ingest_stop = threading.Event()         # stops the dedicated ingestion pool
_ingest_started = False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _retry_at(attempts: int):
    """Future timestamp for a bounded transient requeue: base×attempts, capped — spaces retries so a
    short outage doesn't exhaust the budget and the oldest failure can't continuously re-claim a worker."""
    wait = min(config.V2_RETRY_BACKOFF_MAX_S, config.V2_RETRY_BACKOFF_BASE_S * max(1, attempts))
    return datetime.now(timezone.utc) + timedelta(seconds=wait)


def _use_v2() -> bool:
    """True iff the VALIDATED pipeline config selects V2. config.resolved_pipeline() fails CLOSED on an
    invalid/mismatched/conflicting config (raising PipelineConfigError) rather than silently running V1
    — so a bad config never quietly falls through to V1/Gemini. Read at call time (flag flip + recreate)."""
    ver, enabled = config.resolved_pipeline()
    return ver == "v2" and enabled


def _set_live(jid, **kw):
    with _live_lock:
        _live.setdefault(jid, {}).update(kw)


def _clear_live(jid):
    with _live_lock:
        _live.pop(jid, None)


def _record_run(jid, run_type, params, result):
    try:
        db.record_run(jid, run_type, params, result)
    except Exception as e:
        print(f"[db] record_run({run_type}) failed for {jid}: {e}", flush=True)


# ---------------------------------------------------------------- public API
def create_job(src, filename, model=None, language=None, speakers=None, target_language=None,
               include_summary=False, include_analytics=False, callback_url=None,
               api_key_id=None) -> str:
    """Enqueue a recording. Returns immediately with a job id; workers process it.

    `api_key_id` tags the recording with the key that submitted it, so lifecycle
    webhooks fan out to THAT key's configured listener — this is how one shared ASR
    tool serves multiple environments (staging/prod) with a key per environment.
    `callback_url` (optional) overrides that with a per-request target.
    """
    jid = uuid.uuid4().hex[:12]
    final_stage = ("analytics" if include_analytics else
                   "summary" if include_summary else "transcribe")
    params = {
        "model": model, "language": language, "speakers": speakers,
        "target_language": target_language, "callback_url": callback_url,
        "api_key_id": api_key_id,
        "include_summary": include_summary, "include_analytics": include_analytics,
        "final_stage": final_stage,
    }
    # Strategy A: when durable ingestion is enabled, capture the audio BEFORE its signed URL can
    # expire. We route the row through acquisition first (ingest_status='queued'); a transcribe
    # worker only claims it once the audio is durably stored. Off by default → legacy lazy path.
    ingest_status = url_expires_at = tenant = acquire_deadline = None
    local_path = audio_sha256 = audio_bytes = None
    if config.V2_DURABLE_INGEST and _is_url(src):
        ingest_status = "queued"
        url_expires_at = recording_store.parse_url_expiry(src)
        tenant = _safe_tenant(api_key_id)
        # retries run until the URL expires; if the URL carries no expiry, a bounded default (we
        # don't assume the full ~6 h is available on an unknown URL).
        acquire_deadline = url_expires_at or (
            datetime.now(timezone.utc) + timedelta(seconds=config.INGEST_UNKNOWN_DEADLINE_S))
        # Best-effort SYNC acquire BEFORE 202 (opt-in): shrinks the accept→durable window to ~0 for
        # the common case. One fast attempt; on any failure, fall back to the async queue (never
        # block acceptance on a slow/unavailable provider). Response contract is unchanged.
        if config.V2_SYNC_ACQUIRE_AT_ACCEPT:
            try:
                dest = config.RECORDING_STORE_DIR / _safe_tenant(api_key_id)
                res = recording_store.acquire(
                    src, dest, jid, remaining_ttl_s=config.V2_SYNC_ACQUIRE_TIMEOUT_S,
                    max_retries=0)
                if res.ok:
                    ingest_status, local_path = "done", str(res.path)
                    audio_sha256, audio_bytes = res.sha256, res.nbytes
            except Exception as e:
                log.warning("sync-acquire at accept failed for %s (%s) — async fallback", jid, e)
    db.enqueue_recording(jid, filename, src, params, ingest_status=ingest_status,
                         url_expires_at=url_expires_at, tenant=tenant,
                         acquire_deadline=acquire_deadline, local_path=local_path,
                         audio_sha256=audio_sha256, audio_bytes=audio_bytes)
    start()
    _wake.set()
    return jid


def _is_url(src: str) -> bool:
    return isinstance(src, str) and src.split("://", 1)[0].lower() in ("http", "https")


def _safe_tenant(raw) -> str:
    """A filesystem-safe tenant subdir for per-tenant storage isolation."""
    s = "".join(ch for ch in str(raw or "default") if ch.isalnum() or ch in ("-", "_"))
    return s[:64] or "default"


def trigger_stage(jid, name, overrides=None) -> bool:
    """Queue an on-demand stage (summary|analytics) on a finished recording.

    `overrides` (optional) carries a per-tenant rubric for this run \u2014 persisted into
    the recording's request_params so the claiming worker picks it up; omit to use
    the ASR's configured default."""
    job = db.load_one(jid)
    if not job or job.get("status") != "done" or not job.get("result"):
        return False
    col = "summary_status" if name == "summary" else "analytics_status"
    if job.get(col) == "running":
        return True
    if overrides:
        db.merge_request_params(jid, overrides)
    db.set_recording(jid, **{col: "queued"})
    start()
    _wake.set()
    return True


def get_job(jid) -> dict:
    job = db.load_one(jid) or {}
    if job:
        with _live_lock:
            live = _live.get(jid)
        if live:
            job = {**job, **{k: v for k, v in live.items() if v is not None}}
        job.setdefault("stages", runner.STAGES)
    return job


def list_jobs(limit=None, offset=0, date_from=None, date_to=None, status=None, search=None,
              sort="created_at", direction="desc", tz=None) -> list:
    rows = db.list_recordings(limit=limit, offset=offset, date_from=date_from,
                              date_to=date_to, status=status, search=search,
                              sort=sort, direction=direction, tz=tz)
    with _live_lock:
        live = dict(_live)
    for r in rows:
        if r["id"] in live:
            r.update({k: v for k, v in live[r["id"]].items() if v is not None})
    return rows


def queue_status() -> dict:
    c = db.queue_counts()
    with _live_lock:
        running = [{"id": jid, "stage": v.get("stage"), "detail": v.get("detail")}
                   for jid, v in _live.items()]
    return {"workers": WORKER_CONCURRENCY,
            "configured_baseline": current_baseline(), "live_concurrency": current_concurrency(),
            "effective_ceiling": _hard_ceiling(), "v2_worker_ceiling": config.V2_WORKER_CEILING,
            "pipeline_version": config.ASR_PIPELINE_VERSION,
            "counts": {"queued": c["queued"], "running": c["running"]},
            "queued": [], "running": running, "active_stages": c["active_stages"]}


def retranscribe(jid: str) -> bool:
    # Ingest-aware reset so a job without durable audio returns to the ACQUISITION lifecycle rather
    # than stranding unclaimable in the transcription queue. Same bool contract as before.
    if not db.reset_for_retranscribe(jid):
        return False
    start()
    _wake.set()
    return True


def delete_job(jid: str) -> bool:
    job = db.load_one(jid)
    result = (job or {}).get("result") or {}
    out_json = result.get("out_json")
    if out_json and _within(out_json):
        shutil.rmtree(Path(out_json).parent, ignore_errors=True)
    src = result.get("input")
    if src and _within(src) and os.path.isfile(src):
        try:
            os.remove(src)
        except OSError:
            pass
    db.delete_task(jid)
    _clear_live(jid)
    return job is not None


def _within(path: str) -> bool:
    try:
        Path(path).resolve().relative_to(DATA_DIR.resolve())
        return True
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------- worker pool
def load_from_db():
    """Startup: ensure schema, put interrupted work back on the queue, start workers."""
    db.init_db()
    db.requeue_running()
    start()


def current_concurrency() -> int:
    """The LIVE target worker count (may be autoscaled above the baseline). Falls back to the boot
    default before start() runs."""
    return _desired if _desired is not None else max(1, WORKER_CONCURRENCY)


def current_baseline() -> int:
    """The admin-set resting concurrency — the floor autoscaling returns to when idle."""
    return _baseline if _baseline is not None else current_concurrency()


def autoscale_enabled() -> bool:
    return bool(_autoscale)


def _spawn(n: int) -> None:
    """Start n worker threads. Caller must hold _pool_lock."""
    global _live_count
    for _ in range(max(0, n)):
        _live_count += 1
        threading.Thread(target=_worker_loop, name=f"asr-worker-{_live_count}",
                         daemon=True).start()


def _hard_ceiling() -> int:
    """The absolute worker ceiling enforced on EVERY resize path. While V2 is active it is the
    conservative V2_WORKER_CEILING (default 1) — DB settings, manual resize and the autoscaler CANNOT
    exceed it, because every count change funnels through _resize() which clamps to this. V1 keeps its
    normal cap. Non-raising (uses parsed flags) so it's safe in the hot/loop paths."""
    if config.ASR_V2_ENABLED and config.ASR_PIPELINE_VERSION == "v2":
        return max(1, config.V2_WORKER_CEILING)
    return max(1, config.MAX_WORKER_CONCURRENCY)


def _resize(n: int) -> int:
    """Set the LIVE target worker count — grow instantly, shrink by retiring surplus workers between
    jobs. Does NOT persist; used by both the manual setter and the autoscaler. HARD-CLAMPED to
    _hard_ceiling() so the V2 ceiling can never be exceeded by any caller."""
    global _desired
    n = min(max(1, int(n)), _hard_ceiling())
    with _pool_lock:
        _desired = n
        if _live_count < n:
            _spawn(n - _live_count)
        # if _live_count > n, the extra workers exit themselves at the top of _worker_loop
    _wake.set()
    return n


def set_concurrency(n: int) -> int:
    """Admin action: set the resting BASELINE concurrency, persist it, and resize live to it.
    Autoscaling (when on) may still burst above this under load. Headroom validation is the
    caller's job (see admin_api / metrics.headroom)."""
    global _baseline
    n = max(1, int(n))
    _baseline = n
    try:
        db.set_setting("worker_concurrency", n)
    except Exception as e:
        print(f"[jobs] persist worker_concurrency failed: {e}", flush=True)
    eff = _resize(n)
    print(f"[jobs] worker concurrency baseline requested={n} effective={eff} "
          f"(ceiling={_hard_ceiling()})", flush=True)
    return eff


def set_autoscale(on: bool) -> bool:
    """Enable/disable autoscaling and persist. Turning it off settles the pool back to the baseline."""
    global _autoscale
    _autoscale = bool(on)
    try:
        db.set_setting("autoscale_enabled", _autoscale)
    except Exception as e:
        print(f"[jobs] persist autoscale_enabled failed: {e}", flush=True)
    if not _autoscale and _baseline is not None:
        _resize(_baseline)       # drop any burst back to the resting floor
    print(f"[jobs] autoscale {'enabled' if _autoscale else 'disabled'}", flush=True)
    return _autoscale


def autoscale_max() -> int:
    """Live autoscale ceiling (admin-settable), falling back to the config default."""
    from .config import AUTOSCALE_MAX
    return _autoscale_max if _autoscale_max is not None else AUTOSCALE_MAX


def set_autoscale_max(n: int) -> int:
    """Admin action: set + persist the autoscale ceiling (max workers a burst may use)."""
    global _autoscale_max
    _autoscale_max = max(1, int(n))
    try:
        db.set_setting("autoscale_max", _autoscale_max)
    except Exception as e:
        print(f"[jobs] persist autoscale_max failed: {e}", flush=True)
    print(f"[jobs] autoscale_max set to {_autoscale_max}", flush=True)
    return _autoscale_max


def requeue_failed() -> int:
    """Admin action: put every errored recording back on the queue. Returns the count."""
    n = db.requeue_failed()
    _wake.set()
    return n


def clear_failed() -> int:
    """Admin action: delete every errored recording (DB rows + files). Returns the count."""
    ids = [j["id"] for j in list_jobs(limit=100000, status="error")]
    for jid in ids:
        try:
            delete_job(jid)
        except Exception as e:
            print(f"[jobs] clear_failed: delete {jid} failed: {e}", flush=True)
    return len(ids)


def _autoscale_ceiling() -> int:
    """Highest live worker count autoscaling may use right now: bounded by autoscale_max() and the
    real-time VRAM/RAM headroom, so a burst never overcommits the shared GPU."""
    from . import metrics
    hr = metrics.headroom()
    ceiling = max(current_baseline(), min(autoscale_max(), hr.get("max_safe", current_concurrency())))
    return min(ceiling, _hard_ceiling())      # the V2 hard ceiling caps the autoscaler too


def _autoscaler_loop():
    """Burst the pool toward the backlog size when work piles up; settle back to the baseline after
    an idle cooldown. A no-op while autoscaling is off."""
    import time
    from .config import AUTOSCALE_INTERVAL_SEC, AUTOSCALE_COOLDOWN_SEC, AUTOSCALE_STEP
    idle_since = None
    while not _autoscale_stop.wait(AUTOSCALE_INTERVAL_SEC):
        try:
            if not _autoscale:
                idle_since = None
                continue
            # Maintenance mode: claims are blocked at the DB, so don't burst the pool toward a
            # growing (unclaimable) backlog — treat demand as 0 so workers settle to baseline.
            counts = db.queue_counts()
            ingest_demand = counts.get("ingest_queued", 0) + counts.get("ingest_running", 0)
            if db.transcription_paused():
                # Transcription claims are blocked, so don't burst toward the (unclaimable)
                # transcribe backlog — but durable ingestion is NOT paused, so scale to the
                # acquisition backlog to keep capturing audio before URLs expire.
                demand = ingest_demand
            else:
                demand = counts.get("queued", 0) + counts.get("running", 0) + ingest_demand
            cur = current_concurrency()
            if demand > cur:
                # scale UP toward the backlog, capped by the live headroom ceiling — drain fast
                target = min(demand, _autoscale_ceiling())
                if target > cur:
                    _resize(target)
                    print(f"[autoscale] backlog {demand} → {target} workers", flush=True)
                idle_since = None
            elif demand == 0 and cur > current_baseline():
                # idle → settle back to the baseline after a cooldown (avoids flapping)
                if idle_since is None:
                    idle_since = time.time()
                elif time.time() - idle_since >= AUTOSCALE_COOLDOWN_SEC:
                    target = max(current_baseline(), cur - AUTOSCALE_STEP)
                    _resize(target)
                    print(f"[autoscale] idle → {target} workers", flush=True)
                    idle_since = None if target <= current_baseline() else time.time()
            else:
                idle_since = None
        except Exception as e:
            print(f"[autoscale] error: {e}", flush=True)


def start():
    """Idempotently launch the worker pool + autoscaler, sized from persisted settings."""
    global _started, _baseline, _autoscale, _autoscale_max
    with _start_lock:
        if _started:
            return
        _started = True
    # FAIL CLOSED before any worker claims a job: an invalid/conflicting pipeline config raises here
    # (explicit startup error) rather than silently running V1.
    ver, enabled = config.resolved_pipeline()
    config.require_v2_preservation()   # V2 active ⇒ durable ingestion ON (preservation can't be disabled)
    if enabled and config.V2_REQUIRE_PRIMARY:
        # V2 must NOT activate if the primary Indic engine (Core) is missing/invalid/unusable — else it
        # would silently transcribe Malayalam with Whisper. Fail CLOSED before any worker claims a job.
        from .engines.asr import indic_core as _ic
        try:
            _ic.assert_primary_ready(full=config.V2_PRIMARY_FULL_READINESS)
        except Exception as e:
            raise config.PipelineConfigError(
                f"V2 primary engine (Indic Core) not ready: {e} — refusing to activate V2 "
                "(would silently degrade Malayalam to Whisper). Provision/repair the model first.")
    if enabled and config.V2_REQUIRE_TRANSLATION_SERVICE:
        # D1: do NOT block API/ingestion startup on sidecar readiness. The API + durable acquisition come up
        # immediately; GPU transcription WORKERS gate themselves at claim time (_transcription_gpu_ready) —
        # bounded, non-terminating. Register the external-busy probe (cheap) so GPU admissions wait for idle.
        _register_translation_busy_probe()    # G2
        print("[jobs] Arm E: API/ingestion start now; GPU transcription gated until the sidecar is "
              "ready+idle (checked at claim time, non-blocking)", flush=True)
    print(f"[jobs] pipeline config: version={ver} v2_enabled={enabled} "
          f"durable_ingest={config.V2_DURABLE_INGEST} worker_ceiling={_hard_ceiling()}", flush=True)
    from .config import AUTOSCALE_ENABLED_DEFAULT
    persisted = None
    try:
        persisted = db.get_setting("worker_concurrency")
    except Exception:
        pass
    _baseline = max(1, int(persisted)) if persisted else max(1, WORKER_CONCURRENCY)
    try:
        a = db.get_setting("autoscale_enabled")
        _autoscale = AUTOSCALE_ENABLED_DEFAULT if a is None else bool(a)
    except Exception:
        _autoscale = AUTOSCALE_ENABLED_DEFAULT
    try:
        am = db.get_setting("autoscale_max")
        if am is not None:
            _autoscale_max = max(1, int(am))
    except Exception:
        pass
    _resize(_baseline)
    threading.Thread(target=_autoscaler_loop, name="asr-autoscaler", daemon=True).start()
    print(f"[jobs] worker pool started: {_baseline} workers "
          f"(autoscale={'on' if _autoscale else 'off'})", flush=True)
    # Dedicated ingestion pool — only when durable ingestion is enabled, so prod (flag off) is
    # unchanged. Separate from the transcription pool → acquisition can't be starved.
    global _ingest_started
    if config.V2_DURABLE_INGEST and not _ingest_started:
        _ingest_started = True
        n = max(1, config.INGEST_WORKERS)
        for i in range(n):
            threading.Thread(target=_ingest_loop, name=f"asr-ingest-{i}", daemon=True).start()
        print(f"[jobs] ingestion pool started: {n} workers", flush=True)
        if config.INGEST_REAP_ENABLED:
            threading.Thread(target=_reap_loop, name="asr-ingest-reap", daemon=True).start()
            print("[jobs] automatic retention reaper started", flush=True)


def _worker_loop():
    global _live_count
    while True:
        # Honour a concurrency decrease: a surplus worker retires here, between jobs, so an
        # in-flight transcription is never interrupted.
        with _pool_lock:
            if _desired is not None and _live_count > _desired:
                _live_count -= 1
                print(f"[jobs] worker retired → {_live_count} live", flush=True)
                return
        try:
            did = _process_one()
        except Exception as e:
            print(f"[worker] error: {e}", flush=True)
            did = False
        if not did:
            _wake.wait(timeout=2.0)
            _wake.clear()


def _ingest_loop():
    """Dedicated acquisition thread — ONLY does durable ingestion, on its own pool so it is never
    starved by long/queued transcriptions or GPU pressure (review §2). Pause-independent."""
    pressured = False
    while not _ingest_stop.is_set():
        # Storage admission (review §3): under disk/cap pressure, DON'T claim — leave rows durably
        # 'queued' and back off, rather than start a download we can't land. Surfaced loudly, never
        # a silent drop. (Jobs whose URL expires meanwhile become visible url_expired errors.)
        try:
            st = recording_store.storage_status(
                count_store_bytes=config.INGEST_MAX_STORAGE_BYTES > 0)
        except Exception as e:
            st = {"admit": True, "reason": f"status-check failed: {e}"}
        if not st.get("admit", True):
            if not pressured:
                log.warning("ingest STORAGE PRESSURE — pausing acquisition: %s", st.get("reason"))
                pressured = True
            _ingest_stop.wait(timeout=15.0)
            continue
        if pressured:
            log.warning("ingest storage recovered — resuming acquisition")
            pressured = False
        try:
            claim = db.claim_ingest()
        except Exception as e:
            print(f"[ingest] claim error: {e}", flush=True)
            claim = None
        if claim:
            try:
                _run_ingest(claim)
            except Exception as e:
                print(f"[ingest] run error: {e}", flush=True)
        else:
            _wake.wait(timeout=2.0)
            _wake.clear()


def _reap_loop():
    """Automatic retention sweep (opt-in). A single owner runs it per cycle via a Postgres advisory
    lock, so multiple app instances don't race. Observable: last stats persisted to settings; errors
    logged. The candidate query + exists-guard keep it safe against live claims/retries."""
    while not _ingest_stop.wait(timeout=config.INGEST_REAP_INTERVAL_S):   # wait first; don't reap on boot
        try:
            # reap() itself takes the advisory lock (single-owner across instances AND vs a manual
            # reap); it returns {"skipped": ...} if another cleanup already holds it.
            stats = recording_store.reap(dry_run=False)
            db.set_setting("ingest_reap_last", {**stats, "at": _now()})
            if stats.get("skipped"):
                log.info("reap skipped: %s", stats["skipped"])
            elif stats.get("errors"):
                log.warning("reap completed WITH ERRORS: %s", stats)
            else:
                log.info("reap: retained=%d orphans=%d partials=%d skipped_young=%d",
                         stats.get("retained_deleted", 0), stats.get("orphans_deleted", 0),
                         stats.get("partials_deleted", 0), stats.get("skipped_young", 0))
        except Exception as e:
            log.warning("reap loop error: %s", e)


_sidecar_ready_confirmed = False


def _sidecar_ready(url: str) -> bool:
    """D1: True once the sidecar's /health reports ready===True (sticky — a loaded model stays loaded for
    this process). Fail-closed on unreachable/not-ready. Non-terminating."""
    global _sidecar_ready_confirmed
    if _sidecar_ready_confirmed:
        return True
    import json as _json
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5) as r:
            body = _json.loads(r.read().decode("utf-8"))
        if isinstance(body, dict) and body.get("ready") is True:
            _sidecar_ready_confirmed = True
            return True
    except Exception:
        pass
    return False


def _transcription_gpu_ready() -> bool:
    """D1: may a worker CLAIM a GPU transcription now? Arm E transcription needs the IndicTrans2 sidecar
    READY and IDLE. Non-blocking, bounded, FAIL-CLOSED — never terminates the app; workers just retry. Other
    pipelines (no external translator) are always allowed. The fine-grained per-stage safety is still the
    gpu_slot external-busy gate inside the pipeline."""
    try:
        ver, enabled = config.resolved_pipeline()
    except Exception:
        return False                                       # misconfig → don't process (fail closed)
    if not enabled or config.candidate_config().get("translator") != "indictrans2":
        return True
    if not config.V2_REQUIRE_TRANSLATION_SERVICE:
        return True
    url = os.getenv("INDICTRANS2_SIDECAR_URL", "").strip()
    if not url:
        return False                                       # Arm E with no URL → unsafe
    return _sidecar_ready(url) and not _translation_service_busy(url)


def _stage_gpu_ready() -> bool:
    """D2 recovery: a V2 summary/scorecard (Qwen) stage must not be CLAIMED while the external sidecar is
    busy/uncertain — otherwise it would claim → be refused admission → requeue (churn). Only the sidecar
    IDLE state matters here (these use Qwen, not IndicTrans2); the gpu_slot ext-busy gate still re-checks at
    EXECUTION time in case readiness changes after claiming. Non-Arm-E / non-V2 → always ready."""
    if not _use_v2() or config.candidate_config().get("translator") != "indictrans2":
        return True
    if not config.V2_REQUIRE_TRANSLATION_SERVICE:
        return True
    url = os.getenv("INDICTRANS2_SIDECAR_URL", "").strip()
    if not url:
        return False                                       # Arm E with no URL → unsafe
    return not _translation_service_busy(url)


def _process_one() -> bool:
    # Transcription pool: ingestion runs on its OWN pool (_ingest_loop), so acquisition capacity is
    # guaranteed and never starved by transcription. This pool only transcribes + runs stages.
    # D1: gate GPU transcription on the sidecar being ready+idle — but ONLY the transcribe claim, so queued
    # summary/analytics (Qwen, guarded by the gpu_slot ext-busy gate) and ingestion are never blocked by it.
    if _transcription_gpu_ready():
        claim = db.claim_transcribe()
        if claim:
            _run_transcribe(claim)
            return True
    # D2: gate summary/scorecard claims on the sidecar being idle (avoids claim→refuse→requeue churn); a
    # refusal after claiming is still recovered by _run_stage's bounded requeue.
    if _stage_gpu_ready():
        claim = db.claim_stage("summary")
        if claim:
            _run_stage(claim, "summary")
            return True
        claim = db.claim_stage("analytics")
        if claim:
            _run_stage(claim, "analytics")
            return True
    return False


def _acquire_deadline(claim):
    """Hard stop for acquisition retries: the URL's expiry when known, else a bounded default.
    We do NOT assume every URL has the full ~6 h — we use the parsed value or a conservative default."""
    dl = claim.get("acquire_deadline") or claim.get("url_expires_at")
    if dl is not None:
        return dl
    return datetime.now(timezone.utc) + timedelta(seconds=config.INGEST_UNKNOWN_DEADLINE_S)


def _run_ingest(claim):
    """Durably acquire a recording before its signed URL expires (Strategy A). Never discards the job.
    Does a SHORT in-claim burst (threads aren't held); anything still transient and inside the
    acquisition deadline is RESCHEDULED in the DB (next_attempt_at) for a later claim — persistent,
    restart-surviving, long-horizon retry. Terminal only on a permanent failure or past the deadline."""
    import random
    jid = claim["id"]
    src = claim["source"]
    attempts0 = claim.get("ingest_attempts") or 0
    tenant = _safe_tenant(claim.get("tenant"))
    dest = config.RECORDING_STORE_DIR / tenant
    deadline = _acquire_deadline(claim)
    now = datetime.now(timezone.utc)
    remaining = (deadline - now).total_seconds()

    _set_live(jid, stage="Acquiring", detail=None)
    db.set_recording(jid, stage="Acquiring")
    recording_store.reserve_download()       # count this in-flight download against the budget now
    res = None
    try:
        res = recording_store.acquire(src, dest, jid, remaining_ttl_s=remaining,
                                      max_retries=config.INGEST_INCLAIM_RETRIES,
                                      backoff_cap=config.INGEST_INCLAIM_BACKOFF_CAP)
    except Exception as e:
        db.set_ingest_result(jid, ingest_status="error", ingest_attempts=attempts0 + 1,
                             ingest_error=f"acquire_crash:{type(e).__name__}",
                             ingest_failure_category="permanent",
                             status="error", error=f"ingest: {type(e).__name__}: {e}")
        recording_store.release_download(ok=False)
        webhooks.emit(get_job(jid), "error")
        _clear_live(jid)
        return
    total = attempts0 + res.attempts
    if res.ok:
        recording_store.release_download(nbytes=res.nbytes, ok=True)   # bytes count now, not next walk
        db.set_ingest_result(jid, ingest_status="done", local_path=str(res.path),
                             audio_sha256=res.sha256, audio_bytes=res.nbytes,
                             ingest_attempts=total)
        log.info("ingest ok %s (%d bytes, %d attempts)", jid, res.nbytes, total)
        _wake.set()
        _clear_live(jid)
        return

    recording_store.release_download(ok=False)
    past_deadline = datetime.now(timezone.utc) >= deadline
    if res.transient and not past_deadline:
        # RESCHEDULE for a later claim — no thread held asleep; schedule persists across restarts.
        wait = recording_store.next_retry_interval(total, random.Random(f"{jid}:{total}"))
        nxt = datetime.now(timezone.utc) + timedelta(seconds=wait)
        nxt = min(nxt, deadline)                 # never schedule past the deadline
        db.reschedule_ingest(jid, next_attempt_at=nxt, ingest_attempts=total,
                             category="transient", ingest_error=res.reason)
        log.info("ingest retry scheduled %s reason=%s attempts=%d next=%s",
                 jid, res.reason, total, nxt.isoformat())
        _clear_live(jid)
        return

    # Terminal: a permanent failure, or transient but the acquisition deadline has passed → visible.
    category = "expired" if (past_deadline or res.reason == "url_expired") else "permanent"
    db.set_ingest_result(jid, ingest_status="error", ingest_attempts=total,
                         ingest_error=res.reason, ingest_failure_category=category,
                         status="error", error=f"download_failed:{res.reason}")
    log.warning("ingest FAILED(terminal) %s reason=%s category=%s attempts=%d detail=%s",
                jid, res.reason, category, total, res.detail)
    webhooks.emit(get_job(jid), "error")
    _clear_live(jid)


def _assert_translation_service_ready() -> None:
    """F2 fail-closed gate: if the resolved translator needs an external service (Arm E → IndicTrans2
    sidecar), don't let V2 activate until that service reports ready — otherwise Arm E would silently route
    every turn to the Qwen fallback. No external translator required (Qwen/default) → no-op. Bounded wait
    for the sidecar's model warm-up; raises PipelineConfigError on timeout/unreachable/not-set."""
    import json as _json
    import time as _time

    translator = config.candidate_config().get("translator")
    if translator != "indictrans2":
        return
    url = os.getenv("INDICTRANS2_SIDECAR_URL", "").strip()
    if not url:
        raise config.PipelineConfigError(
            "Arm E selected (translator=indictrans2) but INDICTRANS2_SIDECAR_URL is not set — refusing to "
            "activate V2 (would silently route every turn to the Qwen fallback).")
    deadline = _time.monotonic() + config.V2_TRANSLATION_SERVICE_WAIT_S
    last = ""
    ready = False
    while _time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=5) as r:
                body = _json.loads(r.read().decode("utf-8"))
            if body.get("ready") is True:
                ready = True
                break
            last = f"not ready (status={body.get('status')})"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        _time.sleep(3)
    if not ready:
        raise config.PipelineConfigError(
            f"IndicTrans2 translation service not ready at {url} within "
            f"{config.V2_TRANSLATION_SERVICE_WAIT_S:.0f}s ({last}) — refusing to activate Arm E.")
    # NOTE: the IDLE / restart-safety check (D1 req5 — "a prior request may still be running after a crash")
    # is NOT done here any more. It moved to the per-claim worker gate (_transcription_gpu_ready), which
    # checks busy before EVERY transcription claim — so a worker never processes while the sidecar is busy,
    # without blocking API/ingestion startup. This helper now only asserts READINESS (its original F2 role).
    print(f"[jobs] IndicTrans2 translation service ready at {url}", flush=True)


def _register_translation_busy_probe() -> None:
    """G2: register the external-busy probe so every subsequent app GPU admission waits for the sidecar to
    be idle (e.g. after a translate client-timeout that left it running). Called from start() ONLY when Arm
    E is active — kept out of the readiness ASSERT so unit-testing the assert never mutates global state."""
    if config.candidate_config().get("translator") != "indictrans2":
        return
    from .infrastructure import gpu_scheduler
    url = os.getenv("INDICTRANS2_SIDECAR_URL", "").strip()
    gpu_scheduler.register_external_busy(lambda: _translation_service_busy(url))
    print("[jobs] external-busy probe registered (GPU admission waits for IndicTrans2 idle)", flush=True)


def _translation_service_busy(url: str | None = None) -> bool:
    """G2: True if the IndicTrans2 sidecar is executing/queued OR its state is UNCERTAIN (unreachable /
    malformed) — fail-closed so the GPU is never assumed free on uncertainty. Hits /status (which never
    takes the sidecar's execution lock), so it answers even mid-inference."""
    import json as _json
    url = url or os.getenv("INDICTRANS2_SIDECAR_URL", "").strip()
    if not url:
        return True                                        # Arm E with no URL → unsafe → busy
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/status", timeout=5) as r:
            body = _json.loads(r.read().decode("utf-8"))
    except Exception:
        return True                                        # unreachable / malformed JSON → fail closed (busy)
    # D3: IDLE only when ready is EXPLICITLY boolean True and busy is EXPLICITLY boolean False. Missing
    # fields ({}), wrong types ("false"/0/None), etc. all FAIL CLOSED (busy) — never inferred as idle.
    if isinstance(body, dict) and body.get("ready") is True and body.get("busy") is False:
        return False
    return True


def _translation_material_incomplete(tr: dict) -> bool:
    """M8: is a V2 recording's English shortfall MATERIAL (→ error/retry) rather than an isolated turn we
    deliver with a warning? Material when nothing translated, or when unresolved English turns are >= the
    configured fraction of the required turns (same 50% safeguard as transcription). Pure — no DB/IO.

    A transient (server-unreachable) failure is handled separately by the bounded requeue and is NOT decided
    here. An isolated, non-transient shortfall returns False: the call is delivered, native preserved,
    translation.complete stays false, the 'translation_incomplete' warning stays — but it is not an error."""
    required = int(tr.get("turns_requiring") or 0)
    translated = int(tr.get("turns_translated") or 0)
    missing = max(0, int(tr.get("missing") or (required - translated)))
    if required <= 0 or missing <= 0:
        return False
    if translated <= 0:
        return True                                   # produced NO English at all while it was required
    return missing >= required * config.V2_UNRESOLVED_MATERIAL_RATIO


def _run_transcribe(claim):
    jid = claim["id"]
    # Prefer the durably-acquired local file (Strategy A); fall back to the URL for legacy/lazy rows.
    local = claim.get("local_path")
    if local and not Path(local).exists():
        # Acquired file vanished (disk sweep, manual delete, volume issue) — don't trust a stale
        # path. Fall back to the source URL (may still be valid); the runner re-downloads lazily.
        log.warning("local_path missing for %s (%s) — falling back to source URL", jid, local)
        local = None
    src = local or claim["source"]
    p = claim.get("request_params") or {}

    def on_stage(name):
        _set_live(jid, stage=name, detail=None)
        db.set_recording(jid, stage=name)

    def on_progress(detail):
        _set_live(jid, detail=detail)

    result = None
    if _use_v2():
        # V2 pipeline (diarize→LID→Indic-Core/Whisper→Qwen translate→roles). Self-hosted, no Gemini.
        # Imported lazily so a V1-only deploy never loads the V2 engine stack. A V2 failure is a
        # visible error (no silent fall-through to V1 — never mix pipelines on one recording).
        from .infrastructure.gpu_scheduler import GpuAdmissionError
        # Allow a bounded GPU-admission retry only while budget remains; on the LAST allowed attempt the
        # runner stops raising and completes, so the completeness safeguard decides deliver-vs-error
        # (P0.18 defect 1: don't deliver immediately, but don't loop forever either).
        _adm_so_far = int(p.get("_admission_attempts") or 0)
        _allow_adm_retry = _adm_so_far < (config.V2_ADMISSION_MAX_REQUEUES - 1)
        try:
            from .pipeline import runner_v2
            result = runner_v2.transcribe_only_v2(
                src, language=p.get("language"), speakers=p.get("speakers"),
                target_language=(p.get("target_language") or "English"),
                on_stage=on_stage, on_progress=on_progress, work_id=jid,
                allow_admission_retry=_allow_adm_retry)
        except GpuAdmissionError as e:
            # Transient GPU shortage (e.g. the required primary engine couldn't be admitted). Bounded-
            # requeue and wait for memory to free — NEVER a permanent error and NEVER a secondary-engine
            # substitution. Bounded to avoid an infinite loop if the shortage is structural.
            attempts = int(p.get("_admission_attempts") or 0) + 1
            maxa = config.V2_ADMISSION_MAX_REQUEUES
            if attempts < maxa:
                p2 = dict(p); p2["_admission_attempts"] = attempts
                db.set_recording(jid, status="queued", stage="Queued (GPU busy)", request_params=p2,
                                 next_attempt_at=_retry_at(attempts),
                                 error=f"gpu_admission (transient): {e} — requeue {attempts}/{maxa}")
                _clear_live(jid)
                log.warning("V2 primary GPU admission deferred for %s — requeue %d/%d", jid, attempts, maxa)
                _wake.set()
                return
            db.set_recording(jid, status="error",
                             error=f"gpu_admission exhausted after {attempts} attempts: {e}")
            _clear_live(jid)
            webhooks.emit(get_job(jid), "error")
            return
        except Exception as e:
            db.set_recording(jid, status="error", error=f"v2: {type(e).__name__}: {e}")
            _clear_live(jid)
            webhooks.emit(get_job(jid), "error")
            return
    else:
        if GEMINI_LIVE_ROUTING_ENABLED and gemini_quota.try_reserve():
            try:
                result = runner.transcribe_with_gemini(
                    src, on_stage=on_stage, on_progress=on_progress, work_id=jid)
            except Exception as e:
                # ANY failure here falls through to the existing Whisper path below.
                log.warning("Gemini live routing failed for %s (%s: %s) -- falling back to Whisper",
                            jid, type(e).__name__, e)
                result = None
        if result is None:
            try:
                result = runner.transcribe_only(
                    src, model=p.get("model"), language=p.get("language"),
                    speakers=p.get("speakers"), target_language=p.get("target_language"),
                    on_stage=on_stage, on_progress=on_progress, work_id=jid)
            except Exception as e:
                db.set_recording(jid, status="error", error=f"{type(e).__name__}: {e}")
                _clear_live(jid)
                webhooks.emit(get_job(jid), "error")
                return

    # P0.16: a V2 recording where SPEECH chunks were lost to engine crashes/rejections (after bounded
    # alternate-engine recovery) is NOT a clean success. Native text (the chunks that did transcribe) is
    # preserved in `result`; mark an explicit error + warning, no `transcribed` event, repeatable. Not
    # auto-requeued (an engine crash is usually deterministic; retranscribe re-runs on demand).
    txs = (result or {}).get("transcription") or {}
    if _use_v2() and txs and not txs.get("complete", True):
        crashed = txs.get("failed_chunks", 0)
        unresolved = txs.get("unresolved_chunks", 0)
        db.set_recording(jid, status="error", stage="Done", result=result,
                         error=f"transcription_incomplete: {crashed} chunk(s) lost to engine crashes, "
                               f"{unresolved} unresolved; recording is materially incomplete")
        _clear_live(jid)
        _record_run(jid, "transcribe", result.get("params"), result)
        log.warning("transcription materially incomplete for %s — crashed=%s unresolved=%s",
                    jid, crashed, unresolved)
        webhooks.emit(get_job(jid), "error")
        return

    # P0.14: a V2 recording whose REQUIRED English translation is incomplete must NOT be marked done or
    # emit a successful "transcribed" event. Native text is already in `result` and is preserved whatever
    # we do next. Transient (server-unreachable) failures are bounded-retried via requeue; otherwise it
    # becomes an explicit error through the existing contract. Repeatable on request (retranscribe).
    tr = (result or {}).get("translation") or {}
    if _use_v2() and tr.get("required") and not tr.get("complete"):
        attempts = int(p.get("_translate_attempts") or 0) + 1
        maxa = config.V2_TRANSLATE_MAX_ATTEMPTS
        missing = tr.get("missing")
        if tr.get("transient_failure") and attempts < maxa:
            # bounded requeue: keep the native-bearing result visible, no success event emitted.
            p2 = dict(p); p2["_translate_attempts"] = attempts
            db.set_recording(jid, status="queued", stage="Queued (translation retry)",
                             request_params=p2, result=result, next_attempt_at=_retry_at(attempts),
                             error=f"translation_incomplete: {missing} turn(s) missing English — "
                                   f"retry {attempts}/{maxa}")
            _clear_live(jid)
            log.warning("translation incomplete for %s (%s missing) — requeue %d/%d", jid, missing, attempts, maxa)
            _wake.set()
            return
        # M8: only a MATERIAL English shortfall becomes an error. An isolated, non-transient untranslated
        # turn is delivered (native preserved, translation.complete stays false, warning kept) — it does NOT
        # fail an otherwise useful recording.
        if _translation_material_incomplete(tr):
            db.set_recording(jid, status="error", stage="Done", result=result,
                             error=f"translation_incomplete: {missing} turn(s) missing required English "
                                   f"after {attempts} attempt(s)")
            _clear_live(jid)
            _record_run(jid, "transcribe", result.get("params"), result)
            webhooks.emit(get_job(jid), "error")
            return
        log.info("translation isolated-incomplete for %s (%s/%s missing) — delivering with warning",
                 jid, missing, tr.get("turns_requiring"))
        # fall through to the success path: delivered as done with the incomplete flag + warning intact.

    # error=None clears any stale message left by a prior bounded requeue (P0.14 review gap 4) so a
    # successful retry doesn't retain "translation_incomplete …"/"gpu_admission …".
    db.set_recording(jid, status="done", stage="Done", result=result, error=None, next_attempt_at=None)
    _clear_live(jid)
    _record_run(jid, "transcribe", result.get("params"), result)
    webhooks.emit(get_job(jid), "transcribed")

    # All-in-one path: chain the requested on-demand stages onto the queue.
    if p.get("include_summary"):
        db.set_recording(jid, summary_status="queued")
        _wake.set()
    elif p.get("include_analytics"):
        db.set_recording(jid, analytics_status="queued")
        _wake.set()


def _stage_output_error(out) -> str | None:
    """P0.15: the required stage output is only VALID if it's a non-empty dict without an `error` marker.
    add_summary/add_analytics swallow their LLM failures into {"error": ...} (and never re-raise), so the
    stage must inspect the payload — not just the absence of an exception — before claiming success."""
    if not isinstance(out, dict) or not out:
        return "empty output"
    if out.get("error"):
        return str(out["error"])
    return None


def _run_stage(claim, stage):
    jid = claim["id"]
    result = claim.get("result_json") or {}
    p = claim.get("request_params") or {}
    key = "summary" if stage == "summary" else "analytics"
    _set_live(jid, stage=("Summarizing" if stage == "summary" else "Analyzing"))
    # D2: V2 summary/scorecard are GPU (Qwen) ops — route them through the GPU scheduler so the external
    # busy-gate blocks them while IndicTrans2 is busy/uncertain, and VRAM is reserved with the existing Qwen
    # estimate. V1 is UNCHANGED (nullcontext). Single, non-nested acquisition → no deadlock. A fail-closed
    # admission raises → caught below → explicit stage error → re-triggerable (bounded retry preserved).
    import contextlib as _ctx
    from .infrastructure.gpu_scheduler import GpuAdmissionError
    if _use_v2():
        from .infrastructure.gpu_scheduler import gpu_slot as _gpu_slot
        from .engines import _env as _v2env
        _admit = _gpu_slot(est_vram_mb=_v2env.ollama_incremental_est_mb, label=stage)   # "summary"/"analytics"
    else:
        _admit = _ctx.nullcontext()
    try:
        with _admit:
            if stage == "summary":
                runner.add_summary(result, summary_spec=p.get("summary_spec"))
                params, event = result.get("summary_params"), "summarized"
            else:
                runner.add_analytics(
                    result, scorecard=p.get("scorecard"),
                    scorecard_version=p.get("scorecard_version"),
                    on_progress=lambda d: _set_live(jid, detail=d))
                params, event = result.get("analytics_params"), "analyzed"
        # P0.15: validate the REQUIRED output before completion. A failed/timed-out generation must become
        # an explicit error — never a `done` status or a success event. The transcription result (and any
        # prior stage) is PRESERVED in `result`, and the stage stays repeatable (trigger_stage / retry).
        err = _stage_output_error(result.get(key))
        if err:
            db.set_recording(jid, result=result, **{f"{stage}_status": f"error: {err}"})
            _clear_live(jid)
            log.warning("%s generation failed for %s (%s) — explicit error, no success event", stage, jid, err)
        else:
            # clear any D2 GPU-retry delay so a later chained stage on this recording isn't held back.
            db.set_recording(jid, result=result, next_attempt_at=None, **{f"{stage}_status": "done"})
            _clear_live(jid)
            _record_run(jid, stage, params, result)
            webhooks.emit(get_job(jid), event)
    except GpuAdmissionError as e:
        # D2 recovery: a TEMPORARY GPU-admission refusal (sidecar busy/unavailable past the wait) is NOT a
        # stage execution failure. Return the stage to 'queued' with a persisted backoff delay so it
        # AUTO-RECOVERS when the GPU frees — survives restart, no tight loop, no duplicate (SKIP LOCKED +
        # status flip), no premature error/success webhook. A SEPARATE bounded counter (not the execution
        # retry budget); only after many refusals does it become an explicit error (never infinite).
        attempts = int(p.get(f"_{stage}_gpu_retries") or 0) + 1
        if attempts <= config.V2_STAGE_GPU_MAX_RETRIES:
            # PRESERVE request params: merge ONLY the retry counter (atomic JSONB ||) so a concurrently
            # updated custom scorecard template / summary_spec is NOT clobbered by the stale claim-time copy.
            db.requeue_stage_gpu(jid, stage, next_attempt_at=_retry_at(attempts),
                                 retry_key=f"_{stage}_gpu_retries", retry_val=attempts)
            _clear_live(jid)
            _wake.set()
            log.info("%s GPU admission refused for %s (%s) — requeued %d/%d (temporary, no webhook)",
                     stage, jid, type(e).__name__, attempts, config.V2_STAGE_GPU_MAX_RETRIES)
            return
        db.set_recording(jid, result=result,
                         **{f"{stage}_status": f"error: gpu_unavailable after {attempts} retries"})
        _clear_live(jid)
        log.warning("%s GPU admission still refused for %s after %d retries — explicit error", stage, jid, attempts)
    except Exception as e:
        # an UNswallowed failure (e.g. missing turns) — same explicit error, transcript preserved.
        db.set_recording(jid, result=result, **{f"{stage}_status": f"error: {type(e).__name__}: {e}"})
        _clear_live(jid)
        log.warning("%s stage raised for %s: %s", stage, jid, e)

    # Chain analytics after summary for the all-in-one path (independent stage; runs regardless of the
    # summary outcome so a summary failure doesn't silently drop the requested scorecard).
    if stage == "summary" and p.get("include_analytics"):
        db.set_recording(jid, analytics_status="queued")
        _wake.set()
