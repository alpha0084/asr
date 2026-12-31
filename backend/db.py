"""PostgreSQL persistence for the ASR portal (dedicated instance on :5433).

Design (see the admin data-model):
- `recordings`   — one row per job/task + the latest full result blob.
- `runs`         — EVERY transcribe/summary/analytics execution, versioned and
                   never overwritten, with the exact `params` used and the full
                   `result` snapshot. This is the audit trail for accuracy
                   verification and model/prompt comparison over time.
- normalized `turns`, `speaker_stats`, `summaries`, `analytics`,
  `scorecard_items` — extracted from each run so results are SQL-queryable.
- `settings` / `api_keys` / `webhook_events` — runtime config + ops.

The public function names (save/load_all/delete_task/get_setting/... /webhook)
match the old SQLite module so callers are unchanged; `record_run` is new.
"""
import threading
import uuid
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Json

from . import config
from .config import DATABASE_URL

_lock = threading.Lock()

_FIELDS = ("id", "filename", "source", "status", "stage",
           "summary_status", "analytics_status", "error", "created_at", "updated_at")


def _conn():
    return psycopg.connect(DATABASE_URL, autocommit=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _role_of(roles: dict, spk):
    if roles.get("agent") == spk:
        return "agent"
    if roles.get("customer") == spk:
        return "customer"
    return None


def _turn_role(result: dict, spk):
    """Authoritative per-turn role for persistence: prefer the rich `speaker_roles` map (every id,
    incl. diarization fragments) so a turn's role isn't lost to the one-id-per-role V1 map; fall back
    to the V1 map for V1 results. AGENT/CUSTOMER → agent/customer; IVR/OTHER/UNKNOWN → None."""
    sr = result.get("speaker_roles") or {}
    if sr:
        role = str(sr.get(spk, "")).upper()
        return "agent" if role == "AGENT" else "customer" if role == "CUSTOMER" else None
    return _role_of(result.get("roles", {}) or {}, spk)


# ---------------------------------------------------------------- schema
_DDL = [
    """CREATE TABLE IF NOT EXISTS recordings (
        id TEXT PRIMARY KEY, filename TEXT, source TEXT, status TEXT, stage TEXT,
        summary_status TEXT, analytics_status TEXT, error TEXT,
        created_at TIMESTAMPTZ, updated_at TIMESTAMPTZ, result_json JSONB,
        request_params JSONB)""",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS request_params JSONB",
    "CREATE INDEX IF NOT EXISTS idx_rec_status ON recordings(status, created_at)",
    # Performance (analytics date-range scans): a plain created_at btree so the sargable tz-aware
    # date filter does an index range scan instead of a full-table JSONB scan. Additive index only.
    "CREATE INDEX IF NOT EXISTS idx_rec_created ON recordings(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_rec_sumq ON recordings(summary_status)",
    "CREATE INDEX IF NOT EXISTS idx_rec_anaq ON recordings(analytics_status)",
    # Durable recording ingestion (Strategy A) — all additive & nullable. When ingest_status is
    # NULL the row is a legacy/lazy job (download at process time, pre-Strategy-A behavior).
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS local_path TEXT",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS audio_sha256 TEXT",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS audio_bytes BIGINT",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS ingest_status TEXT",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS ingest_attempts INT DEFAULT 0",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS ingest_error TEXT",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS url_expires_at TIMESTAMPTZ",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS tenant TEXT",
    # persistent long-horizon retry scheduling
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS next_attempt_at TIMESTAMPTZ",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS last_attempt_at TIMESTAMPTZ",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS acquire_deadline TIMESTAMPTZ",
    "ALTER TABLE recordings ADD COLUMN IF NOT EXISTS ingest_failure_category TEXT",
    "CREATE INDEX IF NOT EXISTS idx_rec_ingestq ON recordings(ingest_status, next_attempt_at)",
    """CREATE TABLE IF NOT EXISTS runs (
        run_id UUID PRIMARY KEY,
        recording_id TEXT REFERENCES recordings(id) ON DELETE CASCADE,
        run_type TEXT, status TEXT, params JSONB, result JSONB,
        processing_seconds DOUBLE PRECISION, created_at TIMESTAMPTZ DEFAULT now())""",
    "CREATE INDEX IF NOT EXISTS idx_runs_rec ON runs(recording_id)",
    "CREATE INDEX IF NOT EXISTS idx_runs_type ON runs(run_type, created_at DESC)",
    """CREATE TABLE IF NOT EXISTS turns (
        id BIGSERIAL PRIMARY KEY,
        run_id UUID REFERENCES runs(run_id) ON DELETE CASCADE,
        recording_id TEXT, idx INT, speaker TEXT, role TEXT,
        start_s DOUBLE PRECISION, end_s DOUBLE PRECISION, text TEXT, text_translated TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_turns_run ON turns(run_id)",
    """CREATE TABLE IF NOT EXISTS speaker_stats (
        id BIGSERIAL PRIMARY KEY,
        run_id UUID REFERENCES runs(run_id) ON DELETE CASCADE,
        recording_id TEXT, speaker TEXT, role TEXT,
        talk_seconds DOUBLE PRECISION, talk_share_pct DOUBLE PRECISION)""",
    """CREATE TABLE IF NOT EXISTS summaries (
        run_id UUID PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
        recording_id TEXT, summary TEXT, outcome TEXT, customer_sentiment JSONB,
        agent_tone TEXT, key_points JSONB, action_items JSONB,
        agent_label TEXT, customer_label TEXT)""",
    """CREATE TABLE IF NOT EXISTS analytics (
        run_id UUID PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
        recording_id TEXT, overall_score INT, compliance_fail BOOLEAN)""",
    """CREATE TABLE IF NOT EXISTS scorecard_items (
        id BIGSERIAL PRIMARY KEY,
        run_id UUID REFERENCES runs(run_id) ON DELETE CASCADE,
        recording_id TEXT, category TEXT, checkpoint TEXT, score DOUBLE PRECISION,
        verdict TEXT, evidence TEXT, suggestion TEXT)""",
    "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value JSONB)",
    # Multiple admins can log in with their own email + password (pbkdf2 hash).
    """CREATE TABLE IF NOT EXISTS admin_users (
        id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT,
        password_hash TEXT NOT NULL, active BOOLEAN DEFAULT TRUE,
        created_at TIMESTAMPTZ DEFAULT now(), last_login TIMESTAMPTZ)""",
    """CREATE TABLE IF NOT EXISTS api_keys (
        id TEXT PRIMARY KEY, label TEXT, key_hash TEXT, prefix TEXT,
        created_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ)""",
    """CREATE TABLE IF NOT EXISTS webhook_events (
        id TEXT PRIMARY KEY, task_id TEXT, event_type TEXT, target_url TEXT, status TEXT,
        attempts INT DEFAULT 0, last_error TEXT, payload_json JSONB,
        created_at TIMESTAMPTZ, updated_at TIMESTAMPTZ)""",
    # Stable keys + normalized verdict flags for rollups (survive checkpoint renames).
    "ALTER TABLE scorecard_items ADD COLUMN IF NOT EXISTS category_id TEXT",
    "ALTER TABLE scorecard_items ADD COLUMN IF NOT EXISTS checkpoint_id TEXT",
    "ALTER TABLE scorecard_items ADD COLUMN IF NOT EXISTS met INT",
    "ALTER TABLE scorecard_items ADD COLUMN IF NOT EXISTS applicable BOOLEAN",
    "ALTER TABLE analytics ADD COLUMN IF NOT EXISTS scorecard_version INT",
    "CREATE INDEX IF NOT EXISTS idx_sci_cpid ON scorecard_items(checkpoint_id)",
    # Per-key webhook routing: each API key (= one environment) can target its own
    # listener, so one shared ASR tool fans results out to staging/prod separately.
    "ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS webhook_url TEXT",
    "ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS webhook_secret TEXT",
    "ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS webhook_events JSONB",
    # Shared daily Gemini budget (live routing + the /gemini-draft page both count
    # against this one row-per-day counter) -- see gemini_quota.py.
    """CREATE TABLE IF NOT EXISTS gemini_quota (
        day DATE PRIMARY KEY, count INTEGER NOT NULL DEFAULT 0)""",
]


def init_db():
    with _conn() as c, c.cursor() as cur:
        for stmt in _DDL:
            cur.execute(stmt)


# ---------------------------------------------------------------- recordings (task state)
def save(job: dict):
    """Upsert a recording row from an in-memory job dict (latest result as JSONB)."""
    row = {k: job.get(k) for k in _FIELDS}
    result = job.get("result")
    with _conn() as c, c.cursor() as cur:
        cur.execute("""
            INSERT INTO recordings (id, filename, source, status, stage, summary_status,
                                    analytics_status, error, created_at, updated_at, result_json)
            VALUES (%(id)s, %(filename)s, %(source)s, %(status)s, %(stage)s, %(summary_status)s,
                    %(analytics_status)s, %(error)s, %(created_at)s, %(updated_at)s, %(result_json)s)
            ON CONFLICT (id) DO UPDATE SET
                status=EXCLUDED.status, stage=EXCLUDED.stage,
                summary_status=EXCLUDED.summary_status,
                analytics_status=EXCLUDED.analytics_status,
                error=EXCLUDED.error, updated_at=EXCLUDED.updated_at,
                result_json=COALESCE(EXCLUDED.result_json, recordings.result_json)
        """, {**row, "result_json": Json(result) if result else None})


def _row_to_job(r: dict) -> dict:
    job = {k: r.get(k) for k in _FIELDS}
    for tk in ("created_at", "updated_at"):
        if job.get(tk) is not None:
            job[tk] = job[tk].isoformat()
    job["result"] = r.get("result_json")
    return job


def load_all() -> list:
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM recordings ORDER BY created_at")
        return [_row_to_job(r) for r in cur.fetchall()]


def delete_task(tid: str):
    with _conn() as c, c.cursor() as cur:
        cur.execute("DELETE FROM recordings WHERE id=%s", (tid,))   # cascades runs/turns/...
        cur.execute("DELETE FROM webhook_events WHERE task_id=%s", (tid,))


# ---------------------------------------------------------------- durable queue
def enqueue_recording(jid: str, filename: str, source: str, request_params: dict,
                      ingest_status: str | None = None, url_expires_at=None,
                      tenant: str | None = None, acquire_deadline=None,
                      local_path: str | None = None, audio_sha256: str | None = None,
                      audio_bytes: int | None = None):
    """Enqueue a recording. `ingest_status` is NULL for legacy/lazy jobs (download at process
    time); set to 'queued' to route it through durable acquisition first (Strategy A), or 'done'
    (with local_path/sha/bytes) when it was acquired synchronously at acceptance. Atomic insert so
    a sync-acquired recording is durable the instant its row exists."""
    with _conn() as c, c.cursor() as cur:
        cur.execute(
            "INSERT INTO recordings (id, filename, source, status, request_params, "
            "created_at, updated_at, ingest_status, url_expires_at, tenant, acquire_deadline, "
            "local_path, audio_sha256, audio_bytes) "
            "VALUES (%s,%s,%s,'queued',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (jid, filename, source, Json(request_params or {}), _now(), _now(),
             ingest_status, url_expires_at, tenant, acquire_deadline,
             local_path, audio_sha256, audio_bytes))


def load_one(tid: str) -> dict | None:
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM recordings WHERE id=%s", (tid,))
        r = cur.fetchone()
    return _row_to_job(r) if r else None


def _recordings_where(date_from=None, date_to=None, status=None, search=None, tz=None):
    """Filters for the admin recordings list → (WHERE sql, params). created_at date range is
    inclusive (YYYY-MM-DD both ends); `status` matches the status column, except the special
    value 'no_speech' which matches recordings the VAD gate found blank; `search` is a
    case-insensitive substring match on filename or task id.

    tz: when given, the day boundaries are interpreted in that timezone — the LOCAL date of
    created_at is compared, so an IST/UTC filter selects IST/UTC days (matching the day buckets +
    the tz-aware UI timestamps). When None, the legacy UTC-instant comparison is used (unchanged)."""
    clauses, params = [], []
    if date_from:
        if tz:
            # SARGABLE tz-aware lower bound: the UTC instant of local-midnight(date_from) in tz, compared
            # against the raw created_at column so the created_at index is still used (no function on the
            # column → fast), while the boundary honours the selected timezone.
            clauses.append("created_at >= (%s::date::timestamp AT TIME ZONE %s)")
            params += [date_from, tz]
        else:
            clauses.append("created_at >= %s")
            params.append(date_from)                              # midnight of date_from
    if date_to:
        if tz:
            clauses.append("created_at < ((%s::date + interval '1 day')::timestamp AT TIME ZONE %s)")
            params += [date_to, tz]
        else:
            clauses.append("created_at < (%s::date + interval '1 day')")  # whole of date_to included
            params.append(date_to)
    if status:
        if status == "no_speech":
            clauses.append("(result_json->>'no_speech') = 'true'")
        else:
            clauses.append("status = %s")
            params.append(status)
    if search:
        clauses.append("(filename ILIKE %s OR id ILIKE %s)")
        like = f"%{search}%"
        params.extend([like, like])
    return (("WHERE " + " AND ".join(clauses)) if clauses else ""), params


# Whitelisted sort columns — guards the ORDER BY against injection (never interpolate raw input).
_RECORDINGS_SORT_COLS = {"created_at", "updated_at", "filename", "status", "source", "stage"}


def list_recordings(limit: int | None = None, offset: int = 0,
                    date_from=None, date_to=None, status=None, search=None,
                    sort="created_at", direction="desc", tz=None) -> list:
    """Metadata only (no heavy result_json) for the admin recordings list.
    Optional status/search + created_at date range + limit/offset for pagination.
    sort/direction are whitelisted; anything unknown falls back to created_at DESC.
    tz: day boundaries honour this timezone (same semantics as Analytics/V2 Status + the UI timestamps)."""
    col = sort if sort in _RECORDINGS_SORT_COLS else "created_at"
    dirn = "ASC" if str(direction).lower() == "asc" else "DESC"
    where, params = _recordings_where(date_from, date_to, status, search, tz=tz)
    sql = ("SELECT id, filename, source, status, stage, summary_status, "
           "analytics_status, error, created_at, updated_at FROM recordings "
           f"{where} ORDER BY {col} {dirn}, id {dirn}")
    if limit is not None:
        sql += " LIMIT %s OFFSET %s"
        params = params + [int(limit), int(offset)]
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    for r in rows:
        for tk in ("created_at", "updated_at"):
            if r.get(tk) is not None:
                r[tk] = r[tk].isoformat()
    return rows


def count_recordings(date_from=None, date_to=None, status=None, search=None, tz=None) -> int:
    """Total recordings matching the (optional) status/search + date range — for pagination.
    tz: same tz-aware day boundaries as list_recordings, so totals + listing agree exactly."""
    where, params = _recordings_where(date_from, date_to, status, search, tz=tz)
    with _conn() as c, c.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM recordings {where}", params)
        return int(cur.fetchone()[0])


# Maintenance pause folded INTO the claim WHERE clause so there is NO read-then-claim race
# (§3): a single atomic statement either claims a row or doesn't, honoring the flag at claim
# time. Defaults to NOT paused when the 'maintenance' setting is absent/false -> identical to
# pre-maintenance behavior. Preserves FOR UPDATE SKIP LOCKED.
_NOT_PAUSED = ("COALESCE((SELECT (value->>'paused')::boolean FROM settings "
               "WHERE key='maintenance'), false) = false")


# A recording is transcribable once its audio is durably present (ingest_status='done') OR it is
# a legacy/lazy row that never used durable ingestion (ingest_status IS NULL → download at process
# time, pre-Strategy-A behavior). A row still awaiting/retrying acquisition is NOT yet claimable.
_AUDIO_READY = "(ingest_status IS NULL OR ingest_status='done')"


def claim_transcribe() -> dict | None:
    """Atomically claim the next transcribable recording (concurrency-safe). Claims nothing while
    transcription is paused (maintenance), nor a row whose audio isn't acquired yet — no race."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute(f"""
            UPDATE recordings SET status='running', stage='Ingesting', updated_at=%s
            WHERE id = (SELECT id FROM recordings WHERE status='queued' AND {_NOT_PAUSED}
                        AND {_AUDIO_READY}
                        AND (next_attempt_at IS NULL OR next_attempt_at <= now())
                        ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING id, source, local_path, request_params
        """, (_now(),))
        return cur.fetchone()


def claim_ingest() -> dict | None:
    """Atomically claim the next recording awaiting durable acquisition. Deliberately NOT gated by
    the maintenance pause: ingestion keeps capturing accepted audio while transcription is paused,
    which is the whole point of Strategy A (preserve the recording before its URL expires)."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            UPDATE recordings SET ingest_status='running', last_attempt_at=%s, updated_at=%s
            WHERE id = (SELECT id FROM recordings WHERE ingest_status='queued'
                        -- only rows whose scheduled retry time (if any) is due
                        AND (next_attempt_at IS NULL OR next_attempt_at <= now())
                        ORDER BY
                          -- 1) URGENT: a URL about to expire can't wait → first (prevents retry starvation)
                          (url_expires_at IS NOT NULL AND url_expires_at < now() + make_interval(secs => %s)) DESC,
                          -- 2) fresh FIRST-ATTEMPTS before retries (a failing URL is backoff-scheduled, so
                          --    it can't monopolize workers; fresh work drains ahead of it)
                          (next_attempt_at IS NOT NULL) ASC,
                          -- 3) then by expiry, then FIFO
                          url_expires_at ASC NULLS LAST, created_at
                        FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING id, source, url_expires_at, acquire_deadline, tenant, ingest_attempts, request_params
        """, (_now(), _now(), config.INGEST_URGENT_EXPIRY_S))
        return cur.fetchone()


def set_ingest_result(tid: str, *, ingest_status: str, local_path: str | None = None,
                      audio_sha256: str | None = None, audio_bytes: int | None = None,
                      ingest_error: str | None = None, ingest_attempts: int | None = None,
                      ingest_failure_category: str | None = None,
                      status: str | None = None, error: str | None = None):
    """Persist the outcome of an acquisition. On hard failure the caller also sets status/error so
    the job is a durable, visible failure (never silently discarded)."""
    fields = {"ingest_status": ingest_status, "updated_at": _now()}
    if local_path is not None:
        fields["local_path"] = local_path
    if audio_sha256 is not None:
        fields["audio_sha256"] = audio_sha256
    if audio_bytes is not None:
        fields["audio_bytes"] = audio_bytes
    if ingest_error is not None:
        fields["ingest_error"] = ingest_error
    if ingest_attempts is not None:
        fields["ingest_attempts"] = ingest_attempts
    if ingest_failure_category is not None:
        fields["ingest_failure_category"] = ingest_failure_category
    if status is not None:
        fields["status"] = status
    if error is not None:
        fields["error"] = error
    cols = ", ".join(f"{k}=%s" for k in fields)
    with _conn() as c, c.cursor() as cur:
        cur.execute(f"UPDATE recordings SET {cols} WHERE id=%s", (*fields.values(), tid))


def lifecycle_counts() -> dict:
    """Every accepted recording in EXACTLY ONE lifecycle bucket (no double-counting), so the sum
    equals total accepted. The basis for recording reconciliation — see pipeline/reconciliation.py."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT state, count(*) AS n FROM (
              SELECT CASE
                WHEN status='done'                                   THEN 'completed'
                WHEN status='error' AND ingest_status='error'        THEN 'unrecoverable_source'
                WHEN status='error'                                  THEN 'failed_transcription'
                WHEN ingest_status='running'                         THEN 'acquisition_running'
                WHEN ingest_status='queued' AND next_attempt_at IS NOT NULL THEN 'acquisition_retry_scheduled'
                WHEN ingest_status='queued'                          THEN 'awaiting_acquisition'
                WHEN status='running'                                THEN 'transcription_running'
                WHEN status='queued'                                 THEN 'transcription_queued'
                ELSE 'other' END AS state
              FROM recordings
            ) t GROUP BY state
        """)
        counts = {r["state"]: r["n"] for r in cur.fetchall()}
        cur.execute("SELECT count(*) AS n, count(local_path) AS stored, "
                    "min(url_expires_at) FILTER (WHERE ingest_status='queued') AS soonest_expiry, "
                    "min(created_at) FILTER (WHERE ingest_status IN ('queued','running')) AS oldest_unacquired "
                    "FROM recordings")
        extra = cur.fetchone() or {}
    counts["_total"] = extra.get("n", 0)
    counts["durably_stored"] = extra.get("stored", 0)
    se = extra.get("soonest_expiry")
    counts["soonest_awaiting_expiry"] = se.isoformat() if se else None
    counts["soonest_awaiting_expiry_in_s"] = (
        round((se - datetime.now(timezone.utc)).total_seconds(), 1) if se else None)
    ou = extra.get("oldest_unacquired")
    counts["oldest_unacquired_age_s"] = (
        round((datetime.now(timezone.utc) - ou).total_seconds(), 1) if ou else None)
    return counts


def count_stranded_acquisitions(stuck_seconds: float = 900) -> int:
    """Acquisitions stuck in 'running' with a stale last_attempt_at (worker died mid-download before a
    restart could requeue them). Surfaced by monitoring so they aren't silently invisible — they are
    NOT transcription-ready and must not be counted as such."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT count(*) FROM recordings WHERE ingest_status='running' "
                    "AND last_attempt_at < now() - make_interval(secs => %s)", (float(stuck_seconds),))
        return int(cur.fetchone()[0])


def durably_stored_sample(limit: int = 200) -> list:
    """A bounded sample of (id, local_path) for durably-stored rows — to spot-check missing files."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT id, local_path FROM recordings WHERE local_path IS NOT NULL "
                    "ORDER BY updated_at DESC LIMIT %s", (int(limit),))
        return cur.fetchall()


def find_unaccepted_sources(candidates: list) -> list:
    """Given upstream source URLs/object-keys, return those NOT present as an accepted ASR job
    (matched by exact source). Lets an operator reconcile a provider manifest against accepted jobs
    to find recordings we never received — not merely count the ones we did."""
    if not candidates:
        return []
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT source FROM recordings WHERE source = ANY(%s)", (list(candidates),))
        present = {r[0] for r in cur.fetchall()}
    return [x for x in candidates if x not in present]


def reschedule_ingest(tid: str, *, next_attempt_at, ingest_attempts: int,
                      category: str, ingest_error: str):
    """Put a transiently-failed acquisition back on the ingest queue with a future next_attempt_at,
    persisting the attempt count + failure category. The job stays 'queued' (claimable when due) —
    no worker thread is held; the schedule survives restarts. Used only while the acquisition
    deadline hasn't passed; a terminal failure uses set_ingest_result(status='error')."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("UPDATE recordings SET ingest_status='queued', next_attempt_at=%s, "
                    "ingest_attempts=%s, ingest_failure_category=%s, ingest_error=%s, updated_at=%s "
                    "WHERE id=%s",
                    (next_attempt_at, int(ingest_attempts), category, ingest_error, _now(), tid))


def claim_stage(stage: str) -> dict | None:
    """Atomically claim a queued on-demand stage (summary|analytics) on a done recording.
    Also paused by maintenance mode (these stages use the GPU/LLM too)."""
    col = "summary_status" if stage == "summary" else "analytics_status"
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute(f"""
            UPDATE recordings SET {col}='running', updated_at=%s
            WHERE id = (SELECT id FROM recordings WHERE {col}='queued' AND status='done'
                        AND {_NOT_PAUSED}
                        AND (next_attempt_at IS NULL OR next_attempt_at <= now())
                        ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING id, result_json, request_params
        """, (_now(),))
        return cur.fetchone()


def requeue_stage_gpu(tid: str, stage: str, *, next_attempt_at, retry_key: str, retry_val: int) -> None:
    """D2 recovery (request-parameter PRESERVATION): return a GPU-refused stage to 'queued' with a backoff
    delay, updating ONLY the per-stage retry counter via an atomic JSONB MERGE (`request_params || {...}`).
    This NEVER overwrites the whole params blob, so a CONCURRENT update (e.g. a custom scorecard template /
    summary_spec set between claim and requeue) is preserved — not clobbered by the stale value the worker
    read at claim time. Task association + all other params are untouched."""
    col = "summary_status" if stage == "summary" else "analytics_status"
    with _conn() as c, c.cursor() as cur:
        # request_params is JSONB; `||` needs jsonb on BOTH sides. Json(...) adapts to the `json` type, so
        # cast the parameter explicitly to jsonb (`%s::jsonb`) — otherwise `jsonb || json` has no operator.
        cur.execute(
            f"UPDATE recordings SET {col}='queued', next_attempt_at=%s, updated_at=%s, "
            f"request_params = COALESCE(request_params, '{{}}'::jsonb) || %s::jsonb WHERE id=%s",
            (next_attempt_at, _now(), Json({retry_key: int(retry_val)}), tid))


def ingest_reap_candidates(cutoff_iso: str, limit: int = 1000) -> list:
    """Recordings whose acquired audio is safe to delete: they have a stored file, are OLDER than
    the retention cutoff, and are in a TERMINAL state with NO pending/running/recoverable work
    attached (transcription done/failed, no queued-or-running stage, not mid-acquisition). This
    query is the safety boundary — a reaper must never delete audio a live job still needs."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT id, local_path, tenant FROM recordings
            WHERE local_path IS NOT NULL
              AND updated_at < %s::timestamptz
              AND status IN ('done','error')
              AND COALESCE(summary_status,'')  NOT IN ('queued','running')
              AND COALESCE(analytics_status,'') NOT IN ('queued','running')
              AND COALESCE(ingest_status,'')    NOT IN ('queued','running')
            ORDER BY updated_at
            LIMIT %s
        """, (cutoff_iso, int(limit)))
        return cur.fetchall()


def reset_for_retranscribe(tid: str) -> bool:
    """Ingest-aware reset for a single-job retranscribe (fixes the stranded-acquisition defect):
    route the row back to the lifecycle stage it can actually be claimed from — durable audio →
    transcribe ('done'); no audio but a source → re-acquire ('queued', fresh deadline); legacy → lazy.
    Returns False if the job doesn't exist / has no source (preserves the old bool contract)."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("""
            UPDATE recordings SET
              status='queued', stage=NULL, error=NULL, result_json=NULL,
              summary_status=NULL, analytics_status=NULL,
              -- P0.14 gap 4: a manual retranscribe starts fresh — drop the bounded-retry counters so
              -- prior transient failures don't instantly exhaust the new run's budget.
              request_params = request_params - '_translate_attempts' - '_admission_attempts',
              ingest_status = CASE
                  WHEN ingest_status IS NULL     THEN NULL
                  WHEN local_path IS NOT NULL    THEN 'done'
                  ELSE 'queued' END,
              ingest_error = CASE
                  WHEN ingest_status IS NULL OR local_path IS NOT NULL THEN ingest_error ELSE NULL END,
              acquire_deadline = CASE
                  WHEN ingest_status IS NULL OR local_path IS NOT NULL THEN acquire_deadline
                  ELSE url_expires_at END,
              next_attempt_at = NULL,
              updated_at = %s
            WHERE id=%s AND source IS NOT NULL
            RETURNING id
        """, (_now(), tid))
        return cur.fetchone() is not None


def clear_local_path(tid: str):
    """Null out a reaped recording's stored path (the row + result stay; only the audio is gone)."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("UPDATE recordings SET local_path=NULL, updated_at=%s WHERE id=%s",
                    (_now(), tid))


def reap_claim(tid: str, cutoff_iso: str) -> bool:
    """ATOMICALLY re-validate eligibility AND clear local_path in one statement, closing the
    select-then-delete race: if the job became active/retryable AFTER candidate selection (status no
    longer terminal, a stage re-queued, updated_at bumped, mid-acquisition) the WHERE won't match and
    we DON'T clear it → the caller must NOT unlink the file. Returns True iff it was cleared here."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("""
            UPDATE recordings SET local_path=NULL, updated_at=%s
            WHERE id=%s AND local_path IS NOT NULL AND updated_at < %s::timestamptz
              AND status IN ('done','error')
              AND COALESCE(summary_status,'')  NOT IN ('queued','running')
              AND COALESCE(analytics_status,'') NOT IN ('queued','running')
              AND COALESCE(ingest_status,'')    NOT IN ('queued','running')
            RETURNING id
        """, (_now(), tid, cutoff_iso))
        return cur.fetchone() is not None


def running_ingest_ids() -> set:
    """Job ids currently acquiring (ingest_status='running') — their '.part' temps are ACTIVE and
    must never be swept regardless of age."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT id FROM recordings WHERE ingest_status='running'")
        return {r[0] for r in cur.fetchall()}


_REAP_LOCK_KEY = 982451653      # arbitrary constant for pg_advisory_lock (single-owner reaper)


def acquire_reap_lock():
    """Try to become the SOLE reaper via a Postgres advisory lock. Returns a held connection on
    success (caller .close()s it to release), or None if another instance owns this cycle."""
    c = psycopg.connect(DATABASE_URL, autocommit=True)
    with c.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (_REAP_LOCK_KEY,))
        if cur.fetchone()[0]:
            return c
    c.close()
    return None


def known_local_paths() -> set:
    """All non-null local_path values — to tell live audio from orphaned files during a sweep."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT local_path FROM recordings WHERE local_path IS NOT NULL")
        return {r[0] for r in cur.fetchall()}


def set_recording(tid: str, **fields):
    """Patch a recording's columns (pass result=<dict> to store the result blob)."""
    if "result" in fields:
        fields["result_json"] = Json(fields.pop("result"))
    # jsonb columns need the psycopg Json adapter — a bare dict raises "cannot adapt type 'dict'".
    # (request_params is written on the bounded translation/admission requeue paths.)
    if isinstance(fields.get("request_params"), dict):
        fields["request_params"] = Json(fields["request_params"])
    fields["updated_at"] = _now()
    cols = ", ".join(f"{k}=%s" for k in fields)
    with _conn() as c, c.cursor() as cur:
        cur.execute(f"UPDATE recordings SET {cols} WHERE id=%s", (*fields.values(), tid))


def queue_counts() -> dict:
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT status, count(*) FROM recordings GROUP BY status")
        by = {row[0]: row[1] for row in cur.fetchall()}
        cur.execute("SELECT count(*) FROM recordings WHERE summary_status IN ('queued','running') "
                    "OR analytics_status IN ('queued','running')")
        stages = cur.fetchone()[0]
        cur.execute("SELECT ingest_status, count(*) FROM recordings "
                    "WHERE ingest_status IN ('queued','running') GROUP BY ingest_status")
        ing = {row[0]: row[1] for row in cur.fetchall()}
    _ingest_queued, _ingest_running = ing.get("queued", 0), ing.get("running", 0)
    return {"ingest_queued": _ingest_queued, "ingest_running": _ingest_running,
            "queued": by.get("queued", 0), "running": by.get("running", 0),
            "done": by.get("done", 0), "error": by.get("error", 0), "active_stages": stages}


def queue_stage_breakdown() -> dict:
    """Per-stage queue health for the four admin queue views: acquisition (ingest_status),
    transcription (status), postprocessing (summary_status + analytics_status) and webhook
    delivery (webhook_events.status). Each stage reports its per-status counts plus a derived
    backlog (queued+running) and active (running) figure. NULL columns bucket as 'none'."""
    with _conn() as c, c.cursor() as cur:
        def grp(col):
            cur.execute(f"SELECT {col}, count(*) FROM recordings GROUP BY {col}")
            return {(r[0] or "none"): int(r[1]) for r in cur.fetchall()}
        acq, trn, summ, anl = grp("ingest_status"), grp("status"), grp("summary_status"), grp("analytics_status")
        cur.execute("SELECT status, count(*) FROM webhook_events GROUP BY status")
        wh = {(r[0] or "none"): int(r[1]) for r in cur.fetchall()}

    def _stage(counts):
        return {"counts": counts,
                "backlog": counts.get("queued", 0) + counts.get("running", 0),
                "active": counts.get("running", 0)}
    return {
        "acquisition": _stage(acq),
        "transcription": _stage(trn),
        "postprocessing": {"summary": _stage(summ), "analytics": _stage(anl)},
        "webhook": {"counts": wh,
                    "backlog": wh.get("pending", 0) + wh.get("queued", 0) + wh.get("retrying", 0),
                    "failed": wh.get("failed", 0), "delivered": wh.get("delivered", 0)},
    }


def requeue_running():
    """Startup recovery: work that was mid-flight didn't finish → back on the queue."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("UPDATE recordings SET status='queued', stage=NULL WHERE status='running'")
        cur.execute("UPDATE recordings SET summary_status='queued' WHERE summary_status='running'")
        cur.execute("UPDATE recordings SET analytics_status='queued' WHERE analytics_status='running'")
        # an in-flight acquisition that didn't finish returns to the ingest queue too
        cur.execute("UPDATE recordings SET ingest_status='queued' WHERE ingest_status='running'")


def requeue_failed() -> int:
    """Admin action: put every errored recording back on the queue. Returns count.

    Ingest-aware (fixes the unclaimable-retry defect): a retried job MUST land in a state some worker
    can claim. We reset the ingest lifecycle by what's recoverable:
      - legacy/lazy row (ingest_status IS NULL)  → stays NULL  → transcribe worker downloads lazily.
      - durable audio present (local_path set)    → ingest_status='done' → transcribe worker claims it.
      - audio gone but a source URL remains        → ingest_status='queued' (clear error/schedule)
                                                      → ingestion worker re-acquires (expired URL then
                                                        surfaces as a visible url_expired error).
    Never leaves a job that neither pool can claim."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("""
            UPDATE recordings SET
              status='queued', stage=NULL, error=NULL,
              ingest_status = CASE
                  WHEN ingest_status IS NULL     THEN NULL
                  WHEN local_path IS NOT NULL    THEN 'done'
                  ELSE 'queued' END,
              ingest_error = CASE
                  WHEN ingest_status IS NULL OR local_path IS NOT NULL THEN ingest_error
                  ELSE NULL END,
              -- re-acquire case: refresh the deadline to the URL expiry (NULL for no-expiry URLs →
              -- _run_ingest falls back to a fresh bounded default, so a manual retry isn't DOA)
              acquire_deadline = CASE
                  WHEN ingest_status IS NULL OR local_path IS NOT NULL THEN acquire_deadline
                  ELSE url_expires_at END,
              next_attempt_at = NULL,
              updated_at = %s
            WHERE status='error'
        """, (_now(),))
        return cur.rowcount


def analytics_aggregates(date_from=None, date_to=None, tz: str = "Asia/Kolkata") -> dict:
    """Windowed aggregates for the admin Analytics view. Each block runs independently; a block that
    fails (missing column/old data) degrades to None so the endpoint never 500s and the UI can tell
    'no data' apart from 'zero'. created_at is TIMESTAMPTZ; day buckets are in `tz` (IST by default).
    The date range filters on created_at IN THE SELECTED TZ (local-day boundaries, tz-aware)."""
    where, params = _recordings_where(date_from, date_to, None, None, tz=tz)
    out: dict = {}

    def _q(key, sql, args):
        try:
            with _conn() as c, c.cursor() as cur:
                cur.execute(sql, args)
                out[key] = cur.fetchall()
        except Exception:
            out[key] = None                                    # block unavailable → UI shows 'no data'

    # throughput per local day, split by terminal status
    _q("throughput",
       f"SELECT to_char((created_at AT TIME ZONE %s)::date, 'YYYY-MM-DD') AS d, status, count(*) "
       f"FROM recordings {where} GROUP BY d, status ORDER BY d", [tz] + params)
    _q("status", f"SELECT status, count(*) FROM recordings {where} GROUP BY status", list(params))
    _q("languages",
       f"SELECT COALESCE(NULLIF(result_json->>'language',''),'unknown') AS lang, count(*) "
       f"FROM recordings {where} GROUP BY lang ORDER BY count(*) DESC", list(params))
    _q("pipeline",
       f"SELECT COALESCE(result_json->>'pipeline_version','v1') AS v, count(*) "
       f"FROM recordings {where} GROUP BY v", list(params))
    # recording-level engine/model usage — best-effort across versions; NULL provenance → 'unknown'
    _q("engines",
       f"SELECT COALESCE(result_json->>'engine', result_json->'params'->>'whisper_model', "
       f"CASE WHEN result_json->>'pipeline_version'='v2' THEN 'v2_selfhosted' END, 'unknown') AS eng, "
       f"count(*) FROM recordings {where} GROUP BY eng ORDER BY count(*) DESC", list(params))
    _q("translation",
       f"SELECT (result_json->'translation'->>'complete') AS c, count(*) FROM recordings {where} "
       f"AND result_json->'translation' IS NOT NULL GROUP BY c"
       if where else
       f"SELECT (result_json->'translation'->>'complete') AS c, count(*) FROM recordings "
       f"WHERE result_json->'translation' IS NOT NULL GROUP BY c", list(params))
    _q("transcription",
       f"SELECT (result_json->'transcription'->>'complete') AS c, count(*) FROM recordings {where} "
       f"AND result_json->'transcription' IS NOT NULL GROUP BY c"
       if where else
       f"SELECT (result_json->'transcription'->>'complete') AS c, count(*) FROM recordings "
       f"WHERE result_json->'transcription' IS NOT NULL GROUP BY c", list(params))
    _q("stage_cov",
       f"SELECT summary_status, analytics_status, count(*) FROM recordings {where} "
       f"GROUP BY summary_status, analytics_status", list(params))
    # overall processing-time summary (seconds)
    _q("proc",
       f"SELECT count(*), round(avg(x)::numeric,1), round(min(x)::numeric,1), round(max(x)::numeric,1), "
       f"round(percentile_cont(0.5) WITHIN GROUP (ORDER BY x)::numeric,1), "
       f"round(percentile_cont(0.9) WITHIN GROUP (ORDER BY x)::numeric,1) FROM ("
       f"SELECT (result_json->>'elapsed_seconds')::float AS x FROM recordings {where} "
       f"{'AND' if where else 'WHERE'} result_json->>'elapsed_seconds' IS NOT NULL) s", list(params))
    # webhook delivery health (not date-scoped to the recordings range — delivery is its own lifecycle)
    _q("webhooks", "SELECT status, count(*) FROM webhook_events GROUP BY status", [])
    # average QA score over analytics runs in range (joined to recordings for the date window)
    _q("qa_score",
       f"SELECT round(avg(a.overall_score)::numeric,1), count(*) FROM analytics a "
       f"JOIN recordings r ON r.id=a.recording_id {where}", list(params))
    return out


def v2_metrics(date_from=None, date_to=None, tz: str = "Asia/Kolkata") -> dict:
    """V2-architecture metrics for the dashboard (accurate to the DEPLOYED pipeline). Each block runs
    independently and degrades to None on error, so the UI can tell 'no data' / 'unavailable' from a real
    zero and NEVER fabricate. Engine usage is counted per-TURN from result_json (Core/Whisper on asr_engine,
    IndicTrans2/Qwen/fallback on the internal translation_engine); completeness/unresolved/fallback and
    GPU-admission events come from the stored result. Admission WAIT TIMES are not persisted → not returned."""
    where, params = _recordings_where(date_from, date_to, None, None, tz=tz)
    v2_only = (where + " AND " if where else "WHERE ") + "result_json->>'pipeline_version' = 'v2'"
    out: dict = {}

    def _q(key, sql, args):
        try:
            with _conn() as c, c.cursor() as cur:
                cur.execute(sql, args)
                out[key] = cur.fetchall()
        except Exception:
            out[key] = None

    # per-TURN ASR engine usage (Indic-Transcribe Core / Whisper) — unnest turns[].asr_engine
    _q("asr_engines",
       f"SELECT COALESCE(t->>'asr_engine','unknown') AS eng, count(*) FROM recordings r, "
       f"jsonb_array_elements(r.result_json->'turns') t {v2_only} GROUP BY eng ORDER BY count(*) DESC",
       list(params))
    # per-TURN translation engine (indictrans2 / ollama_qwen / ollama_qwen_fallback / passthrough) — the
    # INTERNAL translation_engine field (never public). Shows real IndicTrans2 vs Qwen vs fallback split.
    _q("tr_engines",
       f"SELECT COALESCE(t->>'translation_engine','unknown') AS eng, count(*) FROM recordings r, "
       f"jsonb_array_elements(r.result_json->'turns') t {v2_only} GROUP BY eng ORDER BY count(*) DESC",
       list(params))
    # translation completeness at the recording level + total missing English turns
    _q("tr_complete",
       f"SELECT (r.result_json->'translation'->>'complete') AS c, count(*), "
       f"COALESCE(sum((r.result_json->'translation'->>'missing')::int),0) "
       f"FROM recordings r {v2_only} AND r.result_json->'translation' IS NOT NULL GROUP BY c", list(params))
    # unresolved speech turns (English missing for a transcribed turn) across the window
    _q("unresolved_turns",
       f"SELECT count(*) FROM recordings r, jsonb_array_elements(r.result_json->'turns') t {v2_only} "
       f"AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(t->'quality_warnings') w "
       f"WHERE w LIKE '%%unresolved%%')", list(params))
    # Qwen-fallback recoveries (IndicTrans2 reject → Qwen) at the turn level
    _q("fallback_turns",
       f"SELECT count(*) FROM recordings r, jsonb_array_elements(r.result_json->'turns') t {v2_only} "
       f"AND t->>'translation_engine' = 'ollama_qwen_fallback'", list(params))
    # GPU-admission events (counts only — wait DURATIONS are not persisted, so not reported/fabricated)
    _q("admission_events",
       f"SELECT "
       f"count(*) FILTER (WHERE EXISTS (SELECT 1 FROM jsonb_array_elements_text(r.result_json->'warnings') w "
       f"  WHERE w LIKE '%%gpu_admission%%')) AS skipped, "
       f"count(*) FILTER (WHERE EXISTS (SELECT 1 FROM jsonb_array_elements(r.result_json->'turns') t2, "
       f"  jsonb_array_elements_text(t2->'quality_warnings') w WHERE w LIKE '%%admission_retry%%')) AS retried "
       f"FROM recordings r {v2_only}", list(params))
    # processing seconds (for the overnight clearance estimate) — count + avg + median
    _q("proc",
       f"SELECT count(*), round(avg(x)::numeric,1), round(percentile_cont(0.5) WITHIN GROUP (ORDER BY x)::numeric,1) "
       f"FROM (SELECT (r.result_json->>'elapsed_seconds')::float AS x FROM recordings r {v2_only} "
       f"AND r.result_json->>'elapsed_seconds' IS NOT NULL) s", list(params))
    # throughput split: transcription runs vs end-to-end (recordings fully done incl. analytics) per local
    # day — now RESPECTS the selected date range (tz-aware local-day bounds), previously it ignored it.
    def _day_range(col):
        # sargable tz-aware instant bounds (same approach as _recordings_where) — index-friendly.
        cl, ar = [], []
        if date_from:
            cl.append(f"{col} >= (%s::date::timestamp AT TIME ZONE %s)"); ar += [date_from, tz]
        if date_to:
            cl.append(f"{col} < ((%s::date + interval '1 day')::timestamp AT TIME ZONE %s)"); ar += [date_to, tz]
        return (" AND " + " AND ".join(cl) if cl else ""), ar
    _tw, _ta = _day_range("created_at")
    _q("throughput_transcribe",
       f"SELECT to_char((created_at AT TIME ZONE %s)::date,'YYYY-MM-DD') d, count(*) FROM runs "
       f"WHERE run_type='transcribe'{_tw} GROUP BY d ORDER BY d", [tz] + _ta)
    _ew, _ea = _day_range("updated_at")
    _q("throughput_e2e",
       f"SELECT to_char((updated_at AT TIME ZONE %s)::date,'YYYY-MM-DD') d, count(*) FROM recordings "
       f"WHERE status='done' AND analytics_status='done'{_ew} GROUP BY d ORDER BY d", [tz] + _ea)
    # RECENT V2 processing time (last 50 V2 recordings, range-independent) — drives the overnight
    # clearance estimate so it reflects CURRENT performance, not a stale all-time average.
    _q("proc_recent",
       "SELECT count(*), round(avg(x)::numeric,1), round(percentile_cont(0.5) WITHIN GROUP (ORDER BY x)::numeric,1) "
       "FROM (SELECT (result_json->>'elapsed_seconds')::float AS x FROM recordings "
       "WHERE result_json->>'pipeline_version'='v2' AND result_json->>'elapsed_seconds' IS NOT NULL "
       "ORDER BY created_at DESC LIMIT 50) s", [])
    return out


def stage_timing_stats(limit: int = 200, v2_only: bool = False) -> dict:
    """Average per-stage wall seconds over the most recent transcribe runs (capacity profiling).
    Reads result->params->stage_timings written by the pipeline. v2_only restricts to V2 runs so a
    V2 capacity estimate is never computed from V1 timings (the two pipelines time very differently).

    total: the MEASURED per-job wall duration (avg of the runs' processing_seconds), NOT a sum of the
    per-stage averages — V2 stages can overlap (GPU-admission waits, concurrent translate), so summing
    them would be wrong, and V2 stage_timings carry no 'total' key. When no run has a measured
    processing_seconds, total is None (total_available=false) so the caller shows 'unavailable', never 0."""
    v2f = " AND result->>'pipeline_version'='v2'" if v2_only else ""
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT result->'params'->'stage_timings', processing_seconds FROM runs "
                    "WHERE run_type='transcribe' AND result->'params'->'stage_timings' IS NOT NULL"
                    f"{v2f} ORDER BY created_at DESC LIMIT %s", (limit,))
        fetched = cur.fetchall()
    rows = [r[0] for r in fetched if r[0]]
    procs = [float(r[1]) for r in fetched if r[1] is not None]
    agg: dict = {}
    for t in rows:
        for k, v in t.items():
            if isinstance(v, (int, float)):
                agg.setdefault(k, []).append(v)
    avg = {k: round(sum(v) / len(v), 1) for k, v in agg.items()}
    total = round(sum(procs) / len(procs), 1) if procs else None
    return {"samples": len(rows), "avg": avg, "total_seconds": total,
            "total_available": total is not None, "total_source": "measured_processing_seconds",
            "total_samples": len(procs)}


# ---------------------------------------------------------------- versioned runs (audit trail)
def record_run(recording_id: str, run_type: str, params: dict | None, result: dict) -> str:
    """Store one execution of a stage as an immutable, versioned run + normalized rows.

    run_type: 'transcribe' | 'summary' | 'analytics'. Never updates existing rows.
    """
    run_id = uuid.uuid4()
    proc = (result or {}).get("elapsed_seconds") or (result or {}).get("processing_seconds")
    with _conn() as c, c.cursor() as cur:
        cur.execute(
            "INSERT INTO runs (run_id, recording_id, run_type, status, params, result, "
            "processing_seconds, created_at) VALUES (%s,%s,%s,'done',%s,%s,%s,%s)",
            (run_id, recording_id, run_type, Json(params or {}), Json(result or {}), proc, _now()))
        if run_type == "transcribe":
            _insert_turns(cur, run_id, recording_id, result or {})
        elif run_type == "summary":
            _insert_summary(cur, run_id, recording_id, result or {})
        elif run_type == "analytics":
            _insert_analytics(cur, run_id, recording_id, result or {})
    return str(run_id)


def _insert_turns(cur, run_id, rec, result):
    for i, t in enumerate(result.get("turns") or []):
        cur.execute(
            "INSERT INTO turns (run_id, recording_id, idx, speaker, role, start_s, end_s, "
            "text, text_translated) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (run_id, rec, i, t.get("speaker"), _turn_role(result, t.get("speaker")),
             t.get("start"), t.get("end"), t.get("text"), t.get("text_translated")))
    for spk, v in ((result.get("stats") or {}).get("per_speaker") or {}).items():
        cur.execute(
            "INSERT INTO speaker_stats (run_id, recording_id, speaker, role, talk_seconds, "
            "talk_share_pct) VALUES (%s,%s,%s,%s,%s,%s)",
            (run_id, rec, spk, _turn_role(result, spk), v.get("talk_seconds"), v.get("talk_share_pct")))


def _insert_summary(cur, run_id, rec, result):
    s = result.get("summary") or {}
    roles = s.get("roles") or result.get("roles") or {}
    cur.execute(
        "INSERT INTO summaries (run_id, recording_id, summary, outcome, customer_sentiment, "
        "agent_tone, key_points, action_items, agent_label, customer_label) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (run_id, rec, s.get("summary"), s.get("outcome"), Json(s.get("customer_sentiment")),
         s.get("agent_tone"), Json(s.get("key_points") or []), Json(s.get("action_items") or []),
         roles.get("agent"), roles.get("customer")))


def _insert_analytics(cur, run_id, rec, result):
    a = result.get("analytics") or {}
    cur.execute(
        "INSERT INTO analytics (run_id, recording_id, overall_score, compliance_fail, "
        "scorecard_version) VALUES (%s,%s,%s,%s,%s)",
        (run_id, rec, a.get("overall_score"), a.get("compliance_fail"), a.get("scorecard_version")))
    for it in a.get("scorecard") or []:
        cur.execute(
            "INSERT INTO scorecard_items (run_id, recording_id, category, category_id, "
            "checkpoint, checkpoint_id, score, verdict, met, applicable, evidence, suggestion) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (run_id, rec, it.get("category"), it.get("category_id"), it.get("checkpoint"),
             it.get("checkpoint_id"), it.get("score"), it.get("verdict"), it.get("met"),
             it.get("applicable"), it.get("evidence"), it.get("suggestion")))


def runs_for(recording_id: str) -> list:
    """All runs for a recording, newest first, with a headline metric per run."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT r.run_id, r.run_type, r.status, r.params, r.processing_seconds, r.created_at,
                   a.overall_score, a.compliance_fail, s.outcome,
                   (SELECT count(*) FROM turns t WHERE t.run_id = r.run_id) AS turn_count
            FROM runs r
            LEFT JOIN analytics a ON a.run_id = r.run_id
            LEFT JOIN summaries s ON s.run_id = r.run_id
            WHERE r.recording_id = %s
            ORDER BY r.created_at DESC
        """, (recording_id,))
        rows = cur.fetchall()
    for r in rows:
        r["run_id"] = str(r["run_id"])
        if r.get("created_at") is not None:
            r["created_at"] = r["created_at"].isoformat()
    return rows


def get_run(run_id: str) -> dict | None:
    """A single run with its full params + stored result snapshot."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT run_id, recording_id, run_type, status, params, result, "
                    "processing_seconds, created_at FROM runs WHERE run_id = %s::uuid", (run_id,))
        r = cur.fetchone()
    if not r:
        return None
    r["run_id"] = str(r["run_id"])
    if r.get("created_at") is not None:
        r["created_at"] = r["created_at"].isoformat()
    return r


# ---------------------------------------------------------------- settings (key -> JSON)
def get_setting(key: str, default=None):
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT value FROM settings WHERE key=%s", (key,))
        r = cur.fetchone()
    return r[0] if r else default


def set_setting(key: str, value):
    with _conn() as c, c.cursor() as cur:
        cur.execute("INSERT INTO settings(key, value) VALUES(%s, %s) "
                    "ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value", (key, Json(value)))


# ---------------------------------------------------------------- maintenance mode
def transcription_paused() -> bool:
    """True if transcription claiming is paused for maintenance (durable, survives restarts)."""
    m = get_setting("maintenance", {}) or {}
    return bool(m.get("paused", False))


def set_transcription_paused(paused: bool, by: str | None = None):
    """Durably toggle the maintenance pause. Records who/when for the ops audit trail."""
    set_setting("maintenance", {"paused": bool(paused), "by": by, "at": _now()})


def maintenance_status() -> dict:
    """Operator view: pause state + live queue counts + oldest-queued age (for §10/§8)."""
    m = get_setting("maintenance", {}) or {}
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT
              count(*) FILTER (WHERE status='queued')  AS queued,
              count(*) FILTER (WHERE status='running') AS running,
              count(*) FILTER (WHERE status='done')    AS done,
              count(*) FILTER (WHERE status='error')   AS error,
              count(*) FILTER (WHERE summary_status='queued')   AS summary_queued,
              count(*) FILTER (WHERE analytics_status='queued') AS analytics_queued,
              count(*) FILTER (WHERE ingest_status='queued')    AS ingest_queued,
              count(*) FILTER (WHERE ingest_status='running')   AS ingest_running,
              count(*) FILTER (WHERE ingest_status='error')     AS ingest_error,
              min(created_at) FILTER (WHERE status='queued')    AS oldest_queued_at
            FROM recordings
        """)
        row = cur.fetchone() or {}
    oldest = row.get("oldest_queued_at")
    # _now() returns text; subtract from a live tz-aware datetime (created_at is TIMESTAMPTZ)
    row["oldest_queued_age_s"] = (
        round((datetime.now(timezone.utc) - oldest).total_seconds(), 1) if oldest else None)
    row["oldest_queued_at"] = oldest.isoformat() if oldest else None
    row["paused"] = bool(m.get("paused", False))
    # changed_* = who/when of the LAST flag change (pause OR resume). paused_* kept additively for
    # back-compat but made truthful: populated only while currently paused (= when THIS pause began),
    # null otherwise — so "paused_at" never lies about a resume.
    row["changed_by"] = m.get("by")
    row["changed_at"] = m.get("at")
    row["paused_by"] = m.get("by") if row["paused"] else None
    row["paused_at"] = m.get("at") if row["paused"] else None
    # drained = paused AND nothing still transcribing/acquiring (safe to release GPU / start V2).
    # Note: ingestion is intentionally NOT paused, so a true quiescent drain also wants ingest idle.
    row["drained"] = bool(row["paused"] and (row.get("running") or 0) == 0)
    row["fully_quiescent"] = bool(
        row["drained"] and (row.get("ingest_running") or 0) == 0)
    return row


# ---------------------------------------------------------------- admin users
def add_admin_user(uid: str, email: str, name: str, password_hash: str, created_at: str):
    with _conn() as c, c.cursor() as cur:
        cur.execute("INSERT INTO admin_users(id, email, name, password_hash, active, created_at) "
                    "VALUES(%s,%s,%s,%s,TRUE,%s)", (uid, email.lower(), name, password_hash, created_at))


def get_admin_by_email(email: str) -> dict | None:
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM admin_users WHERE lower(email)=lower(%s) AND active", (email,))
        return cur.fetchone()


def list_admin_users() -> list:
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT id, email, name, active, created_at, last_login "
                    "FROM admin_users ORDER BY created_at")
        rows = cur.fetchall()
    for r in rows:
        for tk in ("created_at", "last_login"):
            if r.get(tk) is not None:
                r[tk] = r[tk].isoformat()
    return rows


def count_admin_users() -> int:
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT count(*) FROM admin_users WHERE active")
        return cur.fetchone()[0]


def set_admin_last_login(uid: str, when: str):
    with _conn() as c, c.cursor() as cur:
        cur.execute("UPDATE admin_users SET last_login=%s WHERE id=%s", (when, uid))


def set_admin_password(uid: str, password_hash: str) -> bool:
    with _conn() as c, c.cursor() as cur:
        cur.execute("UPDATE admin_users SET password_hash=%s WHERE id=%s", (password_hash, uid))
        return cur.rowcount > 0


def delete_admin_user(uid: str) -> bool:
    with _conn() as c, c.cursor() as cur:
        cur.execute("DELETE FROM admin_users WHERE id=%s", (uid,))
        return cur.rowcount > 0


# ---------------------------------------------------------------- api keys
def add_api_key(kid: str, label: str, key_hash: str, prefix: str, created_at: str):
    with _conn() as c, c.cursor() as cur:
        cur.execute("INSERT INTO api_keys(id, label, key_hash, prefix, created_at, revoked_at) "
                    "VALUES(%s,%s,%s,%s,%s,NULL)", (kid, label, key_hash, prefix, created_at))


def list_api_keys() -> list:
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT id, label, prefix, created_at, revoked_at, "
                    "webhook_url, webhook_secret, webhook_events FROM api_keys "
                    "ORDER BY created_at DESC")
        rows = cur.fetchall()
    for r in rows:
        for tk in ("created_at", "revoked_at"):
            if r.get(tk) is not None:
                r[tk] = r[tk].isoformat()
    return rows


def key_id_for_hash(key_hash: str) -> str | None:
    """Which (active) key issued this hash — used to tag each recording with its key."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT id FROM api_keys WHERE key_hash=%s AND revoked_at IS NULL", (key_hash,))
        r = cur.fetchone()
        return r[0] if r else None


def set_key_webhook(kid: str, url: str, secret: str, events: list) -> bool:
    with _conn() as c, c.cursor() as cur:
        cur.execute("UPDATE api_keys SET webhook_url=%s, webhook_secret=%s, webhook_events=%s "
                    "WHERE id=%s", (url or None, secret or None, Json(events or []), kid))
        return cur.rowcount > 0


def get_key_webhook(kid: str) -> dict | None:
    """The webhook target configured for a key, or None if unset/revoked."""
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT webhook_url, webhook_secret, webhook_events FROM api_keys "
                    "WHERE id=%s AND revoked_at IS NULL", (kid,))
        r = cur.fetchone()
    if not r or not r.get("webhook_url"):
        return None
    return {"url": r["webhook_url"], "secret": r.get("webhook_secret") or "",
            "events": r.get("webhook_events") or ["transcribed", "summarized", "analyzed", "error"]}


def get_request_params(tid: str) -> dict:
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT request_params FROM recordings WHERE id=%s", (tid,))
        r = cur.fetchone()
    return (r[0] if r and r[0] else {}) or {}


def merge_request_params(tid: str, patch: dict):
    """Shallow-merge `patch` into a recording's request_params (e.g. a per-tenant
    rubric supplied when a stage is triggered). Row-locked read-modify-write."""
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT request_params FROM recordings WHERE id=%s FOR UPDATE", (tid,))
        row = cur.fetchone()
        current = (row[0] if row and row[0] else {}) or {}
        current.update(patch or {})
        cur.execute("UPDATE recordings SET request_params=%s, updated_at=%s WHERE id=%s",
                    (Json(current), _now(), tid))


def active_key_hashes() -> set:
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT key_hash FROM api_keys WHERE revoked_at IS NULL")
        return {r[0] for r in cur.fetchall()}


def revoke_api_key(kid: str, when: str) -> bool:
    with _conn() as c, c.cursor() as cur:
        cur.execute("UPDATE api_keys SET revoked_at=%s WHERE id=%s AND revoked_at IS NULL",
                    (when, kid))
        return cur.rowcount > 0


# ---------------------------------------------------------------- webhook events
def add_webhook_event(eid, task_id, event_type, target_url, payload, now):
    with _conn() as c, c.cursor() as cur:
        cur.execute("INSERT INTO webhook_events(id, task_id, event_type, target_url, status, "
                    "attempts, last_error, payload_json, created_at, updated_at) "
                    "VALUES(%s,%s,%s,%s,'pending',0,NULL,%s,%s,%s)",
                    (eid, task_id, event_type, target_url, Json(payload), now, now))


def update_webhook_event(eid, **fields):
    if not fields:
        return
    cols = ", ".join(f"{k}=%s" for k in fields)
    with _conn() as c, c.cursor() as cur:
        cur.execute(f"UPDATE webhook_events SET {cols} WHERE id=%s", (*fields.values(), eid))


def deliverable_events(max_attempts: int) -> list:
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM webhook_events WHERE status='pending' "
                    "OR (status='failed' AND attempts < %s) ORDER BY created_at", (max_attempts,))
        return cur.fetchall()


def list_webhook_events(limit: int = 200, task_id: str | None = None) -> list:
    q = ("SELECT id, task_id, event_type, target_url, status, attempts, last_error, "
         "created_at, updated_at FROM webhook_events")
    args: tuple = ()
    if task_id:
        q += " WHERE task_id=%s"
        args = (task_id,)
    q += " ORDER BY created_at DESC LIMIT %s"
    args += (limit,)
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute(q, args)
        rows = cur.fetchall()
    for r in rows:
        for tk in ("created_at", "updated_at"):
            if r.get(tk) is not None:
                r[tk] = r[tk].isoformat()
    return rows


def get_webhook_event(eid: str) -> dict | None:
    with _conn() as c, c.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM webhook_events WHERE id=%s", (eid,))
        return cur.fetchone()
