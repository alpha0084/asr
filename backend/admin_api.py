"""Admin portal API — auth + runtime configuration.

Mounted under /admin/api. Everything except login/status requires the admin
session (see admin_auth.require_admin). Dashboard, webhook-log, and task actions
are added in later phases.
"""
import secrets
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import admin_auth, admin_ratelimit, db, dockerctl, jobs, metrics, public, settings, webhooks
from .settings import K_MODELS, K_SCORECARD, K_SCORECARD_VERSION, K_SUMMARY, K_WEBHOOK


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- secret masking (S1): never return a stored plaintext secret; never overwrite a secret with its
# mask. The STORED secret is untouched unless the caller explicitly replaces or removes it, so webhook
# HMAC signing stays byte-identical (Rhymecall compatibility) and no secret is ever rotated by display.
_SECRET_MASK = "••••••••"          # shown in place of a set secret; also the "unchanged" sentinel on write
_ABSENT = object()


def _mask_secret(s) -> str:
    return _SECRET_MASK if s else ""


def _resolve_secret(incoming, current: str) -> str:
    """Decide the stored secret from a write. `incoming`:
      _ABSENT / None / the mask → UNCHANGED (keep current, never store the mask);
      ""                        → EXPLICITLY REMOVED;
      any other string          → EXPLICITLY REPLACED."""
    if incoming is _ABSENT or incoming is None or incoming == _SECRET_MASK:
        return current or ""
    if incoming == "":
        return ""
    return incoming


_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_CSRF_EXEMPT = {"/admin/api/login"}


def _csrf_guard(request: Request):
    """S3 double-submit CSRF: cookie-authenticated mutating requests must echo the session's CSRF
    token in X-CSRF-Token. Safe methods and login are exempt; Bearer-token API clients (no ambient
    cookie, so not a browser-CSRF vector) are exempt too. Does not authenticate — require_admin still
    runs; this only blocks forged cross-site writes that ride the session cookie."""
    if request.method in _SAFE_METHODS or request.url.path in _CSRF_EXEMPT:
        return
    if request.headers.get("authorization", "").lower().startswith("bearer "):
        return
    cookie = request.cookies.get("admin_session")
    if not cookie:
        return                      # no cookie session → require_admin will 401 it anyway
    sess = admin_auth._session(cookie)
    sent = request.headers.get("x-csrf-token", "")
    if not sess or not sent or not secrets.compare_digest(sent, sess.get("csrf", "")):
        raise HTTPException(403, "CSRF token missing or invalid")


router = APIRouter(prefix="/admin/api", tags=["Admin"], dependencies=[Depends(_csrf_guard)])

_ADMIN = [Depends(admin_auth.require_admin)]


class LoginBody(BaseModel):
    email: str
    password: str


class AdminBody(BaseModel):
    email: str
    password: str
    name: str = ""


class ModelsBody(BaseModel):
    transcribe_model: str = ""
    asr_backend: str = ""
    speaker_mode: str = ""
    diarize_model: str = ""
    summary_model: str = ""
    analytics_model: str = ""
    target_language: str = ""


# ---------------------------------------------------------------- auth
@router.get("/status", summary="Is admin configured / am I logged in?")
def status():
    return {"configured": admin_auth.is_configured()}


@router.post("/login", summary="Admin login (email + password) → session token + cookie")
def login(body: LoginBody, request: Request, response: Response):
    # S2: bounded login rate-limit keyed by (email, trusted client IP). Temporary lockout only; this
    # guards ONLY the admin login — the Tasks API / X-API-Key auth is untouched.
    key = admin_ratelimit.rl_key(body.email, admin_ratelimit.client_ip(request))
    allowed, retry_after = admin_ratelimit.check(key)
    if not allowed:
        raise HTTPException(429, "too many failed login attempts — try again later",
                            headers={"Retry-After": str(retry_after)})
    res = admin_auth.login(body.email, body.password)
    if not res:
        admin_ratelimit.record_failure(key)
        raise HTTPException(401, "invalid email or password")
    admin_ratelimit.record_success(key)
    # S4-hardened session cookie (httponly, SameSite=strict, Secure in HTTPS deploys). The CSRF
    # token rides a readable (non-httponly) companion cookie so the SPA can echo it in a header.
    from .config import ADMIN_COOKIE_SECURE, ADMIN_COOKIE_SAMESITE
    ttl = 12 * 3600
    csrf = res.get("csrf", "")
    response.set_cookie("admin_session", res["token"], httponly=True, secure=ADMIN_COOKIE_SECURE,
                        samesite=ADMIN_COOKIE_SAMESITE, max_age=ttl)
    response.set_cookie("admin_csrf", csrf, httponly=False, secure=ADMIN_COOKIE_SECURE,
                        samesite=ADMIN_COOKIE_SAMESITE, max_age=ttl)
    return {"token": res["token"], "csrf": csrf,
            "user": {"email": res["email"], "name": res["name"]}}


@router.post("/logout", dependencies=_ADMIN, summary="Log out (invalidate session)")
def logout(response: Response, me: dict = Depends(admin_auth.require_admin)):
    admin_auth.logout(me["token"])
    response.delete_cookie("admin_session")
    response.delete_cookie("admin_csrf")
    return {"ok": True}


@router.get("/me", summary="Current logged-in admin")
def me(me: dict = Depends(admin_auth.require_admin)):
    return {"email": me["email"], "name": me["name"]}


# ---------------------------------------------------------------- admin users
@router.get("/admins", dependencies=_ADMIN, summary="List admin users")
def list_admins():
    return db.list_admin_users()


@router.post("/admins", dependencies=_ADMIN, summary="Create an admin user")
def create_admin(body: AdminBody):
    try:
        return admin_auth.create_admin(body.email, body.password, body.name)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete("/admins/{uid}", summary="Delete an admin (cannot delete the last one or yourself)")
def delete_admin(uid: str, me: dict = Depends(admin_auth.require_admin)):
    if uid == me["id"]:
        raise HTTPException(400, "you cannot delete your own account while logged in")
    if db.count_admin_users() <= 1:
        raise HTTPException(400, "cannot delete the last admin")
    if not db.delete_admin_user(uid):
        raise HTTPException(404, "admin not found")
    return {"ok": True}


# ---------------------------------------------------------------- live metrics
@router.get("/metrics", dependencies=_ADMIN, summary="Live system metrics (GPU/RAM/models/traffic/workers)")
def live_metrics():
    return metrics.snapshot()


# ---------------------------------------------------------------- containers (ops)
@router.get("/containers", dependencies=_ADMIN,
            summary="asr-stack container stats (status/health/CPU/mem/restarts)")
def list_containers():
    return {"docker_available": dockerctl.available(), "containers": dockerctl.list_containers()}


@router.get("/containers/{service}/logs", dependencies=_ADMIN, summary="Tail a container's logs")
def container_logs(service: str, tail: int = 200):
    try:
        return {"service": service, "logs": dockerctl.logs(service, tail=min(max(tail, 1), 2000))}
    except KeyError:
        raise HTTPException(404, "no such container")
    except Exception as e:
        raise HTTPException(502, f"docker error: {e}")


class ContainerActionBody(BaseModel):
    action: str   # restart | stop | start


@router.post("/containers/{service}/action", dependencies=_ADMIN,
             summary="restart / stop / start an asr-stack container")
def container_action(service: str, body: ContainerActionBody):
    try:
        return dockerctl.action(service, body.action)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except KeyError:
        raise HTTPException(404, "no such container")
    except Exception as e:
        raise HTTPException(502, f"docker error: {e}")


# ---------------------------------------------------------------- queue (ops)
@router.post("/queue/requeue-failed", dependencies=_ADMIN, summary="Re-queue all errored recordings")
def requeue_failed():
    return {"requeued": jobs.requeue_failed()}


@router.post("/queue/clear-failed", dependencies=_ADMIN, summary="Delete all errored recordings (rows + files)")
def clear_failed():
    return {"cleared": jobs.clear_failed()}


# ---------------------------------------------------------------- capacity profiling
@router.get("/capacity/timings", dependencies=_ADMIN,
            summary="Average per-stage wall timings over recent transcribe runs")
def capacity_timings(limit: int = 200, v2_only: bool = True):
    # Default V2-only: the deployed pipeline is V2 and V1 timings must never drive a V2 capacity
    # estimate. Pass v2_only=false to inspect all/V1 runs.
    return db.stage_timing_stats(limit=min(max(limit, 1), 2000), v2_only=v2_only)


# ---------------------------------------------------------------- autoscale ceiling
class AutoscaleMaxBody(BaseModel):
    autoscale_max: int


@router.put("/settings/autoscale-max", dependencies=_ADMIN,
            summary="Set the autoscale ceiling (max workers a burst may reach)")
def put_autoscale_max(body: AutoscaleMaxBody):
    n = int(body.autoscale_max)
    if n < 1:
        raise HTTPException(status_code=400, detail={"ok": False, "message": "autoscale_max must be at least 1"})
    return {"autoscale_max": jobs.set_autoscale_max(n)}


# ---------------------------------------------------------------- worker concurrency
class ConcurrencyBody(BaseModel):
    concurrency: int


@router.get("/settings/concurrency", dependencies=_ADMIN,
            summary="Current worker concurrency + how high it can safely go right now")
def get_concurrency():
    return metrics.headroom()


@router.put("/settings/concurrency", dependencies=_ADMIN,
            summary="Set worker concurrency (validated against live VRAM/RAM headroom)")
def put_concurrency(body: ConcurrencyBody):
    n = int(body.concurrency)
    if n < 1:
        raise HTTPException(status_code=400, detail={"ok": False, "message": "Concurrency must be at least 1."})
    hr = metrics.headroom()
    if n > hr["max_safe"]:
        # Not enough headroom — reject and tell the admin the safe ceiling. Nothing is changed.
        raise HTTPException(status_code=409, detail={
            "ok": False, "requested": n, "max_safe": hr["max_safe"], "limited_by": hr["limited_by"],
            "message": (f"Not enough {hr['limited_by']} headroom for {n} workers. "
                        f"The most you can safely run right now is {hr['max_safe']}. "
                        f"Use {hr['max_safe']} or fewer."),
            "headroom": hr,
        })
    applied = jobs.set_concurrency(n)
    return {"ok": True, "concurrency": applied, "headroom": metrics.headroom()}


class AutoscaleBody(BaseModel):
    enabled: bool


@router.put("/settings/autoscale", dependencies=_ADMIN,
            summary="Enable/disable autoscaling (burst workers up on a backlog, settle back when idle)")
def put_autoscale(body: AutoscaleBody):
    on = jobs.set_autoscale(bool(body.enabled))
    return {"ok": True, "autoscale": on, "headroom": metrics.headroom()}


# ---------------------------------------------------------------- config: models/backend
_WHISPER_OPTS = [
    {"id": "large-v3-turbo", "speed": "fastest · great accuracy (recommended)"},
    {"id": "distil-large-v3.5", "speed": "very fast · good accuracy"},
    {"id": "medium", "speed": "fast · decent accuracy"},
    {"id": "small", "speed": "faster · lower accuracy"},
    {"id": "base", "speed": "very fast · low accuracy"},
    {"id": "tiny", "speed": "fastest · lowest accuracy"},
    {"id": "large-v3", "speed": "slowest · best accuracy"},
]
_SPEAKER_MODES = [
    {"id": "llm", "desc": "LLM per-line — best for mono/phone, finest splits"},
    {"id": "hybrid", "desc": "acoustic clusters + LLM role naming"},
    {"id": "acoustic", "desc": "pyannote only — generic Speaker 1/2, no roles"},
]


def _ollama_models() -> list:
    import json
    import os
    import urllib.request
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=5) as r:
            data = json.load(r)
        return sorted(m["name"] for m in data.get("models", []))
    except Exception:
        return []


@router.get("/settings/models", dependencies=_ADMIN, summary="Per-process model config + options")
def get_models():
    return {
        "current": settings.models(),
        "available": {
            "whisper": _WHISPER_OPTS,
            "backends": ["cuda", "faster", "mlx"],
            "speaker_modes": _SPEAKER_MODES,
            "ollama": _ollama_models(),
        },
    }


@router.put("/settings/models", dependencies=_ADMIN, summary="Update model/backend config")
def put_models(body: ModelsBody):
    # store only the keys the admin set; blanks fall back to .env defaults via settings.models()
    db.set_setting(K_MODELS, {k: v.strip() for k, v in body.model_dump().items() if v.strip()})
    return settings.models()


# ---------------------------------------------------------------- config: QA scorecard
@router.get("/settings/scorecard", dependencies=_ADMIN, summary="QA scorecard (categories/checkpoints/weights)")
def get_scorecard():
    return {"scorecard": settings.scorecard(), "default": settings.DEFAULT_SCORECARD}


@router.put("/settings/scorecard", dependencies=_ADMIN, summary="Replace the QA scorecard")
def put_scorecard(scorecard: list = Body(..., embed=True)):
    _validate_scorecard(scorecard)
    # Preserve ids the editor sent (renames keep their id); mint ids for new items.
    scorecard, _ = settings._ensure_ids(scorecard)
    db.set_setting(K_SCORECARD, scorecard)
    db.set_setting(K_SCORECARD_VERSION, settings.scorecard_version() + 1)
    return {"scorecard": settings.scorecard(), "scorecard_version": settings.scorecard_version()}


def _validate_scorecard(sc):
    if not isinstance(sc, list) or not sc:
        raise HTTPException(400, "scorecard must be a non-empty list of categories")
    for cat in sc:
        if not isinstance(cat, dict) or not str(cat.get("category", "")).strip():
            raise HTTPException(400, "each category needs a non-empty 'category' name")
        cps = cat.get("checkpoints")
        if not isinstance(cps, list) or not cps:
            raise HTTPException(400, f"category '{cat.get('category')}' needs checkpoints")
        for cp in cps:
            if not isinstance(cp, dict) or not str(cp.get("name", "")).strip():
                raise HTTPException(400, "each checkpoint needs a non-empty 'name'")


# ---------------------------------------------------------------- config: summary fields
@router.get("/settings/summary", dependencies=_ADMIN, summary="Summary-stage field config")
def get_summary():
    return {"summary": settings.summary_config(), "default": settings.DEFAULT_SUMMARY}


@router.put("/settings/summary", dependencies=_ADMIN, summary="Update summary-stage fields")
def put_summary(summary: dict = Body(..., embed=True)):
    db.set_setting(K_SUMMARY, summary)
    return {"summary": settings.summary_config()}


# ---------------------------------------------------------------- config: webhook
@router.get("/settings/webhook", dependencies=_ADMIN, summary="Global webhook config")
def get_webhook():
    w = settings.webhook()
    return {**w, "secret": _mask_secret(w.get("secret")), "secret_set": bool(w.get("secret"))}


@router.put("/settings/webhook", dependencies=_ADMIN, summary="Update global webhook config")
def put_webhook(webhook: dict = Body(..., embed=True)):
    cur = settings.webhook()
    incoming = {**webhook}
    secret = _resolve_secret(incoming.pop("secret", _ABSENT), cur.get("secret") or "")
    merged = {**cur, **incoming, "secret": secret}     # mask never overwrites the stored secret
    db.set_setting(K_WEBHOOK, merged)
    w = settings.webhook()
    return {**w, "secret": _mask_secret(w.get("secret")), "secret_set": bool(w.get("secret"))}


# ---------------------------------------------------------------- X-API-Keys
class KeyBody(BaseModel):
    label: str = ""


@router.get("/keys", dependencies=_ADMIN, summary="List issued API keys (no secrets)")
def list_keys():
    rows = db.list_api_keys()
    for r in rows:                                     # never expose a key's stored webhook secret
        r["webhook_secret_set"] = bool(r.get("webhook_secret"))
        r["webhook_secret"] = _mask_secret(r.get("webhook_secret"))
    return rows


@router.post("/keys", dependencies=_ADMIN, summary="Create an API key (secret shown once)")
def create_key(body: KeyBody):
    raw = "asr_" + secrets.token_urlsafe(24)
    kid = uuid.uuid4().hex[:12]
    db.add_api_key(kid, body.label.strip() or "unnamed",
                   admin_auth.hash_api_key(raw), raw[:12], _now())
    # The plaintext key is returned exactly once — it is never stored.
    return {"id": kid, "label": body.label.strip() or "unnamed", "key": raw, "prefix": raw[:12]}


@router.delete("/keys/{kid}", dependencies=_ADMIN, summary="Revoke an API key")
def revoke_key(kid: str):
    if not db.revoke_api_key(kid, _now()):
        raise HTTPException(404, "key not found or already revoked")
    return {"ok": True}


class KeyWebhookBody(BaseModel):
    url: str = ""
    secret: str | None = None        # None/absent = unchanged; "" = remove; mask = unchanged; else replace
    events: list = []


@router.put("/keys/{kid}/webhook", dependencies=_ADMIN,
            summary="Set a key's webhook target (routes that environment's results)")
def set_key_webhook(kid: str, body: KeyWebhookBody):
    events = [e for e in (body.events or []) if e] or ["transcribed", "summarized", "analyzed"]
    cur = db.key_webhook(kid) or {}
    incoming = _ABSENT if body.secret is None else body.secret
    secret = _resolve_secret(incoming, cur.get("secret") or "")   # mask never overwrites the stored secret
    if not db.set_key_webhook(kid, body.url.strip(), secret, events):
        raise HTTPException(404, "key not found")
    return {"ok": True}


# ---------------------------------------------------------------- dashboard: recordings
@router.get("/tasks", dependencies=_ADMIN, summary="Recordings + statuses (paginated, date-filterable)")
def list_tasks(page: int = 1, limit: int = 25, date_from: str = "", date_to: str = "",
               status: str = "", search: str = "", sort: str = "created_at", direction: str = "desc",
               tz: str = "Asia/Kolkata"):
    page = max(1, int(page))
    limit = max(1, min(200, int(limit)))
    df = date_from.strip() or None
    dt = date_to.strip() or None
    st = status.strip() or None
    q = search.strip() or None
    tzv = tz.strip() or "Asia/Kolkata"
    # tz-aware day boundaries — SAME semantics as Analytics/V2 Status; listing + total + exports agree.
    # sort/direction are whitelisted in db.list_recordings; unknown values fall back safely.
    total = db.count_recordings(df, dt, st, q, tz=tzv)
    items = []
    # Windowed + sorted by SQL; live progress merged in for the running rows.
    for j in jobs.list_jobs(limit=limit, offset=(page - 1) * limit,
                            date_from=df, date_to=dt, status=st, search=q,
                            sort=sort.strip() or "created_at", direction=direction.strip() or "desc", tz=tzv):
        item = public.task_list_item(j)
        item["callback_result"] = j.get("callback_result")
        item["error"] = j.get("error")
        items.append(item)
    return {"items": items, "total": total, "page": page, "limit": limit,
            "pages": max(1, (total + limit - 1) // limit),
            "sort": sort.strip() or "created_at", "direction": (direction.strip() or "desc").lower(),
            "tz": tzv}


@router.get("/tasks/export", dependencies=_ADMIN,
            summary="Authorized export of the recordings list (CSV/JSON) honouring the active filters")
def export_tasks(fmt: str = "csv", date_from: str = "", date_to: str = "", status: str = "",
                 search: str = "", sort: str = "created_at", direction: str = "desc",
                 limit: int = 10000, tz: str = "Asia/Kolkata"):
    # Admin-only (same _ADMIN guard). Honours the explorer's filters/sort; hard-capped so an
    # export can never stream the whole table unbounded. Metadata only — no transcript/PII payload.
    # tz-aware day boundaries — IDENTICAL semantics to the listing so an export matches what's on screen.
    df = date_from.strip() or None
    dt = date_to.strip() or None
    st = status.strip() or None
    q = search.strip() or None
    tzv = tz.strip() or "Asia/Kolkata"
    limit = max(1, min(50000, int(limit)))
    rows = db.list_recordings(limit=limit, offset=0, date_from=df, date_to=dt, status=st, search=q,
                              sort=sort.strip() or "created_at", direction=direction.strip() or "desc", tz=tzv)
    cols = ["id", "filename", "source", "status", "stage", "summary_status",
            "analytics_status", "error", "created_at", "updated_at"]
    stamp = _now().replace(":", "").replace("-", "")
    if fmt.lower() == "json":
        import json as _json
        body = _json.dumps({"exported_at": _now(), "count": len(rows), "items": rows}, default=str)
        return Response(body, media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="recordings_{stamp}.json"'})
    import csv
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in cols})
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="recordings_{stamp}.csv"'})


@router.get("/tasks/{tid}/audio", dependencies=_ADMIN,
            summary="Authenticated audio playback for the recording detail page (admin session only)")
def task_audio(tid: str):
    # S7: admin-session-gated audio (the legacy /api/jobs/{id}/audio is unauthenticated). Resolves
    # the stored input and confirms it lives under DATA_DIR before serving — no arbitrary-path read.
    import os
    from pathlib import Path
    from .config import DATA_DIR
    job = jobs.get_job(tid)
    path = (job.get("result") or {}).get("input") if job else None
    if not path or not os.path.exists(path):
        raise HTTPException(404, "audio not found")
    try:
        Path(path).resolve().relative_to(Path(DATA_DIR).resolve())
    except (ValueError, TypeError):
        raise HTTPException(403, "audio path outside the data directory")
    return FileResponse(path)


@router.get("/tasks/{tid}", dependencies=_ADMIN, summary="One recording (full result)")
def get_task(tid: str):
    job = jobs.get_job(tid)
    if not job:
        raise HTTPException(404, "task not found")
    return public.public_result(job)


# translation_validated reflects AUTOMATED checks ONLY — never human verification. UI copy per code:
_VALIDATION_LABELS = {
    "automated_checks_passed": "Automated checks passed",
    "unvalidated_historical": "Unvalidated historical translation",
    "validation_unavailable": "Validation unavailable",
}


def _v1_engine(r: dict) -> str:
    """Which engine produced a V1 recording. V1 used Gemini AND Whisper, so NEVER assume whisper — read
    the stored provenance; fall back to 'unknown' rather than guessing."""
    if (r.get("engine") or "").strip().lower() == "gemini" or r.get("gemini_model"):
        return "gemini"
    p = r.get("params") or {}
    if p.get("whisper_model") or p.get("asr_backend"):
        return "whisper"
    engines = {(t.get("asr_engine") or "").strip().lower() for t in (r.get("turns") or [])}
    engines.discard("")
    if engines and engines <= {"gemini"}:
        return "gemini"
    if any("whisper" in e for e in engines):
        return "whisper"
    return "unknown"                                       # provenance absent → honest unknown, not a guess


def _translation_validation(r: dict, is_v2: bool, corrected: bool) -> dict:
    """Resolve the validation code + UI label. 'Automated checks passed' is claimed ONLY for corrected V2
    (the validated-assembly format); historical/legacy translations are 'unvalidated'; when no translation
    was requested there is nothing to validate."""
    tgt = str(r.get("target_language") or "").strip()
    has_translation = bool(tgt) or bool(str(r.get("full_text_translated") or "").strip())
    if corrected:
        code = "automated_checks_passed"                  # validated-assembly format (B automated checks)
    elif has_translation:
        code = "unvalidated_historical"                   # V1 or legacy V2: no automated validation ran
    else:
        code = "validation_unavailable"                   # no translation requested → nothing to validate
    return {"code": code, "label": _VALIDATION_LABELS[code], "automated_only": True}


def _recording_detail(job: dict) -> dict:
    """ADMIN-ONLY rich detail for the dashboard. Reads the stored result_json directly (NOT the public
    serializer) so internal native + V2 diagnostic fields are visible to admins — these are never exposed
    through public_result/webhook_result. Handles all three stored formats defensively:
      - V1 (no pipeline_version): `text` is already English; there is no separate native. Engine is Gemini
        OR Whisper depending on how the call was routed — attributed from stored metadata, never assumed.
      - V2 legacy (pre-A): `text` is NATIVE, `text_translated` is English; English is NOT validated.
      - V2 corrected (post-A): `text` is English, `text_native` holds native; English is validated-assembled.
    Historical translations are NOT labelled 'validated' when that information is unavailable."""
    r = job.get("result") or {}
    turns_in = r.get("turns") or []
    is_v2 = r.get("pipeline_version") == "v2"
    corrected = ("full_text_native" in r) or any("text_native" in (t or {}) for t in turns_in)
    fmt = "v1" if not is_v2 else ("v2_corrected" if corrected else "v2_legacy")

    def _native(t):
        if corrected:
            return t.get("text_native", "")
        return t.get("text", "") if is_v2 else ""          # legacy V2 text == native; V1 has no separate native
    def _english(t):
        if corrected:
            return t.get("text", "")
        return t.get("text_translated", "") if is_v2 else t.get("text", "")   # V1 text is English

    turns = [{
        "speaker": t.get("speaker"), "role": public._turn_role(r, t.get("speaker")),
        "start": round(t.get("start", 0) or 0, 2), "end": round(t.get("end", 0) or 0, 2),
        "native": _native(t), "english": _english(t),
        "unresolved_translation": any(("translation_unresolved" in w or "translation_deferred" in w)
                                      for w in (t.get("quality_warnings") or [])),
        "language": t.get("language"), "asr_engine": t.get("asr_engine"),
        "asr_status": t.get("asr_status"), "quality_warnings": t.get("quality_warnings") or [],
        "has_overlap": t.get("has_overlap"),
    } for t in turns_in]

    return {
        "task_id": job.get("id"), "status": job.get("status"), "stage": job.get("stage"),
        "error": job.get("error"), "filename": r.get("filename"), "format": fmt,
        "language": r.get("language"), "language_profile": r.get("language_profile"),
        "target_language": r.get("target_language"),
        "duration_seconds": r.get("duration_seconds"), "processing_seconds": r.get("elapsed_seconds"),
        "roles": r.get("roles", {}) or {}, "speaker_roles": r.get("speaker_roles"),
        "role_assignment_source": r.get("role_assignment_source"),
        "speakers": (r.get("stats") or {}).get("per_speaker", {}),
        "turns": turns,
        "full_text_english": (r.get("full_text") if (corrected or not is_v2) else r.get("full_text_translated", "")),
        "full_text_native": (r.get("full_text_native") if corrected else (r.get("full_text") if is_v2 else None)),
        # E1/A: only CORRECTED V2 has validated-assembly English; never claim 'validated' otherwise.
        "translation_validated": corrected,
        "translation_source": ("v2_validated_assembly" if corrected
                               else ("v2_legacy_unvalidated" if is_v2 else f"v1_{_v1_engine(r)}")),
        # controlled validation vocabulary (automated checks only) — single source of truth for UI copy.
        "translation_validation": _translation_validation(r, is_v2, corrected),
        "completeness": ({"transcription": r.get("transcription") or {},
                          "translation": r.get("translation") or {}} if is_v2 else {}),
        "warnings": r.get("warnings", []) or [],
        "model_attempts": r.get("model_attempts", []) or [],
        "batch_stats": r.get("batch_stats", []) or [],
        "performance": r.get("performance", {}) or {},
        "stage_timings": (r.get("params") or {}).get("stage_timings", {}),
        "summary": r.get("summary", {}) or {}, "analytics": r.get("analytics", {}) or {},
        "summary_status": job.get("summary_status"), "analytics_status": job.get("analytics_status"),
        "acquisition": {k: job.get(k) for k in
                        ("ingest_status", "ingest_failure_category", "audio_bytes", "local_path")
                        if job.get(k) is not None},
        "no_speech": bool(r.get("no_speech", False)),
    }


@router.get("/tasks/{tid}/detail", dependencies=_ADMIN,
            summary="Rich ADMIN-ONLY recording detail (native + English + V2 diagnostics)")
def get_task_detail(tid: str):
    job = jobs.get_job(tid)
    if not job:
        raise HTTPException(404, "task not found")
    return _recording_detail(job)


def _pairs(rows):
    """[(label, count), …] → [{label, count}] (drops the availability concern to the caller)."""
    return [{"label": (r[0] if r[0] is not None else "unknown"), "count": int(r[1])} for r in (rows or [])]


def _tri(rows):
    """A 'true'/'false'/NULL completeness grouping → {complete, incomplete, unknown}."""
    d = {"complete": 0, "incomplete": 0, "unknown": 0}
    for val, cnt in [(r[0], r[1]) for r in (rows or [])]:
        key = "complete" if val == "true" else ("incomplete" if val == "false" else "unknown")
        d[key] += int(cnt)
    return d


def _shape_analytics(raw: dict, stage_timings: dict, resources: dict) -> dict:
    """Pure shaper: DB aggregate rows → chart-ready series. Every block carries `available` so the UI
    distinguishes genuine 'no data' from a real zero. Never fabricates a series."""
    def block(key, builder):
        rows = raw.get(key)
        if rows is None:
            return {"available": False, "reason": "query_unavailable"}
        if not rows:
            return {"available": False, "reason": "no_data"}
        return {"available": True, **builder(rows)}

    # throughput: pivot (day, status, count) → ordered days × per-status counts
    def _throughput(rows):
        days, statuses, cell = [], [], {}
        for d, st, c in rows:
            if d not in cell:
                cell[d] = {}
                days.append(d)
            st = st or "unknown"
            if st not in statuses:
                statuses.append(st)
            cell[d][st] = int(c)
        days.sort()
        series = {st: [cell[d].get(st, 0) for d in days] for st in statuses}
        totals = [sum(cell[d].values()) for d in days]
        return {"days": days, "series": series, "totals": totals}

    def _proc(rows):
        n, avg, mn, mx, p50, p90 = rows[0]
        if not n:
            return {"available": False, "reason": "no_data"}   # overwrites the available:True above
        return {"count": int(n), "avg": float(avg or 0), "min": float(mn or 0), "max": float(mx or 0),
                "p50": float(p50 or 0), "p90": float(p90 or 0)}

    def _stage_cov(rows):
        summ, anal = {}, {}
        for s, a, c in rows:
            summ[s or "none"] = summ.get(s or "none", 0) + int(c)
            anal[a or "none"] = anal.get(a or "none", 0) + int(c)
        return {"summary": summ, "analytics": anal}

    def _qa(rows):
        avg, n = rows[0]
        if not n:
            return {"available": False, "reason": "no_data"}
        return {"avg": float(avg or 0), "n": int(n)}

    return {
        "throughput": block("throughput", _throughput),
        "status": block("status", lambda r: {"items": _pairs(r)}),
        "languages": block("languages", lambda r: {"items": _pairs(r)}),
        "pipeline": block("pipeline", lambda r: {"items": _pairs(r)}),
        "engines": block("engines", lambda r: {"items": _pairs(r)}),
        "translation": block("translation", lambda r: _tri(r)),
        "transcription": block("transcription", lambda r: _tri(r)),
        "stage_coverage": block("stage_cov", _stage_cov),
        "processing_seconds": block("proc", _proc),
        "webhooks": block("webhooks", lambda r: {"items": _pairs(r)}),
        "qa_score": block("qa_score", _qa),
        # stage timings come from the runs table (own helper); resources are a CURRENT snapshot only —
        # we do not persist a resource time series, so historical is explicitly unavailable, not zero.
        "stage_timings": ({"available": True, **stage_timings} if stage_timings.get("samples")
                          else {"available": False, "reason": "no_data"}),
        "resources": {"available": True, "current": resources, "historical_available": False},
    }


@router.get("/analytics", dependencies=_ADMIN,
            summary="Aggregated analytics for the dashboard (throughput/languages/completeness/…)")
def analytics(date_from: str = "", date_to: str = "", tz: str = "Asia/Kolkata"):
    raw = db.analytics_aggregates(date_from.strip() or None, date_to.strip() or None, tz=tz or "Asia/Kolkata")
    try:
        st = db.stage_timing_stats(v2_only=True)   # V2 capacity must not be computed from V1 timings
    except Exception:
        st = {"samples": 0, "avg": {}}
    try:
        snap = metrics.snapshot()
        resources = {"gpu": snap.get("gpu"), "ram": snap.get("ram"),
                     "models": snap.get("models"), "workers": snap.get("workers")}
    except Exception:
        resources = {}
    return {"range": {"date_from": date_from or None, "date_to": date_to or None, "tz": tz},
            **_shape_analytics(raw, st, resources)}


def _block(rows, builder):
    """Availability wrapper (Step 3: never fabricate). None → query unavailable; [] → no data."""
    if rows is None:
        return {"available": False, "reason": "query_unavailable"}
    if not rows:
        return {"available": False, "reason": "no_data"}
    return {"available": True, **builder(rows)}


def _shape_v2_status(raw: dict, live: dict) -> dict:
    """Pure shaper: V2-accurate status from live queue state + DB aggregates. Reports the DEPLOYED pipeline
    truthfully — EFFECTIVE worker count (not V1's saved WORKER_CONCURRENCY), transcription vs end-to-end
    throughput, an overnight clearance estimate from MEASURED processing time, real engine/translation/
    admission stats — and marks anything unmeasured unavailable rather than inventing it."""
    # EFFECTIVE workers: the live concurrency / V2 ceiling actually in force — NOT `workers` (V1 saved).
    effective = live.get("live_concurrency") or live.get("effective_ceiling") or 0
    queued = (live.get("counts") or {}).get("queued", 0)

    def _series(rows):
        return {"days": [r[0] for r in rows], "counts": [int(r[1]) for r in rows]}

    # overnight clearance estimate from RECENT V2 performance (last-50 window, range-independent) so it
    # reflects current throughput — not a stale all-time average. Falls back to the range proc if the
    # recent window is empty. Needs a measured avg + a positive worker count, else marked unavailable.
    proc_recent = raw.get("proc_recent")
    _basis = "recent_v2_last_50"
    proc = proc_recent if (proc_recent and proc_recent[0] and proc_recent[0][0]) else raw.get("proc")
    if proc is not raw.get("proc_recent"):
        _basis = "selected_range"
    avg_s = float(proc[0][1]) if (proc and proc[0] and proc[0][0]) else None
    if avg_s and effective > 0 and queued >= 0:
        est = {"available": True, "queued": queued, "effective_workers": effective,
               "avg_processing_seconds": avg_s, "basis": _basis,
               "estimated_hours": round(queued * avg_s / effective / 3600.0, 2)}
    else:
        est = {"available": False, "reason": "no_measured_processing_time" if not avg_s else "no_workers",
               "queued": queued, "effective_workers": effective}

    def _tr_complete(rows):
        d = {"complete": 0, "incomplete": 0, "unknown": 0, "missing_turns": 0}
        for c, n, miss in rows:
            key = "complete" if c == "true" else ("incomplete" if c == "false" else "unknown")
            d[key] += int(n); d["missing_turns"] += int(miss or 0)
        return d

    def _count1(rows):
        return {"count": int(rows[0][0] or 0)}

    def _admission(rows):
        r = rows[0]
        return {"skipped_gpu_admission": int(r[0] or 0), "asr_admission_retries": int(r[1] or 0),
                "wait_durations": "unavailable_not_persisted"}   # honest: wait times aren't stored

    return {
        # effective vs configured — makes the V1-saved-setting discrepancy explicit.
        "workers": {"effective": effective, "configured_baseline": live.get("configured_baseline"),
                    "effective_ceiling": live.get("effective_ceiling"),
                    "v1_saved_setting": live.get("workers"),
                    "pipeline_version": live.get("pipeline_version")},
        "queue": live.get("counts") or {},
        "throughput": {
            "transcription": _block(raw.get("throughput_transcribe"), _series),
            "end_to_end": _block(raw.get("throughput_e2e"), _series),
            "note": "transcription = transcribe runs; end_to_end = recordings fully done incl. analytics",
        },
        "overnight_clearance_estimate": est,
        "engine_usage": {
            "asr": _block(raw.get("asr_engines"), lambda r: {"items": _pairs(r)}),       # Core / Whisper
            "translation": _block(raw.get("tr_engines"), lambda r: {"items": _pairs(r)}),  # IndicTrans2/Qwen/fallback
        },
        "translation": _block(raw.get("tr_complete"), _tr_complete),
        "unresolved_turns": _block(raw.get("unresolved_turns"), _count1),
        "qwen_fallback_turns": _block(raw.get("fallback_turns"), _count1),
        "gpu_admission": _block(raw.get("admission_events"), _admission),
        # QA score is a scorecard metric — explicitly NOT transcription accuracy (which we do not measure in prod).
        "quality_note": "QA scorecard scores are a measured compliance indicator, NOT transcription/translation "
                        "accuracy; accuracy requires human-referenced evaluation and is not computed in production.",
    }


@router.get("/v2-status", dependencies=_ADMIN,
            summary="V2-accurate status: effective workers, throughput, engine/translation/admission stats")
def v2_status(date_from: str = "", date_to: str = "", tz: str = "Asia/Kolkata"):
    raw = db.v2_metrics(date_from.strip() or None, date_to.strip() or None, tz=tz or "Asia/Kolkata")
    try:
        live = jobs.queue_status()
    except Exception:
        live = {}
    return {"range": {"date_from": date_from or None, "date_to": date_to or None, "tz": tz},
            **_shape_v2_status(raw, live)}


@router.get("/tasks/{tid}/runs", dependencies=_ADMIN,
            summary="Version history: every transcribe/summary/analytics run for this recording")
def task_runs(tid: str):
    return db.runs_for(tid)


@router.get("/runs/{run_id}", dependencies=_ADMIN,
            summary="One historical run: params + the full result snapshot as it was produced")
def get_run(run_id: str):
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run


@router.post("/tasks/{tid}/rerun", dependencies=_ADMIN,
             summary="Re-run a stage (stage=summary|analytics|transcribe)")
def rerun_task(tid: str, stage: str = "analytics"):
    if not jobs.get_job(tid):
        raise HTTPException(404, "task not found")
    stage = stage.lower()
    if stage == "transcribe":
        ok = jobs.retranscribe(tid)
    elif stage in ("summary", "analytics"):
        ok = jobs.trigger_stage(tid, "summary" if stage == "summary" else "analytics")
    else:
        raise HTTPException(400, "stage must be summary, analytics, or transcribe")
    if not ok:
        raise HTTPException(409, "task not ready to re-run that stage")
    return {"ok": True, "stage": stage}


@router.delete("/tasks/{tid}", dependencies=_ADMIN, summary="Delete a recording + its files")
def delete_task(tid: str):
    if not jobs.delete_job(tid):
        raise HTTPException(404, "task not found")
    return {"ok": True}


# ---------------------------------------------------------------- dashboard: queue + webhooks log
@router.get("/queue", dependencies=_ADMIN, summary="Queue / worker status")
def queue():
    return jobs.queue_status()


@router.get("/queue/stages", dependencies=_ADMIN,
            summary="Per-stage queue breakdown (acquisition/transcription/postprocessing/webhook)")
def queue_stages():
    # Combines the per-stage status counts with the live running jobs (which carry the active stage
    # label) so each of the four queue views can show both backlog and what's in flight right now.
    live = jobs.queue_status()
    return {"stages": db.queue_stage_breakdown(),
            "running": live.get("running", []),
            "pipeline_version": live.get("pipeline_version"),
            "effective_workers": live.get("live_concurrency")}


@router.get("/maintenance", dependencies=_ADMIN, summary="Maintenance-mode status + queue drain view")
def maintenance_status():
    return db.maintenance_status()


@router.put("/maintenance", dependencies=_ADMIN, summary="Toggle transcription maintenance pause")
def set_maintenance(paused: bool, me: dict = Depends(admin_auth.require_admin)):
    # Durable pause: workers stop CLAIMING new jobs (claim SQL is gated); API keeps accepting +
    # persisting submissions; in-flight jobs finish. Admin-only. Survives restarts.
    db.set_transcription_paused(paused, by=me.get("email") if isinstance(me, dict) else None)
    return db.maintenance_status()


@router.get("/webhooks", dependencies=_ADMIN, summary="Webhook delivery log")
def webhook_log(task_id: str | None = None, limit: int = 200):
    return db.list_webhook_events(limit=limit, task_id=task_id)


@router.get("/ingest/storage", dependencies=_ADMIN, summary="Durable-ingestion storage status")
def ingest_storage():
    from .pipeline import recording_store
    return recording_store.storage_status(count_store_bytes=True)


@router.post("/ingest/reap", dependencies=_ADMIN,
             summary="Reap aged/orphaned ingestion audio (dry_run=true by default)")
def ingest_reap(dry_run: bool = True, retention_days: int | None = None):
    # Safe: only deletes audio for terminal, aged-out recordings (never pending/running/
    # recoverable) + true orphans/partials. dry_run reports what WOULD be removed.
    from .pipeline import recording_store
    return recording_store.reap(dry_run=dry_run, retention_days=retention_days)


@router.get("/ingest/reap-last", dependencies=_ADMIN, summary="Last automatic-reap stats")
def ingest_reap_last():
    return db.get_setting("ingest_reap_last") or {"status": "no automatic reap has run"}


@router.get("/ingest/monitor", dependencies=_ADMIN,
            summary="Recording lifecycle + ingestion/maintenance monitor")
def ingest_monitor():
    from .pipeline import reconciliation
    return reconciliation.monitor()


@router.post("/ingest/reconcile", dependencies=_ADMIN,
             summary="Reconcile a provider source list against accepted jobs (finds missing intake)")
def ingest_reconcile(sources: list[str] = Body(..., embed=True)):
    from .pipeline import reconciliation
    return reconciliation.reconcile_against_upstream(sources)


@router.post("/webhooks/{eid}/redeliver", dependencies=_ADMIN, summary="Re-fire a webhook event")
def redeliver(eid: str):
    if not webhooks.redeliver(eid):
        raise HTTPException(404, "event not found")
    return {"ok": True}
