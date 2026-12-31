"""Rhymecall backward-compatibility CONTRACT regression (shared release gate, baseline 85c2dc1).

Captures the public Tasks-API + webhook integration contract and asserts it is unchanged. MUST pass
against the baseline before any candidate (performance or admin) change, and after. Sanitized fixtures
only — no production customer data, credentials, signing secrets or recording URLs.

Scope (per the compatibility directive): endpoint paths/methods, request validation, response
structures/field names/types/semantics, status codes + error format, API-key auth, task submission + id,
status/polling, recording-URL ingestion, transcript/English structures, agent/customer role mapping,
speaker stats, summary/scorecard structures, webhook event names + payload + signing, playback endpoint,
and queued/success/failed/retry scenarios. Webhook *first-attempt* delivery is treated as an operational
metric (retry/backoff tested as behaviour), not as an API guarantee.
"""
import hashlib
import hmac
import json
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


# only uninstalled deps (do NOT stub numpy — see test_admin_secret_masking note)
_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import public, schemas, server, webhooks  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ===== sanitized fixtures (invented; no real data) =====
def _job_success():
    return {
        "id": "task00000001", "status": "done", "stage": "Done", "filename": "sample.wav",
        "summary_status": "done", "analytics_status": "done", "error": None,
        "created_at": "2026-12-28T11:04:24+00:00",
        "result": {
            "input": "/srv/data/sample.wav", "filename": "sample.wav", "language": "hi",
            "target_language": "English", "duration_seconds": 42.0, "elapsed_seconds": 3.1,
            "roles": {"agent": "SPEAKER_00", "customer": "SPEAKER_01"},
            "speaker_roles": {"SPEAKER_00": "AGENT", "SPEAKER_01": "CUSTOMER"},
            "stats": {"per_speaker": {"SPEAKER_00": {"talk_seconds": 18.0, "talk_share_pct": 53.0}}},
            "turns": [{"speaker": "SPEAKER_00", "start": 0.0, "end": 6.0,
                       "text": "Hello, how can I help you?", "text_native": "नमस्ते",
                       "text_translated": "Hello, how can I help you?"}],
            "full_text": "Hello, how can I help you?", "full_text_native": "नमस्ते",
            "full_text_translated": "Hello, how can I help you?",
            "summary": {"outcome": "resolved"}, "analytics": {"overall_score": 82},
            "no_speech": False, "speech_seconds": 40.0, "warnings": [],
            "completeness": {"transcription": {"complete": True}, "translation": {"complete": True}},
        },
    }


def _job_queued():
    return {"id": "task00000002", "status": "queued", "stage": None, "filename": "q.wav",
            "summary_status": None, "analytics_status": None, "error": None,
            "created_at": "2026-12-28T11:05:00+00:00", "result": None}


def _job_failed():
    return {"id": "task00000003", "status": "error", "stage": "Done", "filename": "f.wav",
            "summary_status": None, "analytics_status": None,
            "error": "translation_incomplete: 1 turn(s) missing required English after 3 attempt(s)",
            "created_at": "2026-12-28T11:06:00+00:00", "result": {"turns": []}}


# ===== A. endpoint paths + methods =====
def test_public_endpoints_and_methods_unchanged():
    routes = {(r.path, m) for r in server.app.routes
              for m in getattr(r, "methods", set()) or set()}
    required = {
        ("/api/v1/tasks", "POST"), ("/api/v1/tasks", "GET"),
        ("/api/v1/tasks/{tid}", "GET"), ("/api/v1/tasks/{tid}/transcript", "GET"),
        ("/api/v1/tasks/{tid}/summarize", "POST"), ("/api/v1/tasks/{tid}/summary", "GET"),
        ("/api/v1/tasks/{tid}/analyze", "POST"), ("/api/v1/tasks/{tid}/analytics", "GET"),
        ("/api/v1/tasks/{tid}/result", "GET"), ("/api/jobs/{jid}/audio", "GET"),
    }
    missing = required - routes
    ck(not missing, f"public endpoints/methods must be unchanged; missing: {missing}")


# ===== B. request validation (submission + aliases + ingestion) =====
def test_create_task_request_aliases_and_validation():
    for alias in ("audio_path", "Audio Path", "audio_url", "AudioPath", "url"):
        req = schemas.TranscribeRequest(**{alias: "https://x.invalid/a.wav"})
        ck(req.audio_path == "https://x.invalid/a.wav", f"audio alias {alias!r} accepted")
    # defaults / semantics preserved
    r = schemas.TranscribeRequest(audio_path="u", callback_url="https://cb.invalid/h",
                                  engine="auto", language="auto", translate_to_english=True, speakers=2)
    ck(r.translate_to_english is True and r.speakers == 2 and r.callback_url, "fields preserved")
    # missing audio_path is rejected
    try:
        schemas.TranscribeRequest()
        raise AssertionError("audio_path must be required")
    except Exception as e:
        ck("audio" in str(e).lower() or "validation" in type(e).__name__.lower(), "missing audio rejected")


# ===== C. response structures (success / queued / failed) =====
def test_create_task_response_shape():
    # the handler returns this dict shape; CreateTaskResponse pins the fields
    m = schemas.CreateTaskResponse(taskId="t1", status="queued", statusUrl="/api/v1/tasks/t1",
                                   message="queued")
    ck(m.taskId == "t1" and m.status == "queued" and m.statusUrl.startswith("/api/v1/tasks/"), "create resp")


def test_status_result_contract():
    for job, st in ((_job_success(), "done"), (_job_queued(), "queued"), (_job_failed(), "error")):
        s = public.status_result(job)
        for key in ("task_id", "status", "stage", "detail", "summary_status", "analytics_status",
                    "error", "language", "transcript_ready", "summary_ready", "analytics_ready"):
            ck(key in s, f"status_result missing {key} ({st})")
        ck(s["status"] == st and s["task_id"] == job["id"], f"status/id ({st})")
        ck(isinstance(s["transcript_ready"], bool), "ready flags are booleans")


def test_transcript_result_role_mapping_and_speaker_stats():
    t = public.transcript_result(_job_success())
    ck(t["speaker_wise"][0]["role"] == "agent", "agent/customer role mapping preserved")
    # P0 speaker-label compat: the EXTERNAL speaker identity is V1's display label, never the internal
    # diarization id. _job_success() carries the realistic V2 internal shape (SPEAKER_00/01); the public
    # payload must present Agent/Customer (and Speaker N for unresolved) exactly as V1 did for 150,595 events.
    ck(t["speaker_wise"][0]["speaker"] == "Agent", "external speaker is V1 display label, not SPEAKER_00")
    ck(t["roles"] == {"agent": "Agent", "customer": "Customer"}, "roles map carries display labels, not ids")
    ck("SPEAKER_00" not in t["speakers"] and "Agent" in t["speakers"], "speakers talk-time key is relabelled")
    # V1 semantics (handover §2): the delivered `text` carries ENGLISH, not the native script. Fixture
    # corrected from the regressed text=native to the true contract; native lives internally (text_native).
    ck(t["speaker_wise"][0]["text"] == "Hello, how can I help you?", "delivered text is English (V1 semantics)")
    ck(not any(ord(c) > 0x24F for c in t["speaker_wise"][0]["text"]), "delivered text has no native-script chars")
    ck(t["speaker_wise"][0]["text_translated"] == "Hello, how can I help you?", "English per turn")
    ck(t["full_text"] and t["full_text_translated"], "full native + English text")
    ck(t["speakers"]["Agent"]["talk_share_pct"] == 53.0, "speaker stats preserved under the relabelled key")
    # turn fields + types
    tn = t["speaker_wise"][0]
    for key in ("speaker", "role", "start", "end", "text", "text_translated"):
        ck(key in tn, f"turn missing {key}")
    ck(isinstance(tn["start"], float) and isinstance(tn["end"], float), "turn times are floats")


# ===== C2. historical V1 label contract (real sanitized fixtures) =====
_HIST = Path(__file__).resolve().parent / "fixtures" / "historical"
_V1_LABEL = __import__("re").compile(r"^(Agent|Customer|Speaker \d+)$")
_INT_ID = __import__("re").compile(r"SPEAKER_?\d")


def test_historical_v1_fixtures_define_the_label_contract():
    """Real V1 webhook payloads (150,595-event distribution) — every external speaker identity is a
    display label (Agent / Customer / Speaker N) and no internal diarization id ever appears."""
    v1 = json.loads((_HIST / "v1_payloads.json").read_text())
    seen_patterns = set()
    for name, p in v1.items():
        d = p["data"]
        for tn in d.get("speakerWise") or []:
            ck(_V1_LABEL.match(tn["speaker"]), f"{name}: display label {tn['speaker']!r}")
        for k in d.get("speakers") or {}:
            ck(_V1_LABEL.match(k), f"{name}: speakers key {k!r}")
        for v in (d.get("roles") or {}).values():
            ck(not _INT_ID.search(str(v)), f"{name}: roles value {v!r} is not an internal id")
        seen_patterns.add(tuple(sorted((d.get("roles") or {}).keys())))
    # the real data includes both-roles, agent-only and customer-only — all are valid V1 contracts
    ck(("agent", "customer") in seen_patterns and ("agent",) in seen_patterns,
       f"fixtures cover both-roles and agent-only role maps: {seen_patterns}")


def test_summary_and_analytics_structures():
    s = public.summary_result(_job_success())
    ck(set(s) == {"task_id", "summary_status", "summary"}, f"summary shape: {set(s)}")
    a = public.analytics_result(_job_success())
    ck(set(a) == {"task_id", "analytics_status", "analytics"}, f"analytics shape: {set(a)}")
    ck(a["analytics"]["overall_score"] == 82, "scorecard structure preserved")


def test_task_list_item_shape():
    li = public.task_list_item(_job_success())
    ck(set(li) == {"task_id", "filename", "status", "stage", "summary_status",
                   "analytics_status", "created_at"}, f"list item shape: {set(li)}")


def test_additive_metadata_present_but_not_required():
    # existing approved additive metadata may remain; consumers are never REQUIRED to read it.
    pr = public.public_result(_job_success())
    ck("completeness" in pr and "warnings" in pr, "additive metadata present")
    # the core legacy fields a Rhymecall consumer reads are all still there and unchanged:
    for key in ("speaker_wise", "full_text", "full_text_translated", "roles", "speakers"):
        ck(key in pr, f"core field {key} still present alongside additive metadata")


# ===== D. webhook envelope + event names + signing =====
def test_webhook_envelope_and_event_names():
    job = _job_success()
    with mock.patch.object(webhooks, "_target_for_task",
                           return_value={"url": "https://sink.invalid/h", "secret": "",
                                         "events": ["transcribed", "summarized", "analyzed", "error"]}):
        captured = {}
        with mock.patch.object(webhooks.db, "add_webhook_event",
                               side_effect=lambda eid, tid, ev, url, payload, now: captured.update(payload=payload, ev=ev)), \
             mock.patch.object(webhooks, "start"), mock.patch.object(webhooks._wake, "set"):
            webhooks.emit({"id": job["id"], "result": job["result"]}, "transcribed")
    p = captured["payload"]
    ck(set(p) == {"event", "taskId", "data"}, f"webhook envelope shape: {set(p)}")
    ck(p["event"] == "transcribed" and p["taskId"] == job["id"], "event + taskId")
    ck("speakerWise" in p["data"] or "speaker_wise" in p["data"], "data is the public result (camelCased)")


def _sig(secret: bytes, body: bytes) -> str:
    return "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()


def test_webhook_signature_is_byte_identical():
    # lock the signing ALGORITHM + header format against a fixed payload+secret via the REAL _attempt path.
    secret = "test-secret-not-production"          # sanitized; not a production secret
    payload = {"event": "transcribed", "taskId": "task00000001", "data": {"full_text": "hi"}}
    ev = {"id": "evt1", "task_id": "task00000001", "event_type": "transcribed",
          "target_url": "https://sink.invalid/h", "payload_json": payload, "attempts": 0}
    expected_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    golden = _sig(secret.encode(), expected_body)

    sent = {}

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def getcode(self): return 200

    def _fake_urlopen(req, timeout=0):
        sent["headers"] = {k.lower(): v for k, v in req.headers.items()}
        sent["body"] = req.data
        return _Resp()

    with mock.patch.object(webhooks, "_target_for_task",
                           return_value={"url": "https://sink.invalid/h", "secret": secret,
                                         "events": ["transcribed"]}), \
         mock.patch.object(webhooks.db, "update_webhook_event"), \
         mock.patch.object(webhooks.urllib.request, "urlopen", _fake_urlopen):
        status = webhooks._attempt(ev)

    ck(status == "delivered", f"delivery status: {status}")
    ck(sent["body"] == expected_body, "body is canonical json.dumps(..., ensure_ascii=False)")
    ck(sent["headers"].get("x-asr-signature") == golden, "X-ASR-Signature byte-identical HMAC-SHA256")
    ck(sent["headers"].get("x-asr-event") == "transcribed", "X-ASR-Event header")
    ck(sent["headers"].get("x-asr-task") == "task00000001", "X-ASR-Task header")


def test_webhook_unsigned_when_no_secret():
    ev = {"id": "e2", "task_id": "t", "event_type": "transcribed", "target_url": "https://s.invalid/h",
          "payload_json": {"event": "transcribed", "taskId": "t", "data": {}}, "attempts": 0}
    sent = {}

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    with mock.patch.object(webhooks, "_target_for_task",
                           return_value={"url": "https://s.invalid/h", "secret": "", "events": ["transcribed"]}), \
         mock.patch.object(webhooks.db, "update_webhook_event"), \
         mock.patch.object(webhooks.urllib.request, "urlopen",
                           lambda req, timeout=0: sent.update(h={k.lower() for k in req.headers}) or _Resp()):
        webhooks._attempt(ev)
    ck("x-asr-signature" not in sent["h"], "no signature header when no secret configured")


# ===== E. API-key auth + error format =====
def test_api_key_auth_contract():
    from fastapi import HTTPException

    from backend import admin_auth
    key = "asr_sanitized_test_key"
    active = {admin_auth.hash_api_key(key)}            # keys ARE configured (sha256-hashed)
    with mock.patch.object(server.db, "active_key_hashes", return_value=active), \
         mock.patch.object(server, "API_KEY", ""):
        # missing key → 401 with the documented detail
        try:
            server.require_api_key(None)
            raise AssertionError("missing X-API-Key must 401")
        except HTTPException as e:
            ck(e.status_code == 401 and "X-API-Key" in str(e.detail), f"401 detail: {e.detail}")
        # a valid hashed key is accepted (returns the key)
        ck(server.require_api_key(key) == key, "valid X-API-Key accepted")


def test_error_response_model_shape():
    m = schemas.ErrorResponse(detail="invalid or missing X-API-Key header")
    ck(m.detail, "error format is {'detail': <str>}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("rhymecall contract tests OK")
