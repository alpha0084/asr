"""Public API response shaping — the clean JSON third parties receive."""


def _role_of(roles: dict, spk: str):
    if roles.get("agent") == spk:
        return "agent"
    if roles.get("customer") == spk:
        return "customer"
    return None


def _turn_role(result: dict, spk: str):
    """Authoritative per-turn role. The V1 `roles` map holds only ONE id per role, so with
    diarization fragmentation the other agent/customer ids (and IVR/OTHER) lost their role
    (~501 turns). When the richer `speaker_roles` map is present (V2), use it so EVERY turn keeps
    its resolved role; fall back to the V1 map otherwise. Public contract unchanged: AGENT→'agent',
    CUSTOMER→'customer', everything else → None (role is still 'agent'|'customer'|null)."""
    sr = result.get("speaker_roles") or {}
    if sr:
        role = str(sr.get(spk, "")).upper()
        if role == "AGENT":
            return "agent"
        if role == "CUSTOMER":
            return "customer"
        return None
    return _role_of(result.get("roles", {}) or {}, spk)


def public_result(job: dict) -> dict:
    """Reshape an internal job into the documented public payload."""
    out = {
        "job_id": job.get("id"),
        "status": job.get("status"),
        "stage": job.get("stage"),
    }
    if job.get("status") == "error":
        out["error"] = job.get("error")
        return out

    r = job.get("result") or {}
    roles = r.get("roles", {}) or {}
    out.update({
        "audio_path": r.get("input"),
        "filename": r.get("filename"),
        "language": r.get("language"),
        "translated_to": r.get("target_language"),
        "duration_seconds": r.get("duration_seconds"),
        "processing_seconds": r.get("elapsed_seconds"),
        "roles": roles,
        "speakers": r.get("stats", {}).get("per_speaker", {}),
        "speaker_wise": [
            {
                "speaker": t["speaker"],
                "role": _turn_role(r, t["speaker"]),
                "start": round(t["start"], 2),
                "end": round(t["end"], 2),
                "text": t["text"],
                "text_translated": t.get("text_translated", ""),
            }
            for t in r.get("turns", [])
        ],
        "full_text": r.get("full_text", ""),
        "full_text_translated": r.get("full_text_translated", ""),
        "summary": r.get("summary", {}),
        "analytics": r.get("analytics", {}),
        # VAD gate: true when the recording was blank (no speech) and the pipeline was skipped.
        "no_speech": bool(r.get("no_speech", False)),
        "speech_seconds": r.get("speech_seconds"),
        # P0.18 #3: surface the existing completeness counts + warnings in the public payload (and thus
        # the webhook, via _camelize) — additive only; no existing field removed/renamed.
        "warnings": r.get("warnings", []) or [],
        "completeness": {
            "transcription": r.get("transcription", {}) or {},
            "translation": r.get("translation", {}) or {},
        },
    })
    return out


def _to_camel(key: str) -> str:
    """snake_case → camelCase for a single key (leaves already-camel/plain keys untouched)."""
    head, *rest = key.split("_")
    return head + "".join(word[:1].upper() + word[1:] for word in rest) if rest else key


def _camelize(value):
    """Recursively camelCase every dict key (through nested dicts + lists)."""
    if isinstance(value, dict):
        return {_to_camel(k): _camelize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_camelize(v) for v in value]
    return value


def webhook_result(job: dict) -> dict:
    """The webhook `data` payload — `public_result` fully camelCased (top level + nested
    summary/analytics/speaker_wise/speakers), the contract with rhymecall. Only the webhook uses
    this; the public GET API + admin panel keep `public_result` snake_case unchanged."""
    return _camelize(public_result(job))


def status_result(job: dict) -> dict:
    """Lightweight polling payload: progress + which stages are ready."""
    r = job.get("result") or {}
    return {
        "task_id": job.get("id"),
        "status": job.get("status"),
        "stage": job.get("stage"),
        "detail": job.get("detail"),
        "summary_status": job.get("summary_status"),
        "analytics_status": job.get("analytics_status"),
        "error": job.get("error"),
        "language": r.get("language"),
        "duration_seconds": r.get("duration_seconds"),
        "transcript_ready": bool(r.get("turns")),
        "summary_ready": bool((r.get("summary") or {}).get("summary")),
        "analytics_ready": bool((r.get("analytics") or {}).get("scorecard")),
        # P0.18 #3: completeness flags for the polling path (additive).
        "transcription_complete": (r.get("transcription") or {}).get("complete"),
        "translation_complete": (r.get("translation") or {}).get("complete"),
    }


def transcript_result(job: dict) -> dict:
    r = job.get("result") or {}
    roles = r.get("roles", {}) or {}
    return {
        "task_id": job.get("id"),
        "status": job.get("status"),
        "filename": r.get("filename"),
        "language": r.get("language"),
        "translated_to": r.get("target_language"),
        "duration_seconds": r.get("duration_seconds"),
        "roles": roles,
        "speakers": r.get("stats", {}).get("per_speaker", {}),
        "speaker_wise": [
            {
                "speaker": t["speaker"], "role": _turn_role(r, t["speaker"]),
                "start": round(t["start"], 2), "end": round(t["end"], 2),
                "text": t["text"], "text_translated": t.get("text_translated", ""),
            }
            for t in r.get("turns", [])
        ],
        "full_text": r.get("full_text", ""),
        "full_text_translated": r.get("full_text_translated", ""),
    }


def summary_result(job: dict) -> dict:
    r = job.get("result") or {}
    return {
        "task_id": job.get("id"),
        "summary_status": job.get("summary_status"),
        "summary": r.get("summary", {}),
    }


def analytics_result(job: dict) -> dict:
    r = job.get("result") or {}
    return {
        "task_id": job.get("id"),
        "analytics_status": job.get("analytics_status"),
        "analytics": r.get("analytics", {}),
    }


def task_list_item(job: dict) -> dict:
    return {
        "task_id": job.get("id"),
        "filename": job.get("filename"),
        "status": job.get("status"),
        "stage": job.get("stage"),
        "summary_status": job.get("summary_status"),
        "analytics_status": job.get("analytics_status"),
        "created_at": job.get("created_at"),
    }
