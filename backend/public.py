"""Public API response shaping — the clean JSON third parties receive."""
import re

from .utils import speaker_label

# Internal diarization ids must never reach a consumer. V2 emits SPEAKER_00 / SPEAKER_01 (and the
# camelCased SPEAKER00 / SPEAKER01, and the SPEAKER_? fallback); V1 only ever emitted the display
# labels Agent / Customer / Speaker N. These two patterns recognise an internal id as a whole value
# and as a whole token embedded in free text (no English word contains "SPEAKER_0", so the in-text
# rewrite only ever touches the real id tokens).
_INTERNAL_ID_RE = re.compile(r"^SPEAKER_?(?:\d+|\?)$")
_INTERNAL_ID_INTEXT = re.compile(r"\bSPEAKER_?\d+\b")


def _is_internal_id(s) -> bool:
    return isinstance(s, str) and bool(_INTERNAL_ID_RE.match(s))


def _external_speaker_map(r: dict) -> dict:
    """Map each internal diarization id -> the V1-style EXTERNAL label, from RESOLVED roles only.

    Reuses V1's historical conventions (refine_speakers.orient / utils.speaker_label): the resolved
    agent id -> "Agent", the resolved customer id -> "Customer" (public `roles` already carries the
    single resolved id per role), and EVERY other speaker -> "Speaker N" (utils.speaker_label), in
    first-appearance order over the turns. It is never positional (never assumes SPEAKER_00 is the
    agent), never forces a role the resolver declined, and never maps two distinct ids onto one label
    — agent/customer are distinct ids and the rest each get a distinct "Speaker N", so `speakers`
    talk-time keys never collide and no speaker's time is merged away. Returns {} when nothing needs
    relabelling (V1 output already uses display labels), so V1 payloads pass through untouched."""
    roles = r.get("roles") or {}
    turns = r.get("turns") or []
    per_speaker = (r.get("stats") or {}).get("per_speaker") or {}
    present = (any(_is_internal_id(t.get("speaker")) for t in turns)
               or any(_is_internal_id(v) for v in roles.values())
               or any(_is_internal_id(k) for k in per_speaker))
    if not present:
        return {}
    mapping: dict = {}
    agent_id, customer_id = roles.get("agent"), roles.get("customer")
    if agent_id is not None:
        mapping[agent_id] = "Agent"
    if customer_id is not None and customer_id not in mapping:
        mapping[customer_id] = "Customer"
    generic: dict = {}

    def _label(spk):
        if spk not in mapping:
            mapping[spk] = speaker_label(spk, generic)   # 'Speaker 1', 'Speaker 2', ...
        return mapping[spk]

    for t in turns:                 # first-appearance order keeps the numbering deterministic
        _label(t.get("speaker"))
    for k in per_speaker:           # a speaker with talk time but no turn still gets a label
        _label(k)
    return mapping


def _relabel_value(obj, smap: dict):
    """Recursively replace any raw id that is a whole string value (e.g. summary.roles.agent) or a
    whole token inside free text (summary / scorecard evidence) with its external label. Dict KEYS
    are left untouched here; `speakers` keys are relabelled explicitly by the caller."""
    if isinstance(obj, str):
        if obj in smap:
            return smap[obj]
        return _INTERNAL_ID_INTEXT.sub(lambda m: smap.get(m.group(0), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _relabel_value(v, smap) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_relabel_value(v, smap) for v in obj]
    return obj


def _ext_roles(roles: dict, smap: dict) -> dict:
    return {k: (smap.get(v, v) if isinstance(v, str) else v) for k, v in roles.items()}


def _ext_speakers(per_speaker: dict, smap: dict) -> dict:
    # smap is injective over distinct ids, so re-keying never collapses two speakers into one.
    return {smap.get(k, k): v for k, v in per_speaker.items()}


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
    # One consistent external speaker map, applied to EVERY public speaker field (roles, speakers,
    # speaker_wise, summary.roles, scorecard text) so an internal diarization id never leaks and the
    # labelling is identical across the API, polling and the webhook. Internal result_json is unchanged.
    smap = _external_speaker_map(r)
    out.update({
        "audio_path": r.get("input"),
        "filename": r.get("filename"),
        "language": r.get("language"),
        "translated_to": r.get("target_language"),
        "duration_seconds": r.get("duration_seconds"),
        "processing_seconds": r.get("elapsed_seconds"),
        "roles": _ext_roles(roles, smap),
        "speakers": _ext_speakers(r.get("stats", {}).get("per_speaker", {}) or {}, smap),
        "speaker_wise": [
            {
                "speaker": smap.get(t["speaker"], t["speaker"]),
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
        "summary": _relabel_value(r.get("summary", {}) or {}, smap) if smap else r.get("summary", {}),
        "analytics": _relabel_value(r.get("analytics", {}) or {}, smap) if smap else r.get("analytics", {}),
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
    smap = _external_speaker_map(r)      # same external mapping as public_result / the webhook
    return {
        "task_id": job.get("id"),
        "status": job.get("status"),
        "filename": r.get("filename"),
        "language": r.get("language"),
        "translated_to": r.get("target_language"),
        "duration_seconds": r.get("duration_seconds"),
        "roles": _ext_roles(roles, smap),
        "speakers": _ext_speakers(r.get("stats", {}).get("per_speaker", {}) or {}, smap),
        "speaker_wise": [
            {
                "speaker": smap.get(t["speaker"], t["speaker"]), "role": _turn_role(r, t["speaker"]),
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
    smap = _external_speaker_map(r)
    return {
        "task_id": job.get("id"),
        "summary_status": job.get("summary_status"),
        "summary": _relabel_value(r.get("summary", {}) or {}, smap) if smap else r.get("summary", {}),
    }


def analytics_result(job: dict) -> dict:
    r = job.get("result") or {}
    smap = _external_speaker_map(r)
    return {
        "task_id": job.get("id"),
        "analytics_status": job.get("analytics_status"),
        "analytics": _relabel_value(r.get("analytics", {}) or {}, smap) if smap else r.get("analytics", {}),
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
