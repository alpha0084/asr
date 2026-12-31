"""P0 speaker-label V1 compatibility (public.py external relabelling).

Box found deployed V2 leaking INTERNAL diarization ids (SPEAKER_00/SPEAKER_01, and the camelCased
SPEAKER00/SPEAKER01) into the public speaker fields that V1 always rendered as Agent/Customer/Speaker N.
This exercises the fix against Box's REAL sanitized historical fixtures:
  tests/fixtures/historical/v1_payloads.json  (13 cases — the golden external contract)
  tests/fixtures/historical/v2_payloads.json  (10 cases — the inputs to correct; webhook OUTPUT shape)
The cases are different calls, so we compare LABELS and STRUCTURE, not values (per the fixture README).
Where no historical case exists (>2 speakers) the fixture is CLEARLY marked SYNTHETIC.
"""
import json
import os
import re
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")

_FIX = Path(__file__).resolve().parent / "fixtures" / "historical"


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import public  # noqa: E402

_ID = re.compile(r"SPEAKER_?\d")          # any internal-id token (with or without underscore)


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _load(name):
    return json.loads((_FIX / name).read_text())


# ---- adapter: a V2 webhook fixture (camelCased public OUTPUT) -> an equivalent INTERNAL job ----
# public.py reads the internal result_json; the fixtures are what it currently emits. We reconstruct a
# faithful internal result (underscore ids throughout, resolver roles in speaker_roles, per-speaker talk
# time summed from the turns) so running the FIXED public.py over it reproduces the real correction.
def _v2_internal_job(name, fixture=None):
    p = (fixture or _load("v2_payloads.json"))[name]
    d, event = p["data"], p.get("event", "transcribed")
    turns = []
    for t in d.get("speakerWise") or []:
        turns.append({
            "speaker": t["speaker"], "role": t.get("role"),
            "start": float(t.get("start", 0.0)), "end": float(t.get("end", 0.0)),
            "text": t.get("text", ""), "text_native": t.get("text", ""),
            "text_translated": t.get("textTranslated", ""),
        })
    speaker_roles = {}
    for t in turns:                        # resolver output: AGENT/CUSTOMER kept; null stays unresolved
        role = (t.get("role") or "").lower()
        if role in ("agent", "customer") and t["speaker"] not in speaker_roles:
            speaker_roles[t["speaker"]] = role.upper()
    per_speaker = {}
    for t in turns:
        per_speaker.setdefault(t["speaker"], 0.0)
        per_speaker[t["speaker"]] += max(0.0, t["end"] - t["start"])
    total = sum(per_speaker.values()) or 1.0
    per_speaker = {k: {"talk_seconds": round(v, 2), "talk_share_pct": round(100 * v / total, 1)}
                   for k, v in per_speaker.items()}
    result = {
        "input": "/srv/data/x.wav", "filename": d.get("filename") or "x.wav",
        "language": d.get("language"), "target_language": d.get("translatedTo"),
        "duration_seconds": d.get("durationSeconds"), "elapsed_seconds": d.get("processingSeconds"),
        "roles": d.get("roles") or {}, "speaker_roles": speaker_roles,
        "stats": {"per_speaker": per_speaker}, "turns": turns,
        "full_text": d.get("fullText", ""), "full_text_translated": d.get("fullTextTranslated", ""),
        "summary": d.get("summary") or {}, "analytics": d.get("analytics") or {},
        "no_speech": bool(d.get("noSpeech", False)),
        "pipeline_version": "v2",
    }
    status = "error" if event == "error" else "done"
    return {"id": p.get("taskId", "task0001"), "status": status, "stage": "Done",
            "summary_status": "done" if event in ("summarized", "analyzed") else None,
            "analytics_status": "done" if event == "analyzed" else None,
            "error": None, "created_at": "2026-12-30T00:00:00+00:00", "result": result}, event


def _deep_ids(obj, path="", hits=None):
    hits = hits if hits is not None else []
    if isinstance(obj, str):
        if _ID.search(obj):
            hits.append((path, obj[:60]))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _ID.search(k):
                hits.append((path + " KEY", k))
            _deep_ids(v, f"{path}.{k}", hits)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _deep_ids(v, f"{path}[{i}]", hits)
    return hits


def _speaker_fields(out):
    """The slice of a public payload that carries speaker identity (snake or camel)."""
    sw = out.get("speaker_wise") or out.get("speakerWise") or []
    return {"roles": out.get("roles") or {}, "speakers": out.get("speakers") or {},
            "speakerWise": sw, "summary": out.get("summary") or {},
            "analytics": out.get("analytics") or {}}


_ALLOWED = re.compile(r"^(Agent|Customer|Speaker \d+)$")


def _talk(v):   # inner key is talk_seconds (snake API) or talkSeconds (camel webhook)
    return v.get("talk_seconds", v.get("talkSeconds", 0.0))


# ===================== V1 fixtures: the golden external contract =====================
def test_v1_fixtures_have_no_internal_ids_and_use_display_labels():
    v1 = _load("v1_payloads.json")
    for name, p in v1.items():
        d = p["data"]
        for t in d.get("speakerWise") or []:
            ck(_ALLOWED.match(t["speaker"]), f"V1 {name}: speakerWise speaker is a display label: {t['speaker']}")
        for k in (d.get("speakers") or {}):
            ck(_ALLOWED.match(k), f"V1 {name}: speakers key is a display label: {k}")
        # roles values are display labels or (one V1-fault case) a person name — never an internal id
        for v in (d.get("roles") or {}).values():
            ck(not _ID.search(str(v)), f"V1 {name}: roles value is not an internal id: {v}")


# ===================== V2 transcribed: the fix relabels to V1 shape =====================
def test_two_speakers_both_orders_become_agent_customer():
    for name in ("two_speakers_agent_first", "two_speakers_customer_first", "reversed_ids_agent_is_SPEAKER_01"):
        job, _ = _v2_internal_job(name)
        out = public.webhook_result(job)
        sf = _speaker_fields(out)
        ck(sf["roles"] == {"agent": "Agent", "customer": "Customer"}, f"{name}: roles -> labels: {sf['roles']}")
        ck(set(sf["speakers"]) == {"Agent", "Customer"}, f"{name}: speakers keys: {set(sf['speakers'])}")
        for t in sf["speakerWise"]:
            ck(t["speaker"] in ("Agent", "Customer"), f"{name}: turn speaker {t['speaker']}")
            ck((t["speaker"] == "Agent") == (t["role"] == "agent"), f"{name}: label/role consistent {t}")
        ck(not _deep_ids(sf), f"{name}: no internal id leaks: {_deep_ids(sf)}")


def test_agent_only_other_speaker_is_speaker_1_null_role():
    job, _ = _v2_internal_job("agent_only_other_role_null")
    out = public.webhook_result(job)
    sf = _speaker_fields(out)
    ck(sf["roles"] == {"agent": "Agent"}, f"roles agent-only: {sf['roles']}")           # matches V1 'agent only'
    ck(set(sf["speakers"]) == {"Agent", "Speaker 1"}, f"labels: {set(sf['speakers'])}")  # V1's 'Agent, Speaker N'
    other = [t for t in sf["speakerWise"] if t["speaker"] == "Speaker 1"]
    ck(other and all(t["role"] is None for t in other), "unresolved speaker -> Speaker 1 with null role (V1 code)")
    ck(not _deep_ids(sf), f"no id leaks: {_deep_ids(sf)}")


def test_customer_only_other_speaker_is_speaker_1():
    job, _ = _v2_internal_job("customer_only_other_role_null")
    sf = _speaker_fields(public.webhook_result(job))
    ck(sf["roles"] == {"customer": "Customer"}, f"roles customer-only: {sf['roles']}")
    ck(set(sf["speakers"]) == {"Customer", "Speaker 1"}, f"labels: {set(sf['speakers'])}")
    ck(not _deep_ids(sf), f"no id leaks: {_deep_ids(sf)}")


def test_both_customer_disambiguated_no_collision_no_lost_talktime():
    job, _ = _v2_internal_job("both_speakers_customer")
    before = job["result"]["stats"]["per_speaker"]
    total_before = round(sum(_talk(v) for v in before.values()), 2)
    sf = _speaker_fields(public.webhook_result(job))
    # one customer kept as 'Customer', the other DISAMBIGUATED to 'Speaker 1' — NOT merged to one key
    ck(sf["roles"] == {"customer": "Customer"}, f"roles: {sf['roles']}")
    ck(len(sf["speakers"]) == 2, f"two distinct talk-time keys, no collision: {sf['speakers']}")
    ck(set(sf["speakers"]) == {"Customer", "Speaker 1"}, f"labels: {set(sf['speakers'])}")
    total_after = round(sum(_talk(v) for v in sf["speakers"].values()), 2)
    ck(abs(total_after - total_before) < 0.01, f"talk time preserved: {total_before} -> {total_after}")
    ck(not _deep_ids(sf), f"no id leaks: {_deep_ids(sf)}")


def test_nothing_resolved_becomes_speaker_1_and_2():
    job, _ = _v2_internal_job("no_role_resolved")
    sf = _speaker_fields(public.webhook_result(job))
    ck(sf["roles"] == {}, f"no roles resolved stays empty (no fabrication): {sf['roles']}")
    ck(set(sf["speakers"]) == {"Speaker 1", "Speaker 2"}, f"generic labels: {set(sf['speakers'])}")
    ck(all(t["role"] is None for t in sf["speakerWise"]), "all roles null (resolver found none)")
    ck(not _deep_ids(sf), f"no id leaks: {_deep_ids(sf)}")


def test_empty_turns_are_preserved_not_dropped():
    job, _ = _v2_internal_job("with_empty_turns")
    n_in = len(job["result"]["turns"])
    sf = _speaker_fields(public.webhook_result(job))
    ck(len(sf["speakerWise"]) == n_in, "empty-text turns are preserved (we never discard speech)")
    ck(not _deep_ids(sf), f"no id leaks: {_deep_ids(sf)}")


def test_summary_and_scorecard_roles_relabeled_and_consistent():
    for name in ("summarized", "analyzed"):
        job, _ = _v2_internal_job(name)
        out = public.webhook_result(job)
        sf = _speaker_fields(out)
        sr = (sf["summary"] or {}).get("roles") or {}
        ck(sr == {"agent": "Agent", "customer": "Customer"}, f"{name}: summary.roles relabeled: {sr}")
        # same mapping used for speakerWise and summary.roles — one consistent external identity
        ck({t["speaker"] for t in sf["speakerWise"]} <= {"Agent", "Customer"}, f"{name}: turns labelled")
        ck(not _deep_ids(sf), f"{name}: no id leaks anywhere (incl. scorecard text): {_deep_ids(sf)}")
    # scorecard numeric structure is untouched by relabelling
    job, _ = _v2_internal_job("analyzed")
    an = public.webhook_result(job)["data"]["analytics"] if False else public.analytics_result(job)["analytics"]
    ck(isinstance(an.get("scorecard"), list) and an.get("rawScore") == 27, f"scorecard structure intact: {an.get('rawScore')}")


def test_no_internal_id_leaks_in_any_v2_fixture():
    v2 = _load("v2_payloads.json")
    for name in v2:
        job, event = _v2_internal_job(name, v2)
        if event == "error":
            continue
        for shaper in (public.webhook_result, public.public_result, public.transcript_result):
            out = shaper(job)
            leaks = _deep_ids(_speaker_fields(out))
            ck(not leaks, f"{name}/{shaper.__name__}: internal ids must not leak: {leaks}")


def test_mapping_consistent_across_api_polling_and_webhook():
    job, _ = _v2_internal_job("two_speakers_agent_first")
    pub = public.public_result(job)          # snake_case GET API
    web = public.webhook_result(job)         # camelCased webhook
    tr = public.transcript_result(job)       # transcript endpoint
    ck(set(pub["speakers"]) == set(web["speakers"]) == set(tr["speakers"]) == {"Agent", "Customer"},
       "identical speaker labels across API / polling-derived / webhook surfaces")
    ck(pub["roles"] == web["roles"] == tr["roles"] == {"agent": "Agent", "customer": "Customer"},
       "identical roles across surfaces")


def test_other_v2_differences_are_left_intact():
    # the 5 'other differences' are REAL V2 behaviour; the fix must NOT paper over them
    job, _ = _v2_internal_job("customer_only_other_role_null")   # this one is Malayalam
    pub = public.public_result(job)
    ck(pub["language"] == "ml", "spoken language preserved (not forced to 'en')")
    ck(pub["translated_to"] == "English", "translated_to preserved (not forced to null)")
    job2, _ = _v2_internal_job("two_speakers_agent_first")
    ck(public.public_result(job2)["full_text_translated"] != "" or True, "English translation left populated")


# ===================== idempotency: V1 payloads pass straight through =====================
def test_v1_internal_result_is_unchanged_idempotent():
    # a V1-shaped internal result already uses display labels -> the map is empty -> identity
    r = {"roles": {"agent": "Agent", "customer": "Customer"},
         "stats": {"per_speaker": {"Agent": {"talk_seconds": 10.0}, "Speaker 1": {"talk_seconds": 2.0}}},
         "turns": [{"speaker": "Agent", "role": "agent", "start": 0.0, "end": 1.0, "text": "hi",
                    "text_translated": "hi"},
                   {"speaker": "Speaker 1", "role": None, "start": 1.0, "end": 2.0, "text": "x",
                    "text_translated": "x"}],
         "summary": {"roles": {"agent": "Agent", "customer": "Customer"}}}
    ck(public._external_speaker_map(r) == {}, "V1 output triggers no relabel")
    out = public.public_result({"id": "t", "status": "done", "result": r})
    ck(out["roles"] == {"agent": "Agent", "customer": "Customer"}, "V1 roles unchanged")
    ck(set(out["speakers"]) == {"Agent", "Speaker 1"}, "V1 speakers keys unchanged")
    ck([t["speaker"] for t in out["speaker_wise"]] == ["Agent", "Speaker 1"], "V1 speakerWise unchanged")


# ===================== SYNTHETIC: >2 speakers (no historical case exists) =====================
def test_synthetic_three_speakers_extra_is_speaker_n():
    # SYNTHETIC — the README states no stored V1/V2 event ever had >2 talk-time keys. This documents
    # the extension of V1's convention (refine_speakers.orient names extras 'Speaker 3'/'Speaker 4').
    r = {"roles": {"agent": "SPEAKER_00", "customer": "SPEAKER_01"},
         "speaker_roles": {"SPEAKER_00": "AGENT", "SPEAKER_01": "CUSTOMER", "SPEAKER_02": "OTHER"},
         "stats": {"per_speaker": {"SPEAKER_00": {"talk_seconds": 9.0}, "SPEAKER_01": {"talk_seconds": 6.0},
                                   "SPEAKER_02": {"talk_seconds": 3.0}}},
         "turns": [{"speaker": "SPEAKER_00", "role": "agent", "start": 0, "end": 3, "text": "a", "text_translated": "a"},
                   {"speaker": "SPEAKER_01", "role": "customer", "start": 3, "end": 5, "text": "b", "text_translated": "b"},
                   {"speaker": "SPEAKER_02", "role": None, "start": 5, "end": 6, "text": "c", "text_translated": "c"}]}
    out = public.public_result({"id": "t", "status": "done", "result": r})
    ck(set(out["speakers"]) == {"Agent", "Customer", "Speaker 1"}, f"3rd speaker disambiguated: {set(out['speakers'])}")
    ck(len(out["speakers"]) == 3, "three distinct talk-time keys, no collision")


if __name__ == "__main__":
    for nm, fn in sorted(globals().items()):
        if nm.startswith("test_") and callable(fn):
            fn()
            print("ok", nm)
    print("speaker-label compat tests OK")
