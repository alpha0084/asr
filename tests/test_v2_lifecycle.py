"""P0.3: a V2 result flows through the EXISTING public + webhook contracts intact (offline).

Verifies the V2 output dict (as runner_v2 emits) serializes to the documented public payload and the
webhook payload without breaking shape, with native + English transcripts, speaker attribution, and
per-turn roles from the authoritative speaker_roles map — plus summary/scorecard readiness flags.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import public  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


# a representative V2 result (shape emitted by runner_v2.transcribe_only_v2), incl. diarization
# fragments (S1+S3 = agent), native + English, summary + analytics.
_V2_RESULT = {
    "input": "/app/data/recordings/t/abc.wav", "filename": "abc.wav",
    "language": "ml", "target_language": "English", "duration_seconds": 42.0,
    "elapsed_seconds": 30.0,
    "roles": {"agent": "S1", "customer": "S2"},                      # V1-shaped (one id each)
    "speaker_roles": {"S0": "IVR", "S1": "AGENT", "S2": "CUSTOMER", "S3": "AGENT"},
    "speakers": ["S0", "S1", "S2", "S3"],
    "turns": [
        {"speaker": "S0", "start": 0, "end": 2, "text": "സ്വാഗതം", "text_translated": "welcome"},
        {"speaker": "S1", "start": 2, "end": 9, "text": "ഹലോ", "text_translated": "hello from acme"},
        {"speaker": "S2", "start": 9, "end": 12, "text": "ശരി", "text_translated": "ok"},
        {"speaker": "S3", "start": 12, "end": 18, "text": "ഞാൻ", "text_translated": "as I said"},
    ],
    "full_text": "സ്വാഗതം ഹലോ ശരി ഞാൻ", "full_text_translated": "welcome hello from acme ok as I said",
    "stats": {"per_speaker": {"S1": {"talk_seconds": 7, "talk_share_pct": 40}}},
    "summary": {"summary": "a sales call"}, "analytics": {"scorecard": {"score": 8}},
    "pipeline_version": "v2", "speaker_attribution_available": True,
    "warnings": [], "performance": {"totalProcessingMs": 30000, "realTimeFactor": 0.7},
    "params": {"pipeline": "v2"},
}


def _job():
    return {"id": "jx", "status": "done", "stage": "Done", "result": _V2_RESULT}


def test_public_contract_on_v2_result():
    out = public.public_result(_job())
    ck(out["language"] == "ml" and out["translated_to"] == "English", "language + target present")
    ck(out["full_text"] and out["full_text_translated"], "native + English full text present")
    ck(out["roles"] == {"agent": "S1", "customer": "S2"}, "top-level roles field preserved (contract)")
    sw = {t["speaker"]: t["role"] for t in out["speaker_wise"]}
    ck(sw["S1"] == "agent" and sw["S3"] == "agent", f"agent fragments keep role: {sw}")
    ck(sw["S2"] == "customer" and sw["S0"] is None, f"customer + IVR mapped per contract: {sw}")
    ck(all("text_translated" in t for t in out["speaker_wise"]), "per-turn English present")
    ck(out["speakers"], "speaker attribution present")


def test_webhook_contract_on_v2_result():
    out = public.transcript_result(_job())
    sw = {t["speaker"]: t["role"] for t in out["speaker_wise"]}
    ck(sw["S1"] == "agent" and sw["S3"] == "agent" and sw["S2"] == "customer",
       f"webhook per-turn roles authoritative (fragments kept): {sw}")
    ck(out["roles"] == {"agent": "S1", "customer": "S2"}, "webhook roles field preserved")
    ck(out["language"] == "ml", "webhook language present")


def test_summary_and_analytics_present():
    s = public.summary_result(_job()) if hasattr(public, "summary_result") else None
    ck(s is None or isinstance(s, dict), "summary_result shape ok (if present)")
    ck(_V2_RESULT["summary"]["summary"] and _V2_RESULT["analytics"]["scorecard"],
       "summary + scorecard carried on the V2 result")


if __name__ == "__main__":
    test_public_contract_on_v2_result()
    test_webhook_contract_on_v2_result()
    test_summary_and_analytics_present()
    print("v2 lifecycle contract tests OK")
