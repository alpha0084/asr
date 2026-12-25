"""P2: every turn retains its resolved role despite the one-id-per-role V1 map (offline, no models)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import public  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _job(result):
    return {"id": "j", "status": "done", "result": result}


def test_fragmented_agent_turns_keep_role():
    # diarization split the agent into S1+S3 and the customer into S2+S4. The V1 roles map can only
    # name ONE agent + ONE customer id, so S3/S4 turns used to lose their role. speaker_roles fixes it.
    result = {
        "roles": {"agent": "S1", "customer": "S2"},                 # V1-shaped (one id each)
        "speaker_roles": {"S0": "IVR", "S1": "AGENT", "S2": "CUSTOMER",
                          "S3": "AGENT", "S4": "CUSTOMER"},          # authoritative (every id)
        "turns": [
            {"speaker": "S0", "start": 0, "end": 2, "text": "welcome"},
            {"speaker": "S1", "start": 2, "end": 5, "text": "hello from acme"},
            {"speaker": "S2", "start": 5, "end": 7, "text": "ok"},
            {"speaker": "S3", "start": 7, "end": 9, "text": "as I said"},   # agent fragment
            {"speaker": "S4", "start": 9, "end": 11, "text": "how much"},   # customer fragment
        ],
        "stats": {"per_speaker": {}},
    }
    sw = {t["speaker"]: t["role"] for t in public.public_result(_job(result))["speaker_wise"]}
    ck(sw["S1"] == "agent" and sw["S3"] == "agent", f"both agent fragments keep 'agent': {sw}")
    ck(sw["S2"] == "customer" and sw["S4"] == "customer", f"both customer fragments keep 'customer': {sw}")
    ck(sw["S0"] is None, "IVR → null (public contract: agent|customer|null)")
    # NONE of the agent/customer turns are lost (the 501-turn defect)
    lost = [s for s, r in sw.items() if s in ("S1", "S2", "S3", "S4") and r is None]
    ck(not lost, f"no agent/customer turn lost its role: {lost}")


def test_v1_result_without_speaker_roles_unchanged():
    # a V1 result (no speaker_roles) must behave exactly as before — public API contract preserved.
    result = {
        "roles": {"agent": "A", "customer": "B"},
        "turns": [{"speaker": "A", "start": 0, "end": 1, "text": "x"},
                  {"speaker": "B", "start": 1, "end": 2, "text": "y"},
                  {"speaker": "C", "start": 2, "end": 3, "text": "z"}],
        "stats": {"per_speaker": {}},
    }
    sw = {t["speaker"]: t["role"] for t in public.public_result(_job(result))["speaker_wise"]}
    ck(sw == {"A": "agent", "B": "customer", "C": None}, f"V1 fallback unchanged: {sw}")


def test_roles_field_still_present():
    # the top-level `roles` {agent, customer} field is preserved for existing consumers.
    result = {"roles": {"agent": "S1", "customer": "S2"}, "speaker_roles": {"S1": "AGENT"},
              "turns": [], "stats": {"per_speaker": {}}}
    out = public.public_result(_job(result))
    ck(out["roles"] == {"agent": "S1", "customer": "S2"}, f"roles field preserved: {out['roles']}")


if __name__ == "__main__":
    test_fragmented_agent_turns_keep_role()
    test_v1_result_without_speaker_roles_unchanged()
    test_roles_field_still_present()
    print("role compatibility tests OK")
