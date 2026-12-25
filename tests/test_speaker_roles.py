"""Speaker-role resolution tests (offline — synthetic turns, fake ollama; no call content).

Covers the in-call participation signals and the LLM-output guardrails. Does NOT assert accuracy on
real calls (that is the Box's benchmark on the private dataset) — these verify the mechanism: signals
are measurements only (no role rules), the model's decision is honored verbatim (no first/longest
override), fragments may share a role, and thin/unavailable evidence stays UNKNOWN.
"""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.engines.speaker import role_resolver as rr  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _install_fake_ollama(chat_impl):
    mod = types.ModuleType("ollama")

    class Client:
        def __init__(self, *a, **k):
            pass

        def chat(self, **kw):
            return chat_impl(kw)
    mod.Client = Client
    sys.modules["ollama"] = mod


# a brief opener (S0) + two sustained participants (S1 drives, S2 responds)
_TURNS = [
    {"speaker": "S0", "text": "welcome to the service", "start": 0, "end": 3},
    {"speaker": "S1", "text": "hello I am calling from acme about an offer", "start": 3, "end": 20},
    {"speaker": "S2", "text": "ok what is this about", "start": 20, "end": 24},
    {"speaker": "S1", "text": "we provide a service that helps you", "start": 24, "end": 50},
    {"speaker": "S2", "text": "how much does it cost", "start": 50, "end": 55},
    {"speaker": "S1", "text": "it is affordable let me explain", "start": 55, "end": 80},
    {"speaker": "S2", "text": "alright thanks", "start": 80, "end": 83},
]


def test_signals_are_measurements_only():
    sig = rr._speaker_signals(_TURNS)
    for s, g in sig.items():
        ck("role" not in g, f"signals carry NO role decision: {s} {g}")
    # the brief opener participates far less and exchanges far less than the sustained participant
    ck(sig["S0"]["speaking_share"] < 0.1, f"opener low speaking share: {sig['S0']}")
    ck(sig["S0"]["exchanges"] < sig["S1"]["exchanges"], "opener has fewer sustained exchanges than S1")
    ck(sig["S1"]["speaking_share"] > sig["S2"]["speaking_share"], "S1 dominates speaking time")
    ck(sig["S0"]["position"] == "opens_call" and sig["S1"]["position"] == "mid_call", "position measured")
    ck(sig["S1"]["turns"] == 3 and sig["S2"]["turns"] == 3 and sig["S0"]["turns"] == 1, "turn counts")


def test_llm_decision_is_honored_no_longest_override():
    # S1 is the LONGEST speaker; the model labels it CUSTOMER. The resolver must NOT override with a
    # "longest = agent" rule — it returns exactly what the model decided.
    def chat(kw):
        return {"message": {"content": '{"roles":[{"speaker":"S0","role":"IVR"},'
                                       '{"speaker":"S1","role":"CUSTOMER"},'
                                       '{"speaker":"S2","role":"AGENT"}]}'}}
    _install_fake_ollama(chat)
    r = rr.resolve_roles(_TURNS, speakers=["S0", "S1", "S2"])["speakerRoles"]
    ck(r == {"S0": "IVR", "S1": "CUSTOMER", "S2": "AGENT"}, f"model decision honored verbatim: {r}")


def test_invalid_and_missing_roles_become_unknown():
    def chat(kw):
        return {"message": {"content": '{"roles":[{"speaker":"S1","role":"boss"}]}'}}  # invalid + S0/S2 missing
    _install_fake_ollama(chat)
    r = rr.resolve_roles(_TURNS, speakers=["S0", "S1", "S2"])["speakerRoles"]
    ck(r == {"S0": "UNKNOWN", "S1": "UNKNOWN", "S2": "UNKNOWN"}, f"invalid→UNKNOWN, missing→UNKNOWN: {r}")


def test_fragments_may_share_a_role():
    # diarization split one agent into S1+S3; both labeled AGENT — kept, not merged/forced-distinct.
    turns = _TURNS + [{"speaker": "S3", "text": "as I was saying about the offer", "start": 83, "end": 95}]
    def chat(kw):
        return {"message": {"content": '{"roles":[{"speaker":"S0","role":"IVR"},'
                                       '{"speaker":"S1","role":"AGENT"},{"speaker":"S2","role":"CUSTOMER"},'
                                       '{"speaker":"S3","role":"AGENT"}]}'}}
    _install_fake_ollama(chat)
    r = rr.resolve_roles(turns, speakers=["S0", "S1", "S2", "S3"])["speakerRoles"]
    ck(r["S1"] == "AGENT" and r["S3"] == "AGENT", f"fragments share AGENT (no merge): {r}")


def test_unavailable_falls_back_to_unknown_not_a_guess():
    def chat(kw):
        raise RuntimeError("ollama down")
    _install_fake_ollama(chat)
    out = rr.resolve_roles(_TURNS, speakers=["S0", "S1", "S2"])
    ck(out["assignmentSource"] == "unavailable", "source=unavailable on failure")
    ck(set(out["speakerRoles"].values()) == {"UNKNOWN"},
       "no heuristic guess on failure — all UNKNOWN (no first/longest rule)")


def test_no_speakers():
    ck(rr.resolve_roles([], speakers=[])["assignmentSource"] == "none", "empty call → none")


def test_two_speaker_uses_previous_validated_path_verbatim():
    # <=2 speakers must use the d0e1623 prompt EXACTLY (utterances only, no signals) — this is the
    # path that regressed when signals were added, so it is preserved to avoid a two-speaker regression.
    system, prompt, num_predict = rr._build_request(_TURNS, ["S1", "S2"])
    ck(system == rr._SYSTEM_SIMPLE, "two-speaker uses the previous validated system prompt")
    ck("participation signals" not in prompt and "signals" not in prompt, "no signals in two-speaker prompt")
    ck("Speakers and their utterances:" in prompt and num_predict == 400, "verbatim two-speaker request")


def test_three_plus_speaker_uses_enriched_signal_path():
    system, prompt, num_predict = rr._build_request(_TURNS, ["S0", "S1", "S2"])
    ck(system == rr._SYSTEM_MULTI, "3+ speakers use the enriched system prompt")
    ck("participation signals" in prompt and "exchanges=" in prompt, "signals present for multi-speaker")
    ck(num_predict == 500, "multi-speaker request")


if __name__ == "__main__":
    for fn in (test_signals_are_measurements_only, test_llm_decision_is_honored_no_longest_override,
               test_invalid_and_missing_roles_become_unknown, test_fragments_may_share_a_role,
               test_unavailable_falls_back_to_unknown_not_a_guess, test_no_speakers,
               test_two_speaker_uses_previous_validated_path_verbatim,
               test_three_plus_speaker_uses_enriched_signal_path):
        fn()
    print("speaker-role resolution tests OK")
