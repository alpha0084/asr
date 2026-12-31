"""V2_ROLE_INTRO_EVIDENCE: explicit self-introduction corrects the role LLM; anything uncertain is left alone. CPU, synthetic text."""
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "dotenv" not in sys.modules:
    m = types.ModuleType("dotenv"); m.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = m

from backend import config  # noqa: E402
from backend.engines import _env  # noqa: E402
from backend.engines.speaker import role_resolver as rr  # noqa: E402

A, B = "SPEAKER_00", "SPEAKER_01"
WRONG = {A: "AGENT", B: "CUSTOMER"}


def T(*rows):
    return [dict(speaker=s, start=i * 5.0, end=i * 5.0 + 4, text="x", text_translated=x) for i, (s, x) in enumerate(rows)]


INTRO = "Hi sir, my name is Sam and I'm calling from Example Capital."


def test_introducer_becomes_agent():
    assert rr.apply_intro_evidence(T((A, "Hello."), (B, INTRO), (A, "Not interested.")), WRONG) == {A: "CUSTOMER", B: "AGENT"}


def test_correct_or_other_roles_untouched():
    ok = {A: "CUSTOMER", B: "AGENT"}
    assert rr.apply_intro_evidence(T((A, "Hello."), (B, INTRO)), ok) is ok
    for r in ("IVR", "UNKNOWN", "OTHER"):
        assert rr.apply_intro_evidence(T((A, "Hello."), (B, INTRO)), {A: r, B: "CUSTOMER"}) == {A: r, B: "AGENT"}
    ivr = {A: "CUSTOMER", B: "IVR"}
    assert rr.apply_intro_evidence(T((B, INTRO)), ivr) is ivr


def test_uncertain_evidence_changes_nothing():
    for rows in (((A, INTRO), (B, INTRO)),                                              # both say it
                 ((B, INTRO), (A, "So do you have any experience in trading?")),        # other side talks like the company
                 ((B, "Who are you, are you calling from Example Capital?"), (A, "Yes.")),
                 ((B, "I am not calling from Example Capital."), (A, "Yes.")),
                 ((B, "I'm calling from India."), (A, "Yes.")),
                 ((B, "I'm from Nepal."), (A, "Yes.")),
                 ((A, "Hello."), (B, "Okay."))):
        assert rr.apply_intro_evidence(T(*rows), WRONG) is WRONG, rows
    late = T((B, INTRO)); late[0]["start"] = 300.0
    assert rr.apply_intro_evidence(late, WRONG) is WRONG


def test_flag_controls_resolver():
    class Client:
        def __init__(self, **k): pass
        def chat(self, **k): return {"message": {"content": json.dumps({"roles": [{"speaker": s, "role": r} for s, r in WRONG.items()]})}}
    keep = sys.modules.get("ollama"), _env.require_v2_ollama, _env.ollama_model, config.V2_ROLE_INTRO_EVIDENCE
    sys.modules["ollama"] = types.SimpleNamespace(Client=Client); _env.require_v2_ollama = lambda: "x"; _env.ollama_model = lambda: "m"
    try:
        turns = T((A, "Hello."), (B, INTRO))
        config.V2_ROLE_INTRO_EVIDENCE = False
        assert rr.resolve_roles(turns)["speakerRoles"] == WRONG
        config.V2_ROLE_INTRO_EVIDENCE = True
        out = rr.resolve_roles(turns)
        assert out["speakerRoles"] == {A: "CUSTOMER", B: "AGENT"} and out["assignmentSource"] == "llm_inferred"
    finally:
        sys.modules["ollama"], _env.require_v2_ollama, _env.ollama_model, config.V2_ROLE_INTRO_EVIDENCE = keep
        if keep[0] is None:
            del sys.modules["ollama"]


if __name__ == "__main__":
    assert config.V2_ROLE_INTRO_EVIDENCE is False
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("ok", n)
    print("role introduction tests OK")
