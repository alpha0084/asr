"""V2_ROLE_NATIVE_EVIDENCE: role evidence from the original language and the English text. CPU, synthetic text."""
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "dotenv" not in sys.modules:
    m = types.ModuleType("dotenv"); m.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = m

from backend import config  # noqa: E402
from backend.engines.speaker import role_evidence as ev, role_resolver as rr  # noqa: E402

A, B = "SPEAKER_00", "SPEAKER_01"


def T(*rows):
    return [dict(speaker=r[0], start=i * 5.0, end=i * 5.0 + 4, text=r[1], text_translated=(r[2] if len(r) > 2 else "")) for i, r in enumerate(rows)]


INTRO = {
    "hindi": ("सर राम बात कर रहा हूँ एबीसी डॉट कॉम से", "sir ram talking to abc dot com"),       # the translation loses "from"
    "hindi, company first": ("जी एबीसी कंपनी से बोल रही हूँ", "yes speaking company"),
    "hindi+english": ("हेलो सर दिस इज राम कॉलिंग फ्रॉम एबीसी कैपिटल", "hello sir this is ram"),
    "malayalam": ("സർ എന്റെ പേര് രാമൻ ഞാൻ എബിസി കമ്പനിയിൽ നിന്നാണ് വിളിക്കുന്നത്", "sir my name is raman"),
    "malayalam+english": ("ഐ ആം രാമൻ ഫ്രം എബിസി ക്യാപിറ്റൽ", "i am raman"),
    "english": ("Hi, I'm Sam from Example Capital Market.", "Hi, I'm Sam from Example Capital Market."),
    "english only in the translation": ("ಹಲೋ ನನ್ನ ಹೆಸರು ಸ್ಯಾಮ್", "Hello, my name is Sam and I'm calling from Example Capital."),
}


def test_introduction_found_in_every_language():
    for k, (nat, en) in INTRO.items():
        for a, b in ((A, B), (B, A)):                                                       # never depends on ids or order
            assert ev.find_agent(T((b, "हेलो", "Hello"), (a, nat, en), (b, "ഓക്കെ", "Okay"))) == a, k


def test_account_follow_up_needs_two_turns():
    t = ("आपकी आई डी बनी हुई है", "")
    assert ev.find_agent(T((A, *t), (B, "हाँ"))) is None
    assert ev.find_agent(T((A, *t), (B, "हाँ"), (A, *t))) == A


def test_company_talk_needs_three_turns():
    t = (A, "x", "our platform gives updates")
    assert ev.find_agent(T(t, t, (B, "x", "ok"))) is None
    assert ev.find_agent(T(t, t, t, (B, "x", "ok"))) == A


def test_questions_and_places_are_not_introductions():
    for nat, en in (("आप कहाँ से बात कर रहे हो", "where are you talking from"), ("कौन बोल रहा है", "who is speaking"),
                    ("मैं घर से बात कर रहा हूँ", "i am talking from home"), ("मैं दुबई से बोल रहा हूँ", "i am speaking from dubai"),
                    ("നിങ്ങൾ എവിടെ നിന്നാണ് വിളിക്കുന്നത്", "where are you calling from"),
                    ("x", "I am from Nepal"), ("x", "We are calling from Malaysia"), ("x", "I am not calling from Example Capital"), ("मैं बोल रहा हूँ", "i am speaking")):
        assert "intro" not in ev.turn_evidence(T((A, nat, en))[0]), nat


def test_conflict_means_no_opinion():
    i = INTRO["hindi"]
    assert ev.find_agent(T((A, *i), (B, *i))) is None                                        # bleed: both sides carry it
    assert ev.find_agent(T((A, *i), (B, "x", "we provide trading"))) is None                 # other side talks like the company
    no = (A, "x", "i am not interested")
    assert ev.find_agent(T((A, *i), no)) == A                                                # one stray line: introduction stands
    assert ev.find_agent(T((A, *i), no, no)) is None                                         # repeated: conflicting, no opinion
    t = (A, "x", "our platform gives updates")
    assert ev.find_agent(T(t, t, t, no)) is None                                             # without an introduction one is enough
    assert ev.find_agent(T((A, "हाँ", "yes"), (B, "ठीक है", "ok"))) is None
    late = T((A, *i)); late[0]["start"] = 500.0
    assert ev.find_agent(late) is None


def test_translation_of_another_turn_is_ignored():
    assert ev.turn_evidence(T((A, "ആ", "Okay sir, my name is Sam and I am calling from Example Capital okay"))[0]) == set()


def test_switch_and_roles():
    keep = config.V2_ROLE_NATIVE_EVIDENCE
    t = T((A, "हेलो", "hello"), (B, *INTRO["hindi"]))
    try:
        config.V2_ROLE_NATIVE_EVIDENCE = False
        w = {A: "AGENT", B: "CUSTOMER"}
        assert rr.apply_intro_evidence(t, w) is w                                            # English-only rule cannot see it
        config.V2_ROLE_NATIVE_EVIDENCE = True
        assert rr.apply_intro_evidence(t, w) == {A: "CUSTOMER", B: "AGENT"}
        assert rr.apply_intro_evidence(t, {A: "CUSTOMER", B: "CUSTOMER"}) == {A: "CUSTOMER", B: "AGENT"}
        assert rr.apply_intro_evidence(t, {A: "UNKNOWN", B: "UNKNOWN"}) == {A: "UNKNOWN", B: "AGENT"}   # the other side is not guessed
        for same in ({A: "CUSTOMER", B: "AGENT"}, {A: "CUSTOMER", B: "IVR"}, {A: "AGENT"}):
            assert rr.apply_intro_evidence(t, same) is same
    finally:
        config.V2_ROLE_NATIVE_EVIDENCE = keep


def test_web_address_and_split_introduction():
    site = "सर राम बोल रहा हूँ एबीसी डॉट गेम से गेम वगैरह प्ले करते हो"
    assert ev.find_agent(T((B, "हाँ जी कौन"), (A, site))) == A
    assert ev.find_agent(T((A, "सर मैं वर्क कर रहा हूँ एबीसी डॉट बेट से ऑनलाइन वेबसाइट है"), (B, "ठीक है"))) == A
    split = [dict(speaker=A, start=0, end=4, text="राम बात कर रहा हूँ हैप्पी न्यू ईयर"), dict(speaker=B, start=4, end=5, text="हाँ"),
             dict(speaker=A, start=5, end=9, text="एबीसी डॉट बेट से आपको मैसेज किया")]
    assert ev.find_agent(split) == A
    split[2]["start"] = 30                                                                  # too far apart to be one sentence
    assert ev.find_agent(split) is None


def test_who_is_it_and_echo_mean_no_opinion():
    i = "सर राम बात कर रहा हूँ एबीसी डॉट बेट से"
    assert ev.find_agent(T((A, "कौन"), (A, i), (B, "हाँ"))) is None                            # both voices under one label
    assert ev.find_agent(T((B, "कौन"), (A, i), (B, "हाँ"))) == A
    assert ev.find_agent(T((A, i), (B, "मैं बात कर रहा हूँ भाई दस मिनट"))) is None                  # echoed on the other side
    assert "who" in ev.turn_evidence(T((A, "ഹലോ ആരാണ്", ""))[0]) and "who" in ev.turn_evidence(T((A, "Who is this?", "Who is this?"))[0])
    assert "who" not in ev.turn_evidence(T((A, "who told you about our platform", ""))[0])


def test_other_label_needs_an_introduction():
    intro, acc = T((A, "राम बोल रहा हूँ एबीसी डॉट बेट से"), (B, "नहीं")), T((A, "आपकी आई डी बनी हुई है"), (B, "हाँ"), (A, "आपकी आई डी बनी हुई है"))
    config.V2_ROLE_NATIVE_EVIDENCE = True
    try:
        assert rr.apply_intro_evidence(intro, {A: "OTHER", B: "CUSTOMER"}) == {A: "AGENT", B: "CUSTOMER"}
        assert rr.apply_intro_evidence(acc, {A: "OTHER", B: "CUSTOMER"}) == {A: "OTHER", B: "CUSTOMER"}
        assert rr.apply_intro_evidence(intro, {A: "IVR", B: "CUSTOMER"}) == {A: "IVR", B: "CUSTOMER"}
    finally:
        config.V2_ROLE_NATIVE_EVIDENCE = False


def test_long_text_is_fast():
    s = time.time()
    for w in ("मैं सर से ", "ഞാൻ സാർ നിന്ന് ", "i am sir from the "):
        ev.find_agent(T((A, w * 400, w * 400)))
    assert time.time() - s < 5


if __name__ == "__main__":
    assert config.V2_ROLE_NATIVE_EVIDENCE is False
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            f(); print("ok", n)
    print("native role evidence tests OK")
