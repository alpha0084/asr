"""Explicit role evidence from a call's own words, in the original language AND in English.

The role LLM reads English only, so an introduction that the translation garbles ("... se baat kar raha hoon" ->
"talking to ...") is invisible to it. This module looks for sentences that say who is calling whom, in Hindi,
Malayalam, English and their mixtures (English words written in Devanagari or Malayalam script included).
Each turn counts at most once per kind, whether it matched in the native text, the English text or both.

It never uses speaker ids, speaker order, talk time or turn counts, and it returns None ("no opinion") whenever
the evidence is missing, appears on both sides, or is contradicted.
"""
import re

INTRO_WITHIN_S = 120.0
COMPANY_TURNS = 3          # one-sided company talk needs this many separate turns to count without an introduction

# --- who is calling: first person + "calling/speaking" + "from X" ------------------------------------------
_EN_PLACE = (r"(?!(?:the )?(?:india|kerala|dubai|tamil|home|here|there|my|this number|your|you|malaysia|singapore|pakistan|nepal"
             r"|bangladesh|sri lanka|qatar|doha|oman|muscat|kuwait|bahrain|saudi|riyadh|jeddah|uae|u a e|emirates|sharjah|ajman"
             r"|abu dhabi|delhi|mumbai|bangalore|bengaluru|chennai|hyderabad|kolkata|pune|kochi|cochin|office|outside|work)\b"
             r"(?! (?:capital|finance|financial|market|sky|bank|group|company)))(?=[a-z])")
_INTRO_EN = re.compile(
    r"\b(?:i am|i'm|im|this is|it's|my name is|myself|we are|we're)\b[^.?!]{0,45}?\b(?:calling|speaking|contacting|call)"
    r"(?: (?:you|to you|sir|ma'am|madam|here|this side))?,? (?:from|on behalf of) " + _EN_PLACE, re.I)
_EN_ORG = r"(?:capital|finance|financial|market|markets|company|group|bank|insurance|solutions?|services?|technolog\w+|trading|traders?|brokers?|brokerage|gaming|website|platform|securities|investments?|academy|institute|properties|realty|real estate|telecom|limited|ltd)"
_NAMED_EN = re.compile(                                   # "I'm Anne from X Capital"; an organisation word is required
    r"\b(?:i am|i'm|this is|my name is|myself)\b(?:\s+[^\s.?!]+){1,5}?,?\s+from\s+(?:the\s+)?(?:[^\s.?!]+\s+){0,4}?" + _EN_ORG + r"\b", re.I)
_INTRO_EN_NOT = re.compile(
    r"\b(?:not|never|who|are you|you are|you're|why|where)\b[^.?!]{0,25}\b(?:calling|speaking|contacting)\b", re.I)

_HOON = r"(?:हूँ|हूं|हुँ|हुं|हू|हु)"
_HI_TALK = rf"(?:(?:बात|कॉल|फोन|फ़ोन)\s+(?:कर|किया)|बोल)\s*(?:रहा|रही)\s*{_HOON}"
_HI_PLACE = r"(?:कहाँ|कहां|किधर|घर|दुबई|इंडिया|वहाँ|यहाँ|यहां|वहां|फोन|फ़ोन|नंबर|आप|तुम|मेरे|इस|उस|जब|तब|अब|कब|बाद|पहले|वजह|तरफ|दिल|ध्यान|आराम|नाम)"
# "<X> se baat kar raha hoon" and "baat kar raha hoon <X> se"
_INTRO_HI = (
    re.compile(rf"(?<!\S)(?!{_HI_PLACE}\s)\S+\s+से\s+(?:\S+\s+){{0,2}}?{_HI_TALK}"),
    re.compile(rf"{_HI_TALK}\s+(?:\S+\s+){{0,6}}?(?!{_HI_PLACE}\s)\S+\s+से(?=\s*(?:$|[।,.?!]|सर|मैम|मैडम|ऑनलाइन|आई|आप|एक|मैं|जी|हाँ))"),
    re.compile(r"(?:मैं|मैंने|मेरा नाम|दिस इज|दिस इज़|आई एम|आई ऍम|माय नेम)(?:\s+\S+){0,6}?\s+(?:कॉलिंग|स्पीकिंग|कॉल)\s+(?:फ्रॉम|फ़्रॉम|फ्रम)\s+\S+"),
    re.compile(rf"(?:मैं|मैंने|मेरा नाम)(?:\s+\S+){{0,7}}?\s+(?!{_HI_PLACE}\s)\S+\s+से\s+(?:आपको\s+)?(?:कॉल|फोन|फ़ोन)\s+(?:किया|कर)"),
)
# "<name> baat kar raha hoon ... <site> dot <x> se": a web address is a company whatever follows it
_HI_SITE = r"(?:डॉट|डोट|डाट)\s+\S+\s+से(?!\S)"
_HI_WORK = rf"(?:{_HI_TALK}|(?:वर्क|काम)\s+कर\s*(?:रहा|रही)\s*{_HOON})"
_SITE_HI = re.compile(rf"{_HI_WORK}\s+(?:\S+\s+){{0,7}}?{_HI_SITE}|{_HI_SITE}\s+(?:\S+\s+){{0,4}}?{_HI_WORK}")
_HI_ORG = r"(?:कैपिटल|कैपिटल्स|फाइनेंस|फाइनेंशियल|फाइनेंसियल|मार्केट|मार्केट्स|कंपनी|कम्पनी|ग्रुप|बैंक|इंश्योरेंस|सर्विसेज|ट्रेडिंग|ब्रोकर|गेमिंग|वेबसाइट|प्लेटफॉर्म|प्लेटफार्म)"
_NAMED_HI = re.compile(rf"(?:मेरा नाम|मैं|दिस इज|दिस इज़|आई एम|माय नेम)\s+(?:\S+\s+){{1,8}}?(?:{_HI_ORG}\s+(?:\S+\s+){{0,2}}?से|(?:फ्रॉम|फ़्रॉम|फ्रम)\s+(?:\S+\s+){{0,4}}?{_HI_ORG})(?!\S)")
_INTRO_HI_NOT = re.compile(r"(?:कौन|कहाँ|कहां|किधर)\s*(?:\S+\s+){0,3}?(?:से\s+)?(?:बात कर|बोल|कॉल कर)\s*(?:रहे|रहा|रही)\s*(?:हो|हैं|है)")

_ML_SELF = r"(?:ഞാൻ|ഞാന്|ഞങ്ങൾ|നമ്മൾ|നമ്മള്|എന്റെ പേര്|ദിസ് ഈസ്|ഐ ആം|ഐ ആം|അയാം|മൈ നെയിം)"
_ML_CALL = r"(?:കോൺടാക്ട് ചെയ്|വിളിക്കുന്ന|വിളിക്കുവാ|വിളിക്കുകയാ|വിളിച്ച|സംസാരിക്കുന്ന|സംസാരിക്കുക|കോൾ ചെയ്യുന്ന|കോൾ ചെയ്ത|കോള് ചെയ്)\S*"
_ML_FROM = r"(?:\S*(?:ൽ|ല്|യിൽ|മിൽ|സിൽ|ഇൽ)\s*)?(?:നിന്ന്|നിന്നും|നിന്നാണ്|നിന്നാ|നിന്നു|നിന്നായിരുന്നു)"
_INTRO_ML = (
    re.compile(rf"{_ML_SELF}(?:\s+\S+){{0,12}}?\s+{_ML_FROM}(?:\s+\S+){{0,4}}?\s+{_ML_CALL}"),
    re.compile(rf"{_ML_SELF}(?:\s+\S+){{0,8}}?\s+(?:കോളിംഗ്|കോളിങ്|കോളിങ്ങ്|കോൾ|സ്പീക്കിംഗ്|സ്പീക്കിങ്|സംസാരിക്കുന്നത്|വിളിക്കുന്നത്)\s+ഫ്രം\s+\S+"),
    re.compile(r"(?:കോളിംഗ്|കോളിങ്|കോളിങ്ങ്)\s+(?:യു\s+)?ഫ്രം\s+\S+"),
    re.compile(rf"{_ML_SELF}(?:\s+\S+){{0,8}}?\s+(?:ക്യാപിറ്റൽ|ക്യാപിറ്റൽസ്|ഫിനാൻസ്|കമ്പനി|പ്ലാറ്റ്ഫോം)\S*(?:\s+\S+){{0,4}}?\s+വിളിക്കുന്ന\S*"),
)
_ML_ORG = r"(?:ക്യാപിറ്റ|കാപ്പിറ്റ|കാപിറ്റ|ഫിനാൻസ്|ഫിനാൻഷ്യ|ഫൈനാൻഷ്യ|മാർക്കറ്റ|കമ്പനി|ഗ്രൂപ്പ|ബാങ്ക|ഇൻഷുറൻസ|ട്രേഡിങ|ട്രേഡിംഗ|ബ്രോക്ക|ഗെയിമിങ|ഗെയിമിംഗ|വെബ്സൈറ്റ|പ്ലാറ്റ്ഫോ)\S*"
_NAMED_ML = (
    re.compile(rf"എന്റെ പേര്(?:\s+\S+){{1,9}}?\s+{_ML_ORG}(?:\s+\S+){{0,4}}?\s+(?:{_ML_FROM}|{_ML_CALL})"),
    re.compile(rf"(?:ഐ ആം|ഐ ആം|അയാം|ദിസ് ഈസ്|മൈ നെയിം|ഞാൻ|എന്റെ പേര്)(?:\s+\S+){{1,6}}?\s+ഫ്രം\s+(?:\S+\s+){{0,3}}?{_ML_ORG}"),
)
_INTRO_ML_NOT = re.compile(r"(?:എവിടെ|എവിടുന്ന|ആരാ|ഏത്|നിങ്ങൾ|നിങ്ങള്)\S*(?:\s+\S+){0,4}?\s+(?:വിളിക്കുന്ന|സംസാരിക്കുന്ന|വിളിച്ച)")

# --- talks on the company's behalf -------------------------------------------------------------------------
_COMPANY_EN = re.compile(
    r"\b(?:our (?:company|platform|website|services?|team|experts?|clients?|market)|we (?:provide|offer|help|deal)"
    r"|introduce (?:our|my|the|you)|introduct(?:ion|ory) call|interactive call|company providing|here to help"
    r"|this call is (?:just |actually )?(?:regarding|for)|(?:have|had) (?:you|any)[^.?!]{0,30}(?:experience|trad|invest)"
    r"|experiences? in|investment platform|trading platform|opportunit\w+|i spoke (?:to|with) you"
    r"|i (?:will|can|'ll) (?:send|share|explain|guide)|(?:my|a) colleague|remember me"
    r"|(?:calling|speaking|talking|contacting|reaching)[^.?!]{0,15} (?:from|regarding|(?:on )?behalf))\b", re.I)
_COMPANY_HI = re.compile(
    r"(?:हमारी|हमारे|हमारा|अपने|अपनी)\s+(?:वेबसाइट|कंपनी|प्लेटफॉर्म|प्लेटफार्म|सर्विस|टीम)"
    r"|(?:बोनस|ऑफर)(?:\s+\S+){0,5}?\s+(?:दूँगा|दूंगा|दूँगी|देंगे|करूँगा|करूंगा|चल रहा)|ऑफर चल रहा"
    r"|हम\s+(?:\S+\s+){0,4}?(?:प्रोवाइड|सर्विस)")
_COMPANY_ML = re.compile(
    r"(?:ഞങ്ങളുടെ|നമ്മുടെ|ഞങ്ങടെ|നമ്മടെ)\s+(?:\S+\s+)?(?:കമ്പനി|പ്ലാറ്റ്ഫോ|വെബ്സൈറ്റ്|ടീം|സർവീസ്|ക്ലയന്റ്)\S*"
    r"|(?:എന്റെ|നമ്മുടെ)\s+(?:ഒരു\s+)?കൊളീഗ്|ഇൻട്രൊ?ഡ(?:ക്ഷൻ|്യൂസ്)\S*|ഞങ്ങൾ\s+(?:\S+\s+){0,4}?പ്രൊവൈഡ്")

# --- contacts the other person about an account THEY opened --------------------------------------------------
_ACCOUNT_EN = re.compile(
    r"\byou (?:had |have |'ve )?(?:already )?(?:created|made|registered|opened|signed up)\b[^.?!]{0,40}\b(?:id|account|website|platform|registration)\b"
    r"|\byour (?:id|account) (?:is|has been|was) (?:created|made|ready|active|registered)", re.I)
_ACCOUNT_HI = re.compile(
    r"(?:आपने|आपकी|आपका|आप)\s+(?:\S+\s+){0,3}?(?:आई डी|आईडी|अकाउंट|रजिस्ट्रेशन|रजिस्टर)\s+(?:\S+\s+){0,2}?(?:बना|बनवा|बनी|किया|खोल)\S*"
    r"|(?:आई डी|आईडी|अकाउंट)\s+बनी\s+(?:हुई\s+)?है(?:\s+\S+){0,5}?\s+(?:प्ले|आपकी|खेल)")
_ACCOUNT_ML = re.compile(
    r"(?:സാർ|സർ|നിങ്ങൾ|മാഡം|മാം|ചേട്ടൻ)\S*\s+(?:\S+\s+){0,5}?(?:രജിസ്റ്റർ|അക്കൗണ്ട്|രജിസ്ട്രേഷൻ)\S*\s+(?:\S+\s+){0,2}?(?:ചെയ്തിരു|ചെയ്തിട്ടു|എടുത്തിരു|എടുത്തിട്ടു|ഓപ്പൺ ചെയ്)")

# --- the whole turn is "who is it?" ------------------------------------------------------------------------
_WHO = re.compile(r"^(?:(?:hello|yes|sorry|हेलो|हैलो|हलो|हाँ|जी|नमस्ते|ഹലോ|ഹലൊ)[\s,]+)*(?:who(?:'s| is)?(?: this| it| that)?|कौन|कौन है|कौन हैं|ആരാ|ആരാണ്|ആര്)(?:\s+(?:sir|सर|जी|है))*[\s?.,!]*$", re.I)

# --- asks who is calling, or turns the caller down -----------------------------------------------------------
_ENQUIRY_EN = re.compile(
    r"\b(?:who(?:'s| is| are)? (?:this|speaking|calling|you)|where are you (?:calling|speaking|talking) from"
    r"|which company (?:are you|is this)|what(?:'s| is) your company|how did you get my number|who gave you my number"
    r"|(?:i am|i'm|im) not (?:at all )?interested|don't call me|do not call me|stop calling|remove my number)\b", re.I)
_ENQUIRY_HI = re.compile(
    r"(?:कौन|कहाँ से|कहां से|किधर से)\s+(?:\S+\s+){0,2}?(?:बात कर|बोल|कॉल कर)\s*(?:रहे|रहा|रही)\s*(?:हो|हैं|है)"
    r"|(?:मुझे|मेरे को|हमको|मेरेको)\s+(?:\S+\s+){0,3}?(?:इंटरेस्ट|इंट्रेस्ट|इंटरेस्टेड)\s+नहीं|(?:फोन|फ़ोन|कॉल)\s+मत\s+कर")
_ENQUIRY_ML = re.compile(
    r"(?:എവിടെ|എവിടുന്ന|ഏത് കമ്പനി|ആരാ)\S*\s+(?:\S+\s+){0,2}?വിളിക്കുന്ന|എനിക്ക്\s+(?:\S+\s+){0,3}?(?:താല്പര്യമില്ല|താൽപര്യമില്ല|താൽപ്പര്യമില്ല|ഇന്ററസ്റ്റില്ല|ഇൻട്രസ്റ്റില്ല)|ഇനി വിളിക്കരുത്")


def _both(turn):
    nat = (turn.get("text_native") or turn.get("text") or "").strip()
    eng = (turn.get("text_translated") or "").strip()
    if nat and len(eng.split()) > 4 * len(nat.split()) + 6:
        eng = ""                                          # far too long for this turn: it belongs to a neighbour
    return nat, eng


def turn_evidence(turn) -> set:
    """The kinds of role evidence one turn carries: intro, company, account, enquiry."""
    nat, eng = _both(turn)
    got = set()
    en = [x for x in {nat, eng} if x]
    if any((_INTRO_EN.search(x) or _NAMED_EN.search(x)) and not _INTRO_EN_NOT.search(x) for x in en) \
            or ((_NAMED_HI.search(nat) or _SITE_HI.search(nat) or any(p.search(nat) for p in _INTRO_HI)) and not _INTRO_HI_NOT.search(nat)) \
            or (any(p.search(nat) for p in _INTRO_ML + _NAMED_ML) and not _INTRO_ML_NOT.search(nat)):
        got.add("intro")
    if any(_COMPANY_EN.search(x) for x in en) or _COMPANY_HI.search(nat) or _COMPANY_ML.search(nat):
        got.add("company")
    if any(_ACCOUNT_EN.search(x) for x in en) or _ACCOUNT_HI.search(nat) or _ACCOUNT_ML.search(nat):
        got.add("account")
    if any(_ENQUIRY_EN.search(x) for x in en) or _ENQUIRY_HI.search(nat) or _ENQUIRY_ML.search(nat):
        got.add("enquiry")
    if _WHO.match(nat) or (not got and _WHO.match(eng)):
        got.add("who")
    return got


JOIN_WITHIN_S = 3.0        # an introduction can be split over two turns of the same speaker


def _split_intro(prev, t) -> bool:
    """True when two consecutive turns of one speaker form an introduction that neither holds alone."""
    if prev is None or float(t.get("start") or 0.0) - float(prev.get("end") or prev.get("start") or 0.0) > JOIN_WITHIN_S:
        return False
    nat = " ".join((_both(prev)[0], _both(t)[0]))
    return "intro" in turn_evidence({"text": nat})


def collect(turns) -> dict:
    """{speaker: {kind: number of turns}}; introductions count only early in the call."""
    out, last = {}, {}
    for t in turns:
        d = out.setdefault(t.get("speaker"), {})
        prev, last[t.get("speaker")] = last.get(t.get("speaker")), t
        kinds = turn_evidence(t)
        if "intro" not in kinds and not (prev is not None and "intro" in turn_evidence(prev)) and _split_intro(prev, t):
            kinds = kinds | {"intro"}
        for k in kinds:
            if k == "intro" and float(t.get("start") or 0.0) > INTRO_WITHIN_S:
                continue
            d[k] = d.get(k, 0) + 1
    return out


ECHO_WITHIN_S = 6.0
_SELF_HI = re.compile(_HI_WORK)


def _echoed(turns, s) -> bool:
    """True when the other side says "... baat kar raha hoon" right around this speaker's introduction: the same
    sentence was written down under both labels, so it does not show whose it is."""
    at = [float(t.get("start") or 0.0) for t in turns if t.get("speaker") == s and "intro" in turn_evidence(t)]
    return any(t.get("speaker") != s and _SELF_HI.search(_both(t)[0])
               and any(abs(float(t.get("start") or 0.0) - a) <= ECHO_WITHIN_S for a in at) for t in turns)


def find_agent(turns):
    """The one speaker whose own words show they called on a company's behalf, or None."""
    ev = collect(turns)
    strong = [s for s, d in ev.items() if d.get("intro") or d.get("account", 0) >= 2
              or d.get("company", 0) >= COMPANY_TURNS]
    if len(strong) != 1:
        return None                                       # nobody, or both sides (bleed / mis-split speech)
    s = strong[0]
    if ev[s].get("enquiry", 0) > (1 if ev[s].get("intro") else 0):
        return None                                       # the same voice also asks who is calling / declines; one stray
        #                                                   line on the wrong side does not outweigh an introduction
    if ev[s].get("who", 0) and ev[s]["who"] >= ev[s].get("intro", 0):
        return None                                       # answers the phone with "who is it?": two voices under one label
    if ev[s].get("intro") and _echoed(turns, s):
        return None
    if any(d.get("company") or d.get("account") for o, d in ev.items() if o != s):
        return None                                       # the other side talks like the company too
    return s
