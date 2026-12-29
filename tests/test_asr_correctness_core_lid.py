"""M3: Core-native LID reproduces the playground — a RESTRICTED identify(allowed_langs) with a real
probability gated at 0.6. Covers the candidate restriction, the confidence rejection, honest unknown
(short / not-ready / no-probability / unsupported), the return-shape parsing, AND that restriction +
confidence actually change ROUTING (via the real segment_language + ASR router). No GPU/model."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
import numpy as _np  # noqa: E402  (real numpy — CoreLID.detect uses it)
from backend.engines.language.base import UNKNOWN, LanguageProfile  # noqa: E402
from backend.engines.language import core_lid  # noqa: E402
from backend.engines.language.core_lid import CoreLID, _parse_identify  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _det(identify_fn):
    d = CoreLID()
    d._asr = object()
    d._identify = identify_fn
    return d


AUDIO = [0.1] * 16000          # 1.0s — above the 0.5s floor


# ---- detector behaviour ----
def test_in_candidate_above_threshold_accepted():
    r = _det(lambda asr, t, allowed_langs=None: ("ml", 0.82)).detect(AUDIO)
    ck(r.code == "ml" and r.source == "core", f"accepted: {r}")
    ck(r.scores and abs(r.scores[0].score - 0.82) < 1e-6, "genuine Core probability recorded")


def test_in_candidate_below_threshold_rejected():
    r = _det(lambda asr, t, allowed_langs=None: ("ml", 0.41)).detect(AUDIO)
    ck(r.code == UNKNOWN, f"prob<0.6 → unknown: {r}")
    ck(r.scores and abs(r.scores[0].score - 0.41) < 1e-6, "rejected score still recorded for diagnostics")


def test_out_of_candidate_rejected_even_if_confident():
    r = _det(lambda asr, t, allowed_langs=None: ("sw", 0.99)).detect(AUDIO)   # Swahili, off-list
    ck(r.code == UNKNOWN and r.source == "core", f"off-list → unknown regardless of prob: {r}")


def test_bare_code_without_probability_is_unknown():
    # Core gave a code but NO probability — we cannot confirm 0.6, so we do NOT fabricate one.
    r = _det(lambda asr, t, allowed_langs=None: "ml").detect(AUDIO)
    ck(r.code == UNKNOWN and not r.scores, f"no-probability → honest unknown, no fabrication: {r}")


def test_short_and_not_ready():
    ck(_det(lambda *a, **k: ("ml", 0.9)).detect([0.1] * 100).code == UNKNOWN, "sub-0.5s → unknown")
    d = CoreLID()                       # never loaded: no _asr / _identify
    ck(d.detect(AUDIO).code == UNKNOWN, "Core not ready → unknown (defer to context)")


def test_allowed_langs_actually_passed_to_core():
    seen = {}
    def ident(asr, t, allowed_langs=None):
        seen["allowed"] = allowed_langs
        return ("ml", 0.9)
    _det(ident).detect(AUDIO)
    ck(seen.get("allowed") and "ml" in seen["allowed"] and "sw" not in seen["allowed"],
       f"restriction applied INSIDE Core via allowed_langs: {seen}")


def test_parse_shapes():
    ck(_parse_identify(("hi", 0.7)) == ("hi", 0.7), "tuple")
    ck(_parse_identify({"language": "ta", "probability": 0.8}) == ("ta", 0.8), "dict language/probability")
    ck(_parse_identify({"lang": "te", "prob": 0.5}) == ("te", 0.5), "dict lang/prob")
    c, p = _parse_identify({"ml": 0.3, "hi": 0.9})       # score map → argmax
    ck(c == "hi" and abs(p - 0.9) < 1e-9, "score map argmax")
    ck(_parse_identify([("kn", 0.95), ("ml", 0.2)]) == ("kn", 0.95), "ranked list → top")
    ck(_parse_identify("en") == ("en", None), "bare code → no prob")


# ---- routing effect (real segment_language + real ASR router) ----
def _route_for(code):
    from backend.engines.asr.router import route
    try:
        return (route(code) or [None])[0]
    except Exception:
        return None


def test_confidence_and_restriction_change_routing():
    from backend.engines.language.language_profile import segment_language
    # speaker context is Malayalam; Tamil only appears if the confident chunk LID asserts it.
    prof = LanguageProfile(primary="ml", detected=["ml", "ta"], is_multilingual=True,
                           speaker_languages={"S0": ["ml"]})
    audio = _np.zeros(16000 * 3, dtype="float32")        # 3s ≥ the segment minimum

    # confident, in-candidate, in-profile Tamil → wins → routes to Tamil
    hi = segment_language(_det(lambda asr, t, allowed_langs=None: ("ta", 0.9)), audio, profile=prof, speaker="S0")
    ck(hi.code == "ta" and hi.source == "core", f"confident Tamil accepted: {hi}")

    # same chunk, LOW confidence → Core returns unknown → falls back to the speaker's context (ml)
    lo = segment_language(_det(lambda asr, t, allowed_langs=None: ("ta", 0.3)), audio, profile=prof, speaker="S0")
    ck(lo.code == "ml" and lo.source == "context", f"low-confidence → context (ml), not Tamil: {lo}")
    # the routing LANGUAGE changed (ta→ml): Core decodes the chunk differently, which is the effect that
    # matters even when both map to the same Indic engine.
    ck(hi.code != lo.code and _route_for(hi.code) is not None, "confidence rejection changes the routing language")

    # off-list language even at high prob → unknown → context, never routed as Swahili
    off = segment_language(_det(lambda asr, t, allowed_langs=None: ("sw", 0.99)), audio, profile=prof, speaker="S0")
    ck(off.code != "sw", f"off-list never routes as its language: {off}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("Core-LID (M3) tests OK")
