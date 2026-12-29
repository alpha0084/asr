"""V2 correctness (playground restoration): candidate-config A-E resolver, Core-native LID detector
(candidate-list filter, no fabricated confidence), LID backend selection, and internal per-chunk
language-routing diagnostics. Defaults unchanged. Invented data, no GPU/model."""
import importlib
import os
import sys
import types
from pathlib import Path
from unittest import mock

_TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS))
sys.path.insert(0, str(_TESTS.parent))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend import config  # noqa: E402
from backend.engines.language.base import UNKNOWN  # noqa: E402
from backend.engines.language.core_lid import CoreLID  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


# ---- candidate config A-E ----
def test_default_is_deployed_behaviour():
    with mock.patch.object(config, "V2_CANDIDATE", ""), \
         mock.patch.object(config, "V2_CHUNK_MODE", "speaker_v2"), \
         mock.patch.object(config, "V2_LID_BACKEND", "speechbrain"), \
         mock.patch.object(config, "V2_TRANSLATOR", "qwen"):
        c = config.candidate_config()
    ck(c == {"candidate": "default", "chunk_mode": "speaker_v2", "lid_backend": "speechbrain",
             "translator": "qwen"}, f"default = deployed: {c}")


def test_candidate_map():
    expect = {"A": ("speaker_v2", "speechbrain", "qwen"), "B": ("speaker_v2", "core", "qwen"),
              "C": ("playground", "speechbrain", "qwen"), "D": ("playground", "core", "qwen"),
              "E": ("playground", "core", "indictrans2")}
    for name, (chunk, lid, tr) in expect.items():
        with mock.patch.object(config, "V2_CANDIDATE", name):
            c = config.candidate_config()
        ck((c["chunk_mode"], c["lid_backend"], c["translator"]) == (chunk, lid, tr), f"{name}: {c}")


# ---- Core-native LID ----
def _core(code):
    eng = types.SimpleNamespace(_identify_long=lambda asr, t: code, _asr=object())
    d = CoreLID()
    d._eng = eng
    return d


def test_core_lid_candidate_and_no_fabricated_confidence():
    r = _core("ml").detect([0.0] * 16000)
    ck(r.code == "ml" and r.source == "core", f"in-candidate code: {r}")
    ck(not r.scores, "NO fabricated confidence (Core exposes no score)")


def test_core_lid_out_of_candidate_is_unknown():
    r = _core("sw").detect([0.0] * 16000)             # Swahili — outside the playground candidate list
    ck(r.code == UNKNOWN and r.source == "core", f"out-of-candidate → explicit unknown: {r}")


def test_core_lid_short_and_not_ready():
    ck(_core("ml").detect([0.0] * 100).code == UNKNOWN, "sub-0.5s → unknown (unreliable)")
    d = CoreLID(); d._eng = types.SimpleNamespace()   # no _identify_long / _asr
    ck(d.detect([0.0] * 16000).code == UNKNOWN, "Core not ready → unknown, defer to context")


# ---- backend selection ----
def test_get_lid_selects_backend():
    from backend.pipeline import runner_v2
    from backend.engines.language import core_lid, speechbrain_lid
    runner_v2._lid_cache.clear()
    with mock.patch.object(core_lid.CoreLID, "load", lambda self: None), \
         mock.patch.object(speechbrain_lid.SpeechBrainLID, "load", lambda self: None):
        ck(runner_v2._get_lid("core").__class__.__name__ == "CoreLID", "core backend → CoreLID")
        ck(runner_v2._get_lid("speechbrain").__class__.__name__ == "SpeechBrainLID", "default → SpeechBrainLID")
    runner_v2._lid_cache.clear()


# ---- per-chunk diagnostics in the result (via the mocked end-to-end harness) ----
def test_language_decisions_recorded_internally():
    H = importlib.import_module("test_runner_v2_integration")   # lazy: avoids numpy-stub collection order issue
    from backend.pipeline import runner_v2
    with H._patched():
        r = runner_v2.transcribe_only_v2("/tmp/x.wav", work_id="t")
    ck("language_decisions" in r and len(r["language_decisions"]) == len(r["turns"]), "one decision per chunk")
    d0 = r["language_decisions"][0]
    for k in ("chunk", "code", "detection_source", "confidence", "routing_reason", "engine", "lid_backend"):
        ck(k in d0, f"decision missing {k}: {d0}")
    ck(r["v2_config"]["lid_backend"] in ("speechbrain", "core"), "effective config recorded")
    # diagnostics are INTERNAL — never surface in the public payload
    import json
    from backend import public
    ck("language_decisions" not in json.dumps(public.public_result(
        {"id": "x", "status": "done", "result": r})), "diagnostics never leak to public")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("V2 LID/config/diagnostics tests OK")
