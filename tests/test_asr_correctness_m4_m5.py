"""M4: stage-by-stage chunk diagnostics locate fragmentation (counts + duration distribution + speaker
churn). M5: configurable playground English-on-Core routing (default OFF ⇒ unchanged). Plus the
translation-only harness assembly. Pure CPU, synthetic data."""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.pipeline.speaker_chunker import chunk_stage_report  # noqa: E402
from backend.engines.asr import router  # noqa: E402
from backend import config  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def seg(s, e, spk):
    return {"start": s, "end": e, "speaker": spk}


# ---- M4: stage-by-stage diagnostics ----
def test_stage_report_traces_fragmentation():
    # many short, speaker-alternating segments → high churn, lots of sub-1.5s chunks
    diar = [seg(i * 1.0, i * 1.0 + 0.8, "S%d" % (i % 2)) for i in range(10)]
    rep = chunk_stage_report(diar, 12.0, mode="playground")
    ck(rep["speakers"] == 2 and rep["speaker_change_boundaries"] == 9, f"churn captured: {rep}")
    for stage in ("raw", "presplit", "grouped", "final"):
        ck("n" in rep[stage] and "under_1_5s_pct" in rep[stage], f"stage {stage} has a distribution")
    ck(rep["final"]["under_1_5s"] >= 1, "sub-1.5s chunks are reported, not hidden")


def test_stage_report_long_single_speaker_splits():
    diar = [seg(0.0, 70.0, "S0")]                       # one 70s run → presplit must cut it to <=28s
    rep = chunk_stage_report(diar, 70.0, mode="playground")
    ck(rep["raw"]["n"] == 1 and rep["presplit"]["n"] >= 3, f"long run split at presplit: {rep}")
    ck(rep["final"]["max"] <= 28.3, "final chunks within the Core limit")


def test_stage_report_both_modes():
    diar = [seg(0.0, 6.0, "A"), seg(6.5, 12.0, "A"), seg(12.3, 18.0, "B")]
    pg = chunk_stage_report(diar, 20.0, mode="playground")
    v2 = chunk_stage_report(diar, 20.0, mode="speaker_v2")
    ck(pg["mode"] == "playground" and v2["mode"] == "speaker_v2", "both modes report")
    ck(pg["final"]["n"] >= 1 and v2["final"]["n"] >= 1, "both produce final chunks")


# ---- M5: English-on-Core routing ----
def test_english_default_routes_to_whisper():
    with mock.patch.object(config, "V2_ENGLISH_ON_CORE", False):
        ck(router.route("en")[0] == "whisper_turbo", "default English → Whisper turbo (unchanged)")


def test_english_on_core_when_enabled():
    with mock.patch.object(config, "V2_ENGLISH_ON_CORE", True):
        ck(router.route("en")[0] == "indic_core", "flag on → English prefers Core (playground parity)")
        ck(router.route("accented_en")[0] == "indic_core", "accented English also prefers Core")
        # non-English routing is untouched by the flag
        ck(router.route("ml")[0] == "indic_core" and router.route("ta")[0] == "indic_core", "Indic unchanged")
    with mock.patch.object(config, "V2_ENGLISH_ON_CORE", True):
        # an explicit caller override still wins over the flag
        ck(router.route("en", overrides={"en": ["whisper_large_v3"]})[0] == "whisper_large_v3",
           "explicit override beats the flag")


# ---- translation-only harness ----
def test_translate_only_assembly():
    from benchmarks.translate_only import _translate_call
    from backend.engines.translation.base import TranslationOut
    turns = [{"text": "നമസ്കാരം", "language": "ml"}, {"text": "", "language": "ml"},
             {"text": "ഒന്ന്", "language": "ml"}]
    with mock.patch("backend.engines.translation.router.translate_items",
                    return_value=[TranslationOut(i=0, text="hello", engine="x"),
                                  TranslationOut(i=1, text="one", engine="x")]):
        english, info = _translate_call(turns, "qwen")
    ck(english == ["hello", "", "one"], f"index-aligned, blanks preserved: {english}")
    ck(info == {"required": 2, "resolved": 2}, f"counts over non-empty turns: {info}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("M4/M5 tests OK")
