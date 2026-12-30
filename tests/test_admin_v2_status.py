"""Dashboard Step 3: the V2-status shaper reports the DEPLOYED pipeline truthfully — EFFECTIVE worker count
(not V1's saved setting), transcription-vs-end-to-end throughput, an overnight clearance estimate from
MEASURED processing time, real engine/translation/admission stats — and marks anything unmeasured
UNAVAILABLE rather than fabricating it. Pure shaper, synthetic rows."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("docker"); _stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object); _stub("psycopg.types"); _stub("psycopg.types.json", Json=lambda x: x)

from backend import admin_api  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _live():
    return {"workers": 3, "configured_baseline": 2, "live_concurrency": 1, "effective_ceiling": 1,
            "pipeline_version": "v2", "counts": {"queued": 20, "running": 1}}


def _raw():
    return {
        "asr_engines": [("indic_core", 800), ("whisper_large_v3", 120), ("whisper_turbo", 30)],
        "tr_engines": [("indictrans2", 900), ("ollama_qwen_fallback", 40), ("passthrough", 60)],
        "tr_complete": [("true", 50, 0), ("false", 5, 12), (None, 2, 0)],
        "unresolved_turns": [(38,)],
        "fallback_turns": [(40,)],
        "admission_events": [(3, 7)],
        "proc": [(55, 120.0, 90.0)],                     # 55 samples, avg 120s
        "throughput_transcribe": [("2026-12-30", 40), ("2026-12-31", 32)],
        "throughput_e2e": [("2026-12-30", 30), ("2026-12-31", 25)],
    }


def test_effective_worker_count_not_v1_saved():
    s = admin_api._shape_v2_status(_raw(), _live())
    w = s["workers"]
    ck(w["effective"] == 1, f"effective = live concurrency / V2 ceiling, not 3: {w}")
    ck(w["v1_saved_setting"] == 3, "the V1 saved setting is shown SEPARATELY, clearly labelled")
    ck(w["pipeline_version"] == "v2", "pipeline version surfaced")


def test_throughput_split_transcription_vs_end_to_end():
    s = admin_api._shape_v2_status(_raw(), _live())
    t = s["throughput"]
    ck(t["transcription"]["available"] and t["transcription"]["counts"] == [40, 32], f"transcription series: {t}")
    ck(t["end_to_end"]["available"] and t["end_to_end"]["counts"] == [30, 25], "end-to-end series distinct")


def test_overnight_estimate_from_measured_capacity():
    s = admin_api._shape_v2_status(_raw(), _live())
    e = s["overnight_clearance_estimate"]
    # 20 queued × 120s / 1 worker / 3600 = 0.667 h
    ck(e["available"] and abs(e["estimated_hours"] - 0.67) < 0.02, f"estimate from real capacity: {e}")


def test_overnight_estimate_unavailable_without_measured_time():
    raw = _raw(); raw["proc"] = [(0, None, None)]        # no measured processing time
    e = admin_api._shape_v2_status(raw, _live())["overnight_clearance_estimate"]
    ck(e["available"] is False and e["reason"] == "no_measured_processing_time",
       f"never fabricate an estimate without measured time: {e}")


def test_engine_usage_core_whisper_indictrans2_qwen():
    s = admin_api._shape_v2_status(_raw(), _live())
    asr = {i["label"]: i["count"] for i in s["engine_usage"]["asr"]["items"]}
    tr = {i["label"]: i["count"] for i in s["engine_usage"]["translation"]["items"]}
    ck(asr.get("indic_core") == 800 and asr.get("whisper_large_v3") == 120, f"Core/Whisper usage: {asr}")
    ck(tr.get("indictrans2") == 900 and tr.get("ollama_qwen_fallback") == 40, f"IndicTrans2/Qwen-fallback: {tr}")


def test_translation_unresolved_and_fallback():
    s = admin_api._shape_v2_status(_raw(), _live())
    ck(s["translation"]["complete"] == 50 and s["translation"]["incomplete"] == 5, s["translation"])
    ck(s["translation"]["missing_turns"] == 12, "missing English turns summed")
    ck(s["unresolved_turns"]["count"] == 38, "unresolved speech turns surfaced")
    ck(s["qwen_fallback_turns"]["count"] == 40, "Qwen-fallback recoveries surfaced")


def test_gpu_admission_counts_no_fabricated_wait_times():
    s = admin_api._shape_v2_status(_raw(), _live())
    g = s["gpu_admission"]
    ck(g["skipped_gpu_admission"] == 3 and g["asr_admission_retries"] == 7, f"admission counts: {g}")
    ck(g["wait_durations"] == "unavailable_not_persisted", "wait DURATIONS not fabricated (not stored)")


def test_quality_labeled_not_accuracy():
    s = admin_api._shape_v2_status(_raw(), _live())
    ck("NOT transcription" in s["quality_note"], "QA labelled as a measured indicator, not accuracy")


def test_unavailable_vs_zero():
    raw = _raw(); raw["asr_engines"] = None; raw["unresolved_turns"] = []
    s = admin_api._shape_v2_status(raw, _live())
    ck(s["engine_usage"]["asr"] == {"available": False, "reason": "query_unavailable"}, "query fail → unavailable")
    ck(s["unresolved_turns"] == {"available": False, "reason": "no_data"}, "no rows → no_data (not zero)")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("V2-status shaper (Step 3) tests OK")
