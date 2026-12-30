"""Admin B2 analytics: the pure shaper turns DB aggregate rows into chart-ready series and, crucially,
distinguishes genuine 'no data' / 'query unavailable' from a real zero — it never fabricates a series."""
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


_stub("docker")
_stub("dotenv", load_dotenv=lambda *a, **k: None)
_stub("psycopg", connect=lambda *a, **k: None)
_stub("psycopg.rows", dict_row=object)
_stub("psycopg.types")
_stub("psycopg.types.json", Json=lambda x: x)

from backend import admin_api  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def _raw():
    return {
        "throughput": [("2026-12-27", "done", 5), ("2026-12-27", "error", 1), ("2026-12-28", "done", 3)],
        "status": [("done", 8), ("error", 1)],
        "languages": [("ml", 6), (None, 2), ("hi", 1)],
        "pipeline": [("v2", 7), ("v1", 2)],
        "engines": [("v2_selfhosted", 7), ("gemini", 2)],
        "translation": [("true", 6), ("false", 1), (None, 2)],
        "transcription": [("true", 8), ("false", 1)],
        "stage_cov": [("done", "done", 7), ("pending", None, 2)],
        "proc": [(9, 42.5, 10.0, 120.0, 38.0, 95.0)],
        "webhooks": [("delivered", 10), ("failed", 2)],
        "qa_score": [(78.5, 7)],
    }


def test_throughput_pivot():
    a = admin_api._shape_analytics(_raw(), {"samples": 0, "avg": {}}, {})
    t = a["throughput"]
    ck(t["available"] and t["days"] == ["2026-12-27", "2026-12-28"], f"ordered days: {t}")
    ck(t["series"]["done"] == [5, 3] and t["series"]["error"] == [1, 0], f"per-status series: {t['series']}")
    ck(t["totals"] == [6, 3], f"daily totals: {t['totals']}")


def test_completeness_tristate():
    a = admin_api._shape_analytics(_raw(), {"samples": 0, "avg": {}}, {})
    ck(a["translation"] == {"available": True, "complete": 6, "incomplete": 1, "unknown": 2}, a["translation"])
    ck(a["transcription"]["complete"] == 8 and a["transcription"]["incomplete"] == 1, a["transcription"])


def test_languages_null_becomes_unknown():
    a = admin_api._shape_analytics(_raw(), {"samples": 0, "avg": {}}, {})
    items = {i["label"]: i["count"] for i in a["languages"]["items"]}
    ck(items.get("unknown") == 2 and items.get("ml") == 6, f"null language → 'unknown': {items}")


def test_unavailable_vs_zero():
    raw = _raw()
    raw["languages"] = None          # query failed
    raw["webhooks"] = []             # ran, no rows
    a = admin_api._shape_analytics(raw, {"samples": 0, "avg": {}}, {})
    ck(a["languages"] == {"available": False, "reason": "query_unavailable"}, a["languages"])
    ck(a["webhooks"] == {"available": False, "reason": "no_data"}, a["webhooks"])
    # a genuine zero is NOT 'unavailable': status with an explicit 0-count row stays available
    raw2 = _raw(); raw2["status"] = [("done", 0)]
    a2 = admin_api._shape_analytics(raw2, {"samples": 0, "avg": {}}, {})
    ck(a2["status"]["available"] and a2["status"]["items"][0]["count"] == 0, "explicit zero stays available")


def test_processing_and_qa_and_resources():
    a = admin_api._shape_analytics(_raw(), {"samples": 12, "avg": {"diarize": 3.1}},
                                   {"gpu": [{"mem_pct": 40}]})
    ck(a["processing_seconds"]["p90"] == 95.0 and a["processing_seconds"]["avg"] == 42.5, a["processing_seconds"])
    ck(a["qa_score"] == {"available": True, "avg": 78.5, "n": 7}, a["qa_score"])
    ck(a["stage_timings"]["available"] and a["stage_timings"]["avg"]["diarize"] == 3.1, a["stage_timings"])
    # resources are a current snapshot; historical time-series is explicitly NOT available
    ck(a["resources"]["available"] and a["resources"]["historical_available"] is False, a["resources"])


def test_empty_proc_is_unavailable():
    raw = _raw(); raw["proc"] = [(0, None, None, None, None, None)]
    a = admin_api._shape_analytics(raw, {"samples": 0, "avg": {}}, {})
    ck(a["processing_seconds"]["available"] is False, f"zero-sample proc → unavailable: {a['processing_seconds']}")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("admin analytics shaper tests OK")
