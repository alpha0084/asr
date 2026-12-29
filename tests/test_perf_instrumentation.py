"""Perf Phase-1 instrumentation: GPU-lock wait/hold telemetry + model load/evict counters. Lightweight,
bounded, telemetry-safe (no transcript/text content). Accessors feed the Admin V2 dashboard (field names
coordinated in the perf plan / ledger)."""
import os
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")
from backend.infrastructure import gpu_scheduler as gs  # noqa: E402


def ck(c, m):
    if not c:
        raise AssertionError(m)


def test_lock_stats_records_wait_and_hold():
    gs.reset_lock_stats()
    with mock.patch.object(gs, "free_vram_mb", return_value=100000):
        with gs.gpu_slot(est_vram_mb=100, label="indic_core:gen16"):
            pass
        with gs.gpu_slot(est_vram_mb=100, label="indic_core:gen32"):
            pass
    st = gs.lock_stats()
    ck("indic_core:gen" in st, f"per-batch labels collapse to one bounded key: {list(st)}")
    s = st["indic_core:gen"]
    ck(s["n"] == 2 and s["admitted"] == 2, f"both admissions counted: {s}")
    ck(s["hold_ms_total"] >= 0 and s["wait_ms_total"] >= 0, "wait+hold recorded (ms)")
    ck("text" not in str(st).lower() and "transcript" not in str(st).lower(), "telemetry carries no content")


def test_lock_stats_bounded():
    gs.reset_lock_stats()
    # flood distinct labels; the dict must not grow past the cap
    for i in range(gs._LOCK_STATS_CAP + 50):
        gs._record_lock(f"lbl{i}", 1.0, 1.0, admitted=True)
    ck(len(gs.lock_stats()) <= gs._LOCK_STATS_CAP, "lock-stats dict is bounded")


def test_model_load_evict_counters():
    from backend.infrastructure import model_manager as mm
    mm.reset_load_stats()
    fake = object()
    with mock.patch.object(mm.registry, "get", return_value=fake):
        mm._last_used.clear()
        mm.get_asr("whisper_large_v3")          # cold load → loads=1
        mm.get_asr("whisper_large_v3")          # cache hit → no new load
    s = mm.load_stats()
    ck(s["loads"] == 1, f"only the cold load is counted: {s}")
    ck("whisper_large_v3" in s["resident"], "resident set reported")
    ck("load_seconds" in s and s["load_seconds"] >= 0, "load time tracked")
    mm._last_used.clear(); mm.reset_load_stats()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("perf instrumentation tests OK")
