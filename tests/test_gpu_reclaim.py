"""P0.14 Priority 2: GPU admission reclaims idle V2 engines before giving up, and refuses PROMPTLY
(no 120s stall) when it holds the only slot and no idle memory can be freed."""
import os
import sys
import time
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "ollama-v2:11434")


def _stub(name, **attrs):
    if name not in sys.modules:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m


_stub("dotenv", load_dotenv=lambda *a, **k: None)

from backend.infrastructure import gpu_scheduler as gs  # noqa: E402


def test_reclaim_frees_memory_then_admits():
    # free starts below need; after reclaim evicts an idle engine, free rises above need → admit.
    state = {"free": 3450}          # ~Box's scenario: 3450 MB free, Whisper needs 2500 + 2000 reserve
    def fake_free():
        return state["free"]
    def reclaim(label):
        state["free"] += 3000       # evicting idle Whisper frees ~3 GB
        return 3000.0
    gs.register_reclaimer(reclaim)
    try:
        with mock.patch.object(gs, "free_vram_mb", fake_free):
            t0 = time.monotonic()
            with gs.gpu_slot(est_vram_mb=2500, label="asr:whisper_turbo"):
                pass
            assert time.monotonic() - t0 < 5, "admitted quickly after reclaim, not after a long wait"
    finally:
        gs.register_reclaimer(None)


def test_prompt_refusal_when_reclaim_frees_nothing():
    # free stuck below need, reclaim frees nothing (memory held by pinned Core / external V1) → refuse
    # PROMPTLY (well under the 120s deadline) rather than block the worker.
    def fake_free():
        return 3450
    def reclaim(label):
        return 0.0                  # nothing idle to evict
    gs.register_reclaimer(reclaim)
    try:
        with mock.patch.object(gs, "free_vram_mb", fake_free):
            t0 = time.monotonic()
            raised = False
            try:
                with gs.gpu_slot(est_vram_mb=2500, label="asr:whisper_turbo"):
                    pass
            except gs.GpuAdmissionError:
                raised = True
            dt = time.monotonic() - t0
            assert raised, "must refuse when VRAM can't be recovered"
            assert dt < 5, f"must refuse PROMPTLY (no 120s stall), took {dt:.1f}s"
    finally:
        gs.register_reclaimer(None)


def test_prompt_refusal_on_partial_reclaim():
    # Box 0a0ec7d review #1: reclaim frees SOME memory but not enough → must still refuse PROMPTLY, not
    # fall through to the 120s deadline (the earlier code only short-circuited when freed == 0).
    state = {"free": 3450}
    def fake_free():
        return state["free"]
    def reclaim(label):
        state["free"] += 500          # frees a little, still < 2500 + 2000 reserve
        return 500.0
    gs.register_reclaimer(reclaim)
    try:
        with mock.patch.object(gs, "free_vram_mb", fake_free):
            t0 = time.monotonic()
            raised = False
            try:
                with gs.gpu_slot(est_vram_mb=2500, label="asr:whisper_turbo"):
                    pass
            except gs.GpuAdmissionError as e:
                raised = True
                assert "still short" in str(e), e
            dt = time.monotonic() - t0
            assert raised, "partial-but-insufficient reclaim must refuse"
            assert dt < 5, f"partial reclaim must refuse PROMPTLY, took {dt:.1f}s"
    finally:
        gs.register_reclaimer(None)


def test_reclaim_called_once_with_label():
    seen = []
    def fake_free():
        return 100              # always short
    def reclaim(label):
        seen.append(label)
        return 0.0
    gs.register_reclaimer(reclaim)
    try:
        with mock.patch.object(gs, "free_vram_mb", fake_free):
            try:
                with gs.gpu_slot(est_vram_mb=2500, label="asr:whisper_turbo"):
                    pass
            except gs.GpuAdmissionError:
                pass
    finally:
        gs.register_reclaimer(None)
    assert seen == ["asr:whisper_turbo"], f"reclaim invoked exactly once with the slot label: {seen}"


if __name__ == "__main__":
    test_reclaim_frees_memory_then_admits()
    test_prompt_refusal_when_reclaim_frees_nothing()
    test_reclaim_called_once_with_label()
    print("gpu reclaim tests OK")
