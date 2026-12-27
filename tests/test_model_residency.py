"""P0.9: Indic Core is pinned resident — never LRU-evicted; eviction only touches unpinned engines."""
import sys
import time
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.infrastructure import model_manager as mm  # noqa: E402


def ck(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _reset():
    mm._last_used.clear()


def test_core_is_pinned_and_never_evicted():
    _reset()
    evicted = []
    with mock.patch.object(mm, "PINNED", {"indic_core"}), \
         mock.patch.object(mm, "MAX_RESIDENT", 2), \
         mock.patch.object(mm.registry, "get", side_effect=lambda n: object()), \
         mock.patch.object(mm.registry, "evict", side_effect=lambda n: evicted.append(n)):
        mm.get_asr("indic_core")                      # resident: {core}
        time.sleep(0.001)
        mm.get_asr("whisper_large_v3")                # resident: {core, large_v3} (cap 2)
        time.sleep(0.001)
        mm.get_asr("whisper_turbo")                   # cap reached → evict LRU UNPINNED (large_v3), NOT core
        ck("indic_core" not in evicted, f"Indic Core must never be evicted: {evicted}")
        ck(evicted == ["whisper_large_v3"], f"evicts the LRU unpinned engine: {evicted}")
        ck("indic_core" in mm.resident(), "Core stays resident")


def test_core_reload_does_not_recur_under_mixed_load():
    _reset()
    evicted = []
    with mock.patch.object(mm, "PINNED", {"indic_core"}), \
         mock.patch.object(mm, "MAX_RESIDENT", 2), \
         mock.patch.object(mm.registry, "get", side_effect=lambda n: object()), \
         mock.patch.object(mm.registry, "evict", side_effect=lambda n: evicted.append(n)):
        seq = ["indic_core", "whisper_large_v3", "indic_core", "whisper_turbo",
               "indic_core", "whisper_large_v3", "indic_core"]
        for n in seq:
            mm.get_asr(n)
            time.sleep(0.001)
        ck("indic_core" not in evicted, f"Core never evicted across a mixed workload: {evicted}")
        # only unpinned engines churn
        ck(set(evicted) <= {"whisper_large_v3", "whisper_turbo"}, f"only unpinned churn: {evicted}")


def test_unpinned_only_still_lru_evicts():
    _reset()
    evicted = []
    with mock.patch.object(mm, "PINNED", set()), \
         mock.patch.object(mm, "MAX_RESIDENT", 2), \
         mock.patch.object(mm.registry, "get", side_effect=lambda n: object()), \
         mock.patch.object(mm.registry, "evict", side_effect=lambda n: evicted.append(n)):
        mm.get_asr("a"); time.sleep(0.001)
        mm.get_asr("b"); time.sleep(0.001)
        mm.get_asr("c")
        ck(evicted == ["a"], f"no pins → ordinary LRU eviction preserved: {evicted}")


if __name__ == "__main__":
    test_core_is_pinned_and_never_evicted()
    test_core_reload_does_not_recur_under_mixed_load()
    test_unpinned_only_still_lru_evicts()
    print("model residency tests OK")
