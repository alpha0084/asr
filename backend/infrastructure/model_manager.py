"""Model lifecycle / residency (V2 spec §27).

Thin coordinator over the ASR registry that keeps a bounded set of engines resident and
evicts the least-recently-used when loading another would exceed the VRAM budget. Avoids
reloading a model per call AND avoids loading every model at once. Thread-safe. The actual
load/unload lives in the engines (registry); this decides WHAT stays resident.

Budget is advisory (we can't perfectly predict an engine's footprint); combined with the
gpu_scheduler's free-VRAM gate it keeps V2 from starving production.
"""
from __future__ import annotations

import logging
import os
import threading
import time

from ..engines.asr import registry

log = logging.getLogger(__name__)

MAX_RESIDENT = int(os.getenv("V2_MAX_RESIDENT_ENGINES", "2"))   # how many ASR engines stay loaded
# PINNED engines are NEVER evicted — Indic Core is the primary Malayalam workload, so with 3 ASR
# engines competing for 2 slots it was being LRU-evicted and reloaded repeatedly (Box: 5x in 43 min).
# Pinning keeps it resident; eviction only considers UNPINNED engines. Capacity is NOT increased
# (VRAM budget unchanged); the gpu_scheduler free-VRAM gate still guards actual admission. Configurable.
PINNED = {s.strip() for s in os.getenv("V2_PINNED_ENGINES", "indic_core").split(",") if s.strip()}
_lock = threading.RLock()
_last_used: dict[str, float] = {}


def get_asr(name: str):
    """Return a loaded ASR engine, evicting the LRU UNPINNED engine first if we're at the resident
    cap. A pinned engine (Indic Core) is never evicted → no reload thrash. Returns None if the engine
    is unavailable (load failed / unregistered)."""
    with _lock:
        if name not in _last_used and len(_last_used) >= MAX_RESIDENT:
            # candidates = resident engines that are evictable (not pinned, not the one we're loading)
            candidates = {n: t for n, t in _last_used.items() if n not in PINNED and n != name}
            if candidates:
                lru = min(candidates, key=candidates.get)
                log.info("model_manager: evicting LRU unpinned engine %s to make room for %s", lru, name)
                registry.evict(lru)
                _last_used.pop(lru, None)
            else:
                # everything resident is pinned → keep them; load above the soft cap rather than evict
                # a pinned primary engine (VRAM still gated by the scheduler).
                log.info("model_manager: resident cap reached but all resident engines are pinned; "
                         "loading %s above the soft cap (pinned=%s)", name, sorted(PINNED))
        eng = registry.get(name)
        if eng is not None:
            _last_used[name] = time.time()
        return eng


def touch(name: str) -> None:
    with _lock:
        if name in _last_used:
            _last_used[name] = time.time()


def unload_all() -> None:
    with _lock:
        for n in list(_last_used):
            registry.evict(n)
        _last_used.clear()


def resident() -> list[str]:
    with _lock:
        return sorted(_last_used)
