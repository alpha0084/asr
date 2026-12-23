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
_lock = threading.RLock()
_last_used: dict[str, float] = {}


def get_asr(name: str):
    """Return a loaded ASR engine, evicting the LRU engine first if we're at the resident
    cap. Returns None if the engine is unavailable (load failed / unregistered)."""
    # registry has no public "list loaded"; residency is tracked here via _last_used.
    with _lock:
        if name not in _last_used and len(_last_used) >= MAX_RESIDENT:
            lru = min(_last_used, key=_last_used.get)
            if lru != name:
                log.info("model_manager: evicting LRU engine %s to make room for %s", lru, name)
                registry.evict(lru)
                _last_used.pop(lru, None)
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
