"""Lazy ASR engine registry + minimal lifecycle (V2 spec §27, minimal slice).

Engines are registered by name with a factory; the first get() loads the engine and
caches it (persistent residency). A load failure marks the engine unavailable so the
router can fall through to its fallback instead of crashing the job.

VRAM-aware residency / unloading / GPU scheduling is Phase 6 (infrastructure/
gpu_scheduler.py); this registry only does lazy-load + cache + capability lookup so
the Phase-2 adapters, router, and benchmark harness can run.
"""
from __future__ import annotations

import logging
from typing import Callable

from .base import BaseASREngine, EngineCapabilities

log = logging.getLogger(__name__)

_factories: dict[str, Callable[[], BaseASREngine]] = {}
_instances: dict[str, BaseASREngine] = {}
_failed: dict[str, str] = {}   # name -> last load error (so we don't retry a known-broken engine every call)


def register(name: str, factory: Callable[[], BaseASREngine]) -> None:
    _factories[name] = factory


def available_names() -> list[str]:
    return sorted(_factories)


def is_available(name: str) -> bool:
    """True if the engine is registered and not known-failed. Does not force a load."""
    return name in _factories and name not in _failed


def get(name: str) -> BaseASREngine | None:
    """Return a loaded engine, or None if it is unregistered or its load failed.
    Never raises — unavailability is a routing signal, not a job error."""
    if name in _instances:
        return _instances[name]
    if name in _failed:
        return None
    factory = _factories.get(name)
    if factory is None:
        log.warning("ASR engine %r is not registered", name)
        return None
    from ...infrastructure.gpu_scheduler import GpuAdmissionError
    try:
        eng = factory()
        eng.load()
        _instances[name] = eng
        return eng
    except GpuAdmissionError:
        # TRANSIENT: a temporary GPU-memory shortage must NOT permanently disable the engine. Do not
        # record it in _failed (is_available stays True so the next attempt — once memory frees — can
        # load it without a process restart). Re-raise so the caller can requeue, instead of silently
        # substituting another engine for a required primary.
        log.warning("ASR engine %r load deferred by GPU admission (transient) — not marking failed", name)
        raise
    except Exception as e:
        _failed[name] = f"{type(e).__name__}: {e}"
        log.warning("ASR engine %r failed to load (%s) — marking unavailable", name, _failed[name])
        return None


def capabilities(name: str) -> EngineCapabilities | None:
    """Capabilities WITHOUT forcing a weight load where possible: a registered
    factory builds a lightweight instance just to read its static declaration."""
    if name in _instances:
        return _instances[name].capabilities()
    factory = _factories.get(name)
    if factory is None:
        return None
    try:
        return factory().capabilities()
    except Exception:
        return None


def reset_failed(name: str | None = None) -> None:
    """Clear the known-failed marker (e.g. after fixing a token) so get() retries."""
    if name is None:
        _failed.clear()
    else:
        _failed.pop(name, None)


def evict(name: str) -> None:
    """Unload AND drop the cached instance so the next get() builds+loads fresh. Needed
    for sequential benchmarking: without this, a get() after unload() returns the cached
    but now-unloaded instance (its weights are gone), which silently breaks subsequent
    runs. Pair unload with evict whenever you intend to reload later."""
    eng = _instances.pop(name, None)
    if eng is not None:
        try:
            eng.unload()
        except Exception:
            pass
