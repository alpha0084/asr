"""Common ASR adapter contract (V2 spec §15).

Every ASR engine (Whisper, Indic-Transcribe Core/Flex, future adapters) implements
BaseASREngine and returns an ASRResult. Fields a given model can't provide are left
null/empty rather than faked — no invented timestamps, languages, or confidences.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TranscribeOptions:
    """Per-call ASR request. `language` is the routed/LID-decided language hint; None
    lets an engine that supports LID auto-detect. `task` is transcribe or translate
    (only engines whose capabilities.supports_translation=True honor translate)."""
    language: str | None = None          # internal code: ml/hi/ta/te/en/ar/... or None
    task: str = "transcribe"             # "transcribe" | "translate"
    beam_size: int = 5
    word_timestamps: bool = True
    mode: str | None = None              # Indic Flex: native|mixed|romanized
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ASRSegment:
    start: float
    end: float
    text: str
    words: list[dict] | None = None      # [{start,end,word}] when word timestamps exist


@dataclass
class ASRResult:
    native_text: str
    language: str | None = None          # detected (or echoed) internal code
    language_scores: dict[str, float] | None = None
    segments: list[ASRSegment] | None = None
    timestamp_source: str | None = None  # "word" | "segment" | "audio_chunk" | None
    model_name: str = ""
    model_revision: str | None = None
    inference_seconds: float | None = None
    quality: dict[str, Any] = field(default_factory=dict)   # model-specific signals
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class EngineCapabilities:
    """Static declaration of what an engine can do — drives the router and the
    quality validator. Honest nulls where a capability is absent."""
    name: str
    languages: set[str]                  # internal codes this engine handles well; empty = any
    supports_translation: bool = False   # can emit English directly from speech
    supports_timestamps: bool = False
    timestamp_granularity: str | None = None   # "word" | "segment" | None
    does_lid: bool = False               # has its own language identification
    max_audio_seconds: float | None = None     # documented single-pass ceiling
    single_speaker_only: bool = False    # needs speaker-pure chunks
    gated: bool = False                  # HF license acceptance required
    transformers_constraint: str | None = None  # e.g. "none" | ">=5" | "==4.38.2"


class BaseASREngine(ABC):
    """Lifecycle: load() once (lazy, via the registry), transcribe() many times,
    unload() to free VRAM. Implementations must be safe to call transcribe() only
    after a successful load()."""

    name: str = "base"

    def __init__(self) -> None:
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Acquire weights/sessions. Raise on unrecoverable failure (missing token,
        gated access, OOM) — the registry/router treats a load failure as engine
        unavailable and routes to the fallback."""

    @abstractmethod
    def transcribe(self, audio, options: TranscribeOptions) -> ASRResult:
        """`audio` is a 16 kHz mono float32 numpy array (one speaker-aware chunk).
        Must preserve the native transcript; never return translated text in
        native_text."""

    @abstractmethod
    def capabilities(self) -> EngineCapabilities:
        ...

    def unload(self) -> None:
        """Free weights. Default is a no-op flag flip; GPU engines override."""
        self._loaded = False

    # small helper for adapters to time inference consistently
    @staticmethod
    def _timed(fn):
        t0 = time.time()
        out = fn()
        return out, round(time.time() - t0, 3)
