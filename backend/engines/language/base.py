"""Language-ID contract (V2 spec §13).

LID is independent of the ASR model so we can decide routing BEFORE transcription and
so unsupported languages (e.g. Arabic) aren't forced into an Indic model's label space.
Three granularities build on one detector: recording-level profile, per-speaker profile,
per-segment code. Honest `unknown` is a first-class result; short/low-confidence windows
defer to context rather than forcing an unreliable standalone guess.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

UNKNOWN = "unknown"


@dataclass
class LanguageScore:
    code: str                 # internal code (ml/hi/ta/te/en/ar/...) or "unknown"
    score: float              # classifier probability 0..1


@dataclass
class LanguageResult:
    code: str                           # top internal code, or "unknown"
    scores: list[LanguageScore] = field(default_factory=list)   # ranked
    source: str = "lid"                 # "lid" | "context" | "unknown"


@dataclass
class LanguageProfile:
    primary: str
    detected: list[str] = field(default_factory=list)
    is_multilingual: bool = False
    speaker_languages: dict[str, list[str]] = field(default_factory=dict)


class BaseLanguageDetector(ABC):
    name: str = "base"

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def detect(self, audio) -> LanguageResult:
        """`audio` = 16 kHz mono float32. Returns the top language + ranked scores.
        Must return code=UNKNOWN (not a forced guess) when below confidence or when the
        language is outside the supported set."""
