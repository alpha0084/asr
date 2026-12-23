"""Translation engine contract (V2 spec §21-22)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class TranslationItem:
    i: int                  # stable index back to the source turn/segment
    text: str
    src_lang: str           # internal code of THIS item
    speaker: str | None = None


@dataclass
class TranslationOut:
    i: int
    text: str               # English translation ("" if it failed — see warnings)
    engine: str
    warnings: list[str] = field(default_factory=list)


class BaseTranslator(ABC):
    name: str = "base"
    kind: str = "text"      # "text" (native text -> English) | "speech" (audio -> English)

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        """Return one TranslationOut per input item, index-aligned. Must NOT drop or
        reorder items silently — a missing/empty result carries a warning, never a fake."""
