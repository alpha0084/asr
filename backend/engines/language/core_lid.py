"""Indic-Transcribe Core's OWN language detector (playground's detector), as a selectable alternative to
SpeechBrain. The playground marked Indian-accented English chunks that SpeechBrain missed on phone audio
(PLAYGROUND_VS_V2_RCA). Reuses the ALREADY-LOADED Core model (no extra model, shared inference work) and
restricts predictions to the playground's candidate list. Honest `unknown` when out-of-candidate or when
Core gives no usable answer — and NO fabricated confidence (Core's identify exposes a code, not a score).

Default stays SpeechBrain; select this with V2_LID_BACKEND=core (or candidate B/D/E). SpeechBrain remains
the comparison option. NOTE: Core's published detection is weak for Hindi/Urdu — must be validated on real
Hindi/Telugu audio before any default change.
"""
from __future__ import annotations

from .base import UNKNOWN, BaseLanguageDetector, LanguageResult

# The playground limited Core's detector to these; the list removes close-neighbour misfires.
_CANDIDATES = {"ml", "hi", "ta", "te", "kn", "en", "mr", "bn", "gu", "pa"}
_MIN_SAMPLE = int(0.5 * 16000)


class CoreLID(BaseLanguageDetector):
    name = "indic_core_identify"

    def __init__(self):
        self._eng = None

    def load(self) -> None:
        # share the resident Core engine — do NOT load a second model.
        from ...infrastructure import model_manager
        self._eng = model_manager.get_asr("indic_core")

    def detect(self, audio) -> LanguageResult:
        if audio is None or len(audio) < _MIN_SAMPLE:
            return LanguageResult(code=UNKNOWN, source="unknown")   # too short to be a reliable sample
        eng = self._eng
        idfn = getattr(eng, "_identify_long", None)
        asr = getattr(eng, "_asr", None)
        if not callable(idfn) or asr is None:
            return LanguageResult(code=UNKNOWN, source="unknown")   # Core not ready → defer to context
        try:
            import numpy as np
            import torch
            code = idfn(asr, torch.as_tensor(np.asarray(audio)).float())
        except Exception:
            return LanguageResult(code=UNKNOWN, source="core")      # detection failed → uncertain, no guess
        code = (code or "").strip().lower() if isinstance(code, str) else UNKNOWN
        if code not in _CANDIDATES:
            # out-of-candidate (incl. an unsupported language) → explicit UNKNOWN; caller uses context.
            return LanguageResult(code=UNKNOWN, source="core")
        # genuine per-call confidence is NOT exposed by Core's identify → we do NOT fabricate one.
        return LanguageResult(code=code, source="core")
