"""SpeechBrain VoxLingua107 ECAPA spoken-LID adapter (ungated, Apache-2.0).

Covers ml/hi/ta/te/en/ar among 107 languages. transformers is only an install-time
concern for speechbrain 1.1.0 (`<5.0`); the ECAPA model does not import transformers at
runtime — in the isolated V2 container we pin a speechbrain build that allows the needed
transformers, or run LID in its own sub-env. Utterance-level only (no timestamps).

Telephony/8 kHz accuracy is UNVERIFIED and must be evaluated on real calls before this
drives production routing (the model is reported ~6.7% error on clean VoxLingua107 dev).
"""
from __future__ import annotations

import os
import re
import tempfile

from .base import UNKNOWN, BaseLanguageDetector, LanguageResult, LanguageScore

# VoxLingua107 emits labels like "ml: Malayalam"; map the ISO-ish prefix to our codes.
# Only the business-relevant subset is listed; others pass through as their 2-letter code.
_LABEL_RE = re.compile(r"^([a-z]{2,3})\b")
_MIN_CONF = float(os.getenv("LID_MIN_CONFIDENCE", "0.6"))


class SpeechBrainLID(BaseLanguageDetector):
    name = "speechbrain_voxlingua107"

    def __init__(self):
        self._clf = None

    def load(self) -> None:
        from speechbrain.inference.classifiers import EncoderClassifier
        savedir = os.getenv("LID_CACHE_DIR", os.path.join(tempfile.gettempdir(), "sb_lid"))
        self._clf = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa", savedir=savedir)

    def detect(self, audio) -> LanguageResult:
        import torch
        # Too-short audio makes ECAPA's pooling crash — a sub-0.5s sliver isn't a reliable
        # language sample anyway, so return UNKNOWN and let the caller use context.
        if audio is None or len(audio) < int(0.5 * 16000):
            return LanguageResult(code=UNKNOWN, source="unknown")
        sig = torch.as_tensor(audio).float().unsqueeze(0)       # (1, N)
        out_prob, score, index, text_lab = self._clf.classify_batch(sig)
        label = text_lab[0] if isinstance(text_lab, (list, tuple)) else str(text_lab)
        conf = float(score.exp()[0]) if hasattr(score, "exp") else float(score[0])
        m = _LABEL_RE.match(label.strip().lower())
        code = m.group(1) if m else UNKNOWN
        if conf < _MIN_CONF:
            # below threshold -> don't force a guess; caller resolves via context
            return LanguageResult(code=UNKNOWN, scores=[LanguageScore(code, round(conf, 3))], source="lid")
        return LanguageResult(code=code, scores=[LanguageScore(code, round(conf, 3))], source="lid")
