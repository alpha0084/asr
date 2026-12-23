"""IndicTrans2 (ai4bharat/indictrans2-indic-en-1B) text translator — ISOLATED sidecar.

CONFIRMED incompatible with transformers 5.x (needs 4.x; 4.38.2 documented-working),
so it CANNOT run in the same process as Indic-Transcribe Core (transformers 5). In V2 it
runs in its own tf-4.x environment/container and is reached over a thin local RPC; this
module is the client-side adapter. Requires IndicTransToolkit's IndicProcessor and
explicit FLORES-200 src/tgt codes (no LID). Gated (MIT license, HF acceptance + token).

Known translation-quality caveats to validate in the Phase-5 benchmark: mangles the
honorific "sir" -> "ZAR"/"czar" and can corrupt numbers. Not wired until Phase 5 and
until the sidecar endpoint is provisioned.
"""
from __future__ import annotations

import os

from .base import BaseTranslator, TranslationItem, TranslationOut

# internal code -> FLORES-200 (verified format; hin_Deva/eng_Latn confirmed on card)
FLORES = {"ml": "mal_Mlym", "hi": "hin_Deva", "ta": "tam_Taml", "te": "tel_Telu",
          "kn": "kan_Knda", "bn": "ben_Beng", "mr": "mar_Deva", "gu": "guj_Gujr",
          "pa": "pan_Guru", "or": "ory_Orya", "as": "asm_Beng", "ur": "urd_Arab",
          "en": "eng_Latn"}


class IndicTrans2Translator(BaseTranslator):
    name = "indictrans2"
    kind = "text"

    def __init__(self):
        self._endpoint = os.getenv("INDICTRANS2_SIDECAR_URL", "").strip()

    def load(self) -> None:
        # The sidecar (tf 4.38.2) owns the model; this client only needs its URL.
        if not self._endpoint:
            raise RuntimeError("indictrans2: INDICTRANS2_SIDECAR_URL not set "
                               "(IndicTrans2 must run in an isolated tf-4.x sidecar)")

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        # Phase-5 wiring: POST {items:[{i,text,src_lang}], tgt} to the sidecar, which runs
        # IndicProcessor.preprocess_batch -> generate -> postprocess_batch and returns
        # index-aligned translations. Stubbed until the sidecar is provisioned.
        raise NotImplementedError("indictrans2 sidecar client is wired in Phase 5")
