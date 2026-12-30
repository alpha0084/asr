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

# internal code -> FLORES-200 (verified format; hin_Deva/eng_Latn confirmed on card). ne/sa added (M6):
# the model supports Nepali and Sanskrit, so they must not be silently dropped from routing.
FLORES = {"ml": "mal_Mlym", "hi": "hin_Deva", "ta": "tam_Taml", "te": "tel_Telu",
          "kn": "kan_Knda", "bn": "ben_Beng", "mr": "mar_Deva", "gu": "guj_Gujr",
          "pa": "pan_Guru", "or": "ory_Orya", "as": "asm_Beng", "ur": "urd_Arab",
          "ne": "npi_Deva", "sa": "san_Deva", "en": "eng_Latn"}


class IndicTrans2Translator(BaseTranslator):
    name = "indictrans2"
    kind = "text"

    def __init__(self):
        self._endpoint = os.getenv("INDICTRANS2_SIDECAR_URL", "").strip()
        # GPU-timeout safety: the client timeout must EXCEED the sidecar's own per-request deadline
        # (INDICTRANS2_REQUEST_DEADLINE_S, default 1800s) + margin, so a client timeout reflects a genuinely
        # STUCK server (→ transient retry) rather than firing mid-way through legitimate long inference and
        # abandoning work the sidecar is still doing. The sidecar's deadline bounds its GPU occupancy either way.
        self._timeout = float(os.getenv("INDICTRANS2_SIDECAR_TIMEOUT", "1860"))

    def load(self) -> None:
        # The sidecar (tf 4.38.2) owns the model; this client only needs its URL.
        if not self._endpoint:
            raise RuntimeError("indictrans2: INDICTRANS2_SIDECAR_URL not set "
                               "(IndicTrans2 must run in an isolated tf-4.x sidecar)")

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        """Index-aligned thin client. POSTs {items:[{i,text,src_lang=FLORES}], tgt} to the sidecar,
        which runs IndicProcessor.preprocess_batch -> generate -> postprocess_batch (tf 4.x, local
        weights — no download here). Never drops/reorders: a missing/empty result carries a warning,
        never a fabricated translation. The sidecar owns the model so this stays interchangeable with
        OllamaTranslator; selected via config translator=indictrans2 (candidate E)."""
        import json
        import urllib.error
        import urllib.request
        if not items:
            return []
        self.load()                                       # explicit error if the sidecar URL is unset
        tgt = FLORES.get((tgt_lang or "en").strip().lower(), "eng_Latn")
        payload = {"tgt_lang": tgt, "items": [
            {"i": it.i, "text": it.text, "src_lang": FLORES.get((it.src_lang or "").strip().lower(), "")}
            for it in items]}
        try:
            req = urllib.request.Request(
                self._endpoint.rstrip("/") + "/translate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=self._timeout) as r:
                body = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            # whole-call failure → every item unresolved+transient (retry-worthy), native stays intact upstream
            return [TranslationOut(i=it.i, text="", engine=self.name,
                                   warnings=[f"translation_unresolved:transient:{type(e).__name__}"])
                    for it in items]
        except Exception as e:
            return [TranslationOut(i=it.i, text="", engine=self.name,
                                   warnings=[f"translation_unresolved:{type(e).__name__}"]) for it in items]
        from .quality import translation_quality
        by_i = {o.get("i"): (o.get("text") or "") for o in body.get("items", []) if isinstance(o, dict)}
        out = []
        for it in items:
            txt = by_i.get(it.i, "")
            if not txt.strip():
                out.append(TranslationOut(i=it.i, text="", engine=self.name,
                                          warnings=["translation_unresolved"]))   # honest gap, no fake
                continue
            # M6: run the SAME quality gate Qwen uses. A quality reject is deterministic (re-requesting the
            # identical sidecar wouldn't change it), so we mark it unresolved rather than fabricate/accept —
            # native text + completeness are handled identically for both engines upstream.
            ok, reason = translation_quality(it.text, txt)
            if ok:
                out.append(TranslationOut(i=it.i, text=txt, engine=self.name))
            else:
                out.append(TranslationOut(i=it.i, text="", engine=self.name,
                                          warnings=[f"translation_unresolved:quality:{reason}"]))
        return out
