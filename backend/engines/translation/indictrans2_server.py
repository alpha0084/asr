"""IndicTrans2 translation SERVICE (the tf-4.x sidecar) — the server side of indictrans2.py's client.

Runs ONLY inside the isolated indictrans2 container (transformers 4.46.3), never in the V2 engine image
(transformers 5.x breaks IndicTrans2's trust_remote_code). Exposes the internal contract the client calls:

    POST /translate  {"tgt_lang":"eng_Latn","items":[{"i":0,"text":"…","src_lang":"mal_Mlym"}]}
                 ->  {"items":[{"i":0,"text":"English"}]}
    GET  /health     -> {"status":"ok","ready":<true only AFTER load + warm-up>}

Tested inference behaviour (Box benchmark on Arm E — reproduce exactly): fp16, 5 beams, batch size 8,
max generation length 256, split at sentence boundaries then ≤40 words, recursively split any piece over
256 tokens, preserve request ids + ordering, SERIALIZE GPU inference, OFFLINE load of the pinned snapshot
ai4bharat/indictrans2-indic-en-1B @ ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a. No downloads (cached on Box).

NOTE (reconcile before deploy): written to the documented spec + the repo client contract because Box's
reference files (bench_e7dd819/sidecar.py, playground adapters/indictrans2.py) are not on this machine.
Diff this against those sanitized sources before the production run — see V2_INDICTRANS2_SERVICE.md.

Heavy deps (torch/transformers/IndicTransToolkit/fastapi) are imported LAZILY so the pure text-splitting
helpers below are unit-testable on a plain CPU box without them.
"""
from __future__ import annotations

import os
import re
import threading

MODEL_ID = os.getenv("INDICTRANS2_MODEL", "ai4bharat/indictrans2-indic-en-1B")
REVISION = os.getenv("INDICTRANS2_REVISION", "ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a")
BATCH_SIZE = int(os.getenv("INDICTRANS2_BATCH", "8"))
NUM_BEAMS = int(os.getenv("INDICTRANS2_BEAMS", "5"))
MAX_GEN_LEN = int(os.getenv("INDICTRANS2_MAX_GEN", "256"))
MAX_WORDS = int(os.getenv("INDICTRANS2_MAX_WORDS", "40"))
MAX_TOKENS = int(os.getenv("INDICTRANS2_MAX_TOKENS", "256"))

_SENT_BOUNDARY = re.compile(r"(?<=[.?!।॥])\s+")   # includes the Indic danda/double-danda


# ---------------- pure splitting (no torch) — unit-testable ----------------
def _split_sentences(text: str) -> list[str]:
    parts = _SENT_BOUNDARY.split((text or "").strip())
    return [p for p in (s.strip() for s in parts) if p]


def _cap_words(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence] if sentence else []
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def _cap_tokens(piece: str, count_tokens, max_tokens: int) -> list[str]:
    """Recursively halve a piece (by words) until each part is within the model's token limit."""
    if not piece:
        return []
    if count_tokens(piece) <= max_tokens:
        return [piece]
    words = piece.split()
    if len(words) <= 1:
        return [piece]                      # a single over-long token — cannot split further
    mid = len(words) // 2
    left, right = " ".join(words[:mid]), " ".join(words[mid:])
    return _cap_tokens(left, count_tokens, max_tokens) + _cap_tokens(right, count_tokens, max_tokens)


def pieces_for(text: str, count_tokens, *, max_words: int = MAX_WORDS, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Split one item into translatable pieces: sentences → ≤max_words → recursively ≤max_tokens.
    Always returns at least one piece so an item is never dropped."""
    out: list[str] = []
    for sent in (_split_sentences(text) or ([text.strip()] if text and text.strip() else [])):
        for w in _cap_words(sent, max_words):
            out.extend(_cap_tokens(w, count_tokens, max_tokens))
    return out or ([text.strip()] if text and text.strip() else [])


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# ---------------- the model-backed translator (lazy heavy imports) ----------------
class Translator:
    def __init__(self):
        self._model = None
        self._tok = None
        self._ip = None
        self._gpu_lock = threading.Lock()   # SERIALIZE GPU inference (one generate at a time)
        self.ready = False

    def load(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")      # OFFLINE — the snapshot is cached, never download
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from IndicTransToolkit.processor import IndicProcessor
        self._tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_ID, revision=REVISION, trust_remote_code=True, torch_dtype=torch.float16)
        self._model = model.to("cuda").half().eval()
        self._ip = IndicProcessor(inference=True)
        self._warmup()
        self.ready = True                                 # readiness flips ONLY after a successful warm-up

    def _warmup(self) -> None:
        self._translate_pieces(["നമസ്കാരം"], "mal_Mlym", "eng_Latn")

    def _count_tokens(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False)["input_ids"])

    def _translate_pieces(self, pieces: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        """Translate a flat list of pre-split pieces, batched + GPU-serialized. Returns one English string
        per input piece, in order."""
        import torch
        results: list[str] = []
        for batch in _chunks(pieces, BATCH_SIZE):
            enc = self._ip.preprocess_batch(batch, src_lang=src_lang, tgt_lang=tgt_lang)
            inputs = self._tok(enc, truncation=True, padding="longest", return_tensors="pt",
                               max_length=MAX_TOKENS).to("cuda")
            with self._gpu_lock, torch.no_grad():         # serialize + no grad
                gen = self._model.generate(**inputs, num_beams=NUM_BEAMS, max_length=MAX_GEN_LEN,
                                           num_return_sequences=1)
            decoded = self._tok.batch_decode(gen, skip_special_tokens=True)
            results.extend(self._ip.postprocess_batch(decoded, lang=tgt_lang))
        return results

    def translate_items(self, items: list[dict], tgt_lang: str) -> list[dict]:
        """items: [{i, text, src_lang}] → [{i, text}] index-aligned, ordering preserved. Each item is split
        into pieces, all pieces are translated (batched across items), then re-joined per item."""
        flat: list[str] = []
        spans: list[tuple] = []                           # (i, src_lang, start, count)
        for it in items:
            src = (it.get("src_lang") or "").strip()
            text = it.get("text") or ""
            ps = pieces_for(text, self._count_tokens) if (src and text.strip()) else []
            spans.append((it.get("i"), src, len(flat), len(ps)))
            flat.extend(ps)
        # group pieces by src_lang (IndicProcessor needs a single src per batch), keep positions.
        translated = [""] * len(flat)
        by_src: dict[str, list[int]] = {}
        for idx, (i, src, start, count) in enumerate(spans):
            for p in range(start, start + count):
                by_src.setdefault(src, []).append(p)
        for src, positions in by_src.items():
            outs = self._translate_pieces([flat[p] for p in positions], src, tgt_lang)
            for p, o in zip(positions, outs):
                translated[p] = o
        result = []
        for (i, src, start, count) in spans:
            joined = " ".join(x for x in translated[start:start + count] if x).strip()
            result.append({"i": i, "text": joined})
        return result


# ---------------- FastAPI app (lazy) ----------------
def create_app():
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="IndicTrans2 service", docs_url=None, redoc_url=None)
    tr = Translator()

    class Item(BaseModel):
        i: int
        text: str = ""
        src_lang: str = ""

    class Req(BaseModel):
        tgt_lang: str = "eng_Latn"
        items: list[Item] = []

    @app.on_event("startup")
    def _startup():
        tr.load()                                         # blocks until the model is loaded + warmed up

    @app.get("/health")
    def health():
        # ready is True ONLY after load()+warmup; the orchestrator gates Arm E on this.
        return {"status": "ok" if tr.ready else "loading", "ready": tr.ready, "model": MODEL_ID}

    @app.post("/translate")
    def translate(req: Req):
        items = [{"i": it.i, "text": it.text, "src_lang": it.src_lang} for it in req.items]
        return {"items": tr.translate_items(items, req.tgt_lang or "eng_Latn")}

    return app


# `uvicorn backend.engines.translation.indictrans2_server:app` — build the app at import for the server CMD.
try:                                       # keep the module importable on a plain CPU box (no fastapi)
    app = create_app()
except Exception:                          # pragma: no cover - only when fastapi is absent (unit tests)
    app = None
