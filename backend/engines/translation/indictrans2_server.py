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
MAX_TOKENS = int(os.getenv("INDICTRANS2_MAX_TOKENS", "256"))   # input_ids length ceiling — never truncate
MAX_SPLIT_DEPTH = int(os.getenv("INDICTRANS2_MAX_SPLIT_DEPTH", "6"))
# GPU-timeout safety: bound a SINGLE /translate request's total GPU time so the sidecar cannot keep
# occupying the GPU long after a client gave up (the reference's lock serializes but does NOT cancel on
# client disconnect). Checked between batches; remaining pieces return blank → client sees them unresolved.
REQUEST_DEADLINE_S = float(os.getenv("INDICTRANS2_REQUEST_DEADLINE_S", "1800"))

_SENT_BOUNDARY = re.compile(r"(?<=[.?!।॥])\s+")   # includes the Indic danda/double-danda


class _Oversize(Exception):
    """Internal signal: a batch's tokenised length exceeds MAX_TOKENS → split instead of truncating (S2)."""


class TransientServiceError(Exception):
    """S9: a transient service condition the CLIENT should RETRY (→ HTTP 503), not a per-item content
    failure. Covers infrastructure errors and deadline expiry — never silently returned as blank 200."""


class DeadlineExceeded(TransientServiceError):
    """S9: the request's execution/queue deadline elapsed → 503 (transient). Expired requests never infer."""


# S9: supported IndicTrans2 SOURCE languages (FLORES-200 codes). An item whose src is outside this set is
# UNSUPPORTED → that one item is left blank (HTTP 200), NOT a 500 for the whole request. eng_Latn is the
# target, not an indic-en source. Overridable via env for a model with a different language set.
_SUPPORTED_SRC = set((os.getenv(
    "INDICTRANS2_SRC_LANGS",
    "mal_Mlym,hin_Deva,tam_Taml,tel_Telu,kan_Knda,ben_Beng,mar_Deva,guj_Gujr,pan_Guru,"
    "ory_Orya,asm_Beng,urd_Arab,npi_Deva,san_Deva")).replace(" ", "").split(","))


def _is_infra_error(e: BaseException) -> bool:
    """True for GPU / infrastructure failures (CUDA OOM, device, allocator) — these must propagate as 503
    (transient), never be swallowed into a blank 200. Distinct from content/oversize failures."""
    name = type(e).__name__.lower()
    if "outofmemory" in name or "cudaerror" in name:
        return True
    msg = str(e).lower()
    return any(s in msg for s in ("out of memory", "cuda", "cublas", "cudnn", "device-side assert",
                                  "no kernel image", "illegal memory", "device error"))


# ---------------- pure splitting (no torch) — unit-testable ----------------
def _split_sentences(text: str) -> list[str]:
    parts = _SENT_BOUNDARY.split((text or "").strip())
    return [p for p in (s.strip() for s in parts) if p]


def _cap_words(sentence: str, max_words: int) -> list[str]:
    """Split a long sentence into NEAR-EQUAL word windows (reference reconciliation #3): e.g. 95 words with
    max 40 → three ~32-word windows, not 40+40+15. Keeps windows balanced for even batches."""
    import math
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence] if sentence else []
    n = math.ceil(len(words) / max_words)          # fewest windows that respect the cap
    size = math.ceil(len(words) / n)               # near-equal window size
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def pieces_for(text: str, *, max_words: int = MAX_WORDS) -> list[str]:
    """Split one item into translatable pieces: sentence boundaries → near-equal ≤max_words windows. Token-
    length over-runs are handled at GENERATION time (retry-individual → recursive split, reconciliation #9),
    not here. Always returns at least one piece so an item is never dropped."""
    out: list[str] = []
    for sent in (_split_sentences(text) or ([text.strip()] if text and text.strip() else [])):
        out.extend(_cap_words(sent, max_words))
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
        self._ip_factory = None             # rebuilds a clean IndicProcessor after an exception (S8)
        # S8: ONE reentrant lock serializes the WHOLE request — the shared IndicProcessor keeps internal
        # preprocess/postprocess queue state, so overlapping requests corrupt it and hang. RLock so the
        # per-batch _generate_batch can re-acquire it without self-deadlock.
        self._lock = threading.RLock()
        # G2: lightweight busy/idle tracking on a SEPARATE fast lock (NOT the execution lock) so /status
        # stays responsive during inference. Counts span accept → queued → executing → cleanup.
        self._status_lock = threading.Lock()
        self._queued = 0
        self._executing = 0
        self._accepted = 0
        self.ready = False

    def status(self) -> dict:
        """G2: current busy/idle snapshot. Reads ONLY the fast status lock — never the execution lock — so
        it answers immediately even mid-inference. busy covers queued + executing (incl. CUDA cleanup)."""
        with self._status_lock:
            q, x = self._queued, self._executing
            return {"ready": bool(self.ready), "accepted": self._accepted, "queued": q,
                    "executing": x, "busy": (q + x) > 0}

    def _cuda_cleanup(self) -> None:
        """G1: release the CUDA allocator's UNUSED cache after a request (resident model preserved). Runs
        WITHIN the execution lock, AFTER request tensors/intermediates have gone out of scope. Best-effort —
        we do NOT assume empty_cache frees live tensors or yields a specific reduction."""
        try:
            import gc
            import torch
            gc.collect()                                   # drop lingering Python refs to request tensors
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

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
        self._ip_factory = lambda: IndicProcessor(inference=True)
        self._ip = self._ip_factory()
        self._warmup()
        self.ready = True                                 # readiness flips ONLY after a successful warm-up

    def _warmup(self) -> None:
        self._translate_pieces(["നമസ്കാരം"], "mal_Mlym", "eng_Latn")   # Malayalam warm-up (reconciliation #14)

    def _encode(self, texts: list[str], src_lang: str, tgt_lang: str, *, tensors: bool):
        """IndicProcessor.preprocess_batch → tokenize (padding='longest', truncation=FALSE, attention masks).
        tensors=False keeps plain input_ids lists so the actual sequence length can be inspected WITHOUT
        building CUDA tensors (S2). NEVER truncates — oversize is handled by splitting, not clipping."""
        enc = self._ip.preprocess_batch(texts, src_lang=src_lang, tgt_lang=tgt_lang)
        return self._tok(enc, truncation=False, padding="longest", return_attention_mask=True,
                         return_tensors=("pt" if tensors else None))

    def _token_len(self, texts: list[str], src_lang: str, tgt_lang: str) -> int:
        """Actual tokenised input_ids length (max over the batch) via the real preprocess+tokenizer path."""
        ids = self._encode(texts, src_lang, tgt_lang, tensors=False)["input_ids"]
        return max((len(x) for x in ids), default=0)

    def _generate_batch(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        """ONE batch through the model, GPU-serialized. Reference generation config: fp16 generate under
        torch.inference_mode (use_cache=True, min_length=0, max_length=256, num_beams=5,
        num_return_sequences=1) → batch_decode → IndicProcessor.postprocess_batch (#7,8,10,11,12).
        Callers guarantee the batch is within MAX_TOKENS (S2) — no truncation here."""
        import torch
        inputs = self._encode(texts, src_lang, tgt_lang, tensors=True).to("cuda")
        with self._lock, torch.inference_mode():           # reentrant under the request lock (S8)
            gen = self._model.generate(**inputs, use_cache=True, min_length=0, max_length=MAX_GEN_LEN,
                                       num_beams=NUM_BEAMS, num_return_sequences=1)
        decoded = self._tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return self._ip.postprocess_batch(decoded, lang=tgt_lang)

    def _translate_one(self, text: str, src_lang: str, tgt_lang: str, depth: int = 0) -> str:
        """Translate a SINGLE piece. S2: inspect its real token length first; if it exceeds MAX_TOKENS,
        recursively halve (near-equal) and translate the parts — NEVER truncate. A piece that still can't
        fit / fails at max depth → '' (honest gap, surfaced as unresolved upstream): one malformed piece
        never fails the whole request."""
        words = text.split()
        too_long = self._token_len([text], src_lang, tgt_lang) > MAX_TOKENS
        if too_long and depth < MAX_SPLIT_DEPTH and len(words) > 1:
            mid = len(words) // 2
            halves = [" ".join(words[:mid]), " ".join(words[mid:])]
            return " ".join(self._translate_one(h, src_lang, tgt_lang, depth + 1)
                            for h in halves if h).strip()
        try:
            return self._generate_batch([text], src_lang, tgt_lang)[0]
        except Exception as e:
            if _is_infra_error(e):
                raise                                      # S9: infra failure → 503, never a blank 200
            if depth < MAX_SPLIT_DEPTH and len(words) > 1:
                mid = len(words) // 2
                halves = [" ".join(words[:mid]), " ".join(words[mid:])]
                return " ".join(self._translate_one(h, src_lang, tgt_lang, depth + 1)
                                for h in halves if h).strip()
            return ""                                      # genuine content failure → blank (HTTP 200)

    def _translate_pieces(self, pieces: list[str], src_lang: str, tgt_lang: str, deadline=None) -> list[str]:
        """Translate pre-split pieces. Sort by CHARACTER LENGTH before batching for efficient padding (#5),
        batch at size 8 (#6), restore ORIGINAL order on return (#13). S2: inspect the batch's real token
        length — if it exceeds MAX_TOKENS, translate its items INDIVIDUALLY (each recursively halved as
        needed); a failing batch is likewise retried item-by-item. A per-request wall-clock deadline
        (GPU-timeout safety) stops further batches — remaining pieces stay '' (→ unresolved)."""
        import time as _time
        n = len(pieces)
        order = sorted(range(n), key=lambda k: len(pieces[k]))     # by char length (ascending)
        out = [""] * n
        for batch_idx in _chunks(order, BATCH_SIZE):
            if deadline is not None and _time.monotonic() > deadline:
                # S9: execution deadline exceeded → transient 503, NOT a partial/blank 200.
                raise DeadlineExceeded("translation execution deadline exceeded")
            texts = [pieces[k] for k in batch_idx]
            try:
                if self._token_len(texts, src_lang, tgt_lang) > MAX_TOKENS:
                    raise _Oversize()                              # S2: proactively split oversized batches
                res = self._generate_batch(texts, src_lang, tgt_lang)
                for k, r in zip(batch_idx, res):
                    out[k] = r
            except Exception as e:
                if _is_infra_error(e):
                    raise                                          # S9: infra failure → 503, never blank 200
                for k in batch_idx:                                # content/oversize → per-item (recursive-halve)
                    out[k] = self._translate_one(pieces[k], src_lang, tgt_lang)
        return out

    def translate_items(self, items: list[dict], tgt_lang: str) -> list[dict]:
        """S8: serialize the ENTIRE request under ONE lock (the shared IndicProcessor's pre/post queue state
        is NOT concurrency-safe). The deadline starts at request ARRIVAL (before waiting for the lock); lock
        acquisition is bounded by the remaining deadline; the deadline is rechecked after acquiring — a
        request that expired (arrival / queued / post-acquire) raises DeadlineExceeded (S9: → 503, transient)
        and NEVER begins inference. The lock is released on every path, and the processor is rebuilt after a
        non-transient exception so the next request starts from clean state."""
        import time as _time
        if not items:
            return []
        with self._status_lock:                            # G2: accepted + queued the instant we arrive
            self._accepted += 1
            self._queued += 1
        executing = False
        try:
            deadline = (_time.monotonic() + REQUEST_DEADLINE_S) if REQUEST_DEADLINE_S > 0 else None
            remaining = (deadline - _time.monotonic()) if deadline is not None else None
            if remaining is not None and remaining <= 0:
                raise DeadlineExceeded("request expired on arrival")           # S9: → 503
            if not self._lock.acquire(timeout=(remaining if remaining is not None else -1)):
                raise DeadlineExceeded("request expired waiting for the translation lock")   # S9: → 503
            try:
                with self._status_lock:                    # G2: now holding the execution lock → executing
                    self._queued -= 1
                    self._executing += 1
                    executing = True
                if deadline is not None and _time.monotonic() > deadline:
                    raise DeadlineExceeded("request expired while queued")     # S9: → 503, no inference
                try:
                    return self._translate_locked(items, tgt_lang, deadline)
                except TransientServiceError:
                    raise                                  # deadline/transient — not processor corruption
                except Exception:
                    if self._ip_factory is not None:       # a real error may have left pre/post queue state
                        try:
                            self._ip = self._ip_factory()  # dirty — rebuild a CLEAN processor for the next request
                        except Exception:
                            pass
                    raise
                finally:
                    self._cuda_cleanup()                   # G1: free unused cache WHILE still 'executing'/busy
            finally:
                self._lock.release()                       # released on success, exception, and deadline paths
        finally:
            with self._status_lock:                        # G2: busy stays True through cleanup, then clears
                if executing:
                    self._executing -= 1
                else:
                    self._queued -= 1

    def _translate_locked(self, items: list[dict], tgt_lang: str, deadline) -> list[dict]:
        """The full request body — runs ONLY while self._lock is held. Splits each item into pieces, groups
        pieces by SOURCE LANGUAGE across the WHOLE request (#4) so each batch is single-src for
        IndicProcessor, translates, and re-joins per item in the original order (#13)."""
        flat: list[str] = []
        spans: list[tuple] = []                           # (i, src_lang, start, count)
        for it in items:
            src = (it.get("src_lang") or "").strip()
            text = it.get("text") or ""
            # S9: an UNKNOWN/unsupported source language leaves ONLY this item blank (0 pieces) — it does not
            # fail the whole request (no 500). Valid items still translate; ids/order preserved.
            ps = pieces_for(text) if (src in _SUPPORTED_SRC and text.strip()) else []
            spans.append((it.get("i"), src, len(flat), len(ps)))
            flat.extend(ps)
        translated = [""] * len(flat)
        by_src: dict[str, list[int]] = {}
        for (i, src, start, count) in spans:
            for p in range(start, start + count):
                by_src.setdefault(src, []).append(p)
        for src, positions in by_src.items():             # one src per IndicProcessor batch, across the request
            outs = self._translate_pieces([flat[p] for p in positions], src, tgt_lang, deadline=deadline)
            for p, o in zip(positions, outs):
                translated[p] = o
        result = []
        for (i, src, start, count) in spans:
            joined = " ".join(x for x in translated[start:start + count] if x).strip()
            result.append({"i": i, "text": joined})       # per-item reassembly, original order
        return result


# ---------------- request/response models (MODULE scope — S1) ----------------
# Defining these INSIDE create_app() made FastAPI mis-resolve the `req` body parameter → HTTP 422 on valid
# requests. They MUST be module-level classes so FastAPI treats `req: TranslateRequest` as the JSON body.
try:
    from pydantic import BaseModel

    class TranslateItem(BaseModel):
        i: int
        text: str = ""
        src_lang: str = ""

    class TranslateRequest(BaseModel):
        tgt_lang: str = "eng_Latn"
        items: list[TranslateItem] = []
except Exception:                          # pragma: no cover — pydantic absent on a bare CPU box
    BaseModel = TranslateItem = TranslateRequest = None


# ---------------- health-readiness logic (S3) — JSON, not string matching ----------------
def readiness_ok(body) -> bool:
    """True ONLY when the parsed /health body has ready === boolean True. No string matching (which broke
    on the `"ready":true` vs `"ready": true` spacing)."""
    return isinstance(body, dict) and body.get("ready") is True


def check_health(url: str, opener=None) -> bool:
    """Fetch /health, parse JSON, and return readiness_ok. Any error (unreachable / malformed JSON / not
    ready) → False. Used by the container health check (exit 0/1)."""
    import json as _json
    import urllib.request
    try:
        op = opener or (lambda u, timeout=5: urllib.request.urlopen(u, timeout=timeout))
        with op(url.rstrip("/") + "/health", timeout=5) as r:
            body = _json.loads(r.read().decode("utf-8"))
        return readiness_ok(body)
    except Exception:
        return False


# ---------------- FastAPI app ----------------
def create_app(translator: "Translator | None" = None, load_on_startup: bool = True):
    from fastapi import FastAPI

    app = FastAPI(title="IndicTrans2 service", docs_url=None, redoc_url=None)
    tr = translator or Translator()
    app.state.translator = tr

    if load_on_startup:
        @app.on_event("startup")
        def _startup():
            tr.load()                                     # blocks until the model is loaded + warmed up

    @app.get("/health")
    def health():
        # ready is True ONLY after load()+warmup; the orchestrator + container health check gate on this.
        return {"status": "ok" if tr.ready else "loading", "ready": bool(tr.ready), "model": MODEL_ID}

    @app.get("/status")
    def status():
        # G2: lightweight busy/idle — the app consults this before admitting other GPU work after a timeout
        # and before starting V2 workers. Does NOT take the execution lock → responsive during inference.
        return tr.status()

    @app.post("/translate")
    def translate(req: TranslateRequest):
        from fastapi import HTTPException
        items = [{"i": it.i, "text": it.text, "src_lang": it.src_lang} for it in req.items]
        try:
            return {"items": tr.translate_items(items, req.tgt_lang or "eng_Latn")}
        except TransientServiceError as e:
            # S9: deadline / queue expiry → 503 so the client's existing retry treats it as transient.
            raise HTTPException(status_code=503, detail=f"translation temporarily unavailable: {e}")
        except Exception as e:
            if _is_infra_error(e):                         # S9: CUDA OOM / GPU failure → 503 (transient)
                raise HTTPException(status_code=503,
                                    detail=f"translation infrastructure error: {type(e).__name__}")
            raise                                          # anything truly unexpected → 500 (unchanged)

    return app


# `uvicorn backend.engines.translation.indictrans2_server:app` — build the app at import for the server CMD.
# `python -m …indictrans2_server --healthcheck [url]` → exit 0 if ready, else 1 (container HEALTHCHECK, S3).
import sys as _sys  # noqa: E402

if "--healthcheck" in _sys.argv:           # pragma: no cover — container entrypoint
    _url = _sys.argv[_sys.argv.index("--healthcheck") + 1] if len(_sys.argv) > _sys.argv.index("--healthcheck") + 1 \
        else os.getenv("INDICTRANS2_HEALTH_URL", "http://localhost:8081")
    _sys.exit(0 if check_health(_url) else 1)

try:                                       # keep the module importable on a plain CPU box (no fastapi)
    app = create_app()
except Exception:                          # pragma: no cover - only when fastapi is absent (unit tests)
    app = None
