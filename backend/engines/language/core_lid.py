"""Indic-Transcribe Core's OWN language detector — the playground's detector, reproduced faithfully.

M3 correction: the playground does NOT take `identify_long`'s unrestricted top-1 guess and then discard
off-list results. It calls Core's `identify` with a RESTRICTED candidate list (`allowed_langs`) and keeps
the prediction only when its probability clears a minimum (0.6). Core's identify DOES return a probability
(the earlier "no confidence exposed" comment was wrong). So this detector:
  1. calls `identify(..., allowed_langs=<candidates>)` — the restriction is applied INSIDE Core, not after;
  2. reads the genuine probability Core returns and rejects anything below `_MIN_CONF` (0.6) → `unknown`;
  3. records the real score (never a fabricated one). If the loaded snapshot exposes no probability at all,
     we CANNOT confirm the 0.6 bar, so we return `unknown` with a reason rather than inventing confidence.

Default LID stays SpeechBrain; select this with V2_LID_BACKEND=core (candidate B/D/E). Candidate list and
threshold are overridable via env for benchmarking. NOTE: Core detection is published-weak for Hindi/Urdu —
validate on real Hindi/Telugu audio before any default change.
"""
from __future__ import annotations

import inspect
import os

from .base import UNKNOWN, BaseLanguageDetector, LanguageResult, LanguageScore

# The playground restricted Core's detector to these; overridable for benchmark sweeps.
_CANDIDATES = tuple((os.getenv("V2_CORE_LID_CANDIDATES", "ml,hi,ta,te,kn,en,mr,bn,gu,pa"))
                    .replace(" ", "").split(","))
_MIN_CONF = float(os.getenv("V2_CORE_LID_MIN_CONF", "0.6"))     # playground's probability floor
_MIN_SAMPLE = int(float(os.getenv("V2_CORE_LID_MIN_SEC", "0.5")) * 16000)


def _parse_identify(res):
    """Core's identify return shape → (code, prob|None). Handles (lang,prob), {'language','probability'}
    / {'lang','prob'}, a {lang:prob} score map, a ranked [(lang,prob),…] list, or a bare code string."""
    if res is None:
        return None, None
    if isinstance(res, str):
        return res.strip().lower(), None                       # bare code, NO probability
    if isinstance(res, tuple) and len(res) >= 2:
        return (str(res[0]).strip().lower(), _as_float(res[1]))
    if isinstance(res, dict):
        for lk, pk in (("language", "probability"), ("lang", "prob"), ("code", "score")):
            if lk in res:
                return str(res[lk]).strip().lower(), _as_float(res.get(pk))
        # a {lang: prob} score map → highest-scoring entry
        items = [(str(k).strip().lower(), _as_float(v)) for k, v in res.items()]
        items = [(c, p) for c, p in items if p is not None]
        if items:
            c, p = max(items, key=lambda x: x[1])
            return c, p
        return None, None
    if isinstance(res, (list, tuple)) and res:
        return _parse_identify(res[0])                         # ranked list → take the top entry
    return None, None


def _as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class CoreLID(BaseLanguageDetector):
    name = "indic_core_identify"

    def __init__(self):
        self._eng = None
        self._identify = None       # restricted detector with allowed_langs (playground's call)
        self._asr = None

    def load(self) -> None:
        # share the resident Core engine — do NOT load a second model.
        from ...infrastructure import model_manager
        self._eng = model_manager.get_asr("indic_core")
        self._asr = getattr(self._eng, "_asr", None)
        # the playground's restricted `identify` lives in the snapshot's long_form module (already imported
        # when the Core engine loaded). Prefer an attribute the engine may expose; else the module function.
        self._identify = getattr(self._eng, "_identify", None) or getattr(self._eng, "identify", None)
        if not callable(self._identify):
            try:
                import long_form
                self._identify = getattr(long_form, "identify", None)
            except Exception:
                self._identify = None

    def _invoke(self, tensor):
        """Call Core's identify with the candidate restriction, adapting to its actual signature."""
        fn = self._identify
        allowed = list(_CANDIDATES)
        try:
            params = inspect.signature(fn).parameters
            kw = {}
            if "allowed_langs" in params:
                kw["allowed_langs"] = allowed
            elif "allowed_languages" in params:
                kw["allowed_languages"] = allowed
            elif "langs" in params:
                kw["langs"] = allowed
            # most long_form helpers are fn(asr, audio, …); a few are fn(audio, …)
            takes_asr = len(params) >= 2 and "allowed" not in list(params)[0]
            return fn(self._asr, tensor, **kw) if takes_asr else fn(tensor, **kw)
        except (TypeError, ValueError):
            # signature not introspectable (builtin) — try the common forms explicitly
            for call in (lambda: fn(self._asr, tensor, allowed_langs=allowed),
                         lambda: fn(tensor, allowed_langs=allowed),
                         lambda: fn(self._asr, tensor), lambda: fn(tensor)):
                try:
                    return call()
                except TypeError:
                    continue
            return None

    def detect(self, audio) -> LanguageResult:
        if audio is None or len(audio) < _MIN_SAMPLE:
            return LanguageResult(code=UNKNOWN, source="unknown")   # too short to be a reliable sample
        if self._asr is None or not callable(self._identify):
            return LanguageResult(code=UNKNOWN, source="unknown")   # Core/identify not ready → defer to context
        try:
            import numpy as np
            import torch
            res = self._invoke(torch.as_tensor(np.asarray(audio)).float())
        except Exception:
            return LanguageResult(code=UNKNOWN, source="core")      # detection failed → uncertain, no guess
        code, prob = _parse_identify(res)
        if not code or code not in _CANDIDATES:
            # out-of-candidate / unsupported / no answer → explicit UNKNOWN; caller uses context.
            return LanguageResult(code=UNKNOWN, source="core")
        if prob is None:
            # Core gave a code but no probability — we cannot confirm the 0.6 bar, so we do NOT fabricate
            # one and do NOT accept it. Honest unknown (Box will see this in the diagnostics).
            return LanguageResult(code=UNKNOWN, source="core")
        if prob < _MIN_CONF:
            # genuine low confidence → reject, defer to the dominant/context language (playground behaviour).
            return LanguageResult(code=UNKNOWN, scores=[LanguageScore(code=code, score=round(prob, 4))],
                                  source="core")
        return LanguageResult(code=code, scores=[LanguageScore(code=code, score=round(prob, 4))], source="core")
