"""Single Malayalam-safe scoring implementation, shared by asr_bench + pipeline_bench
(so native WER/CER is computed identically everywhere — no duplicated/divergent logic).
jiwer is imported lazily so importing this module needs no heavy deps."""
from __future__ import annotations

import hashlib
import unicodedata

_ZW = {"‌", "‍"}   # ZWNJ / ZWJ — invisible joiners, not real word differences


def strip_zw(s: str) -> str:
    return "".join(ch for ch in (s or "") if ch not in _ZW)


def norm(s: str) -> str:
    """Lowercase, strip zero-width joiners + Unicode punctuation, collapse whitespace —
    PRESERVING Malayalam letters AND combining vowel signs (category Mn). A \\w+ tokenizer
    would drop the vowel signs and inflate WER."""
    s = strip_zw((s or "").lower())
    kept = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    return " ".join(kept.split())


def wer_cer(ref: str, hyp: str) -> dict:
    """Raw WER/CER (+ S/D/I) with ZW joiners stripped from BOTH sides (neutral)."""
    from jiwer import cer, process_words
    ref, hyp = strip_zw(ref), strip_zw(hyp)
    pw = process_words(ref, hyp)
    return {"wer": round(pw.wer * 100, 2), "sub": pw.substitutions, "del": pw.deletions,
            "ins": pw.insertions, "cer": round(cer(ref, hyp) * 100, 2)}


def file_sha256(path: str, _chunk: int = 1 << 20) -> str | None:
    """Audio checksum for benchmark provenance (cache reuse only when it matches)."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(_chunk), b""):
                h.update(b)
        return h.hexdigest()[:16]
    except Exception:
        return None
