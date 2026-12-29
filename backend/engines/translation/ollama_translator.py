"""Ollama Qwen 2.5 7B text translator — the Phase-2 DEFAULT (Option B).

Decoupled from V1 backend.llm/settings (no DB) — calls the `ollama` client directly with model/host
from ENV. HARDENED for reliability (the diarization-failure batches that lost translations):

- each item's text is split into <=MAX_WORDS windows (context-overflow guard);
- windows are batched by BOTH an input CHAR budget AND an estimated OUTPUT-token budget (so a batch's
  JSON response can't exceed num_predict and get truncated into invalid JSON);
- a response is parsed per-segment: integer ids validated against the batch, duplicates/unknown ids
  ignored, empty/missing translations treated as not-done;
- VALID segments are kept even when part of a response fails (no whole-batch discard);
- missing/invalid segments are RETRIED with smaller batches (recursive halving) down to a single
  segment — the bounded local fallback. A segment unresolved after that carries an explicit warning
  and empty translation (NEVER a fabricated/fake translation, never a dropped native transcript).

Native text / speaker / timestamps live on the turn and are untouched here.
"""
from __future__ import annotations

import json
import logging
import os
import time

from .. import _env
from .base import BaseTranslator, TranslationItem, TranslationOut

log = logging.getLogger(__name__)

MAX_WORDS = 60
MAX_WINDOW_CHARS = 1200      # a single window never exceeds this (Unicode-safe char split if no spaces)
CHAR_BUDGET = 3000            # per-prompt INPUT cap; box-measured safe against the 8192 ctx
MAX_WINDOWS_PER_BATCH = 20
NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "2500"))
REQUEST_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
# Keep a batch's ESTIMATED output comfortably under num_predict so the JSON response can't truncate.
_OUTPUT_TOKEN_BUDGET = int(NUM_PREDICT * 0.85)
_CHARS_PER_TOKEN = 4
_JSON_OVERHEAD_TOKENS = 8     # {"i":N,"text":"..."} scaffolding per item
MAX_RETRY_DEPTH = 4          # bounded split-retry (halving) before single-segment fallback
# Per-recording guards so recursive retries can't pin the GPU slot when Qwen is unavailable/looping.
# Both the wall deadline and the call budget SCALE with the number of batches (recording length), so a
# long recording isn't cut off while a stuck/looping one is still bounded. Floors apply for short calls.
TRANSLATION_DEADLINE_FLOOR_S = float(os.getenv("V2_TRANSLATION_DEADLINE_S", "90"))
TRANSLATION_DEADLINE_PER_BATCH_S = float(os.getenv("V2_TRANSLATION_DEADLINE_PER_BATCH_S", "20"))
TRANSLATION_MAX_CALLS_FLOOR = int(os.getenv("V2_TRANSLATION_MAX_CALLS", "40"))
TRANSLATION_CALLS_PER_BATCH = int(os.getenv("V2_TRANSLATION_CALLS_PER_BATCH", "8"))  # batch + splits + singleton retries
SINGLETON_RETRIES = int(os.getenv("V2_TRANSLATION_SINGLETON_RETRIES", "2"))   # transient-failure retries
# Conservative repetition-loop mitigation (Box: 15/20 runs looped, ~12.5s each). A mild repeat penalty
# discourages loops without changing faithful output; a post-hoc detector only trips on PATHOLOGICAL
# repetition so legitimate repeats are never rejected.
REPEAT_PENALTY = float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.1"))
_SYSTEM = ("You are a professional translator. Translate faithfully and naturally, "
           "preserving meaning, names, numbers and tone. Return only valid JSON.")


class TranslationTruncated(Exception):
    """Qwen stopped on `length` (hit num_predict) — the response is truncated even if it parsed."""


class TranslationTimeout(Exception):
    """A single model call exceeded its remaining-deadline wall-clock cap (hung endpoint)."""


def _char_chunks(s: str, n: int):
    # Unicode-safe: slices by codepoint (str indexing), never mid-byte. Used for no-whitespace text.
    return [s[i:i + n] for i in range(0, len(s), n)] or [""]


def _windows(text: str):
    w = text.split()
    if not w:
        return [""]
    wins = [" ".join(w[i:i + MAX_WORDS]) for i in range(0, len(w), MAX_WORDS)]
    # a window with little/no whitespace can still be huge (e.g. scriptio continua) → char-split it
    out = []
    for win in wins:
        out.extend(_char_chunks(win, MAX_WINDOW_CHARS) if len(win) > MAX_WINDOW_CHARS else [win])
    return out


def _looks_repetitive(text: str) -> bool:
    """True only for PATHOLOGICAL output (a model repetition loop): one short token-run repeated so
    many times it dominates the text. Conservative — legitimate repeats (a few) never trip it."""
    toks = text.split()
    if len(toks) < 30:
        return False
    # longest run of a single repeated token
    longest = run = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        longest = max(longest, run)
    if longest >= 12:
        return True
    # a single token taking an implausible share of a long output
    from collections import Counter
    top, cnt = Counter(toks).most_common(1)[0]
    return cnt / len(toks) > 0.5 and len(toks) >= 40


# --- E2: translation-quality signals (NOT proof of accuracy). English output should be Latin-script and
# must not echo the source unchanged, drop/corrupt its numbers, or be an untranslated romanization. Signals
# are deliberately conservative so legitimate names / identifiers / code-switched terms are not rejected
# just for a stray non-Latin char.
_NONLATIN_MAX = float(os.getenv("V2_TR_NONLATIN_MAX", "0.30"))     # >30% non-Latin letters ⇒ wrong script


def _num_to_words(n: int) -> str:
    units = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
             "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if n < 20:
        return units[n]
    if n < 100:
        return tens[n // 10] + ("" if n % 10 == 0 else " " + units[n % 10])
    return str(n)                                      # ≥100: leave as digits (compared literally)


def _numbers_preserved(src: str, out: str) -> bool:
    """Every DIGIT group in the source must survive in the output — either as the same digits or spelled
    out (handles 25 ⇄ twenty-five so equivalent forms aren't wrongly rejected). Only digit-bearing sources
    are checked; native number-words are not parsed (signal, not proof)."""
    import re
    o = out.lower()
    for g in re.findall(r"\d+", src):
        if g in o:
            continue
        try:
            if _num_to_words(int(g)).replace(" ", "") in o.replace("-", "").replace(" ", ""):
                continue
        except (ValueError, OverflowError):
            pass
        return False
    return True


def _translation_quality(src: str, out: str):
    """Return (ok, reason). Rejects: empty, unchanged echo, wrong-script (mixed), romanized-untranslated,
    and dropped/changed numbers. A reject marks the window UNRESOLVED → the existing bounded retry runs."""
    s, o = (src or "").strip(), (out or "").strip()
    if not o:
        return False, "empty"
    if o == s:
        return False, "unchanged"
    letters = [c for c in o if c.isalpha()]
    if letters:
        # letters beyond Latin Extended-B (>0x24F) are a non-Latin SCRIPT (CJK/Indic/Arabic/Cyrillic…).
        # Latin diacritics (é, ñ, ü, ç … all ≤0x24F) are NOT flagged, so legitimate names pass. English
        # output should have essentially none — ≥2 (a whole word) OR a high ratio ⇒ wrong-script content.
        nonlatin = sum(1 for c in letters if ord(c) > 0x24F)
        if nonlatin >= 2 or nonlatin / len(letters) > _NONLATIN_MAX:
            return False, "mixed_script"
    if not _numbers_preserved(s, o):
        return False, "numeric_mismatch"
    # NOTE (residual gap): a pure ROMANIZATION of a non-Latin source (all-Latin, but transliterated not
    # translated, e.g. "namaskaram ellavarkkum") is NOT reliably detectable here without a dictionary —
    # a stopword/lexicon heuristic false-rejects legitimate short English ("Pay 500 rupees", "Ravi
    # called"), which the material-incompleteness policy would turn into call errors. We DO NOT guess:
    # this case is left for the reference/semantic evaluation (the model-eval benchmark + Box's verified
    # English references), not a brittle script heuristic. Script is a signal, never proof.
    return True, None


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


def _est_output_tokens(text: str) -> int:
    return len(text) // _CHARS_PER_TOKEN + _JSON_OVERHEAD_TOKENS


class OllamaTranslator(BaseTranslator):
    name = "ollama_qwen"
    kind = "text"

    def __init__(self):
        self._client = None
        self._model = _env.ollama_model()

    def load(self) -> None:
        import ollama        # noqa: F401 — ensure the client lib is importable; fail early if not
        # require_v2_ollama() FAILS CLOSED if the host is missing or a known production endpoint.
        self._host = f"http://{_env.require_v2_ollama()}"
        self._client = True  # sentinel: "loaded" (a per-call client is built with a per-call timeout)

    def _make_client(self, timeout: float):
        """Build a client whose HTTP timeout == the per-call cap. Separated for tests. A per-call
        timeout makes the REQUEST itself abort + close the connection at the cap (Box-verified), so a
        hung endpoint can't leave an orphaned request running — no background thread involved."""
        import ollama
        return ollama.Client(host=self._host, timeout=timeout)

    @staticmethod
    def _close(client):
        for target in (getattr(client, "close", None),
                       getattr(getattr(client, "_client", None), "close", None)):
            if callable(target):
                try:
                    target()
                except Exception:
                    pass

    @staticmethod
    def _is_timeout(e: Exception) -> bool:
        return isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower()

    @staticmethod
    def _is_transient_conn(e: Exception) -> bool:
        """A server-side/transport failure worth a retry (connection refused/reset, protocol error, or an
        HTTP 5xx from ollama) — as opposed to a genuine parse error. (Box review of 0a0ec7d.)"""
        name = type(e).__name__.lower()
        if any(k in name for k in ("connect", "connection", "remoteprotocol", "readerror", "pooltimeout")):
            return True
        if "refused" in str(e).lower() or "reset by peer" in str(e).lower():
            return True
        code = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
        try:
            return code is not None and 500 <= int(code) < 600
        except (TypeError, ValueError):
            return False

    def _chat_json(self, prompt: str) -> dict:
        """One model call whose HTTP timeout == the REMAINING translation deadline (min REQUEST_TIMEOUT).
        The per-request timeout bounds AND closes the connection synchronously — no worker thread, so
        nothing is abandoned and requests can't accumulate. A timeout raises TranslationTimeout."""
        remaining = REQUEST_TIMEOUT
        if getattr(self, "_deadline", None) is not None:
            remaining = self._deadline - time.monotonic()
        cap = max(0.0, min(REQUEST_TIMEOUT, remaining))
        if cap <= 0:
            raise TranslationTimeout("no remaining deadline for request")
        client = self._make_client(cap)
        try:
            resp = client.chat(
                model=self._model, format="json",
                messages=[{"role": "system", "content": _SYSTEM},
                          {"role": "user", "content": prompt}],
                options={"temperature": 0.2, "num_ctx": 8192, "num_predict": NUM_PREDICT,
                         "repeat_penalty": REPEAT_PENALTY})
        except TranslationTruncated:
            raise
        except Exception as e:
            if self._is_timeout(e):               # httpx read/connect timeout → connection closed
                raise TranslationTimeout(f"request exceeded {cap:.1f}s remaining-deadline cap: {e}")
            raise
        finally:
            self._close(client)                    # actively close the connection/pool every call
        # detect output truncation even when the JSON happens to parse (Qwen finished on `length`)
        if resp.get("done_reason") == "length":
            raise TranslationTruncated("num_predict reached")
        return json.loads(_strip_fences(resp["message"]["content"]))

    # ---- batching: bound by input chars AND estimated output tokens AND window count ----
    def _batches(self, subs):
        batch, in_chars, out_tok = [], 0, 0
        for s in subs:
            c = len(s[3])
            ot = _est_output_tokens(s[3])
            if batch and (in_chars + c > CHAR_BUDGET or out_tok + ot > _OUTPUT_TOKEN_BUDGET
                          or len(batch) >= MAX_WINDOWS_PER_BATCH):
                yield batch
                batch, in_chars, out_tok = [], 0, 0
            batch.append(s)
            in_chars += c
            out_tok += ot
        if batch:
            yield batch

    def _attempt(self, subs, tgt_lang, stats):
        """One model call for `subs`. Returns (got {sub_idx: text}, missing [subs]). Validates ids
        (int, in this batch, non-duplicate) and content (non-empty str). Parse/truncation error →
        everything missing (so it is retried smaller, not discarded)."""
        stats["calls"] += 1
        self._deadline = stats["deadline"]               # so _chat_json caps the call by remaining time
        payload = [{"i": s[0], "text": s[3]} for s in subs]
        # E5: send the payload as valid JSON (was a Python-list repr with single quotes while asking for
        # JSON back).
        prompt = (f"Translate each item's `text` into {tgt_lang}.\n"
                  f'Return JSON: {{"items":[{{"i":<same index>,"text":"<translation>"}}]}}\n'
                  f"Keep the same indices. Translate only; add no commentary.\n"
                  f"{json.dumps(payload, ensure_ascii=False)}")
        try:
            resp = self._chat_json(prompt)
        except TranslationTruncated:
            stats["truncations"] += 1                    # valid-or-not, it was cut off → retry smaller
            return {}, list(subs)
        except TranslationTimeout:
            stats["timeouts"] += 1                       # hung endpoint, bounded by remaining deadline
            return {}, list(subs)
        except Exception as e:
            if self._is_transient_conn(e):               # connection refused / reset / 5xx → RETRYABLE
                stats["conn_errors"] += 1
            else:
                stats["parse_failures"] += 1             # genuine parse/content error → hard
            return {}, list(subs)
        allowed = {s[0] for s in subs}
        src_by_idx = {s[0]: s[3] for s in subs}          # E2: source text per id, for the quality check
        got: dict[int, str] = {}
        for x in (resp.get("items") or []):
            try:
                idx = int(x["i"])
            except (KeyError, ValueError, TypeError):
                continue
            if idx not in allowed or idx in got:        # unknown or DUPLICATE id → ignore
                continue
            txt = x.get("text")
            if isinstance(txt, str) and txt.strip():
                if _looks_repetitive(txt):               # model repetition loop → reject, retry
                    stats["repetition_rejects"] += 1
                    continue
                ok, reason = _translation_quality(src_by_idx.get(idx, ""), txt)
                if not ok:                               # E2: unchanged/mixed-script/romanized/numeric →
                    stats["quality_rejects"] += 1        # treat as MISSING so the existing retry runs
                    stats.setdefault("quality_reasons", {})
                    stats["quality_reasons"][reason] = stats["quality_reasons"].get(reason, 0) + 1
                    continue
                got[idx] = txt
        missing = [s for s in subs if s[0] not in got]
        return got, missing

    def _budget_left(self, stats) -> bool:
        """False once the per-recording model-call budget or wall deadline is spent — so recursive
        retries can't pin the GPU slot when Qwen is unavailable/looping. Both scale with recording size."""
        return stats["calls"] < stats["max_calls"] and time.monotonic() < stats["deadline"]

    def _resolve(self, subs, tgt_lang, out_pieces, stats, depth=0):
        """Resolve `subs` into out_pieces[sub_idx]=text. Keep valid, retry missing with smaller
        batches (halving) down to singletons (with bounded transient retries). Unresolved singletons
        stay absent (caller warns). Stops early when the per-recording budget/deadline is spent."""
        if not subs:
            return
        if not self._budget_left(stats):
            stats["budget_exhausted"] += len(subs)       # remaining windows unresolved (caller warns)
            return
        got, missing = self._attempt(subs, tgt_lang, stats)
        out_pieces.update(got)
        if not missing:
            return
        if len(subs) == 1:                               # singleton: bounded transient retries
            for _ in range(SINGLETON_RETRIES):
                if not self._budget_left(stats):
                    break
                got2, missing2 = self._attempt(subs, tgt_lang, stats)
                out_pieces.update(got2)
                if not missing2:
                    return
            stats["unresolved"] += 1                     # local fallback exhausted → absent
            return
        if depth >= MAX_RETRY_DEPTH:                     # stop halving → try each missing alone
            for s in missing:
                self._resolve([s], tgt_lang, out_pieces, stats, depth + 1)
            return
        stats["retries"] += 1
        mid = len(missing) // 2 or 1
        self._resolve(missing[:mid], tgt_lang, out_pieces, stats, depth + 1)
        self._resolve(missing[mid:], tgt_lang, out_pieces, stats, depth + 1)

    def translate(self, items: list[TranslationItem], tgt_lang: str = "en") -> list[TranslationOut]:
        if self._client is None:
            self.load()
        subs = []                                        # (sub_idx, orig_i, order, text) — NON-empty windows
        counts: dict[int, int] = {}
        pieces: dict[int, dict[int, str]] = {it.i: {} for it in items}
        for it in items:
            wins = _windows(it.text)
            counts[it.i] = len(wins)
            for order, win in enumerate(wins):
                if win.strip():
                    subs.append((len(subs), it.i, order, win))
                else:
                    pieces[it.i][order] = ""             # empty window → no model call needed

        batches = list(self._batches(subs))
        n = max(1, len(batches))
        # budgets SCALE with recording length (batch count), with floors for short calls, so a long
        # recording isn't truncated while a stuck one stays bounded.
        max_calls = max(TRANSLATION_MAX_CALLS_FLOOR, n * TRANSLATION_CALLS_PER_BATCH)
        deadline_s = max(TRANSLATION_DEADLINE_FLOOR_S, n * TRANSLATION_DEADLINE_PER_BATCH_S)
        resolved: dict[int, str] = {}
        stats = {"calls": 0, "retries": 0, "parse_failures": 0, "truncations": 0, "timeouts": 0,
                 "repetition_rejects": 0, "quality_rejects": 0, "unresolved": 0, "budget_exhausted": 0,
                 "conn_errors": 0,
                 "max_calls": max_calls, "deadline": time.monotonic() + deadline_s}
        for batch in batches:
            self._resolve(batch, tgt_lang, resolved, stats)

        # map resolved sub texts back to (orig_i, order); flag any window still unresolved. Tag the cause
        # as :transient when the shortfall came from the server being slow/unreachable (timeouts or the
        # deadline/budget being exhausted) vs :hard for content causes (parse/truncation/repetition), so
        # the caller can decide whether a retry is worthwhile (P0.14 gap 1).
        transient_call = bool(stats["timeouts"] or stats["budget_exhausted"] or stats["conn_errors"])
        cause = "transient" if transient_call else "hard"
        sub_meta = {s[0]: (s[1], s[2]) for s in subs}
        warn: dict[int, list[str]] = {it.i: [] for it in items}
        for sidx, (orig_i, order) in sub_meta.items():
            if sidx in resolved:
                pieces[orig_i][order] = resolved[sidx]
            else:
                pieces[orig_i][order] = ""
                warn[orig_i].append(f"translation_unresolved:window_{order}:{cause}")

        if any(stats[k] for k in ("parse_failures", "truncations", "timeouts", "repetition_rejects",
                                  "quality_rejects", "unresolved", "budget_exhausted", "conn_errors")):
            log.warning("translate: %d items, %d/%d calls (retries=%d truncations=%d timeouts=%d "
                        "repetition=%d quality=%d(%s) unresolved=%d budget_exhausted=%d conn_errors=%d)",
                        len(items), stats["calls"], stats["max_calls"], stats["retries"],
                        stats["truncations"], stats["timeouts"], stats["repetition_rejects"],
                        stats["quality_rejects"], stats.get("quality_reasons", {}), stats["unresolved"],
                        stats["budget_exhausted"], stats["conn_errors"])
        out = []
        for it in items:
            ordered = [pieces[it.i].get(k, "") for k in range(counts[it.i])]
            out.append(TranslationOut(i=it.i, text=" ".join(p for p in ordered if p).strip(),
                                      engine=self.name, warnings=warn[it.i]))
        return out
