"""Thin Ollama client — chat + JSON-enforced chat, used by the Phase 2 stages."""
import json
import time

from . import settings

# Give the model enough context for a typical call transcript.
_OPTIONS = {"temperature": 0.2, "num_ctx": 8192}


class TranslationBounded(Exception):
    """A generation was stopped by a hard bound (deadline / token cap / repetition loop). Raised so the
    caller's EXISTING failure handling runs — no client-side future is abandoned while the model keeps
    generating: the streaming connection is closed, which cancels the request server-side."""


def _repetitive(text: str) -> bool:
    """Cheap PATHOLOGICAL-loop check on streamed output (the 814s Hindi stall was a repetition loop):
    a short token-run repeated many times, one token dominating, or a repeated short phrase. Conservative."""
    toks = text.split()
    n = len(toks)
    if n < 40:
        return False
    run = longest = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        longest = max(longest, run)
    if longest >= 12:
        return True
    from collections import Counter
    if Counter(toks).most_common(1)[0][1] / n > 0.5:
        return True
    for size in (3, 4, 5):
        grams = Counter(tuple(toks[i:i + size]) for i in range(n - size + 1))
        g, c = grams.most_common(1)[0]
        if c >= 5 and (c * size) / n > 0.6:
            return True
    return False


def chat(prompt: str, system: str | None = None, model: str | None = None,
         fmt: str | dict | None = None, options: dict | None = None) -> str:
    import ollama
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = ollama.chat(
        model=model or settings.ollama_model(),
        messages=messages,
        options={**_OPTIONS, **(options or {})},
        format=fmt,                       # "json" or a JSON schema dict
    )
    return resp["message"]["content"]


def chat_bounded(prompt: str, system: str | None = None, model: str | None = None,
                 fmt: str | dict | None = None, options: dict | None = None,
                 *, deadline_s: float, max_tokens: int, check_every: int = 20) -> str:
    """Like chat(), but STREAMED and hard-bounded so one pathological generation can't pin a worker:
      - a per-call wall-clock DEADLINE (checked between tokens);
      - a hard TOKEN cap (num_predict) as a server-side backstop;
      - early REPETITION detection on the partial output.
    On any bound it closes the stream (cancelling the server-side generation — the model actually stops,
    the GPU/worker is released) and raises TranslationBounded. A stuck first token is bounded by the
    client read timeout. Returns the full text on normal completion."""
    import ollama
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    opts = {**_OPTIONS, **(options or {}), "num_predict": int(max_tokens)}
    # client read/connect timeout bounds a stuck or never-first-token call; +5s margin over the deadline.
    client = ollama.Client(timeout=deadline_s + 5)
    start = time.monotonic()
    buf, ntok, stream = [], 0, None
    try:
        stream = client.chat(model=model or settings.ollama_model(), messages=messages,
                            options=opts, format=fmt, stream=True)
        for chunk in stream:
            buf.append(chunk.get("message", {}).get("content", ""))
            ntok += 1
            if ntok % check_every == 0:
                if time.monotonic() - start > deadline_s:
                    raise TranslationBounded(f"deadline {deadline_s:.0f}s exceeded after {ntok} tokens")
                if _repetitive("".join(buf)):
                    raise TranslationBounded(f"repetition loop after {ntok} tokens")
    except Exception as e:
        # includes httpx read/connect timeout (stuck call) → treat as a bound; re-raise bounded ones as-is.
        if not isinstance(e, TranslationBounded):
            raise TranslationBounded(f"{type(e).__name__}: {e}")
        raise
    finally:
        close = getattr(stream, "close", None)        # close the stream → cancel server-side generation
        if callable(close):
            try:
                close()
            except Exception:
                pass
    return "".join(buf)


def chat_json(prompt: str, system: str | None = None, model: str | None = None,
              retries: int = 1, options: dict | None = None) -> dict:
    """Chat forcing valid JSON. Retries once on parse failure."""
    last = ""
    for attempt in range(retries + 1):
        raw = chat(prompt, system=system, model=model, fmt="json", options=options)
        last = raw
        try:
            return json.loads(_strip_fences(raw))
        except json.JSONDecodeError:
            if attempt < retries:
                prompt = prompt + "\n\nReturn ONLY valid JSON, no prose, no code fences."
    raise ValueError(f"Model did not return valid JSON:\n{last[:500]}")


def chat_json_bounded(prompt: str, system: str | None = None, model: str | None = None,
                      *, deadline_s: float, max_tokens: int, retries: int = 1,
                      options: dict | None = None) -> dict:
    """Bounded JSON chat (see chat_bounded). Retries once on a PARSE failure only; a bound
    (TranslationBounded) is NOT retried — re-running a looping/slow prompt would just stall again — it
    propagates to the caller's existing failure handling."""
    last = ""
    for attempt in range(retries + 1):
        raw = chat_bounded(prompt, system=system, model=model, fmt="json",
                           deadline_s=deadline_s, max_tokens=max_tokens, options=options)
        last = raw
        try:
            return json.loads(_strip_fences(raw))
        except json.JSONDecodeError:
            if attempt < retries:
                prompt = prompt + "\n\nReturn ONLY valid JSON, no prose, no code fences."
    raise ValueError(f"Model did not return valid JSON:\n{last[:500]}")


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    return s.strip()
