"""Thin Ollama client — chat + JSON-enforced chat, used by the Phase 2 stages."""
import json
import os

from . import settings

# BOUNDED output + request timeout: summary/scorecard generation was unbounded (no num_predict, no
# timeout), so a looping/slow model could run indefinitely and pin the GPU (Box-reported). num_predict
# caps the output; a per-request timeout bounds a hung call. Both configurable.
_NUM_PREDICT = int(os.getenv("OLLAMA_MAX_OUTPUT_TOKENS", "2000"))
_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
_OPTIONS = {"temperature": 0.2, "num_ctx": 8192, "num_predict": _NUM_PREDICT}


def chat(prompt: str, system: str | None = None, model: str | None = None,
         fmt: str | dict | None = None, options: dict | None = None) -> str:
    import ollama
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    # a Client with a timeout (default host, same as before) bounds a hung request; the module-level
    # ollama.chat had no timeout.
    client = ollama.Client(timeout=_TIMEOUT)
    resp = client.chat(
        model=model or settings.ollama_model(),
        messages=messages,
        options={**_OPTIONS, **(options or {})},
        format=fmt,                       # "json" or a JSON schema dict
    )
    return resp["message"]["content"]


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


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    return s.strip()
