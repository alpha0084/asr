"""Thin Ollama client — chat + JSON-enforced chat, used by the Phase 2 stages."""
import json
import os

from . import config, settings

# BOUNDED output + request timeout: summary/scorecard generation was unbounded (no num_predict, no
# timeout), so a looping/slow model could run indefinitely and pin the GPU (Box-reported). num_predict
# caps the output; a per-request timeout bounds a hung call. Both configurable.
_NUM_PREDICT = int(os.getenv("OLLAMA_MAX_OUTPUT_TOKENS", "2000"))
_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
# F5: V2 repeat penalty (matches the translator's 1.1) — mitigates the "token repeat limit reached" abort
# Box saw on 1/24 summary+scorecard calls. A stronger penalty is used for the single bounded retry below.
# V2-scoped (this llm module ships only in the V2 image); V1 defaults are untouched.
_REPEAT_PENALTY = float(os.getenv("V2_REPEAT_PENALTY", "1.1"))
_REPEAT_PENALTY_RETRY = float(os.getenv("V2_REPEAT_PENALTY_RETRY", "1.3"))
_BASE_OPTIONS = {"temperature": 0.2, "num_ctx": 8192, "num_predict": _NUM_PREDICT}


def _v2_active() -> bool:
    """F5 is scoped to the V2 RUNTIME, not merely to which image ships this module. True only when V2 is the
    active pipeline (ASR_V2_ENABLED / ASR_PIPELINE_VERSION=v2). In a V1 runtime the repeat-penalty default
    and the repeat-limit retry are NOT applied — V1 defaults are unchanged."""
    try:
        ver, enabled = config.resolved_pipeline()
        return bool(enabled) or ver == "v2"
    except Exception:
        return False


def _options(extra: dict | None = None) -> dict:
    """Base options + (only under the V2 runtime) the repeat penalty. Caller `extra` wins last."""
    opts = dict(_BASE_OPTIONS)
    if _v2_active():
        opts["repeat_penalty"] = _REPEAT_PENALTY
    return {**opts, **(extra or {})}


def _is_repeat_limit_error(e) -> bool:
    """The specific Ollama abort: 'prediction aborted, token repeat limit reached'. Narrow match so only
    THIS error triggers the bounded repeat-penalty retry — unrelated errors propagate unchanged."""
    m = str(e).lower()
    return "repeat" in m and ("limit" in m or "aborted" in m)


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
        options=_options(options),        # repeat_penalty added ONLY under the V2 runtime (F5)
        format=fmt,                       # "json" or a JSON schema dict
    )
    return resp["message"]["content"]


def chat_json(prompt: str, system: str | None = None, model: str | None = None,
              retries: int = 1, options: dict | None = None) -> dict:
    """Chat forcing valid JSON. Retries once on parse failure. F5: ALSO does ONE bounded retry (with a
    stronger repeat penalty) on the specific 'token repeat limit reached' abort; any other error, and the
    repeat retry's own failure, propagate as before (existing failure handling preserved)."""
    last = ""
    repeat_retry_done = False
    attempt = 0
    while True:
        try:
            raw = chat(prompt, system=system, model=model, fmt="json", options=options)
        except Exception as e:
            # F5 retry is V2-runtime-scoped: not applied in a V1 runtime (V1 failure handling unchanged).
            if _v2_active() and _is_repeat_limit_error(e) and not repeat_retry_done:
                repeat_retry_done = True                 # exactly one extra attempt, stronger penalty
                options = {**(options or {}), "repeat_penalty": _REPEAT_PENALTY_RETRY}
                continue
            raise                                        # unrelated error OR retry also failed → propagate
        last = raw
        try:
            return json.loads(_strip_fences(raw))
        except json.JSONDecodeError:
            if attempt < retries:
                attempt += 1
                prompt = prompt + "\n\nReturn ONLY valid JSON, no prose, no code fences."
                continue
            raise ValueError(f"Model did not return valid JSON:\n{last[:500]}")


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    return s.strip()
