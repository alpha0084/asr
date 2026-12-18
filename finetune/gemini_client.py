"""Shared Gemini API client: the strict bilingual-verbatim transcription prompt (validated
against real calls -- see gemini_eval.py / project log) + the raw HTTP call. Used by both
gemini_eval.py (score against known references) and gemini_draft.py (produce new drafts).

Needs GEMINI_API_KEY in the environment. Get one free at https://aistudio.google.com
(click "Get API key"). Never hardcode it; never commit it.
"""
import base64, json, os, time, urllib.request, urllib.error
from pathlib import Path

API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
MAX_INLINE_MB = 18   # API accepts inline base64 audio up to ~20MB total request size

MIME = {".mp3": "audio/mp3", ".mpeg": "audio/mp3", ".wav": "audio/wav", ".m4a": "audio/mp4",
        ".mp4": "audio/mp4", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".flac": "audio/flac",
        ".aac": "audio/aac"}

PROMPT = """You are transcribing a phone call for speech model training data. Follow this
EXACTLY -- the transcript must be usable word-for-word as ground truth, not a summary.

THE ONE RULE: write exactly what each person said, word for word. Never summarize, never
paraphrase, never invent words that were not spoken, never clean up grammar or filler
words ("um", "okay", repeated words) -- keep them exactly as spoken.

Output ONE line per turn, in order, covering the WHOLE call from first word to last.
For each turn, output TWO lines like this:
[MM:SS] Agent (Malayalam): <what they said, in Malayalam script>
[MM:SS] Agent (English): <a faithful, literal English translation of that exact line>
(or Customer instead of Agent, whichever spoke). Use [MM:SS] from the start of the call.

If a word was spoken in English mid-sentence, keep it in English in both lines.
If a part is unclear, write [inaudible] in place of that part. If two people talk over
each other, write [crosstalk]. Never guess, never skip any part of the call.
Do not add any commentary, headers, or notes -- output only the transcript lines."""


def mime_for(path):
    return MIME.get(Path(path).suffix.lower(), "audio/mp3")


def call_gemini(audio_path, model=DEFAULT_MODEL, prompt=PROMPT, max_retries=5):
    data = Path(audio_path).read_bytes()
    if len(data) > MAX_INLINE_MB * 1024 * 1024:
        raise ValueError(f"{audio_path} is over {MAX_INLINE_MB}MB -- too big for inline base64")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY in the environment first")
    b64 = base64.b64encode(data).decode()
    body = json.dumps({
        "model": model,
        "input": [{"type": "text", "text": prompt},
                   {"type": "audio", "data": b64, "mime_type": mime_for(audio_path)}],
    }).encode()
    req = urllib.request.Request(API_URL, data=body, method="POST", headers={
        "x-goog-api-key": os.environ["GEMINI_API_KEY"],
        "Content-Type": "application/json",
        "Api-Revision": API_REVISION,
    })
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.loads(r.read().decode())
            break
        except urllib.error.HTTPError as e:
            body_txt = e.read().decode(errors="ignore")
            if e.code in (429, 503) and attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"    [{e.code}] retrying in {wait}s... {body_txt[:100]}", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body_txt[:300]}")
    else:
        raise RuntimeError("exhausted retries")
    return "".join(
        step.get("content", [{}])[0].get("text", "")
        for step in resp.get("steps", []) if step.get("type") == "model_output"
    ).strip()
