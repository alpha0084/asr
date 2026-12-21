"""Gemini API client for the /gemini-draft page — bilingual-verbatim transcription,
validated against real calls (see the finetune/ eval + project log). Mirrors
finetune/gemini_client.py and finetune/gemini_draft.py's parsing logic exactly;
duplicated here (not imported) because this runs inside the production ASR image,
which doesn't ship the finetune/ sandbox's dependencies. Keep the PROMPT and the
merge logic in sync with finetune/ if either changes.

Stdlib-only by design — no new dependency for the production image.
"""
import base64, json, re, time, urllib.request, urllib.error
from pathlib import Path

from . import config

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

LINE_RE = re.compile(r"^\s*\[?\s*(\d{1,2}):(\d{2})\s*\]?\s*(Agent|Customer)\b[^:]*:\s*(.+?)\s*$", re.I)
MALAYALAM_RE = re.compile(r"[ഀ-ൿ]")   # Malayalam Unicode block -- script-based, not tag-based
NON_LATIN_RE = re.compile(r"[^\x00-\x7F]")   # any non-ASCII char -- script-agnostic for live routing

# General-purpose prompt for the LIVE pipeline: unlike the draft-page PROMPT (which
# assumes Malayalam and is written for training-data collection), real calls can be in
# ANY language or code-switch mid-call, and we don't know which ahead of time -- so this
# asks Gemini to transcribe+translate whatever it actually hears, no language assumed.
GENERAL_PROMPT = """You are transcribing a phone call. Follow this EXACTLY -- write
exactly what each person said, word for word. Never summarize, never paraphrase, never
invent words that were not spoken.

The call may be in any language, and speakers may switch languages mid-call -- do not
assume which language it is. Output ONE line per turn, in order, covering the WHOLE call
from first word to last. For each turn, output TWO lines like this:
[MM:SS] Agent (Original): <exactly what they said, in whatever language/script they
actually used -- Hindi, Malayalam, Tamil, Arabic, English, or any mix; use the real
script, never transliterate>
[MM:SS] Agent (English): <a faithful, literal English translation of that exact line>
(or Customer instead of Agent, whichever spoke). If they spoke entirely in English,
both lines may be identical.

If a word was spoken in English mid-sentence, keep it in English in both lines.
If a part is unclear, write [inaudible] in place of that part. If two people talk over
each other, write [crosstalk]. Never guess, never skip any part of the call.
Do not add any commentary, headers, or notes -- output only the transcript lines."""


def mime_for(path):
    return MIME.get(Path(path).suffix.lower(), "audio/mp3")


def call_gemini(audio_bytes, mime_type, model=DEFAULT_MODEL, prompt=PROMPT, max_retries=5):
    if len(audio_bytes) > MAX_INLINE_MB * 1024 * 1024:
        raise ValueError(f"audio is over {MAX_INLINE_MB}MB -- too big for inline base64")
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")
    b64 = base64.b64encode(audio_bytes).decode()
    body = json.dumps({
        "model": model,
        "input": [{"type": "text", "text": prompt},
                   {"type": "audio", "data": b64, "mime_type": mime_type}],
    }).encode()
    req = urllib.request.Request(API_URL, data=body, method="POST", headers={
        "x-goog-api-key": config.GEMINI_API_KEY,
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
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body_txt[:300]}")
    else:
        raise RuntimeError("exhausted retries")
    return "".join(
        step.get("content", [{}])[0].get("text", "")
        for step in resp.get("steps", []) if step.get("type") == "model_output"
    ).strip()


def parse_gemini_lines(raw, native_re=MALAYALAM_RE):
    """Classifies each line by whether its TEXT matches `native_re`, not by trusting
    the "(Malayalam)"/"(Original)"/"(English)" tag -- Gemini doesn't always include that
    tag even when told to (observed on real calls). Default is Malayalam-script
    detection (the draft page); the live pipeline passes NON_LATIN_RE instead, since a
    real call's language isn't known ahead of time."""
    out = []
    for ln in raw.splitlines():
        m = LINE_RE.match(ln)
        if not m:
            continue
        mm, ss, spk, text = m.groups()
        out.append({"t": int(mm) * 60 + int(ss), "speaker": "agent" if spk.lower() == "agent" else "customer",
                    "text": text.strip(), "native": bool(native_re.search(text))})
    return out


def merge_bilingual_turns(lines):
    """Pairs a native line with the following non-native line (same speaker, same
    timestamp) into one {t, speaker, src, en} turn. Collapses genuinely identical
    adjacent lines (nothing to translate: a bare "Hello", a read-out number) into one
    turn instead of two. A trailing native line with no pair keeps its text in `src`
    with en empty rather than dropping it."""
    out, i = [], 0
    while i < len(lines):
        cur = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        same_turn = nxt and nxt["speaker"] == cur["speaker"] and nxt["t"] == cur["t"]
        if same_turn and nxt["text"] == cur["text"]:
            out.append({"t": cur["t"], "speaker": cur["speaker"], "src": "", "en": cur["text"]})
            i += 2
        elif cur["native"] and same_turn and not nxt["native"]:
            out.append({"t": cur["t"], "speaker": cur["speaker"], "src": cur["text"], "en": nxt["text"]})
            i += 2
        elif cur["native"]:
            out.append({"t": cur["t"], "speaker": cur["speaker"], "src": cur["text"], "en": ""})
            i += 1
        else:
            out.append({"t": cur["t"], "speaker": cur["speaker"], "src": "", "en": cur["text"]})
            i += 1
    return out


def make_draft(audio_bytes, mime_type, lang, model=DEFAULT_MODEL):
    """audio_bytes -> {lang, turns:[{t,speaker,src,en}]}, plus the raw Gemini text
    (kept alongside the draft so a human can spot-check it against the audio)."""
    raw = call_gemini(audio_bytes, mime_type, model)
    lines = parse_gemini_lines(raw)
    if not lines:
        raise RuntimeError("Gemini's output didn't parse into any turns -- check the raw response")
    return {"lang": lang, "turns": merge_bilingual_turns(lines)}, raw


def transcribe_call(audio_bytes, mime_type, duration_seconds, model=DEFAULT_MODEL):
    """Live-pipeline entry point: audio -> turns in the SAME shape runner.transcribe_only
    produces ({"speaker_raw","speaker","start","end","text","text_translated"}), so the
    rest of the pipeline (stats, summary, analytics, the API response, rhymecall's
    original/translated toggle) needs no special-casing for which engine ran. `text` is
    the ORIGINAL spoken-language line (native script) to match the existing contract;
    `text_translated` is the English line -- left empty for a turn that was already
    English (nothing to translate), same as the existing translate stage's behavior.
    No end timestamp from Gemini -- each turn's end is the next turn's start, or the
    call's total duration for the last turn.

    max_retries=1 (no retry): every reservation from gemini_quota.try_reserve() must
    cost exactly one real request against Google's quota, not more. The default
    call_gemini() retries on 429/503 with backoff -- fine for the low-volume, human-
    waiting /gemini-draft page, but WRONG here: a 429 means we're already rate-limited,
    so retrying just burns additional real quota invisible to our daily counter (this
    is exactly how real traffic pushed Google's actual RPD to 452 against our
    configured cap of 450). Fail fast instead -- jobs.py's fallback to Whisper is
    already the correct recovery path, no need to retry Gemini first."""
    raw = call_gemini(audio_bytes, mime_type, model, prompt=GENERAL_PROMPT, max_retries=1)
    lines = parse_gemini_lines(raw, native_re=NON_LATIN_RE)
    if not lines:
        raise RuntimeError("Gemini's output didn't parse into any turns -- check the raw response")
    merged = merge_bilingual_turns(lines)
    turns = []
    for m in merged:
        speaker = "Agent" if m["speaker"] == "agent" else "Customer"
        text = m["src"] or m["en"]              # original-language line; English if already English
        translated = m["en"] if m["src"] else ""  # only set when a real translation happened
        if text:
            turns.append({"speaker_raw": speaker, "speaker": speaker, "start": m["t"],
                          "text": text, "text_translated": translated})
    for i, t in enumerate(turns):
        t["end"] = turns[i + 1]["start"] if i + 1 < len(turns) else duration_seconds
    return turns, raw
