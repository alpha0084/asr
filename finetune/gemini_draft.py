"""Generate a draft transcript (Call Transcriber tool format) for NEW, untranscribed calls.

Sends each audio file to Gemini with the same validated bilingual-verbatim prompt as
gemini_eval.py, parses the response with build_dataset's own parser, and writes a
<name>.draft.json the tool's own "Draft" button loads directly -- the QC auditor opens
the call's audio + this draft, and corrects it instead of transcribing from zero.

The Gemini API key NEVER goes near the browser/tool -- it only runs here, server-side.

Needs GEMINI_API_KEY in the environment. Get one free at https://aistudio.google.com.

Usage:
  python finetune/gemini_draft.py path/to/Malayalam_Call_014.mp3
  python finetune/gemini_draft.py path/to/folder_of_calls/        # every audio file in it
  python finetune/gemini_draft.py ... --out D:\\drafts --lang ml --force

RESUMABLE: skips any audio file that already has a <name>.draft.json next to it (or in
--out), unless --force.
"""
import argparse, json, re
from pathlib import Path

import build_dataset as bd
from gemini_client import call_gemini, DEFAULT_MODEL

AUDIO_EXT = {".mp3", ".mpeg", ".wav", ".m4a", ".ogg", ".opus", ".aac", ".flac"}


LINE_RE = re.compile(r"^\s*\[?\s*(\d{1,2}):(\d{2})\s*\]?\s*(Agent|Customer)\b[^:]*:\s*(.+?)\s*$", re.I)
MALAYALAM_RE = re.compile(r"[ഀ-ൿ]")   # Malayalam Unicode block


def parse_gemini_lines(raw):
    """Our own parser for Gemini's output -- deliberately does NOT trust the exact
    "(Malayalam)"/"(English)" tag wording, because Gemini doesn't always include it
    even when told to (observed: a whole call came back as plain "Agent: <text>" twice
    per turn, no tag at all). Instead each line is classified by whether its TEXT
    actually contains Malayalam script -- that can't be wrong regardless of what the
    model wrote as a label."""
    out = []
    for ln in raw.splitlines():
        m = LINE_RE.match(ln)
        if not m:
            continue
        mm, ss, spk, text = m.groups()
        out.append({"t": int(mm) * 60 + int(ss), "speaker": "agent" if spk.lower() == "agent" else "customer",
                    "text": text.strip(), "native": bool(MALAYALAM_RE.search(text))})
    return out


def merge_bilingual_turns(lines):
    """Pairs a native (Malayalam-script) line with the next line IF that next line is
    NOT native, same speaker, same timestamp -- that's a translation pair. An English-only
    turn (no native line at all, e.g. a bare "Hello"/a read-out phone number where there's
    nothing to translate) is kept as one turn with src empty. A trailing native line with
    no pair keeps its text in `src` with en empty, so nothing is silently dropped -- it
    shows up as "Empty English" in the tool instead, which is the right place to notice it."""
    out, i = [], 0
    while i < len(lines):
        cur = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        same_turn = nxt and nxt["speaker"] == cur["speaker"] and nxt["t"] == cur["t"]
        if same_turn and nxt["text"] == cur["text"]:
            # nothing to translate (a bare "Hello", a read-out number) -- both lines
            # identical; one turn, not two.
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


def call_number(audio, fallback):
    """An explicit "Call N" in the parent folder name is the most reliable signal (the
    drive-drop per-call-folder layout, "Call 1/<uuid>.mp3") -- checked FIRST, because a
    UUID filename's own trailing hex digits would otherwise be mistaken for the call
    number. Falls back to a trailing number in the filename itself ("..._007"), then to
    the fallback (the file's position in this batch)."""
    m = re.search(r"call\s*0*(\d+)", audio.parent.name, re.I)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s*$", audio.stem)
    if m:
        return int(m.group(1))
    return fallback


def make_draft(audio, model, lang_override=None, call_override=None, fallback_call=1):
    raw = call_gemini(str(audio), model)
    lines = parse_gemini_lines(raw)
    if not lines:
        raise RuntimeError("Gemini's output didn't parse into any turns -- check the raw "
                            "response (format mismatch, not a content problem)")
    turns = merge_bilingual_turns(lines)
    lang = lang_override or bd.lang_from_path(Path(audio), Path(audio).parent) or "ml"
    call = call_override or call_number(Path(audio), fallback_call)
    return {"lang": lang, "call": call, "audio": Path(audio).name, "turns": turns}, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="an audio file, or a folder of audio files")
    ap.add_argument("--out", default="", help="output dir for .draft.json (default: next to the audio)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--lang", default="", help="override language code (ml/ta/te/hi/ar/en)")
    ap.add_argument("--call", type=int, default=0, help="override call number (single-file use)")
    ap.add_argument("--force", action="store_true", help="regenerate even if a draft already exists")
    args = ap.parse_args()

    src = Path(args.input)
    # recursive: handles both flat folders of audio AND one-audio-per-call-subfolder
    # layouts (e.g. drive-drop/malayalam/Call 1/<uuid>.mp3, Call 2/..., Call 4 w/ no audio)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in AUDIO_EXT) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"No audio files found at {src}")
    outdir = Path(args.out) if args.out else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)

    for i, audio in enumerate(files, start=1):
        dest = (outdir or audio.parent) / f"{audio.stem}.draft.json"
        raw_dest = (outdir or audio.parent) / f"{audio.stem}.draft.raw.txt"
        if dest.exists() and not args.force:
            print(f"  {audio.name:35} skip (draft exists -- use --force to regenerate)")
            continue
        try:
            draft, raw = make_draft(audio, args.model, args.lang or None, args.call or None, fallback_call=i)
        except Exception as ex:
            print(f"  {audio.name:35} ERROR: {type(ex).__name__}: {str(ex)[:150]}")
            continue
        dest.write_text(json.dumps(draft, indent=2, ensure_ascii=False), encoding="utf-8")
        raw_dest.write_text(raw, encoding="utf-8")
        print(f"  {audio.name:35} -> {dest.name}  ({len(draft['turns'])} turns, lang={draft['lang']}, "
              f"call={draft['call']})")

    print("\nHand the auditor BOTH files per call: the audio, and its matching .draft.json "
          "(load audio with 'Audio', then the draft with 'Draft' in the tool).")


if __name__ == "__main__":
    main()
