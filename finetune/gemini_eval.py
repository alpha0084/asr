"""Validation eval: is Gemini a good DRAFT generator for QC auditors transcribing calls?

Sends each call's audio straight to the Gemini API with a strict bilingual-verbatim
prompt, asking for EXACTLY our target transcript format (see the Call Transcriber tool
and Call Transcription Guidelines). Scores the extracted English against the existing
hand-written reference (finetune/data/dataset.json) with BLEU + chrF, same metric and
style as translate_eval.py -- so the number is directly comparable to our Whisper /
IndicConformer baselines.

This does NOT replace a human: Gemini is known to occasionally invent plausible-sounding
sentences on longer audio (undetectable by score alone), so a manual listen-through of a
few raw outputs is required before trusting this at volume -- see the raw .txt files this
writes under finetune/out/gemini/<id>.raw.txt.

Needs GEMINI_API_KEY in the environment. Get one free at https://aistudio.google.com
(click "Get API key"). Never hardcode it; never commit it.

RESUMABLE: every call's raw Gemini response is cached to finetune/out/gemini/<id>.raw.txt
and reused if present -- a killed run just continues.
"""
import argparse, base64, json, os, time, urllib.request, urllib.error
from pathlib import Path

import build_dataset as bd   # reuses the SAME parse_turns/ref_text our real pipeline uses

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out" / "gemini"
OUT.mkdir(parents=True, exist_ok=True)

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


def call_gemini(audio_path, model, max_retries=5):
    data = Path(audio_path).read_bytes()
    if len(data) > MAX_INLINE_MB * 1024 * 1024:
        raise ValueError(f"{audio_path} is over {MAX_INLINE_MB}MB -- too big for inline base64")
    b64 = base64.b64encode(data).decode()
    body = json.dumps({
        "model": model,
        "input": [{"type": "text", "text": PROMPT},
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
    text = "".join(
        step.get("content", [{}])[0].get("text", "")
        for step in resp.get("steps", []) if step.get("type") == "model_output"
    )
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "dataset.json"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ids", default="", help="comma-sep call ids to run (subset); blank = all")
    args = ap.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY in the environment first (export GEMINI_API_KEY=...)")

    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads(Path(args.data).read_text())
          if e.get("audio") and e.get("ref_en") and (not only or e["id"] in only)]
    if not ds:
        raise SystemExit("No dataset entries with both audio and a human ref_en found.")

    import sacrebleu
    hyps, refs, rows = [], [], []
    print(f"\n=== gemini model: {args.model}  ({len(ds)} calls) ===", flush=True)
    for e in ds:
        raw_fp = OUT / f"{e['id']}.raw.txt"
        try:
            raw = raw_fp.read_text() if raw_fp.exists() else call_gemini(e["audio"], args.model)
            if not raw_fp.exists():
                raw_fp.write_text(raw)
        except Exception as ex:
            print(f"  {e['id']:20} ERROR: {type(ex).__name__}: {str(ex)[:150]}", flush=True)
            continue

        # same parser our real pipeline uses -- if this comes back 0 turns, the FORMAT
        # failed, not just the content; that's as important a signal as the score.
        turns = bd.parse_turns([ln for ln in raw.splitlines() if ln.strip()])
        hyp = bd.ref_text(turns) if turns else ""
        if not hyp:
            print(f"  {e['id']:20} FORMAT MISMATCH -- 0 turns parsed from Gemini output "
                  f"(raw saved to {raw_fp.name})", flush=True)
            continue

        ref = e["ref_en"]
        b = sacrebleu.sentence_bleu(hyp, [ref]).score
        c = sacrebleu.sentence_chrf(hyp, [ref]).score
        rows.append({"id": e["id"], "bleu": round(b, 1), "chrf": round(c, 1),
                     "turns": len(turns), "hyp_chars": len(hyp), "ref_chars": len(ref)})
        hyps.append(hyp); refs.append(ref)
        print(f"  {e['id']:20} BLEU={b:5.1f}  chrF={c:5.1f}  turns={len(turns):3d}  "
              f"hyp_chars={len(hyp):5d}", flush=True)

    if not hyps:
        raise SystemExit("\nNo scoreable results -- check the raw .txt files under finetune/out/gemini/")

    cB = sacrebleu.corpus_bleu(hyps, [refs]).score
    cC = sacrebleu.corpus_chrf(hyps, [refs]).score
    print(f"\n[gemini:{args.model}] CORPUS  BLEU={cB:.1f}  chrF={cC:.1f}  ({len(hyps)} calls)", flush=True)
    print(f"\nNow manually listen to 1-2 calls and compare against their "
          f"finetune/out/gemini/<id>.raw.txt -- check nothing was invented or dropped.")
    (OUT / "results.json").write_text(json.dumps(
        {"model": args.model, "corpus": {"bleu": round(cB, 1), "chrf": round(cC, 1)},
         "per_call": rows}, indent=2))


if __name__ == "__main__":
    main()
