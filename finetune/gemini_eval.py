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
import argparse, json, os
from pathlib import Path

import build_dataset as bd   # reuses the SAME parse_turns/ref_text our real pipeline uses
from gemini_client import call_gemini, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out" / "gemini"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "dataset.json"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ids", default="", help="comma-sep call ids to run (subset); blank = all")
    args = ap.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY in the environment first (export GEMINI_API_KEY=...)")

    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads(Path(args.data).read_text(encoding="utf-8"))
          if e.get("audio") and e.get("ref_en") and (not only or e["id"] in only)]
    if not ds:
        raise SystemExit("No dataset entries with both audio and a human ref_en found.")

    import sacrebleu
    hyps, refs, rows = [], [], []
    print(f"\n=== gemini model: {args.model}  ({len(ds)} calls) ===", flush=True)
    for e in ds:
        raw_fp = OUT / f"{e['id']}.raw.txt"
        try:
            raw = raw_fp.read_text(encoding="utf-8") if raw_fp.exists() else call_gemini(e["audio"], args.model)
            if not raw_fp.exists():
                raw_fp.write_text(raw, encoding="utf-8")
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
         "per_call": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
