"""Phase-8 — TRANSLATION-ONLY evaluation (approved): translate already-produced NATIVE transcripts with a
chosen engine and score English vs ref_en. Isolates translation quality and avoids holding the ASR model
and the translator in GPU memory at once (arm E's residency problem). Input is a prior arm's saved native
output — typically arm D — so Qwen and IndicTrans2 run over IDENTICAL native text + chunks.

    # transcripts.json: [{"id","ref_en"?, "turns":[{"text": <native>, "language": "ml"}, ...]}]
    python -m benchmarks.translate_only --data transcripts.json --engine qwen
    python -m benchmarks.translate_only --data transcripts.json --engine indictrans2   # needs the sidecar URL

NOT proof of integrated production readiness — it validates translation ONLY, on frozen native input.
Writes benchmarks/out/translate_only.{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OUT.mkdir(parents=True, exist_ok=True)


def _translate_call(turns, engine):
    """Translate one call's native turns → list of English strings (index-aligned). Reuses the REAL
    translation router + the shared quality gate, so this scores exactly what the pipeline would deliver."""
    from backend.engines.translation.base import TranslationItem
    from backend.engines.translation.router import translate_items
    items, idx = [], []
    for i, t in enumerate(turns):
        # N5: a saved (corrected-V2) result keeps NATIVE in text_native and English in text — translate the
        # NATIVE, never the already-English `text`. Fall back to text only when no native field exists.
        txt = (t.get("text_native") or t.get("text") or "").strip()
        if txt:
            items.append(TranslationItem(i=len(items), text=txt,
                                         src_lang=(t.get("language") or "ml")))
            idx.append(i)
    if not items:
        return [""] * len(turns), {"required": 0, "resolved": 0}
    overrides = {"_default": "indictrans2"} if engine == "indictrans2" else None
    out = {o.i: o for o in translate_items(items, tgt_lang="en", overrides=overrides)}
    english = [""] * len(turns)
    resolved = 0
    for j, ti in enumerate(idx):
        o = out.get(j)
        txt = (o.text if o else "") or ""
        unresolved = bool(o and any("unresolved" in w for w in (o.warnings or [])))
        english[ti] = txt
        if txt.strip() and not unresolved:
            resolved += 1
    return english, {"required": len(items), "resolved": resolved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--engine", choices=["qwen", "indictrans2"], default="qwen")
    args = ap.parse_args()

    import sacrebleu
    ds = json.loads(Path(args.data).read_text())
    rows, hyps, refs = [], [], []
    for e in ds:
        english, info = _translate_call(e.get("turns") or [], args.engine)
        hyp = " ".join(x for x in english if x).strip()
        row = {"id": e.get("id"), "required": info["required"], "resolved": info["resolved"],
               "missing": info["required"] - info["resolved"]}
        if e.get("ref_en"):
            row["chrf"] = round(sacrebleu.sentence_chrf(hyp, [e["ref_en"]]).score, 1)
            hyps.append(hyp); refs.append(e["ref_en"])
        rows.append(row)
        print(f"  {row['id']:14} resolved={info['resolved']}/{info['required']} chrf={row.get('chrf','-')}",
              flush=True)

    corpus = {}
    if hyps:
        corpus["chrf"] = round(sacrebleu.corpus_chrf(hyps, [refs]).score, 1)
        corpus["bleu"] = round(sacrebleu.corpus_bleu(hyps, [refs]).score, 1)
    corpus["calls"] = len(rows)
    result = {"engine": args.engine, "note": "translation-only — NOT integrated-readiness proof",
              "corpus": corpus, "per_call": rows}
    # N5: per-engine output files so a qwen run and an indictrans2 run don't overwrite each other.
    stem = f"translate_only_{args.engine}"
    (OUT / f"{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (OUT / f"{stem}.md").write_text(
        f"# Translation-only ({args.engine})\n\ncorpus: {corpus}\n\n"
        f"Native input frozen from a prior arm; translation quality ONLY. Not production-readiness.\n")
    print(f"\nreports -> {OUT}/{stem}.{{json,md}}", flush=True)


if __name__ == "__main__":
    main()
