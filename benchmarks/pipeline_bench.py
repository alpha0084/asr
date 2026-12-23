"""Phase-8 — end-to-end V1-vs-V2 pipeline comparison on identical recordings (spec §33 C/D).

Runs each recording through the full V2 pipeline (runner_v2) and scores the English output
against ref_en (chrF/BLEU) and, if ref_native exists, native WER/CER of the assembled
transcript. Optionally runs V1 (runner.transcribe_only) for a side-by-side — but V1 reads
settings from Postgres, so V1 mode only works where a DB is reachable; otherwise pass
--v2-only (the usual case in the isolated V2 container) and compare against the Experiment-B
engine numbers / the recorded V1 production results instead.

    python -m benchmarks.pipeline_bench --data /data/dataset.json --v2-only --translate

Writes benchmarks/out/pipeline_bench.{json,md}. Gemini stays OFF (GEMINI_ROUTING_MODE=disabled).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OUT.mkdir(parents=True, exist_ok=True)


def _wer_cer(ref, hyp):
    from jiwer import cer, wer
    return round(wer(ref, hyp) * 100, 2), round(cer(ref, hyp) * 100, 2)


def _native_ref(e):
    # assemble call-level native reference from turn-level Malayalam lines if present
    return e.get("ref_native") or e.get("native") or e.get("ref_ml")


def run_v2(ds, translate):
    import sacrebleu
    from backend.pipeline.runner_v2 import transcribe_only_v2
    rows, en_hyps, en_refs = [], [], []
    for e in ds:
        t0 = time.time()
        try:
            res = transcribe_only_v2(e["audio"], language=None, target_language="English" if translate else None)
        except Exception as ex:
            rows.append({"id": e["id"], "error": f"{type(ex).__name__}: {str(ex)[:120]}"})
            continue
        secs = round(time.time() - t0, 1)
        turns = res.get("turns", [])
        row = {"id": e["id"], "elapsed_s": secs, "language": res.get("language"),
               "n_turns": len(turns),
               "roles": res.get("roles", {}),
               "role_assignment_source": res.get("role_assignment_source"),
               "quality_warning_turns": sum(1 for t in turns if t.get("quality_warnings")),
               "quality_warnings": sorted({w for t in turns for w in t.get("quality_warnings", [])}),
               "model_attempts": res.get("model_attempts", []),
               "performance": res.get("performance", {}),
               "gemini": res.get("gemini_decision", {})}
        if translate and e.get("ref_en"):
            hyp = res.get("full_text_translated", "")
            row["chrf"] = round(sacrebleu.sentence_chrf(hyp, [e["ref_en"]]).score, 1)
            en_hyps.append(hyp); en_refs.append(e["ref_en"])
        nref = _native_ref(e)
        if nref:
            w, c = _wer_cer(nref, res.get("full_text", ""))
            row["native_wer"], row["native_cer"] = w, c
        rows.append(row)
        print(f"  {e['id']:14} {secs:6.1f}s turns={row['n_turns']} chrf={row.get('chrf','-')}", flush=True)
    corpus = {}
    if en_hyps:
        corpus["chrf"] = round(sacrebleu.corpus_chrf(en_hyps, [en_refs]).score, 1)
        corpus["bleu"] = round(sacrebleu.corpus_bleu(en_hyps, [en_refs]).score, 1)
    return {"pipeline": "v2", "corpus": corpus, "per_call": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--v2-only", action="store_true")
    ap.add_argument("--translate", action="store_true")
    args = ap.parse_args()

    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads(Path(args.data).read_text())
          if e.get("audio") and (not only or e["id"] in only)]
    print(f"V1-vs-V2 pipeline bench: {len(ds)} calls | v2_only={args.v2_only}", flush=True)

    results = {"v2": run_v2(ds, args.translate)}
    if not args.v2_only:
        try:
            from backend.pipeline import runner as v1
            import sacrebleu
            rows, hyps, refs = [], [], []
            for e in ds:
                try:
                    r = v1.transcribe_only(e["audio"], target_language="English" if args.translate else None)
                except Exception as ex:
                    rows.append({"id": e["id"], "error": f"{type(ex).__name__}: {str(ex)[:120]}"}); continue
                hyp = r.get("full_text_translated", "")
                row = {"id": e["id"]}
                if args.translate and e.get("ref_en"):
                    row["chrf"] = round(sacrebleu.sentence_chrf(hyp, [e["ref_en"]]).score, 1)
                    hyps.append(hyp); refs.append(e["ref_en"])
                rows.append(row)
            results["v1"] = {"pipeline": "v1",
                             "corpus": {"chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 1)} if hyps else {},
                             "per_call": rows}
        except Exception as ex:
            results["v1_error"] = f"{type(ex).__name__}: {ex} (V1 needs a DB; use --v2-only)"

    (OUT / "pipeline_bench.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    md = ["# V1-vs-V2 pipeline benchmark\n",
          f"V2 corpus: {results['v2']['corpus']}"]
    if "v1" in results:
        md.append(f"V1 corpus: {results['v1']['corpus']}")
    (OUT / "pipeline_bench.md").write_text("\n".join(md) + "\n")
    print(f"\nreports -> {OUT}/pipeline_bench.{{json,md}}", flush=True)


if __name__ == "__main__":
    main()
