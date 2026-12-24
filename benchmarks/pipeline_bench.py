"""Phase-8 — end-to-end V1-vs-V2 pipeline comparison on identical recordings (spec §33 C/D).

Runs each recording through the full V2 pipeline (runner_v2) and scores the English output
against ref_en (chrF/BLEU) and, if ref_native exists, native WER/CER of the assembled
transcript. Optionally runs V1 (runner.transcribe_only) for a side-by-side — but V1 reads
settings from Postgres, so V1 mode only works where a DB is reachable; otherwise pass
--v2-only (the usual case in the isolated V2 container) and compare against the Experiment-B
engine numbers / the recorded V1 production results instead.

    python -m benchmarks.pipeline_bench --data /data/dataset.json --v2-only --translate

Writes benchmarks/out/pipeline_bench.{json,md}. V2 is fully self-hosted (no cloud path).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OUT.mkdir(parents=True, exist_ok=True)


from .metrics import file_sha256, norm, wer_cer   # single Malayalam-safe scoring (shared)


def _native_ref(e):
    # call-level native reference from turn-level Malayalam lines if present
    return e.get("ref_native") or e.get("native") or e.get("ref_ml")


def _engines_used(res):
    return sorted({t.get("asr_engine") for t in res.get("turns", []) if t.get("asr_engine")})


def run_v2(ds, translate):
    import sacrebleu
    from backend.pipeline.runner_v2 import transcribe_only_v2
    rows = []
    # cohorts kept separate: clean native refs are the PRIMARY native-accuracy set; flagged
    # ones (ref_native_flagged=true) are reported but not mixed into the primary corpus.
    clean_r, clean_h, flag_r, flag_h = [], [], [], []
    en_hyps, en_refs = [], []
    failures = 0
    for e in ds:
        t0 = time.time()
        try:
            res = transcribe_only_v2(e["audio"], language=None,
                                     target_language="English" if translate else None)
        except Exception as ex:
            failures += 1
            rows.append({"id": e["id"], "status": "FAILED", "error": f"{type(ex).__name__}: {str(ex)[:160]}"})
            print(f"  {e['id']:14} FAILED {type(ex).__name__}", flush=True)
            continue
        secs = round(time.time() - t0, 1)
        turns = res.get("turns", [])
        row = {"id": e["id"], "status": "ok", "elapsed_s": secs, "language": res.get("language"),
               "n_turns": len(turns), "roles": res.get("roles", {}),
               "speaker_roles": res.get("speaker_roles", {}),
               "role_assignment_source": res.get("role_assignment_source"),
               "speaker_attribution_available": res.get("speaker_attribution_available"),
               "quality_warning_turns": sum(1 for t in turns if t.get("quality_warnings")),
               "quality_warnings": sorted({w for t in turns for w in t.get("quality_warnings", [])}),
               "warnings": res.get("warnings", []),
               "model_attempts": res.get("model_attempts", []),
               "performance": res.get("performance", {}),
               # provenance (reproducibility)
               "audio_sha256": file_sha256(e["audio"]),
               "engines_used": _engines_used(res),
               "effective_preprocessing": {"audio_cleanup": res.get("params", {}).get("audio_cleanup"),
                                           "filters": res.get("params", {}).get("audio_cleanup_filters")}}
        if translate and e.get("ref_en"):
            hyp = res.get("full_text_translated", "")
            row["chrf"] = round(sacrebleu.sentence_chrf(hyp, [e["ref_en"]]).score, 1)
            en_hyps.append(hyp); en_refs.append(e["ref_en"])
        nref = _native_ref(e)
        if nref:
            m = wer_cer(norm(nref), norm(res.get("full_text", "")))   # Malayalam-safe normalized
            row["native_wer"], row["native_cer"] = m["wer"], m["cer"]
            if e.get("ref_native_flagged"):
                flag_r.append(nref); flag_h.append(res.get("full_text", ""))
            else:
                clean_r.append(nref); clean_h.append(res.get("full_text", ""))
        rows.append(row)
        print(f"  {e['id']:14} {secs:6.1f}s turns={row['n_turns']} chrf={row.get('chrf','-')} "
              f"wer={row.get('native_wer','-')}", flush=True)

    def _corpus_wer(refs, hyps):
        if not refs:
            return None
        m = wer_cer(norm(" ".join(refs)), norm(" ".join(hyps)))
        return {"wer": m["wer"], "cer": m["cer"], "n": len(refs)}

    corpus = {}
    if en_hyps:
        corpus["translation_chrf"] = round(sacrebleu.corpus_chrf(en_hyps, [en_refs]).score, 1)
        corpus["translation_bleu"] = round(sacrebleu.corpus_bleu(en_hyps, [en_refs]).score, 1)
    corpus["native_clean"] = _corpus_wer(clean_r, clean_h)      # PRIMARY cohort (47 clean)
    corpus["native_flagged"] = _corpus_wer(flag_r, flag_h)      # reported separately (5 flagged)
    corpus["failures"] = failures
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
