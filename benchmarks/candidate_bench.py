"""Phase-8 — A-E candidate comparison for the Playground Accuracy Restoration.

Runs the SAME dataset through the full V2 pipeline under each selectable configuration and reports the
accuracy metrics side-by-side so a default change is justified by real audio, not assumption. The five
arms (config.candidate_config):

    A  speaker_v2 + speechbrain + qwen      (= current deployed default — the baseline)
    B  speaker_v2 + core       + qwen       (LID backend swap only)
    C  playground + speechbrain + qwen      (chunking swap only)
    D  playground + core       + qwen       (chunking + LID)
    E  playground + core       + indictrans2 (chunking + LID + translator)

Each arm reuses benchmarks.pipeline_bench.run_v2 (identical chrF/BLEU + Malayalam-safe native WER/CER
scoring and provenance). GPU WORKLOAD — run ONLY on the Box, inside the isolated V2 container, after
the operator approves it. IndicTrans2 (arm E) additionally needs INDICTRANS2_SIDECAR_URL pointing at the
tf-4.x sidecar; if unset, arm E is SKIPPED (logged), never silently treated as Qwen.

    python -m benchmarks.candidate_bench --data /data/dataset.json --translate
    python -m benchmarks.candidate_bench --data /data/dataset.json --translate --arms A,C,D

Writes benchmarks/out/candidate_bench.{json,md}. Defaults are NOT changed by this script — it only sets
config.V2_CANDIDATE per run and restores it afterwards.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = ["A", "B", "C", "D", "E"]


def _arm_needs_sidecar(cfg):
    return cfg["translator"] == "indictrans2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--arms", default=",".join(ARMS), help="comma list, subset of A,B,C,D,E")
    ap.add_argument("--translate", action="store_true")
    args = ap.parse_args()

    import os
    from backend import config
    from backend.engines.translation.indictrans2 import IndicTrans2Translator
    from .pipeline_bench import run_v2

    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads(Path(args.data).read_text())
          if e.get("audio") and (not only or e["id"] in only)]
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    print(f"A-E candidate bench: {len(ds)} calls | arms={arms}", flush=True)

    saved = config.V2_CANDIDATE
    results = {}
    try:
        for arm in arms:
            config.V2_CANDIDATE = arm                       # selects the arm for candidate_config()
            cfg = config.candidate_config()
            if _arm_needs_sidecar(cfg) and not IndicTrans2Translator()._endpoint:
                print(f"  arm {arm}: SKIPPED (INDICTRANS2_SIDECAR_URL unset — not substituting Qwen)", flush=True)
                results[arm] = {"config": cfg, "skipped": "indictrans2_sidecar_unset"}
                continue
            print(f"\n=== arm {arm}: {cfg} ===", flush=True)
            r = run_v2(ds, args.translate)
            results[arm] = {"config": cfg, "corpus": r["corpus"], "per_call": r["per_call"]}
    finally:
        config.V2_CANDIDATE = saved                         # never leave a non-default selection behind

    (OUT / "candidate_bench.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    # side-by-side table (baseline A first); "-" where an arm was skipped or a metric is unavailable
    hdr = "| arm | chunk | lid | translator | chrF | BLEU | native WER (clean) | failures |"
    sep = "|---|---|---|---|---|---|---|---|"
    lines = ["# A-E candidate benchmark\n", hdr, sep]
    for arm in arms:
        a = results.get(arm, {})
        c = a.get("config", {})
        if "skipped" in a:
            lines.append(f"| {arm} | {c.get('chunk_mode','?')} | {c.get('lid_backend','?')} | "
                         f"{c.get('translator','?')} | SKIPPED ({a['skipped']}) | - | - | - |")
            continue
        cp = a.get("corpus", {})
        nw = (cp.get("native_clean") or {}).get("wer", "-")
        lines.append(f"| {arm} | {c['chunk_mode']} | {c['lid_backend']} | {c['translator']} | "
                     f"{cp.get('translation_chrf','-')} | {cp.get('translation_bleu','-')} | {nw} | "
                     f"{cp.get('failures','-')} |")
    lines += ["\nBaseline = arm A (current deployed default). A default change requires arm X to beat A on",
              "BOTH translation chrF and native WER on the clean cohort, with no failure regression.",
              "Core LID (B/D) must be scrutinised on Hindi/Telugu — the RCA warns it can be weaker there."]
    (OUT / "candidate_bench.md").write_text("\n".join(lines) + "\n")
    print(f"\nreports -> {OUT}/candidate_bench.{{json,md}}", flush=True)


if __name__ == "__main__":
    main()
