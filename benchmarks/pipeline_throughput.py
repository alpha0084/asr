"""Full-pipeline throughput + concurrency harness (review §8).

Measures COMPLETE V2 processing (ingest→diarize→LID→chunk→ASR→translate→roles→stats), not ASR
inference alone, so translation / diarization / model-residency / concurrency bottlenecks show up in
real measurements. Box-only (needs real models); never auto-runs — requires explicit args.

Usage (on the box, off-peak, with approval):
    python -m benchmarks.pipeline_throughput --manifest calls.json --concurrency 1,2,4 --limit 10

manifest: JSON list of {"path": "...wav", "language": "ml"|null}. Reports, per concurrency level:
  wall time, jobs/min, per-STAGE p50/p95 (from each result's `performance`), end-to-end p50/p95,
  mean RTF (proc_s / audio_s), peak VRAM, and the slowest stage (the bottleneck) — plus a note on
  whether throughput scales with concurrency (if not, the GPU/model-residency is the limiter).

Does NOT touch the live queue or production; it calls the pipeline directly on the given files.
"""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def _pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return round(xs[k], 2)


def _run_one(item):
    from backend.pipeline import runner_v2
    t0 = time.monotonic()
    res = runner_v2.transcribe_only_v2(item["path"], language=item.get("language"))
    wall = time.monotonic() - t0
    # Consume the ACTUAL V2 `performance` shape (backend/infrastructure/perf.py): per-stage keys end
    # with "Ms", plus totalProcessingMs / peakGpuMemoryMb / realTimeFactor. The Box's live throughput
    # script is authoritative; this mirrors the same fields, not a parallel metric set.
    perf = (res or {}).get("performance", {}) or {}
    stages = {k[:-2]: v for k, v in perf.items()
              if k.endswith("Ms") and k != "totalProcessingMs"}
    return {"wall": wall, "stages": stages,
            "total_ms": perf.get("totalProcessingMs"),
            "rtf": perf.get("realTimeFactor"),
            "peak_vram_mb": perf.get("peakGpuMemoryMb")}


def _level(items, concurrency):
    t0 = time.monotonic()
    out = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for r in ex.map(_run_one, items):
            out.append(r)
    wall = time.monotonic() - t0
    stage_names = sorted({s for r in out for s in (r["stages"] or {})})
    stage_p95 = {s: _pct([r["stages"].get(s) for r in out], 95) for s in stage_names}
    rtf = [r["rtf"] for r in out if r.get("rtf")]
    bottleneck = max(stage_p95.items(), key=lambda kv: (kv[1] or 0), default=(None, None))
    return {
        "concurrency": concurrency, "jobs": len(out), "wall_s": round(wall, 1),
        "jobs_per_min": round(len(out) / wall * 60, 1) if wall else None,
        "end2end_p50_s": _pct([r["wall"] for r in out], 50),
        "end2end_p95_s": _pct([r["wall"] for r in out], 95),
        "stage_p95_ms": stage_p95, "bottleneck_stage": bottleneck[0],
        "rtf_mean": round(statistics.mean(rtf), 3) if rtf else None,
        "peak_vram_mb": max((r["peak_vram_mb"] or 0) for r in out) if out else None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSON list of {path, language}")
    ap.add_argument("--concurrency", default="1", help="comma list, e.g. 1,2,4")
    ap.add_argument("--limit", type=int, default=0, help="cap jobs per level (0 = all)")
    args = ap.parse_args(argv)

    items = json.load(open(args.manifest))
    if args.limit:
        items = items[:args.limit]
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    print(f"pipeline throughput: {len(items)} jobs × concurrency {levels}")
    results = []
    for c in levels:
        r = _level(items, c)
        results.append(r)
        print(json.dumps(r, indent=2))
    # scaling note: did throughput rise with concurrency? if flat → GPU/residency is the limiter.
    if len(results) >= 2:
        base, top = results[0]["jobs_per_min"], results[-1]["jobs_per_min"]
        if base and top:
            scale = round(top / base, 2)
            print(f"scaling {levels[0]}→{levels[-1]}×: throughput ×{scale} "
                  f"({'scales' if scale > 1.5 else 'FLAT → GPU/model-residency bound'})")
    return results


if __name__ == "__main__":
    sys.exit(0 if main() else 0)
