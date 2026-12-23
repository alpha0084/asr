# PRODUCTION_ROLLOUT

V2 ships dark and is promoted only on evidence (spec §40). No step activates V2 for live traffic without explicit approval.

1. **Dev validation** — run `runner_v2` on 2-3 real calls in the isolated `app-v2` container; confirm native-script output, roles, timestamps, perf, no crashes.
2. **Offline benchmark** — Experiment B (engine-level, `benchmarks/asr_bench.py`) + `benchmarks/pipeline_bench.py` (end-to-end) on the 56-call dev set; native WER/CER + translation chrF/BLEU; compare to V1/production numbers. Fill `BENCHMARK_RESULTS.md`.
3. **Shadow mode** — set `ASR_SHADOW_MODE=true`; the (approved) one-line hook in `jobs.py` calls `shadow.run_shadow(src, work_id)` AFTER the V1 result is saved+webhooked. V2 writes to `data/_shadow_v2/` only — no customer webhook, no result overwrite, errors swallowed. Watch GPU contention and queue depth.
4. **Canary** — `ASR_V2_ENABLED=true` + a small `ASR_V2_PERCENT` of eligible jobs (integration TBD) actually return V2 results. Monitor accuracy, failure/fallback rate, latency, queue depth, VRAM.
5. **Gradual** — raise the percentage only after reviewing canary metrics.
6. **Rollback** — see ROLLBACK_GUIDE.md.

**Gates:** each step needs sign-off; model downloads, DB-contract changes, and any live-routing change are explicit-approval. Final routing policy is set by benchmarks, not the candidate table.
