# BENCHMARK_RESULTS

**Template — fill with ACTUAL measured numbers from the box. Do not populate from assumptions.**
Source: `benchmarks/out/experiment_b.{json,csv,md}` (Experiment B) and `benchmarks/out/pipeline_bench.{json,md}` (end-to-end).

## Experiment B — ASR engines, identical chunks, denoise OFF, Gemini OFF, no fallback/retry
Dataset: 56-call Malayalam dev set (52 with native refs). Translation held constant (Qwen) for the English section.

### Native ASR (vs Malayalam references, 52 calls)
| engine | mode | raw WER | raw CER | norm WER | norm CER | empty | failed | repetitive |
|---|---|---|---|---|---|---|---|---|
| whisper_turbo | forced ml | | | | | | | |
| whisper_turbo | auto | | | | | | | |
| whisper_large_v3 | forced ml | | | | | | | |
| whisper_large_v3 | auto | | | | | | | |
| indic_core | forced ml | | | | | | | |
| indic_core | auto | | | | | | | |

### Downstream translation (native → Qwen → English, vs ref_en, 56 calls)
| engine | mode | chrF | BLEU | windows_missing |
|---|---|---|---|---|
| … | | | | |

### Performance
| engine | cold load s | warm p50 s | warm p95 s | RTF | VRAM load footprint MB |
|---|---|---|---|---|---|

## End-to-end (pipeline_bench) — V2 vs V1/production
| pipeline | corpus chrF | corpus BLEU | mean s/call | notes |
|---|---|---|---|---|
| V2 | | | | |
| V1/prod | | | | (V1 needs DB; else compare to recorded prod results) |

## Representative failure cases (spec §12)
_fill 5-10: Malayalam word errors, transliterated English, missing/hallucinated/repeated, wrong numbers/names, LID misfires, short-chunk / overlap errors — with origin (ASR vs preprocessing vs LID vs translation)._

## Verdict
_Does Core beat Whisper on our calls, in which mode, by how much? Recommended routing + next steps — evidence-based only._
