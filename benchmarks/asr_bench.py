"""Phase-2 Experiment B — controlled ASR engine comparison (spec §8-§13).

Isolates the ASR variable: every engine runs transcribe-only on IDENTICAL audio with
IDENTICAL preprocessing (denoise OFF), NO router, NO fallback, NO retry, Gemini OFF.
Two result sections, kept separate (spec §10):

  NATIVE ASR  : engine native transcript vs a NATIVE-language reference (WER/CER) —
                computed ONLY if the dataset has native refs. We never invent them.
  TRANSLATION : engine native transcript -> held-constant Qwen (Option B) -> English,
                scored vs the English reference (chrF/BLEU). Translation is identical
                across engines, so the English delta reflects the ASR delta.

Engines run SEQUENTIALLY: load one, evaluate, unload + empty CUDA cache, next (spec §6).
Per (engine,mode,id) outputs are cached (raw native text preserved) so a run resumes.
Reuses the finetune eval metric (sacrebleu) + adds jiwer WER/CER.

    python -m benchmarks.asr_bench --data finetune/data/dataset.json \
        --engines whisper_turbo,whisper_large_v3,indic_core --modes forced,auto \
        --forced-lang ml --translate

Prereqs: V2 engine container (requirements-v2.txt), licensed HF_TOKEN, Ollama reachable
(for --translate), GEMINI_ROUTING_MODE=disabled.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from backend.engines.asr import indic_core, registry, whisper_engine  # noqa: E402,F401
from backend.engines.asr.base import TranscribeOptions  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OUT.mkdir(parents=True, exist_ok=True)

# Decoding params recorded into every report for reproducibility (spec §8).
DECODING = {"beam_size": 5, "word_timestamps": True, "vad_filter": True,
            "denoise": False, "task": "transcribe"}

_WORD = re.compile(r"\w+", re.UNICODE)


def _to_wav_array(src: str):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-i", str(src), "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _norm(s: str) -> str:
    """Light normalization for a second WER/CER figure: lowercase, strip punctuation,
    collapse whitespace. Script-agnostic (works for Latin + Indic). NOT a substitute for
    proper Indic text normalization — flagged as 'basic' in the report."""
    return " ".join(_WORD.findall((s or "").lower()))


def _repetitive(text: str) -> bool:
    """Heuristic repetition-hallucination flag: any 3-gram repeated >=4x back-to-back."""
    w = text.split()
    for n in (3, 4, 5):
        for i in range(len(w) - n * 4):
            g = w[i:i + n]
            if all(w[i + k * n:i + (k + 1) * n] == g for k in range(4)):
                return True
    return False


def _peak_vram_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1e6, 1)
    except Exception:
        pass
    return None


def _reset_vram():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _wer_cer(ref, hyp):
    from jiwer import process_words, cer
    pw = process_words(ref, hyp)
    return {"wer": round(pw.wer * 100, 2), "sub": pw.substitutions, "del": pw.deletions,
            "ins": pw.insertions, "cer": round(cer(ref, hyp) * 100, 2)}


def run_engine(name, ds, mode, forced_lang, do_translate):
    """One engine, one mode, over the dataset. Returns a result dict or None if the
    engine is unavailable (recorded as a failure against that engine, spec §8)."""
    _reset_vram()
    t_cold = time.time()
    eng = registry.get(name)
    cold_load_s = round(time.time() - t_cold, 2)
    if eng is None:
        return {"engine": name, "mode": mode, "available": False,
                "error": "load failed / unavailable"}
    rev = eng.capabilities().__dict__.get("name")  # revision filled per-call from result
    lang = forced_lang if mode == "forced" else None
    outdir = OUT / f"{name}__{mode}"
    outdir.mkdir(parents=True, exist_ok=True)

    per_call, latencies = [], []
    empty = failed = repetitive = 0
    model_rev = None
    for e in ds:
        cache = outdir / f"{e['id']}.native.txt"
        try:
            if cache.exists():
                native = cache.read_text()
                lat = None
            else:
                audio = _to_wav_array(e["audio"])
                t0 = time.time()
                res = eng.transcribe(audio, TranscribeOptions(language=lang, task="transcribe"))
                lat = round(time.time() - t0, 2)
                native = res.native_text
                model_rev = res.model_revision or res.model_name
                cache.write_text(native)
                (outdir / f"{e['id']}.meta.json").write_text(json.dumps(
                    {"language": res.language, "warnings": res.warnings,
                     "inference_seconds": res.inference_seconds, "revision": model_rev}, ensure_ascii=False))
        except Exception as ex:
            failed += 1
            per_call.append({"id": e["id"], "error": f"{type(ex).__name__}: {str(ex)[:120]}"})
            continue
        if lat is not None:
            latencies.append(lat)
        if not native.strip():
            empty += 1
        if _repetitive(native):
            repetitive += 1
        row = {"id": e["id"], "native_chars": len(native)}
        # NATIVE section — only if a native reference exists (spec §9: never invent one)
        ref_native = e.get("ref_native") or e.get("native") or e.get("ref_ml")
        if ref_native:
            row["native_raw"] = _wer_cer(ref_native, native)
            row["native_norm"] = _wer_cer(_norm(ref_native), _norm(native))
        per_call.append(row)

    result = {"engine": name, "mode": mode, "available": True, "model_revision": model_rev,
              "decoding": DECODING, "lang": lang or "auto",
              "cold_load_seconds": cold_load_s,
              "latency": _latency_stats(latencies),
              "peak_vram_mb": _peak_vram_mb(),
              "rates": {"n": len(ds), "empty": empty, "failed": failed, "repetitive": repetitive},
              "per_call": per_call}

    # release this engine before the next (spec §6)
    try:
        eng.unload()
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return result


def _latency_stats(lat):
    if not lat:
        return {"warm_p50": None, "warm_p95": None, "mean": None, "n": 0}
    s = sorted(lat)
    p = lambda q: s[min(len(s) - 1, int(q * len(s)))]
    return {"warm_p50": p(0.50), "warm_p95": p(0.95), "mean": round(sum(s) / len(s), 2), "n": len(s)}


def score_translation(results_by_engine, ds):
    """TRANSLATION section (spec §10) — native -> held-constant Qwen -> English, vs ref_en.
    Imported lazily so the NATIVE-only path doesn't require Ollama."""
    import sacrebleu
    from backend.engines.translation.base import TranslationItem
    from backend.engines.translation.router import translate_items
    ref_by_id = {e["id"]: e.get("ref_en", "") for e in ds}
    for key, res in results_by_engine.items():
        if not res.get("available"):
            continue
        name, mode = res["engine"], res["mode"]
        outdir = OUT / f"{name}__{mode}"
        items, ids = [], []
        for e in ds:
            cache = outdir / f"{e['id']}.native.txt"
            if not cache.exists():
                continue
            items.append(TranslationItem(i=len(items), text=cache.read_text(),
                                         src_lang=(res["lang"] if res["lang"] != "auto" else "ml")))
            ids.append(e["id"])
        if not items:
            continue
        trans = translate_items(items, tgt_lang="en")
        hyps = [t.text for t in trans]
        refs = [ref_by_id.get(i, "") for i in ids]
        cC = sacrebleu.corpus_chrf(hyps, [refs]).score
        cB = sacrebleu.corpus_bleu(hyps, [refs]).score
        res["translation"] = {"engine": "ollama_qwen", "chrf": round(cC, 1), "bleu": round(cB, 1),
                              "n": len(hyps)}
        (outdir / "translations.json").write_text(json.dumps(
            [{"id": i, "en": h} for i, h in zip(ids, hyps)], ensure_ascii=False, indent=2))


def write_reports(results):
    (OUT / "experiment_b.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    # CSV summary
    with open(OUT / "experiment_b.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "mode", "available", "lang", "cold_load_s", "warm_p50", "warm_p95",
                    "peak_vram_mb", "empty", "failed", "repetitive", "chrf", "bleu"])
        for r in results:
            t = r.get("translation", {})
            lat = r.get("latency", {})
            w.writerow([r["engine"], r["mode"], r.get("available"), r.get("lang"),
                        r.get("cold_load_seconds"), lat.get("warm_p50"), lat.get("warm_p95"),
                        r.get("peak_vram_mb"), r.get("rates", {}).get("empty"),
                        r.get("rates", {}).get("failed"), r.get("rates", {}).get("repetitive"),
                        t.get("chrf"), t.get("bleu")])
    # Markdown summary
    lines = ["# Experiment B — ASR comparison (controlled)\n",
             f"Decoding: `{DECODING}`  ·  engines run sequentially, Gemini/fallback/retry OFF\n",
             "| engine | mode | chrF | BLEU | empty | failed | repetitive | cold load s | warm p50 | peak VRAM MB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        t = r.get("translation", {})
        lat = r.get("latency", {})
        lines.append(f"| {r['engine']} | {r['mode']} | {t.get('chrf','-')} | {t.get('bleu','-')} | "
                     f"{r.get('rates',{}).get('empty','-')} | {r.get('rates',{}).get('failed','-')} | "
                     f"{r.get('rates',{}).get('repetitive','-')} | {r.get('cold_load_seconds','-')} | "
                     f"{lat.get('warm_p50','-')} | {r.get('peak_vram_mb','-')} |")
    (OUT / "experiment_b.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--engines", default="whisper_turbo,whisper_large_v3,indic_core")
    ap.add_argument("--modes", default="forced,auto", help="forced (explicit lang) and/or auto (LID)")
    ap.add_argument("--forced-lang", default="ml")
    ap.add_argument("--ids", default="")
    ap.add_argument("--translate", action="store_true", help="also run the translation section (Qwen)")
    args = ap.parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads(Path(args.data).read_text())
          if e.get("audio") and e.get("ref_en") and (not only or e["id"] in only)]

    has_native = any(e.get("ref_native") or e.get("native") or e.get("ref_ml") for e in ds)
    print(f"dataset: {len(ds)} calls | native refs present: {has_native} "
          f"(native WER/CER {'computed' if has_native else 'SKIPPED — references are English only'})",
          flush=True)

    results = []
    results_by_engine = {}
    for name in engines:          # sequential: one engine fully, then release, then next
        for mode in modes:
            print(f"\n=== {name} [{mode}] ===", flush=True)
            r = run_engine(name, ds, mode, args.forced_lang, args.translate)
            results.append(r)
            results_by_engine[f"{name}__{mode}"] = r
            print(f"  cold_load={r.get('cold_load_seconds')}s peak_vram={r.get('peak_vram_mb')}MB "
                  f"rates={r.get('rates')}", flush=True)

    if args.translate:
        print("\n=== translation section (held-constant Qwen) ===", flush=True)
        score_translation(results_by_engine, ds)

    write_reports(results)
    print(f"\nreports -> {OUT}/experiment_b.{{json,csv,md}}", flush=True)


if __name__ == "__main__":
    main()
