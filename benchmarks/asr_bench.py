"""Phase-2 Experiment B — controlled ASR engine comparison (spec §8-§13).

Isolates the ASR variable: every engine runs transcribe-only on IDENTICAL audio with
IDENTICAL preprocessing (denoise OFF), NO router, NO fallback, NO retry. Fully self-hosted.
Two result sections, kept separate (spec §10):

  NATIVE ASR  : engine native transcript vs a NATIVE-language reference (WER/CER) —
                computed ONLY if the dataset has native refs. Never invented.
  TRANSLATION : engine native transcript -> held-constant Qwen (Option B, internally
                windowed) -> English, scored vs the English reference (chrF/BLEU).
                Translation is identical across engines, so the English delta reflects
                the ASR delta.

Engines load ONCE, run every mode, then unload + EVICT (registry) + empty CUDA cache
before the next engine (spec §6 sequential). VRAM is read from nvidia-smi (delta around
load) so CTranslate2/Whisper memory is captured — torch.max_memory_allocated misses it.
Per (engine,mode,id) native output is cached so a run resumes.

    python -m benchmarks.asr_bench --data /data/dataset.json \
        --engines whisper_turbo,whisper_large_v3,indic_core --modes forced,auto \
        --forced-lang ml --translate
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

DECODING = {"beam_size": 5, "word_timestamps": True, "vad_filter": True,
            "denoise": False, "task": "transcribe"}
import unicodedata


def _to_wav_array(src):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-i", str(src), "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


_ZW = {"‌", "‍"}   # ZWNJ / ZWJ — invisible joiners; present in refs, not real word diffs


def _strip_zw(s):
    return "".join(ch for ch in (s or "") if ch not in _ZW)


def _norm(s):
    # Strip punctuation + zero-width joiners + collapse whitespace, but PRESERVE Malayalam
    # letters AND combining vowel signs (category Mn) — a \w+ tokenizer drops the vowel
    # signs and corrupts Indic words, inflating WER.
    s = _strip_zw((s or "").lower())
    kept = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    return " ".join(kept.split())


def _repetitive(text):
    w = text.split()
    for n in (3, 4, 5):
        for i in range(len(w) - n * 4):
            g = w[i:i + n]
            if all(w[i + k * n:i + (k + 1) * n] == g for k in range(4)):
                return True
    return False


def _nvsmi_used_mb():
    """Total VRAM in use on GPU 0 (all processes) via nvidia-smi — captures every
    allocator (CT2, torch, ollama). Engine footprint = delta around load."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except Exception:
        return None


def _wer_cer(ref, hyp):
    from jiwer import cer, process_words
    ref, hyp = _strip_zw(ref), _strip_zw(hyp)   # drop invisible joiners from BOTH sides (neutral)
    pw = process_words(ref, hyp)
    return {"wer": round(pw.wer * 100, 2), "sub": pw.substitutions, "del": pw.deletions,
            "ins": pw.insertions, "cer": round(cer(ref, hyp) * 100, 2)}


def _latency_stats(lat):
    if not lat:
        return {"warm_p50": None, "warm_p95": None, "mean": None, "n": 0}
    s = sorted(lat)
    p = lambda q: s[min(len(s) - 1, int(q * len(s)))]
    return {"warm_p50": p(0.50), "warm_p95": p(0.95), "mean": round(sum(s) / len(s), 2), "n": len(s)}


def transcribe_pass(eng, name, ds, mode, forced_lang):
    """One engine (already loaded), one mode, over the dataset. Transcription + cache +
    rates + latencies + optional native WER/CER. Returns a result dict."""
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
                     "inference_seconds": res.inference_seconds}, ensure_ascii=False))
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
        ref_native = e.get("ref_native") or e.get("native") or e.get("ref_ml")
        if ref_native:
            row["native_raw"] = _wer_cer(ref_native, native)
            row["native_norm"] = _wer_cer(_norm(ref_native), _norm(native))
        per_call.append(row)
    return {"engine": name, "mode": mode, "available": True, "lang": lang or "auto",
            "model_revision": model_rev, "decoding": DECODING,
            "latency": _latency_stats(latencies),
            "rates": {"n": len(ds), "empty": empty, "failed": failed, "repetitive": repetitive},
            "per_call": per_call}


def _native_ref(e):
    return e.get("ref_native") or e.get("native") or e.get("ref_ml")


def reference_ceiling(ds, results):
    """Translate the NATIVE references through the SAME Qwen path -> English, scored vs
    ref_en. This is the ceiling: the best chrF/BLEU a PERFECT transcript could earn given
    Qwen's translation. An engine's translation chrF is only meaningful relative to this —
    it separates 'ASR was wrong' from 'Qwen read the script imperfectly' (box's caution)."""
    import sacrebleu
    from backend.engines.translation.base import TranslationItem
    from backend.engines.translation.router import translate_items
    items, ids = [], []
    for e in ds:
        nref = _native_ref(e)
        if nref and e.get("ref_en"):
            items.append(TranslationItem(i=len(items), text=nref, src_lang="ml"))
            ids.append(e["id"])
    if not items:
        return
    trans = translate_items(items, tgt_lang="en")
    hyps = [t.text for t in trans]
    refs = [next(e["ref_en"] for e in ds if e["id"] == i) for i in ids]
    results.append({"engine": "REFERENCE_CEILING", "mode": "ref->qwen->en", "available": True,
                    "translation": {"engine": "ollama_qwen",
                                    "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 1),
                                    "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 1),
                                    "n": len(hyps)}})


def score_translation(results_by_engine, ds):
    """native -> held-constant Qwen (windowed) -> English, vs ref_en (spec §10)."""
    import sacrebleu
    from backend.engines.translation.base import TranslationItem
    from backend.engines.translation.router import translate_items
    ref_by_id = {e["id"]: e.get("ref_en", "") for e in ds}
    for res in results_by_engine.values():
        if not res.get("available"):
            continue
        name, mode = res["engine"], res["mode"]
        outdir = OUT / f"{name}__{mode}"
        items, ids = [], []
        for e in ds:
            cache = outdir / f"{e['id']}.native.txt"
            if cache.exists():
                items.append(TranslationItem(i=len(items), text=cache.read_text(),
                                             src_lang=(res["lang"] if res["lang"] != "auto" else "ml")))
                ids.append(e["id"])
        if not items:
            continue
        trans = translate_items(items, tgt_lang="en")          # one item per CALL; windowed inside
        hyps = [t.text for t in trans]
        refs = [ref_by_id.get(i, "") for i in ids]
        res["translation"] = {
            "engine": "ollama_qwen",
            "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 1),
            "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 1),
            "n": len(hyps),
            "windows_missing": sum(1 for t in trans if t.warnings)}
        (outdir / "translations.json").write_text(json.dumps(
            [{"id": i, "en": h} for i, h in zip(ids, hyps)], ensure_ascii=False, indent=2))


def write_reports(results):
    (OUT / "experiment_b.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    with open(OUT / "experiment_b.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "mode", "available", "lang", "cold_load_s", "vram_load_footprint_mb",
                    "warm_p50", "warm_p95", "empty", "failed", "repetitive", "chrf", "bleu"])
        for r in results:
            t, lat = r.get("translation", {}), r.get("latency", {})
            w.writerow([r["engine"], r["mode"], r.get("available"), r.get("lang"),
                        r.get("cold_load_seconds"), r.get("vram_load_footprint_mb"),
                        lat.get("warm_p50"), lat.get("warm_p95"),
                        r.get("rates", {}).get("empty"), r.get("rates", {}).get("failed"),
                        r.get("rates", {}).get("repetitive"), t.get("chrf"), t.get("bleu")])
    lines = ["# Experiment B — ASR comparison (controlled)\n",
             f"Decoding `{DECODING}` · engines sequential · self-hosted, fallback/retry OFF\n",
             "| engine | mode | chrF | BLEU | empty | failed | repet | cold s | warm p50 | VRAM load MB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        t, lat = r.get("translation", {}), r.get("latency", {})
        lines.append(f"| {r['engine']} | {r['mode']} | {t.get('chrf','-')} | {t.get('bleu','-')} | "
                     f"{r.get('rates',{}).get('empty','-')} | {r.get('rates',{}).get('failed','-')} | "
                     f"{r.get('rates',{}).get('repetitive','-')} | {r.get('cold_load_seconds','-')} | "
                     f"{lat.get('warm_p50','-')} | {r.get('vram_load_footprint_mb','-')} |")
    (OUT / "experiment_b.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--engines", default="whisper_turbo,whisper_large_v3,indic_core")
    ap.add_argument("--modes", default="forced,auto")
    ap.add_argument("--forced-lang", default="ml")
    ap.add_argument("--ids", default="")
    ap.add_argument("--translate", action="store_true")
    ap.add_argument("--ref-ceiling", action="store_true",
                    help="also translate the native references through Qwen for the ceiling score")
    args = ap.parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads(Path(args.data).read_text())
          if e.get("audio") and e.get("ref_en") and (not only or e["id"] in only)]

    has_native = any(e.get("ref_native") or e.get("native") or e.get("ref_ml") for e in ds)
    print(f"dataset: {len(ds)} calls | native refs: {has_native} "
          f"(native WER/CER {'computed' if has_native else 'SKIPPED — English refs only'})", flush=True)

    results, results_by_engine = [], {}
    for name in engines:                              # ONE engine fully, then release
        base_vram = _nvsmi_used_mb()
        t0 = time.time()
        eng = registry.get(name)
        cold = round(time.time() - t0, 2)
        after_vram = _nvsmi_used_mb()
        vram_load = (after_vram - base_vram) if (after_vram and base_vram) else None
        if eng is None:
            print(f"\n=== {name}: UNAVAILABLE (load failed) ===", flush=True)
            results.append({"engine": name, "mode": "-", "available": False,
                            "error": "load failed / unavailable", "cold_load_seconds": cold})
            continue
        print(f"\n=== {name} loaded in {cold}s, ~{vram_load}MB load footprint ===", flush=True)
        for mode in modes:
            print(f"  -- mode={mode} --", flush=True)
            r = transcribe_pass(eng, name, ds, mode, args.forced_lang)
            r["cold_load_seconds"] = cold
            r["vram_load_footprint_mb"] = vram_load
            results.append(r)
            results_by_engine[f"{name}__{mode}"] = r
            print(f"     rates={r['rates']} warm_p50={r['latency']['warm_p50']}", flush=True)
        try:
            eng.unload(); registry.evict(name)
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass

    if args.translate:
        print("\n=== translation section (held-constant Qwen, windowed) ===", flush=True)
        score_translation(results_by_engine, ds)
        if args.ref_ceiling:
            print("=== reference ceiling (native refs -> Qwen -> en) ===", flush=True)
            reference_ceiling(ds, results)

    write_reports(results)
    print(f"\nreports -> {OUT}/experiment_b.{{json,csv,md}}", flush=True)


if __name__ == "__main__":
    main()
