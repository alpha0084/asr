"""Phase-2 Experiment B — ASR engine comparison on identical audio + references.

Reuses the finetune eval approach (sacrebleu chrF/BLEU) and adds WER/CER (jiwer), run
through the V2 engine registry so every engine goes via the same adapter contract. This
is an ASR-quality harness (transcription), scored against manually-verified references;
translation is held constant (not run here) so the ASR delta is isolated.

Dataset format = the finetune dataset.json: [{id, audio, ref_en, ref_native?, language?}].
For Malayalam-only sets, language defaults to "ml". Engines are given the WHOLE call's
audio (each engine chunks internally / via long_form); speaker-aware chunking is measured
separately in Experiment C. Results are cached per (engine,id) so a killed run resumes.

    python -m benchmarks.asr_bench --data finetune/data/dataset.json \
        --engines whisper_turbo,whisper_large_v3,indic_core --lang ml

Gemini must be OFF for this (GEMINI_ROUTING_MODE=disabled) — this is a LOCAL comparison.
Requires the V2 engine container (requirements-v2.txt) + a licensed HF_TOKEN for Core.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # same broken-xet workaround as finetune

from backend.engines.asr import registry  # noqa: E402  (registers engines on import)
from backend.engines.asr import indic_core, whisper_engine  # noqa: E402,F401
from backend.engines.asr.base import TranscribeOptions  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OUT.mkdir(parents=True, exist_ok=True)


def _to_wav_array(src: str):
    """Decode any audio to 16k mono float32 via ffmpeg (no torchaudio dep)."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-i", str(src), "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="finetune-format dataset.json")
    ap.add_argument("--engines", default="whisper_turbo,whisper_large_v3,indic_core")
    ap.add_argument("--lang", default="ml", help="forced language for these calls (eval set is single-language)")
    ap.add_argument("--ids", default="", help="comma-sep subset; blank = all")
    args = ap.parse_args()

    import sacrebleu
    from jiwer import cer, wer

    want = [e.strip() for e in args.engines.split(",") if e.strip()]
    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads(Path(args.data).read_text())
          if e.get("audio") and e.get("ref_en") and (not only or e["id"] in only)]

    for name in want:
        eng = registry.get(name)
        outdir = OUT / name
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== engine: {name} ===", flush=True)
        if eng is None:
            print(f"  UNAVAILABLE (load failed / not registered) — skipping", flush=True)
            continue
        hyps, refs, rows = [], [], []
        opts = TranscribeOptions(language=args.lang, task="transcribe")
        for e in ds:
            hp = outdir / f"{e['id']}.txt"
            try:
                if hp.exists():
                    hyp = hp.read_text()
                else:
                    audio = _to_wav_array(e["audio"])
                    hyp = eng.transcribe(audio, opts).native_text
                    hp.write_text(hyp)
            except Exception as ex:
                print(f"  {e['id']:14} ERROR {type(ex).__name__}: {str(ex)[:100]}", flush=True)
                continue
            ref = e["ref_en"]
            b = sacrebleu.sentence_bleu(hyp, [ref]).score
            c = sacrebleu.sentence_chrf(hyp, [ref]).score
            w = round(wer(ref, hyp) * 100, 1) if hyp.strip() else 100.0
            ce = round(cer(ref, hyp) * 100, 1) if hyp.strip() else 100.0
            rows.append({"id": e["id"], "bleu": round(b, 1), "chrf": round(c, 1), "wer": w, "cer": ce})
            hyps.append(hyp); refs.append(ref)
            print(f"  {e['id']:14} chrF={c:5.1f} BLEU={b:5.1f} WER={w:5.1f} CER={ce:5.1f}", flush=True)
        if not hyps:
            print(f"[{name}] no results", flush=True); continue
        cB = sacrebleu.corpus_bleu(hyps, [refs]).score
        cC = sacrebleu.corpus_chrf(hyps, [refs]).score
        cW = round(wer(refs, hyps) * 100, 1)
        cCe = round(cer(refs, hyps) * 100, 1)
        print(f"[{name}] CORPUS chrF={cC:.1f} BLEU={cB:.1f} WER={cW:.1f} CER={cCe:.1f} ({len(hyps)} calls)", flush=True)
        (outdir / "results.json").write_text(json.dumps(
            {"engine": name, "corpus": {"chrf": round(cC, 1), "bleu": round(cB, 1), "wer": cW, "cer": cCe},
             "per_call": rows}, indent=2))


if __name__ == "__main__":
    main()
