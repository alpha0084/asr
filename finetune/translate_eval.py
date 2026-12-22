"""Baseline eval: Malayalam audio -> English, scored vs the hand-corrected English
references (finetune/data/dataset.json) with BLEU + chrF (sacrebleu).

Systems (pluggable, select with --systems):
  whisper-translate     faster-whisper large-v3, task=translate (direct speech->EN)
  indicconformer-nllb   IndicConformer (ml, CTC, 30s chunks) -> NLLB-200-distilled-600M
                        (the function is misleadingly named indicconformer_indictrans2
                        below -- it has NEVER actually used IndicTrans2, only NLLB; the
                        name is a stale leftover from an earlier plan. Left as-is rather
                        than renamed, to avoid breaking any cached finetune/out/ results
                        keyed by the old name.)
  indic-transcribe-core BodhanAI/AI4Bharat Indic-Transcribe Core (1.2B, built-in language
                        ID, Sept 2026, ASR mode="native" -- its only real mode; "mixed"
                        exists as a flag but a real run proved it changes nothing on this
                        model, per the model card Flex is where mode support actually
                        lives) -> ai4bharat/indictrans2-indic-en-1B (the REAL IndicTrans2,
                        used here for the first time -- a genuinely new combination, not a
                        rerun of the indicconformer-nllb result above)
  indic-transcribe-core-autolid  same pipeline, but lets the model's own
                        identify_long() pick the language per call instead of forcing
                        lang="ml" -- diagnostic test of whether that forcing is itself
                        why English speech comes out transliterated into Malayalam
                        script, before building full per-segment LID + dual-engine
                        (Core/Whisper) routing. identify_long() is whole-call, not
                        per-segment, so this does not itself solve code-switching.
  seamless              SeamlessM4T-medium speech->text translation (30s chunks)

RESUMABLE: every (system, call) hypothesis is written to finetune/out/<system>/<id>.txt
and reused if present — so a killed run just continues. Runs off-box; long inputs are
cut to 30s chunks (both new models + to avoid seq2seq repetition on long blobs).

indic-transcribe-core's two halves need TWO DIFFERENT transformers versions: its ASR
half runs fine under this file's normal >=4.49 environment, but IndicTrans2's own
2024-era remote code (the translation half) only works under transformers 4.x -- run
this --systems indic-transcribe-core invocation in a separate env per
requirements-indictrans2.txt instead. ASR output is cached under
finetune/out/indic-transcribe-core-native/<id>.txt so switching environments doesn't
force re-running the slow ASR step.
"""
import argparse, json, os, subprocess, re
from pathlib import Path

# hf_xet is broken on the box ("process() takes no keyword arguments" on every Xet repo);
# force classic HTTPS downloads. Must be set before any huggingface_hub/transformers import.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parent
DATA, OUT, WAV, CHUNKS = ROOT/"data", ROOT/"out", ROOT/"data"/"wav", ROOT/"data"/"chunks"
for d in (OUT, WAV, CHUNKS): d.mkdir(parents=True, exist_ok=True)
import sacrebleu
import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"   # use the box GPU when present, else CPU


def to_wav(mpeg, wav):
    if not Path(wav).exists():
        subprocess.run(["ffmpeg","-y","-i",mpeg,"-ar","16000","-ac","1",str(wav)], capture_output=True)

def chunks_30s(wav, cid):
    d = CHUNKS/cid; d.mkdir(exist_ok=True)
    if not any(d.glob("*.wav")):
        subprocess.run(["ffmpeg","-y","-i",str(wav),"-f","segment","-segment_time","30",
                        "-ar","16000","-ac","1",str(d/"c_%03d.wav")], capture_output=True)
    return sorted(d.glob("*.wav"))

# ---------------- systems ----------------
_wm=None
def whisper_translate(wav, cid):
    """transformers Whisper large-v3, task=translate -> English directly. Uses the
    SEQUENTIAL long-form algorithm (no chunk_length_s; needs return_timestamps=True) with
    temperature fallback + compression/logprob/no-speech thresholds and
    condition_on_prev_tokens=False -- Whisper's native anti-hallucination. The chunked
    pipeline loops catastrophically on these long calls ("I have been here for 19 years"
    x30); the sequential algo suppresses those repetition hallucinations."""
    global _wm
    if _wm is None:
        from transformers import pipeline
        _wm = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3",
                       device=(0 if DEV == "cuda" else -1),
                       torch_dtype=(torch.float16 if DEV == "cuda" else torch.float32))
    r = _wm(str(wav), return_timestamps=True, generate_kwargs={
        "task": "translate",
        "condition_on_prev_tokens": False,
        "compression_ratio_threshold": 1.35,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    })
    return (r.get("text") or "").strip()

_ic=None
def _asr_ml(chunk):
    global _ic
    if _ic is None:
        from transformers import AutoModel
        _ic = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual",
                                        trust_remote_code=True, token=os.environ.get("HF_TOKEN"))
    import torch, soundfile as sf
    d,sr = sf.read(str(chunk), dtype="float32")
    if d.ndim>1: d=d.mean(1)
    return _ic(torch.from_numpy(d).float().unsqueeze(0), "ml", "ctc")

_it=None
def _mt_ml_en(text):
    """Malayalam text -> English via NLLB-200, translated in ~25-word windows so each
    input is sentence-sized (IndicConformer output is unpunctuated); no_repeat_ngram_size
    guards against the long-blob repetition degeneration we saw earlier."""
    global _it
    if _it is None:
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
        mdl = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").to(DEV)
        _it = (tok, mdl, tok.convert_tokens_to_ids("eng_Latn"), torch)
    tok, mdl, EN, torch = _it
    tok.src_lang = "mal_Mlym"
    w = text.split(); units = [" ".join(w[i:i+25]) for i in range(0, len(w), 25)] or [text]
    outs = []
    for u in units:
        inp = tok(u, return_tensors="pt", truncation=True, max_length=128).to(DEV)
        with torch.no_grad():
            o = mdl.generate(**inp, forced_bos_token_id=EN, max_length=160,
                             num_beams=4, no_repeat_ngram_size=3)
        outs.append(tok.batch_decode(o, skip_special_tokens=True)[0])
    return " ".join(outs)

def indicconformer_indictrans2(wav, cid):
    en=[]
    for ch in chunks_30s(wav, cid):
        ml = _asr_ml(ch)
        if ml and ml.strip(): en.append(_mt_ml_en(ml))
    return " ".join(en).strip()

_sm=None
def seamless(wav, cid):
    global _sm
    if _sm is None:
        from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
        proc = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
        mdl = SeamlessM4Tv2ForSpeechToText.from_pretrained("facebook/seamless-m4t-v2-large").to(DEV)
        _sm = (proc, mdl)
    import soundfile as sf
    proc, mdl = _sm; en=[]
    for ch in chunks_30s(wav, cid):
        d,sr = sf.read(str(ch), dtype="float32")
        if d.ndim>1: d=d.mean(1)
        inp = proc(audio=d, sampling_rate=16000, return_tensors="pt").to(DEV)
        out = mdl.generate(**inp, tgt_lang="eng")[0].cpu().tolist()
        en.append(proc.decode(out, skip_special_tokens=True))
    return " ".join(en).strip()


# FLORES-200 codes IndicTrans2 expects, for the languages Indic-Transcribe Core's
# built-in language-ID might actually return on our calls. Falls back to Malayalam
# (this eval set's primary language) for anything not in the map, rather than
# silently skipping translation on an unmapped code.
_FLORES = {"ml": "mal_Mlym", "ta": "tam_Taml", "te": "tel_Telu", "hi": "hin_Deva",
           "kn": "kan_Knda", "gu": "guj_Gujr", "mr": "mar_Deva", "bn": "ben_Beng",
           "pa": "pan_Guru", "ur": "urd_Arab"}

_itc = None
_ITC_NATIVE_DIR = OUT/"indic-transcribe-core-native"
def _asr_itc(wav, cid):
    """Indic-Transcribe Core (bodhan-ai/indic-transcribe-core, 1.2B, built on
    nvidia/canary-1b-v2). Gated on HuggingFace -- HF_TOKEN's account must have
    accepted the license on the model page first, same one-time step as the gated
    diarization model already uses. Ships its own custom package in the snapshot
    (not a plain transformers AutoModel) -- transcribe_long/identify_long live in
    the snapshot's long_form.py, not indic_transcribe.py (corrected after a real
    run on the box showed the first guess's import path and call shape were wrong).
    transcribe_long() handles audio over 30s internally, so unlike IndicConformer
    there's no manual chunking needed here. Returns a plain string, not (text, lid).

    Always mode="native" -- a real run proved the model's "mixed" flag changes
    nothing on Core (near-identical output either way); the model card says mode
    support belongs to Indic-Transcribe Flex instead, so there's no second mode
    worth parameterizing here.

    Cached separately from the final (translated) hyp under out/<system>/<id>.txt --
    so a translation-side failure (e.g. the IndicTrans2 import issues below) doesn't
    force re-running the slow ASR step on every retry, and the native-language text
    is inspectable on its own."""
    _ITC_NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _ITC_NATIVE_DIR/f"{cid}.txt"
    if cache.exists():
        return cache.read_text()
    asr, transcribe_long, _identify_long = _load_itc()
    # This eval's dataset.json entries are all Malayalam, so pass lang="ml" directly
    # rather than calling identify_long() first -- that extra LID step only matters
    # where the language isn't known upfront (e.g. a future production routing
    # decision), not for scoring hypotheses against a known-language reference set.
    # (See _asr_itc_autolid below for a direct test of whether forcing "ml" is itself
    # the cause of English speech coming out transliterated into Malayalam script.)
    text = (transcribe_long(asr, str(wav), lang="ml", mode="native") or "").strip()
    cache.write_text(text)
    return text


def _load_itc():
    """Lazy-loads bodhan-ai/indic-transcribe-core once, shared by _asr_itc (forced
    lang="ml") and _asr_itc_autolid (lets the model's own identify_long() pick the
    language) below -- same model/package, just called differently."""
    global _itc
    if _itc is None:
        import sys
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download("bodhan-ai/indic-transcribe-core",
                                      token=os.environ.get("HF_TOKEN"))
        sys.path.insert(0, model_dir)
        from indic_transcribe import IndicTranscribe
        from long_form import transcribe_long, identify_long
        _itc = (IndicTranscribe.from_pretrained(model_dir), transcribe_long, identify_long)
    return _itc


_ITC_AUTOLID_DIR = OUT/"indic-transcribe-core-autolid-native"
def _asr_itc_autolid(wav, cid):
    """Diagnostic variant of _asr_itc: instead of hardcoding lang="ml", calls the
    model's own identify_long() first and passes whatever it detects to
    transcribe_long(). identify_long() operates at WHOLE-CALL granularity (confirmed
    from the model's own inference.py), not per-segment -- so this does NOT test true
    mid-call code-switch routing, only whether auto-detecting beats forcing "ml" on
    these particular (Malayalam-majority, English-opening) calls. If it still comes
    out transliterated, that's evidence a real fix needs per-segment LID + routing
    between two engines (Core for Indic stretches, Whisper for English ones), not
    just better language detection within Core alone.

    Detected language is cached alongside the text (<id>.lang.txt) for inspection."""
    _ITC_AUTOLID_DIR.mkdir(parents=True, exist_ok=True)
    cache = _ITC_AUTOLID_DIR/f"{cid}.txt"
    lang_cache = _ITC_AUTOLID_DIR/f"{cid}.lang.txt"
    if cache.exists():
        return cache.read_text(), (lang_cache.read_text().strip() or None if lang_cache.exists() else None)
    asr, transcribe_long, identify_long = _load_itc()
    import soundfile as sf
    d, sr = sf.read(str(wav), dtype="float32")
    if d.ndim > 1: d = d.mean(1)
    lang = identify_long(asr, torch.from_numpy(d).float())
    text = (transcribe_long(asr, str(wav), lang=lang, mode="native") or "").strip()
    cache.write_text(text)
    lang_cache.write_text(str(lang))
    return text, lang


_it2 = None
def _mt_itc_en(text, lang):
    """The REAL IndicTrans2 (ai4bharat/indictrans2-indic-en-1B) -> English. Distinct
    from _mt_ml_en above, which despite its misleading sibling function's name has
    only ever called NLLB. Needs the IndicTransToolkit package (pip install
    IndicTransToolkit) for IndicProcessor -- IndicTrans2's own required pre/post-
    processing, not optional. Same 25-word windowing as _mt_ml_en: the ASR output is
    unpunctuated, so one call-length blob would both exceed a reasonable input length
    and translate worse than sentence-sized chunks."""
    global _it2
    if _it2 is None:
        import torch, transformers
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        # ai4bharat/indictrans2-indic-en-1B's own remote code (2024-era) is only
        # compatible with transformers 4.x -- community reports (AI4Bharat's own pin:
        # transformers==4.46.3, peft==0.13.2) say transformers 5's attention/KV-cache
        # changes don't just break imports, they can SILENTLY corrupt output into
        # scrambled "bag-of-words" translations even where nothing crashes. A real run
        # on the box independently hit 3 separate import/attribute errors chasing
        # transformers 5 compatibility (tokenization_utils, transformers.onnx,
        # PreTrainedTokenizerBase attrs) before a 4th, in the model class's own
        # tie_weights(), where patching would mean guessing at weight-tying
        # correctness rather than just an import path -- which is exactly the kind of
        # risk the pin warning above is about. So these three patches only apply under
        # transformers 5+; under the pinned 4.46.3 env this call_itc_en runs in for
        # real scoring, they're no-ops and the remote code runs as originally written.
        _TF_MAJOR = int(transformers.__version__.split(".")[0])
        if _TF_MAJOR >= 5:
            # transformers 5 moved PreTrainedTokenizerBase's re-export out of
            # tokenization_utils (it still lives in tokenization_utils_base) --
            # IndicTransToolkit 1.1.1 (the only PyPI release) still imports it from
            # the old path.
            import transformers.tokenization_utils as _tu
            import transformers.tokenization_utils_base as _tub
            if not hasattr(_tu, "PreTrainedTokenizerBase"):
                _tu.PreTrainedTokenizerBase = _tub.PreTrainedTokenizerBase
        from IndicTransToolkit.processor import IndicProcessor
        ckpt = "ai4bharat/indictrans2-indic-en-1B"
        if _TF_MAJOR >= 5:
            # transformers 5 dropped the transformers.onnx subpackage entirely.
            # configuration_indictrans.py imports OnnxConfig/OnnxSeq2SeqConfigWithPast/
            # compute_effective_axis_dimension from it -- only used there to define an
            # ONNX export config class we never instantiate (we only call
            # from_pretrained for inference, not ONNX export), so stub the symbols.
            import sys, types
            if "transformers.onnx" not in sys.modules:
                onnx_mod = types.ModuleType("transformers.onnx")
                onnx_mod.OnnxConfig = type("OnnxConfig", (), {})
                onnx_mod.OnnxSeq2SeqConfigWithPast = type("OnnxSeq2SeqConfigWithPast", (onnx_mod.OnnxConfig,), {})
                onnx_utils_mod = types.ModuleType("transformers.onnx.utils")
                onnx_utils_mod.compute_effective_axis_dimension = lambda *a, **kw: None
                onnx_mod.utils = onnx_utils_mod
                sys.modules["transformers.onnx"] = onnx_mod
                sys.modules["transformers.onnx.utils"] = onnx_utils_mod
            # IndicTrans2's tokenization_indictrans.py assigns self.unk_token/pad_token/
            # eos_token/bos_token, then checks self.unk_token against self.src_encoder --
            # all BEFORE calling super().__init__(). Each of those touches attributes
            # (_special_tokens_map, verbose, and others) PreTrainedTokenizerBase.__init__
            # normally sets up first; under transformers 5 there's no fallback. Wrap the
            # remote class's own __init__ to pre-seed all of them as plain instance
            # attributes before it runs; its own later super().__init__() call overwrites
            # every one of these with the real values from the real kwargs, so nothing
            # here is kept beyond that brief window -- throwaway placeholders, not real
            # state. (Kept for reference/off-path use; the real scoring run uses the
            # pinned 4.x env where this whole branch doesn't execute.)
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            _ITCls = get_class_from_dynamic_module("tokenization_indictrans.IndicTransTokenizer", ckpt)
            if not getattr(_ITCls, "_asr_eval_preseeded", False):
                _orig_init = _ITCls.__init__
                _PRESEED = {
                    "_extra_special_tokens": [], "_in_target_context_manager": False,
                    "_pad_token_type_id": 0, "_processor_class": None, "backend": None,
                    "chat_control_tokens": None, "chat_template": None,
                    "clean_up_tokenization_spaces": True, "deprecation_warnings": {},
                    "files_loaded": [], "init_inputs": (), "init_kwargs": {},
                    "model_input_names": ["input_ids", "attention_mask"],
                    "model_max_length": int(1e30), "name_or_path": "",
                    "padding_side": "right", "response_template": None,
                    "split_special_tokens": False, "truncation_side": "right",
                    "verbose": True,
                }
                def _preseeded_init(self, *a, **kw):
                    for k, v in _PRESEED.items():
                        self.__dict__.setdefault(k, v)
                    self.__dict__["_special_tokens_map"] = dict.fromkeys(self.SPECIAL_TOKENS_ATTRIBUTES)
                    _orig_init(self, *a, **kw)
                _ITCls.__init__ = _preseeded_init
                _ITCls._asr_eval_preseeded = True
        tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(ckpt, trust_remote_code=True).to(DEV)
        _it2 = (tok, mdl, IndicProcessor(inference=True), torch)
    tok, mdl, ip, torch = _it2
    src_lang = _FLORES.get(lang, _FLORES["ml"])
    w = text.split(); units = [" ".join(w[i:i+25]) for i in range(0, len(w), 25)] or [text]
    outs = []
    for u in units:
        batch = ip.preprocess_batch([u], src_lang=src_lang, tgt_lang="eng_Latn")
        inp = tok(batch, truncation=True, padding="longest", return_tensors="pt",
                  return_attention_mask=True).to(DEV)
        with torch.no_grad():
            gen = mdl.generate(**inp, use_cache=True, min_length=0, max_length=256,
                               num_beams=5, num_return_sequences=1)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        outs.append(ip.postprocess_batch(dec, lang="eng_Latn")[0])
    return " ".join(outs)


def indic_transcribe_core(wav, cid):
    """mode="native" -- Core's only real option despite the model exposing a "mixed"
    flag: a real run proved the mode argument doesn't change its output (both modes
    produced near-identical phonetic-Malayalam text for English speech, 2607 vs 2609
    chars, same content); the model card itself says mode support belongs to
    Indic-Transcribe Flex, not Core. So English speech always reaches IndicTrans2
    pre-transliterated into Malayalam script -- a real cost to this combination's
    accuracy on these code-switching calls, not something worth re-testing here."""
    native = _asr_itc(wav, cid)
    if not native:
        return ""
    return _mt_itc_en(native, "ml")


def indic_transcribe_core_autolid(wav, cid):
    """Diagnostic system wrapper for _asr_itc_autolid (see its docstring) -- tests
    whether letting the model auto-detect language (instead of forcing lang="ml")
    fixes the English-gets-transliterated-into-Malayalam-script problem, before
    building full per-segment LID + dual-engine (Core/Whisper) routing. If
    identify_long() reports "en", the ASR output IS already English -- skip
    IndicTrans2 entirely rather than run a Malayalam-to-English model on text that's
    already in the target language."""
    native, lang = _asr_itc_autolid(wav, cid)
    if not native:
        return ""
    if lang == "en":
        return native
    return _mt_itc_en(native, lang or "ml")


SYSTEMS = {"whisper-translate": whisper_translate,
           "indicconformer-nllb": indicconformer_indictrans2,
           "indic-transcribe-core": indic_transcribe_core,
           "indic-transcribe-core-autolid": indic_transcribe_core_autolid,
           "seamless": seamless}


_ASR_ONLY_FNS = {"indic-transcribe-core": _asr_itc, "indic-transcribe-core-autolid": _asr_itc_autolid}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--ids", default="", help="comma-sep call ids to run (subset); blank = all")
    ap.add_argument("--asr-only", action="store_true",
                    help="indic-transcribe-core/-autolid only: run just the ASR half and cache "
                         "native-language text (+ detected language for -autolid), skip "
                         "translation and scoring. Needed because this model's ASR half needs "
                         "transformers 5 while IndicTrans2's translation half needs the pinned "
                         "4.46.3 env (requirements-indictrans2.txt) -- no single environment runs "
                         "both. Run this flag in the normal transformers-5 environment first, "
                         "then the plain (no --asr-only) command in the pinned env to translate "
                         "and score using the cache this writes.")
    args = ap.parse_args()
    want = [s.strip() for s in args.systems.split(",") if s.strip() in SYSTEMS]
    only = {i.strip() for i in args.ids.split(",") if i.strip()}
    ds = [e for e in json.loads((DATA/"dataset.json").read_text())
          if e.get("audio") and (not only or e["id"] in only)]
    if args.asr_only:
        for name in want:
            fn = _ASR_ONLY_FNS.get(name)
            if fn is None:
                print(f"[{name}] has no separable ASR-only step, skipping", flush=True)
                continue
            print(f"\n=== ASR-only: {name} ===", flush=True)
            for e in ds:
                wav = WAV/f"{e['id']}.wav"; to_wav(e["audio"], wav)
                try:
                    fn(wav, e["id"])
                    print(f"  {e['id']:12} cached", flush=True)
                except Exception as ex:
                    print(f"  {e['id']:12} ERROR: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
        return
    for name in want:
        fn = SYSTEMS[name]; outdir = OUT/name; outdir.mkdir(parents=True, exist_ok=True)
        hyps, refs, rows = [], [], []
        print(f"\n=== system: {name} ===", flush=True)
        for e in ds:
            wav = WAV/f"{e['id']}.wav"; to_wav(e["audio"], wav)
            hp = outdir/f"{e['id']}.txt"
            try:
                hyp = hp.read_text() if hp.exists() else fn(wav, e["id"])
                if not hp.exists(): hp.write_text(hyp)
            except Exception as ex:
                print(f"  {e['id']:12} ERROR: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
                continue
            ref = e["ref_en"]
            b = sacrebleu.sentence_bleu(hyp, [ref]).score
            c = sacrebleu.sentence_chrf(hyp, [ref]).score
            rows.append({"id": e["id"], "bleu": round(b,1), "chrf": round(c,1),
                         "hyp_chars": len(hyp), "ref_chars": len(ref)})
            hyps.append(hyp); refs.append(ref)
            print(f"  {e['id']:12} BLEU={b:5.1f}  chrF={c:5.1f}  hyp_chars={len(hyp):5d}", flush=True)
        if not hyps:
            print(f"[{name}] no results", flush=True); continue
        cB = sacrebleu.corpus_bleu(hyps,[refs]).score
        cC = sacrebleu.corpus_chrf(hyps,[refs]).score
        print(f"[{name}] CORPUS  BLEU={cB:.1f}  chrF={cC:.1f}  ({len(hyps)} calls)", flush=True)
        (outdir/"results.json").write_text(json.dumps(
            {"system": name, "corpus": {"bleu": round(cB,1), "chrf": round(cC,1)}, "per_call": rows}, indent=2))


if __name__ == "__main__":
    main()
