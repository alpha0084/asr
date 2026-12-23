# ASR_PIPELINE_AUDIT

**Status:** Phase 0, verified against `development` (as `feat/asr-v2`), December 2026.
Findings are split **VERIFIED** (proven from code, `file:line`) vs **HYPOTHESIS** (plausible, not yet proven — needs runtime/eval evidence). Per the V2 spec, no stage is called a bottleneck without profiling; none here is, so all performance items are hypotheses pending Phase 1 instrumentation.

Severity tags: 🔴 correctness/security · 🟠 reliability · 🟡 accuracy · ⚪ perf/cosmetic.

---

## Stage: Ingestion — `ingest.py`
**In:** `src` (URL or path). **Out:** local `Path`. **Deps:** `urllib`. **Device:** n/a.

**VERIFIED**
- Download-once: reuses `dest` if it exists and size>0 (ingest.py:41-42). Atomic `.part`→`os.replace`, temp cleaned in `finally` (ingest.py:43-55).
- `s3://` explicitly rejected; presigned S3 handled as ordinary https (ingest.py:21-25). Query string stripped from logs → presigned signatures not logged (ingest.py:46).

**Findings**
- 🔴 **No SSRF protection** (ingest.py:33-58): tenant-supplied URL fetched with no host/IP allowlist, no private-range/loopback/metadata block; **redirects auto-followed with no re-validation**. Internal endpoints (e.g. `169.254.169.254`, `127.0.0.1`) reachable. Spec §7/§37 require this.
- 🔴 **No download timeout** (ingest.py:49): `urlopen` with no `timeout`; a hanging server stalls a worker thread indefinitely.
- 🟠 **No size/duration cap** (ingest.py:50-51): unbounded write loop → disk-fill DoS; duration only known post-download.
- 🟠 **No retries** (ingest.py:49).
- ⚪ **Dedup by URL basename** (ingest.py:38): two different recordings sharing a basename (`audio.wav`) collide in the shared `_downloads` dir → second silently reuses first's bytes. **HYPOTHESIS** on likelihood; mechanism verified.

---

## Stage: Preprocessing — `preprocess.py`
**In:** audio path. **Out:** `meta{duration,format,codec}`, 16 kHz mono WAV, waveform. **Deps:** ffprobe/ffmpeg, soundfile.

**VERIFIED**
- `probe` doubles as a decodability gate (ValueError on bad file) (preprocess.py:16-33).
- **Denoise ON by default in prod**: `highpass=f=100, afftdn=nf=-25, dynaudnorm=f=200:g=15` applied before every ASR (config.py:55-59, preprocess.py:44-45).
- Hardcoded Homebrew ffmpeg fallback path `/opt/homebrew/bin/...` (preprocess.py:10-11) — macOS-specific; Linux box relies on `shutil.which`.

**Findings**
- 🟡 **Aggressive default denoising may hurt ASR** (config.py:58): `afftdn`/`dynaudnorm` can pump noise or distort already-clean/telephony audio. Spec §8 says *don't* denoise by default; benchmark raw vs denoised. **HYPOTHESIS** (not measured).
- ⚪ **No ffmpeg timeout** on probe/to_wav (preprocess.py:18,47): pathological file could hang a worker. **HYPOTHESIS**.

---

## Stage: VAD no-speech gate — `vad.py`
**VERIFIED**
- Silero bundled in faster-whisper, CPU, runs on the **already-denoised** waveform (vad.py:1-8). Fail-open: returns `(inf,1)` on error (vad.py:18-20).
- Gate drops recording if `speech_sec < 2.0` **or** `segs < 1` (runner.py:92, config.py:97-98). Early-return **skips `_save`** → no `transcript.json`/`out_json` for gated recordings (asymmetry vs normal path).

**Findings**
- 🟡 **<2.0 s genuine utterances dropped** (strict `<`): a 1.5 s "hello?" is classified no-speech and the whole pipeline skipped. Spec §9 explicitly says don't discard short acknowledgements. Mechanism VERIFIED; real-world rate is a **HYPOTHESIS**.
- ⚪ **VadOptions() uses unpinned library defaults** (vad.py:18) — a faster-whisper upgrade can shift gate behavior with no repo change.

---

## Stage: Transcription — `transcribe.py`
**In:** waveform, sr, model, language. **Out:** `{segments, language, language_probability}`. **Device:** CUDA (fp16), CPU fallback (int8).

**VERIFIED**
- Three backends `mlx|cuda|faster`; **mlx and cuda both silently fall back to CPU faster-whisper on any exception** (transcribe.py:38-54) — a mis-provisioned GPU degrades ~40× with only a `print`.
- faster-whisper call: `task="transcribe"` (never translate), `beam_size=5`, `vad_filter=True`, `word_timestamps=True`, fp16 (transcribe.py:112-115,98-99).
- Language **auto-detected** when `language=None` (the default up the chain) (runner.py:99-102). MLX returns `language_probability=None` (transcribe.py:87).
- faster-whisper model cached & reused per `(name,device)`; `num_workers=1` (transcribe.py:92-104, config.py:27).

**Findings**
- 🟡 **Language auto-detect is the core accuracy risk** (VERIFIED mechanism; impact HYPOTHESIS, but strongly corroborated): auto-detect runs on an early window, there is **no min-confidence guard and no forced-language safety net**. Corroborated out-of-band: on a real Malayalam call (playground, `task=transcribe`, even with `language` forced to `ml`), faster-whisper returned ~40% **Punjabi/Gurmukhi gibberish** at high confidence. This — not model accuracy per se — is the strongest driver for V2's independent LID + routing.
- 🟡 **`condition_on_previous_text` left at default True** (not set, transcribe.py:112-115): classic repetition-hallucination driver on phone audio; the same artifacts `assemble.dedupe_overlapping_segments` then cleans downstream. Setting False might cut them at source. **HYPOTHESIS**.
- 🔴 **Silent CPU fallback has no metric/alert** (transcribe.py:42-51).

---

## Stage: Diarization — `diarize.py`
**VERIFIED**
- Model **already `pyannote/speaker-diarization-community-1`** (config.py:17) — the V2 spec's "upgrade candidate" is the current model. No revision pin (diarize.py:30-32). Gated: needs `HF_TOKEN` (diarize.py:13-16).
- Default device **cpu** (config.py:31). Cached as a process-global singleton (diarize.py:5,43).
- Fed in-memory `{"waveform","sample_rate"}`; returns sorted `[{start,end,speaker}]` (diarize.py:56-74). Handles both 4.x `DiarizeOutput` and legacy `Annotation` (diarize.py:67).

**Findings**
- ⚪ **Singleton ignores the `device` arg after first load** (diarize.py:9-11): first caller's device wins for the process. Benign at the single default, but a per-call override is silently ignored. **LIKELY BUG**.
- 🟡 **Diarization runs on CPU by default** (config.py:31) — a probable latency contributor on long calls. **HYPOTHESIS** pending profiling.
- 🟡 **No revision pin** on a gated model (diarize.py:30-32): upstream can shift behavior. Spec §37 wants revision pinning.

---

## Stage: Speaker role naming — `refine_speakers.py`
**VERIFIED**
- `hybrid` (default): pyannote decides who-spoke-when; **one global LLM "orient" call** ranks the two biggest clusters and names the Agent; defaults Agent="bigger talker" on LLM failure (refine_speakers.py:76-101). Extra clusters → "Speaker 3/4…".
- `acoustic`: pyannote only, generic labels, no LLM.
- `llm`: per-line LLM labeling of punctuation/pause-split units (refine_speakers.py:112-183). Both LLM modes fall back to acoustic on error.

**Findings**
- 🟡 **`llm` mode uses the LLM as primary diarization** — spec §4/§43 explicitly forbid this. (`hybrid`/`acoustic` are spec-aligned: acoustic diarization + LLM only for role naming.) V2 should keep role-resolution at **call level** (spec §23), which `hybrid`/`orient` already approximates.
- ⚪ Role display map is hard-coded `{agent:Agent, customer:Customer}` (runner.py:119,126).

---

## Stage: Assembly / talk-stats — `assemble.py`
**VERIFIED**
- `talk_stats` sums interval durations (not text length), but **input differs by mode**: pyannote turns for hybrid/acoustic (runner.py:143), transcript-derived turns for llm (runner.py:128), Gemini turns for Gemini (runner.py:259) → **stats not comparable across modes**.
- **No overlap subtraction**: concurrent speakers both counted; `silence_seconds` floored at 0 → inflated talk/speech on cross-talk calls (assemble.py:209-223).
- `dedupe_overlapping_segments` drops Whisper repetition hallucinations (≥0.85 similar, within 3 s), keeps the later copy (assemble.py:29-66).
- Word→speaker by max-overlap with nearest-region fallback; `_smooth_runs` folds lone ≤0.6 s islands (assemble.py:69-126).

**Findings**
- 🟡 **Overlap double-counting + mode-dependent stat source** (VERIFIED mechanism): spec §25 requires overlap-aware stats and a documented overlap policy. Magnitude is a **HYPOTHESIS**.

---

## Stage: Translation — `translate.py` + `llm.py`
**VERIFIED**
- **Local Qwen 2.5 7B, NOT IndicTrans2** (translate.py:1-2,50; llm.py:12,17; config.py:13). 20 turns/batch (translate.py:9). Native `text` never overwritten.
- Skipped when `same_language(detected, target)` (runner.py:173-174). Unlisted language codes normalize to `None` → skip never fires → translation attempted even if already in target.
- Hard failure surfaced as `target_language="<lang> (failed: <ErrType>)"` (runner.py:183-184); native text preserved.
- `llm.chat_json`: structural JSON only (no schema check), retries once then raises; **no request timeout** (llm.py:17-38).

**Findings**
- 🟡 **Qwen 7B as the Indic→English translator is an accuracy risk** (general LLM, not specialized MT). Spec §21 wants IndicTrans2 for Indic. **HYPOTHESIS** (not measured here), but aligns with the finetune eval direction.
- 🔴 **Partial translation gaps are silent** (translate.py:51-53): if the model omits/renumbers items, `by_i.get(i,"")` yields `""` with no warning, yet `full_text_translated` still builds. Spec §22/§36 require flagging.
- 🔴 **Transcript text interpolated into prompts with no isolation** (translate.py:48 `f"{payload}"`, summarize.py:35-36, analyze.py:30-32) — prompt-injection exposure. Spec §23/§37 require treating transcript as untrusted data.
- 🟠 **No LLM timeout** (llm.py:17): a stuck Ollama call blocks the worker.
- 🟡 **`num_ctx=8192`** while summarize/each-analyze-category send the full transcript (llm.py:7, summarize.py:47, analyze.py:60) → silent context truncation on long calls. **HYPOTHESIS**.

---

## Stage: API / Queue / Worker — `server.py`, `db.py`, `jobs.py`, `webhooks.py`
**VERIFIED**
- Correct atomic claim `FOR UPDATE SKIP LOCKED LIMIT 1` for both transcribe and stage queues (db.py:239-261).
- Startup `requeue_running()` recovers interrupted jobs (db.py:285-290).
- Durable webhooks: 4 events, exp backoff, max 5, HMAC when secret set; target priority per-request > per-key > global (webhooks.py:35-124).
- Immutable `runs` audit trail per stage (db.py:318-379).

**Findings**
- 🟠 **No stale-`running` reaper** (jobs.py): a hung/crashed-without-restart worker leaves a row `running` forever; only a process restart recovers it. Spec §36 wants stale-job + timeout handling.
- 🔴 **Non-canonical stage error status**: `_run_stage` writes `summary_status="error: {e}"` (jobs.py:476-479) vs the documented `"error"` (schemas.py:98) → clients matching `"error"` miss it. Stage failures also **don't fire an `error` webhook** (transcribe failures do).
- ⚪ **No audio-URL idempotency** (jobs.py:78): resubmitting a recording creates a duplicate job.
- ⚪ **`interrupted` status advertised but never written** (server.py:50 vs db.py:288). Per-request `callback_url` never gets a signing secret (webhooks.py:46). Per-call new DB connection, no pool (db.py:32-33). Admin sessions in-process only (admin_auth.py:23). — all VERIFIED mechanisms; impact mostly cosmetic/scale.

---

## Stage: Gemini routing — `gemini_client.py`, `gemini_quota.py`
**VERIFIED**
- Capacity-first: `if GEMINI_LIVE_ROUTING_ENABLED and gemini_quota.try_reserve()` → Gemini, any error → Whisper (jobs.py:418-436). Not language-routed.
- Atomic shared daily counter `INSERT…ON CONFLICT…WHERE count<budget…RETURNING` (gemini_quota.py:32-40). Budget 400.
- Live path `max_retries=1` (avoids uncounted quota burn); draft path keeps 5 (gemini_client.py:74,181).

**Findings**
- 🟡 **Gemini endpoint/model shape unusual** — `v1beta/interactions`, model `gemini-3.1-flash-lite`, `Api-Revision: 2026-05-20` (gemini_client.py:15-17) don't match the conventional `…/models/{m}:generateContent`. If wrong, every live attempt reserves quota then throws → silent Whisper fallback (correctness kept, quota burned). Needs a live smoke test. **HYPOTHESIS**.
- Spec §26 wants this reworked to **quality-based** local-first fallback with routing modes + cloud-permission check.

---

## Cross-cutting
- 🔴 **No tests** (whole repo). 🔴 **No dependency pinning** (whisperx transitive). 🔴 **Docker socket RW-mounted** on app+autoheal (host-root-equivalent). 🟠 **Postgres `trust` auth** (safe only while unpublished). ⚪ Docs say "SQLite" but it's Postgres (server.py:40).
