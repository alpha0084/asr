# ASR V2 Production Correctness — Root-Cause Analysis & Minimal Correction Plan

**Branch:** `fix/asr-v2-correctness` (off deployed baseline `85c2dc1`). Perf/admin branches intact.
**Status:** RCA ONLY — no implementation yet, awaiting approval. No production change, no GPU, no reprocessing, no webhook redelivery, no Gemini, no Rhymecall change, no merge to development/main.

**BLOCKER — need the Box audit artifacts:** the sanitized audit report + source locations + the sample recording IDs were **not attached**. Several findings below (A's exact field, C/D misclassification) require the audit's field-level evidence and **audio validation** to confirm. I've labeled confidence accordingly: **[C]** confirmed in code, **[H]** hypothesis needing the audit/audio.

---

## A. English output semantics — `text`/`fullText` carry non-English
**Code fact [C]:** both V1 (`pipeline/runner.py`) and V2 (`pipeline/runner_v2.py`) build turns with `text` = the NATIVE transcription and `text_translated` = English, and `full_text`=join(native), `full_text_translated`=join(English). `public.py` (`public_result`/`transcript_result`/`webhook_result`) maps the public `text`/`full_text` straight from the native `text`/`full_text`. V1 `transcribe.py` uses `task="transcribe"` (native), same as V2. **So the public FIELD STRUCTURE is identical across V1 and V2 in code** — `text`/`fullText` = native in both; English lives in `*_translated`.

**Therefore the observed "V1=English / V2=native in the main fields" must come from one (or both) of [H]:**
1. **V2 translation failing** (defect B / C): English genuinely absent or wrong, so the English-bearing field (`*_translated`) is empty/native/garbage → whatever field Rhymecall reads looks non-English.
2. **V1 production delivered English in the field Rhymecall reads** via a path not in the default code (e.g. a translate-mode/config or Rhymecall reading `full_text_translated`), while V2's that-field content is now wrong.

**What I need to finalize A (one-line, contract-preserving):** from the audit — (i) which exact field Rhymecall consumes as the transcript (`text`/`fullText` vs `textTranslated`/`fullTextTranslated`), and (ii) V1-vs-V2 sample values for that field. Then the minimal fix is: **ensure that field carries validated English, preserve native internally (result_json + admin views), add NO new public field, change NO contract.** Likely shape: in `public.py`, the public transcript field is populated from the English translation when a translation was requested, with native retained in the stored result for admin/diagnostics.

**⚠ Contract-test caveat [C]:** `tests/test_rhymecall_contract.py` currently asserts public `text` == NATIVE and `text_translated` == English — it captured the **current (regressed) V2 behavior** as the "contract." If A restores V1's English-in-`text` semantics, those fixtures must be **corrected to the true V1 contract** (English in the consumed field). The 13 tests remain, with corrected fixtures — this is a fixture correction, not scope expansion.

**Exact functions:** `public.py:public_result / transcript_result / webhook_result`; `runner_v2.transcribe_only_v2` result assembly (`full_text`/`full_text_translated`); `runner.py` (V1, reference).

## B. Translation quality & false completeness flags  [C root cause]
**Root cause [C]:** `runner_v2._translate_turns` counts a turn as translated iff `txt.strip() and not unresolved`, where `unresolved` only checks for a `translation_unresolved` warning. There is **no check that the output is actually English / changed / sane.** So:
- **unchanged non-English text** returned by the model (echoed input) → non-empty, no unresolved warning → counts as translated;
- **mixed-script** output → counts as translated;
- → `translation.complete` passes despite bad English (the 216 recordings).
- **Numeric corruption** (twenty-five→fifteen) and **hallucinated/repeated** output are not detected (the translator has `_looks_repetitive` for the model loop but no numeric/entity preservation check).

**Minimal fix:** add quality SIGNALS (not a sole test) in `ollama_translator` + `_translate_turns`:
- English-script ratio of the output (Latin vs source-script) as ONE signal;
- "output ≈ input" (unchanged) detection;
- numeric/identifier preservation check (digits present in source must appear in output);
- repetition guard already exists — surface it.
A turn failing these counts as **unresolved** (not translated) → completeness reflects reality + a warning; bounded retry via the existing P0.14 path. **Script alone never establishes correctness** — it's one gate among several; true accuracy is Box's reference check.

**Exact functions:** `backend/engines/translation/ollama_translator.py` (`_attempt` output validation, `translate`); `runner_v2._translate_turns` + `translation_status`; `runner_v2._material_incomplete`.

## C. English speech routed through Indic Core  [H — needs audio validation]
**Code fact [C]:** `router.DEFAULT_ROUTES`: `en`→`[whisper_turbo, whisper_large_v3]` (correct); Indic codes (`ml/hi/ta/...`)→`[indic_core, ...]`; `accented_en`→`[whisper_turbo, indic_core]`. So English audio reaches Indic Core ONLY when **LID labels it as an Indic language** (recording-, speaker-, or chunk-level) or via the `accented_en`→indic_core fallback when Whisper is rejected. Indic Core then transcribes English phonetically in Malayalam script.
**Hypothesis [H]:** the SpeechBrain VoxLingua107 LID and/or `language_profile` over-assign Indic labels on code-switched / accented / short English (and the profile `primary` can override per-chunk). The audit's "837 suspected misclassifications" are **not confirmed without audio**.
**Investigation (no speculative fix):** evaluate recording/speaker/chunk decisions on the audit's sample with reference audio; quantify the `accented_en`→indic_core fallback rate; check the per-chunk LID vs profile.primary precedence.
**Exact functions:** `engines/language/language_profile.py` (`build_recording_profile`, `segment_language`); `engines/language/speechbrain_lid.py`; `engines/asr/router.route`; `runner_v2` seg_langs loop + `_transcribe_chunk` fallback walk.

## D. Hallucination on Arabic-labelled / silence  [H — needs audio]
**Hypothesis [H]:** LID labels noise/near-silence/music as `ar` (or another language) → routed to a model that hallucinates invented phrases on non-speech (32/40 Arabic). Related to VAD/silence handling and the lack of output validation against the acoustic signal.
**Investigation:** review `vad`/`MIN_SPEECH` gating per chunk, LID confidence thresholds, the fallback decision, and model-output sanity (repetition/implausible-script already partially covered by `quality_validator`). The empty/looping guards exist (P0.18) but don't catch confident hallucination.
**Exact functions:** `engines/language/*` (LID + confidence), `pipeline/vad.py`, `engines/asr/quality_validator.py`, `runner_v2._classify_empty_chunk` (silence vs speech), `indic_core`/`whisper_engine` output.

## E. Validation
- Targeted regression cases per confirmed defect (CPU, offline): B completeness-rejects-non-English/mixed-script/unchanged/number-corruption; A public field carries English + native preserved; C routing decision given a known LID label; D silence→no hallucinated text.
- **Box later:** real reference audio + verified English references for accuracy acceptance (CPU tests can't establish translation accuracy).
- The 13 Rhymecall contract tests stay green (with A's fixture correction to true V1 semantics).

## Minimal correction plan (ordered; each its own tested commit, gated on this RCA's approval)
1. **A (public English semantics)** — once the audit confirms the consumed field: map the public transcript field to validated English, native retained internally; correct the contract fixtures to V1 semantics. Smallest, highest-impact, Rhymecall-visible fix.
2. **B (translation quality + honest completeness)** — add the script/unchanged/numeric/repetition signals; non-English/mixed-script → unresolved → completeness truthful + warning; bounded retry.
3. **C (routing)** — only after audio-validated evidence: tighten LID→Indic assignment / `accented_en` fallback; no forced guesses.
4. **D (hallucination)** — after C: silence/non-speech + confidence gating + output sanity.

**Not in scope:** any Rhymecall change, new public fields, historical reprocessing, GPU runs. **Rollback to V1 is already approved and remains the production posture** until these land and Box validates.

---

## Investigation update (after the Box handover + repro)

### A — reconciled root cause [C], implementation HELD
The handover §2 resolves the earlier puzzle: **V1's Whisper labelled most calls `en` and wrote English
directly into `turns[].text`** (its translate step was skipped, `runner.py:173`), so V1's `text`/`fullText`
were English. **V2's internal assembly stores the NATIVE transcript in `turns[].text`** (`runner_v2.py:522`
`text = res.native_text` → `:546` `"text": text`) and `full_text` = join(native) (`:627`); English lives in
`text_translated`/`full_text_translated`. `public.py` passes `text`/`full_text` through faithfully — **it is
not the cause.** → the fix belongs in **V2 transcript assembly** (populate the delivered transcript field
with English when a translation was produced, keep native in the stored result for admin/diagnostics),
**not in `public.py`**, exactly as instructed. HELD pending approval of the specific assembly change.
Repro R1 confirms (webhook `fullText` still native). The contract fixtures assert the CURRENT (regressed)
`text`=native; §2 is historical-V1 evidence that this is wrong semantics, so a fixture correction will be
proposed WITH the A change (not before).

### C — exact routing decisions [C code / H audio], investigation only
English reaches Indic Core via two decision points, both in `engines/language/language_profile.py`
`segment_language` + `engines/asr/router.route`:
1. **Short turns (<`_MIN_SEG_S`=1.5s)** skip per-chunk LID and inherit the speaker's, then the call's,
   dominant language; on an `ml` call an English snippet becomes `ml` → `route("ml")[0]=indic_core`
   (repro R4b). 17% of phonetic-English turns.
2. **≥1.5s turns**: a confident, in-profile code wins; if the detector labels English audio as `ml`/`te`
   (telephone accuracy is unverified per `speechbrain_lid.py`) it routes to Indic Core (repro R4c). The
   out-of-profile guard only rejects codes NOT already in the call profile, so English-mislabelled-as-the-
   call-language is NOT caught. 83% of phonetic-English turns were ≥1.5s → **the detector is the primary
   cause**, confirmable only with audio.
**Blocker to a safe fix:** per-turn detector code+confidence are **not stored** → add that observability
first (overlaps admin/instrumentation telemetry), then the handover's E3 options (Whisper second-opinion;
re-run phonetic-English turns through the English route; threshold change) — all gated on human-labelled
real audio (E3 acceptance). No speculative routing change now.
