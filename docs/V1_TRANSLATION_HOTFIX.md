# V1 translation bounded-execution hotfix

**Branch:** `hotfix/v1-translation-deadline` (cut from `origin/main` = the deployed V1 source `c4d7fc6`; NOT
based on V2 / development). **Not deployed. Not merged.**

## Incident
~12:07–12:25 IST production near-stall. One Hindi recording spent **814 s** inside a single translation
call; with `WORKER_CONCURRENCY=3` sharing one Ollama/LLM, that worker was pinned and the queue backed up to
**190** recordings. Root cause: `llm.chat()` → `ollama.chat()` ran with **no timeout, no token cap, no
repetition stop**, so a model repetition loop generated effectively forever while holding the worker.

## Fix (smallest safe change — only `backend/llm.py` + `backend/pipeline/translate.py`)
Translation is now **bounded** and the generation is **streamed** so it can be stopped early and the model
released. The V1 runner already wraps `translate_turns` in try/except (native preserved, recording still
delivered on translation failure); this hotfix keeps that semantics and simply guarantees the call returns
in bounded time.

- `llm.chat_bounded` / `chat_json_bounded`: streamed generation with
  1. a per-call **wall-clock deadline** (checked between tokens),
  2. a hard **token cap** (`num_predict`) as a server-side backstop,
  3. early **repetition detection** on the partial output (token-run / dominant-token / repeated-phrase),
  4. a **client read timeout** bounding a stuck or never-first-token call.
  On any bound it **closes the stream**, which cancels the request **server-side** (the model actually
  stops — no abandoned client future with inference continuing), and raises `TranslationBounded`.
- `translate.translate_turns`: bounds every batch and the whole recording; a bounded batch is left
  untranslated (native text untouched) and the remaining batches continue until the overall budget is spent.

## Proposed deadline policy (all env-overridable, no redeploy needed to tune)
| Bound | Formula | Default for a 20-turn batch / typical 40-turn call |
|---|---|---|
| Per-batch deadline | `min(BATCH_MAX, BASE + PER_TURN·turns)` | `min(150, 20 + 4·20)` = **100 s** |
| Per-batch token cap | `min(TOK_MAX, TOK_BASE + TOK_PER_TURN·turns)` | `min(2048, 128 + 48·20)` = **1088** |
| Overall per-recording budget | `min(TOTAL_MAX, TOTAL_BASE + TOTAL_PER_TURN·turns)` | `min(600, 30 + 3·40)` = **150 s** |

Env knobs: `V1_TRANSLATE_BATCH_BASE_S` / `_BATCH_PER_TURN_S` / `_BATCH_MAX_S`, `V1_TRANSLATE_TOK_BASE` /
`_TOK_PER_TURN` / `_TOK_MAX`, `V1_TRANSLATE_TOTAL_BASE_S` / `_TOTAL_PER_TURN_S` / `_TOTAL_MAX_S`. The 814 s
incident would have been stopped at the 150 s per-batch cap (and earlier by repetition detection).

## Test results (CPU, stubbed ollama — `tests/test_v1_translation_bounded.py`, 8/8 pass)
normal completes + stream closed · long-but-valid completes · **runaway repetition** stopped without
draining an infinite stream (server-side cancel) · **deadline** stops a slow generation · stuck-call read
timeout → bounded (not a hang) · translate normal sets translations · **bounded batch preserves native**
text and continues · **overall budget** stops further batches · deadline policy scales with workload + is
capped. This demonstrates one pathological translation cannot indefinitely block subsequent recordings: the
worker is released in bounded time on every path.

## Contracts / scope
No change to `public.py` / webhooks (same `text_translated` / `full_text_translated` fields), model
selection, concurrency, Gemini config, or architecture. Rhymecall untouched.

## Remaining limitations
- Early-stop granularity is one check per `check_every` (20) tokens — a burst under that between checks is
  not caught until the next check (bounded by the deadline regardless).
- Repetition detection is conservative (needs a long, dominated output) to avoid false stops on legitimate
  repetition; a short non-repetitive-but-wrong generation is bounded only by the deadline/token cap.
- Server-side cancellation relies on the ollama client closing the HTTP stream on `.close()`; verified
  against the stub. Confirm against the live ollama build during the (separate, approved) validation.
- A bounded batch delivers with that batch untranslated (native preserved); it does not retry within the
  same run (retranscribe re-runs on demand, unchanged).

## Rollback
Single-commit, self-contained. To revert: `git revert <hotfix commit>` (or redeploy the prior `main`
`c4d7fc6`). The only behavioural change is that translation calls are now time/token/repetition-bounded;
reverting restores the unbounded `ollama.chat` call. No schema, config-file, or contract changes to undo.
