# ASR_MAINTENANCE_MODE

**Plan for approval — no code changed.** Evidence from the live V1 code (identical on `feat/asr-v2`), Dec 2026. Non-negotiable: every accepted request stays recoverable and is eventually processed, whether V2 passes or fails.

## §1 Architecture finding (VERIFIED)
- **API + worker are ONE process.** `server.py:114-118` `@app.on_event("startup")` → `jobs.load_from_db()` → `jobs.start()` spawns worker threads (`jobs.py:205-211`, `daemon=True`) + an autoscaler thread (`jobs.py:364`) **inside the uvicorn `app` process**. The `app` compose service runs `uvicorn backend.server:app` (one container). **There is no separate worker container and no separate worker process.**
- **No existing pause switch** (`grep` for `_paused|maintenance` in `jobs.py` → none). Worker loop `_process_one()` (`jobs.py:389-402`) unconditionally claims `db.claim_transcribe()` / `claim_stage()`.
- **Autoscaler floors at baseline ≥1** (`jobs.py:193,196-198,299`), so you cannot reach 0 workers via the admin concurrency knob — at least one worker keeps claiming, and with autoscale on, lowering concurrency is re-bumped toward backlog. **⇒ there is no clean existing way to pause claiming.**

**Consequence:** stopping the `app` container to stop the worker also stops the API (and request acceptance). Keeping the API up while pausing the worker **requires a maintenance flag**, because they share a process.

## §1 Minimum safe change (proposed, NOT implemented)
Add a durable boolean setting `transcription_paused` (in the existing `settings` table, admin-toggleable) and honor it in exactly two places — a tiny, reversible change, no architecture rewrite:
1. `_process_one()` (`jobs.py:389`): if `settings.transcription_paused()`, do **not** claim — return False (loop idles on `_wake.wait(2.0)`). API + enqueue keep working.
2. `_autoscaler_loop()` (`jobs.py:302`): if paused, don't spawn/burst (demand treated as 0 above baseline; baseline workers idle harmlessly).
Optional GPU release hook on pause-enter: clear the faster-whisper model cache (`transcribe._faster_cache`), the pyannote singleton (`diarize._pipeline`), and `torch.cuda.empty_cache()` — frees most V1 VRAM for V2 **without** restarting the API (full release would need a process restart, which would drop the API — so prefer the unload hook; V2's `gpu_slot` handles the remainder).

## §2 Maintenance mode requirements — how they're met
- API online / auth / Postgres / persistence: unaffected (only the claim loop pauses).
- **Durable acceptance BEFORE success response (ALREADY TRUE):** `create_task` → `jobs.create_job` → `db.enqueue_recording` (synchronous `INSERT`, `db.py:170-175`) runs **before** the `202 {taskId,status:"queued"}` response (`server.py:166-189`). No success is returned until the row is persisted. Preserve this; do **not** add an incompatible maintenance response — queued acceptance already uses the normal contract.
- New jobs sit in `status='queued'` during the pause (see §6).

## §3 Graceful worker pause procedure (operator runbook, proposed)
1. Set `transcription_paused=true` (admin).
2. Workers finish their **current** job (claim loop just stops claiming NEW work); results persist via the normal `set_recording(status='done', result=...)` + `transcribed` webhook (`jobs.py:443-446`).
3. Confirm no rows in `status='running'` (admin `/queue`); any left after a reasonable drain → they're genuinely in-flight; wait or, on a stuck worker, restart the app (startup `requeue_running()` returns them to `queued`, `db.py:285-290`).
4. Optionally invoke the GPU-release hook.
5. **Do not** hand-edit statuses; rely on the atomic claim (`FOR UPDATE SKIP LOCKED`) + `requeue_running`.

## §8 Observability (propose surfacing via admin `/queue` + a maintenance view)
pending (`queued`) count, incoming rate, oldest-queued age, in-flight (`running`) count, done/error counts, recording-storage usage (if download-at-acceptance adopted), expiring-URL count, estimated backlog time (= pending × mean processing time), GPU free VRAM, API health. Configurable limits: max maintenance duration, max queue age, max queue size, max storage; on breach → **alert operator + prepare to resume V1**, never silently drop (see §13/§5).

## §10 Exit decision
- **A — V2 not ready:** stop V2, release V2 GPU, set `transcription_paused=false`, V1 drains the backlog, preserve benchmark artifacts, report blockers. **Never leave processing paused indefinitely** (enforce the max-duration limit).
- **B — V2 validated:** submit report, prepare migration (`ASR_V2_MIGRATION_PLAN.md`), **wait for explicit approval**, then activate V2 worker + ensure V1 stops claiming, drain backlog with V2. If the window expires before approval → resume V1.

## Max recommended maintenance duration
Bounded by the **shortest incoming recording-URL TTL** (see `ASR_QUEUE_DURABILITY.md §5`) unless recordings are persisted at acceptance. Until URL-expiry is resolved, treat the safe window as **well under the presigned-URL lifetime**, and prefer download-at-acceptance to decouple the window from URL TTL.
