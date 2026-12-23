"""Shadow-mode runner (V2 spec §40 step 3).

Runs the V2 pipeline on a recording WITHOUT replacing the V1 result or firing any
customer-facing webhook — results land in a separate on-disk location for offline V1-vs-V2
comparison. This is the safe way to exercise V2 on real traffic before any rollout.

It is NOT wired into jobs.py. Integration (when approved) is a single guarded call in the
worker AFTER the V1 result is saved+webhooked, e.g.:

    if config.ASR_SHADOW_MODE:
        try: shadow.run_shadow(src, work_id=jid)
        except Exception: log.warning(...)   # shadow must never affect the live job

run_shadow must therefore swallow its own errors and never touch V1 state.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from ..config import DATA_DIR

log = logging.getLogger(__name__)
SHADOW_DIR = DATA_DIR / "_shadow_v2"


def run_shadow(src: str, work_id: str | None = None, **kwargs) -> dict | None:
    """Run V2 for comparison only. Writes <SHADOW_DIR>/<work_id>.json. Returns the result
    or None on failure. NEVER raises (so a shadow run can't break the live job) and NEVER
    emits a webhook or writes to the recordings table."""
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from .runner_v2 import transcribe_only_v2
        t0 = time.time()
        result = transcribe_only_v2(src, work_id=f"shadow_{work_id or 'x'}", **kwargs)
        result["_shadow"] = True
        result["_shadow_elapsed_s"] = round(time.time() - t0, 1)
        out = SHADOW_DIR / f"{work_id or 'shadow'}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        log.info("shadow V2 done for %s -> %s", work_id, out)
        return result
    except Exception as e:
        log.warning("shadow V2 failed for %s (%s: %s) — no effect on live job",
                    work_id, type(e).__name__, e)
        return None
