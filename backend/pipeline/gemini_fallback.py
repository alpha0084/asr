"""Gemini as a LOCAL-FIRST quality fallback (V2 spec §26).

V1 routing is capacity-first (Gemini tried before Whisper). V2 inverts it: run local V2
first, and only escalate to Gemini when local quality is INSUFFICIENT, cloud processing is
PERMITTED for the tenant, and quota remains. Reuses the existing gemini_client + the shared
atomic gemini_quota (no new quota pool). Never silently swallows a Gemini failure — every
decision/outcome is returned with a reason and logged.

Modes (GEMINI_ROUTING_MODE):
  disabled               never call Gemini
  legacy_capacity_first  V1 behavior (handled in jobs.py, not here) — this module no-ops
  quality_fallback       escalate only on unresolved local quality issues  [V2 default target]
  explicit_override      always escalate (debug/compare)

This module DECIDES and (optionally) runs the escalation; it does not change V1 jobs.py.
The V2 runner calls should_escalate()/escalate() after assembling the local result.
"""
from __future__ import annotations

import logging

from .. import config

log = logging.getLogger(__name__)

# fraction of turns with unresolved quality warnings that trips a quality_fallback
_BAD_TURN_FRACTION = 0.34


def _quality_insufficient(result: dict) -> bool:
    turns = result.get("turns") or []
    if not turns:
        return bool(result.get("full_text", "").strip() == "")
    bad = sum(1 for t in turns if t.get("quality_warnings"))
    return (bad / len(turns)) >= _BAD_TURN_FRACTION


def should_escalate(result: dict, *, tenant_allows_cloud: bool,
                    mode: str | None = None) -> tuple[bool, str]:
    """Returns (escalate?, reason). Reason is always populated for observability."""
    mode = (mode or config.GEMINI_ROUTING_MODE).strip().lower()
    if mode in ("disabled", "legacy_capacity_first"):
        return False, f"mode={mode}"
    if config.GEMINI_REQUIRE_CLOUD_PERMISSION and not tenant_allows_cloud:
        return False, "cloud_permission_denied"
    if not config.GEMINI_API_KEY:
        return False, "no_api_key"
    if mode == "explicit_override":
        return True, "explicit_override"
    if mode == "quality_fallback":
        if _quality_insufficient(result):
            return True, "local_quality_insufficient"
        return False, "local_quality_ok"
    return False, f"unknown_mode={mode}"


def escalate(src: str, duration_seconds: float) -> dict | None:
    """Run the Gemini path (reusing the shared quota). Returns a Gemini result dict or None
    if quota is exhausted / Gemini errors — the caller keeps the local result and records
    the reason. Never raises into the pipeline."""
    from .. import gemini_quota
    from . import runner as v1_runner   # transcribe_with_gemini lives here (reused)
    if not gemini_quota.try_reserve():
        log.info("gemini_fallback: quota exhausted — keeping local result")
        return None
    try:
        res = v1_runner.transcribe_with_gemini(src)
        res.setdefault("params", {})["escalated_from"] = "v2_local"
        return res
    except Exception as e:
        log.warning("gemini_fallback: Gemini failed (%s: %s) — keeping local result",
                    type(e).__name__, e)
        return None
