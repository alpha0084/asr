"""Shared daily budget for every Gemini consumer (the live-routing pipeline AND the
/gemini-draft page) -- they use the SAME GEMINI_API_KEY and therefore the SAME Google
free-tier daily quota (500 requests/day per project, confirmed on the project's AI
Studio rate-limit dashboard). One atomic counter, not two independent assumptions.

Resets at the same boundary Google's own quota resets at: midnight Pacific Time, a
FIXED daily reset (not a rolling 24h window) -- confirmed via Google's own docs.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

from . import config
from .db import _conn

_PACIFIC = ZoneInfo("America/Los_Angeles")


def _today_pacific():
    return datetime.now(_PACIFIC).date()


def try_reserve(budget: int | None = None) -> bool:
    """Atomically claims one unit of today's shared Gemini budget. Returns True if
    under budget (go ahead and call Gemini) or False if today's cap is already reached
    (caller falls back to the existing pipeline / rejects the request). Safe under
    concurrent callers -- a single INSERT ... ON CONFLICT ... RETURNING is one atomic
    statement in Postgres, so two workers reserving at once can't both slip through
    past the cap (the DB's row lock serializes them)."""
    budget = config.GEMINI_DAILY_BUDGET if budget is None else budget
    day = _today_pacific()
    with _conn() as c, c.cursor() as cur:
        cur.execute(
            "INSERT INTO gemini_quota(day, count) VALUES (%s, 1) "
            "ON CONFLICT (day) DO UPDATE SET count = gemini_quota.count + 1 "
            "WHERE gemini_quota.count < %s "
            "RETURNING count",
            (day, budget),
        )
        row = cur.fetchone()
    return row is not None


def used_today() -> int:
    day = _today_pacific()
    with _conn() as c, c.cursor() as cur:
        cur.execute("SELECT count FROM gemini_quota WHERE day = %s", (day,))
        row = cur.fetchone()
    return row[0] if row else 0
