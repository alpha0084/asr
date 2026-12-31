# Admin dashboard — validation guide & feature matrix

Branch `feat/asr-admin-v2-release` (based on deployed V2 `6140a24`, with the frozen P0 speaker-label
fix `25760d2` merged in). **Not deployed.** This document is what the Box runs to validate the
dashboard independently before any approval.

## 1. Regression (CPU — runs anywhere)

Tests are standalone scripts (each has a `__main__` runner; some `sys.exit()` at import, which breaks
`pytest` collection — run them as scripts):

```bash
source .venv/bin/activate
for f in tests/test_*.py; do [ "$f" = "tests/test_candidate_arms_e2e.py" ] && continue; \
  python "$f" >/dev/null 2>&1 && echo "ok $f" || echo "FAIL $f"; done
python tests/test_candidate_arms_e2e.py     # run separately (numpy-stub collection order)
```

Expected: **all green** — 57 standalone files + `candidate_arms`. Includes the 14 Rhymecall contract
tests (`test_rhymecall_contract.py`) and the new dashboard suites
(`test_admin_recording_sort.py`, `test_admin_monitoring_queues.py`, `test_admin_security.py`,
`test_admin_v2_status.py`).

## 2. API compatibility

- Public API + webhook contracts are **unchanged** by the dashboard work — all dashboard additions
  are new `/admin/api/*` routes. Confirm with `test_rhymecall_contract.py` (14/14).
- The only shared-file change is `server.py`: the legacy `/api/jobs/{id}/audio` is now admin-gated
  (S7). No public route changed.

## 3. Real-PostgreSQL validation (run on the Box, isolated DB)

The Mac unit tests stub the DB; this confirms the new SQL (ORDER BY whitelist, per-stage GROUP BYs,
V2 JSONB aggregates) runs on a real Postgres. Point it at an **isolated** test DB — never production:

```bash
TEST_DATABASE_URL='host=... port=... dbname=asr_test user=...' \
  python tests/test_admin_postgres_integration.py
```

It seeds synthetic rows under a unique id prefix, exercises `list_recordings` (sort/direction),
`count_recordings`, `queue_stage_breakdown`, `v2_metrics`, `analytics_aggregates`, and deletes only
its own rows. `SKIP` (exit 0) when `TEST_DATABASE_URL` is unset.

## 4. Browser validation (run on the Box against a live instance)

> Screenshots cannot be produced Mac-side without a running server + browser. Capture them on the
> Box from a logged-in session, or script them with the Playwright snippet at the end.

Per-page checklist (log in first; the admin session cookie is HttpOnly + SameSite=strict):

| Page | Verify |
|---|---|
| Dashboard | GPU / GPU-mem / RAM / **CPU** / **Disk** / Worker gauges populate; "Now processing" + loaded models + traffic; concurrency control + autoscale; live pill flips to **stale** if the backend is paused |
| V2 Status | effective workers (not V1 saved), split throughput, overnight estimate, engine usage, translation/unresolved/fallback, admission counts; unmeasured values show **no data/unavailable** (never fabricated); IST/UTC toggle re-buckets |
| Analytics | charts render (lazy ECharts); date presets + custom range; IST/UTC toggle; "no data" ≠ zero |
| Queue | **four** stage panels (acquisition / transcription / postprocessing / webhook) with per-status chips + in-flight list; re-queue/delete failed (both **confirm**) |
| Recordings | search + status + date filters; **sortable** File/Status/Created headers (▲/▼, re-click toggles); pagination; **CSV/JSON export** downloads honour the active filters |
| Recording detail | opens as a **dedicated page**; authenticated audio plays; click ▶ on a turn seeks + auto-scrolls; native/English columns; speaker talk-share; summary; scorecard; back button |
| Containers / Models / Capacity / Scorecard / Summary / Webhooks / Keys / Admins | unchanged behaviour still works; destructive actions (revoke key, delete admin) **confirm** |
| Themes / layout | light + dark; sidebar collapse/rail; full-width; responsive at narrow widths; loading/empty/error states on each async panel |
| Security | logged-out access to `/admin/api/*` → 401; a mutating request without `X-CSRF-Token` (cookie-auth) → 403; `/api/jobs/{id}/audio` without a session → 401 |

Optional screenshot capture (Box, Node + Playwright installed):

```js
// node capture.js — logs in, screenshots each view
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  await p.goto(process.env.ADMIN_URL + '/admin');           // login page
  await p.fill('#lemail', process.env.ADMIN_EMAIL); await p.fill('#lpw', process.env.ADMIN_PW);
  await p.click('button[onclick="doLogin()"]'); await p.waitForTimeout(1500);
  for (const k of ['dashboard','v2status','analytics','queue','recordings']) {
    await p.evaluate(v => go(v), k); await p.waitForTimeout(1200);
    await p.screenshot({ path: `shot-${k}.png`, fullPage: true });
  }
  await b.close();
})();
```

## 5. Feature-completion matrix (requirements → status)

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Separate acquisition/transcription/postprocessing/webhook queue views | ✅ | `db.queue_stage_breakdown`, `GET /queue/stages`, `viewQueue` (4 panels) |
| 2 | Recording detail page: audio, timestamp nav, native/English, speaker, summary, scorecard | ✅ | `viewRecordingDetail` (page), `GET /tasks/{id}/audio`, `_summaryBlock`/`_scorecardBlock` |
| 3 | GPU/CPU/RAM/disk/model monitoring | ✅ | `metrics._cpu`/`_disk` + snapshot; dashboard CPU/Disk gauges |
| 4 | Historical analytics: throughput, processing times, engine usage, backlog, overnight clearance | ✅ | `/analytics` (B2) + `/v2-status` (throughput split, engine usage, overnight estimate, backlog) |
| 5 | Global date/time filtering + IST/UTC consistency | ✅ | global `TZ` pill; `fdate` TZ-aware; analytics/v2status/recordings honour it |
| 6 | Explorer filters, sorting, pagination, authorized exports | ✅ | existing filters/pagination + new sort (`3f9d8f7`) + `GET /tasks/export` CSV/JSON |
| 7 | Responsive full-width layout + loading/empty/error/stale states | ✅ | B1 layout; statepanels on queue/v2status/detail; `.dot-stale` live indicator |
| 8 | Security S3–S7 | ✅ | CSRF guard, cookie hardening + password policy, XSS sweep, destructive confirms, authed audio |
| 9 | Regression + API-compat + PostgreSQL + browser validation prep | ✅ | CPU suite green; contract tests; `test_admin_postgres_integration.py`; this guide |

## Known limitations / for Box
- **Screenshots** must be captured on a running Box instance (see §4) — not producible Mac-side.
- **Historical time-series** for resource usage (GPU/CPU/RAM) is a live snapshot only; it is **not
  retained**, so trend charts over past resource usage are intentionally absent (never fabricated).
- `v2_metrics` wait **durations** are not persisted → reported as `unavailable_not_persisted`
  (counts are real).
- Set `ADMIN_COOKIE_SECURE=1` in the HTTPS deployment so the session/CSRF cookies are Secure.
