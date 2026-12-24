"""Recording reconciliation + maintenance monitoring (review §5/§2C).

One place to answer "is every accepted recording accounted for, and where is each one?" — the basis
for safely approving a production pause. Composes the non-overlapping lifecycle buckets (db), storage
pressure, the maintenance/pause state, acquisition scheduling, and a bounded missing-file spot-check.
Read-only; no side effects.
"""
import os

from .. import db


def monitor() -> dict:
    """Operational snapshot for the maintenance dashboard (review §2C). Non-overlapping lifecycle
    counts + queue depths + oldest unacquired + soonest-expiring awaiting URL + scheduled retries +
    durable count + a missing-file spot-check + transcription backlog + storage pressure + pause."""
    lc = db.lifecycle_counts()
    try:
        from . import recording_store
        storage = recording_store.storage_status(count_store_bytes=True)
    except Exception as e:                       # never let monitoring crash on a storage probe
        storage = {"admit": None, "level": "unknown", "error": str(e)}
    maint = db.maintenance_status()

    # bounded missing-file spot-check: a durably_stored row whose file vanished is a durability hole
    sample = db.durably_stored_sample(limit=200)
    missing = [r["id"] for r in sample if r.get("local_path") and not os.path.exists(r["local_path"])]
    try:
        stranded = db.count_stranded_acquisitions()
    except Exception:
        stranded = None

    return {
        "lifecycle": lc,                         # exactly-one-bucket counts; sum == _total
        "awaiting_acquisition": lc.get("awaiting_acquisition", 0),
        "acquisition_running": lc.get("acquisition_running", 0),
        "acquisition_retry_scheduled": lc.get("acquisition_retry_scheduled", 0),
        "durably_stored": lc.get("durably_stored", 0),
        "oldest_unacquired_age_s": lc.get("oldest_unacquired_age_s"),
        "soonest_awaiting_expiry_in_s": lc.get("soonest_awaiting_expiry_in_s"),
        "unrecoverable_source": lc.get("unrecoverable_source", 0),
        "stranded_acquisition": stranded,        # stuck 'running' — NOT transcription-ready
        "transcription_backlog": (lc.get("transcription_queued", 0)
                                  + lc.get("transcription_running", 0)),
        "missing_files_in_sample": len(missing),
        "missing_file_ids": missing[:20],
        "storage": storage,
        "maintenance": {k: maint.get(k) for k in
                        ("paused", "paused_at", "changed_at", "drained", "fully_quiescent",
                         "queued", "running")},
    }


def reconcile_against_upstream(upstream_sources: list) -> dict:
    """Reconcile a provider-supplied list of recording source URLs/keys against accepted ASR jobs.
    Returns the ones we NEVER accepted (potential lost intake) — the report that finds MISSING
    recordings, not merely counts successful jobs (review §5). Matching is by exact source string;
    if the provider exposes stable object ids we can tighten this once confirmed."""
    missing = db.find_unaccepted_sources(upstream_sources or [])
    return {"upstream_total": len(upstream_sources or []), "accepted": len(upstream_sources or []) - len(missing),
            "missing_count": len(missing), "missing": missing[:200]}
