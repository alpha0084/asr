"""Live system metrics for the admin dashboard.

Cheap, dependency-free probes (no psutil): GPU via nvidia-smi, RAM via /proc/meminfo,
loaded LLMs via the Ollama /api/ps endpoint, API traffic via an in-process rolling
counter, and worker/queue load via the durable queue. Everything is best-effort —
any probe that fails returns None/empty so the dashboard degrades gracefully.
"""
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from collections import deque

from . import db, jobs

_HIT_WINDOW = 300.0                 # keep 5 min of request timestamps
_hits: deque = deque()
_hit_lock = threading.Lock()


def record_hit():
    """Called by the HTTP middleware for every API request (traffic-load signal)."""
    now = time.time()
    with _hit_lock:
        _hits.append(now)
        cutoff = now - _HIT_WINDOW
        while _hits and _hits[0] < cutoff:
            _hits.popleft()


def _traffic() -> dict:
    now = time.time()
    with _hit_lock:
        cutoff = now - _HIT_WINDOW
        while _hits and _hits[0] < cutoff:
            _hits.popleft()
        times = list(_hits)
    last_10 = sum(1 for t in times if t >= now - 10)
    last_60 = sum(1 for t in times if t >= now - 60)
    return {"rps": round(last_10 / 10.0, 2), "rpm": last_60, "last_5min": len(times)}


def _num(x):
    """Parse an nvidia-smi field to int, tolerating '[N/A]' / blanks → None."""
    try:
        return int(float(x))
    except Exception:
        return None


def _gpu():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
             "power.draw,power.limit,clocks.sm,fan.speed",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        gpus = []
        for line in out.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 5:
                mu, mt = _num(p[2]) or 0, _num(p[3]) or 0
                gpus.append({"name": p[0], "util": _num(p[1]) or 0,
                             "mem_used": mu, "mem_total": mt,
                             "mem_pct": round(100 * mu / mt) if mt else 0,
                             "temp": _num(p[4]),
                             "power_w": _num(p[5]) if len(p) > 5 else None,
                             "power_limit_w": _num(p[6]) if len(p) > 6 else None,
                             "clock_mhz": _num(p[7]) if len(p) > 7 else None,
                             "fan_pct": _num(p[8]) if len(p) > 8 else None})
        return gpus or None
    except Exception:
        return None


def _ram():
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                info[k.strip()] = int(v.strip().split()[0])  # kB
        total = info.get("MemTotal", 0) / 1048576
        avail = info.get("MemAvailable", 0) / 1048576
        used = max(0.0, total - avail)
        swap_t = info.get("SwapTotal", 0) / 1048576
        swap_f = info.get("SwapFree", 0) / 1048576
        return {"total_gb": round(total, 1), "used_gb": round(used, 1),
                "avail_gb": round(avail, 1), "used_pct": round(100 * used / total) if total else 0,
                "swap_used_gb": round(swap_t - swap_f, 1), "swap_total_gb": round(swap_t, 1)}
    except Exception:
        return None


_cpu_prev = None            # last (total, idle) jiffies — lets us compute util% with no sleep
_cpu_lock = threading.Lock()


def _cpu():
    """CPU load, dependency-free. util_pct is a delta against the previous snapshot call
    (None on the very first call — no baseline yet); load averages are instantaneous."""
    global _cpu_prev
    cores = os.cpu_count() or 1
    out = {"cores": cores, "util_pct": None, "load1": None, "load5": None, "load15": None,
           "load1_pct": None}
    try:
        with open("/proc/loadavg") as f:
            l1, l5, l15 = (float(x) for x in f.read().split()[:3])
        out.update({"load1": round(l1, 2), "load5": round(l5, 2), "load15": round(l15, 2),
                    "load1_pct": round(100 * l1 / cores)})
    except Exception:
        pass
    try:
        with open("/proc/stat") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)   # idle + iowait
        total = sum(parts)
        with _cpu_lock:
            prev = _cpu_prev
            _cpu_prev = (total, idle)
        if prev and total > prev[0]:
            dt, di = total - prev[0], idle - prev[1]
            out["util_pct"] = max(0, min(100, round(100 * (dt - di) / dt)))
    except Exception:
        pass
    return out


def _disk():
    """Filesystem usage for the data mount + the recordings store vs its ingest budget."""
    try:
        from .config import DATA_DIR, RECORDING_STORE_DIR, INGEST_MAX_STORAGE_BYTES
        du = shutil.disk_usage(str(DATA_DIR))
        rec_bytes = 0
        try:
            for dirpath, _dirs, files in os.walk(str(RECORDING_STORE_DIR)):
                for fn in files:
                    try:
                        rec_bytes += os.path.getsize(os.path.join(dirpath, fn))
                    except OSError:
                        pass
        except Exception:
            rec_bytes = None
        gb = 1073741824
        d = {"total_gb": round(du.total / gb, 1), "used_gb": round(du.used / gb, 1),
             "free_gb": round(du.free / gb, 1),
             "used_pct": round(100 * du.used / du.total) if du.total else 0}
        if rec_bytes is not None:
            budget = INGEST_MAX_STORAGE_BYTES or 0
            d["recordings_gb"] = round(rec_bytes / gb, 2)
            d["recordings_budget_gb"] = round(budget / gb, 1) if budget else None
            d["recordings_pct"] = round(100 * rec_bytes / budget) if budget else None
        return d
    except Exception:
        return None


def _ollama_loaded():
    """Models currently resident in the dedicated Ollama (VRAM), via /api/ps."""
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/ps", timeout=4) as r:
            data = json.load(r)
        return [{"name": m.get("name"),
                 "vram_mb": round((m.get("size_vram") or m.get("size") or 0) / 1048576)}
                for m in data.get("models", [])]
    except Exception:
        return []


def _workers():
    c = db.queue_counts()
    running = jobs.queue_status().get("running", [])
    active = len(running)
    conc = jobs.current_concurrency()          # live value (settable from the admin panel)
    return {"concurrency": conc,
            "active": active,
            "load_pct": round(100 * active / conc) if conc else 0,
            "overloaded": (c.get("queued", 0) > 0 and active >= conc),
            "queued": c.get("queued", 0), "running": c.get("running", 0),
            "done": c.get("done", 0), "error": c.get("error", 0),
            "active_stages": c.get("active_stages", 0),
            "jobs": running}


def headroom(gpu=None, ram=None) -> dict:
    """Max worker concurrency the current free VRAM/RAM can safely support — this is what the
    admin concurrency control validates against. Because the Whisper/pyannote models are loaded
    ONCE and shared across workers, each extra worker's marginal cost is just its per-inference
    activation; we still hold a VRAM/RAM reserve free for the co-located production stack."""
    from .config import (WORKER_VRAM_MB, WORKER_RAM_GB, VRAM_RESERVE_MB,
                         RAM_RESERVE_GB, MAX_WORKER_CONCURRENCY)
    cur = jobs.current_concurrency()
    gpu = gpu if gpu is not None else _gpu()
    ram = ram if ram is not None else _ram()
    vram_free = (gpu[0]["mem_total"] - gpu[0]["mem_used"]) if gpu else None
    ram_free = ram["avail_gb"] if ram else None
    by_vram = (cur + max(0, (vram_free - VRAM_RESERVE_MB) // WORKER_VRAM_MB)
               if vram_free is not None else MAX_WORKER_CONCURRENCY)
    by_ram = (cur + max(0, int((ram_free - RAM_RESERVE_GB) / WORKER_RAM_GB))
              if ram_free is not None else MAX_WORKER_CONCURRENCY)
    caps = {"GPU VRAM": int(by_vram), "system RAM": int(by_ram), "hard cap": MAX_WORKER_CONCURRENCY}
    max_safe = max(1, min(caps.values()))
    limited_by = min(caps, key=caps.get)
    return {"current": cur, "max_safe": max_safe, "hard_cap": MAX_WORKER_CONCURRENCY,
            "limited_by": limited_by, "vram_free_mb": vram_free, "ram_free_gb": ram_free,
            "per_worker_vram_mb": WORKER_VRAM_MB, "per_worker_ram_gb": WORKER_RAM_GB,
            "autoscale": jobs.autoscale_enabled(), "baseline": jobs.current_baseline(),
            "autoscale_max": jobs.autoscale_max()}


def snapshot() -> dict:
    gpu = _gpu()
    ram = _ram()
    return {
        "ts": int(time.time()),
        "gpu": gpu,
        "ram": ram,
        "cpu": _cpu(),
        "disk": _disk(),
        "models_loaded": _ollama_loaded(),
        "traffic": _traffic(),
        "workers": _workers(),
        "headroom": headroom(gpu, ram),   # drives the live "max safe" in the concurrency control
    }
