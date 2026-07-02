"""Runtime and memory accounting helpers for CLI summaries."""

from __future__ import annotations

import os
import resource
from typing import Any


def _maxrss_to_mb(raw: int | float) -> float:
    """Convert platform-specific ``ru_maxrss`` units to MiB."""

    value = float(raw)
    if value < 0:
        return float("nan")
    # Linux reports KiB; macOS reports bytes. Values above 10^10 are almost
    # certainly bytes for the workloads this package records.
    return value / 1024.0 if value < 10**10 else value / (1024.0**2)


def current_rss_mb() -> float | None:
    """Return current process RSS in MiB when Linux ``/proc`` is available."""

    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def resource_snapshot(who: int = resource.RUSAGE_SELF) -> dict[str, float]:
    """Return CPU and max-RSS counters from ``resource.getrusage``."""

    usage = resource.getrusage(who)
    return {
        "user_cpu_seconds": float(usage.ru_utime),
        "system_cpu_seconds": float(usage.ru_stime),
        "max_rss_mb": _maxrss_to_mb(usage.ru_maxrss),
    }


def process_runtime_summary(elapsed_seconds: float) -> dict[str, Any]:
    """Return a JSON-friendly runtime summary for the current process."""

    usage = resource_snapshot(resource.RUSAGE_SELF)
    rss = current_rss_mb()
    summary: dict[str, Any] = {
        "elapsed_seconds": float(elapsed_seconds),
        "pid": os.getpid(),
        "user_cpu_seconds": usage["user_cpu_seconds"],
        "system_cpu_seconds": usage["system_cpu_seconds"],
        "max_rss_mb": usage["max_rss_mb"],
    }
    if rss is not None:
        summary["rss_mb"] = rss
    return summary


def child_resource_delta(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, float]:
    """Return child-process CPU deltas and max-RSS counters.

    ``RUSAGE_CHILDREN.ru_maxrss`` is cumulative for waited-for children, so the
    per-step RSS field is an increase over the previous cumulative maximum, not
    a guaranteed per-child peak. Scheduler accounting such as SLURM ``MaxRSS``
    remains the authoritative per-job memory source.
    """

    return {
        "child_user_cpu_seconds": after["user_cpu_seconds"]
        - before["user_cpu_seconds"],
        "child_system_cpu_seconds": after["system_cpu_seconds"]
        - before["system_cpu_seconds"],
        "child_max_rss_mb_cumulative": after["max_rss_mb"],
        "child_max_rss_mb_increase": max(0.0, after["max_rss_mb"] - before["max_rss_mb"]),
    }
