from __future__ import annotations

from orthoglmm.runtime import (
    child_resource_delta,
    process_runtime_summary,
    resource_snapshot,
)


def test_resource_snapshot_reports_cpu_and_rss_fields():
    snap = resource_snapshot()

    assert snap["user_cpu_seconds"] >= 0.0
    assert snap["system_cpu_seconds"] >= 0.0
    assert snap["max_rss_mb"] >= 0.0


def test_process_runtime_summary_includes_elapsed_and_pid():
    summary = process_runtime_summary(1.5)

    assert summary["elapsed_seconds"] == 1.5
    assert summary["pid"] > 0
    assert summary["max_rss_mb"] >= 0.0


def test_child_resource_delta_reports_nonnegative_rss_increase():
    before = {
        "user_cpu_seconds": 1.0,
        "system_cpu_seconds": 2.0,
        "max_rss_mb": 100.0,
    }
    after = {
        "user_cpu_seconds": 1.5,
        "system_cpu_seconds": 2.25,
        "max_rss_mb": 90.0,
    }

    delta = child_resource_delta(before, after)

    assert delta["child_user_cpu_seconds"] == 0.5
    assert delta["child_system_cpu_seconds"] == 0.25
    assert delta["child_max_rss_mb_cumulative"] == 90.0
    assert delta["child_max_rss_mb_increase"] == 0.0
