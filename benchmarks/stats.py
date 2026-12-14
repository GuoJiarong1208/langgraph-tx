"""Descriptive and paired inferential statistics shared by all benchmarks.

Implements pure-Python statistics aligned with controlled paired/factorial designs:
- Descriptive stats: mean, sd, median, Q1, Q3, IQR, P95
- Paired continuous test: Wilcoxon signed-rank test (exact for n <= 16, normal approx with tie correction for n > 16)
- Paired binary test: Exact two-sided McNemar binomial test
- Family-wise significance: Holm-adjusted p-values within each concurrency group
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any


def percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * fraction
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(sorted_values[low])
    weight = pos - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def descriptive_stats(values: Iterable[float]) -> dict[str, float | int] | None:
    data = sorted(float(v) for v in values)
    if not data:
        return None
    q1 = percentile(data, 0.25)
    med = percentile(data, 0.50)
    q3 = percentile(data, 0.75)
    return {
        "n": len(data),
        "mean": statistics.fmean(data),
        "sd": statistics.stdev(data) if len(data) > 1 else 0.0,
        "median": med,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "p95": percentile(data, 0.95),
    }


def _average_ranks(abs_diffs: Sequence[float]) -> tuple[list[float], list[int]]:
    indexed = sorted(enumerate(abs_diffs), key=lambda pair: pair[1])
    ranks = [0.0] * len(abs_diffs)
    tie_sizes: list[int] = []
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def _exact_wilcoxon_p_two_sided(ranks: Sequence[float], observed_w: float) -> float:
    # Exact null distribution over all 2^n sign assignments using integer-scaled ranks (x2).
    scaled = [int(round(r * 2)) for r in ranks]
    obs = int(round(observed_w * 2))
    total_rank = sum(scaled)
    target = min(obs, total_rank - obs)
    counts: Counter[int] = Counter({0: 1})
    for r in scaled:
        nxt: Counter[int] = Counter()
        for s, c in counts.items():
            nxt[s] += c
            nxt[s + r] += c
        counts = nxt
    tail = sum(c for s, c in counts.items() if s <= target)
    total = 1 << len(scaled)
    return min(1.0, 2.0 * tail / total)


def wilcoxon_signed_rank(treatment: Sequence[float], control: Sequence[float]) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on D_i = treatment_i - control_i."""
    if len(treatment) != len(control):
        raise ValueError("Paired sequences must have equal length")
    diffs = [float(a) - float(b) for a, b in zip(treatment, control)]
    diff_summary = descriptive_stats(diffs)
    nonzero = [d for d in diffs if d != 0.0]
    n_nz = len(nonzero)
    if n_nz == 0:
        return {
            "test": "wilcoxon_signed_rank",
            "n_pairs": len(diffs),
            "n_nonzero": 0,
            "median_diff": 0.0 if diffs else None,
            "iqr_diff": 0.0 if diffs else None,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "p_value": 1.0 if diffs else None,
            "significant_005": False,
        }
    ranks, tie_sizes = _average_ranks([abs(d) for d in nonzero])
    w_plus = sum(r for d, r in zip(nonzero, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(nonzero, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)
    if n_nz <= 16:
        p_value = _exact_wilcoxon_p_two_sided(ranks, w_stat)
    else:
        mean_w = n_nz * (n_nz + 1) / 4.0
        tie_term = sum(t * (t * t - 1) for t in tie_sizes) / 48.0
        var_w = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0 - tie_term
        if var_w <= 0:
            p_value = 1.0
        else:
            z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
            p_value = min(1.0, math.erfc(max(0.0, z) / math.sqrt(2.0)))
    return {
        "test": "wilcoxon_signed_rank",
        "n_pairs": len(diffs),
        "n_nonzero": n_nz,
        "median_diff": diff_summary["median"] if diff_summary else None,
        "iqr_diff": diff_summary["iqr"] if diff_summary else None,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "p_value": p_value,
        "significant_005": p_value < 0.05,
    }


def mcnemar_test(treatment_events: Sequence[bool | int], control_events: Sequence[bool | int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary indicators (e.g. crash, violation, completion)."""
    if len(treatment_events) != len(control_events):
        raise ValueError("Paired sequences must have equal length")
    a_only = sum(bool(a) and not bool(b) for a, b in zip(treatment_events, control_events))
    b_only = sum(not bool(a) and bool(b) for a, b in zip(treatment_events, control_events))
    n_disc = a_only + b_only
    if n_disc == 0:
        p_value = 1.0 if treatment_events else None
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc)
        p_value = min(1.0, 2.0 * tail)
    return {
        "test": "mcnemar_exact",
        "n_pairs": len(treatment_events),
        "treatment_only": a_only,
        "control_only": b_only,
        "p_value": p_value,
        "significant_005": bool(p_value is not None and p_value < 0.05),
    }


def _paired_rows(
    rows: Sequence[dict[str, Any]],
    unit_key: str,
    treatment_arm: str,
    control_arm: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    by_unit: dict[Any, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["arm"] in (treatment_arm, control_arm):
            by_unit[row[unit_key]][row["arm"]] = row
    return [
        (pair[treatment_arm], pair[control_arm])
        for _, pair in sorted(by_unit.items(), key=lambda item: str(item[0]))
        if treatment_arm in pair and control_arm in pair
    ]


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Adjust one family of p-values with the Holm step-down procedure."""
    ordered = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, (index, value) in enumerate(ordered):
        running = max(running, (len(p_values) - rank) * value)
        adjusted[index] = min(1.0, running)
    return adjusted


def _p_value_entries(node):
    if isinstance(node, dict):
        if node.get("p_value") is not None:
            yield node
        for value in node.values():
            yield from _p_value_entries(value)


def _apply_holm_family(tests: dict[str, Any]) -> None:
    entries = list(_p_value_entries(tests))
    adjusted = holm_adjust([entry["p_value"] for entry in entries])
    for entry, p_adjusted in zip(entries, adjusted):
        entry["p_adjusted"] = p_adjusted
        entry["significant_005"] = p_adjusted < 0.05
    tests["_multiple_comparison"] = {
        "method": "holm", "family": "all hypotheses within group", "m": len(entries),
    }


def build_hypothesis_tests(
    rows: Sequence[dict[str, Any]],
    *,
    unit_key: str,
    group_key: str | None = "agents",
    rerun_arm: str = "full_rerun",
    include_tokens: bool = True,
    include_queries: bool = True,
) -> dict[str, Any]:
    """Run standardized paired hypothesis tests (H1.1..H3.3) grouped by concurrency level."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        label = f"N={row[group_key]}" if group_key and group_key in row else "all"
        buckets[label].append(row)

    output: dict[str, Any] = {}
    for label, bucket in sorted(buckets.items()):
        tests: dict[str, Any] = {}

        # H1.1: local_repair vs langgraph_last_value (graph crash rate)
        pairs = _paired_rows(bucket, unit_key, "local_repair", "langgraph_last_value")
        if pairs:
            tests["H1.1_crash_vs_langgraph_last_value"] = mcnemar_test(
                [t.get("graph_errors", 0) > 0 for t, _ in pairs],
                [c.get("graph_errors", 0) > 0 for _, c in pairs],
            )

        # H1.2: local_repair vs langgraph_reducer (violation rate, completion rate, and constraint rejections)
        pairs = _paired_rows(bucket, unit_key, "local_repair", "langgraph_reducer")
        valid_pairs = [(t, c) for t, c in pairs if t.get("violations") is not None and c.get("violations") is not None]
        if valid_pairs:
            tests["H1.2_violation_vs_langgraph_reducer"] = mcnemar_test(
                [t["violations"] > 0 for t, _ in valid_pairs],
                [c["violations"] > 0 for _, c in valid_pairs],
            )
        if pairs:
            def _unit_completed(row: dict[str, Any]) -> bool:
                if row.get("graph_errors", 0) > 0 or (row.get("violations") or 0) > 0:
                    return False
                if "fulfilled" in row:
                    offered = row.get("offered", row.get("agents", 0))
                    return offered > 0 and row["fulfilled"] == offered
                return row.get("status") in {"committed", "merged"} and bool(
                    row.get("publication_matches_committed_version", True)
                )

            tests["H1.2_completion_vs_langgraph_reducer"] = mcnemar_test(
                [_unit_completed(t) for t, _ in pairs],
                [_unit_completed(c) for _, c in pairs],
            )
            if any("constraint_rejections" in t or "constraint_rejections" in c for t, c in pairs):
                tests["H1.2_rejection_vs_langgraph_reducer"] = mcnemar_test(
                    [t.get("constraint_rejections", 0) > 0 for t, _ in pairs],
                    [c.get("constraint_rejections", 0) > 0 for _, c in pairs],
                )

        # H2.1: local_repair vs two_pl (total_time_ms)
        pairs = _paired_rows(bucket, unit_key, "local_repair", "two_pl")
        if pairs:
            tests["H2.1_total_time_vs_two_pl"] = wilcoxon_signed_rank(
                [t["elapsed_ms"] for t, _ in pairs],
                [c["elapsed_ms"] for _, c in pairs],
            )

        # H3.1: local_repair vs full_rerun / whole_file (total_time, tokens, queries)
        pairs = _paired_rows(bucket, unit_key, "local_repair", rerun_arm)
        if pairs:
            tests[f"H3.1_total_time_vs_{rerun_arm}"] = wilcoxon_signed_rank(
                [t["elapsed_ms"] for t, _ in pairs],
                [c["elapsed_ms"] for _, c in pairs],
            )
            if include_tokens:
                tests[f"H3.1_tokens_vs_{rerun_arm}"] = wilcoxon_signed_rank(
                    [t.get("tokens", 0) for t, _ in pairs],
                    [c.get("tokens", 0) for _, c in pairs],
                )
            if include_queries:
                tests[f"H3.1_queries_vs_{rerun_arm}"] = wilcoxon_signed_rank(
                    [t.get("queries", 0) for t, _ in pairs],
                    [c.get("queries", 0) for _, c in pairs],
                )

        # H3.2 (2x2 orthogonal merger main effect): local_repair vs repair_only, merge_plus_rerun vs full_rerun
        for left, right, name in (
            ("local_repair", "repair_only", "H3.2_merger_effect_with_repair"),
            ("merge_plus_rerun", rerun_arm, "H3.2_merger_effect_with_rerun"),
            ("local_repair", "merge_plus_rerun", "H3.3_repair_effect_with_merger"),
            ("repair_only", rerun_arm, "H3.3_repair_effect_without_merger"),
        ):
            pairs = _paired_rows(bucket, unit_key, left, right)
            if pairs:
                entry: dict[str, Any] = {
                    "total_time_ms": wilcoxon_signed_rank(
                        [t["elapsed_ms"] for t, _ in pairs],
                        [c["elapsed_ms"] for _, c in pairs],
                    ),
                }
                if include_tokens:
                    entry["tokens"] = wilcoxon_signed_rank(
                        [t.get("tokens", 0) for t, _ in pairs],
                        [c.get("tokens", 0) for _, c in pairs],
                    )
                if include_queries:
                    entry["queries"] = wilcoxon_signed_rank(
                        [t.get("queries", 0) for t, _ in pairs],
                        [c.get("queries", 0) for _, c in pairs],
                    )
                tests[name] = entry

        if tests:
            _apply_holm_family(tests)
            output[label] = tests
    return output
