"""Independently audit stored query evidence and derive matched contrasts."""

import math
import re

from budgeted.accounting import audit_trace

from .manifest import PACKED_VIEW_BYTES, ROWS, TARGETS, integer


TARGET_P = TARGETS["precision"]
TARGET_R = TARGETS["recall"]
TIMING_FIELDS = ("elapsed_us", "policy_us", "codec_us")
DIAGNOSTIC_FIELDS = {"reason", "switch_query", "observed_bins", "returned_bins", "pending_count"}
DIGEST = re.compile(r"[0-9a-f]{64}")


def decision_reason(row, cap, unit):
    if row["admitted"]:
        return "admitted_with_eviction" if row["evicted_ids"] else "admitted"
    if row["kept"]:
        return "incumbent_retained"
    if row["pid"] in row["evicted_ids"]:
        return "incumbent_evicted"
    return "candidate_exceeds_cap" if unit > cap else "candidate_rejected"


def validate_diagnostics(data, seen):
    if not isinstance(data, dict) or not data.keys() <= DIAGNOSTIC_FIELDS:
        raise ValueError("unexpected policy diagnostics")
    if "reason" in data and (not isinstance(data["reason"], str)
                             or not 0 < len(data["reason"]) <= 96):
        raise ValueError("invalid policy reason")
    switch = data.get("switch_query")
    if switch is not None and integer(switch, "switch query", 1) > seen:
        raise ValueError("cannot report a future switch")
    if "pending_count" in data and integer(data["pending_count"], "pending outcomes") > min(seen, 40):
        raise ValueError("invalid pending outcome count")
    observed, returned = data.get("observed_bins"), data.get("returned_bins")
    if observed is not None or returned is not None:
        if (not isinstance(observed, (list, tuple)) or not isinstance(returned, (list, tuple))
                or not 0 < len(observed) <= 64 or len(observed) != len(returned)):
            raise ValueError("invalid outcome bins")
        observed = [integer(value, "observed bin") for value in observed]
        returned = [integer(value, "returned bin") for value in returned]
        if any(yes > total for yes, total in zip(returned, observed, strict=True)):
            raise ValueError("returned bin exceeds observations")
        data = {**data, "observed_bins": observed, "returned_bins": returned}
    return data


def charge_totals(rows):
    return {
        "queries": len(rows), "charges": sum(r["calls"] for r in rows),
        "prior_exact": sum(r["exact_rows"] for r in rows),
        "merged_exact": sum(r["oracle_rows"] for r in rows),
        "misses": sum(not r["met"] for r in rows),
    }


def audit_run(run, trace, rows, metadata_cap, prefixes, tails=()):
    count = len(trace["sequence"])
    if not count or count != len(rows):
        raise ValueError("run length differs from its paired trace")
    cap = run["payload_cap_bytes"]
    ledger = audit_trace(rows, n_rows=ROWS, storage="packed", budget_bytes=cap)
    previous_diagnostics = {}
    switch = None
    precision_misses = recall_misses = 0
    for row, pid, time in zip(rows, trace["sequence"], trace["times"], strict=True):
        if (row["pid"], row["arrival_time"]) != (pid, time):
            raise ValueError("query record differs from its paired arrival")
        for metric in ("tp", "fp", "fn", "n_returned", "positive_count",
                       "metadata_bytes", "helper_calls", "tokens_in", "tokens_out", "tokens"):
            integer(row[metric], metric)
        if row["metadata_bytes"] > metadata_cap:
            raise ValueError("policy metadata cap exceeded")
        if row["tokens"] != row["tokens_in"] + row["tokens_out"]:
            raise ValueError("inconsistent charged oracle tokens")
        if (row["tp"] + row["fp"], row["tp"] + row["fn"]) != (
            row["n_returned"], row["positive_count"]
        ) or row["tp"] + row["fp"] + row["fn"] > ROWS:
            raise ValueError("invalid quality counts")
        p = row["tp"] / row["n_returned"] if row["n_returned"] else 1.0
        r = row["tp"] / row["positive_count"] if row["positive_count"] else 1.0
        if (row["precision"], row["recall"], row["met"]) != (p, r, p >= TARGET_P and r >= TARGET_R):
            raise ValueError("quality metrics disagree with counts")
        if not isinstance(row["met"], bool):
            raise ValueError("met must be boolean")
        precision_misses += p < TARGET_P
        recall_misses += r < TARGET_R
        if row["decision_reason"] != decision_reason(row, cap, PACKED_VIEW_BYTES):
            raise ValueError("decision reason disagrees with view accounting")
        if not DIGEST.fullmatch(row["retained_payload_sha256"]):
            raise ValueError("retained payload fingerprint is missing or malformed")
        for field in TIMING_FIELDS:
            value = row[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid timing field {field}")
        data = validate_diagnostics(row["policy_diagnostics"], row["index"] + 1)
        current_switch = data.get("switch_query")
        if (switch is None and current_switch not in (None, row["index"] + 1)
                or switch is not None and current_switch != switch):
            raise ValueError("inconsistent or retroactive policy switch")
        switch = current_switch
        previous_diagnostics = data
    return {
        **charge_totals(rows), "precision_misses": precision_misses, "recall_misses": recall_misses,
        "min_precision": min(row["precision"] for row in rows),
        "min_recall": min(row["recall"] for row in rows),
        "mean_precision": sum(row["precision"] for row in rows) / count,
        "mean_recall": sum(row["recall"] for row in rows) / count,
        "scan_requests": trace.get("scan_requests"),
        "tokens_in": sum(row["tokens_in"] for row in rows),
        "tokens_out": sum(row["tokens_out"] for row in rows),
        "helper_scores": sum(row["helper_calls"] for row in rows),
        "first_charges": ledger["first_calls"], "repeat_charges": ledger["repeat_calls"],
        "evictions": ledger["evictions"], "admissions": ledger["admissions"],
        "evicted_exact_rows": ledger["evicted_rows"], "rejected_exact_rows": ledger["rejected_rows"],
        "terminal_exact_rows": ledger["terminal_rows"],
        "peak_payload_bytes": ledger["peak_retained_bytes"],
        "peak_metadata_bytes": max(row["metadata_bytes"] for row in rows),
        "peak_combined_bytes": max(row["retained_bytes"] + row["metadata_bytes"] for row in rows),
        "policy_cpu_us": sum(row["policy_us"] for row in rows),
        "codec_cpu_us": sum(row["codec_us"] for row in rows),
        "engine_wall_us": sum(row["elapsed_us"] for row in rows),
        "cold_prefixes": {str(n): charge_totals(rows[:n]) for n in prefixes},
        "tail_windows": {str(n): charge_totals(rows[-n:]) for n in tails},
        "switch_query": switch,
        "final_policy_diagnostics": previous_diagnostics,
    }


def contrast(baseline, candidate):
    credited = candidate["prior_exact"] - baseline["prior_exact"]
    merged = baseline["merged_exact"] - candidate["merged_exact"]
    saved = baseline["charges"] - candidate["charges"]
    if baseline["queries"] != candidate["queries"] or credited + merged != saved:
        raise ValueError("unpaired charges or inconsistent decomposition")
    return {"queries": baseline["queries"], "baseline_charges": baseline["charges"],
            "candidate_charges": candidate["charges"], "saved_charges": saved,
            "more_prior_exact": credited, "fewer_merged_exact": merged,
            "baseline_misses": baseline["misses"], "candidate_misses": candidate["misses"]}


def matched_evidence(plan, summaries):
    pairs = []
    cells = []
    for cell, design in plan["cells"].items():
        reference = design["baseline"]
        grouped = {}
        for trace_name, methods in design["runs"].items():
            trace = plan["traces"][trace_name]
            baseline = summaries[methods[reference]]
            for candidate, key in methods.items():
                if candidate == reference:
                    continue
                run = plan["runs"][key]
                control = plan["runs"][methods[reference]]
                if any(run[field] != control[field] for field in (
                    "trace_id", "dataset", "execution_seed", "payload_cap_bytes"
                )):
                    raise ValueError("comparison differs in trace, execution seed, dataset or cap")
                current = summaries[key]
                pair = {
                    "cell": cell, "pair": trace["pair"], "trace_id": trace["trace_id"],
                    "baseline_run": control["run_id"], "candidate_run": key,
                    "baseline": reference, "candidate": candidate,
                    **contrast(baseline, current),
                    "cold_prefixes": {n: contrast(baseline["cold_prefixes"][n], summary)
                                      for n, summary in current["cold_prefixes"].items()},
                    "tail_windows": {n: contrast(baseline["tail_windows"][n], summary)
                                     for n, summary in current["tail_windows"].items()},
                }
                pairs.append(pair)
                grouped.setdefault(candidate, []).append(pair)
        for candidate, group in grouped.items():
            total = sum(pair["baseline_charges"] for pair in group)
            savings = sum(pair["saved_charges"] for pair in group)
            cells.append({
                "cell": cell, "baseline": reference, "candidate": candidate, "pairs": len(group),
                "wins": sum(pair["saved_charges"] > 0 for pair in group),
                "ties": sum(pair["saved_charges"] == 0 for pair in group),
                "mean_baseline_charges": total / len(group),
                "mean_candidate_charges": (total - savings) / len(group),
                "relative_saved_pct": 100 * savings / total if total else None,
                "baseline_misses": sum(pair["baseline_misses"] for pair in group),
                "candidate_misses": sum(pair["candidate_misses"] for pair in group),
                "queries_per_policy": sum(pair["queries"] for pair in group),
            })
    return cells, pairs
