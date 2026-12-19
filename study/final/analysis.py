"""Predeclared matched estimands for the selected retirement evaluation."""

from argparse import ArgumentParser

from study.evaluation.manifest import load, read_sealed, run_path, write_sealed
import numpy as np

from .design import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, CURVE, DATASETS, FINAL_PURPOSE, LEAD, MAIN, PAIRS, PIN, REGULAR, TRANSFER,
)


def weighted_ratio(baseline, candidate, weights, resamples):
    """Ratio of weighted means with paired trace resampling within each family."""
    baseline = np.asarray(baseline, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (baseline.shape != candidate.shape or baseline.ndim != 2 or len(weights) != len(baseline)
            or len(resamples) != len(weights) or not np.isclose(weights.sum(), 1.)):
        raise ValueError("invalid matched stratum inputs")
    baseline_mean = float(weights @ baseline.mean(axis=1))
    candidate_mean = float(weights @ candidate.mean(axis=1))
    draw_means_base = weights @ np.stack([rows[indices].mean(axis=1)
                                         for rows, indices in zip(baseline, resamples, strict=True)])
    draw_means_candidate = weights @ np.stack([rows[indices].mean(axis=1)
                                              for rows, indices in zip(candidate, resamples, strict=True)])
    if baseline_mean <= 0 or np.any(draw_means_base <= 0):
        raise ValueError("zero reference denominator in the planned ratio")
    draws = 100 * (draw_means_base - draw_means_candidate) / draw_means_base
    return {
        "baseline_mean_charged_rows": baseline_mean, "candidate_mean_charged_rows": candidate_mean,
        "weighted_rows_saved": baseline_mean - candidate_mean,
        "savings_pct": 100 * (baseline_mean - candidate_mean) / baseline_mean,
        "paired_percentile_95_pct": [float(x) for x in np.quantile(draws, [.025, .975], method="linear")],
        "wins": int(np.sum(candidate < baseline)), "ties": int(np.sum(candidate == baseline)),
        "losses": int(np.sum(candidate > baseline)),
    }


def family_result(plan, evidence, dataset, family, slots, policy):
    cell = plan["cells"][f"{dataset}-{family}-k{slots}"]
    pairs = []
    for name, methods in cell["runs"].items():
        trace = plan["traces"][name]
        run_id = methods[policy]
        indexed = plan["runs"][run_id]
        result = evidence["runs"][run_id]
        if (result["run"] != indexed or indexed["trace_id"] != trace["trace_id"]
                or indexed["execution_seed"] != trace["execution_seed"]
                or indexed["dataset"] != dataset or indexed["payload_cap_bytes"] != slots * 2500
                or trace["workload"] != family or result["queries"] != 800):
            raise ValueError("evidence differs from the paired trace or frozen condition")
        pairs.append((trace["pair"], trace["trace_id"], result))
    if sorted(pair for pair, *_ in pairs) != list(range(1, PAIRS + 1)):
        raise ValueError("missing or duplicate pair")
    return [(trace_id, result) for _, trace_id, result in sorted(pairs)]


def mean_metric(strata, field, weights):
    return sum(weight * sum(row[field] for row in group) / len(group)
               for group, weight in zip(strata, weights, strict=True))


def summarize_policy(strata, weights):
    flat = [row for group in strata for row in group]
    queries = sum(r["queries"] for r in flat)
    metrics = {
        label: mean_metric(strata, field, weights) for label, field in (
            ("mean_charged_rows", "charges"), ("mean_prior_exact", "prior_exact"),
            ("mean_merged_exact", "merged_exact"), ("mean_precision", "mean_precision"),
            ("mean_recall", "mean_recall"), ("mean_oracle_input_tokens", "tokens_in"),
            ("mean_oracle_output_tokens", "tokens_out"), ("mean_helper_scores", "helper_scores"),
        )
    }
    misses = [sum(r[field] for r in flat) for field in ("misses", "precision_misses", "recall_misses")]
    return {
        **metrics, "queries": queries, "quality_misses": misses[0], "precision_misses": misses[1],
        "recall_misses": misses[2], "quality_miss_rate": misses[0] / queries,
        "min_precision": min(r["min_precision"] for r in flat),
        "min_recall": min(r["min_recall"] for r in flat),
        "mean_first200_charged_rows": sum(w * np.mean([r["cold_prefixes"]["200"]["charges"] for r in g])
                                          for g, w in zip(strata, weights, strict=True)),
        "mean_last200_charged_rows": sum(w * np.mean([r["tail_windows"]["200"]["charges"] for r in g])
                                         for g, w in zip(strata, weights, strict=True)),
        "policy_cpu_us_per_query": sum(r["policy_cpu_us"] for r in flat) / queries,
        "codec_cpu_us_per_query": sum(r["codec_cpu_us"] for r in flat) / queries,
        "peak_payload_bytes": max(r["peak_payload_bytes"] for r in flat),
        "peak_metadata_bytes": max(r["peak_metadata_bytes"] for r in flat),
    }


def panel(plan, evidence, dataset, families, slots, policies):
    weights = tuple(families.values())
    data = {p: [family_result(plan, evidence, dataset, family, slots, p) for family in families]
            for p in policies}
    keys = [[trace_id for trace_id, _ in group] for group in data[LEAD]]
    if any([[trace_id for trace_id, _ in group] for group in groups] != keys for groups in data.values()):
        raise ValueError("policies are not paired on the same frozen traces")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resamples = [rng.integers(PAIRS, size=(BOOTSTRAP_DRAWS, PAIRS)) for _ in families]
    charges = {policy: [[r["charges"] for _, r in group] for group in groups]
               for policy, groups in data.items()}
    summaries = {policy: summarize_policy([[r for _, r in group] for group in groups], weights)
                 for policy, groups in data.items()}
    contrasts = {}
    for baseline in policies:
        if baseline == LEAD:
            continue
        contrast = weighted_ratio(charges[baseline], charges[LEAD], weights, resamples)
        more_exact = summaries[LEAD]["mean_prior_exact"] - summaries[baseline]["mean_prior_exact"]
        fewer_merged = summaries[baseline]["mean_merged_exact"] - summaries[LEAD]["mean_merged_exact"]
        if not np.isclose(contrast["weighted_rows_saved"], more_exact + fewer_merged):
            raise ValueError("weighted charge ledger disagrees with the contrast")
        contrast.update(more_prior_exact=more_exact, fewer_merged_exact=fewer_merged,
                        per_family_rows_saved={
                            family: [int(a - b) for a, b in zip(base, current, strict=True)]
                            for family, base, current in zip(families, charges[baseline], charges[LEAD], strict=True)
                        })
        contrasts[baseline] = contrast
    alternatives = sorted(contrasts, key=lambda p: (summaries[p]["mean_charged_rows"], p))
    nonretirement = [p for p in alternatives if not p.startswith("ext:retirement-")]
    return {"dataset": dataset, "slots": slots, "weights": families, "policies": summaries,
            "lead_contrasts": contrasts, "best_observed_alternative": alternatives[0],
            "best_observed_nonretirement": nonretirement[0]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel", help="directory of a completed and audited full replay under runs/")
    out = run_path(parser.parse_args().panel)
    signature, plan = load(out)
    evidence_sha, evidence = read_sealed(out / "evidence.json")
    if plan["purpose"] != FINAL_PURPOSE or evidence["manifest_sha256"] != signature:
        raise ValueError("expected audited evidence for the full paired design")
    if evidence["runs"].keys() != plan["runs"].keys():
        raise ValueError("incomplete evaluation evidence")
    regular = {d: panel(plan, evidence, d, REGULAR, 16, MAIN) for d in DATASETS}
    adverse = {d: panel(plan, evidence, d, {"var_noisy": 1.}, 16, MAIN) for d in DATASETS}
    budget = {str(k): panel(plan, evidence, "reviews", REGULAR, k, CURVE)
              for k in (8, 12, 16, 20)}
    transfer = panel(plan, evidence, "reviews", {"spaced6": 1.}, 16, TRANSFER)
    scans = [{"dataset": r["dataset"], "workload": r["workload"], "pair": r["pair"],
              "requests": len(r["sequence"]), "scan_requests": r["scan_requests"]}
             for r in plan["traces"].values()]
    anchors = {key: evidence["runs"][key] for key, run in plan["runs"].items()
               if run["policy"] in ("none", "all")}
    write_sealed(out / "analysis.json", {
        "manifest_sha256": signature, "evidence_sha256": evidence_sha,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "primary_reviews_pin": regular["reviews"]["lead_contrasts"][PIN],
        "transfer_goemotions_pin": regular["goemotions"]["lead_contrasts"][PIN],
        "regular": regular, "adverse": adverse, "reviews_budget": budget,
        "reviews_spaced6": transfer, "realized_scans": scans, "anchors": anchors,
    })
    print(f"Wrote paired estimates and bootstrap intervals to {out / 'analysis.json'}.")


if __name__ == "__main__":
    main()
