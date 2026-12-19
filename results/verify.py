"""Verify the frozen retirement evaluation exports using Python's standard library."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import io
from itertools import groupby, starmap
import json
import math
from operator import itemgetter, mul
from pathlib import Path
import re
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
DATA_FILES = {
    "README.md", "bootstrap-counts.csv", "lead-contrasts.tsv", "policy-metrics.tsv",
    "provenance.json", "runs.csv", "traces.csv", "verify.py",
}
DIGEST = re.compile(r"[0-9a-f]{64}")
KEY = itemgetter(0)
ANCHORS = {"none", "all"}
QUERY_FIELDS = (
    "run_id index calls exact_rows oracle_rows tp fp fn helper_calls tokens_in tokens_out "
    "n_features n_retained retained_bytes metadata_bytes admitted kept policy_us codec_us elapsed_us evicted_count"
).split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def body_sha(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def check_files():
    sums = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        require(DIGEST.fullmatch(digest) and name in DATA_FILES and name not in sums,
                f"invalid checksum entry {name}")
        sums[name] = digest
    require(sums.keys() == DATA_FILES, "checksum coverage differs")
    for name, digest in sums.items():
        require(file_sha(ROOT / name) == digest, f"export checksum differs for {name}")


def table(name, delimiter=","):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def compare(field, actual, expected):
    require(math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-9),
            f"{field}: calculated {actual}, expected {expected}")


def read_runs(provenance):
    design = provenance["design"]
    totals = provenance["totals"]
    master_seed = bytes.fromhex(design["master_seed_hex"])
    traces = {}
    seeds = set()
    for row in table("traces.csv"):
        name = row["trace"]
        dataset, family, pair = row["dataset"], row["family"], int(row["pair"])
        require(name not in traces and name == f"{dataset}-{family}-{pair:02d}" and
                1 <= pair <= design["pairs_per_cell"], f"unexpected trace {name}")
        require(DIGEST.fullmatch(row["trace_id"]) and int(row["queries"]) == design["queries_per_run"] and
                0 <= int(row["scan_requests"]) <= int(row["queries"]), f"invalid trace fields in {name}")
        for purpose in ("arrival", "execution"):
            label = f"{design['seed_domain']}:{dataset}:{family}:{pair}:{purpose}"
            expected = int.from_bytes(hashlib.blake2b(label.encode(), key=master_seed, digest_size=8).digest(), "little")
            require(int(row[f"{purpose}_seed"]) == expected, f"root seed mismatch for {name}")
        for stream in ("calendar", "keys", "scans"):
            label = f"cs50600-retirement:{stream}:{family}:{row['arrival_seed']}"
            expected = int.from_bytes(hashlib.blake2b(label.encode(), digest_size=8).digest(), "little")
            require(int(row[f"{stream}_seed"]) == expected, f"child seed mismatch for {name}")
        for key in ("arrival_seed", "execution_seed", "calendar_seed", "keys_seed", "scans_seed"):
            seed = int(row[key])
            require(seed not in seeds, f"duplicate seed in {name}")
            seeds.add(seed)
        traces[name] = row
    require(len(traces) == len({r["trace_id"] for r in traces.values()}) == totals["traces"], "trace count differs")

    matrix = {(cell["dataset"], cell["family"], cell["payload_bytes"]): cell for cell in design["cells"]}
    require(len(matrix) == len(design["cells"]) == totals["cells"], "cell count differs")
    runs, strata = {}, defaultdict(dict)
    original_bodies, original_files = set(), set()
    for row in table("runs.csv"):
        run_id = row["run_id"]
        name, policy, cap = row["trace"], row["policy"], int(row["payload_bytes"])
        trace = traces[name]
        dataset, family, pair = trace["dataset"], trace["family"], int(trace["pair"])
        key = dataset, family, cap, policy
        cell = matrix[dataset, family, cap]
        require(policy in cell["policies"] and pair not in strata[key], f"unexpected run condition {key}")
        identity = {"trace": name, "trace_id": trace["trace_id"], "dataset": dataset, "policy": policy,
                    "payload_cap_bytes": cap, "execution_seed": int(trace["execution_seed"])}
        require(run_id not in runs and run_id == body_sha(identity), f"run ID differs for {name}, {policy}")
        source_body, source_file = row["original_run_body_sha256"], row["original_run_file_sha256"]
        require(DIGEST.fullmatch(source_body) and source_body not in original_bodies and
                DIGEST.fullmatch(source_file) and source_file not in original_files, "invalid original source digest")
        original_bodies.add(source_body)
        original_files.add(source_file)
        numbers = {}
        for field, value in row.items():
            if field in {"trace", "run_id", "policy", "original_run_body_sha256", "original_run_file_sha256"}:
                continue
            numbers[field] = None if value == "" and field == "switch_query" else (
                float(value) if field.endswith(("_precision", "_recall", "_us")) else int(value))
        n = numbers
        require(n["queries"] == int(trace["queries"]) and n["charges"] == n["merged_exact"] - n["prior_exact"] and
                n["charges"] == n["first_charges"] + n["repeat_charges"] and
                n["charges"] == n["evicted_exact_rows"] + n["rejected_exact_rows"] + n["terminal_exact_rows"],
                f"charge ledger mismatch in {run_id}")
        require(max(n["precision_misses"], n["recall_misses"]) <= n["misses"] <=
                min(n["queries"], n["precision_misses"] + n["recall_misses"]) and
                0 <= n["min_precision"] <= n["mean_precision"] <= 1 and 0 <= n["min_recall"] <= n["mean_recall"] <= 1,
                f"invalid quality summary for {run_id}")
        require(0 <= n["peak_payload_bytes"] <= cap and 0 <= n["peak_metadata_bytes"] <= design["metadata_cap_bytes"],
                f"budget exceeded in {run_id}")
        for window in ("first200", "last200"):
            require(n[f"{window}_charges"] == n[f"{window}_merged_exact"] - n[f"{window}_prior_exact"],
                    f"{window} charge ledger mismatch in {run_id}")
        runs[run_id] = (trace, n)
        strata[key][pair] = n
    pairs = range(1, design["pairs_per_cell"] + 1)
    require(strata.keys() == {(*key, policy) for key, cell in matrix.items() for policy in cell["policies"]},
            "run conditions do not cover the frozen design")
    require(all(group.keys() == set(pairs) for group in strata.values()), "incomplete paired conditions")
    require(len(runs) == totals["runs"] and sum(run["queries"] for _, run in runs.values()) == totals["queries"],
            "run/query counts differ")
    return runs, {key: [group[pair] for pair in pairs] for key, group in strata.items()}


def panel_weights(tag, analysis):
    if tag in {"regular", "budget"}:
        return [(family, analysis["regular_weights"][family]) for family in analysis["regular_families"]]
    return [("var_noisy" if tag == "adverse" else tag, 1.0)]


def bootstrap_counts(provenance):
    analysis = provenance["analysis"]
    expected = analysis["regular_families"]
    pairs = provenance["design"]["pairs_per_cell"]
    with (ROOT / "bootstrap-counts.csv").open(encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        require(next(rows) == expected, "bootstrap family order differs")
        draws = [tuple(tuple(int(char, 16) for char in count) for count in row) for row in rows]
    require(len(draws) == analysis["bootstrap_draws"] and
            all(len(draw) == len(expected) and all(len(count) == pairs and sum(count) == pairs for count in draw)
                for draw in draws), "invalid bootstrap multiplicities")
    return tuple(zip(*draws, strict=True))


def weighted(groups, weights, field):
    return sum(weight * sum(row[field] for row in rows) / len(rows)
               for rows, weight in zip(groups, weights, strict=True))


def metrics(groups, weights):
    runs = [run for group in groups for run in group]
    queries = sum(run["queries"] for run in runs)
    fields = {
        "charged_rows": "charges", "prior_exact": "prior_exact", "merged_exact": "merged_exact",
        "precision": "mean_precision", "recall": "mean_recall", "oracle_input_tokens": "tokens_in",
        "oracle_output_tokens": "tokens_out", "helper_scores": "helper_scores",
        "first200_charged_rows": "first200_charges", "last200_charged_rows": "last200_charges",
    }
    result = {f"mean_{name}": weighted(groups, weights, field) for name, field in fields.items()}
    misses = sum(run["misses"] for run in runs)
    result.update(queries=queries, quality_misses=misses, quality_miss_rate=misses / queries)
    for field in ("precision_misses", "recall_misses"):
        result[field] = sum(run[field] for run in runs)
    for field in ("min_precision", "min_recall"):
        result[field] = min(run[field] for run in runs)
    for field in ("peak_payload_bytes", "peak_metadata_bytes"):
        result[field] = max(run[field] for run in runs)
    for field in ("policy", "codec"):
        result[f"{field}_cpu_us_per_query"] = sum(run[f"{field}_cpu_us"] for run in runs) / queries
    return result


def quantile(sorted_values, fraction):
    rank = fraction * (len(sorted_values) - 1)
    lower = math.floor(rank)
    return sorted_values[lower] + (rank - lower) * (sorted_values[math.ceil(rank)] - sorted_values[lower])


def check_tables(provenance, strata):
    analysis = provenance["analysis"]
    totals = provenance["totals"]
    bootstrap = bootstrap_counts(provenance)
    lead = analysis["lead"]

    @lru_cache(maxsize=None)
    def resampled_totals(charges, stream):
        return tuple(sum(starmap(mul, zip(charges, count, strict=True))) for count in bootstrap[stream])

    summaries = {}
    headline = {}
    metric_rows = defaultdict(dict)
    for row in table("policy-metrics.tsv", delimiter="\t"):
        tag, dataset, cap, arm = row["panel"], row["dataset"], int(row["payload_bytes"]), row["policy"]
        arms = metric_rows[tag, dataset, cap]
        require(arm not in arms, f"duplicate policy row for {tag}, {dataset}, {cap}, {arm}")
        arms[arm] = row
    for (tag, dataset, cap), arms in metric_rows.items():
        scheme = panel_weights(tag, analysis)
        weights = [weight for _, weight in scheme]
        eligible = set.intersection(*[
            {policy for d, f, c, policy in strata if (d, f, c) == (dataset, family, cap)}
            for family, _ in scheme
        ])
        require(arms.keys() == eligible, f"missing or unexpected policy rows for {tag}, {dataset}, {cap}")
        for policy, row in arms.items():
            groups = [strata[dataset, family, cap, policy] for family, _ in scheme]
            summary = metrics(groups, weights)
            for field, expected in summary.items():
                compare(field, row[field], expected)
            if policy in ANCHORS:
                require(not row["rank"], "anchor received a rank")
                continue
            summaries[tag, dataset, cap, policy] = (groups, summary)
        if not eligible <= ANCHORS:
            order = sorted(eligible, key=lambda arm: (summaries[tag, dataset, cap, arm][1]["mean_charged_rows"], arm))
            for rank, policy in enumerate(order, 1):
                require(int(arms[policy]["rank"]) == rank, f"wrong rank for {tag}, {dataset}, {cap}, {policy}")
    require(sum(map(len, metric_rows.values())) == totals["policy_rows"], "policy table row count differs")

    seen = set()
    for row in table("lead-contrasts.tsv", delimiter="\t"):
        tag, dataset, cap, rival = row["panel"], row["dataset"], int(row["payload_bytes"]), row["rival"]
        key = tag, dataset, cap, rival
        require(row["lead"] == lead and rival != lead and key not in seen, f"unexpected contrast for {key}")
        seen.add(key)
        candidate, c = summaries[tag, dataset, cap, lead]
        baseline, b = summaries[key]
        candidate_rows = c["mean_charged_rows"]
        baseline_rows = b["mean_charged_rows"]
        saved = baseline_rows - candidate_rows
        differences = [r["charges"] - l["charges"] for bg, cg in zip(baseline, candidate, strict=True)
                       for r, l in zip(bg, cg, strict=True)]
        more = c["mean_prior_exact"] - b["mean_prior_exact"]
        fewer = b["mean_merged_exact"] - c["mean_merged_exact"]
        compare("charge decomposition", saved, more + fewer)
        values = {"baseline_mean_charged_rows": baseline_rows, "candidate_mean_charged_rows": candidate_rows,
                  "weighted_rows_saved": saved, "savings_pct": 100 * saved / baseline_rows,
                  "more_prior_exact": more, "fewer_merged_exact": fewer,
                  "wins": sum(x > 0 for x in differences), "ties": differences.count(0),
                  "losses": sum(x < 0 for x in differences)}
        weights = [weight for _, weight in panel_weights(tag, analysis)]

        def weighted_draws(strata_groups):
            group_draws = [resampled_totals(tuple(r["charges"] for r in group), stream)
                           for stream, group in enumerate(strata_groups)]
            return (sum(starmap(mul, zip(weights, sample, strict=True)))
                    for sample in zip(*group_draws, strict=True))

        draws = sorted(100 * (current - new) / current
                       for current, new in zip(weighted_draws(baseline), weighted_draws(candidate), strict=True))
        low, high = (quantile(draws, fraction) for fraction in analysis["interval_quantiles"])
        values.update(ci95_low_pct=low, ci95_high_pct=high)
        for field, expected in values.items():
            compare(field, row[field], expected)
        if tag in {"regular", "adverse"} and rival == analysis["pin"]:
            headline[tag, dataset] = (values, c)
    require(seen == {key for key in summaries if key[-1] != lead} and len(seen) == totals["lead_contrasts"],
            "contrast table coverage differs")

    for (tag, dataset), (values, candidate) in sorted(headline.items()):
        print(f"{tag:7s} {dataset:11s} Cutoff-4 vs Pin-first-K: {values['savings_pct']:+.2f}% "
              f"[{values['ci95_low_pct']:+.2f}%, {values['ci95_high_pct']:+.2f}%], "
              f"{values['wins']}/{values['ties']}/{values['losses']} W/T/L, "
              f"{candidate['quality_misses']}/{candidate['queries']} Cutoff-4 quality misses")


def query_run(run_rows, run, design):
    totals = Counter()
    precision, recall = [], []
    for index, row in enumerate(run_rows):
        require(len(row) == len(QUERY_FIELDS), "incorrect number of query fields")
        (offset, calls, exact, merged, tp, fp, fn, helper, tokens_in, tokens_out, features, retained,
         payload, metadata, admitted, kept) = map(int, row[1:17])
        policy_us, codec_us, elapsed_us = map(float, row[17:20])
        evicted = int(row[20])
        require(offset == index and index < run["queries"] and
                0 <= exact <= merged <= design["dataset_rows"] and calls == merged - exact and
                min(tp, fp, fn, helper, tokens_in, tokens_out, features, retained, evicted) >= 0 and
                tp + fp + fn <= design["dataset_rows"], f"invalid query counts at index {index}")
        require(payload == retained * design["packed_view_bytes"] and 0 <= payload <= run["payload_bytes"] and
                0 <= metadata <= design["metadata_cap_bytes"] and 0 <= admitted <= kept <= 1,
                f"invalid retention at index {index}")
        require(all(math.isfinite(value) and value >= 0 for value in (policy_us, codec_us, elapsed_us)),
                f"invalid timing at index {index}")
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 1.0
        precision.append(p)
        recall.append(r)
        p_miss, r_miss = p < design["targets"]["precision"], r < design["targets"]["recall"]
        miss = p_miss or r_miss
        totals.update(queries=1, charges=calls, prior_exact=exact, merged_exact=merged, helper_scores=helper,
                      tokens_in=tokens_in, tokens_out=tokens_out, misses=miss, precision_misses=p_miss,
                      recall_misses=r_miss, policy_cpu_us=policy_us, codec_cpu_us=codec_us, engine_wall_us=elapsed_us,
                      admissions=admitted, evictions=evicted)
        for metric, value in (("peak_payload_bytes", payload), ("peak_metadata_bytes", metadata),
                              ("peak_combined_bytes", payload + metadata)):
            totals[metric] = max(totals[metric], value)
        for name, add in (("first200", index < 200), ("last200", index >= run["queries"] - 200)):
            if add:
                totals.update({f"{name}_charges": calls, f"{name}_prior_exact": exact,
                               f"{name}_merged_exact": merged, f"{name}_misses": miss})
    require(totals["queries"] == run["queries"], "query count differs within run")
    totals.update(mean_precision=sum(precision) / len(precision), mean_recall=sum(recall) / len(recall),
                  min_precision=min(precision), min_recall=min(recall))
    for field, value in totals.items():
        compare(field, value, run[field])


def check_archive(path, provenance, runs):
    asset = provenance["release_asset"]
    require(path.stat().st_size == asset["bytes"] and file_sha(path) == asset["sha256"], "ZIP checksum or size differs")
    members = asset["query_members"]
    seen = set()
    with ZipFile(path) as archive:
        require(sorted(archive.namelist()) == sorted(["README.txt", *members]), "unexpected ZIP members")
        archive.read("README.txt").decode("ascii")
        for member, expected in members.items():
            require(archive.getinfo(member).file_size == expected["bytes"], f"wrong ZIP member size for {member}")
            query_count = 0
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="ascii", newline="") as text:
                rows = csv.reader(text)
                require(next(rows) == QUERY_FIELDS, f"unexpected CSV fields in {member}")
                for run_id, observations in groupby(rows, KEY):
                    require(run_id in runs and run_id not in seen, f"unknown or duplicate query group {run_id}")
                    trace, run = runs[run_id]
                    require(member == f"queries/{trace['dataset']}-{trace['family']}.csv", "run placed in wrong member")
                    query_run(observations, run, provenance["design"])
                    query_count += run["queries"]
                    seen.add(run_id)
            require(query_count == expected["queries"], f"query count differs in {member}")
    require(seen == runs.keys(), "archive did not cover every run")
    print(f"Verified ZIP checksum and {provenance['totals']['queries']:,} query measurements across {len(members)} CSVs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="check the optional query ZIP and reconcile its rows")
    args = parser.parse_args()
    try:
        check_files()
        provenance = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
        for name, digest in provenance["original_provenance"]["published_table_file_sha256"].items():
            require(file_sha(ROOT / name) == digest, f"published table differs from original {name}")
        runs, strata = read_runs(provenance)
        check_tables(provenance, strata)
        totals = provenance["totals"]
        print(f"Verified {totals['traces']} traces, {totals['runs']:,} runs, {totals['queries']:,} queries, "
              f"{totals['policy_rows']} policy summaries and {totals['lead_contrasts']} paired contrasts.")
        if args.archive:
            check_archive(args.archive, provenance, runs)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()
