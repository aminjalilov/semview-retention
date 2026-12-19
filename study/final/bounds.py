"""Check the fixed logical metadata layouts without invoking the query operator."""

import sys

from study.evaluation.manifest import run_path, write_sealed
from budgeted.policies import make_policy as stock_policy
from .design import DATASETS, POLICIES, inventory
from .retirement import N_KEYS, PID_MAX_BYTES, WINDOW_LIMIT, doubles, make_policy, words


def analytic_bounds(id_bytes, largest_id_bytes):
    lifecycle = N_KEYS * (3 * 8 + 4 + 3) + 2 * 9 * 4 + 64
    return {
        "ext:retirement-cutoff": id_bytes + lifecycle,
        "ext:retirement-pooled": id_bytes + lifecycle,
        "ext:retirement-learned": id_bytes + lifecycle,
        "ext:retirement-unweighted": id_bytes + lifecycle,
        "ext:pin": 0,
        "ext:cost32": id_bytes + 32 + 4,
        "ext:cumulative-exact": id_bytes + N_KEYS * 16 + 16,
        "ext:age128": id_bytes + N_KEYS * 16 + 16,
        "ext:window96": id_bytes + N_KEYS * 9 + 9 * WINDOW_LIMIT + 16,
        "demand_lru": 20 * largest_id_bytes,
        "coverage": 32 * largest_id_bytes,
        "exact_value": 32 * largest_id_bytes,
        "none": 0,
        "all": 0,
    }


def exercise(pids):
    identifiers = [len(pid.encode("utf-8")) for pid in pids]
    if len(set(pids)) != N_KEYS or max(identifiers) > PID_MAX_BYTES:
        raise ValueError("identities exceed the 40-by-32 layout")
    bounds = analytic_bounds(sum(size + 4 for size in identifiers), max(identifiers) + 4)
    peaks = {}
    for name, settings in POLICIES.items():
        embeddings = dict.fromkeys(pids)
        is_extension = name.startswith("ext:")
        policy = make_policy(name[4:], embeddings, settings) if is_extension else stock_policy(name, {})
        budget = 100_000 if name == "all" else 0 if name == "none" else 50_000
        survivors = {}
        peak = 0
        for position in range(320):
            pid = pids[position % N_KEYS]
            exact = pid in survivors
            prior = survivors[pid][1] if exact else 0.
            survivors[pid] = (2500, min(1., prior + .25), 1.)
            arguments = {"pid": pid, "exact_hit": exact, "feature_ids": set(),
                         "views": survivors, "budget_bytes": budget}
            keep = policy.select_at(1. + position * .125, **arguments) if is_extension else policy.select(**arguments)
            if not keep <= survivors.keys() or sum(survivors[key][0] for key in keep) > budget:
                raise ValueError(f"policy exceeded synthetic payload cap: {name}")
            survivors = {key: view for key, view in survivors.items() if key in keep}
            used = policy.metadata_bytes()
            if not 0 <= used <= bounds[name] <= 3072:
                raise ValueError(f"policy exceeded logical layout: {name}")
            peak = max(peak, used)
        peaks[name] = peak
    return {"keys": len(pids), "max_utf8_pid_bytes": max(identifiers),
            "logical_upper_bounds": bounds, "synthetic_layout_peaks": peaks}


def main():
    output, = sys.argv[1:]
    target = run_path(output)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if words(1).itemsize != 4 or doubles(1).itemsize != 8:
        raise ValueError("expected 32-bit counters and 64-bit continuous clocks")
    worst = [f"{index:02}-" + "x" * (PID_MAX_BYTES - 3) for index in range(N_KEYS)]
    body = {dataset: exercise(inventory(dataset)) for dataset in DATASETS}
    body["worst_case_ids"] = exercise(worst)
    body["scope"] = "synthetic policy-state exercise and conservative layout arithmetic; no operator calls"
    write_sealed(target, body)
    print("Verified both predicate tables and synthetic 32-byte identities under the common metadata cap.")


if __name__ == "__main__":
    main()
