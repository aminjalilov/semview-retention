"""Materialize the selected evaluation without invoking the replay engine."""

from argparse import ArgumentParser
import hashlib

from study.evaluation import RUNTIME, STUDY
from study.evaluation.manifest import confined, decode_json, run_path
from budgeted.benchmark import atomic_write, canonical
from .workload import trace


LEAD = "ext:retirement-cutoff"
PIN = "ext:pin"
POOLED = "ext:retirement-pooled"
LEARNED = "ext:retirement-learned"
UNWEIGHTED = "ext:retirement-unweighted"
COST = "ext:cost32"
FREQUENCY = "ext:cumulative-exact"
WINDOW = "ext:window96"
AGED = "ext:age128"
REGULAR = {"spaced4": .25, "report5": .25, "monitor4": .50}
DATASETS = ("reviews", "goemotions")
FAMILIES_MAIN = (*REGULAR, "var_noisy")
PAIRS = 12
LENGTH = 800
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 2701946185
FINAL_PURPOSE = "selected retirement held-out evaluation"
POLICIES = {
    LEAD: {"rule": "cutoff", "stop": 4, "downweight": .15, "prior": 6, "exact_weight": True},
    POOLED: {"rule": "pooled", "prior": 6, "exact_weight": True},
    LEARNED: {"rule": "learned", "prior": 6, "exact_weight": True},
    UNWEIGHTED: {"rule": "cutoff", "stop": 4, "downweight": .15, "prior": 6, "exact_weight": False},
    PIN: {}, COST: {"size": 32}, FREQUENCY: {"span": 0, "mass": True},
    WINDOW: {"span": 96}, AGED: {"span": 128, "mass": False},
    "demand_lru": {}, "coverage": {}, "exact_value": {}, "none": {}, "all": {},
}
MAIN = (LEAD, PIN, POOLED, LEARNED, UNWEIGHTED, COST, FREQUENCY, WINDOW, AGED,
        "demand_lru", "coverage", "exact_value")
CURVE = (LEAD, PIN, COST, FREQUENCY, WINDOW, POOLED)
TRANSFER = (LEAD, LEARNED, POOLED, PIN, COST, FREQUENCY)
SOURCES = (
    "final/design.py", "final/workload.py", "final/retirement.py", "final/analysis.py",
    "final/seed-root.json", "final/bounds.py", "final/metadata_bounds.json", "final/design_provenance.json",
)


def inventory(dataset):
    path = RUNTIME / "data/engine" / dataset / "features.json"
    return decode_json(confined(path).read_bytes())["pids"]


def stream(master, dataset, family, pair, purpose):
    key = f"cs50600-v2-selected-retirement:v1:{dataset}:{family}:{pair}:{purpose}"
    return int.from_bytes(hashlib.blake2b(key.encode(), key=master, digest_size=8).digest(), "little")


def trace_record(master, dataset, family, pair, pids):
    arrival = stream(master, dataset, family, pair, "arrival")
    execution = stream(master, dataset, family, pair, "execution")
    events = trace(family, arrival, LENGTH, pids)
    return {**events, "dataset": dataset, "workload": family, "variant": "ordered",
            "pair": pair, "execution_seed": execution}


def specification(purpose, traces, cells, *, smoke=False):
    return {
        "purpose": purpose, "planner": "vectorized", "metadata_cap_bytes": 3072,
        "cold_prefixes": [] if smoke else [200], "tail_lengths": [] if smoke else [200],
        "extension": "final/retirement.py", "source_files": list(SOURCES),
        "policies": POLICIES, "traces": traces, "cells": cells,
    }


def new_design(master):
    traces, cells = {}, {}
    occupied_seeds = set()
    for dataset in DATASETS:
        pids = inventory(dataset)
        workloads = (*FAMILIES_MAIN, "spaced6") if dataset == "reviews" else FAMILIES_MAIN
        for family in workloads:
            names = []
            for pair in range(1, PAIRS + 1):
                record = trace_record(master, dataset, family, pair, pids)
                seeds = (record["arrival_seed"], record["execution_seed"], *record["arrival_streams"].values())
                if len(set(seeds)) != len(seeds) or occupied_seeds.intersection(seeds):
                    raise ValueError("duplicate independent trace or child RNG seed")
                occupied_seeds.update(seeds)
                name = f"{dataset}-{family}-{pair:02d}"
                names.append(name)
                traces[name] = record
            label = f"{dataset}-{family}"
            sizes = {16: TRANSFER if family == "spaced6" else MAIN, 0: ("none",), 40: ("all",)}
            if dataset == "reviews" and family in REGULAR:
                sizes.update({slots: CURVE for slots in (8, 12, 20)})
            for slots, policies in sizes.items():
                cells[f"{label}-k{slots}"] = {
                    "traces": names, "payload_cap_bytes": slots * 2500, "policies": policies,
                    "baseline": PIN if slots not in (0, 40) else policies[0],
                }
    return specification(FINAL_PURPOSE, traces, cells)


def master_seed():
    seed_record = decode_json(confined(STUDY / "final/seed-root.json").read_bytes())
    master = bytes.fromhex(seed_record["master_hex"])
    if len(master) != 32:
        raise ValueError("expected a 256-bit frozen master seed")
    return master


def smoke_design():
    dataset, family, name = "reviews", "spaced4", "reviews-spaced4-01"
    record = trace_record(master_seed(), dataset, family, 1, inventory(dataset))
    record["sequence"] = record["sequence"][:96]
    record["times"] = record["times"][:96]
    del record["scan_requests"]
    cells = {"reviews-spaced4-k16": {
        "traces": [name], "payload_cap_bytes": 40_000, "policies": (LEAD, PIN), "baseline": PIN,
    }}
    return specification("smoke replay of a frozen trace prefix", {name: record}, cells, smoke=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", help="new plan JSON path under runs/")
    target = run_path(parser.parse_args().output)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    spec = new_design(master_seed())
    atomic_write(target, canonical(spec) + b"\n")
    runs = sum(len(cell["traces"]) * len(cell["policies"]) for cell in spec["cells"].values())
    print(f"Materialized {len(spec['traces'])} traces, {runs} runs, and {runs * LENGTH} request rows.")


if __name__ == "__main__":
    main()
