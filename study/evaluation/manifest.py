"""Validate concrete trace plans and bind them to one code and input environment."""

from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys

from budgeted.benchmark import ROWS, THREAD_ENV, atomic_write, canonical, digest

from . import PIN, ROOT, RUNTIME, RUNS, STUDY


SCHEMA = 2
TARGETS = {"precision": .9, "recall": .9, "delta": .05}
PACKED_VIEW_BYTES = (ROWS + 1) // 2
DATASETS = {"reviews", "goemotions"}
STOCK = {"none", "all", "cost", "exact_value", "coverage", "independent", "uniform_weight",
         "lru", "lfu", "demand_lru", "demand_lfu"}
PACKAGES = ("numpy", "scipy", "scikit-learn", "pandas", "pyarrow", "threadpoolctl", "PyYAML",
            "torch", "sentence-transformers", "transformers", "safetensors")


def confined(path, base=ROOT):
    """Inspect path components without following a link out of the project."""
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(base):
        raise ValueError(f"path must be under {base}: {path}")
    location = ROOT
    for part in path.relative_to(ROOT).parts:
        location = location / part
        if location.is_symlink():
            raise ValueError(f"symlink is outside the evaluation path contract: {location}")
    return path


def run_path(path):
    path = confined(path, RUNS)
    if path == RUNS:
        raise ValueError("choose a path beneath runs/")
    return path


def offline_environment():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")


def sha(path):
    with confined(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(value):
    return digest(canonical(value))


def write_sealed(path, body):
    atomic_write(confined(path), canonical({"sha256": identity(body), "body": body}) + b"\n")


def decode_json(data):
    def unique(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("duplicate keys in evaluation JSON")
        return result

    return json.loads(data, object_pairs_hook=unique)


def read_sealed(path):
    record = decode_json(confined(path).read_bytes())
    if set(record) != {"sha256", "body"} or identity(record["body"]) != record["sha256"]:
        raise ValueError(f"record checksum mismatch: {path}")
    return record["sha256"], record["body"]


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def clock(values):
    times = []
    for value in values:
        if type(value) not in (int, float):
            raise ValueError("arrival times must be JSON numbers")
        try:
            tick = float(value)
        except OverflowError as exc:
            raise ValueError("arrival time exceeds float64 bounds") from exc
        if not math.isfinite(tick) or tick != value or tick < 0 or (times and tick < times[-1]):
            raise ValueError("arrival times must be finite, nonnegative, ordered float64 values")
        times.append(tick)
    return times


def normalize_trace(label, raw, feature_pids):
    dataset = raw["dataset"]
    if dataset not in feature_pids:
        raise ValueError(f"unsupported dataset for {label}: {dataset}")
    times = clock(raw["times"])
    sequence = raw["sequence"]
    if (not isinstance(sequence, list) or not times or len(times) != len(sequence)
            or any(not isinstance(pid, str) or pid not in feature_pids[dataset] for pid in sequence)):
        raise ValueError(f"invalid arrivals or predicate identities for {label}")
    ends = raw.get("phase_ends", [len(sequence)])
    if (not isinstance(ends, list) or not ends or ends[-1] != len(sequence)
            or any(type(end) is not int or end <= begin
                   for begin, end in zip([0, *ends[:-1]], ends, strict=True))):
        raise ValueError(f"invalid phase_ends for {label}")
    trace = {
        "dataset": dataset, "workload": text(raw["workload"], "workload"),
        "variant": text(raw.get("variant", "ordered"), "variant"),
        "pair": integer(raw["pair"], "pair"), "sequence": sequence, "times": times,
        "arrival_seed": integer(raw["arrival_seed"], "arrival seed"),
        "execution_seed": integer(raw["execution_seed"], "execution seed"),
        "phase_ends": ends, "control_of": raw.get("control_of"),
    }
    if "scan_requests" in raw:
        count = integer(raw["scan_requests"], "scan requests")
        if count > len(sequence):
            raise ValueError(f"scan count exceeds the trace length for {label}")
        trace["scan_requests"] = count
    if "arrival_streams" in raw:
        streams = raw["arrival_streams"]
        if not isinstance(streams, dict) or not streams:
            raise ValueError(f"expected named arrival streams for {label}")
        trace["arrival_streams"] = {
            text(name, "arrival stream"): integer(seed, "arrival stream seed")
            for name, seed in streams.items()
        }
    return {**trace, "trace_id": identity(trace)}


def check_control(link, traces):
    control = traces[link]
    if control["control_of"] is None:
        return
    parent = traces.get(control["control_of"])
    fixed = ("dataset", "workload", "pair", "execution_seed", "times", "phase_ends", "scan_requests")
    if (parent is None or parent["control_of"] is not None or control["variant"] == parent["variant"]
            or any(control.get(key) != parent.get(key) for key in fixed)):
        raise ValueError(f"invalid matched shuffle: {link}")
    for begin, end in zip([0, *control["phase_ends"][:-1]], control["phase_ends"], strict=True):
        if Counter(control["sequence"][begin:end]) != Counter(parent["sequence"][begin:end]):
            raise ValueError(f"shuffle changed predicate counts in {link}")


def plan_config(raw, feature_pids, binding):
    planner = raw.get("planner", "vectorized")
    if planner not in {"vectorized", "verify", "upstream"}:
        raise ValueError("invalid planner")
    partitions = raw["traces"]
    if not isinstance(partitions, dict) or not partitions:
        raise ValueError("provide named concrete traces")
    traces = {text(label, "trace name"): normalize_trace(label, trace, feature_pids)
              for label, trace in partitions.items()}
    for name in traces:
        check_control(name, traces)
    if len({t["trace_id"] for t in traces.values()}) != len(traces):
        raise ValueError("same trace has multiple names")

    policies = raw["policies"]
    entry = raw.get("extension")
    for name, settings in policies.items():
        if not isinstance(settings, dict) or not (
            (name in STOCK and not settings) or (name.startswith("ext:") and len(name) > 4 and entry)
        ):
            raise ValueError(f"invalid policy or settings: {name}")
    cells = {}
    runs = {}
    used = set()
    for name, cell in raw["cells"].items():
        text(name, "cell name")
        names = cell["traces"]
        methods = cell["policies"]
        if not names or len(set(names)) != len(names) or not set(names) <= traces.keys():
            raise ValueError(f"invalid trace set in cell {name}")
        if not methods or len(set(methods)) != len(methods) or not set(methods) <= policies.keys():
            raise ValueError(f"invalid policies in cell {name}")
        reference = text(cell["baseline"], "baseline")
        if reference not in methods:
            raise ValueError(f"baseline is absent from {name}")
        condition = {(traces[t]["dataset"], traces[t]["workload"], traces[t]["variant"]) for t in names}
        if len(condition) != 1 or len({traces[t]["pair"] for t in names}) != len(names):
            raise ValueError(f"cell {name} must match one condition and use unique pair labels")
        budget = integer(cell["payload_cap_bytes"], "payload cap")
        pairs = {}
        for trace in names:
            used.add(trace)
            pairs[trace] = {}
            for policy in methods:
                run = {"trace": trace, "trace_id": traces[trace]["trace_id"],
                       "dataset": traces[trace]["dataset"], "policy": policy,
                       "payload_cap_bytes": budget, "execution_seed": traces[trace]["execution_seed"]}
                run_id = identity(run)
                runs[run_id] = {**run, "run_id": run_id}
                pairs[trace][policy] = run_id
        cells[name] = {"baseline": reference, "runs": pairs}
    if used != set(traces):
        raise ValueError("every trace must be assigned to a cell")
    prefixes = sorted({integer(n, "cold prefix", 1) for n in raw.get("cold_prefixes", [200])})
    tails = sorted({integer(n, "tail window", 1) for n in raw.get("tail_lengths", [])})
    metadata = integer(raw.get("metadata_cap_bytes", 3072), "metadata cap")
    return {
        "schema": SCHEMA, "purpose": text(raw["purpose"], "purpose"),
        "planner": planner, "targets": TARGETS, "storage": "packed",
        "metadata_cap_bytes": metadata, "cold_prefixes": prefixes, "tail_lengths": tails,
        "policies": policies, "extension": entry, "traces": traces, "cells": cells,
        "runs": runs, "binding": binding,
    }


def pinned_files(directory, hash_list):
    inventory = {}
    for line in confined(hash_list).read_text().splitlines():
        expected, name = line.split()
        path = confined(directory / name, directory)
        if sha(path) != expected:
            raise ValueError(f"checksum mismatch: {path}")
        inventory[str(path.relative_to(STUDY))] = expected
    return inventory


def feature_identity(dataset):
    files = {}
    base = RUNTIME / "data/engine" / dataset
    metadata_path = base / "features.json"
    metadata = decode_json(confined(metadata_path).read_bytes())
    recorded = {name: expected for expected, name in
                (line.split() for line in (RUNTIME / "planning/features.sha256").read_text().splitlines())}
    files[str(metadata_path.relative_to(RUNTIME))] = sha(metadata_path)
    for key in ("predicates", "rows", "pca"):
        path = base / f"{key}.npy"
        checksum = sha(path)
        if checksum != metadata["sha256"][key]:
            raise ValueError(f"feature checksum mismatch: {path}")
        files[str(path.relative_to(RUNTIME))] = checksum
    return {"files": files, "matches_recorded": all(recorded[name] == actual for name, actual in files.items())}


def runtime_identity(datasets, source_files, extension):
    from budgeted._runtime import MINILM, VENDOR

    planning = RUNTIME / "planning"
    manifests = sorted(planning.glob("*.sha256"))
    packaged = pinned_files(VENDOR, planning / "upstream.sha256")
    packaged.update(pinned_files(MINILM, planning / "minilm.sha256"))
    source_root = VENDOR / "src"
    if {str(p.relative_to(STUDY)) for p in source_root.rglob("*.py")} != {
        name for name in packaged if Path(name).is_relative_to(source_root.relative_to(STUDY))
    }:
        raise ValueError("unexpected Python sources in the upstream import tree")
    own = [*(STUDY / "evaluation").glob("*.py"), *(RUNTIME / "budgeted").glob("*.py"),
           STUDY / "setup.py", ROOT / "requirements.txt"]
    if not isinstance(source_files, list) or not all(isinstance(name, str) for name in source_files):
        raise ValueError("source_files must be a list of paths relative to study/")
    if extension is not None:
        if not isinstance(extension, str) or not extension.endswith(".py"):
            raise ValueError("extension must be a .py path relative to study/")
        source_files = [*source_files, extension]
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in source_files):
        raise ValueError("source files must use contained relative paths")
    own.extend(confined(STUDY / name, STUDY) for name in source_files)
    with open(sys.executable, "rb") as f:
        python_sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "upstream_commit": PIN, "manifests": {str(p.relative_to(ROOT)): sha(p) for p in manifests},
        "public_inputs": packaged, "code": {str(p.relative_to(ROOT)): sha(p) for p in own},
        "features": {dataset: feature_identity(dataset) for dataset in sorted(datasets)},
        "generator_and_policy_files": sorted(set(source_files)),
        "python": platform.python_version(), "python_binary_sha256": python_sha,
        "packages": {package: importlib.metadata.version(package) for package in PACKAGES},
        "threads": THREAD_ENV, "oracle": "oracle-llama", "helper": "helper",
        "prompt": "lotus-1.2.4-sem_filter-default",
    }


def prepare(specification, output):
    raw = decode_json(confined(specification).read_bytes())
    datasets = {trace["dataset"] for trace in raw["traces"].values()}
    if not datasets or not datasets <= DATASETS:
        raise ValueError("unknown or empty dataset set")
    pids = {name: set(json.loads(confined(RUNTIME / f"data/engine/{name}/features.json")
                                 .read_text())["pids"]) for name in datasets}
    binding = runtime_identity(datasets, raw.get("source_files", []), raw.get("extension"))
    plan = plan_config(raw, pids, binding)
    output = run_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    for subdir in ("results", "sessions"):
        (output / subdir).mkdir()
    write_sealed(output / "manifest.json", plan)
    return identity(plan), len(plan["runs"])


def load(output):
    output = run_path(output)
    for subdir in ("results", "sessions"):
        confined(output / subdir, output)
    signature, plan = read_sealed(output / "manifest.json")
    if plan["schema"] != SCHEMA or plan["storage"] != "packed" or plan["targets"] != TARGETS:
        raise ValueError("invalid evaluation manifest")
    binding = runtime_identity({t["dataset"] for t in plan["traces"].values()},
                               plan["binding"]["generator_and_policy_files"], plan["extension"])
    if binding != plan["binding"]:
        raise ValueError("execution identity differs from the manifest")
    return signature, plan
