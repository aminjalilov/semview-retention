"""Isolated execution, safe resume, evidence collection, and prefix checks."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from uuid import uuid4

from budgeted.benchmark import THREAD_ENV, _cpu_and_memory, launcher_lock

from . import RUNTIME
from .evidence import DIGEST, TIMING_FIELDS, audit_run, matched_evidence
from .manifest import confined, load, read_sealed, run_path, write_sealed
from .replay import execute, initialize


def initializer_args(plan, planner=None):
    return (plan["policies"], plan["extension"], plan["metadata_cap_bytes"], planner or plan["planner"])


def lock(output):
    output = confined(output)
    confined(output / ".launcher.lock", output)
    return launcher_lock(output)


def check_results(output, plan, *, complete):
    present = {path.stem for path in (output / "results").glob("*.json")}
    expected = plan["runs"].keys()
    if present - expected or (complete and expected - present):
        raise ValueError(f"{len(expected - present)} missing and {len(present - expected)} extra results")
    return present


def read_run(output, manifest_sha, plan, run, sessions):
    path = output / "results" / f"{run['run_id']}.json"
    _, result = read_sealed(path)
    if result["run"] != run or result["manifest_sha256"] != manifest_sha:
        raise ValueError(f"result identity mismatch: {path}")
    session = result["session_id"]
    if not DIGEST.fullmatch(result["session_sha256"]) or not isinstance(session, str) or (
        len(session) != 32 or any(c not in "0123456789abcdef" for c in session)
    ):
        raise ValueError("invalid worker session identity")
    if session not in sessions:
        sessions[session] = read_sealed(output / "sessions" / f"{session}.json")
    session_sha, meta = sessions[session]
    if (result["session_sha256"] != session_sha or meta["manifest_sha256"] != manifest_sha
            or meta["session_id"] != session or run["run_id"] not in meta["run_ids"]):
        raise ValueError(f"result is bound to a different session: {path}")
    for name in ("input_load_wall_ns", "replay_wall_ns", "replay_process_cpu_ns", "worker_task_wall_ns",
                 "worker_peak_rss_before_bytes", "worker_peak_rss_bytes"):
        if type(result["telemetry"].get(name)) is not int or result["telemetry"][name] < 0:
            raise ValueError(f"invalid telemetry {name}: {path}")
    summary = audit_run(run, plan["traces"][run["trace"]], result["rows"],
                        plan["metadata_cap_bytes"], plan["cold_prefixes"], plan["tail_lengths"])
    return result, summary


def session_hardware(resources, workers):
    info = Path("/proc/cpuinfo")
    model = next((line.partition(":")[2].strip() for line in info.read_text().splitlines()
                  if line.startswith("model name")), None) if info.is_file() else None
    return {
        "platform": platform.platform(), "cpu_model": model or platform.processor(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "resources": resources, "workers": workers,
        "process_start_method": "spawn", "threads": THREAD_ENV,
    }


def run_panel(output, *, workers, limit=None):
    output = run_path(output)
    with lock(output):
        manifest_sha, plan = load(output)
        present = check_results(output, plan, complete=False)
        sessions = {}
        for run_id in sorted(present):
            read_run(output, manifest_sha, plan, plan["runs"][run_id], sessions)
        pending = sorted(plan["runs"].keys() - present,
                         key=lambda key: (plan["runs"][key]["dataset"], key))[:limit]
        if not pending:
            print(f"{len(present)} validated runs already complete.")
            return
        resources = _cpu_and_memory()
        workers = min(workers, resources["worker_ceiling"], len(pending))
        session_id = uuid4().hex
        session_path = output / "sessions" / f"{session_id}.json"
        session = {
            "session_id": session_id, "manifest_sha256": manifest_sha, "run_ids": pending,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": session_hardware(resources, workers),
        }
        write_sealed(session_path, session)
        session_sha, _ = read_sealed(session_path)
        start = perf_counter_ns()
        completed = 0
        status = "interrupted"
        try:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("spawn"),
                initializer=initialize, initargs=initializer_args(plan),
            ) as pool:
                jobs = {}
                remaining = iter(pending)

                def enqueue():
                    key = next(remaining, None)
                    if key is not None:
                        run = plan["runs"][key]
                        jobs[pool.submit(execute, run, plan["traces"][run["trace"]])] = run

                for _ in range(2 * workers):
                    enqueue()
                try:
                    while jobs:
                        finished, _ = wait(jobs, return_when=FIRST_COMPLETED)
                        for future in finished:
                            run = jobs.pop(future)
                            rows, telemetry = future.result()
                            summary = audit_run(run, plan["traces"][run["trace"]], rows,
                                                plan["metadata_cap_bytes"], plan["cold_prefixes"],
                                                plan["tail_lengths"])
                            write_sealed(output / "results" / f"{run['run_id']}.json", {
                                "run": run, "manifest_sha256": manifest_sha, "session_id": session_id,
                                "session_sha256": session_sha, "telemetry": telemetry, "rows": rows,
                            })
                            completed += 1
                            print(run["trace"], run["policy"], "charges", summary["charges"], flush=True)
                        for _ in finished:
                            enqueue()
                finally:
                    for future in jobs:
                        future.cancel()
            status = "complete"
        finally:
            write_sealed(output / "sessions" / f"{session_id}.end.json", {
                "session_id": session_id, "session_sha256": session_sha,
                "completed": completed, "status": status, "session_wall_ns": perf_counter_ns() - start,
            })


def collect(output):
    output = run_path(output)
    with lock(output):
        signature, plan = load(output)
        check_results(output, plan, complete=True)
        sessions = {}
        summaries = {}
        for run_id, run in plan["runs"].items():
            result, summary = read_run(output, signature, plan, run, sessions)
            summaries[run_id] = {
                **summary, "run": run, "session_id": result["session_id"],
                "telemetry": result["telemetry"],
            }
        cells, pairs = matched_evidence(plan, summaries)
        write_sealed(output / "evidence.json", {
            "manifest_sha256": signature, "runs": summaries, "cells": cells, "pairs": pairs,
        })
    print(f"Audited {len(summaries)} runs and {sum(r['queries'] for r in summaries.values())} queries.")
    return summaries


def stable(rows):
    return [{key: value for key, value in row.items() if key not in TIMING_FIELDS} for row in rows]


def prefix_check(output, trace_name, policy, cap, count, planner):
    output = run_path(output)
    with lock(output):
        signature, plan = load(output)
        matches = [r for r in plan["runs"].values() if (r["trace"], r["policy"], r["payload_cap_bytes"])
                   == (trace_name, policy, cap)]
        if len(matches) != 1:
            raise ValueError("prefix selector must identify one run")
        run, = matches
        trace = plan["traces"][trace_name]
        if not 0 < count < len(trace["sequence"]):
            raise ValueError("prefix must be shorter than the stored trace")
        stored, _ = read_run(output, signature, plan, run, {})
        initialize(*initializer_args(plan, planner=planner))
        cut = {**trace, "sequence": trace["sequence"][:count], "times": trace["times"][:count]}
        prefix, _ = execute(run, cut)
        changed = trace["sequence"][count]
        feature_path = RUNTIME / f"data/engine/{run['dataset']}/features.json"
        pids = json.loads(confined(feature_path).read_text())["pids"]
        replacement = next(pid for pid in pids if pid != changed)
        end = min(count + 4, len(trace["sequence"]))
        modified = {**trace, "sequence": cut["sequence"] + [replacement] + trace["sequence"][count+1:end],
                    "times": trace["times"][:end]}
        second, _ = execute(run, modified)
        expected = stable(stored["rows"][:count])
        if stable(prefix) != expected or stable(second[:count]) != expected:
            raise ValueError("stored, truncated, or altered-suffix prefix differs")
        name = f"prefix-{run['run_id']}-{count}-{planner or plan['planner']}.json"
        write_sealed(output / name, {
            "manifest_sha256": signature, "run": run, "prefix_queries": count,
            "planner": planner or plan["planner"], "passed": True,
            "checked": ["stored-prefix", "truncation", "changed-suffix", "retained-payload", "diagnostics"],
        })
    print(f"{count} prefix queries matched the stored and altered-suffix runs.")
