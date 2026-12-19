"""Prepare, run, and audit an explicit paired evaluation plan."""

import argparse

from budgeted.benchmark import atomic_write, canonical
from study.final.design import smoke_design

from .manifest import offline_environment, prepare, run_path
from .runner import collect, prefix_check, run_panel


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def smoke(output):
    spec = smoke_design()
    directory = run_path(output)
    directory.mkdir(parents=True, exist_ok=False)
    specification = directory / "plan.json"
    panel = directory / "panel"
    atomic_write(specification, canonical(spec) + b"\n")
    prepare(specification, panel)
    run_panel(panel, workers=1)
    for item in collect(panel).values():
        print(f"{item['run']['policy']} charged {item['charges']:,} rows with "
              f"{item['misses']} quality-target misses in {item['queries']} requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("smoke", help="replay and audit 96 requests each for Cutoff-4 and Pin")
    probe.add_argument("output", help="new directory under runs/")
    build = commands.add_parser("prepare", help="bind a concrete design to the local inputs and runtime")
    build.add_argument("specification")
    build.add_argument("output")
    launch = commands.add_parser("run")
    launch.add_argument("output")
    launch.add_argument("--workers", type=positive, default=8)
    launch.add_argument("--limit", type=positive)
    audit = commands.add_parser("audit")
    audit.add_argument("output")
    prefix = commands.add_parser("prefix-check")
    prefix.add_argument("output")
    prefix.add_argument("--trace", required=True)
    prefix.add_argument("--policy", required=True)
    prefix.add_argument("--payload-cap", required=True, type=int)
    prefix.add_argument("--count", required=True, type=positive)
    prefix.add_argument("--planner", choices=("upstream", "vectorized", "verify"))
    args = parser.parse_args()
    offline_environment()
    if args.command == "smoke":
        smoke(args.output)
    elif args.command == "prepare":
        signature, count = prepare(args.specification, args.output)
        print(f"Wrote manifest {signature} with {count} runs.")
    elif args.command == "run":
        run_panel(args.output, workers=args.workers, limit=args.limit)
    elif args.command == "audit":
        collect(args.output)
    else:
        prefix_check(args.output, args.trace, args.policy, args.payload_cap, args.count, args.planner)


if __name__ == "__main__":
    main()
