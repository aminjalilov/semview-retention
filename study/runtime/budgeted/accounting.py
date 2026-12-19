"""Cold-start conservation checks on raw Engine.run logs. No engine, tapes or policy imports."""

from collections.abc import Mapping, Sequence
from numbers import Integral

_FIELDS = (
    "queries first_queries repeat_queries resident_queries hits partial_hits full_hits "
    "misses repeat_misses calls first_calls repeat_calls exact_rows merged_rows "
    "admissions evictions rejections evicted_rows rejected_rows terminal_views terminal_rows "
    "distinct_min distinct_max reacquired_min reacquired_max"
).split()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _natural(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _ids(values, name, where):
    _check(isinstance(values, (list, tuple)) and
           all(isinstance(p, str) and p for p in values), f"{where} invalid {name}")
    ids = set(values)
    _check(len(ids) == len(values), f"{where} duplicate {name}")
    return ids


def audit_trace(rows: Sequence[dict], *, n_rows: int = 5000, storage: str | None = None,
                budget_bytes: int | None = None) -> dict:
    """Audit one complete cold run. Return additive totals, by_pid ledgers and terminal state.

    Infer the payload format if omitted and observable. A budget check requires budget_bytes.
    Field definitions and the assumptions behind the bounds are in planning/accounting.md.
    """
    _check(_natural(n_rows) and n_rows > 0, "n_rows must be a positive integer")
    _check(budget_bytes is None or _natural(budget_bytes), "invalid budget_bytes")
    sizes = {"dense": 2 * int(n_rows), "packed": (int(n_rows) + 1) // 2}
    _check(storage is None or storage in sizes, "invalid storage")
    live, by_pid = {}, {}
    peak = 0
    for i, row in enumerate(rows):
        where = f"query {i}"
        _check(isinstance(row, Mapping), f"{where} expected a dict")
        pid = row.get("pid")
        _check(isinstance(pid, str) and pid, f"{where} invalid pid")
        where += f" ({pid})"
        for key in ("index", "calls", "exact_rows", "oracle_rows", "n_retained", "retained_bytes"):
            _check(_natural(row.get(key)), f"{where} invalid or missing {key}")
        _check(row["index"] == i, f"{where} index out of order")
        for key in ("kept", "admitted"):
            _check(type(row.get(key)) is bool, f"{where} invalid or missing {key}")
        resident, kept = pid in live, row["kept"]
        h, m, c = live.get(pid, 0), int(row["oracle_rows"]), int(row["calls"])
        _check(row["exact_rows"] == h, f"{where} exact_rows disagree with prior inventory {h}")
        _check(h <= m <= n_rows and m - h == c, f"{where} inconsistent oracle_rows or calls")
        _check(row["admitted"] == (kept and not resident), f"{where} inconsistent admitted")
        evicted = _ids(row.get("evicted_ids"), "evicted_ids", where)
        _check(evicted <= live.keys(), f"{where} eviction of absent predicate")
        _check((pid in evicted) == (resident and not kept), f"{where} kept/eviction mismatch")
        if "feature_ids" in row or "n_features" in row:
            used = _ids(row.get("feature_ids"), "feature_ids", where)
            _check(_natural(row.get("n_features")) and len(used) == row["n_features"]
                   and used <= live.keys() and pid not in used and (h < n_rows or not used),
                   f"{where} impossible feature access")

        first = pid not in by_pid
        if first:
            by_pid[pid] = dict.fromkeys(_FIELDS, 0)
        d = by_pid[pid]
        d["queries"] += 1
        d["resident_queries"] += int(resident)
        d["first_queries" if first else "repeat_queries"] += 1
        d["first_calls" if first else "repeat_calls"] += c
        d["hits" if h else "misses"] += 1
        d["repeat_misses"] += int(not first and not h)
        if h:
            d["full_hits" if h == n_rows else "partial_hits"] += 1
        d["calls"] += c
        d["exact_rows"] += h
        d["merged_rows"] += m
        d["distinct_min"] = max(d["distinct_min"], m)

        # Only the requested PID changes before selection. A resident removed
        # at its own refresh loses the post-merge count, never just the old h.
        if kept or resident:
            live[pid] = m
            d["admissions"] += int(not resident)
        else:
            d["rejections"] += 1
            d["rejected_rows"] += m
        for victim in evicted:
            by_pid[victim]["evictions"] += 1
            by_pid[victim]["evicted_rows"] += live.pop(victim)

        _check(row["n_retained"] == len(live), f"{where} n_retained disagrees with survivors")
        size = int(row["retained_bytes"])
        if live and storage is None:
            storage = next((fmt for fmt, unit in sizes.items() if unit * len(live) == size), None)
        _check(size == (len(live) * sizes.get(storage, -1)), f"{where} incorrect retained_bytes")
        _check(budget_bytes is None or size <= budget_bytes, f"{where} budget exceeded")
        peak = max(peak, size)

    for pid, d in by_pid.items():
        d["terminal_views"] = int(pid in live)
        d["terminal_rows"] = live.get(pid, 0)
        d["distinct_max"] = min(int(n_rows), d["calls"])
        d["reacquired_min"] = d["calls"] - d["distinct_max"]
        d["reacquired_max"] = d["calls"] - d["distinct_min"]
        _check(d["admissions"] == d["evictions"] + d["terminal_views"],
               f"{pid} residence count mismatch")
        _check(d["calls"] == d["merged_rows"] - d["exact_rows"]
               == d["evicted_rows"] + d["rejected_rows"] + d["terminal_rows"],
               f"{pid} conservation failed")
    totals = {k: sum(d[k] for d in by_pid.values()) for k in _FIELDS}
    return {**totals, "storage": storage, "peak_retained_bytes": peak,
            "terminal": live, "by_pid": by_pid}


def decompose_pair(baseline: Sequence[dict], candidate: Sequence[dict], *,
                   n_rows: int = 5000, storage: str | None = None,
                   budget_bytes: int | None = None) -> dict[str, int]:
    """Return signed differences. Positive saved_rows means fewer candidate charges."""
    _check(len(baseline) == len(candidate), "unpaired lengths")
    opts = dict(n_rows=n_rows, storage=storage, budget_bytes=budget_bytes)
    a, b = audit_trace(baseline, **opts), audit_trace(candidate, **opts)
    for i, (x, y) in enumerate(zip(baseline, candidate, strict=True)):
        _check(x["pid"] == y["pid"], f"unpaired predicate at query {i}")
        for key in ("dataset", "seed", "sequence_seed"):
            _check(x.get(key) == y.get(key), f"unpaired {key} at query {i}")

    def reduction(key):
        return a[key] - b[key]

    return dict(saved_rows=reduction("calls"),
                exact_offset_gain=-reduction("exact_rows"),
                merged_reduction=reduction("merged_rows"),
                first_saved=reduction("first_calls"), repeat_saved=reduction("repeat_calls"),
                eviction_reduction=reduction("evicted_rows"),
                rejection_reduction=reduction("rejected_rows"),
                terminal_reduction=reduction("terminal_rows"))
