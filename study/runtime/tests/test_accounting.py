"""Hand-built logs independent of Engine plus one integration check on real outputs."""

import pytest

from budgeted.accounting import audit_trace, decompose_pair


def row(i, p, h, m, kept, admitted, victims, live, *, unit=10):
    return dict(index=i, pid=p, calls=m-h, oracle_rows=m, exact_rows=h, kept=kept,
                admitted=admitted, evicted_ids=victims, n_retained=live,
                retained_bytes=live * unit)


def trace():
    return [row(0, "a", 0, 3, True, True, [], 1),
            row(1, "b", 0, 2, False, False, [], 1),
            row(2, "a", 3, 5, False, False, ["a"], 0),
            row(3, "a", 0, 4, True, True, [], 1),
            row(4, "b", 0, 2, True, True, ["a"], 1)]


def test_rejection_own_refresh_eviction_and_readmission():
    r = audit_trace(trace(), n_rows=5, budget_bytes=10)
    assert r["calls"] == 13 == r["merged_rows"] - r["exact_rows"]
    assert (r["first_calls"], r["repeat_calls"]) == (5, 8)
    assert (r["first_queries"], r["repeat_queries"]) == (2, 3)
    assert (r["hits"], r["partial_hits"], r["misses"], r["repeat_misses"]) == (1, 1, 4, 2)
    assert (r["evicted_rows"], r["rejected_rows"], r["terminal_rows"]) == (9, 2, 2)
    assert r["terminal"] == {"b": 2}
    assert (r["admissions"], r["evictions"], r["rejections"]) == (3, 2, 1)
    assert r["by_pid"]["a"]["evicted_rows"] == r["by_pid"]["a"]["calls"] == 9
    assert (r["distinct_min"], r["distinct_max"]) == (7, 9)
    assert (r["reacquired_min"], r["reacquired_max"]) == (4, 6)


def test_packed_zero_exact_resident_full_hit_and_multiple_evictions():
    rows = [row(0, "a", 0, 0, True, True, [], 1, unit=3),
            row(1, "a", 0, 5, True, False, [], 1, unit=3),
            row(2, "b", 0, 2, True, True, [], 2, unit=3),
            row(3, "a", 5, 5, False, False, ["a", "b"], 0, unit=3)]
    s = audit_trace(rows, n_rows=5, budget_bytes=6)
    assert s["storage"] == "packed" and s["peak_retained_bytes"] == 6
    assert s["resident_queries"] == 2 and s["full_hits"] == 1
    assert s["repeat_misses"] == 1 and s["terminal"] == {}
    assert s["evicted_rows"] == s["calls"] == 7 and s["reacquired_max"] == 0
    assert audit_trace([], n_rows=5)["calls"] == 0


def test_signed_components_all_and_none():
    none = [row(0, "a", 0, 4, False, False, [], 0), row(1, "a", 0, 2, False, False, [], 0)]
    all_ = [row(0, "a", 0, 4, True, True, [], 1), row(1, "a", 4, 5, True, False, [], 1)]
    assert audit_trace(none, n_rows=5, budget_bytes=0)["rejected_rows"] == 6
    assert audit_trace(all_, n_rows=5)["terminal_rows"] == 5
    d = decompose_pair(none, all_, n_rows=5)
    assert d == dict(saved_rows=1, exact_offset_gain=4, merged_reduction=-3,
                     first_saved=0, repeat_saved=1, eviction_reduction=0,
                     rejection_reduction=6, terminal_reduction=-5)
    assert decompose_pair(all_, none, n_rows=5) == {k: -v for k, v in d.items()}


@pytest.mark.parametrize("index,broken", [
    (0, {"index": 1}), (0, {"pid": ""}), (0, {"calls": True}), (0, {"calls": 3.}),
    (0, {"oracle_rows": 6, "calls": 6}), (0, {"calls": 2}), (0, {"oracle_rows": -1}),
    (0, {"admitted": False}), (0, {"kept": 1}), (1, {"evicted_ids": ["b"]}),
    (1, {"feature_ids": ["b"], "n_features": 1}), (2, {"kept": True}),
    (2, {"evicted_ids": []}), (2, {"evicted_ids": ["a", "a"]}),
    (2, {"exact_rows": 2, "calls": 3}),  # passes m=h+c but contradicts residence
    (3, {"exact_rows": 1, "calls": 3}),  # impossible reuse after true eviction
    (3, {"n_retained": 2}), (3, {"retained_bytes": 3}), (4, {"feature_ids": ["a"]}),
])
def test_impossible_trace(index, broken):
    rows = trace()
    rows[index].update(broken)
    with pytest.raises(ValueError, match=f"query {index}"):
        audit_trace(rows, n_rows=5)


def test_invalid_cap_format_missing_field_and_pairing():
    with pytest.raises(ValueError, match="budget"):
        audit_trace(trace(), n_rows=5, budget_bytes=9)
    with pytest.raises(ValueError, match="retained_bytes"):
        audit_trace(trace(), n_rows=5, storage="packed")
    broken = trace()
    del broken[0]["exact_rows"]
    with pytest.raises(ValueError, match="exact_rows"):
        audit_trace(broken, n_rows=5)
    with pytest.raises(ValueError, match="lengths"):
        decompose_pair(trace(), trace()[:-1], n_rows=5)
    with pytest.raises(ValueError, match="predicate"):
        decompose_pair(trace()[:1], [dict(trace()[0], pid="other")], n_rows=5)
    with pytest.raises(ValueError, match="seed"):
        decompose_pair(trace(), [dict(r, seed=0) for r in trace()], n_rows=5)


def test_actual_engine_traces():
    from budgeted.engine import Engine

    e = Engine("reviews")
    a, b = "reviews/mixed", "reviews/price_value"
    seq = [a, b, a, a, b]
    runs = {}
    for policy, storage, budget in (("none", "dense", 0), ("all", "dense", 400000),
                                    ("demand_lru", "packed", 2500)):
        run = e.run(seq, seed=19, policy=policy, storage=storage, budget_bytes=budget)
        s = audit_trace(run, budget_bytes=budget, storage=storage)
        assert s["calls"] == sum(r["calls"] for r in run)
        assert s["calls"] == s["evicted_rows"] + s["rejected_rows"] + s["terminal_rows"]
        runs[policy] = run
    assert audit_trace(runs["demand_lru"])["evictions"] == 3
    d = decompose_pair(runs["none"], runs["all"])
    assert d["saved_rows"] == d["exact_offset_gain"] + d["merged_reduction"]
    assert d["saved_rows"] == d["first_saved"] + d["repeat_saved"]
