"""Regressions on the actual 5k-row releases. Run with .venv/bin/python -m pytest."""

import gc
import weakref
import numpy as np
import pytest

from budgeted import engine as api
from budgeted.codec import PackedView, pack, payload_bytes
from budgeted.engine import Engine
from semviews.catalog import View, NONE, DERIVED, ORACLE, UNKNOWN

A = "reviews/mixed"
B = "reviews/price_value"


@pytest.fixture(scope="module")
def engine():
    return Engine("reviews")


def stable(rows):
    return [{k: v for k, v in row.items()
             if k not in {"elapsed_us", "policy_us", "codec_us", "retained_bytes"}} for row in rows]


@pytest.mark.parametrize("length", [0, 1, 5, 5000, 5001])
def test_payload_roundtrip_and_independence(length):
    labels = np.resize(np.array([UNKNOWN, 0, 0, 1, 1], np.int8), length)
    provenance = np.resize(np.array([NONE, ORACLE, DERIVED, ORACLE, DERIVED], np.int8), length)
    src = View(A, "{text}", "oracle", labels, provenance, {"test": True})
    frozen = pack(src)
    assert payload_bytes(frozen) == (length + 1) // 2
    assert payload_bytes(src) == 2 * length
    assert isinstance(frozen.payload, bytes)
    dense = frozen.unpack()
    assert dense.meta == src.meta and dense.model == src.model and dense.text == src.text
    for a, b in ((labels, dense.labels), (provenance, dense.provenance)):
        np.testing.assert_array_equal(a, b, strict=True)
        assert not np.shares_memory(a, b)
    dense.labels[:] = 0
    np.testing.assert_array_equal(frozen.unpack().labels, src.labels)


def test_invalid_payload():
    with pytest.raises(ValueError):
        pack(View(A, "", "", np.array([2], np.int8), np.array([DERIVED], np.int8)))


def test_zero_budget_recharges_and_resets(engine):
    args = dict(policy="coverage", budget_bytes=0, seed=0)
    cold = engine.run([A, B, A], **args)
    assert stable(cold) == stable(engine.run([A, B, A], **args))
    assert all(r["retained_bytes"] == r["exact_rows"] == r["n_features"] == 0 for r in cold)
    assert all(r["calls"] > 0 and r["tokens"] == r["tokens_in"] + r["tokens_out"] > 0 for r in cold)
    assert all(r["oracle_rows"] == r["calls"] <= 5000 for r in cold)
    other = engine.run([B, B, A], policy="none", budget_bytes=0, seed=0)
    for metric in ("calls", "tokens", "tp", "fp", "fn"):
        assert other[2][metric] == cold[2][metric]  # same per-position random stream


@pytest.mark.parametrize("storage,cap", [("dense", 10000), ("packed", 2500)])
def test_real_eviction_and_reacquisition(engine, storage, cap):
    trace = [A, B, A]
    r = engine.run(trace, policy="demand_lru", budget_bytes=cap, storage=storage,
                   seed=7, use_views=False)
    assert [x["evicted_ids"] for x in r] == [[], [A], [B]]
    assert all(x["admitted"] and x["retained_bytes"] == cap for x in r)
    cold = engine.run(trace, policy="none", budget_bytes=0, seed=7)
    assert r[2]["exact_rows"] == 0 and r[2]["calls"] == cold[2]["calls"] > 0
    assert r[2]["tokens"] == cold[2]["tokens"] > 0


def test_derived_is_not_exact_and_feature_access_skips_early_return(engine):
    r = engine.run([A, B, A, A, A, A], policy="all", budget_bytes=400000, seed=0)
    assert 0 < r[0]["calls"] < 5000  # contains derived rows
    assert r[1]["feature_ids"] == [A] and r[1]["exact_rows"] == 0
    assert r[2]["exact_rows"] == r[0]["calls"] and r[2]["calls"] > 0
    assert r[2]["feature_ids"] == [B]
    assert r[-1]["exact_rows"] == 5000
    assert r[-1]["calls"] == r[-1]["tokens"] == r[-1]["n_features"] == r[-1]["helper_calls"] == 0
    assert r[-1]["precision"] == r[-1]["recall"] == 1.


def test_disable_features_preserves_only_exact_reuse(engine):
    rows = engine.run([A, B, A], policy="all", budget_bytes=400000, seed=5, use_views=False)
    assert not any(r["feature_ids"] for r in rows)
    assert rows[2]["exact_rows"] == rows[0]["calls"] > 0


def test_same_capacity_packed_and_dense(engine):
    seq = [A, B, A] + engine.pids[:5] + [A, B]
    dense = engine.run(seq, policy="coverage", budget_bytes=20000, seed=4)
    packed = engine.run(seq, policy="coverage", budget_bytes=5000, seed=4, storage="packed")
    assert stable(dense) == stable(packed)
    for a, b in zip(dense, packed, strict=True):
        assert a["retained_bytes"] == 4 * b["retained_bytes"] <= 20000
        assert a["codec_us"] == 0 < b["codec_us"] <= b["elapsed_us"]


def test_policy_contract_and_no_dense_aliases(engine, monkeypatch):
    calls = []
    refs = []
    original = api._ObservedFilter._finish

    def record(op, *args, **kwargs):
        res = original(op, *args, **kwargs)
        refs.extend(weakref.ref(v.labels) for v in op.catalog.views.values())
        refs.extend(weakref.ref(v.provenance) for v in op.catalog.views.values())
        refs.extend(weakref.ref(v) for v in (op, op.oracle, op.helper, res.mask, op.catalog))
        return res

    class Spy:
        def select(self, *, pid, exact_hit, feature_ids, views, budget_bytes):
            assert all(size == 2500 and 0 <= oracle <= known <= 1
                       for size, oracle, known in views.values())
            calls.append((pid, exact_hit, feature_ids, set(views)))
            return {pid}

        def metadata_bytes(self):
            return 17

    def spy_policy(name, embeddings):
        assert all(v.shape == (384,) and not v.flags.writeable for v in embeddings.values())
        return Spy()

    query = engine._query

    def check_boundary(state, *args):
        assert all(isinstance(v, PackedView) for v in state.values())
        gc.collect()
        assert all(ref() is None for ref in refs)
        return query(state, *args)

    monkeypatch.setattr(api, "make_policy", spy_policy)
    monkeypatch.setattr(api._ObservedFilter, "_finish", record)
    monkeypatch.setattr(engine, "_query", check_boundary)
    r = engine.run([A, A, B, A], policy="spy", budget_bytes=2500, seed=8, storage="packed")
    assert calls == [(A, False, set(), {A}), (A, True, set(), {A}),
                     (B, False, {A}, {A, B}), (A, False, {B}, {A, B})]
    assert all(x["metadata_bytes"] == 17 for x in r)
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_reject_over_budget_policy(engine, monkeypatch):
    class Bad:
        def select(self, **kwargs):
            return set(kwargs["views"])

        def metadata_bytes(self):
            return 0

    monkeypatch.setattr(api, "make_policy", lambda *_: Bad())
    with pytest.raises(ValueError, match="exceeded budget"):
        engine.run([A], policy="bad", budget_bytes=2499, seed=0, storage="packed")


def test_empty_conventions():
    empty, one = np.array([False]), np.array([True])
    assert api._score(empty, empty)["met"]
    assert api._score(empty, one)["precision"] == 1 and api._score(empty, one)["recall"] == 0
    assert api._score(one, empty)["precision"] == 0 and api._score(one, empty)["recall"] == 1


def test_invalid_request(engine):
    for kwargs in [dict(budget_bytes=-1), dict(storage="other"), dict(seed=-1)]:
        with pytest.raises(ValueError):
            engine.run([A], **{**dict(policy="none", budget_bytes=0, seed=0), **kwargs})
    with pytest.raises(ValueError, match="unknown predicate"):
        engine.run(["goemotions/anger"], policy="none", budget_bytes=0, seed=0)
