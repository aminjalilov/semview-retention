"""Between-query retention around the pinned SemViews CertifiedFilter on recorded outputs."""

from __future__ import annotations

import os
from time import perf_counter_ns, thread_time_ns

from . import _runtime  # configure native threads before numerical imports
from .codec import PackedView, pack, payload_bytes
from .inputs import ReplayInputs
from .policies import make_policy
from .planner import grid_plan

import numpy as np
from semviews.catalog import Catalog, ORACLE, UNKNOWN, View
from semviews.operators.region_filter import CertConfig, CertifiedFilter
from semviews.workloads.runner import OPERATOR, Targets

_TARGETS = Targets(precision=.9, recall=.9, delta=.05)


_PLANNER = os.environ.get("BUDGETED_PLANNER", "vectorized")
if _PLANNER not in {"upstream", "vectorized", "verify"}:
    raise ValueError("unknown BUDGETED_PLANNER")


class _ObservedFilter(CertifiedFilter):
    """Observe features after the early-return check, keeping the upstream selection intact."""

    feature_ids: tuple[str, ...] = ()

    def _plan(self, order, cum_p, k_pos, t):
        if _PLANNER == "upstream":
            return super()._plan(order, cum_p, k_pos, t)
        fast = grid_plan(self, order, cum_p, k_pos, t)
        if _PLANNER == "verify" and fast != super()._plan(order, cum_p, k_pos, t):
            raise RuntimeError("planner mismatch")
        return fast

    def _features(self, pid, views):
        self.feature_ids = tuple(view.predicate_id for view in views)
        return super()._features(pid, views)


def _score(mask: np.ndarray, truth: np.ndarray) -> dict:
    # Same empty-set conventions as Bench.run. Never return masks or row IDs.
    positives = int(np.count_nonzero(truth))
    returned = int(np.count_nonzero(mask))
    tp = int(np.count_nonzero(mask & truth))
    precision = tp / returned if returned else 1.
    recall = tp / positives if positives else 1.
    return dict(positive_count=positives, n_returned=returned, tp=tp,
                fp=returned - tp, fn=positives - tp, precision=precision, recall=recall,
                met=precision >= _TARGETS.precision and recall >= _TARGETS.recall)


def _summary(view: View, packed: bool) -> tuple[int, float, float]:
    size = (view.labels.size + 1) // 2 if packed else payload_bytes(view)
    return size, float((view.provenance == ORACLE).mean()), float((view.labels != UNKNOWN).mean())


class Engine:
    """Reuse immutable replay inputs across runs. A run owns all mutable query state."""

    def __init__(self, dataset: str, *, policy_factory=None):
        self._inputs = ReplayInputs(dataset)
        self._policy_factory = policy_factory
        self.dataset = dataset
        self.pids = self._inputs.pids.copy()
        self.texts = self._inputs.texts.copy()
        self.embeddings = self._inputs.embeddings.copy()
        self.embedding_bytes = sum(v.nbytes for v in self.embeddings.values())
        self.n_rows = len(self._inputs.row_ids)

    def run(self, sequence: list[str], *, policy: str, budget_bytes: int, seed: int,
            storage: str = "dense", use_views: bool = True) -> list[dict]:
        """Use matched query-position RNG seeds even when earlier executions diverge."""
        return self._run(sequence, policy, budget_bytes, seed, storage, use_views)

    def _run(self, sequence, policy, budget_bytes, seed, storage, use_views, *, upstream_rng=None):
        if storage not in {"dense", "packed"}:
            raise ValueError(f"invalid storage {storage!r}")
        if not isinstance(budget_bytes, (int, np.integer)) or budget_bytes < 0:
            raise ValueError("budget_bytes must be a nonnegative integer")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        factory = make_policy if self._policy_factory is None else self._policy_factory
        selector = factory(policy, self._inputs.embeddings.copy())
        cfg = CertConfig(**OPERATOR, use_views=use_views)
        state: dict[str, View | PackedView] = {}
        rows = []
        for index, pid in enumerate(sequence):
            if pid not in self._inputs.texts:
                raise ValueError(f"unknown predicate {pid!r}")
            rng = upstream_rng if upstream_rng is not None else np.random.default_rng([seed, index])
            state, row = self._query(state, selector, pid, index, int(budget_bytes),
                                     storage == "packed", cfg, rng)
            rows.append(row)
        return rows

    def _query(self, state, selector, pid, index, budget, packed, cfg, rng):
        # Everything here except the returned survivors and aggregate log is query-local.
        start = perf_counter_ns()
        inputs = self._inputs
        oracle = inputs.oracle.clone()  # new meter and paid-row bitmap, shares only read-only tape
        meter = oracle.meter
        helper = inputs.helper.clone(meter)
        catalog = Catalog(self.dataset, self.n_rows)
        codec_ns = 0
        if packed:
            t = thread_time_ns()
            catalog.views = {p: v.unpack() for p, v in state.items()}
            codec_ns = thread_time_ns() - t
        else:
            catalog.views = state.copy()
        exact = int(np.count_nonzero(catalog.get(pid).provenance == ORACLE)) if pid in catalog else 0
        op = _ObservedFilter(oracle, catalog, inputs.texts, helper=helper, embedder=inputs.embedder,
                             cfg=cfg, row_features=inputs.row_features)
        with meter.scope(pid):
            result = op.run(pid, _TARGETS, rng)
        # _finish has already registered or merged the candidate with ORACLE precedence.
        oracle_rows = int(np.count_nonzero(catalog.get(pid).provenance == ORACLE))
        if exact + meter.calls != oracle_rows:
            raise RuntimeError("paid and previously exact labels disagree with merged provenance")
        t = thread_time_ns()
        summaries = {p: _summary(v, packed) for p, v in catalog.views.items()}
        keep = selector.select(pid=pid, exact_hit=exact > 0, feature_ids=set(op.feature_ids),
                               views=summaries, budget_bytes=budget)
        metadata = int(selector.metadata_bytes())
        policy_ns = thread_time_ns() - t
        if not isinstance(keep, set) or not keep.issubset(catalog.views):
            raise ValueError("policy returned unknown survivors")
        # Preserve insertion order for the upstream feature selector's stable tie breaks.
        # Only the just-registered view can have changed since the previous boundary.
        if packed:
            t = thread_time_ns()
            survivors = {p: pack(v) if p == pid else state[p]
                         for p, v in catalog.views.items() if p in keep}
            codec_ns += thread_time_ns() - t
        else:
            survivors = {p: v for p, v in catalog.views.items() if p in keep}
        retained = sum(payload_bytes(v) for v in survivors.values())
        if retained > budget:
            raise ValueError(f"policy exceeded budget: {retained} > {budget}")
        elapsed_ns = perf_counter_ns() - start

        # Scoring occurs only after selection. The selector never receives the oracle or mask.
        scores = _score(result.mask, inputs.oracle.ground_truth(pid).astype(bool))
        row = dict(index=index, pid=pid, calls=meter.calls, helper_calls=meter.helper_calls,
                   tokens=meter.tokens_in + meter.tokens_out, tokens_in=meter.tokens_in,
                   tokens_out=meter.tokens_out, exact_rows=exact, oracle_rows=oracle_rows,
                   n_features=len(op.feature_ids), feature_ids=list(op.feature_ids),
                   admitted=pid not in state and pid in keep, kept=pid in keep,
                   evicted_ids=sorted(state.keys() - keep), n_retained=len(survivors),
                   retained_bytes=retained, metadata_bytes=metadata,
                   policy_us=policy_ns / 1000, codec_us=codec_ns / 1000,
                   elapsed_us=elapsed_ns / 1000, **scores)
        return survivors, row
