"""Between-query retention policies over observed SemViews summaries."""

from collections import deque
from collections.abc import Iterable
from typing import TypeAlias

import numpy as np


ViewSummaries: TypeAlias = dict[str, tuple[int, float, float]]
Embeddings: TypeAlias = dict[str, np.ndarray]

_HISTORY_SIZE = 32
_HALF_LIFE = 8
_DECAY = tuple(2 ** (-age / _HALF_LIFE) for age in range(_HISTORY_SIZE))
_MAX_COUNT = (1 << 64) - 1


def _id_bytes(pid: str) -> int:
    return 4 + len(pid.encode("utf-8"))


def _take_in_order(
    ranked: Iterable[str], views: ViewSummaries, budget_bytes: int,
) -> set[str]:
    selected = set()
    for view_id in ranked:
        size = views[view_id][0]
        if size <= budget_bytes:
            selected.add(view_id)
            budget_bytes -= size
    return selected


class _ReferencePolicy:
    def __init__(self, keep_all: bool):
        self._keep_all = keep_all

    def select(
        self, *, pid: str, exact_hit: bool, feature_ids: set[str],
        views: ViewSummaries, budget_bytes: int,
    ) -> set[str]:
        if not self._keep_all:
            return set()
        if sum(summary[0] for summary in views.values()) <= budget_bytes:
            return set(views)
        # A restricted all-retained run considers other IDs first in stable order.
        ranked = sorted(views, key=lambda view_id: (view_id == pid, view_id))
        return _take_in_order(ranked, views, budget_bytes)

    def metadata_bytes(self) -> int:
        return 0


class _AccessPolicy:
    def __init__(self, *, frequency: bool, demand_only: bool):
        self._frequency = frequency
        self._demand_only = demand_only
        # Dict order is oldest to newest. Values are used only by LFU.
        self._accesses: dict[str, int] = {}

    def select(
        self, *, pid: str, exact_hit: bool, feature_ids: set[str],
        views: ViewSummaries, budget_bytes: int,
    ) -> set[str]:
        # Any prepopulated IDs have no prior access and precede observed IDs.
        accesses = dict.fromkeys(sorted(views.keys() - self._accesses.keys(), reverse=True), 0)
        accesses.update((v, count) for v, count in self._accesses.items() if v in views)
        touched = set() if self._demand_only else set(feature_ids)
        if self._demand_only or exact_hit or pid not in self._accesses:
            touched.add(pid)

        # Simultaneous feature touches preserve their previous relative order.
        # The exact request or admission, when applicable, is the last touch.
        touch_order = [v for v in accesses if v in touched and v != pid]
        if pid in touched and pid in accesses:
            touch_order.append(pid)
        for view_id in touch_order:
            count = accesses.pop(view_id)
            accesses[view_id] = min(count + 1, _MAX_COUNT) if self._frequency else 0

        ranked: Iterable[str] = reversed(accesses)
        if self._frequency:
            ranked = sorted(ranked, key=accesses.__getitem__, reverse=True)
        selected = _take_in_order(ranked, views, budget_bytes)
        self._accesses = {v: count for v, count in accesses.items() if v in selected}
        return selected

    def metadata_bytes(self) -> int:
        count_bytes = 8 if self._frequency else 0
        return sum(_id_bytes(pid) + count_bytes for pid in self._accesses)


def _positive_cosines(
    candidates: list[str], queries: list[str], embeddings: Embeddings,
) -> np.ndarray:
    ids = [pid for pid in dict.fromkeys(candidates + queries) if pid in embeddings]
    if not ids:
        return np.zeros((len(candidates), len(queries)))

    # Missing and zero-vector embeddings contribute zero cross-predicate utility.
    positions = {pid: i for i, pid in enumerate(ids, start=1)}
    vectors = np.zeros((len(ids) + 1, embeddings[ids[0]].size))
    vectors[1:] = [embeddings[pid] for pid in ids]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    left = vectors[[positions.get(pid, 0) for pid in candidates]]
    right = vectors[[positions.get(pid, 0) for pid in queries]]
    return np.clip(np.einsum("id,jd->ij", left, right), 0, 1)


class _ScorePolicy:
    def __init__(self, mode: str, embeddings: Embeddings):
        self._mode = mode
        self._embeddings = embeddings
        self._history: deque[str] = deque(maxlen=_HISTORY_SIZE)

    def select(
        self, *, pid: str, exact_hit: bool, feature_ids: set[str],
        views: ViewSummaries, budget_bytes: int,
    ) -> set[str]:
        self._history.append(pid)
        eligible = [v for v, (size, _, _) in views.items() if size <= budget_bytes]
        if sum(views[v][0] for v in eligible) <= budget_bytes:
            return set(eligible)

        weights: dict[str, float] = {}
        uniform = self._mode in {"uniform_weight", "cost"}
        for age, query in enumerate(reversed(self._history)):
            weights[query] = weights.get(query, 0.0) + (1.0 if uniform else _DECAY[age])

        # Dict order is newest-first. argmax and stable sorting preserve this tie order.
        recency = {query: i for i, query in enumerate(weights)}
        candidates = sorted(eligible, key=lambda v: (recency.get(v, _HISTORY_SIZE), v))
        if self._mode in {"cost", "exact_value"}:
            # Exact-only max is additive because each predicate has at most one view.
            def exact_score(view_id: str) -> float:
                size, oracle, _ = views[view_id]
                return weights.get(view_id, 0.0) * oracle / max(size, 1)

            return _take_in_order(sorted(candidates, key=exact_score, reverse=True), views, budget_bytes)

        queries = list(weights)
        weight = np.asarray(list(weights.values()))
        sizes = np.asarray([views[v][0] for v in candidates])
        oracle = np.asarray([views[v][1] for v in candidates])
        known = np.asarray([views[v][2] for v in candidates])
        exact = np.equal.outer(candidates, queries)
        cross = _positive_cosines(candidates, queries, self._embeddings) * known[:, None]
        benefit = np.where(exact, oracle[:, None], cross)

        if self._mode == "independent":
            scores = np.einsum("ij,j->i", benefit, weight) / np.maximum(sizes, 1)
            ranked = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
            return _take_in_order((candidates[i] for i in ranked), views, budget_bytes)

        return self._greedy_coverage(candidates, sizes, benefit, weight, budget_bytes)

    @staticmethod
    def _greedy_coverage(
        candidates: list[str], sizes: np.ndarray, benefit: np.ndarray,
        weight: np.ndarray, budget_bytes: int,
    ) -> set[str]:
        selected = sizes == 0
        covered = np.max(benefit[selected], axis=0, initial=0.0)
        denominators = np.maximum(sizes, 1)
        while True:
            fits = ~selected & (sizes <= budget_bytes)
            if not fits.any():
                break
            marginal = np.maximum(benefit - covered, 0)
            scores = np.einsum("ij,j->i", marginal, weight) / denominators
            index = int(np.argmax(np.where(fits, scores, -np.inf)))
            selected[index] = True
            budget_bytes -= int(sizes[index])
            np.maximum(covered, benefit[index], out=covered)
        return {view_id for view_id, keep in zip(candidates, selected) if keep}

    def metadata_bytes(self) -> int:
        return sum(_id_bytes(pid) for pid in self._history)


def make_policy(name: str, embeddings: Embeddings) -> _ReferencePolicy | _AccessPolicy | _ScorePolicy:
    """Return a fresh, cold policy. Embeddings are shared read-only inputs."""
    if name in {"none", "all"}:
        return _ReferencePolicy(keep_all=name == "all")
    if name in {"lru", "lfu", "demand_lru", "demand_lfu"}:
        return _AccessPolicy(frequency=name.endswith("lfu"), demand_only=name.startswith("demand_"))
    if name in {"cost", "coverage", "independent", "uniform_weight", "exact_value"}:
        return _ScorePolicy(name, embeddings)
    raise ValueError(f"Unknown retention policy: {name!r}")
