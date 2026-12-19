"""NumPy evaluation of the SemViews planner's existing grid, preserving its tie order.

Adapted from CertifiedFilter._plan in semviews/lotus-semviews b102ced.
Copyright 2026 The semviews authors. Licensed under the Apache License, Version 2.0.
See ../../../third-party/semviews/LICENSE. Changes here concern planner enumeration only.
"""

from . import _runtime
import numpy as np


def _bounds(op, sizes, mass, samples, alphas, upper):
    """Predicted bound counts for each (boundary, delta split, draw count).

    Each side of a plan depends on just its own boundary. Compute it once,
    using the original _pred_x and _fpc arithmetic and upstream CP tables.
    """
    out = np.zeros((len(sizes), len(alphas), len(samples)))
    cfg = op.cfg
    tables = [op._tables(a) for a in alphas]
    for k, n in enumerate(samples[1:], start=1):
        use = n < .7 * sizes
        if not use.any():
            continue
        size = sizes[use, None]
        rate = mass[use, None] / size
        mean = rate * n
        if cfg.plan_margin > 0:
            margin = cfg.plan_margin * np.sqrt(np.maximum(mean * (1 - rate), 0.))
            mean = mean + margin if upper else mean - margin
        # Like Python round on the upstream float64 samples, ties go to even.
        x = np.clip(np.rint(mean), 0, n).astype(int)
        rates = np.stack([table[n][0 if upper else 1] for table in tables])
        bound = rates[np.arange(len(alphas)), x]
        if cfg.without_replacement:
            p = x / n
            bound = p + (bound - p) * np.sqrt(np.maximum(size - n, 0) / (size - 1))
        out[use, :, k] = bound * size
    return out


def grid_plan(op, order, cum_p, k_pos, t):
    """Select the first feasible minimum in (i, j, split, n_x, n_a) order."""
    cfg = op.cfg
    m = len(order)
    fallback = (0, m, 0, 0, 0.5)
    q = np.unique(np.linspace(0, m, cfg.q_grid + 1).astype(int))
    samples = np.array((0, *cfg.n_grid))
    # Slot zero is the single-sided plan, with unsplit delta.
    splits = np.array((.5, *cfg.delta_splits))
    left = q
    right = m - q
    i, j = np.triu_indices(len(q))
    cost_o = q[j] - q[i]

    def allowed(size):
        return np.where(size[:, None] == 0, samples == 0,
                        (samples > 0) & (samples < .7 * size[:, None]))

    both = (left[i] > 0) & (right[j] > 0)
    slots = both[:, None] == (np.arange(len(splits)) != 0)
    # np.nonzero traverses in C order, matching the five nested loops.
    pair, split, x, a = np.nonzero(
        slots[:, :, None, None] & allowed(left)[i, None, :, None]
        & allowed(right)[j, None, None, :])
    costs = cost_o[pair] + samples[x] + samples[a]
    viable = costs < m
    if not viable.any():
        return fallback
    i, j = i[pair[viable]], j[pair[viable]]
    split, x, a, costs = split[viable], x[viable], a[viable], costs[viable]

    ux = _bounds(op, left, cum_p[q], samples,
                 [t.delta, *(t.delta * f for f in cfg.delta_splits)], True)
    la = _bounds(op, right, cum_p[-1] - cum_p[q], samples,
                 [t.delta, *(t.delta * (1 - f) for f in cfg.delta_splits)], False)
    positives = k_pos + (cum_p[q[j]] - cum_p[q[i]])
    total = positives + la[j, split, a]
    missed = np.maximum(ux[i, split, x] - cum_p[q[i]] * samples[x] / np.maximum(left[i], 1), 0.)
    ret = positives + right[j]
    recall = np.divide(total, total + missed, out=np.ones_like(total), where=total + missed != 0)
    precision = np.divide(total, ret, out=np.ones_like(total), where=ret != 0)
    costs[~((recall >= t.recall) & (precision >= t.precision))] = m
    b = np.argmin(costs)
    if costs[b] == m:
        return fallback
    return (int(q[i[b]]), int(q[j[b]]), int(samples[x[b]]), int(samples[a[b]]), float(splits[split[b]]))
