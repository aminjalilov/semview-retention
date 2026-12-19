"""Exercise planner ties, tiny residuals, single-sided and two-sided grid plans."""

import numpy as np
import pytest

from budgeted.planner import grid_plan
from semviews.operators.region_filter import CertifiedFilter, CertConfig
from semviews.workloads.runner import OPERATOR, Targets


@pytest.mark.parametrize("m", [0, 1, 39, 142, 143, 200, 486, 1250, 4800, 5000])
@pytest.mark.parametrize("shape", ["extreme", "random"])
def test_matches_original_plan(m, shape):
    cfg = CertConfig(**OPERATOR)
    op = CertifiedFilter(None, None, {}, cfg=cfg)
    rng = np.random.default_rng(m)
    scores = (np.sort(rng.beta(.1, .2, m)) if shape == "random"
              else np.full(m, 1.0 if m % 3 == 0 else 0.))
    args = (np.arange(m), np.r_[0., scores.cumsum()], float(m // 7), Targets())
    assert grid_plan(op, *args) == op._plan(*args)
