"""Process setup shared by the preparer, replay and engine tests."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/lotus-semviews"
DATA = ROOT / "data/engine"
ENCODER = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MINILM = DATA / f"minilm-{ENCODER[:8]}"
DATASETS = ("reviews", "goemotions")
MODEL = "oracle-llama"
PROMPT = "lotus-1.2.4-sem_filter-default"
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(VENDOR / "src"))


def limit_threads():
    # Also cover the case where an experiment harness imported NumPy first.
    from threadpoolctl import threadpool_limits
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    threadpool_limits(limits=1)
