"""Executor-owned clock delivery, boundary evidence, and worker measurement."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
from numbers import Integral
import os
import sys
from time import perf_counter_ns, process_time_ns

from budgeted.benchmark import _peak_rss, canonical
from threadpoolctl import threadpool_info

from . import RUNTIME, STUDY
from .evidence import decision_reason, validate_diagnostics
from .manifest import PACKED_VIEW_BYTES, ROWS, confined


_engine = None
_dataset = None
_clock = None


class ArrivalAdapter:
    """Policy code sees the current arrival time only, after the current filter completes."""

    def __init__(self, policy, times, metadata_cap):
        self._policy = policy
        self._times = iter(times)
        self._select_at = getattr(policy, "select_at", None)
        self._diagnostics = getattr(policy, "diagnostics", None)
        self.metadata_cap = metadata_cap
        self.current_time = None

    def select(self, **inputs):
        self.current_time = next(self._times)
        if self._select_at is not None:
            return self._select_at(self.current_time, **inputs)
        return self._policy.select(**inputs)

    def metadata_bytes(self):
        size = self._policy.metadata_bytes()
        if isinstance(size, bool) or not isinstance(size, Integral) or not 0 <= size <= self.metadata_cap:
            raise ValueError("policy metadata cap exceeded or byte count is invalid")
        return int(size)

    def diagnostics(self, seen):
        result = self._diagnostics() if self._diagnostics else {}
        return validate_diagnostics(result, seen)


class WorkerClock:
    def __init__(self, extension, settings, metadata_cap):
        from budgeted.policies import make_policy

        self.stock = make_policy
        self.custom = extension
        self.settings = settings
        self.metadata_cap = metadata_cap
        self.times = ()

    def __call__(self, name, embeddings):
        if name.startswith("ext:"):
            policy = self.custom(name[4:], embeddings, deepcopy(self.settings[name]))
        else:
            policy = self.stock(name, embeddings)
        return ArrivalAdapter(policy, self.times, self.metadata_cap)


def extension_factory(filename):
    if filename is None:
        return None
    spec = spec_from_file_location("study._evaluation_extension", confined(STUDY / filename, STUDY))
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "make_policy", None)):
        raise ValueError("extension must define make_policy(name, embeddings, settings)")
    return module.make_policy


def initialize(settings, extension, metadata_cap, planner):
    global _engine, _dataset, _clock
    os.environ["BUDGETED_PLANNER"] = planner
    from budgeted import engine

    if engine._PLANNER != planner or confined(engine.__file__) != RUNTIME / "budgeted/engine.py":
        raise RuntimeError("worker is using the wrong canonical runtime or planner")
    _engine = _dataset = None
    _clock = WorkerClock(extension_factory(extension), settings, metadata_cap)


def make_engine(dataset):
    from budgeted.codec import PackedView
    from budgeted.engine import Engine

    class EvidenceEngine(Engine):
        def _query(self, state, selector, pid, index, budget, packed, cfg, rng):
            survivors, row = super()._query(state, selector, pid, index, budget, packed, cfg, rng)
            if not packed or any(not isinstance(view, PackedView) for view in survivors.values()):
                raise ValueError("evaluation requires lossless packed boundary state")
            payload = hashlib.sha256(canonical(list(survivors)))
            for view in survivors.values():
                payload.update(view.payload)
            row.update(
                arrival_time=selector.current_time,
                decision_reason=decision_reason(row, budget, PACKED_VIEW_BYTES),
                retained_payload_sha256=payload.hexdigest(),
                policy_diagnostics=selector.diagnostics(index + 1),
            )
            return survivors, row

    return EvidenceEngine(dataset, policy_factory=_clock)


def execute(run, trace):
    global _engine, _dataset
    start = perf_counter_ns()
    rss_start = _peak_rss()
    input_load_ns = 0
    if _dataset != run["dataset"]:
        before = perf_counter_ns()
        _engine = make_engine(run["dataset"])
        _dataset = run["dataset"]
        input_load_ns = perf_counter_ns() - before
    if _engine.n_rows != ROWS or any(pid not in _engine.texts for pid in trace["sequence"]):
        raise ValueError("trace differs from canonical dataset dimensions or predicate identities")
    _clock.times = trace["times"]
    before = perf_counter_ns()
    cpu_before = process_time_ns()
    rows = _engine.run(trace["sequence"], policy=run["policy"],
                       budget_bytes=run["payload_cap_bytes"], seed=run["execution_seed"],
                       storage="packed")
    telemetry = {
        "worker_pid": os.getpid(), "input_load_wall_ns": input_load_ns,
        "replay_wall_ns": perf_counter_ns() - before,
        "replay_process_cpu_ns": process_time_ns() - cpu_before,
        "worker_task_wall_ns": perf_counter_ns() - start,
        "worker_peak_rss_before_bytes": rss_start, "worker_peak_rss_bytes": _peak_rss(),
        "common_predicate_embedding_bytes": _engine.embedding_bytes,
        "effective_native_pools": [{k: pool[k] for k in ("internal_api", "num_threads", "version")}
                                   for pool in threadpool_info()],
    }
    _clock.times = ()
    return rows, telemetry
