"""Shared replay primitives for checksums, process limits and atomic output."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile

# Set these before importing NumPy or spawning a worker. Engine also caps live
# BLAS and Arrow pools in case a library was imported before environment setup.
THREAD_ENV = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"), "1")
THREAD_ENV.update(TOKENIZERS_PARALLELISM="false", PYTHONHASHSEED="0")
os.environ.update(THREAD_ENV)

ROWS = 5_000


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _cpu_and_memory():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    cpu = affinity
    available = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        available = next((int(line.split()[1]) * 1024 for line in meminfo.read_text().splitlines()
                          if line.startswith("MemAvailable:")), None)
    # Respect cgroup v2 ancestor limits where Linux exposes them.
    cgroup_info = Path("/proc/self/cgroup")
    if cgroup_info.exists():
        group = next((line[3:].lstrip("/") for line in cgroup_info.read_text().splitlines()
                      if line.startswith("0::")), "")
        root = Path("/sys/fs/cgroup")
        current = root / group
        for directory in (current, *current.parents):
            if directory != root and root not in directory.parents:
                break
            cpu_max = directory / "cpu.max"
            if cpu_max.is_file():
                quota, period = cpu_max.read_text().split()
                if quota != "max":
                    cpu = min(cpu, max(1, int(quota) // int(period)))
            limit, used = directory / "memory.max", directory / "memory.current"
            if limit.is_file() and used.is_file():
                max_bytes = limit.read_text().strip()
                if max_bytes != "max":
                    room = max(0, int(max_bytes) - int(used.read_text()))
                    available = room if available is None else min(available, room)
    memory_workers = max(1, available // (2 * 1024**3)) if available is not None else cpu
    return {"affinity_cpus": affinity, "cpu_limit": cpu, "memory_available_bytes": available,
            "worker_ceiling": min(cpu, memory_workers)}


def _peak_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


@contextmanager
def launcher_lock(out):
    with (out / ".launcher.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise ValueError(f"another launcher owns {out}") from err
        yield
