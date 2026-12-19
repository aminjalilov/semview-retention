"""Paired continuous-clock replay through the SemViews runtime."""

from pathlib import Path
import sys


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parent
RUNTIME = STUDY / "runtime"
RUNS = ROOT / "runs"
PIN = "b102ced758428a47191a2a83f1890e44bb715e41"

sys.path.insert(0, str(RUNTIME))
