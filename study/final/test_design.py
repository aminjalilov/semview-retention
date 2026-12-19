"""Check that portability changes preserve the frozen design and output boundary."""

import unittest

from study.evaluation import ROOT, STUDY
from study.evaluation.manifest import decode_json, identity, plan_config, run_path

from .design import DATASETS, inventory, master_seed, new_design, smoke_design


class FrozenDesignTest(unittest.TestCase):
    def test_design_components_match_the_record(self):
        raw = new_design(master_seed())
        pids = {dataset: set(inventory(dataset)) for dataset in DATASETS}
        plan = plan_config(raw, pids, {})
        recorded = decode_json((STUDY / "final/design_provenance.json").read_bytes())
        components = {key: identity(raw[key]) for key in ("traces", "cells", "policies")}
        components["runs"] = identity(plan["runs"])
        self.assertEqual(components, recorded["stable_design_components_sha256"])
        self.assertEqual(len(plan["traces"]), 108)
        self.assertEqual(len(plan["runs"]), 2088)

    def test_smoke_uses_the_original_prefix_and_execution_seed(self):
        smoke = smoke_design()["traces"]["reviews-spaced4-01"]
        original = new_design(master_seed())["traces"]["reviews-spaced4-01"]
        self.assertEqual(smoke["sequence"], original["sequence"][:96])
        self.assertEqual(smoke["times"], original["times"][:96])
        self.assertEqual(smoke["execution_seed"], original["execution_seed"])

    def test_replay_outputs_cannot_target_evidence(self):
        for path in (ROOT / "results", ROOT / "runs", ROOT / "runs/../results/analysis.json"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                run_path(path)
        self.assertEqual(run_path(ROOT / "runs/panel"), ROOT / "runs/panel")
