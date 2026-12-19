import unittest

from .evidence import contrast, validate_diagnostics
from .manifest import check_control, clock, normalize_trace
from .replay import ArrivalAdapter


class ContinuousClockTest(unittest.TestCase):
    def test_policy_receives_fractional_tied_and_ordered_arrivals(self):
        class Selector:
            def select_at(self, tick, *, pid):
                self.latest = tick
                return {pid}

        timestamps = [0, .125, .125, .125000001, 2.75]
        selector = Selector()
        adapter = ArrivalAdapter(selector, clock(timestamps), 3072)
        for tick in timestamps:
            self.assertEqual(adapter.select(pid="p"), {"p"})
            self.assertEqual(selector.latest, tick)

    def test_reject_decreasing_or_lossy_arrivals(self):
        for timestamps in ([1, 0], [float("nan")], [2**53 + 1], [True], [-1]):
            with self.subTest(timestamps=timestamps), self.assertRaises(ValueError):
                clock(timestamps)

    def test_control_is_paired_on_clock_and_phase_counts(self):
        pids = {"reviews": {"a", "b"}}
        common = {"dataset": "reviews", "workload": "example", "pair": 0,
                  "times": [0, 1.5, 2.75], "phase_ends": [1, 3],
                  "execution_seed": 4, "arrival_seed": 3}
        base = normalize_trace("original", {**common, "sequence": ["a", "b", "a"]}, pids)
        control = {**common, "control_of": "original", "variant": "shuffle"}
        matched = normalize_trace("control", {**control, "sequence": ["a", "a", "b"]}, pids)
        check_control("control", {"original": base, "control": matched})
        invalid = normalize_trace("control", {**control, "sequence": ["b", "a", "a"]}, pids)
        with self.assertRaises(ValueError):
            check_control("control", {"original": base, "control": invalid})


class EvidenceTest(unittest.TestCase):
    def test_contrast_uses_actual_charges_and_checks_decomposition(self):
        baseline = {"charges": 7, "queries": 2, "prior_exact": 3, "merged_exact": 10, "misses": 0}
        candidate = {"charges": 5, "queries": 2, "prior_exact": 6, "merged_exact": 11, "misses": 1}
        result = contrast(baseline, candidate)
        self.assertEqual((result["saved_charges"], result["more_prior_exact"],
                          result["fewer_merged_exact"]), (2, 3, -1))
        with self.assertRaises(ValueError):
            contrast(baseline, {**candidate, "charges": 3})

    def test_validates_causal_switch_and_bin_counts(self):
        data = {"switch_query": 3, "observed_bins": (5,), "returned_bins": (2,)}
        self.assertEqual(validate_diagnostics(data, 3)["returned_bins"], [2])
        with self.assertRaises(ValueError):
            validate_diagnostics(data, 2)
        with self.assertRaises(ValueError):
            validate_diagnostics({**data, "returned_bins": [6]}, 3)
