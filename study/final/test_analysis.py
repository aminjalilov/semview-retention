import unittest

from .analysis import weighted_ratio


class MatchedAnalysisTest(unittest.TestCase):
    def test_weighted_ratio_differs_from_unweighted_trace_ratios(self):
        baseline = [[100, 200], [400, 600]]
        candidate = [[50, 150], [390, 550]]
        resamples = [[[0, 0], [1, 1], [0, 1]], [[0, 0], [1, 1], [0, 1]]]
        result = weighted_ratio(baseline, candidate, [.25, .75], resamples)
        self.assertEqual(result["baseline_mean_charged_rows"], 412.5)
        self.assertEqual(result["weighted_rows_saved"], 35.0)
        self.assertAlmostEqual(result["savings_pct"], 100 * 35 / 412.5)
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (4, 0, 0))
        low, high = result["paired_percentile_95_pct"]
        self.assertLess(low, result["savings_pct"])
        self.assertGreater(high, result["savings_pct"])

    def test_zero_reference_mean_is_rejected(self):
        with self.assertRaises(ValueError):
            weighted_ratio([[0, 0]], [[0, 0]], [1.], [[[0, 1]]])
