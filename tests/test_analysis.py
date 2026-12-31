import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats

import output_analysis as analysis


class AnalysisTests(unittest.TestCase):
    def test_paired_uses_within_seed_differences(self):
        # Differences [1, 2, 3] have sample standard deviation 1.
        bounds, margin = analysis.paired([11, 42, 23], [10, 40, 20])
        expected = stats.t.ppf(0.975, 2) / np.sqrt(3)
        self.assertAlmostEqual(margin, expected)
        np.testing.assert_allclose(bounds, [2 - expected, 2 + expected])

    def test_welch_unequal_sample_sizes(self):
        # Sample variances 4 and 5/3 yield SE^2 = 7/4 and df = 1323/409.
        bounds, margin = analysis.welch([1, 3, 5], [1, 2, 3, 4])
        expected = stats.t.ppf(0.975, 1323 / 409) * np.sqrt(7 / 4)
        self.assertAlmostEqual(margin, expected)
        np.testing.assert_allclose(bounds, [0.5 - expected, 0.5 + expected])

    def test_constant_samples_are_finite(self):
        for estimator in (analysis.paired, analysis.welch):
            self.assertEqual(estimator([1, 1], [3, 3]), ((-2, -2), 0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            analysis.paired([1, 2], [1, 2, 3])
        for estimator in (analysis.paired, analysis.welch):
            for bad in ([1], [np.nan, 2]):
                with self.assertRaises(ValueError):
                    estimator(bad, [1, 2])

    @patch("output_analysis.run_case")
    def test_paired_and_independent_seed_blocks(self, case):
        case.side_effect = lambda strategy, metric, scenario, runs, horizon, seed: (
            np.arange(runs) + analysis.SCENARIOS.index(scenario)
        )
        result = analysis.run_experiment("preempt", "delayed(%)", 3, 1, 42)
        self.assertEqual([call.args[-1] for call in case.call_args_list],
                         [42] * 5 + [45, 48, 51, 54, 57])
        self.assertEqual(result["method"].tolist(), ["paired"] * 4 + ["welch"] * 4)
        self.assertEqual(result["scenario"].tolist(), list(analysis.SCENARIOS[1:]) * 2)
        np.testing.assert_allclose(result["difference_pp"], [1, 2, 3, 4] * 2)


if __name__ == "__main__":
    unittest.main()
