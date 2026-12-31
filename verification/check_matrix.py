"""Run a one-day replay of every policy/scenario combination on the selected inputs."""

import itertools
import unittest

import numpy as np
from pandas.testing import assert_frame_equal

from charging_data import input_folder, read_inputs
from simulation import CABLE_CAPACITY, SCENARIOS, SECS_PER_DAY, STRATEGIES, Simulation


class ReplayMatrix(unittest.TestCase):
    def test_all_combinations(self):
        data = read_inputs(input_folder())
        for strategy, scenario in itertools.product(STRATEGIES, SCENARIOS):
            with self.subTest(strategy=strategy, scenario=scenario):
                def run_once():
                    model = Simulation(strategy, scenario, horizon_days=1, rng_seed=42, inputs=data)
                    model.advance()
                    self.assertEqual(model.now, SECS_PER_DAY)
                    self.assertEqual(model.net.last_update_time, SECS_PER_DAY)
                    cables, vehicles = model.results()
                    self.assertEqual(set(cables.cable), set(CABLE_CAPACITY))
                    self.assertEqual(len(vehicles), 1)
                    self.assertTrue(np.isfinite(cables.values).all())
                    self.assertTrue(np.isfinite(vehicles.values).all())
                    usage = cables["overload(%)"] + cables["blackout(%)"]
                    self.assertTrue(usage.between(0, 100 + 1e-8).all())
                    row = vehicles.iloc[0]
                    self.assertEqual(row.arrivals, model.arrivals_per_day.sum())
                    self.assertEqual(row.arrivals, row.served + row.non_served)
                    self.assertTrue(0 <= row.delayed <= row.served)
                    return cables, vehicles

                first, second = run_once(), run_once()
                for left, right in zip(first, second):
                    assert_frame_equal(left, right, check_exact=True)
                print(f"PASS  {strategy:8} {scenario}", flush=True)


if __name__ == "__main__":
    unittest.main()
