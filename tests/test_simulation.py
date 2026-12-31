import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import simulation as sim
from charging_data import EXAMPLE, read_inputs


DAY = sim.SECS_PER_DAY


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_inputs(EXAMPLE)

    def setUp(self):
        self.model = sim.Simulation("base", "no_solar", 1, 42, self.data)

    def test_event_at_cutoff_is_excluded(self):
        seen = []
        for time in (DAY - 1, DAY, DAY + 1):
            self.model.schedule_event(time, seen.append, time)
        with patch.object(sim, "gen_next_arrival", return_value=DAY + 2):
            self.model.advance()
        self.assertEqual(seen, [DAY - 1])
        self.assertEqual(self.model.now, DAY)

    def test_three_distinct_parking_attempts(self):
        attempts = []
        def choose(exclude):
            attempts.append(set(exclude))
            return len(attempts)
        self.model.select_parking = choose
        for pid in (1, 2):
            park = self.model.parking_places[pid]
            park.occupied = park.capacity
        self.assertEqual(self.model.aggregator.available_parking().pid, 3)
        self.assertEqual(attempts, [set(), {1}, {1, 2}])

    def test_tariff_change_at_end_of_overnight_charge(self):
        strategy = sim.Simulation("price", "no_solar", 2, 42, self.data).aggregator
        h = sim.SECS_PER_HOUR
        start = strategy.get_best_start_time(18*h, 43.2*h, 18*h)
        self.assertEqual(start, 22*h)
        self.assertAlmostEqual(strategy.cost_eur(start, 18*h), 18.72)

    def test_final_overload_interval_included(self):
        network = self.model.net

        def switch_on():
            network.update_cable_stats(self.model.now)
            network.add_load(1, sim.CABLE_CAPACITY[1] * 1.05)

        self.model.schedule_event(0.75 * DAY, switch_on)
        with patch.object(sim, "gen_next_arrival", return_value=DAY + 1):
            self.model.advance()
        cables, _ = self.model.results()
        branch = cables.set_index("cable").loc[1]
        self.assertAlmostEqual(branch["overload(%)"], 25)
        self.assertEqual(branch["blackout(%)"], 0)

    def test_peak_uses_absolute_load_over_positive_intervals(self):
        network = self.model.net
        network.add_load(1, -60)
        network.update_cable_stats(5)
        network.add_load(1, 160)
        network.update_cable_stats(5)  # Zero-duration spike at the same timestamp.
        network.add_load(1, -90)
        network.update_cable_stats(10)
        cables, _ = self.model.results()
        self.assertEqual(cables.set_index("cable").at[1, "max_load(kW)"], 60)

    def test_no_arrivals_yields_zero_counts_and_rates(self):
        with patch.object(sim, "gen_next_arrival", return_value=DAY + 1):
            self.model.advance()
        _, vehicles = self.model.results()
        self.assertTrue((vehicles == 0).all().all())

    def test_same_seed_reproduces_both_tables(self):
        with patch.object(sim, "TOTAL_ARR_PER_DAY", 30):
            first = sim.Simulation("preempt", "p6p7_s", 1, 42, self.data)
            second = sim.Simulation("preempt", "p6p7_s", 1, 42, self.data)
            first.advance()
            second.advance()
        self.assertGreater(first.stats["arrivals"], 0)
        for left, right in zip(first.results(), second.results()):
            pd.testing.assert_frame_equal(left, right, check_exact=True)

    def test_cli_writes_both_statistics_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            with patch.dict(os.environ, {"CHARGING_INPUT_DIR": str(EXAMPLE)}), \
                    patch.object(sim, "TOTAL_ARR_PER_DAY", 30), redirect_stdout(io.StringIO()):
                sim.main(["--strategy", "base", "--scenario", "no_solar",
                          "--runs", "2", "--horizon", "1", "--seed", "42",
                          "--output-dir", str(output)])
            cables = pd.read_csv(output / "cables_base_no_solar.csv", header=[0, 1], index_col=0)
            vehicles = pd.read_csv(output / "vehicles_base_no_solar.csv", index_col=0)
            self.assertEqual(set(cables.index), set(sim.CABLE_CAPACITY))
            self.assertIn(("max_load(kW)", "mean"), cables.columns)
            self.assertEqual(list(vehicles.index), ["mean", "std"])
            mean = vehicles.loc["mean"]
            self.assertGreater(mean["arrivals"], 0)
            self.assertEqual(mean["arrivals"], mean["served"] + mean["non_served"])


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = shutil.copytree(EXAMPLE, Path(tmp.name) / "input")

    def test_missing_arrival_hour(self):
        file = self.folder / "arrival_hours.csv"
        table = pd.read_csv(file, sep=";", decimal=",")
        table.iloc[:-1].to_csv(file, sep=";", decimal=",", index=False)
        with self.assertRaisesRegex(ValueError, "arrival_hours.csv"):
            read_inputs(self.folder)

    def test_zero_weight_distribution(self):
        file = self.folder / "charging_volume.csv"
        table = pd.read_csv(file, sep=";", decimal=",")
        table["Share of charging transactions"] = 0
        table.to_csv(file, sep=";", decimal=",", index=False)
        with self.assertRaisesRegex(ValueError, "positive sum"):
            read_inputs(self.folder)

    def test_incomplete_solar_profile(self):
        (self.folder / "solar.csv").write_text("winterAVG;zomerAVG\n0;0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "one row per hour"):
            read_inputs(self.folder)

    def test_solar_excel_matches_csv(self):
        expected = read_inputs(self.folder)
        file = self.folder / "solar.csv"
        table = pd.read_csv(file, sep=";", decimal=",")
        table.to_excel(self.folder / "solar.xlsx", sheet_name="zon", index=False, engine="openpyxl")
        file.unlink()
        actual = read_inputs(self.folder)
        np.testing.assert_allclose(actual.winter, expected.winter)
        np.testing.assert_allclose(actual.summer, expected.summer)


if __name__ == "__main__":
    unittest.main()
