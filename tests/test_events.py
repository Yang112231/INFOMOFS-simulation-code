import unittest

import simulation as charging
from charging_data import EXAMPLE, read_inputs


MINUTE = 60
POWER = charging.KW_PER_STATION


class ChargingEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_inputs(EXAMPLE)

    def setUp(self):
        self.sim = charging.Simulation("preempt", "no_solar", 1, rng_seed=42, inputs=self.data)
        self.sim.select_parking = lambda exclude=None: 1
        self.car = self.arrive()
        self.check_state(1, True, POWER)

    def arrive(self, stay_hours=2):
        # A one-hour charge, independent of the sampled input distributions.
        car = charging.Vehicle(self.sim, arrival_time=self.sim.now)
        car.kwh = POWER
        car.conn_hours = stay_hours
        car.charge_secs = charging.SECS_PER_HOUR
        car.stay_secs = stay_hours * charging.SECS_PER_HOUR
        car.desired_depart_time = car.arrival_time + car.stay_secs
        car.lfs_time = car.desired_depart_time - car.charge_secs
        self.sim.aggregator.on_vehicle_arrival(car)
        return car

    def test_rounding_at_deadline_does_not_count_as_delay(self):
        self.sim.now = self.car.desired_depart_time + 1e-10
        self.sim.handle_charging_end(self.car, 1, self.car.cycle_id)
        self.assertEqual(self.sim.stats["delayed"], 0)
        self.assertEqual(self.sim.parking_places[1].occupied, 0)

    def test_charging_can_reduce_excess_solar_export(self):
        self.sim = charging.Simulation("preempt", "p1p2p6p7_s", 1, rng_seed=42, inputs=self.data)
        self.sim.select_parking = lambda exclude=None: 1
        car = self.arrive()
        self.sim.net.solar_kw = lambda pid, now: 145 if pid in (1, 2) else 0
        self.sim.handle_solar_update()
        self.assertTrue(car.evt_active)
        self.assertEqual(self.sim.net.load_by_cable[1], -284)
        self.assertTrue(self.sim.net.can_add(1, POWER))
        self.assertFalse(self.sim.net.can_add(1, -POWER))

    def check_state(self, cycle, active, kw):
        self.assertEqual(self.car.cycle_id, cycle)
        self.assertEqual(self.car.evt_active, active)
        self.assertEqual(self.car.parking.active.count(self.car), int(active))
        for cable in charging.PARKING_PATHS[1]:
            self.assertEqual(self.sim.net.load_by_cable[cable], kw)

    def pause(self, minute):
        self.sim.now = minute * MINUTE
        self.sim.aggregator.handle_solar_drop({1: POWER})
        self.assertIn(self.car, self.sim.aggregator.wait_q)

    def resume(self, minute):
        self.sim.now = minute * MINUTE
        self.sim.aggregator.try_start_waiting()
        self.assertNotIn(self.car, self.sim.aggregator.wait_q)

    def run_next(self, minute):
        event = self.sim.fel.next()
        self.assertIsNotNone(event)
        self.assertEqual(event.time, minute * MINUTE)
        self.sim.now = event.time
        event.handler()
        return event

    def test_normal_completion(self):
        self.run_next(60)
        self.check_state(1, False, 0)
        self.assertEqual(self.car.charging_end, 60 * MINUTE)
        self.assertEqual(self.car.parking.occupied, 1)
        self.run_next(120)
        self.assertEqual(self.car.parking.occupied, 0)

    def test_old_event_during_pause(self):
        self.pause(15)
        self.check_state(1, False, 0)
        self.assertEqual(self.car.charge_secs, 45 * MINUTE)
        self.run_next(60)
        self.check_state(1, False, 0)
        self.assertIsNone(self.car.charging_end)
        self.assertIn(self.car, self.sim.aggregator.wait_q)

    def test_old_event_after_resume(self):
        self.pause(15)
        self.resume(20)
        self.check_state(2, True, POWER)
        self.run_next(60)
        self.check_state(2, True, POWER)
        self.assertIsNone(self.car.charging_end)
        self.run_next(65)
        self.check_state(2, False, 0)
        self.assertEqual(self.car.charging_end, 65 * MINUTE)

    def test_duplicate_completion(self):
        event = self.run_next(60)
        event.handler()
        self.check_state(1, False, 0)
        self.run_next(120)
        self.assertEqual(self.car.parking.occupied, 0)
        self.assertIsNone(self.sim.fel.next())

    def test_two_interruptions_leave_two_obsolete_events(self):
        self.pause(15)
        self.resume(20)
        self.pause(30)
        self.assertEqual(self.car.charge_secs, 35 * MINUTE)
        self.resume(40)
        for minute in (60, 65):
            self.run_next(minute)
            self.check_state(3, True, POWER)
            self.assertIsNone(self.car.charging_end)
        self.run_next(75)
        self.check_state(3, False, 0)
        self.assertEqual(self.car.charging_end, 75 * MINUTE)

    def test_only_earliest_deadline_starts_when_one_slot_opens(self):
        # Other demand leaves exactly one charger available, already in use.
        capacity = charging.CABLE_CAPACITY[1]
        self.sim.net.add_load(1, capacity - POWER)
        flexible = self.arrive(stay_hours=4)
        urgent = self.arrive(stay_hours=2)
        self.assertEqual(list(self.sim.aggregator.wait_q), [flexible, urgent])
        self.run_next(60)
        self.assertEqual(self.car.parking.active, [urgent])
        self.assertEqual(list(self.sim.aggregator.wait_q), [flexible])
        self.assertEqual(self.sim.net.load_by_cable[1], capacity)


if __name__ == "__main__":
    unittest.main()
