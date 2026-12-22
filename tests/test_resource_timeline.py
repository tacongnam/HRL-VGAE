import unittest

import networkx as nx

from config import Config
from env import NFVEnvironment


class ResourceTimelineTests(unittest.TestCase):
    def setUp(self):
        self.times = [0.0]
        self.values = [10.0]

    def reserve(self, start, end, amount):
        current = NFVEnvironment._res_query(self.times, self.values, start)
        NFVEnvironment._res_set(
            self.times, self.values, start, end, current - amount
        )

    def test_existing_reservation_rejects_overlapping_oversubscription(self):
        self.reserve(1.0, 5.0, 6.0)

        with self.assertRaisesRegex(ValueError, "overcommit"):
            self.reserve(3.0, 7.0, 5.0)

        self.assertEqual(NFVEnvironment._res_query(self.times, self.values, 3.0), 4.0)

    def test_non_overlapping_and_adjacent_reservations_release_at_end(self):
        self.reserve(1.0, 3.0, 6.0)
        self.reserve(3.0, 6.0, 6.0)

        self.assertEqual(NFVEnvironment._res_query(self.times, self.values, 2.0), 4.0)
        self.assertEqual(NFVEnvironment._res_query(self.times, self.values, 3.0), 4.0)
        self.assertEqual(NFVEnvironment._res_query(self.times, self.values, 6.0), 10.0)

    def test_partial_overlap_uses_capacity_at_every_boundary(self):
        self.reserve(1.0, 5.0, 4.0)
        self.reserve(3.0, 7.0, 6.0)

        with self.assertRaisesRegex(ValueError, "overcommit"):
            self.reserve(4.0, 6.0, 1.0)

    def test_multiple_simultaneous_reservations_accumulate(self):
        self.reserve(1.0, 5.0, 2.0)
        self.reserve(2.0, 4.0, 3.0)
        self.reserve(2.0, 4.0, 5.0)

        with self.assertRaisesRegex(ValueError, "overcommit"):
            self.reserve(2.0, 4.0, 1.0)

    def test_allocation_after_release_can_use_full_capacity(self):
        self.reserve(2.0, 4.0, 6.0)
        self.reserve(4.0, 7.0, 10.0)

        self.assertEqual(NFVEnvironment._res_query(self.times, self.values, 4.0), 0.0)
        self.assertEqual(NFVEnvironment._res_query(self.times, self.values, 7.0), 10.0)

    def test_reservation_spanning_timeline_boundaries_checks_each_segment(self):
        self.reserve(2.0, 4.0, 2.0)
        self.reserve(4.0, 6.0, 4.0)
        self.reserve(6.0, 8.0, 3.0)

        with self.assertRaisesRegex(ValueError, "overcommit"):
            self.reserve(1.0, 9.0, 7.0)

        self.reserve(1.0, 9.0, 6.0)
        self.assertEqual(
            NFVEnvironment._res_interval_min(self.times, self.values, 1.0, 9.0),
            0.0,
        )

    def test_allocate_checks_each_resource_across_its_reservation_interval(self):
        for resource, kwarg in (
            ("cpu", "cpu_req"),
            ("ram", "ram_req"),
            ("hdd", "hdd_req"),
            ("bw", "bw"),
        ):
            with self.subTest(resource=resource):
                graph = nx.Graph()
                for node in range(2):
                    graph.add_node(
                        node,
                        cpu_total=10.0,
                        ram_total=10.0,
                        hdd_total=10.0,
                        is_function_node=True,
                        proc_delay=0.0,
                        cost_cpu=1.0,
                        cost_ram=1.0,
                        cost_stor=1.0,
                    )
                graph.add_edge(0, 1, bw_total=10.0, delay=1.0)
                env = NFVEnvironment(Config())
                env.reset(graph, [])
                first = {kwarg: 6.0}
                second = {kwarg: 5.0}
                env.allocate(
                    1,
                    [0, 1],
                    first.get("cpu_req", 0.0),
                    first.get("bw", 0.0),
                    ram_req=first.get("ram_req", 0.0),
                    hdd_req=first.get("hdd_req", 0.0),
                    t_start=0.0,
                    t_end=4.0,
                )

                with self.assertRaisesRegex(ValueError, "overcommit"):
                    env.allocate(
                        1,
                        [0, 1],
                        second.get("cpu_req", 0.0),
                        second.get("bw", 0.0),
                        ram_req=second.get("ram_req", 0.0),
                        hdd_req=second.get("hdd_req", 0.0),
                        t_start=0.5,
                        t_end=4.0,
                    )


if __name__ == "__main__":
    unittest.main()
