import unittest

from pyrecest.backend import __backend_name__
from pyrecest.filters import GlobalNearestNeighbor
from scipy.stats import chi2


class GlobalNearestNeighborGatingTest(unittest.TestCase):
    @unittest.skipUnless(__backend_name__ == "numpy", "Requires NumPy tracking")
    def test_integer_and_float_gates_preserve_fractional_costs_and_exclusions(self):
        for gate in (1, 1.0):
            for measurements, expected in (
                ([0.9, 0.1], 1),
                ([10.0, 0.1], 1),
                ([10.0, 11.0], 2),  # Both gated out, use the dummy assignment.
            ):
                with self.subTest(gate=gate, measurements=measurements):
                    tracker = GlobalNearestNeighbor(
                        [([0.0], [[1.0]])], {"gating_distance_threshold": gate}
                    )
                    assignment = tracker.find_association(
                        [measurements],
                        [[1.0]],
                        [[1.0]],
                        warn_on_no_meas_for_track=False,
                    )
                    self.assertEqual(assignment.tolist(), [expected])

    def test_default_gate_matches_distance_representation(self):
        squared_tracker = GlobalNearestNeighbor(association_param={"square_dist": True})
        unsquared_tracker = GlobalNearestNeighbor(
            association_param={"square_dist": False}
        )

        squared_threshold = chi2.ppf(0.999, 2)
        self.assertAlmostEqual(
            squared_tracker.association_param["gating_distance_threshold"],
            squared_threshold,
        )
        self.assertAlmostEqual(
            unsquared_tracker.association_param["gating_distance_threshold"],
            squared_threshold**0.5,
        )

    def test_explicit_unsquared_gate_is_preserved(self):
        tracker = GlobalNearestNeighbor(
            association_param={
                "square_dist": False,
                "gating_distance_threshold": 7.5,
            }
        )

        self.assertEqual(tracker.association_param["gating_distance_threshold"], 7.5)


if __name__ == "__main__":
    unittest.main()
