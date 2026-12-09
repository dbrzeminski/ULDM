import unittest

import numpy as np

from nbody_uldm.mcp_catalog import _sample_native, terrestrial_recasts


class TestMcpCatalog(unittest.TestCase):
    def test_native_interpolation_preserves_points_and_breaks(self):
        segments = [
            (np.array([1, 4, 6, 8]), [np.array([4, 16, np.nan, 64])]),
            (np.array([10]), [np.array([100.0])]),
        ]
        support = [[1.0, 4.0], [8.0, 8.0], [10.0, 10.0]]
        for mass, sigma, status in [
            (0.5, None, "outside_support"),
            (1, 4.0, "available"),
            (4, 16.0, "available"),
            (5, None, "gap"),
            (6, None, "gap"),
            (8, 64.0, "available"),
            (9, None, "gap"),
            (10, 100.0, "available"),
            (11, None, "outside_support"),
        ]:
            with self.subTest(mass=mass):
                self.assertEqual(_sample_native(segments, mass), (sigma, status, support))
        sigma, status, _ = _sample_native(segments, 2)
        self.assertEqual(status, "available")
        self.assertAlmostEqual(sigma, 8.0)

    def test_unavailable_recasts_keep_status_and_provenance(self):
        result = terrestrial_recasts(0.01)
        self.assertEqual(result["below_cooling_ids"], ["matsumoto_roll_1964"])
        rows = {row["catalog_id"]: row for row in result["rows"]}
        for curve in ("matsumoto_braginskii_1972", "matsumoto_eot_wash_1994",
                      "matsumoto_eot_wash_2008_2012"):
            with self.subTest(curve=curve):
                row = rows[curve]
                self.assertEqual(row["availability"], "outside_support")
                self.assertIsNone(row["sigma_n_cm2"])
                self.assertIsNone(row["abs_d_n"])
                self.assertIsNone(row["below_cooling"])
                self.assertEqual(row["earth_response_validity"], "Incident field assumed")
                self.assertEqual(row["review_status"], "Conditional")
                self.assertEqual(row["owner_decision"], "Pending")
                self.assertTrue(row["dataset_ids"])
