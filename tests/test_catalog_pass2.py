"""Regression checks for dataset lineage, selection and source-specific conversions."""
import unittest

import numpy as np
from nbody_uldm.plotting import (
    available_constraints, constraint_data, convert_ordinate, plot_constraints, projection_index,
)


def first_edge(key, **kwargs):
    return constraint_data(key, **kwargs)["segments"][0][1][0]


class CatalogPassTwo(unittest.TestCase):
    def test_shared_observations(self):
        mission = available_constraints(dataset="microscope_final")
        self.assertIn("fu_suref_with_housing", mission)
        self.assertIn("gan19_photon_forward", mission)
        ep = available_constraints(dataset="microscope_final", observable="ep_differential_acceleration")
        self.assertIn("bouley16_photon_ep", ep)
        self.assertNotIn("fu_suref_with_housing", ep)
        self.assertNotEqual(ep["bouley16_photon_ep"]["dataset_ids"], ep["gan19_photon_forward"]["dataset_ids"])
        self.assertEqual(len(available_constraints(dataset="lageos2_lucchesi_peron_1993_2005")), 5)
        self.assertGreaterEqual(len(available_constraints(dataset="stanford_smullin_2005")), 3)

    def test_source_conventions(self):
        key = "sherrill_sr_cs_electron_difference"
        raw = first_edge(key, ordinate="native")
        np.testing.assert_allclose(first_edge(key, coupling="electron_mass"), 2 * raw, atol=0)
        np.testing.assert_allclose(first_edge(key, coupling="gluon"), (2 / 1.07) * raw, atol=0)
        rate = convert_ordinate(1, 1000, source="photon_lambda_GeV", target="physical_annihilation_cm3_s")
        self.assertAlmostEqual(rate / 4.645e-49, 1, delta=0.002)
        key = "kasuya_planck_217"
        mass, (y,) = constraint_data(key, ordinate="native")["segments"][0]
        rate = convert_ordinate(mass, first_edge(key, coupling="photon"), source="abs_d_photon",
                                target="physical_annihilation_cm3_s")
        np.testing.assert_allclose(rate, y / 2, atol=0)
        for key, coupling in [("bouley16_higgs_ep", "gluon"), ("barbosa_halo_iupui", "universal"),
                              ("burrage_lageos_universal_charge", "gluon")]:
            with self.assertRaisesRegex(ValueError, "no mapping"):
                constraint_data(key, coupling=coupling)

    def test_forecast_discovery(self):
        index = projection_index()
        self.assertEqual(index["gan_fig16_background"]["availability"], "reference_only")
        self.assertEqual(index["bouley16_photon_full"]["availability"], "tabulated")
        self.assertNotIn("bouley16_photon_ep", index)
        self.assertEqual(available_constraints()["kasuya_dark_matter_depletion"]["kind"], "applicability")

    def test_views_respect_role_and_window(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("requires plotting extra")
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, "all")
        _, ax = plot_constraints("photon", selection="all_analyses")
        labels = ax.get_legend_handles_labels()[1]
        self.assertTrue(any("forward" in s for s in labels))
        self.assertFalse(any("HST" in s or "projection" in s.lower() or "forecast" in s.lower() for s in labels))
        _, ax = plot_constraints("photon", selection="projections")
        labels = ax.get_legend_handles_labels()[1]
        self.assertGreaterEqual(len(labels), 2)
        self.assertTrue(all("forecast" in s.lower() or "projection" in s.lower() for s in labels))
        _, ax = plot_constraints("photon", include="kasuya_hst_085", xlim=(1, 10))
        self.assertTrue(ax.get_legend_handles_labels()[1])
