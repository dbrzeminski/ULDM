"""Published catalog selection, unit conversions and native-figure geometry."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nbody_uldm.plotting import (
    available_constraints, available_panels, constraint_data, convert_ordinate,
    plot_constraints,
)
from nbody_uldm.plotting import _constraints


class ConstraintDataTests(unittest.TestCase):
    def test_all_resources_and_mappings(self):
        for key, info in available_constraints().items():
            with self.subTest(key=key):
                native = constraint_data(key, ordinate="native")
                self.assertTrue(native["segments"])
                self.assertEqual(native["ordinate"], info["ordinate"])
                for coupling in info["mappings"]:
                    mapped = constraint_data(key, coupling=coupling)
                    self.assertEqual(mapped["ordinate"], "d_" + coupling)
                    self.assertEqual(len(mapped["segments"]), len(native["segments"]))

    def test_selection_and_missing_mapping(self):
        photon = available_constraints("photon")
        self.assertIn("photon_hb", photon)
        self.assertFalse(photon["paper_photon_sn1987a"]["default"])
        self.assertNotIn("fu_suep_with_housing", photon)
        for _, coupling in available_panels("quadratic"):
            self.assertTrue(available_constraints(coupling))
        with self.assertRaisesRegex(ValueError, "fu_suep_with_housing.*no mapping.*photon"):
            constraint_data("fu_suep_with_housing", coupling="photon")

    def test_contact_and_photon_conversions(self):
        masses = np.array([0.005, 1.0])
        ds = convert_ordinate(masses, [1e-52, np.nan], source="sigma_n_cm2", target="abs_d_n")
        self.assertAlmostEqual(ds[0] / 2.27e25, 1, delta=0.004)
        self.assertTrue(np.isnan(ds[1]))
        cross = convert_ordinate(masses, ds, source="abs_d_n", target="sigma_n_cm2")
        np.testing.assert_allclose(cross, [1e-52, np.nan], atol=0)
        inv = convert_ordinate(1, 50, source="nucleon_lambda_GeV", target="inverse_lambda_n_gev_inv")
        self.assertEqual(inv, 0.02)
        with self.assertRaisesRegex(ValueError, "No same-operator conversion"):
            convert_ordinate(1, 50, source="sigma_n_cm2", target="abs_d_photon")
        native = constraint_data("photon_sn1987a", ordinate="native")
        mapped = constraint_data("photon_sn1987a", coupling="photon")
        self.assertEqual(native["excluded_side"], "below")
        self.assertEqual(mapped["excluded_side"], "above")
        self.assertEqual(mapped["fill"], "none")
        np.testing.assert_allclose(mapped["segments"][0][1][0], 3.661e30, rtol=0.001)

    def test_decreasing_mapping_reverses_band_and_shading(self):
        entry = dict(id="test", ordinate="photon_lambda_GeV", resource="values.csv",
                     mappings={"photon": "photon_scale"}, value_column="value", fill="between")
        with tempfile.TemporaryDirectory() as temp, patch.object(_constraints, "_DATA", Path(temp)):
            path = Path(temp, "values.csv")
            path.write_text("mass_eV,lower,upper\n0.01,100,1000\n1,,2000\n")
            data = _constraints._values(entry, "photon", "dilatonic")
            low, high = data["segments"][0][1]
            self.assertAlmostEqual(high[0] / low[0], 100)
            self.assertTrue(np.isfinite(low[1]) and np.isnan(high[1]))
            self.assertEqual(data["fill"], "between")
            path.write_text("mass_eV,value\n0.01,100\n1,100\n")
            entry["fill"] = "below"
            self.assertEqual(_constraints._values(entry, "photon", "dilatonic")["fill"], "above")


try:
    import matplotlib
except ImportError:
    matplotlib = None


@unittest.skipUnless(matplotlib, "requires plotting extra")
class ConstraintPlotTests(unittest.TestCase):
    def setUp(self):
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, "all")

    def test_default_and_all_panels(self):
        for _, coupling in available_panels("quadratic"):
            args = {} if coupling == "universal" else {"coupling": coupling}
            fig, ax = plot_constraints(**args)
            fig.canvas.draw()
            self.assertEqual(ax.get_xlim()[1], 1)
            labels = ax.get_legend_handles_labels()[1]
            self.assertFalse(any("projection" in s.lower() or "forecast" in s.lower() for s in labels))
            if coupling == "universal":
                self.assertTrue(any("BBN" in s for s in labels))
                self.assertTrue(any("with housing" in s for s in labels))
                self.assertFalse(any("without housing" in s for s in labels))
            if coupling == "photon":
                self.assertEqual(sum("SN1987A" in s for s in labels), 1)

    def test_native_selection(self):
        _, ax = plot_constraints(ordinate="native", include=["fu_suref_with_housing",
                                                             "matsumoto_sn_cooling"])
        self.assertIn("cm", ax.get_ylabel())
        with self.assertRaisesRegex(ValueError, "common native ordinate"):
            plot_constraints(ordinate="native", include=["matsumoto_sn_cooling", "photon_hb"])
        with self.assertRaisesRegex(ValueError, "Unknown constraint"):
            plot_constraints(include=["wrong"])
