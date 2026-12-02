"""Selection and convention regressions for measured, simulated and validity-limited curves."""
import unittest

import numpy as np

from nbody_uldm.plotting import available_constraints, constraint_data, convert_ordinate, plot_constraints, projection_index


class ThirdCatalogPass(unittest.TestCase):
    def test_matter_and_mock_classification(self):
        data = available_constraints(dataset="nanograv")
        forecasts = projection_index()
        self.assertEqual(len(data), 15)
        self.assertEqual(sum(row["default"] for row in data.values()), 5)
        for key, row in data.items():
            self.assertNotIn(key, forecasts)
            self.assertEqual(row["kind"] == "applicability", row["matter_response"] == "matter_affected")
            self.assertIn(key.replace("12p5", "mock30"), forecasts)
        self.assertFalse(set(available_constraints(dataset="pta_mock_30yr_10534322")) & set(data))

    def test_shared_inputs(self):
        clock = available_constraints(dataset="kennedy_2020_atom_cavity")
        self.assertTrue({"banerjee_hsi_electron", "banerjee_clock_photon", "delaunay_hsi_screened"} <= set(clock))
        torsion = available_constraints(dataset="eot_wash_schlamminger_2008")
        self.assertIn("hees_be_ti_electron_positive", torsion)
        self.assertIn("matsumoto_eot_wash_2008_2012", torsion)
        mission = available_constraints(dataset="microscope_mission")
        self.assertIn("hees_microscope_2017_photon_positive", mission)
        self.assertIn("gan19_photon_forward", mission)

    def test_new_scales_and_reversed_side(self):
        for key, native, target in [
            ("day_electron_sn1987a", "day_electron_scale_gev", "abs_d_electron_mass"),
            ("sibiryakov20_helium", "inverse_universal_scale_gev_inv", "abs_d_universal"),
            ("delaunay_hsi_screened", "delaunay_electron", "abs_d_electron_mass")]:
            x,(raw,) = constraint_data(key,ordinate="native")["segments"][0]
            y = convert_ordinate(x,raw,source=native,target=target)
            np.testing.assert_allclose(convert_ordinate(x,y,source=target,target=native),raw,atol=0)
        key = "day_electron_sn1987a"
        d = constraint_data(key,coupling="electron_mass")
        self.assertEqual((d["fill"],d["excluded_side"]),("none","above"))
        self.assertEqual(constraint_data(key,ordinate="native")["excluded_side"],"below")
        self.assertAlmostEqual(d["segments"][0][1][0][0]/1.65804e32,1,places=5)
        with self.assertRaisesRegex(ValueError,"no mapping"):
            constraint_data(key,coupling="gluon")

    def test_native_signed_branches(self):
        key = "hees_rb_cs_photon_negative"
        with self.assertRaisesRegex(ValueError,"no mapping"):
            constraint_data(key,coupling="photon")
        with self.assertRaisesRegex(ValueError,"one sign branch"):
            plot_constraints(ordinate="native",include=[key,key.replace("negative","positive")])

    def test_preserved_alternatives(self):
        catalog = available_constraints()
        for k in ("photon","electron_mass","gluon","quark_mass_difference","universal"):
            self.assertFalse(catalog["paper_"+k+"_bbn"]["default"])
        self.assertFalse(catalog["paper_electron_mass_sn1987a"]["default"])
        self.assertTrue(catalog["day_electron_sn1987a"]["default"])
        for key,row in catalog.items():
            if key.startswith(("gan_pta_", "sibiryakov20_", "delaunay_", "hees_")):
                self.assertFalse(row["kind"] == "projection" and row["default"])
