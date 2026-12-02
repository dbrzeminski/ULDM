import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nbody_uldm.plotting import available_panels, panel_info, plot_csv, plot_parameter_space

try:
    import matplotlib
except ImportError:
    matplotlib = None


class CatalogTests(unittest.TestCase):
    def test_paper_curves_belong_to_their_coupling(self):
        for order, coupling in available_panels():
            panel = panel_info(order, coupling)
            self.assertTrue(set(panel["paper_curves"]) <= set(panel["curves"]))
        photon = panel_info("quadratic", "photon")["paper_curves"]
        self.assertEqual(set(photon), {"bbn", "sn1987a", "recast", "forecast", "low_mass"})
        quark = panel_info("quadratic", "average_light_quark_mass")["paper_curves"]
        self.assertNotIn("bbn", quark)
        self.assertNotIn("sn1987a", quark)


@unittest.skipUnless(matplotlib, "requires the plotting extra")
class PlotTests(unittest.TestCase):
    def setUp(self):
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, "all")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_new_panel_and_csv_discovered_without_code_changes(self):
        folder = self.root / "linear" / "photon"
        folder.mkdir(parents=True)
        (folder / "panel.json").write_text(json.dumps({
            "ylabel": "Linear photon coupling magnitude", "xlim": [1, 3], "ylim": [1, 4],
            "paper_curves": ["first"], "curves": {
                "first": {"label": "First result"}, "later": {"label": "Later comparison"}
            },
        }))
        for name in ("first", "later"):
            (folder / (name + ".csv")).write_text("mass_eV,d\n1,2\n2,3\n")
        with patch("nbody_uldm.plotting._DATA", self.root):
            self.assertEqual(available_panels(), [("linear", "photon")])
            _, ax = plot_parameter_space("linear", "photon")
            self.assertEqual([line.get_label() for line in ax.lines],
                             ["First result", "Later comparison"])
            _, ax = plot_parameter_space("linear", "photon", curves="paper")
            self.assertEqual(len(ax.lines), 1)
            with self.assertRaisesRegex(ValueError, "Unknown quadratic panel"):
                plot_parameter_space("quadratic", "photon")

    def test_segments_and_one_sided_gaps(self):
        _, ax = plot_parameter_space("quadratic", "universal", curves=[])
        path = self.root / "interval.csv"
        path.write_text("mass_eV,lower,upper,segment\n"
                        "1,2,7,a\n2,,8,a\n3,3,9,a\n4,5,11,b\n5,6,12,b\n")
        plot_csv(ax, path, label="Test", fill="between")
        self.assertEqual(len(ax.lines), 4)
        self.assertEqual(len(ax.collections[0].get_paths()), 2)
        self.assertEqual(list(ax.lines[1].get_ydata()), [7, 8, 9])
        self.assertEqual(list(ax.lines[2].get_xdata()), [4, 5])
        self.assertEqual(ax.get_legend_handles_labels()[1], ["Test"])

    def test_threshold_extent_and_input_validation(self):
        _, ax = plot_parameter_space("quadratic", "photon", curves=[])
        path = self.root / "new.csv"
        path.write_text("d\n2e25\n")
        line = plot_csv(ax, path, label="Estimate", mass_range_eV=(1e-12, 1e-9), fill="above")
        self.assertEqual(list(line.get_xdata()), [1e-12, 1e-9])
        self.assertEqual(ax.collections[0].get_paths()[0].vertices[:, 1].max(), ax.get_ylim()[1])
        for rows, message in [
            ("mass_eV,d\n1,0\n", "positive"),
            ("mass_eV,d\n2,1\n1,2\n", "increasing"),
            ("mass_eV,lower,upper\n1,3,2\n", "lower exceeds upper"),
        ]:
            with self.subTest(rows=rows):
                path.write_text(rows)
                with self.assertRaisesRegex(ValueError, message):
                    plot_csv(ax, path, label="Invalid")
