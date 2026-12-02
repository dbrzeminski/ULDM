from decimal import Decimal, localcontext
from math import pi
import unittest

import numpy as np
from scipy.special import roots_legendre

from nbody_uldm.bmb import (
    average_force_response,
    bmb_quadrature,
    concentric_force_response,
    four_layer_force_response,
)


class ForceAveragingTests(unittest.TestCase):
    def test_weights_against_direct_shifted_gaussian(self):
        sigma = 0.6
        grid = bmb_quadrature(nk=64, sigma_ratio=sigma, y_max=6)
        mu, weights = roots_legendre(48)
        y = grid.y[:, None]
        density = np.exp(-(y*y + 1 - 2*y*mu)/(2*sigma*sigma)) / (2*pi*sigma*sigma)**1.5
        probability = 2*pi * grid.radial_weights * grid.y**2
        np.testing.assert_allclose(grid.weights[0], probability * (density @ weights), rtol=4e-13)
        np.testing.assert_allclose(grid.weights[1], probability * (density @ (weights*mu)), rtol=4e-13)
        self.assertAlmostEqual(np.sum(grid.weights[0]), 1., places=12)
        self.assertAlmostEqual(np.dot(grid.weights[1], grid.y), 1., places=12)

    def test_signed_force_narrow_limit_and_cancellation(self):
        grid = bmb_quadrature(nk=512, sigma_ratio=0.02)
        k0 = 0.2
        visited = []

        def response(k):
            visited.append(k)
            return {"force": -3, "transparent": 0}

        averaged = average_force_response(response, k0=k0, quadrature=grid, pressure=2)
        np.testing.assert_array_equal(visited, grid.wave_numbers(k0))
        self.assertAlmostEqual(float(averaged["force"]), -6., delta=0.006)
        self.assertEqual(averaged["transparent"], 0)

        row = {"inner": "1.0000000000000000000000000000000000000001", "outer": 1, "difference": "1e-40"}
        values = average_force_response((row for _ in grid.y), k0=k0, quadrature=grid, precision_digits=60)
        with localcontext() as ctx:
            ctx.prec = 60
            self.assertLess(abs((values["inner"] - values["outer"]) - values["difference"]), Decimal("1e-57"))

    def test_response_validation(self):
        grid = bmb_quadrature(nk=4)
        with self.assertRaises(ValueError):
            average_force_response([{"force": 1}], k0=1, quadrature=grid)
        with self.assertRaises(ValueError):
            average_force_response([{"force": 1}, {"other": 2}], k0=1, quadrature=grid)
        with self.assertRaises(ValueError):
            average_force_response(lambda k: {"force": float("inf")}, k0=1, quadrature=grid)
        with self.assertRaises(ValueError):
            average_force_response(lambda k: {"force": 1}, k0=1, quadrature=bmb_quadrature(L_max=0))

    def test_core_shell_units_and_born_factor(self):
        node = {
            "geometry": {"coupling": 2.},
            "forces": {"core": [0, 0, 4], "shell": [0, 0, -1], "total": [0, 0, 3]},
            "born": {"body_coefficients": [[0, 0, 1.], [0, 0, -0.25]]},
        }
        result = concentric_force_response(node, k_m_inv=2, masses_kg={"core": 2, "shell": 4})
        self.assertEqual(result["force_total"], Decimal("0.75"))
        self.assertEqual(result["force_shell"], Decimal("-0.25"))
        self.assertEqual(result["Q"], Decimal("0.5625"))
        self.assertEqual(result["Q_born"], result["Q"])
        self.assertNotIn("Q", concentric_force_response(node, k_m_inv=2))

    def test_four_layer_prefers_decimal_operands(self):
        operand = "1.0000000000000000000000000000000000000001"
        node = {
            "input": {"k": 2, "coupling": 2, "layers": [{"mass_kg": 2} for i in range(4)]},
            "material_forces": [[0, 0, 8] for i in range(4)],
            "contour_forces": [[0, 0, 0] for i in range(8)],
            "transport_force": 32, "Q": 0, "Q_decimal": "1e-40", "Q_contour": 0,
            "accelerations_over_k2_decimal": [operand, "1"],
            "contour_accelerations_over_k2_decimal": ["-1", "0"],
            "born": {"formfactor_B": [8, 8, 8, 8], "Q_born": 0.0},
        }
        result = four_layer_force_response(node)
        self.assertEqual(result["acceleration_1"], Decimal(operand))
        self.assertEqual(result["contour_acceleration_1"], -1)
        self.assertEqual(result["Q"], Decimal("1e-40"))
        self.assertEqual(result["born_force_1"], 8)
        self.assertEqual(result["born_acceleration_1"], 4)
