"""Checks of spherical radial wind normalization and near-surface cancellation."""

from dataclasses import replace
import unittest

import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre

from nbody_uldm._atmosphere_sphere import radial_modes
from nbody_uldm._vertical_sphere import low_radial, opaque_radial_logbound, pole_shell
from nbody_uldm.atmosphere import EarthAtmosphere, Halo, _angular_measure


class VerticalSphereTests(unittest.TestCase):
    def test_low_k_transparent_and_dirichlet_limits(self):
        heights = np.array([0.1, 1.0])
        earth = EarthAtmosphere(
            radius_m=1,
            scale_height_m=0.01,
            earth_potential_per_d_m2=4e12,
            air_potential_per_d_m2=0,
        )
        np.testing.assert_array_equal(low_radial(earth, 0, heights), [1, 1])
        inverse_radius = 1 / (1 + heights)
        dirichlet = (1 - inverse_radius) ** 3 * (1 + inverse_radius)
        np.testing.assert_allclose(low_radial(earth, 1, heights), dirichlet, rtol=2e-5)

    def test_static_coefficient_where_raw_slopes_cancel(self):
        earth = replace(EarthAtmosphere(), air_potential_per_d_m2=0.0)
        coupling = 1e25
        heights = np.array([1.0, 10.0])
        with mp.workdps(55):
            radius = mp.mpf(earth.radius_m)
            argument = radius * mp.sqrt(earth.earth_potential_per_d_m2 * coupling)
            slopes = [
                (
                    ell
                    + argument
                    * mp.besseli(ell + 1.5, argument)
                    / mp.besseli(ell + 0.5, argument)
                )
                / radius
                for ell in (0, 1)
            ]
            a = radius * slopes[0] / (slopes[0] + 1 / radius)
            b = radius**3 * (radius * slopes[1] - 1) / (radius * slopes[1] + 2)
            expected = []
            for height in heights:
                r = radius + height
                B, Bprime = 1 - a / r, a / r**2
                f, fprime = r - b / r**2, 1 + 2 * b / r**3
                expected.append(float(B * fprime - Bprime * f))
        np.testing.assert_allclose(
            low_radial(earth, coupling, heights), expected, rtol=2e-8
        )

    def test_finite_modes_against_direct_angular_integration(self):
        earth, halo = EarthAtmosphere(), Halo()
        heights = np.array([1.0, 10.0])
        y = 1.04
        k0 = 1.3 / earth.radius_m
        mu, weights = _angular_measure(y, halo, 60)
        polar, error = pole_shell(k0, y, earth, 4e10, heights, mu, weights)
        radial, derivative = radial_modes(k0 * y, earth, 4e10, heights)
        orders = np.arange(len(radial))
        incident = ((2 * orders + 1) * 1j ** (orders % 4))[:, None]
        reference = []
        for sign in [-1, 1]:
            angular = legvander(sign * mu, len(orders) - 1)
            psi = angular @ (incident * radial)
            slope = angular @ (incident * derivative)
            reference.append((weights @ (psi.conj() * slope).imag) * y / k0)
        np.testing.assert_allclose(polar, reference, rtol=1e-8, atol=6e-15)
        self.assertTrue((error >= 0).all())

        unshifted = Halo(boost_m_s=0)
        isotropic_mu, isotropic_weights = _angular_measure(y, unshifted, 60)
        polar, _ = pole_shell(
            k0, y, earth, 4e10, heights, isotropic_mu, isotropic_weights
        )
        np.testing.assert_allclose(polar, 0, atol=5e-14)

    def test_finite_modes_in_strongly_screened_low_k_limit(self):
        earth, halo = EarthAtmosphere(), Halo()
        heights = np.array([1.0, 10.0])
        y = 1.1
        k0 = 1e-4 / earth.radius_m
        mu, weights = _angular_measure(y, halo, 26)
        for coupling in [1e12, 1e20, 1e24]:
            with self.subTest(coupling=coupling):
                polar, _ = pole_shell(k0, y, earth, coupling, heights, mu, weights)
                expected = (
                    np.array([-1.0, 1.0])[:, None]
                    * y**2
                    * (weights @ mu)
                    * low_radial(earth, coupling, heights)
                )
                np.testing.assert_allclose(polar, expected, rtol=1e-3, atol=0)

    def test_opaque_bound_covers_coherent_values(self):
        earth, halo = EarthAtmosphere(), Halo()
        heights = np.array([1.0, 10.0])
        y = 1.2
        k0 = 1.0 / earth.radius_m
        mu, weights = _angular_measure(y, halo, 32)
        coupling = 1e24
        polar, error = pole_shell(k0, y, earth, coupling, heights, mu, weights)
        ceiling = np.exp(opaque_radial_logbound(y * k0, earth, coupling, heights))
        self.assertTrue(
            np.all(np.abs(polar) + error <= ceiling * y / k0 * np.sum(weights))
        )


if __name__ == "__main__":
    unittest.main()
