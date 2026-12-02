"""Checks of the conserved normal current and the halo pole occupations."""

import unittest
from math import pi, sqrt

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import erf

from nbody_uldm._atmosphere_plane import _exact_modes
from nbody_uldm._vertical_plane import _transmission, plane_radial_average
from nbody_uldm.atmosphere import EarthAtmosphere, Halo


class VerticalPlaneTests(unittest.TestCase):
    def test_normal_flux_at_both_heights(self):
        air, solid, scale = 1e-8, 2e-7, 8500.0
        for p in (0.0004, 0.00045, 0.001, 0.005):
            with self.subTest(p=p), mp.workdps(35):
                transmission, bound = _transmission(p, air, solid, scale)
                upper, du, lower, dl, q, _ = _exact_modes(p, air, solid, scale, (1.0, 10.0))
                j_upper = [float(mp.im(mp.conj(f) * df)) for f, df in zip(upper, du)]
                j_lower = [float(mp.im(mp.conj(f) * df)) for f, df in zip(lower, dl)]
                np.testing.assert_allclose(j_upper, -p * transmission, rtol=2e-8, atol=1e-20)
                np.testing.assert_allclose(j_lower, float(q.real) * transmission, rtol=2e-8, atol=1e-20)
                self.assertEqual(bound, 0.0)

    def test_small_transmission_near_total_reflection(self):
        p, solid, scale = 1e-5, 9.9e-11, 8500.0
        # The exact reflection coefficient rounds to one even in mpmath's
        # working precision. The boundary amplitude still carries the flux.
        for air in (1e-4, 0.1):
            with self.subTest(air=air), mp.workdps(40):
                upper, _, _, _, q, reflection = _exact_modes(p, air, solid, scale, (0.0,))
                self.assertEqual(float(abs(reflection)**2), 1.0)
                transmission, bound = _transmission(p, air, solid, scale)
                expected = q.real / p * abs(upper[0])**2
                self.assertGreater(expected, 0.0)
                if transmission:
                    self.assertAlmostEqual(float(transmission / expected), 1.0, places=13)
                else:
                    self.assertGreaterEqual(bound, expected)

    def test_near_transparent_transmission_stays_in_physical_range(self):
        earth = EarthAtmosphere()
        coupling = 1e8
        air = coupling * earth.air_potential_per_d_m2
        solid = coupling * earth.earth_potential_per_d_m2
        step_p = 1.747528400007683e-8
        modes = (
            (step_p, 0.0, step_p**2 * 1e-8),
            (0.0025687063625817715, air, solid),
        )
        for p, air_potential, solid_potential in modes:
            with self.subTest(p=p):
                transmission, bound = _transmission(p, air_potential, solid_potential, earth.scale_height_m)
                self.assertGreater(transmission, 1 - 1e-14)
                self.assertLessEqual(transmission, 1.0)
                self.assertEqual(bound, 0.0)
        halo = Halo()
        current, _, _ = plane_radial_average(1.68952e-4, earth, halo, coupling, 0.0, halo.y_max, 16)
        self.assertLess(current[0], 0.0)
        self.assertGreater(current[1], 0.0)

    def test_transparent_poles_and_split_against_galactic_integral(self):
        halo = Halo()
        boost = halo.boost_m_s / halo.speed_m_s
        escape = halo.escape_m_s / halo.speed_m_s
        norm = erf(escape) - 2 * escape * np.exp(-escape**2) / sqrt(pi)

        def galactic_shell(galactic_speed):
            def radial_wind(mu):
                lab_speed = sqrt(galactic_speed**2 + boost**2 + 2 * boost * galactic_speed * mu)
                return lab_speed * (boost + galactic_speed * mu)

            return galactic_speed**2 * np.exp(-galactic_speed**2) * quad(
                radial_wind, -1, 1, epsabs=1e-11
            )[0]

        expected = 2 / (sqrt(pi) * norm) * quad(
            galactic_shell, 0, escape, points=[boost], epsabs=1e-11
        )[0]
        inputs = (1e-7, EarthAtmosphere(), halo, 0.0)
        whole, _, closed = plane_radial_average(*inputs, 0.0, halo.y_max, 24)
        slow, _, _ = plane_radial_average(*inputs, 0.0, 1.4, 24)
        fast, _, _ = plane_radial_average(*inputs, 1.4, halo.y_max, 24)
        self.assertFalse(closed)
        np.testing.assert_allclose(whole, [-expected, expected], rtol=2e-10)
        np.testing.assert_allclose(slow + fast, whole, rtol=2e-10)

    def test_closure_is_a_property_of_the_nonempty_speed_band(self):
        halo = Halo()
        inputs = (1e-7, EarthAtmosphere(), halo, 1e24)
        current, bounds, closed = plane_radial_average(*inputs, 0.0, halo.y_max, 8)
        self.assertTrue(closed)
        np.testing.assert_array_equal(current, [0.0, 0.0])
        np.testing.assert_array_equal(bounds, [0.0, 0.0])
        self.assertFalse(plane_radial_average(*inputs, 1.0, 1.0, 8)[2])

    def test_cut_halo_poles_converge_independently_for_open_channels(self):
        halo = Halo()
        inputs = (1e-8, EarthAtmosphere(), halo, 1e15, 0.0, halo.y_max)
        coarse, _, closed = plane_radial_average(*inputs, 16)
        refined, bounds, _ = plane_radial_average(*inputs, 32)
        self.assertFalse(closed)
        self.assertLess(refined[0], 0.0)
        self.assertGreater(refined[1], 0.0)
        self.assertGreater(abs(refined.sum()), 0.05)
        np.testing.assert_allclose(coarse, refined, rtol=2e-6)
        self.assertLess(np.max(bounds), 1e-8)
