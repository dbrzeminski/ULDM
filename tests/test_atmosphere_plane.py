"""Planar mode and halo-normalization checks independent of the archived tables."""

import unittest
from math import exp, pi, sqrt
from types import SimpleNamespace

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import erf

from nbody_uldm._atmosphere_plane import _exact_modes, _lower_directions, plane_average


class PlanarAtmosphereTests(unittest.TestCase):
    def test_open_and_reflected_mode_current(self):
        heights = [0.0, 1.0, 10.0]
        air, earth, scale = 1e-8, 2e-7, 8500.0
        for p in (0.0004, 0.001):
            with self.subTest(p=p), mp.workdps(35):
                upper, du, lower, dl, q, reflection = _exact_modes(p, air, earth, scale, heights)
                total_transmission = float(1 - abs(reflection)**2)
                j_upper = [float(mp.im(mp.conj(u) * d)) for u, d in zip(upper, du)]
                j_lower = [float(mp.im(mp.conj(u) * d)) for u, d in zip(lower, dl)]
                np.testing.assert_allclose(j_upper, -p * total_transmission, atol=1e-18)
                np.testing.assert_allclose(j_lower, float(q.real) * total_transmission, atol=1e-18)

                # Central-difference the complex mode at fixed height with an
                # independent tangent coordinate. The mode is normalized to a
                # unit incident field, so any reflection interference stays in u.
                tangent_k, dx = 0.002, 0.01
                field = complex(upper[-1])
                tangent_derivative = field * (np.exp(1j*tangent_k*dx) - np.exp(-1j*tangent_k*dx)) / (2*dx)
                self.assertAlmostEqual((field.conjugate() * tangent_derivative).imag,
                                       tangent_k * abs(field)**2, places=11)

    def test_entry_directions_follow_refracted_chords(self):
        normal, speed, threshold = 0.8, 1.0, 0.5
        polar, step = _lower_directions(normal, np.array([speed]), threshold)
        interior_speed = sqrt(speed**2 - threshold**2)
        tangent_speed = sqrt(speed**2 - normal**2)
        current_normal = np.array([0.0, 0.0, 1.0])
        inside = np.array([tangent_speed, 0.0, sqrt(normal**2 - threshold**2)]) / interior_speed
        for bounce in range(5):
            cosine = current_normal @ inside
            entry = current_normal - 2 * cosine * inside
            tangential = interior_speed * (inside + cosine * entry)
            external = tangential - sqrt(speed**2 - tangential @ tangential) * entry
            angle = float(polar[0]) - bounce * float(step[0])
            np.testing.assert_allclose(external / speed, [np.sin(angle), 0.0, np.cos(angle)], atol=1e-14)
            inside = inside - 2 * (inside @ entry) * entry
            current_normal = entry

    def test_transparent_wind_matches_galactic_frame_integral(self):
        v0, laboratory, escape = 220000.0, 232000.0, 544000.0
        boost, cut = laboratory / v0, escape / v0
        norm = erf(cut) - 2 * cut * exp(-cut**2) / sqrt(pi)

        def shell(v_gal):
            def integrand(mu):
                v_lab = sqrt(max(0.0, v_gal**2 + boost**2 + 2 * v_gal * boost * mu))
                return v_lab * (boost + v_gal * mu)

            return v_gal**2 * exp(-v_gal**2) * quad(integrand, -1, 1, epsabs=1e-11)[0]

        expected = 2 / (sqrt(pi) * norm) * quad(shell, 0, cut, points=[boost], epsabs=1e-11)[0]
        earth = SimpleNamespace(scale_height_m=8500.0, earth_potential_per_d_m2=0.0,
                                air_potential_per_d_m2=0.0)
        halo = SimpleNamespace(speed_m_s=v0, boost_m_s=laboratory, escape_m_s=escape, y_max=boost + cut)
        arguments = (1e-7, earth, halo, 0.0, [1.0, 10.0])
        result = plane_average(*arguments, 0.0, halo.y_max, 24)
        np.testing.assert_allclose(result["wind"], expected, rtol=2e-6)
        np.testing.assert_allclose(result["S0"], 1.0, rtol=1e-12)
        np.testing.assert_allclose(result["S1"], 0.0, atol=1e-14)
        np.testing.assert_array_equal(result["J0"], [0.0, 0.0])
        partition = 1.4
        low = plane_average(*arguments, 0.0, partition, 24)
        high = plane_average(*arguments, partition, halo.y_max, 24)
        np.testing.assert_allclose(low["wind"] + high["wind"], result["wind"], rtol=2e-6)
        self.assertLess(low["S0"][0], 1.0)
        self.assertLess(high["S0"][0], 1.0)
