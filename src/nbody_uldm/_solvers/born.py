"""Independent first-Born reference for a concentric core and shell.

The full calculation solves ``(nabla^2 + k^2 - lambda W) u = 0``.  This
module evaluates the coefficient ``u1`` in ``u = u0 + lambda*u1 + ...``
directly from the outgoing free Green function.  It deliberately does not
import the maintained radial solver.

All returned forces use the project's unit incident-amplitude normalization.
The only supported incidence is ``u0 = exp(i k z)``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.special import eval_legendre, lpmv, spherical_jn, spherical_yn


def _validate(payload):
    radii = np.asarray(payload["radii"], dtype=float)
    potentials = np.asarray(payload["potentials"], dtype=float)
    contours = np.asarray(payload["contours"], dtype=float)
    mu = np.asarray(payload["mu"], dtype=float)
    k = float(payload["k"])
    lmax = payload.get("lmax", 14)
    angular_order = payload.get("angular_order", 48)
    born_order = payload.get("born_order", 96)
    if radii.shape != (3,) or not np.isfinite(radii).all() or not (
        0.0 < radii[0] < radii[1] < radii[2]
    ):
        raise ValueError("radii must be finite and satisfy 0 < a < b < c")
    if potentials.shape != (2,) or not np.isfinite(potentials).all() or np.any(potentials < 0):
        raise ValueError("potentials must contain two finite nonnegative values")
    if not math.isfinite(k) or k <= 0:
        raise ValueError("k must be finite and positive")
    if contours.ndim != 1 or not len(contours) or not np.isfinite(contours).all() or np.any(contours <= 0):
        raise ValueError("contours must be a nonempty list of positive radii")
    if np.any(~(((contours > radii[0]) & (contours < radii[1])) | (contours > radii[2]))):
        raise ValueError("each contour must lie strictly in the gap or outside the shell")
    if mu.ndim != 1 or not len(mu) or not np.isfinite(mu).all() or np.any(abs(mu) > 1):
        raise ValueError("mu must be a nonempty list in [-1, 1]")
    for name, value in (("lmax", lmax), ("angular_order", angular_order), ("born_order", born_order)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if not 0 <= lmax <= 64:
        raise ValueError("lmax must be in [0, 64]")
    if angular_order < 8 or born_order < 8:
        raise ValueError("angular_order and born_order must be at least 8")
    return radii, potentials, k, contours, mu, lmax, angular_order, born_order


class _BornField:
    """Axisymmetric outgoing first Green iterate in the physical j_l basis."""

    def __init__(self, radii, potentials, k, lmax, order):
        self.a, self.b, self.c = radii
        self.wc, self.ws = potentials
        self.k = k
        self.lmax = lmax
        self.order = order
        self.intervals = []
        for left, right, value in ((0.0, self.a, self.wc), (self.b, self.c, self.ws)):
            if value == 0:
                continue
            self.intervals.append((left, right, value))

    def _integrals(self, ell, radius):
        """Return integrals multiplying h_l(kr) and j_l(kr), respectively."""
        inside = 0.0
        outside = 0.0j
        for left, right, value in self.intervals:
            if radius > left:
                upper = min(radius, right)
                if upper > left:
                    x, w = _gauss_interval(left, upper, self.order)
                    j = spherical_jn(ell, self.k * x)
                    inside += value * np.dot(w, x * x * j * j)
            if radius < right:
                lower = max(radius, left)
                if lower < right:
                    x, w = _gauss_interval(lower, right, self.order)
                    j = spherical_jn(ell, self.k * x)
                    h = j + 1j * spherical_yn(ell, self.k * x)
                    outside += value * np.dot(w, x * x * j * h)
        return inside, outside

    def radial_coefficients(self, radius):
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Born field is evaluated only at positive radius")
        coefficients = np.empty(self.lmax + 1, dtype=complex)
        derivatives = np.empty_like(coefficients)
        z = self.k * radius
        for ell in range(self.lmax + 1):
            inside, outside = self._integrals(ell, radius)
            j = spherical_jn(ell, z)
            jp = spherical_jn(ell, z, derivative=True)
            h = j + 1j * spherical_yn(ell, z)
            hp = jp + 1j * spherical_yn(ell, z, derivative=True)
            prefactor = -1j * self.k * (1j**ell) * (2 * ell + 1)
            coefficients[ell] = prefactor * (h * inside + j * outside)
            derivatives[ell] = prefactor * self.k * (hp * inside + jp * outside)
        return coefficients, derivatives

    def values_and_gradients(self, radius, mu):
        """Return u1 and its Cartesian gradient at phi=0 for an array of mu."""
        mu = np.asarray(mu, dtype=float)
        coefficients, radial_derivatives = self.radial_coefficients(float(radius))
        legendre = np.stack([eval_legendre(ell, mu) for ell in range(self.lmax + 1)], axis=-1)
        theta_derivative = np.stack(
            [np.zeros_like(mu) if ell == 0 else lpmv(1, ell, mu) for ell in range(self.lmax + 1)],
            axis=-1,
        )
        value = legendre @ coefficients
        radial = legendre @ radial_derivatives
        polar = theta_derivative @ coefficients / radius
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
        e_r = np.stack((sin_theta, np.zeros_like(mu), mu), axis=-1)
        e_theta = np.stack((mu, np.zeros_like(mu), -sin_theta), axis=-1)
        gradient = e_r * radial[:, None] + e_theta * polar[:, None]
        return value, gradient


@lru_cache(maxsize=8)
def _unit_rule(order):
    return np.polynomial.legendre.leggauss(order)


def _gauss_interval(left, right, order):
    nodes, weights = _unit_rule(order)
    return ((left + right) / 2 + (right - left) * nodes / 2,
            (right - left) * weights / 2)


def _incident(radius, mu, k):
    value = np.exp(1j * k * radius * mu)
    gradient = np.zeros((len(mu), 3), dtype=complex)
    gradient[:, 2] = 1j * k * value
    return value, gradient


def _tensor1(field, radius, mu):
    u1, gradient1 = field.values_and_gradients(radius, mu)
    u0, gradient0 = _incident(radius, mu, field.k)
    tensor = np.real(
        np.einsum("ni,nj->nij", gradient0.conj(), gradient1)
        + np.einsum("ni,nj->nij", gradient1.conj(), gradient0)
    )
    scalar = 2 * np.real(
        np.einsum("ni,ni->n", gradient0.conj(), gradient1)
        - field.k**2 * u0.conj() * u1
    )
    tensor -= 0.5 * scalar[:, None, None] * np.eye(3)[None, :, :]
    return tensor


def _contour_force1(field, radius, angular_order):
    mu, weights = np.polynomial.legendre.leggauss(angular_order)
    tensor = _tensor1(field, radius, mu)
    normals = np.stack((np.sqrt(1 - mu * mu), np.zeros_like(mu), mu), axis=-1)
    traction_z = np.einsum("nij,nj->ni", tensor, normals)[:, 2]
    force_z = -2 * math.pi * radius**2 * np.dot(weights, traction_z)
    return [0.0, 0.0, float(force_z)]


def _interface_moment1(field, radius, angular_order):
    mu, weights = np.polynomial.legendre.leggauss(angular_order)
    u1, _ = field.values_and_gradients(radius, mu)
    u0, _ = _incident(radius, mu, field.k)
    j1_z = 4 * math.pi * radius**2 * np.dot(weights, mu * np.real(u0.conj() * u1))
    return float(j1_z)


def _homogeneous_diagnostic(radius, k, lmax, order):
    """Compare the partial-wave Born amplitude with the analytic ball form factor."""
    x, weights = _gauss_interval(0.0, radius, order)
    amplitudes = []
    for ell in range(lmax + 1):
        j = spherical_jn(ell, k * x)
        amplitudes.append(np.dot(weights, x * x * j * j))
    amplitudes = np.asarray(amplitudes)
    sample_mu = np.linspace(-1.0, 1.0, 81)
    partial = -sum(
        (2 * ell + 1) * amplitudes[ell] * eval_legendre(ell, sample_mu)
        for ell in range(lmax + 1)
    )
    q = k * np.sqrt(2 * (1 - sample_mu))
    qr = q * radius
    small_q = abs(qr) < 1e-3
    form_factor = np.empty_like(qr)
    y = qr[small_q]
    form_factor[small_q] = 1/3 - y*y/30 + y**4/840 - y**6/45360 + y**8/3991680
    form_factor[~small_q] = spherical_jn(1, qr[~small_q]) / qr[~small_q]
    direct = -radius**3 * form_factor
    kr = k * radius
    if abs(kr) < 1e-2:
        l0_exact = radius**3 * (
            1/3 - kr**2/15 + 2*kr**4/315 - kr**6/2835 + 2*kr**8/155925
        )
    else:
        l0_exact = radius / (2 * k**2) - math.sin(2 * kr) / (4 * k**3)
    absolute = np.abs(partial - direct)
    return {
        "convention": "f_B(mu) = -sum_l (2l+1) integral(r^2 j_l(kr)^2 dr) P_l(mu)",
        "unit_potential_radius": float(radius),
        "l0_radial_integral_absolute_error": float(abs(amplitudes[0] - l0_exact)),
        "form_factor_max_absolute_error": float(np.max(absolute)),
        "form_factor_max_relative_to_peak": float(np.max(absolute) / max(np.max(abs(direct)), np.finfo(float).tiny)),
        "partial_wave_cutoff": int(lmax),
        "radial_order": int(order),
    }


def born_case(payload):
    """Evaluate the independent first-Born tensor and body-force coefficients.

    Required payload keys are ``radii``, ``potentials``, ``k``, ``contours``,
    and ``mu``. Optional keys are ``lmax``, ``angular_order``, and
    ``born_order``. Every returned object is JSON serializable.
    """
    radii, potentials, k, contours, mu, lmax, angular_order, born_order = _validate(payload)
    field = _BornField(radii, potentials, k, lmax, born_order)

    tensor1 = np.stack([_tensor1(field, radius, mu) for radius in contours])
    contour_forces = [_contour_force1(field, radius, angular_order) for radius in contours]

    a, b, c = radii
    wc, ws = potentials
    j_a = _interface_moment1(field, a, angular_order)
    j_b = _interface_moment1(field, b, angular_order)
    j_c = _interface_moment1(field, c, angular_order)
    core_z = -0.5 * wc * j_a
    shell_z = -0.5 * ws * (j_c - j_b)
    body_coefficients = [[0.0, 0.0, float(core_z)], [0.0, 0.0, float(shell_z)]]

    f_core = -wc * a**3 / 3
    f_shell = -ws * (c**3 - b**3) / 3
    f_total = f_core + f_shell
    compact = [
        [0.0, 0.0, float(4 * math.pi * k**2 * f_core * f_total)],
        [0.0, 0.0, float(4 * math.pi * k**2 * f_shell * f_total)],
    ]

    return {
        "tensor1": tensor1.tolist(),
        "body_coefficients": body_coefficients,
        "contour_forces1": contour_forces,
        "compact_coefficients": compact,
        "scattering_lengths_born": [float(f_core), float(f_shell)],
        "interface_moments1": [j_a, j_b, j_c],
        "homogeneous_amplitude_validation": _homogeneous_diagnostic(a, k, lmax, born_order),
        "diagnostics": {
            "method": "independent outgoing first Green iterate",
            "incidence": "+z unit-amplitude plane wave",
            "green_function_sign": "u1 = - integral exp(ikR)/(4 pi R) W u0 d^3x",
            "tensor_basis": "Cartesian xyz evaluated at phi=0",
            "lmax": lmax,
            "angular_order": angular_order,
            "born_order": born_order,
        },
    }

