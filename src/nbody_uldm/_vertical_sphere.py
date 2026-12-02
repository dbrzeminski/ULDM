"""Spherical transport current at the two wind poles."""

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.integrate import solve_ivp
from scipy.special import ive, roots_legendre

from ._atmosphere_sphere import (
    _geometric_moments,
    _matching_endpoint,
    _profile_parameters,
    _surface_pair,
    radial_modes,
    slow_mode_bounds,
)


@lru_cache(maxsize=4)
def _quadrature(order):
    return roots_legendre(order)


def _adjacent_log_gaps(argument, orders, surface_derivative, radius_over_scale):
    """Return R times consecutive regular interior logarithmic-slope gaps."""
    if argument < 500.0:
        return radius_over_scale * np.diff(surface_derivative)

    # In the deeply evanescent interior, subtraction of two slopes of size
    # argument would lose the O(1/argument) centrifugal difference.
    # The radial Wronskian identity evaluates it as a positive integral over
    # normalized regular interior solutions. z = q(R-r) resolves penetration.
    x, w = _quadrature(24)
    z = 12.5 * (1 + x)
    denominator = ive(orders + 0.5, argument)
    profile = (
        ive(orders[:, None] + 0.5, (argument - z)[None, :])
        / denominator[:, None]
        * np.exp(-z)
        / np.sqrt(1 - z / argument)
    )
    integral = (profile[:-1] * profile[1:]) @ (12.5 * w / argument)
    # z>25 contributes at relative order exp(-50) in this regime.
    return 2 * orders[1:] * integral


def low_radial(earth, coupling, heights):
    """Static B f1' - B' f1, where B(infinity)=1 and f1(r)/r tends to one."""
    radius, scale, interior, atmosphere, heights = _profile_parameters(
        earth, coupling, heights
    )
    if interior == atmosphere == 0.0:
        return np.ones_like(heights)
    if 2 * scale * math.sqrt(atmosphere) > 340.0:
        raise ArithmeticError("Static radial current exceeds supported opacity")

    orders = np.array([0, 1])
    ratio = scale / radius
    value, derivative = _surface_pair(orders, 0.0, radius, scale, interior)
    gap = _adjacent_log_gaps(
        radius * math.sqrt(interior), orders, derivative, 1 / ratio
    )[0]
    initial = [*value, *derivative, gap * value[0] * value[1]]
    endpoint = _matching_endpoint(radius, scale, atmosphere, heights)

    def rhs(t, state):
        u0, u1, v0, v1, _ = state
        r_over_r0 = 1 + ratio * t
        pot = scale**2 * atmosphere * math.exp(-t)
        centrifugal = 2 * (ratio / r_over_r0) ** 2
        return [
            v0,
            v1,
            pot * u0,
            (pot + centrifugal) * u1,
            centrifugal / ratio * u0 * u1,
        ]

    solution = solve_ivp(
        rhs,
        (0, endpoint),
        initial,
        method="DOP853",
        dense_output=True,
        rtol=1e-11,
        atol=1e-14,
    )
    if not solution.success:
        raise ArithmeticError(
            f"Static radial-current propagation failed: {solution.message}"
        )

    _, dipole, monopole_dot, dipole_dot, _ = solution.y[:, -1]
    endpoint_radius = 1 + ratio * endpoint
    # u=(r/R)F, where the normalized exterior F is B for l=0 and f1/R
    # for l=1. Match the growing vacuum solutions of u at the atmosphere's tail.
    mono_scale = ratio / monopole_dot
    dipole_scale = (
        3 * endpoint_radius**2 / (dipole + endpoint_radius / ratio * dipole_dot)
    )
    wronskian = solution.sol(heights / scale)[4]
    coefficient = (mono_scale * wronskian) * dipole_scale / (1 + heights / radius) ** 2
    if not np.all(np.isfinite(coefficient) & (coefficient > 0)):
        raise ArithmeticError(
            "The static radial-current coefficient is unrepresentable"
        )
    return coefficient


def pole_shell(k0, y, earth, coupling, heights, mu, weights, ell_extra=0):
    """Compute dimensionless radial wind and numerical errors for one speed.

    Columns are heights and rows correspond to overhead and upward incident
    flow (outward normal dot mean incident momentum -1 and +1). The angular
    quadrature uses incident direction cosines about the mean momentum and
    includes the halo speed density. Integrate this result with respect to y.
    """
    radius, scale, interior, atmosphere, heights = _profile_parameters(
        earth, coupling, heights
    )
    weights = np.asarray(weights)
    if interior == atmosphere == 0:
        values = np.array([-1.0, 1.0]) * y**2 * (weights @ mu)
        return np.broadcast_to(values[:, None], (2, len(heights))).copy(), np.zeros(
            (2, len(heights))
        )

    k = k0 * y
    # Within this layer the radial Wronskian can be computed by well-resolved
    # quadrature of a product, avoiding the difference of two large slopes
    # in an opaque atmosphere. At larger heights use the original pair.
    near = heights <= min(0.01 * radius, scale / 4, 3 / (k + math.sqrt(atmosphere)))
    near_heights = heights[near]
    gx, gw = _quadrature(10)
    nodes = near_heights[:, None] * (gx + 1) / 2
    sample_h = np.r_[heights, 0.0, nodes.ravel()] if len(near_heights) else heights
    modes, derivatives = radial_modes(k, earth, coupling, sample_h, ell_extra=ell_extra)

    orders = np.arange(len(modes))
    first, second = np.triu_indices(len(orders), k=1)
    parity = (-1.0) ** (second - first)
    partial_wave = (2 * first + 1) * (2 * second + 1) * 1j ** ((second - first) % 4)
    angles = legvander(mu, len(orders) - 1)
    angular_integral = (angles.T @ (weights[:, None] * angles))[first, second]

    nheights = len(heights)
    # Each wave has a common phase at every r. Diagonal terms vanish. Combining
    # l,m and m,l yields an antisymmetric radial Wronskian for each pair.
    a = modes[first, :nheights].conj() * derivatives[second, :nheights]
    b = derivatives[first, :nheights].conj() * modes[second, :nheights]
    wronskian = a - b
    error_scale = np.abs(a) + np.abs(b)
    if len(near_heights):
        delta = second * (second + 1) - first * (first + 1)
        origin_value = modes[:, nheights]
        boundary_a = origin_value[first].conj() * derivatives[second, nheights]
        boundary_b = derivatives[first, nheights].conj() * origin_value[second]
        if interior >= k * k:
            _, slopes = _surface_pair(orders, k, radius, scale, interior)
            gap = _adjacent_log_gaps(
                radius * math.sqrt(interior - k * k), orders, slopes, radius / scale
            )
            # Sum positive adjacent gaps to avoid subtracting two large
            # logarithmic slopes of nearly equal magnitude.
            cumulative = np.r_[0.0, np.cumsum(gap)]
            boundary = (
                origin_value[first].conj()
                * origin_value[second]
                * (cumulative[second] - cumulative[first])
                / radius
            )
            boundary_error = np.abs(boundary)
        else:
            boundary = boundary_a - boundary_b
            boundary_error = np.abs(boundary_a) + np.abs(boundary_b)

        r = radius + near_heights
        samples = modes[:, nheights + 1 :].reshape(len(modes), len(r), len(gx))
        integrand = samples[first].conj() * samples[second]
        integral = (integrand @ gw) * near_heights / 2
        radial_approx = (radius / r) ** 2 * boundary[:, None] + delta[
            :, None
        ] / r**2 * integral
        wronskian[:, near] = radial_approx
        error_scale[:, near] = (radius / r) ** 2 * boundary_error[:, None] + delta[
            :, None
        ] / r**2 * (np.abs(integrand) @ gw) * near_heights / 2

    measure = (partial_wave * angular_integral)[:, None] * (y / k0)
    pairs = (measure * wronskian).imag
    upward = np.sum(pairs, axis=0)
    downward = parity @ pairs
    # Numerical envelope for propagation and summation, supplemented by
    # speed/angular and partial-wave refinements in the public grid driver.
    # Use the un-cancelled radial product scale away from the surface.
    error = 2e-8 * (np.abs(measure).ravel() @ error_scale)
    error += (
        32
        * np.finfo(float).eps
        * len(orders)
        * np.sum(np.abs(weights))
        * (np.abs(partial_wave) @ error_scale)
        * y
        / k0
    )
    return np.array([downward, upward]), np.broadcast_to(error, (2, nheights)).copy()


def opaque_radial_logbound(kmax, earth, coupling, heights):
    """Return a pointwise natural-log upper bound on |Im(psi* d_r psi)| in m⁻¹."""
    radius, scale, interior, _, heights = _profile_parameters(earth, coupling, heights)
    monopole_logbound, _, _ = slow_mode_bounds(kmax, earth, coupling, heights)
    distance = scale - heights
    eta = 2 * math.sqrt(1 - 0.99**2) * distance / (radius + scale)
    m0, m1, _, _ = _geometric_moments(np.exp(-eta), -np.expm1(-eta))
    # The same evanescent layer comparison gives |R_l|² <= P exp(-eta*l)
    # and |R_l'| <= [sqrt(V_E)+(l+2)/R]|R_l|. Sum both amplitudes
    # coherently using |P_l(mu)| <= 1 to bound every incident direction.
    log_p = monopole_logbound - np.log(2 * m1 + m0)
    n0, n1, n2, _ = _geometric_moments(np.exp(-eta / 2), -np.expm1(-eta / 2))
    weight = 2 * n1 + n0
    derivative_weight = (math.sqrt(interior) + 2 / radius) * weight + (
        2 * n2 + n1
    ) / radius
    return log_p + np.log(weight) + np.log(derivative_weight)
