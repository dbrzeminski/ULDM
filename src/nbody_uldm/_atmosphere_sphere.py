"""Spherical propagation in a constant interior and an exponential atmosphere.

The archived v2 static kernel and the v15/v21 finite-k kernels from
`two_spheres_surface_20261112` are the basis of the radial calculation.
The all-partial-wave bound adapts v21 `BARRIER_BOUND.md`.
"""

import math

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ive, spherical_jn, spherical_yn


def _profile_parameters(earth, coupling, heights):
    radius = float(earth.radius_m)
    height_scale = float(earth.scale_height_m)
    interior = float(earth.earth_potential_per_d_m2) * coupling
    atmosphere = float(earth.air_potential_per_d_m2) * coupling
    heights = np.atleast_1d(np.asarray(heights, dtype=float))
    if (not np.all(np.isfinite([radius, height_scale, interior, atmosphere]))
            or radius <= 0.0 or height_scale <= 0.0 or min(interior, atmosphere) < 0.0
            or heights.ndim != 1 or heights.size == 0
            or not np.all(np.isfinite(heights) & (heights >= 0.0))):
        raise ValueError("Require positive lengths and nonnegative potentials and heights")
    return radius, height_scale, interior, atmosphere, heights


def static_profile(earth, coupling, heights):
    """Return the zero-energy field B and dB/dh in inverse metres.

    For w=rB the surface logarithmic derivative is q*coth(qR), and
    w'(infinity)=1. The atmospheric basis functions are I0(t), K0(t),
    where t=2H sqrt(V_air) exp[-h/(2H)].
    """
    radius, height_scale, interior, atmosphere, heights = _profile_parameters(
        earth, coupling, heights)
    if interior == atmosphere == 0.0:
        return np.ones_like(heights), np.zeros_like(heights)

    ctx = mp.mp.clone()
    ctx.dps = 60
    radius, height_scale, interior, atmosphere = map(
        ctx.mpf, (radius, height_scale, interior, atmosphere))
    q = ctx.sqrt(interior)
    surface_log_derivative = q / ctx.tanh(q * radius) if q else 1 / radius
    if atmosphere:
        root = ctx.sqrt(atmosphere)
        surface_argument = 2 * height_scale * root
        denominator = (surface_log_derivative * ctx.besseli(0, surface_argument)
                       + root * ctx.besseli(1, surface_argument))
        reflected = (root * ctx.besselk(1, surface_argument)
                     - surface_log_derivative * ctx.besselk(0, surface_argument)) / denominator

    fields = np.empty_like(heights)
    derivatives = np.empty_like(heights)
    for index, h in enumerate(heights):
        r = radius + h
        if not atmosphere:
            w = h + 1 / surface_log_derivative
            w_prime = 1
        elif h == 0.0:
            w = 1 / denominator
            w_prime = surface_log_derivative * w
        else:
            argument = surface_argument * ctx.exp(-h / (2 * height_scale))
            w = 2 * height_scale * (ctx.besselk(0, argument)
                                    + reflected * ctx.besseli(0, argument))
            w_prime = argument * (ctx.besselk(1, argument)
                                  - reflected * ctx.besseli(1, argument))
        fields[index] = float(w / r)
        derivatives[index] = float((w_prime - w / r) / r)
    if not np.all(np.isfinite(fields) & np.isfinite(derivatives) & (fields > 0.0)):
        raise ArithmeticError("The static field is below the representable range")
    return fields, derivatives


def _bessel_ratio(ell, argument, *, modified):
    """Return x f_(ell+1)(x)/f_ell(x) for a regular evanescent Bessel tail."""
    sign = 1.0 if modified else -1.0
    ratios = np.empty(len(ell))
    ratio = 0.0
    highest = len(ell) - 1
    for order in range(highest + 80 + math.ceil(argument), -1, -1):
        ratio = argument * (argument / (2 * order + 3 + sign * ratio))
        if order <= highest:
            ratios[order] = ratio
    return ratios


def _surface_pair(ell, k, radius, height_scale, interior):
    """Common scaling of u and du/d(h/H), where u=(r/R)R_ell."""
    q_squared = k * k - interior
    ratio = height_scale / radius
    if q_squared > 0.0:
        x = radius * math.sqrt(q_squared)
        value = spherical_jn(ell, x)
        derivative = ratio * (value + x * spherical_jn(ell, x, derivative=True))
        amplitude = np.maximum(np.abs(value), np.abs(derivative))
        weak = amplitude < 1e-200
        if np.any(weak):
            if np.any(ell[weak] <= x):
                raise ArithmeticError("Unresolved propagating interior Bessel pair")
            value[weak] = 1.0
            derivative[weak] = ratio * (ell[weak] + 1
                                        - _bessel_ratio(ell, x, modified=False)[weak])
            amplitude[weak] = np.maximum(1.0, np.abs(derivative[weak]))
        return value / amplitude, derivative / amplitude

    x = radius * math.sqrt(-q_squared)
    if x == 0.0:
        reduced = np.zeros(len(ell))
    else:
        denominator = ive(ell + 0.5, x)
        numerator = ive(ell + 1.5, x)
        good = (denominator > 1e-200) & (numerator > 0.0)
        reduced = np.zeros(len(ell))
        np.divide(x * numerator, denominator, out=reduced, where=good)
        if not np.all(good):
            if not np.all(np.isfinite(denominator) & np.isfinite(numerator)):
                raise ArithmeticError("Unresolved modified interior Bessel pair")
            reduced[~good] = _bessel_ratio(ell, x, modified=True)[~good]
    return np.ones(len(ell)), ratio * (ell + 1 + reduced)


def _matching_endpoint(radius, height_scale, atmosphere, heights):
    # The discarded tail contributes at most of order
    # integral r V(r) dr to the regular solution's normalization.
    tail_scale = atmosphere * height_scale * (radius + 60.0 * height_scale)
    atmospheric_end = max(38.0, math.log1p(tail_scale) + 28.0)
    return max(atmospheric_end, float(np.max(heights)) / height_scale)


def radial_modes(k, earth, coupling, heights, *, ell_extra=0):
    """Return complex radial coefficients and their outward derivatives.

    The unit-amplitude wave is sum_l (2l+1) i^l R_l P_l. Interior regularity
    gives a real radial solution, matched at the atmospheric tail to
    A j_l + B y_l and divided by A+iB. This gives incoming amplitude 1/2
    in each partial wave in the exp(-i omega t) convention.
    """
    radius, height_scale, interior, atmosphere, heights = _profile_parameters(
        earth, coupling, heights)
    if not math.isfinite(k) or k <= 0.0:
        raise ValueError("Require a finite positive wave number")
    if not isinstance(ell_extra, (int, np.integer)) or ell_extra < 0:
        raise ValueError("Require a nonnegative integer partial-wave increment")
    opacity = 2 * height_scale * math.sqrt(atmosphere)
    if opacity > 340.0 or k * radius > 160.0:
        raise ArithmeticError("Spherical radial modes exceed the supported opacity or momentum")

    endpoint = _matching_endpoint(radius, height_scale, atmosphere, heights) if atmosphere else 0.0
    terminal_radius = radius + height_scale * endpoint
    outer_argument = k * max(terminal_radius, radius + float(np.max(heights)))
    end_buffer = 6 if outer_argument < 0.1 else 16
    order_max = math.ceil(outer_argument + 4 * np.cbrt(outer_argument)) + end_buffer + ell_extra
    if order_max > 260:
        raise ArithmeticError("The spherical calculation exceeds the partial-wave budget")
    ell = np.arange(order_max + 1)
    if interior == atmosphere == 0.0:
        argument = k * (radius + heights)[None, :]
        return (spherical_jn(ell[:, None], argument).astype(complex),
                (k * spherical_jn(ell[:, None], argument, derivative=True)).astype(complex))

    value, derivative = _surface_pair(ell, k, radius, height_scale, interior)
    if not atmosphere:
        return _bare_modes(ell, k, radius, height_scale, heights, value, derivative)

    sample = heights / height_scale
    count = len(ell)
    centrifugal = ell * (ell + 1)
    energy = (height_scale * k) ** 2
    scale = height_scale**2 * atmosphere

    def rhs(t, y):
        r = radius + height_scale * t
        potential = scale * math.exp(-t) - energy + (height_scale / r)**2 * centrifugal
        return np.concatenate((y[count:], potential * y[:count]))

    solution = solve_ivp(rhs, (0.0, endpoint), np.concatenate((value, derivative)),
                         method="DOP853", dense_output=True, rtol=2e-10, atol=2e-12)
    if not solution.success:
        raise ArithmeticError(f"Atmospheric radial propagation failed: {solution.message}")
    terminal, terminal_derivative = np.split(solution.y[:, -1], 2)
    values, derivatives = np.split(solution.sol(sample), 2, axis=0)
    return _normalize_modes(
        ell, k, radius, terminal_radius, height_scale, heights,
        terminal, terminal_derivative, values, derivatives)


def _matching_weights(ell, k, radius, terminal_radius, height_scale, terminal,
                      terminal_derivative):
    """Scale the real matching pair and the real radial amplitudes independently."""
    x = k * terminal_radius
    j, n = spherical_jn(ell, x), spherical_yn(ell, x)
    j_t = j + x * spherical_jn(ell, x, derivative=True)
    n_t = n + x * spherical_yn(ell, x, derivative=True)
    real_scale = np.maximum(np.abs(terminal), np.abs(terminal_derivative))
    basis_scale = np.maximum(np.abs(n), np.abs(n_t))
    if not np.all(np.isfinite(basis_scale) & (basis_scale > 0)
                  & np.isfinite(real_scale) & (real_scale > 0)):
        raise ArithmeticError("Unrepresentable finite-k spherical matching pair")
    value = terminal / real_scale
    derivative = terminal_derivative / real_scale
    factor_r = terminal_radius / radius
    factor_h = height_scale / radius
    a = value * factor_h * (n_t / basis_scale) - derivative * factor_r * (n / basis_scale)
    b = derivative * factor_r * (j / basis_scale) - value * factor_h * (j_t / basis_scale)
    denominator = np.hypot(a, b)
    if not np.all(np.isfinite(denominator) & (denominator > 0)):
        raise ArithmeticError("Unresolved spherical scattering normalization")
    return a / denominator, b / denominator, denominator, real_scale, basis_scale


def _normalize_modes(ell, k, radius, terminal_radius, height_scale, heights,
                     terminal, terminal_derivative, values, derivatives):
    a, b, denominator, real_scale, basis_scale = _matching_weights(
        ell, k, radius, terminal_radius, height_scale, terminal, terminal_derivative)
    phase = a - 1j * b
    wronskian = height_scale / (k * radius**2)
    weight = (wronskian / basis_scale) / denominator
    r = radius + heights
    value_by_scale = values / real_scale[:, None]
    derivative_by_scale = derivatives / real_scale[:, None]
    multiplier = (phase * weight)[:, None] / (r / radius)[None, :]
    radial = multiplier * value_by_scale
    radial_derivative = multiplier * (derivative_by_scale / height_scale
                                      - value_by_scale / r[None, :])
    if not all(np.all(np.isfinite(array)) for array in (radial, radial_derivative)):
        raise ArithmeticError("Unresolved spherical scattering amplitude")
    return radial, radial_derivative


def _bare_modes(ell, k, radius, height_scale, heights, value, derivative):
    # Match the exterior amplitudes at the true interface. Propagating the
    # matched real standing solution numerically near the interface avoids
    # subtracting almost identical j_l and y_l contributions at small kR.
    count = len(ell)
    sample = heights / height_scale
    if np.max(heights) <= 0.01 * radius:
        if np.max(heights) == 0:
            values = np.repeat(value[:, None], len(heights), axis=1)
            derivatives = np.repeat(derivative[:, None], len(heights), axis=1)
        else:
            def rhs(t, y):
                r = radius + height_scale * t
                potential = height_scale**2 * (ell * (ell + 1) / r**2 - k * k)
                return np.concatenate((y[count:], potential * y[:count]))

            solution = solve_ivp(rhs, (0.0, float(np.max(sample))),
                                 np.concatenate((value, derivative)), method="DOP853",
                                 dense_output=True, rtol=2e-10, atol=2e-12)
            if not solution.success:
                raise ArithmeticError(f"Vacuum exterior propagation failed: {solution.message}")
            values, derivatives = np.split(solution.sol(sample), 2, axis=0)
        return _normalize_modes(ell, k, radius, radius, height_scale, heights,
                                value, derivative, values, derivatives)
    a, b, _, _, _ = _matching_weights(ell, k, radius, radius, height_scale,
                                     value, derivative)
    x = k * (radius + heights)[None, :]
    orders = ell[:, None]
    phase = (a - 1j * b)[:, None]
    return (phase * (a[:, None] * spherical_jn(orders, x)
                     + b[:, None] * spherical_yn(orders, x)),
            phase * k * (a[:, None] * spherical_jn(orders, x, derivative=True)
                         + b[:, None] * spherical_yn(orders, x, derivative=True)))


def _geometric_moments(t, one_minus_t):
    """Return sum_l l^n t^l for n=0 through 3."""
    m0 = 1.0 / one_minus_t
    m1 = t * m0**2
    m2 = t * (1.0 + t) * m0**3
    m3 = t * (1.0 + 4.0 * t + t**2) * m0**4
    return m0, m1, m2, m3


def slow_mode_bounds(k_max, earth, coupling, heights):
    """Natural-log bounds on S0, |J0|, and tangential phase current.

    These apply to each relevant orientation monopole (S0 and J0) and
    pointwise to |Im(psi* grad_tangent psi)| at any incidence. The incident
    plane wave has unit amplitude. To bound an omitted halo component in
    dimensionless wind units, multiply the last bound by the unrenormalized
    probability of that component and k_max/k0**2 before converting to Pa.
    """
    radius, height_scale, interior, atmosphere, heights = _profile_parameters(
        earth, coupling, heights)
    kappa_squared = atmosphere / math.e - k_max**2
    if (not math.isfinite(k_max) or k_max <= 0.0 or kappa_squared <= 0.0
            or interior < max(atmosphere, k_max**2) or np.any(heights >= height_scale)):
        raise ArithmeticError("Strong spherical barrier bound does not apply")

    # The radial energy of the real regular u_l increases through a
    # monotone potential. At the outer turning point it bounds u_l' at
    # the first layer's end. A constant lower barrier within that layer
    # then yields |R_l|^2 <= P*t^l for every l.
    r = radius + heights
    distance = height_scale - heights
    end_radius = radius + height_scale
    cosine = 0.99
    z = np.sqrt(kappa_squared) * distance
    eta = 2.0 * math.sqrt(1.0 - cosine**2) * distance / end_radius
    log_p = (math.log(4.0) - 2.0 * cosine * z - 2.0 * np.log(r)
             - math.log(kappa_squared) - 2.0 * np.log(-np.expm1(-2.0 * z)))
    m0, m1, m2, m3 = _geometric_moments(np.exp(-eta), -np.expm1(-eta))
    weight_s = 2.0 * m1 + m0
    a = math.sqrt(interior) + 2.0 / radius
    b = 1.0 / radius
    weight_d = (a**2 * weight_s + 2.0 * a * b * (2.0 * m2 + m1)
                + b**2 * (2.0 * m3 + m2))
    log_s = log_p + np.log(weight_s)
    log_j = math.log(2.0) + log_p + 0.5 * (np.log(weight_s) + np.log(weight_d))

    # In a coherent sum each amplitude uses sqrt(t)^l. The addition
    # theorem bounds |P_l| by 1 and its angular derivative by l+1.
    n0, n1, n2, _ = _geometric_moments(np.exp(-eta / 2.0), -np.expm1(-eta / 2.0))
    log_current = (log_p + np.log(2.0 * n1 + n0)
                   + np.log(2.0 * n2 + 3.0 * n1 + n0) - np.log(r))
    return log_s, log_j, log_current
