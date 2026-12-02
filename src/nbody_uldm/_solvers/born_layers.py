"""First Born stress and body forces for an ordered concentric shell profile.

The package supplies a unit +z plane wave and the inverse-length-squared
matter term d * gamma * rho. The first field and stress coefficients are
per unit d. Body-force coefficients multiply d**2.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial, fsum, isclose, isfinite, pi

import numpy as np
from scipy.special import spherical_jn

# Reuse its outgoing Green integral, gradient, and linear-stress routines.
from .born import (
    _BornField,
    _contour_force1,
    _interface_moment1,
    _tensor1,
    _unit_rule,
)


@dataclass(frozen=True)
class _Shell:
    inner: float
    outer: float
    density: float
    mass: float
    nominal_mass: float


def _inputs(payload):
    gamma = float(payload["gamma"])
    k = float(payload["k"])
    coupling = float(payload["coupling"])
    if not isfinite(gamma) or gamma <= 0 or not isfinite(k) or k <= 0:
        raise ValueError("gamma and k must be finite and positive")
    if not isfinite(coupling) or coupling < 0:
        raise ValueError("coupling must be finite and nonnegative")

    shells = []
    previous_outer = 0.0
    for item in payload["layers"]:
        inner = float(item["r_in_m"])
        outer = float(item["r_out_m"])
        density = float(item["rho_kg_m3"])
        if not all(isfinite(value) for value in (inner, outer, density)):
            raise ValueError("shell radii and density must be finite")
        if not 0 <= previous_outer <= inner < outer or density < 0:
            raise ValueError("require ordered, nonoverlapping radial intervals and nonnegative densities")
        volume = (4*pi/3) * (outer-inner) * (outer**2 + outer*inner + inner**2)
        mass = volume * density
        supplied = float(item["mass_kg"])
        nominal = float(item.get("nominal_mass_kg", supplied))
        if not isfinite(mass) or not isfinite(nominal) or nominal < 0:
            raise ValueError("shell masses must be finite and nonnegative")
        if not isclose(supplied, mass, rel_tol=1e-10):
            raise ValueError("mass_kg must match the density and spherical volume")
        shells.append(_Shell(inner, outer, density, mass, nominal))
        previous_outer = outer
    if len(shells) < 2 or any(shell.mass <= 0 or shell.nominal_mass <= 0 for shell in shells[:2]):
        raise ValueError("the first two shells must have positive geometric and nominal masses")
    return shells, gamma, k, coupling


def _integer_option(payload, key, default, minimum, maximum=None):
    value = payload.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or value < minimum or (maximum is not None and value > maximum)):
        raise ValueError(f"invalid {key}")
    return int(value)


class _LayeredBornField(_BornField):
    """Use the earlier reference's partial-wave kernel on arbitrary intervals."""

    def __init__(self, shells, gamma, k, lmax, order):
        self.k = k
        self.lmax = lmax
        self.order = order
        self.intervals = [
            (shell.inner, shell.outer, gamma * shell.density)
            for shell in shells if shell.density > 0
        ]


def _scaled_shell_moment(shell, power):
    """Volume mean of (r / R_out)**power, with thin-shell cancellation removed."""
    ratio = shell.inner / shell.outer
    numerator = fsum(ratio**n for n in range(power + 3))
    return 3.0 * numerator / ((power + 3) * (1 + ratio + ratio**2))


def _ball_shape(x):
    """Volume-normalized form factor of a ball."""
    value = np.empty_like(x)
    small = abs(x) <= 0.5
    xx = x[small]**2
    value[small] = 1 + xx * (-1/10 + xx * (1/280 + xx * (
        -1/15120 + xx * (1/1330560 + xx * (-1/172972800 + xx/31135104000))
    )))
    value[~small] = 3 * spherical_jn(1, x[~small]) / x[~small]
    return value


def _shell_shape_correction(shell, q):
    """Volume-normalized shell form factor with the constant removed."""
    outer = shell.outer * q
    small = abs(outer) <= 0.5
    coeff = np.asarray([
        (-1)**n * _scaled_shell_moment(shell, 2*n) / factorial(2*n+1)
        for n in range(1, 8)
    ])
    xx = outer[small]**2
    correction = np.empty_like(outer)
    correction[small] = xx * np.polynomial.polynomial.polyval(xx, coeff)

    beta = shell.inner / shell.outer
    denominator = (1-beta) * (1 + beta + beta**2)
    x = outer[~small]
    correction[~small] = (_ball_shape(x) - beta**3 * _ball_shape(beta*x)) / denominator - 1
    return correction


def _form_factors(payload, shells, gamma, k, coupling):
    angular_order = _integer_option(payload, "angular_order", 48, 8)
    order = _integer_option(payload, "formfactor_order", max(32, angular_order), 8)
    mu, weights = _unit_rule(order)
    q = k * np.sqrt(2 * (1-mu))
    correction = np.stack([_shell_shape_correction(shell, q) for shell in shells])
    amplitude_per_mass = -gamma / (4*pi)
    zero_amplitudes = amplitude_per_mass * np.asarray([shell.mass for shell in shells])
    amplitudes = zero_amplitudes[:, None] * (1 + correction)
    total = np.sum(amplitudes, axis=0)
    kernel = 2*pi * weights * (1-mu)
    coefficients = k**2 * (amplitudes @ (kernel * total))

    # The universal coupling makes both constant terms exactly equal once
    # divided by geometric mass. Subtract only the nonconstant shape terms.
    bracket = amplitude_per_mass * (correction[0] - correction[1])
    q_born = coupling**2 * np.dot(kernel, bracket * total)
    zero_total = amplitude_per_mass * fsum(shell.mass for shell in shells)
    mean_square_radii = [
        shell.outer**2 * _scaled_shell_moment(shell, 2) for shell in shells
    ]
    delta_mean_square = mean_square_radii[0] - mean_square_radii[1]
    q_smallk_over_k2 = -(16*pi/9) * coupling**2 * amplitude_per_mass * zero_total * delta_mean_square

    # f(0)/M_nominal = amplitude_per_mass * (1 + (M-M_nominal)/M_nominal).
    nominal_corrections = [
        (shell.mass-shell.nominal_mass)/shell.nominal_mass for shell in shells[:2]
    ]
    nominal_q_per_d2 = 4*pi * zero_total * amplitude_per_mass * (
        nominal_corrections[0] - nominal_corrections[1]
    )
    return {
        "formfactor_B": coefficients.tolist(),
        "compact_coefficients": (4*pi*k**2 * zero_total * zero_amplitudes).tolist(),
        "formfactor_f0": zero_amplitudes.tolist(),
        "Q_born": float(q_born),
        "Q_smallk": float(k**2 * q_smallk_over_k2),
        "Q_smallk_over_k2": float(q_smallk_over_k2),
        "Q_nominal_compact": float(coupling**2 * nominal_q_per_d2),
        "Q_nominal_compact_per_d2": float(nominal_q_per_d2),
        "mean_square_radii_m2": mean_square_radii,
        "formfactor_order": order,
    }


def form_factor_case(payload):
    """Evaluate signed Born force and differential references without a field solve."""
    return _form_factors(payload, *_inputs(payload))


def born_case(payload):
    """Return stress and body-force Born coefficients and independent form factors."""
    shells, gamma, k, coupling = _inputs(payload)
    contours = np.asarray(payload["contours"], dtype=float)
    mu = np.asarray(payload["mu"], dtype=float)
    if (contours.ndim != 1 or not len(contours) or not np.isfinite(contours).all()
            or np.any(contours <= 0)):
        raise ValueError("contours must be finite positive vacuum radii")
    for shell in shells:
        if np.any((shell.inner <= contours) & (contours <= shell.outer)):
            raise ValueError("stress contours must lie strictly in vacuum")
    if mu.ndim != 1 or not len(mu) or not np.isfinite(mu).all() or np.any(abs(mu) > 1):
        raise ValueError("mu must be a nonempty list in [-1, 1]")

    lmax = _integer_option(payload, "lmax", 14, 0, 64)
    angular_order = _integer_option(payload, "angular_order", 48, 8)
    born_order = _integer_option(payload, "born_order", 32, 8)
    field = _LayeredBornField(shells, gamma, k, lmax, born_order)
    tensor = np.stack([_tensor1(field, radius, mu) for radius in contours])
    contour_forces = [_contour_force1(field, radius, angular_order) for radius in contours]

    # Shared interfaces have a common field but each shell applies its signed
    # face contribution and its own matter step.
    moments = {0.0: 0.0}
    for radius in sorted({edge for shell in shells for edge in (shell.inner, shell.outer)} - {0.0}):
        moments[radius] = _interface_moment1(field, radius, angular_order)
    coefficients = [
        -0.5 * gamma * shell.density * (moments[shell.outer] - moments[shell.inner])
        for shell in shells
    ]
    return {
        **_form_factors(payload, shells, gamma, k, coupling),
        "tensor1": tensor.tolist(),
        "contour_forces1": contour_forces,
        "body_coefficients": [[0.0, 0.0, value] for value in coefficients],
        "interface_moments1": [[moments[shell.inner], moments[shell.outer]] for shell in shells],
        "diagnostics": {
            "method": "outgoing free Green integral for all unscaled shell potentials",
            "tensor_basis": "Cartesian xyz at phi=0",
            "lmax": lmax,
            "angular_order": angular_order,
            "born_order": born_order,
        },
    }
