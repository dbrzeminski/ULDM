"""Momentum quadrature for a shifted isotropic Gaussian."""

from dataclasses import dataclass
from math import isfinite, log, pi, sqrt
from numbers import Integral

import numpy as np
from scipy.special import ive

from .high_k_phase_shift_riccati_v3b import gauss_legendre_y_grid


@dataclass(frozen=True)
class BMBQuadrature:
    """Speed nodes, radial weights, and Gaussian angular weights indexed by L."""

    y: np.ndarray
    radial_weights: np.ndarray
    weights: dict[int, np.ndarray]
    metadata: dict

    def wave_numbers(self, k0):
        """Return the physical wave numbers in the same order as the nodes."""
        k0 = float(k0)
        if not isfinite(k0) or k0 <= 0.0:
            raise ValueError("k0 must be positive and finite")
        with np.errstate(over="ignore", under="ignore"):
            k = k0 * self.y
        if not np.all(np.isfinite(k) & (k > 0.0)):
            raise ValueError("The momentum quadrature is outside the wave-number range")
        return k


def bmb_quadrature(*, nk=128, sigma_ratio=1/sqrt(2), y_max=4., L_max=1,
                   quadrature_backend="auto", panel_order=64):
    """Integrate the shifted Gaussian against P_L of the incident polar cosine.

    The returned weights include the radial quadrature and full solid angle.
    The dimensionless speed y=k/k0 ranges from 0 to y_max, and sigma_ratio is
    the one-dimensional dispersion divided by the mean propagation speed.
    A finite interval is integrated without renormalizing to the enclosed mass.
    """
    if not (isfinite(sigma_ratio) and sigma_ratio > 0.0
            and isfinite(y_max) and y_max > 0.0):
        raise ValueError("Require finite positive sigma_ratio and y_max")
    if isinstance(nk, bool) or not isinstance(nk, Integral) or nk < 2:
        raise ValueError("nk must be an integer >=2")
    if isinstance(L_max, bool) or not isinstance(L_max, Integral) or L_max < 0:
        raise ValueError("L_max must be a nonnegative integer")
    if isinstance(panel_order, bool) or not isinstance(panel_order, Integral) or panel_order < 2:
        raise ValueError("panel_order must be an integer >=2")
    if quadrature_backend is None:
        quadrature_backend = "auto"
    if quadrature_backend == "legendre":
        quadrature_backend = "numpy"
    y, wy, backend = gauss_legendre_y_grid(
        int(nk), y_max, quadrature_backend=quadrature_backend, panel_order=int(panel_order)
    )

    # Angular integration gives a modified spherical Bessel function. Its
    # exponential cancels all but (y-1)^2 in the Gaussian exponent.
    sigma = sigma_ratio
    with np.errstate(over="ignore", under="ignore"):
        u = (y / sigma) / sigma
    if not np.all(np.isfinite(u) & (u > 0.0)):
        raise FloatingPointError("BMB dispersion and nodes exceed floating-point range")
    log_prefactor = (
        log(sqrt(2 / pi)) + 2 * np.log(y) - 3 * log(sigma)
        - 0.5 * ((y - 1.0) / sigma)**2 + 0.5 * (log(pi / 2) - np.log(u))
        + np.log(wy)
    )
    weights = {}
    for degree in range(L_max + 1):
        with np.errstate(divide="ignore", under="ignore"):
            weights[degree] = np.exp(log_prefactor + np.log(ive(degree + 0.5, u)))
        if not np.isfinite(weights[degree]).all():
            raise FloatingPointError("BMB source weights could not be evaluated")

    return BMBQuadrature(y, wy, weights, {
        "nk": int(nk), "sigma_ratio": float(sigma_ratio), "y_max": float(y_max),
        "L_max": int(L_max), "quadrature_backend": backend, "panel_order": int(panel_order),
    })
