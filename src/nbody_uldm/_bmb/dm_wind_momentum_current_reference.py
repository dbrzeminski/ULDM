"""Level 1 reference evaluator for DM wind momentum-current multipoles.

All momenta are dimensionless in Earth-radius units: ``k0`` means
``k0 * R_earth`` and ``xi`` means ``r / R_earth``.  The returned current
multipoles are normalized by the vacuum first-moment scale ``rho_DM * v0``.

The implementation follows the Level 1 current note
``dm_wind_momentum_current_multipoles``.  The pure incident ``j_l`` sector is
not summed numerically in the public evaluator.  Instead the code computes only
scattered corrections and then adds the analytically resummed vacuum current.
The quadrature, active partial-wave cutoff, and correction-addback layout mirror
the pressure-tensor and high-k phase-shift/Riccati reference workflows.

Conventions:

* The evaluated object is ``J^a = <dot(phi) D_a phi>``.  The final sign that
  relates this object to a chosen mixed-index ``T^{0a}`` convention remains an
  explicit physics convention outside this file.
* ``D_theta`` is the orthonormal spherical derivative ``r^{-1} d/dtheta``.
* ``P_L^1(mu)`` uses SciPy's Condon-Shortley convention, matching
  ``d_theta P_L(cos(theta))``; in particular ``P_1^1 = -sqrt(1 - mu^2)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import eval_legendre, lpmv, spherical_jn, spherical_yn


MAX_SUPPORTED_MULTIPOLE = 5
DEFAULT_SIGMA_RATIO = 1.0 / np.sqrt(2.0)


@dataclass(frozen=True)
class MomentumCurrentConfig:
    """Configuration for the Level 1 momentum-current reference evaluator.

    Parameters
    ----------
    xi:
        Evaluation radius in Earth-radius units, ``xi = r / R_earth``.
    L_max:
        Maximum output current multipole.  The current Level 1 angular tables
        support ``L <= 5``.
    sigma_ratio:
        Momentum dispersion ratio ``sigma_k / k0`` for the boosted
        Maxwell-Boltzmann source.
    backend:
        ``"dirichlet"`` evaluates a Dirichlet Earth-size sphere at ``xi``.
        ``"no_scatter"`` returns the analytic vacuum current.
    """

    xi: float = 1.1
    L_max: int = MAX_SUPPORTED_MULTIPOLE
    sigma_ratio: float = DEFAULT_SIGMA_RATIO
    y_max: float = 4.0
    nk: int | None = 160
    l_sum_max: int | None = None
    buffer_scale: float = 10.0
    buffer_offset: float = 3.0
    low_y_series_threshold: float = 1.0e-3
    backend: Literal["dirichlet", "no_scatter"] = "dirichlet"
    quadrature_backend: Literal["legendre"] = "legendre"
    normalize_by_rho_v0: bool = True

    def __post_init__(self) -> None:
        if self.xi <= 1.0:
            raise ValueError("xi must be greater than 1 for exterior evaluation.")
        if self.L_max < 0 or self.L_max > MAX_SUPPORTED_MULTIPOLE:
            raise ValueError(f"L_max must lie in [0, {MAX_SUPPORTED_MULTIPOLE}].")
        if self.sigma_ratio <= 0.0:
            raise ValueError("sigma_ratio must be positive.")
        if self.y_max <= 0.0:
            raise ValueError("y_max must be positive.")
        if self.nk is not None and self.nk < 4:
            raise ValueError("nk must be at least 4.")
        if self.l_sum_max is not None and self.l_sum_max < 0:
            raise ValueError("l_sum_max must be nonnegative.")
        if self.buffer_scale < 0.0 or self.buffer_offset < 0.0:
            raise ValueError("buffer parameters must be nonnegative.")
        if self.low_y_series_threshold <= 0.0:
            raise ValueError("low_y_series_threshold must be positive.")


@dataclass
class MomentumCurrentMultipoles:
    """Current multipoles normalized by ``rho_DM * v0``."""

    vacuum_r: np.ndarray
    vacuum_theta: np.ndarray
    scattered_r: np.ndarray
    scattered_theta: np.ndarray
    total_r: np.ndarray
    total_theta: np.ndarray
    metadata: dict[str, object] = field(default_factory=dict)


def default_l_sum_max(k0: float, L_max: int = MAX_SUPPORTED_MULTIPOLE) -> int:
    """Riccati V3b wave-table ceiling for the standard y_max=4 momentum grid."""
    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    return max(int(4.0 * k0 + 3.0), L_max)


def gauss_legendre_y_grid(nk: int, y_max: float) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = leggauss(nk)
    y = 0.5 * (nodes + 1.0) * y_max
    wy = 0.5 * y_max * weights
    return y, wy


def _series_from_coefficients(u: np.ndarray, terms: tuple[tuple[int, float], ...]) -> np.ndarray:
    total = np.zeros_like(u)
    for power, coefficient in terms:
        total = total + coefficient * np.power(u, power)
    return total


def _sinhc(u: np.ndarray) -> np.ndarray:
    out = np.empty_like(u)
    small = np.abs(u) < 1.0e-4
    u2 = u * u
    out[small] = 1.0 + u2[small] / 6.0 + u2[small] * u2[small] / 120.0
    out[~small] = np.sinh(u[~small]) / u[~small]
    return out


_LOW_U_SERIES = {
    0: ((2, 2.0), (4, 1.0 / 3.0), (6, 1.0 / 60.0), (8, 1.0 / 2520.0), (10, 1.0 / 181440.0)),
    1: ((3, 2.0 / 3.0), (5, 1.0 / 15.0), (7, 1.0 / 420.0), (9, 1.0 / 22680.0)),
    2: ((4, 2.0 / 15.0), (6, 1.0 / 105.0), (8, 1.0 / 3780.0), (10, 1.0 / 249480.0)),
    3: ((5, 2.0 / 105.0), (7, 1.0 / 945.0), (9, 1.0 / 41580.0), (11, 1.0 / 3243240.0)),
    4: ((6, 2.0 / 945.0), (8, 1.0 / 10395.0), (10, 1.0 / 540540.0), (12, 1.0 / 48648600.0)),
    5: ((7, 2.0 / 10395.0), (9, 1.0 / 135135.0), (11, 1.0 / 8108100.0), (13, 1.0 / 827026200.0)),
}


def wind_weights_dimensionless(
    y: np.ndarray,
    wy: np.ndarray,
    *,
    max_multipole: int = MAX_SUPPORTED_MULTIPOLE,
    sigma_ratio: float = DEFAULT_SIGMA_RATIO,
    low_y_series_threshold: float = 1.0e-3,
) -> dict[int, np.ndarray]:
    """Return quadrature-ready boosted-Maxwell weights.

    The input variable is ``y = k/k0``.  These are the same dimensionless
    source weights used by the pressure tensor reference.  They include the
    azimuthal ``2*pi`` factor, so the angular coupling tables below store the
    coefficients after dividing the beta-integrated kernels by ``2*pi``.
    """

    if max_multipole < 0 or max_multipole > MAX_SUPPORTED_MULTIPOLE:
        raise ValueError(f"max_multipole must lie in [0, {MAX_SUPPORTED_MULTIPOLE}].")
    y = np.asarray(y, dtype=float)
    wy = np.asarray(wy, dtype=float)
    if y.shape != wy.shape:
        raise ValueError("y and wy must have the same shape.")
    if np.any(y <= 0.0):
        raise ValueError("all y nodes must be positive.")

    s = float(sigma_ratio)
    s2 = s * s
    prefactor = (2.0 * np.pi) ** -0.5 / s
    base = np.exp(-0.5 * (y * y + 1.0) / s2)
    u = y / s2
    sinh_u = np.sinh(u)
    cosh_u = np.cosh(u)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        density_by_l = {
            0: prefactor * base * 2.0 * s2 * u * sinh_u,
            1: prefactor * base * 2.0 * s2 * (u * cosh_u - sinh_u),
            2: prefactor * base * 2.0 * s2 * ((u * u + 3.0) * _sinhc(u) - 3.0 * cosh_u),
            3: prefactor
            * base
            * 2.0
            * s2
            * (u * cosh_u - 6.0 * sinh_u + 15.0 * cosh_u / u - 15.0 * sinh_u / (u * u)),
            4: prefactor
            * base
            * s2
            * (
                2.0 * u * sinh_u
                - 20.0 * cosh_u
                + 90.0 * sinh_u / u
                - 210.0 * cosh_u / (u * u)
                + 210.0 * sinh_u / (u * u * u)
            ),
            5: prefactor
            * base
            * s2
            * (
                2.0 * u * cosh_u
                - 30.0 * sinh_u
                + 210.0 * cosh_u / u
                - 840.0 * sinh_u / (u * u)
                + 1890.0 * cosh_u / (u * u * u)
                - 1890.0 * sinh_u / (u * u * u * u)
            ),
        }

    small = np.abs(u) < low_y_series_threshold
    if np.any(small):
        u_small = u[small]
        for ell, terms in _LOW_U_SERIES.items():
            if ell <= max_multipole:
                density_by_l[ell][small] = prefactor * base[small] * s2 * _series_from_coefficients(
                    u_small,
                    terms,
                )

    return {ell: wy * density_by_l[ell] for ell in range(max_multipole + 1)}


def vacuum_current_multipoles(L_max: int = MAX_SUPPORTED_MULTIPOLE) -> dict[str, np.ndarray]:
    """Return analytic vacuum current multipoles normalized by ``rho_DM * v0``."""

    if L_max < 0 or L_max > MAX_SUPPORTED_MULTIPOLE:
        raise ValueError(f"L_max must lie in [0, {MAX_SUPPORTED_MULTIPOLE}].")
    out = {name: np.zeros(L_max + 1, dtype=float) for name in ("r", "theta")}
    if L_max >= 1:
        out["r"][1] = 1.0
        out["theta"][1] = 1.0
    return out


@lru_cache(maxsize=16)
def radial_coupling_matrices(l_max: int, L_max: int) -> np.ndarray:
    """Return ``C^r_{ell ell' L}`` for ``P_ell P_ell'`` products."""

    order = max(80, 2 * l_max + L_max + 8)
    z, wz = leggauss(order)
    p = legvander(z, max(l_max, L_max)).T
    C = np.zeros((L_max + 1, l_max + 1, l_max + 1), dtype=float)
    for L in range(L_max + 1):
        weighted = p[: l_max + 1] * (wz * p[L])[None, :]
        C[L] = 0.5 * (2 * L + 1) * (weighted @ p[: l_max + 1].T)
    C[np.abs(C) < 1.0e-13] = 0.0
    return C


def theta_coupling_matrices(Cr: np.ndarray) -> np.ndarray:
    """Return ``C^theta_{ell ell' L}`` for ``P_ell d_theta P_ell'``.

    This is the same finite angular identity used for the pressure vector
    coupling, but here the asymmetry is essential: the derivative acts only on
    the primed partial-wave leg.
    """

    L_max = Cr.shape[0] - 1
    l_max = Cr.shape[1] - 1
    Ctheta = np.zeros_like(Cr)
    ell = np.arange(l_max + 1, dtype=float)
    ell_factor = ell * (ell + 1.0)
    left = ell_factor[:, None]
    right = ell_factor[None, :]
    for L in range(1, L_max + 1):
        Ctheta[L] = Cr[L] * (L * (L + 1.0) + right - left) / (2.0 * L * (L + 1.0))
    Ctheta[np.abs(Ctheta) < 1.0e-13] = 0.0
    return Ctheta


def angular_coupling_tables(l_max: int, L_max: int) -> dict[str, np.ndarray]:
    Cr = radial_coupling_matrices(l_max, L_max)
    return {
        "Cr": Cr,
        "Ctheta": theta_coupling_matrices(Cr),
    }


def _active_order_mask(order: int, k: np.ndarray, buffer_scale: float, buffer_offset: float) -> np.ndarray:
    if order == 0:
        return np.ones_like(k, dtype=bool)
    buffer = buffer_scale * np.power(k, 1.0 / 3.0) + buffer_offset
    return order <= k + buffer


def radial_wave_table(k: np.ndarray, config: MomentumCurrentConfig, l_max: int) -> dict[str, np.ndarray | int]:
    """Build total and incident ``F``, ``A=F/xi``, and ``R=dF/dxi`` tables."""

    k = np.asarray(k, dtype=float)
    xi = float(config.xi)
    z = k * xi
    shape = (l_max + 1, k.size)
    incident_F = np.zeros(shape, dtype=np.complex128)
    incident_A = np.zeros(shape, dtype=np.complex128)
    incident_R = np.zeros(shape, dtype=np.complex128)
    total_F = np.zeros(shape, dtype=np.complex128)
    total_A = np.zeros(shape, dtype=np.complex128)
    total_R = np.zeros(shape, dtype=np.complex128)
    active_count = 0

    for ell in range(l_max + 1):
        j_eval = spherical_jn(ell, z)
        dj_eval = k * spherical_jn(ell, z, derivative=True)
        incident_F[ell] = j_eval
        incident_A[ell] = j_eval / xi
        incident_R[ell] = dj_eval

        if config.backend == "no_scatter":
            total_F[ell] = incident_F[ell]
            total_A[ell] = incident_A[ell]
            total_R[ell] = incident_R[ell]
            active_count += k.size
            continue

        total_F[ell] = incident_F[ell]
        total_A[ell] = incident_A[ell]
        total_R[ell] = incident_R[ell]
        active = _active_order_mask(ell, k, config.buffer_scale, config.buffer_offset)
        if not np.any(active):
            continue

        ka = k[active]
        za = z[active]
        boundary_h = spherical_jn(ell, ka) + 1j * spherical_yn(ell, ka)
        eval_h = spherical_jn(ell, za) + 1j * spherical_yn(ell, za)
        eval_hp = spherical_jn(ell, za, derivative=True) + 1j * spherical_yn(ell, za, derivative=True)
        scatter_F = -spherical_jn(ell, ka) * eval_h / boundary_h
        scatter_R = -spherical_jn(ell, ka) * ka * eval_hp / boundary_h

        good = np.isfinite(scatter_F) & np.isfinite(scatter_R)
        active_idx = np.flatnonzero(active)[good]
        total_F[ell, active_idx] = incident_F[ell, active_idx] + scatter_F[good]
        total_A[ell, active_idx] = total_F[ell, active_idx] / xi
        total_R[ell, active_idx] = incident_R[ell, active_idx] + scatter_R[good]
        active_count += int(np.count_nonzero(good))

    return {
        "total_F": total_F,
        "incident_F": incident_F,
        "total_A": total_A,
        "incident_A": incident_A,
        "total_R": total_R,
        "incident_R": incident_R,
        "active_mode_count": active_count,
    }


def current_correction_bilinear(
    total_left: np.ndarray,
    total_right: np.ndarray,
    incident_left: np.ndarray,
    incident_right: np.ndarray,
) -> np.ndarray:
    """Return ``total_left^* total_right - incident_left^* incident_right``."""

    return np.conjugate(total_left) * total_right - np.conjugate(incident_left) * incident_right


def _accumulate_scattered(
    k0: float,
    weights_by_L: dict[int, np.ndarray],
    table: dict[str, np.ndarray | int],
    couplings: dict[str, np.ndarray],
    L_max: int,
) -> dict[str, np.ndarray]:
    total_F = table["total_F"]
    incident_F = table["incident_F"]
    total_A = table["total_A"]
    incident_A = table["incident_A"]
    total_R = table["total_R"]
    incident_R = table["incident_R"]
    l_max = total_F.shape[0] - 1

    out = {name: np.zeros(L_max + 1, dtype=float) for name in ("r", "theta")}
    current_norm = k0

    for ell in range(l_max + 1):
        for ellp in range(l_max + 1):
            dFR = current_correction_bilinear(total_F[ell], total_R[ellp], incident_F[ell], incident_R[ellp])
            dFA = current_correction_bilinear(total_F[ell], total_A[ellp], incident_F[ell], incident_A[ellp])
            if not (np.any(dFR) or np.any(dFA)):
                continue

            S = (2 * ell + 1) * (2 * ellp + 1) * (1j ** (ellp - ell))
            for L in range(L_max + 1):
                weight = weights_by_L[L]
                Cr = couplings["Cr"][L, ell, ellp]
                Ctheta = couplings["Ctheta"][L, ell, ellp]
                if Cr:
                    out["r"][L] += float(np.dot(weight, np.imag(S * Cr * dFR))) / current_norm
                if Ctheta:
                    out["theta"][L] += float(np.dot(weight, np.imag(S * Ctheta * dFA))) / current_norm

    return out


def evaluate_momentum_current_multipoles(
    k0: float,
    config: MomentumCurrentConfig = MomentumCurrentConfig(),
) -> MomentumCurrentMultipoles:
    """Evaluate current multipoles for dimensionless ``k0 R_earth``."""

    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    if not config.normalize_by_rho_v0:
        raise NotImplementedError("Only rho_DM*v0-normalized output is implemented.")

    L_max = config.L_max
    vacuum = vacuum_current_multipoles(L_max)

    if config.backend == "no_scatter":
        zeros = {name: np.zeros(L_max + 1, dtype=float) for name in ("r", "theta")}
        metadata = {
            "k0R_earth": float(k0),
            "xi": float(config.xi),
            "backend": config.backend,
            "normalization": "rho_DM * v0",
            "incident_sector": "analytic_vacuum_addback",
            "current_definition": "J^a = <dot(phi) D_a phi>",
            "T0a_sign_factor": "not fixed here",
        }
        return MomentumCurrentMultipoles(
            vacuum["r"],
            vacuum["theta"],
            zeros["r"],
            zeros["theta"],
            vacuum["r"].copy(),
            vacuum["theta"].copy(),
            metadata,
        )

    nk = config.nk or 160
    l_sum_max = config.l_sum_max if config.l_sum_max is not None else default_l_sum_max(k0, L_max)
    y, wy = gauss_legendre_y_grid(nk, config.y_max)
    k = k0 * y
    weights_by_L = wind_weights_dimensionless(
        y,
        wy,
        max_multipole=L_max,
        sigma_ratio=config.sigma_ratio,
        low_y_series_threshold=config.low_y_series_threshold,
    )
    table = radial_wave_table(k, config, l_sum_max)
    couplings = angular_coupling_tables(l_sum_max, L_max)
    scattered = _accumulate_scattered(k0, weights_by_L, table, couplings, L_max)

    total_r = vacuum["r"] + scattered["r"]
    total_theta = vacuum["theta"] + scattered["theta"]
    metadata = {
        "k0R_earth": float(k0),
        "xi": float(config.xi),
        "backend": config.backend,
        "nk": int(nk),
        "y_max": float(config.y_max),
        "l_sum_max": int(l_sum_max),
        "active_mode_count": int(table["active_mode_count"]),
        "normalization": "rho_DM * v0",
        "incident_sector": "analytic_vacuum_addback",
        "current_definition": "J^a = <dot(phi) D_a phi>",
        "T0a_sign_factor": "not fixed here",
        "basis": "J^r on P_L(mu), J^theta on P_L^1(mu)",
        "associated_legendre": "P_1^1(mu) = -sqrt(1 - mu^2)",
        "R_convention": "R = R_earth; xi = r/R_earth",
    }
    return MomentumCurrentMultipoles(
        vacuum["r"],
        vacuum["theta"],
        scattered["r"],
        scattered["theta"],
        total_r,
        total_theta,
        metadata,
    )


def _associated_p1(L: int, mu: np.ndarray) -> np.ndarray:
    if L < 1:
        return np.zeros_like(mu, dtype=float)
    return np.asarray(lpmv(1, L, mu), dtype=float)


def _sum_basis(coefficients: np.ndarray, mu: np.ndarray, basis: str) -> np.ndarray:
    total = np.zeros_like(mu, dtype=float)
    for L, coefficient in enumerate(coefficients):
        if coefficient == 0.0:
            continue
        if basis == "scalar":
            total += coefficient * eval_legendre(L, mu)
        elif basis == "p1":
            total += coefficient * _associated_p1(L, mu)
        else:
            raise ValueError(basis)
    return total


def evaluate_current_at_mu(
    multipoles: MomentumCurrentMultipoles,
    mu: np.ndarray | float,
    *,
    which: Literal["total", "vacuum", "scattered"] = "total",
) -> dict[str, np.ndarray]:
    """Reconstruct current components at ``mu = cos(theta_r)``."""

    mu_array = np.asarray(mu, dtype=float)
    if np.any(mu_array < -1.0) or np.any(mu_array > 1.0):
        raise ValueError("mu must lie in [-1, 1].")

    prefix = {
        "total": "total",
        "vacuum": "vacuum",
        "scattered": "scattered",
    }[which]
    r_coeff = getattr(multipoles, f"{prefix}_r")
    theta_coeff = getattr(multipoles, f"{prefix}_theta")

    zeros = np.zeros_like(mu_array, dtype=float)
    return {
        "r": _sum_basis(r_coeff, mu_array, "scalar"),
        "theta": _sum_basis(theta_coeff, mu_array, "p1"),
        "phi": zeros,
    }
