"""Level 1 reference evaluator for the DM wind-pressure tensor.

All momenta are dimensionless in Earth-radius units: ``k0`` means
``k0 * R_earth`` and ``xi`` means ``r / R_earth``.  The returned tensor
multipoles are normalized by the vacuum pressure scale ``rho_DM * v0**2``.

The implementation follows the pressure Level 1 notes.  The pure incident
``j_l j_l'`` sector is not summed numerically.  Instead the code computes only
scattered corrections and then adds the analytically resummed vacuum tensor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import eval_legendre, lpmv, spherical_jn, spherical_yn


MAX_SUPPORTED_MULTIPOLE = 5
DEFAULT_SIGMA_RATIO = 1.0 / np.sqrt(2.0)


@dataclass(frozen=True)
class PressureTensorConfig:
    """Configuration for the Level 1 pressure tensor reference evaluator.

    Parameters
    ----------
    xi:
        Evaluation radius in Earth-radius units, ``xi = r / R_earth``.
    L_max:
        Maximum output tensor multipole.  The current Level 1 angular tables
        support ``L <= 5``.
    sigma_ratio:
        Momentum dispersion ratio ``sigma_k / k0``.
    backend:
        ``"dirichlet"`` evaluates a Dirichlet Earth-size sphere at ``xi``.
        ``"no_scatter"`` sets total waves equal to incident waves and returns
        the analytic vacuum tensor.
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
    normalize_by_rho_v0_sq: bool = True
    spin2_x_order: int | None = None
    spin2_mu_order: int | None = None
    spin2_beta_order: int | None = None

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
class PressureTensorMultipoles:
    vacuum_rr: np.ndarray
    vacuum_rtheta: np.ndarray
    vacuum_plus: np.ndarray
    vacuum_minus: np.ndarray
    scattered_rr: np.ndarray
    scattered_rtheta: np.ndarray
    scattered_plus: np.ndarray
    scattered_minus: np.ndarray
    total_rr: np.ndarray
    total_rtheta: np.ndarray
    total_plus: np.ndarray
    total_minus: np.ndarray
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


def pressure_wind_weights_dimensionless(
    y: np.ndarray,
    wy: np.ndarray,
    *,
    max_multipole: int = MAX_SUPPORTED_MULTIPOLE,
    sigma_ratio: float = DEFAULT_SIGMA_RATIO,
    low_y_series_threshold: float = 1.0e-3,
) -> dict[int, np.ndarray]:
    """Return quadrature-ready weights for ``2*pi int dk w_L(k)``.

    The input variable is ``y = k/k0``.  These are the same stable
    dimensionless source weights used by the high-k Level 2 force reference.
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


def vacuum_pressure_multipoles(
    L_max: int = MAX_SUPPORTED_MULTIPOLE,
    sigma_ratio: float = DEFAULT_SIGMA_RATIO,
) -> dict[str, np.ndarray]:
    """Return analytic vacuum multipoles normalized by ``rho_DM * v0**2``."""

    if L_max < 0 or L_max > MAX_SUPPORTED_MULTIPOLE:
        raise ValueError(f"L_max must lie in [0, {MAX_SUPPORTED_MULTIPOLE}].")
    s2 = float(sigma_ratio) ** 2
    out = {name: np.zeros(L_max + 1, dtype=float) for name in ("rr", "rtheta", "plus", "minus")}
    out["rr"][0] = s2 + 1.0 / 3.0
    out["plus"][0] = 2.0 * s2 + 2.0 / 3.0
    if L_max >= 2:
        out["rr"][2] = 2.0 / 3.0
        out["rtheta"][2] = 1.0 / 3.0
        out["plus"][2] = -2.0 / 3.0
        out["minus"][2] = 1.0 / 3.0
    return out


def _legendre_derivative_values(max_l: int, z: np.ndarray) -> np.ndarray:
    values = np.empty((max_l + 1, z.size), dtype=float)
    p = legvander(z, max_l).T
    values[0] = 0.0
    denom = 1.0 - z * z
    for ell in range(1, max_l + 1):
        values[ell] = ell * (p[ell - 1] - z * p[ell]) / denom
    return values


@lru_cache(maxsize=16)
def scalar_coupling_matrices(l_max: int, L_max: int) -> np.ndarray:
    order = max(80, 2 * l_max + L_max + 8)
    z, wz = leggauss(order)
    p = legvander(z, max(l_max, L_max)).T
    C = np.zeros((L_max + 1, l_max + 1, l_max + 1), dtype=float)
    for L in range(L_max + 1):
        weighted = p[: l_max + 1] * (wz * p[L])[None, :]
        C[L] = 0.5 * (2 * L + 1) * (weighted @ p[: l_max + 1].T)
    C[np.abs(C) < 1.0e-13] = 0.0
    return C


def vector_coupling_matrices(C: np.ndarray) -> np.ndarray:
    L_max = C.shape[0] - 1
    l_max = C.shape[1] - 1
    V = np.zeros_like(C)
    ell = np.arange(l_max + 1, dtype=float)
    ell_factor = ell * (ell + 1.0)
    left = ell_factor[:, None]
    right = ell_factor[None, :]
    for L in range(1, L_max + 1):
        V[L] = C[L] * (L * (L + 1.0) + right - left) / (2.0 * L * (L + 1.0))
    V[np.abs(V) < 1.0e-13] = 0.0
    return V


def trace_coupling_matrices(C: np.ndarray) -> np.ndarray:
    L_max = C.shape[0] - 1
    l_max = C.shape[1] - 1
    T = np.zeros_like(C)
    ell = np.arange(l_max + 1, dtype=float)
    ell_factor = ell * (ell + 1.0)
    left = ell_factor[:, None]
    right = ell_factor[None, :]
    for L in range(L_max + 1):
        T[L] = C[L] * (left + right - L * (L + 1.0)) / 2.0
    T[np.abs(T) < 1.0e-13] = 0.0
    return T


@lru_cache(maxsize=8)
def spin2_coupling_matrices(
    l_max: int,
    L_max: int,
    x_order: int | None = None,
    mu_order: int | None = None,
    beta_order: int | None = None,
) -> np.ndarray:
    """Numerically project the Level 1 spin-2 coupling D.

    This is a finite Level 1 table generator.  It uses tensor-product
    quadrature for the projection defining ``D_{ll'L}``.
    """

    D = np.zeros((L_max + 1, l_max + 1, l_max + 1), dtype=float)
    if L_max < 2:
        return D

    nx = x_order or max(48, l_max + L_max + 10)
    nm = mu_order or max(48, l_max + L_max + 10)
    nb = beta_order or max(96, 2 * l_max + 2 * L_max + 8)

    x, wx = leggauss(nx)
    mu, wmu = leggauss(nm)
    beta = (np.arange(nb) + 0.5) * (2.0 * np.pi / nb)
    wb = np.full(nb, 2.0 * np.pi / nb)

    X = x[:, None, None]
    M = mu[None, :, None]
    cosb = np.cos(beta)[None, None, :]
    q = np.sqrt(1.0 - X * X)
    s = np.sqrt(1.0 - M * M)
    nu = M * X + s * q * cosb
    nu_theta = M * q * cosb - s * X
    nu_phi_sq = q * q * (1.0 - cosb * cosb)
    spin2_kernel_factor = nu_theta * nu_theta - nu_phi_sq

    flat_nu = nu.reshape(-1)
    dP = _legendre_derivative_values(l_max, flat_nu)

    wx3 = wx[:, None, None]
    wm3 = wmu[None, :, None]
    wb3 = wb[None, None, :]
    base_weight = (wx3 * wm3 * wb3 * spin2_kernel_factor).reshape(-1)

    p_x = legvander(x, L_max).T
    p2_mu = np.vstack([lpmv(2, L, mu) if L >= 2 else np.zeros_like(mu) for L in range(L_max + 1)])

    for L in range(2, L_max + 1):
        norm_mu = 2.0 * math.factorial(L + 2) / ((2 * L + 1) * math.factorial(L - 2))
        projection = ((2 * L + 1) / 2.0) / norm_mu / (2.0 * np.pi)
        angular_weight = (p_x[L][:, None, None] * p2_mu[L][None, :, None]).reshape(nx * nm, 1)
        weight = projection * base_weight * np.repeat(angular_weight, nb, axis=1).reshape(-1)
        D[L] = (dP * weight[None, :]) @ dP.T

    D[np.abs(D) < 1.0e-11] = 0.0
    return D


def angular_coupling_tables(
    l_max: int,
    L_max: int,
    *,
    spin2_x_order: int | None = None,
    spin2_mu_order: int | None = None,
    spin2_beta_order: int | None = None,
) -> dict[str, np.ndarray]:
    C = scalar_coupling_matrices(l_max, L_max)
    return {
        "C": C,
        "V": vector_coupling_matrices(C),
        "T": trace_coupling_matrices(C),
        "D": spin2_coupling_matrices(l_max, L_max, spin2_x_order, spin2_mu_order, spin2_beta_order),
    }


def _active_order_mask(order: int, k: np.ndarray, buffer_scale: float, buffer_offset: float) -> np.ndarray:
    if order == 0:
        return np.ones_like(k, dtype=bool)
    buffer = buffer_scale * np.power(k, 1.0 / 3.0) + buffer_offset
    return order <= k + buffer


def radial_wave_table(k: np.ndarray, config: PressureTensorConfig, l_max: int) -> dict[str, np.ndarray | int]:
    """Build total and incident ``A`` and ``R`` tables at ``xi``."""

    k = np.asarray(k, dtype=float)
    xi = float(config.xi)
    z = k * xi
    shape = (l_max + 1, k.size)
    incident_A = np.zeros(shape, dtype=np.complex128)
    incident_R = np.zeros(shape, dtype=np.complex128)
    total_A = np.zeros(shape, dtype=np.complex128)
    total_R = np.zeros(shape, dtype=np.complex128)
    active_count = 0

    for ell in range(l_max + 1):
        j_eval = spherical_jn(ell, z)
        dj_eval = k * spherical_jn(ell, z, derivative=True)
        incident_A[ell] = j_eval / xi
        incident_R[ell] = dj_eval

        if config.backend == "no_scatter":
            total_A[ell] = incident_A[ell]
            total_R[ell] = incident_R[ell]
            active_count += k.size
            continue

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
        total_A[ell, active_idx] = incident_A[ell, active_idx] + scatter_F[good] / xi
        total_R[ell, active_idx] = incident_R[ell, active_idx] + scatter_R[good]
        active_count += int(np.count_nonzero(good))

    return {
        "total_A": total_A,
        "incident_A": incident_A,
        "total_R": total_R,
        "incident_R": incident_R,
        "active_mode_count": active_count,
    }


def correction_pair(
    total_left: np.ndarray,
    total_right: np.ndarray,
    incident_left: np.ndarray,
    incident_right: np.ndarray,
) -> np.ndarray:
    return total_left * np.conjugate(total_right) - incident_left * np.conjugate(incident_right)


def _accumulate_scattered(
    k0: float,
    weights_by_L: dict[int, np.ndarray],
    table: dict[str, np.ndarray | int],
    couplings: dict[str, np.ndarray],
    L_max: int,
) -> dict[str, np.ndarray]:
    total_A = table["total_A"]
    incident_A = table["incident_A"]
    total_R = table["total_R"]
    incident_R = table["incident_R"]
    l_max = total_A.shape[0] - 1

    out = {name: np.zeros(L_max + 1, dtype=float) for name in ("rr", "rtheta", "plus", "minus")}
    pressure_norm = k0 * k0

    for ell in range(l_max + 1):
        for ellp in range(l_max + 1):
            dRR = correction_pair(total_R[ell], total_R[ellp], incident_R[ell], incident_R[ellp])
            dRA = correction_pair(total_R[ell], total_A[ellp], incident_R[ell], incident_A[ellp])
            dAA = correction_pair(total_A[ell], total_A[ellp], incident_A[ell], incident_A[ellp])
            if not (np.any(dRR) or np.any(dRA) or np.any(dAA)):
                continue

            S = (2 * ell + 1) * (2 * ellp + 1) * (1j ** (ell - ellp))
            for L in range(L_max + 1):
                weight = weights_by_L[L]
                C = couplings["C"][L, ell, ellp]
                V = couplings["V"][L, ell, ellp]
                T = couplings["T"][L, ell, ellp]
                D = couplings["D"][L, ell, ellp]
                if C:
                    out["rr"][L] += float(np.dot(weight, np.real(S * C * dRR))) / pressure_norm
                if V:
                    out["rtheta"][L] += float(np.dot(weight, np.real(S * V * dRA))) / pressure_norm
                if T:
                    out["plus"][L] += float(np.dot(weight, np.real(S * T * dAA))) / pressure_norm
                if D:
                    out["minus"][L] += float(np.dot(weight, np.real(S * D * dAA))) / pressure_norm

    return out


def evaluate_pressure_tensor_multipoles(
    k0: float,
    config: PressureTensorConfig = PressureTensorConfig(),
) -> PressureTensorMultipoles:
    """Evaluate pressure tensor multipoles for dimensionless ``k0 R_earth``."""

    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    if not config.normalize_by_rho_v0_sq:
        raise NotImplementedError("Only rho_DM*v0^2-normalized output is implemented.")

    L_max = config.L_max
    vacuum = vacuum_pressure_multipoles(L_max, config.sigma_ratio)

    if config.backend == "no_scatter":
        zeros = {name: np.zeros(L_max + 1, dtype=float) for name in ("rr", "rtheta", "plus", "minus")}
        metadata = {
            "k0R_earth": float(k0),
            "xi": float(config.xi),
            "backend": config.backend,
            "normalization": "rho_DM * v0^2",
            "incident_sector": "analytic_vacuum_addback",
        }
        return PressureTensorMultipoles(
            vacuum["rr"],
            vacuum["rtheta"],
            vacuum["plus"],
            vacuum["minus"],
            zeros["rr"],
            zeros["rtheta"],
            zeros["plus"],
            zeros["minus"],
            vacuum["rr"].copy(),
            vacuum["rtheta"].copy(),
            vacuum["plus"].copy(),
            vacuum["minus"].copy(),
            metadata,
        )

    nk = config.nk or 160
    l_sum_max = config.l_sum_max if config.l_sum_max is not None else default_l_sum_max(k0, L_max)
    y, wy = gauss_legendre_y_grid(nk, config.y_max)
    k = k0 * y
    weights_by_L = pressure_wind_weights_dimensionless(
        y,
        wy,
        max_multipole=L_max,
        sigma_ratio=config.sigma_ratio,
        low_y_series_threshold=config.low_y_series_threshold,
    )
    table = radial_wave_table(k, config, l_sum_max)
    couplings = angular_coupling_tables(
        l_sum_max,
        L_max,
        spin2_x_order=config.spin2_x_order,
        spin2_mu_order=config.spin2_mu_order,
        spin2_beta_order=config.spin2_beta_order,
    )
    scattered = _accumulate_scattered(k0, weights_by_L, table, couplings, L_max)

    total_rr = vacuum["rr"] + scattered["rr"]
    total_rtheta = vacuum["rtheta"] + scattered["rtheta"]
    total_plus = vacuum["plus"] + scattered["plus"]
    total_minus = vacuum["minus"] + scattered["minus"]
    metadata = {
        "k0R_earth": float(k0),
        "xi": float(config.xi),
        "backend": config.backend,
        "nk": int(nk),
        "y_max": float(config.y_max),
        "l_sum_max": int(l_sum_max),
        "active_mode_count": int(table["active_mode_count"]),
        "normalization": "rho_DM * v0^2",
        "incident_sector": "analytic_vacuum_addback",
        "R_convention": "R = R_earth; xi = r/R_earth",
    }
    return PressureTensorMultipoles(
        vacuum["rr"],
        vacuum["rtheta"],
        vacuum["plus"],
        vacuum["minus"],
        scattered["rr"],
        scattered["rtheta"],
        scattered["plus"],
        scattered["minus"],
        total_rr,
        total_rtheta,
        total_plus,
        total_minus,
        metadata,
    )


def _associated_p1(L: int, mu: np.ndarray) -> np.ndarray:
    if L < 1:
        return np.zeros_like(mu, dtype=float)
    return np.asarray(lpmv(1, L, mu), dtype=float)


def _associated_p2(L: int, mu: np.ndarray) -> np.ndarray:
    if L < 2:
        return np.zeros_like(mu, dtype=float)
    return np.asarray(lpmv(2, L, mu), dtype=float)


def _sum_basis(coefficients: np.ndarray, mu: np.ndarray, basis: str) -> np.ndarray:
    total = np.zeros_like(mu, dtype=float)
    for L, coefficient in enumerate(coefficients):
        if coefficient == 0.0:
            continue
        if basis == "scalar":
            total += coefficient * eval_legendre(L, mu)
        elif basis == "p1":
            total += coefficient * _associated_p1(L, mu)
        elif basis == "p2":
            total += coefficient * _associated_p2(L, mu)
        else:
            raise ValueError(basis)
    return total


def evaluate_tensor_at_mu(
    multipoles: PressureTensorMultipoles,
    mu: np.ndarray | float,
    *,
    which: Literal["total", "vacuum", "scattered"] = "total",
) -> dict[str, np.ndarray]:
    """Reconstruct tensor components at ``mu = cos(theta_r)``."""

    mu_array = np.asarray(mu, dtype=float)
    if np.any(mu_array < -1.0) or np.any(mu_array > 1.0):
        raise ValueError("mu must lie in [-1, 1].")

    prefix = {
        "total": "total",
        "vacuum": "vacuum",
        "scattered": "scattered",
    }[which]
    rr_coeff = getattr(multipoles, f"{prefix}_rr")
    rtheta_coeff = getattr(multipoles, f"{prefix}_rtheta")
    plus_coeff = getattr(multipoles, f"{prefix}_plus")
    minus_coeff = getattr(multipoles, f"{prefix}_minus")

    rr = _sum_basis(rr_coeff, mu_array, "scalar")
    rtheta = _sum_basis(rtheta_coeff, mu_array, "p1")
    plus = _sum_basis(plus_coeff, mu_array, "scalar")
    minus = _sum_basis(minus_coeff, mu_array, "p2")
    zeros = np.zeros_like(mu_array, dtype=float)
    return {
        "rr": rr,
        "rtheta": rtheta,
        "thetatheta": 0.5 * (plus + minus),
        "phiphi": 0.5 * (plus - minus),
        "plus": plus,
        "minus": minus,
        "rphi": zeros,
        "thetaphi": zeros,
    }
