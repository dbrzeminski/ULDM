"""Compact Born wind force moment extracted from the Level 2 scan notebook."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from . import dm_wind_momentum_current_optimized as current_opt
from . import dm_wind_momentum_current_reference as current_ref

MomentumCurrentConfig = current_ref.MomentumCurrentConfig
L_MAX = 5
BASE_CONFIG = current_opt.MomentumCurrentConfig(
    xi=1.1,
    L_max=L_MAX,
    sigma_ratio=1.0 / math.sqrt(2.0),
    nk=160,
)

@dataclass
class ThinBornForceMultipoles:
    """Thin-Born force coefficients normalized by rho_DM * v0^2 * sigma_star."""

    vacuum_r: np.ndarray
    vacuum_theta: np.ndarray
    scattered_r: np.ndarray
    scattered_theta: np.ndarray
    total_r: np.ndarray
    total_theta: np.ndarray
    metadata: dict[str, object] = field(default_factory=dict)


def compact_born_response(k: np.ndarray) -> np.ndarray:
    """Constant compact-Born response, s(k)=1."""

    return np.ones_like(np.asarray(k, dtype=float))


def _response_values(response_weight: Callable[[np.ndarray], np.ndarray], k: np.ndarray) -> np.ndarray:
    values = np.asarray(response_weight(k), dtype=float)
    if values.shape == ():
        values = np.full_like(k, float(values))
    if values.shape != k.shape:
        raise ValueError("response_weight(k) must return a scalar or an array with k.shape")
    if not np.all(np.isfinite(values)):
        raise ValueError("response weights must be finite")
    return values


def _force_vacuum_multipoles(y: np.ndarray, force_weights_by_L: dict[int, np.ndarray], L_max: int) -> dict[str, np.ndarray]:
    """Analytic no-scatter addback for the force moment.

    The current addback is q_1=1 because its incident radial integrand is
    y*w_1.  The force moment has one extra y*s(k0*y), so for constant
    response its finite-width addback is sum(y**2*w_1), not 1.
    """

    out = {name: np.zeros(L_max + 1, dtype=float) for name in ("r", "theta")}
    if L_max >= 1:
        amplitude = float(np.sum(y * force_weights_by_L[1]))
        out["r"][1] = amplitude
        out["theta"][1] = amplitude
    return out


def evaluate_thin_born_force_multipoles(
    k0: float,
    config: current_opt.MomentumCurrentConfig = BASE_CONFIG,
    *,
    response_weight: Callable[[np.ndarray], np.ndarray] = compact_born_response,
) -> ThinBornForceMultipoles:
    """Evaluate q_L^r and q_L^theta for dimensionless k0 R_earth."""

    if k0 <= 0.0:
        raise ValueError("k0 must be positive")
    if not config.normalize_by_rho_v0:
        raise NotImplementedError("This Level 1 scan assumes the current rho_DM*v0 normalization")

    L_max = config.L_max
    nk = config.nk or 160
    l_sum_max = config.l_sum_max if config.l_sum_max is not None else current_ref.default_l_sum_max(k0, L_max)
    y, wy = current_ref.gauss_legendre_y_grid(nk, config.y_max)
    k = k0 * y
    s_values = _response_values(response_weight, k)
    current_weights = current_ref.wind_weights_dimensionless(
        y,
        wy,
        max_multipole=L_max,
        sigma_ratio=config.sigma_ratio,
        low_y_series_threshold=config.low_y_series_threshold,
    )
    force_weights = {L: current_weights[L] * y * s_values for L in range(L_max + 1)}
    vacuum = _force_vacuum_multipoles(y, force_weights, L_max)
    Q_vac = float(vacuum["r"][1]) if L_max >= 1 else float("nan")
    q_vacnorm_sign = 1.0

    if config.backend == "no_scatter":
        zeros = {name: np.zeros(L_max + 1, dtype=float) for name in ("r", "theta")}
        metadata = {
            "k0R_earth": float(k0),
            "xi": float(config.xi),
            "backend": config.backend,
            "nk": int(nk),
            "y_max": float(config.y_max),
            "l_sum_max": int(l_sum_max),
            "active_mode_count": 0,
            "normalization": "rho_DM * v0^2 * sigma_star",
            "Q_vac": Q_vac,
            "q_vacnorm_sign": q_vacnorm_sign,
            "response_weight": "compact_born_constant_s_equals_1",
            "radial_method": "none_no_scatter",
        }
        return ThinBornForceMultipoles(
            vacuum["r"],
            vacuum["theta"],
            zeros["r"],
            zeros["theta"],
            vacuum["r"].copy(),
            vacuum["theta"].copy(),
            metadata,
        )

    if k0 < current_opt.DEFAULT_RECURRENCE_RADIAL_THRESHOLD:
        table = current_ref.radial_wave_table(k, config, l_sum_max)
        radial_method = "dense_reference_radial_table"
    else:
        table = current_opt.radial_wave_table_recurrence(k, config, l_sum_max)
        radial_method = "recurrence_dirichlet_table"

    terms_by_L = current_opt.sparse_current_coupling_terms(l_sum_max, L_max)
    scattered = current_opt._accumulate_scattered_sparse(k0, force_weights, table, terms_by_L, L_max)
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
        "normalization": "rho_DM * v0^2 * sigma_star",
        "Q_vac": Q_vac,
        "q_vacnorm_sign": q_vacnorm_sign,
        "response_weight": "compact_born_constant_s_equals_1",
        "basis": "q^r on P_L(mu), q^theta on P_L^1(mu)",
        "force_reweighting": "current radial weights multiplied by y*s(k0*y)",
        "radial_method": radial_method,
        "recurrence_radial_threshold": float(current_opt.DEFAULT_RECURRENCE_RADIAL_THRESHOLD),
        "sparse_angular_terms": int(sum(len(group) for group in terms_by_L)),
        "dense_angular_terms": int(current_opt.dense_pair_count(l_sum_max, L_max)),
    }
    return ThinBornForceMultipoles(
        vacuum["r"],
        vacuum["theta"],
        scattered["r"],
        scattered["theta"],
        total_r,
        total_theta,
        metadata,
    )
