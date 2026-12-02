"""Sparse Level 1 evaluator for DM wind momentum-current multipoles.

This module keeps the conventions and return type of
``dm_wind_momentum_current_reference`` but replaces the dense ordered
``(ell, ell')`` angular sum with sparse Gaunt-selection-rule terms.  It is an
optimization of the Level 1 reference evaluator, not a promoted replacement.

The radial table currently follows the same Dirichlet hard-sphere construction
as the dense reference.  The main scaling improvement is therefore angular:
for fixed output multipole ``L`` only the supported offsets
``|ell - ell'| <= L`` with the correct parity are summed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import dm_wind_momentum_current_reference as ref


MomentumCurrentConfig = ref.MomentumCurrentConfig


DEFAULT_RECURRENCE_RADIAL_THRESHOLD = 100.0


@dataclass(frozen=True)
class SparseCurrentCouplingTerm:
    """One supported ordered angular coupling term."""

    L: int
    ell: int
    ellp: int
    radial_prefactor: complex
    theta_prefactor: complex
    Cr: float
    Ctheta: float


def _phase_i_power(delta: int) -> complex:
    return (1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j)[delta % 4]


def _gaunt_legendre_coefficient(ell: int, ellp: int, L: int) -> float:
    """Return ``C^r_{ell ell' L}`` from the zero-m Wigner/Gaunt formula.

    ``C^r`` is defined by

    ``P_ell(mu) P_ellp(mu) = sum_L C^r_{ell ell' L} P_L(mu)``.
    """

    if ell < 0 or ellp < 0 or L < 0:
        return 0.0
    if abs(ell - ellp) > L or ell + ellp < L:
        return 0.0
    total = ell + ellp + L
    if total % 2:
        return 0.0

    g = total // 2
    if g < ell or g < ellp or g < L:
        return 0.0

    log_w3j_sq = (
        2.0
        * (
            math.lgamma(g + 1.0)
            - math.lgamma(g - ell + 1.0)
            - math.lgamma(g - ellp + 1.0)
            - math.lgamma(g - L + 1.0)
        )
        + math.lgamma(2 * g - 2 * ell + 1.0)
        + math.lgamma(2 * g - 2 * ellp + 1.0)
        + math.lgamma(2 * g - 2 * L + 1.0)
        - math.lgamma(2 * g + 2.0)
    )
    return (2 * L + 1.0) * math.exp(log_w3j_sq)


def _theta_coupling_from_radial(Cr: float, ell: int, ellp: int, L: int) -> float:
    if L == 0 or Cr == 0.0:
        return 0.0
    ell_factor = ell * (ell + 1.0)
    ellp_factor = ellp * (ellp + 1.0)
    L_factor = L * (L + 1.0)
    return Cr * (L_factor + ellp_factor - ell_factor) / (2.0 * L_factor)


@lru_cache(maxsize=1)
def sparse_current_coupling_terms(
    l_max: int,
    L_max: int,
    *,
    zero_tol: float = 1.0e-15,
) -> tuple[tuple[SparseCurrentCouplingTerm, ...], ...]:
    """Return supported ordered angular terms grouped by output multipole."""

    if l_max < 0:
        raise ValueError("l_max must be nonnegative.")
    if L_max < 0:
        raise ValueError("L_max must be nonnegative.")

    grouped: list[list[SparseCurrentCouplingTerm]] = [[] for _ in range(L_max + 1)]
    for L in range(L_max + 1):
        for ell in range(l_max + 1):
            ellp_min = max(0, ell - L)
            ellp_max = min(l_max, ell + L)
            for ellp in range(ellp_min, ellp_max + 1):
                if (ell + ellp + L) % 2:
                    continue
                Cr = _gaunt_legendre_coefficient(ell, ellp, L)
                if abs(Cr) < zero_tol:
                    continue
                Ctheta = _theta_coupling_from_radial(Cr, ell, ellp, L)
                phase = _phase_i_power(ellp - ell)
                ordered_prefactor = (2 * ell + 1.0) * (2 * ellp + 1.0) * phase
                grouped[L].append(
                    SparseCurrentCouplingTerm(
                        L=L,
                        ell=ell,
                        ellp=ellp,
                        radial_prefactor=ordered_prefactor * Cr,
                        theta_prefactor=ordered_prefactor * Ctheta,
                        Cr=Cr,
                        Ctheta=Ctheta,
                    )
                )
    return tuple(tuple(group) for group in grouped)


def dense_pair_count(l_max: int, L_max: int) -> int:
    return (L_max + 1) * (l_max + 1) * (l_max + 1)


def current_correction_bilinear(
    total_left: np.ndarray,
    total_right: np.ndarray,
    incident_left: np.ndarray,
    incident_right: np.ndarray,
) -> np.ndarray:
    return ref.current_correction_bilinear(total_left, total_right, incident_left, incident_right)


def _initial_spherical_values(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    j0 = np.sin(z) / z
    y0 = -np.cos(z) / z
    j1 = np.sin(z) / (z * z) - np.cos(z) / z
    y1 = -np.cos(z) / (z * z) - np.sin(z) / z
    return j0, y0, j1, y1


def radial_wave_table_recurrence(
    k: np.ndarray,
    config: MomentumCurrentConfig,
    l_max: int,
) -> dict[str, np.ndarray | int]:
    """Build current radial tables with a V3-style recurrence.

    Inactive high-order rows are left at zero.  Since the evaluator adds the
    analytic incident vacuum current separately, zeroing inactive rows means
    "no scattered correction from this order/node", matching the role of the
    active-order buffer in the dense reference.
    """

    k = np.asarray(k, dtype=float)
    xi = float(config.xi)
    z_boundary = k
    z_eval = k * xi
    shape = (l_max + 1, k.size)

    incident_F = np.zeros(shape, dtype=np.complex128)
    incident_A = np.zeros(shape, dtype=np.complex128)
    incident_R = np.zeros(shape, dtype=np.complex128)
    total_F = np.zeros(shape, dtype=np.complex128)
    total_A = np.zeros(shape, dtype=np.complex128)
    total_R = np.zeros(shape, dtype=np.complex128)
    active_count = 0

    j0_b, y0_b, j1_b, y1_b = _initial_spherical_values(z_boundary)
    j0_x, y0_x, j1_x, y1_x = _initial_spherical_values(z_eval)

    def store_order(
        order: int,
        j_boundary: np.ndarray,
        y_boundary: np.ndarray,
        j_eval: np.ndarray,
        y_eval: np.ndarray,
        j_prev_eval: np.ndarray,
        y_prev_eval: np.ndarray,
    ) -> None:
        nonlocal active_count
        mask = ref._active_order_mask(order, k, config.buffer_scale, config.buffer_offset)

        if order == 0:
            j_eval_prime = -k * j1_x
            y_eval_prime = -k * y1_x
        else:
            factor = (order + 1.0) / z_eval
            j_eval_prime = k * (j_prev_eval - factor * j_eval)
            y_eval_prime = k * (y_prev_eval - factor * y_eval)

        hyp = np.hypot(j_boundary, y_boundary)
        cos_alpha = np.divide(y_boundary, hyp, out=np.zeros_like(y_boundary), where=hyp > 0.0)
        sin_alpha = np.divide(j_boundary, hyp, out=np.zeros_like(j_boundary), where=hyp > 0.0)

        real_amplitude = j_eval * cos_alpha - y_eval * sin_alpha
        real_amplitude_prime = j_eval_prime * cos_alpha - y_eval_prime * sin_alpha
        phase = cos_alpha + 1j * sin_alpha

        finite = (
            np.isfinite(j_eval)
            & np.isfinite(j_eval_prime)
            & np.isfinite(real_amplitude)
            & np.isfinite(real_amplitude_prime)
            & np.isfinite(phase.real)
            & np.isfinite(phase.imag)
        )
        good = mask & finite
        if not np.any(good):
            return

        incident_F[order, good] = j_eval[good]
        incident_A[order, good] = j_eval[good] / xi
        incident_R[order, good] = j_eval_prime[good]
        total_F[order, good] = real_amplitude[good] * phase[good]
        total_A[order, good] = total_F[order, good] / xi
        total_R[order, good] = real_amplitude_prime[good] * phase[good]
        active_count += int(np.count_nonzero(good))

    store_order(0, j0_b, y0_b, j0_x, y0_x, j0_x, y0_x)
    if l_max >= 1:
        store_order(1, j1_b, y1_b, j1_x, y1_x, j0_x, y0_x)

    j_prev_b, j_curr_b = j0_b, j1_b
    y_prev_b, y_curr_b = y0_b, y1_b
    j_prev_x, j_curr_x = j0_x, j1_x
    y_prev_x, y_curr_x = y0_x, y1_x

    for order in range(1, l_max):
        next_order = order + 1
        next_mask = ref._active_order_mask(next_order, k, config.buffer_scale, config.buffer_offset)

        j_next_b = np.zeros_like(k)
        y_next_b = np.zeros_like(k)
        j_next_x = np.zeros_like(k)
        y_next_x = np.zeros_like(k)

        if np.any(next_mask):
            coeff_b = (2.0 * order + 1.0) / z_boundary[next_mask]
            coeff_x = (2.0 * order + 1.0) / z_eval[next_mask]
            j_next_b[next_mask] = coeff_b * j_curr_b[next_mask] - j_prev_b[next_mask]
            y_next_b[next_mask] = coeff_b * y_curr_b[next_mask] - y_prev_b[next_mask]
            j_next_x[next_mask] = coeff_x * j_curr_x[next_mask] - j_prev_x[next_mask]
            y_next_x[next_mask] = coeff_x * y_curr_x[next_mask] - y_prev_x[next_mask]

        store_order(next_order, j_next_b, y_next_b, j_next_x, y_next_x, j_curr_x, y_curr_x)

        j_prev_b, j_curr_b = j_curr_b, j_next_b
        y_prev_b, y_curr_b = y_curr_b, y_next_b
        j_prev_x, j_curr_x = j_curr_x, j_next_x
        y_prev_x, y_curr_x = y_curr_x, y_next_x

    return {
        "total_F": total_F,
        "incident_F": incident_F,
        "total_A": total_A,
        "incident_A": incident_A,
        "total_R": total_R,
        "incident_R": incident_R,
        "active_mode_count": active_count,
    }


def _accumulate_scattered_sparse(
    k0: float,
    weights_by_L: dict[int, np.ndarray],
    table: dict[str, np.ndarray | int],
    terms_by_L: tuple[tuple[SparseCurrentCouplingTerm, ...], ...],
    L_max: int,
) -> dict[str, np.ndarray]:
    total_F = table["total_F"]
    incident_F = table["incident_F"]
    total_A = table["total_A"]
    incident_A = table["incident_A"]
    total_R = table["total_R"]
    incident_R = table["incident_R"]

    out = {name: np.zeros(L_max + 1, dtype=float) for name in ("r", "theta")}
    current_norm = k0

    for L in range(L_max + 1):
        weight = weights_by_L[L]
        for term in terms_by_L[L]:
            dFR = current_correction_bilinear(
                total_F[term.ell],
                total_R[term.ellp],
                incident_F[term.ell],
                incident_R[term.ellp],
            )
            out["r"][L] += float(np.dot(weight, np.imag(term.radial_prefactor * dFR))) / current_norm
            if term.Ctheta:
                dFA = current_correction_bilinear(
                    total_F[term.ell],
                    total_A[term.ellp],
                    incident_F[term.ell],
                    incident_A[term.ellp],
                )
                out["theta"][L] += float(np.dot(weight, np.imag(term.theta_prefactor * dFA))) / current_norm

    return out
