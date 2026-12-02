"""Level 1 V2 evaluator for DM wind-pressure tensor multipoles.

This module keeps the pressure-reference conventions but replaces the dense
angular sum for the settled coupling families with sparse Gaunt terms and
uses a Riccati-style radial recurrence.  The spin-2 ``D`` family remains a
safety-gated reference projection path: it is allowed for low-order validation
when the preflight estimate is bounded, and skipped otherwise.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from . import dm_wind_pressure_tensor_reference as ref


PressureTensorMultipoles = ref.PressureTensorMultipoles
MAX_SUPPORTED_MULTIPOLE = ref.MAX_SUPPORTED_MULTIPOLE
DEFAULT_SIGMA_RATIO = ref.DEFAULT_SIGMA_RATIO
DEFAULT_CHUNK_SIZE = 8192
DEFAULT_MEMORY_CAP_MB = 512.0
DEFAULT_MAX_SPARSE_TERMS = 2_000_000
DEFAULT_RECURRENCE_RADIAL_THRESHOLD = 100.0
PRESSURE_FAMILIES = ("rr", "rtheta", "plus", "minus")
FAMILY_TO_COUPLING = {"rr": "C", "rtheta": "V", "plus": "T", "minus": "D"}


@dataclass(frozen=True)
class PressureTensorV2Config:
    """Configuration for the V2 pressure tensor evaluator.

    The first block mirrors ``PressureTensorConfig``.  The V2-specific fields
    control chunking, family selection, and preflight safety caps.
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE
    families: tuple[str, ...] = PRESSURE_FAMILIES
    memory_cap_mb: float = DEFAULT_MEMORY_CAP_MB
    max_sparse_terms: int = DEFAULT_MAX_SPARSE_TERMS
    recurrence_radial_threshold: float = DEFAULT_RECURRENCE_RADIAL_THRESHOLD
    zero_tol: float = 1.0e-13

    def __post_init__(self) -> None:
        self.as_reference_config()
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError("chunk_size must be positive or None.")
        if self.memory_cap_mb <= 0.0:
            raise ValueError("memory_cap_mb must be positive.")
        if self.max_sparse_terms < 1:
            raise ValueError("max_sparse_terms must be positive.")
        if self.recurrence_radial_threshold < 0.0:
            raise ValueError("recurrence_radial_threshold must be nonnegative.")
        if self.zero_tol <= 0.0:
            raise ValueError("zero_tol must be positive.")
        unknown = tuple(family for family in self.families if family not in PRESSURE_FAMILIES)
        if unknown:
            raise ValueError(f"unknown pressure families: {unknown!r}")

    def as_reference_config(self) -> ref.PressureTensorConfig:
        return ref.PressureTensorConfig(
            xi=self.xi,
            L_max=self.L_max,
            sigma_ratio=self.sigma_ratio,
            y_max=self.y_max,
            nk=self.nk,
            l_sum_max=self.l_sum_max,
            buffer_scale=self.buffer_scale,
            buffer_offset=self.buffer_offset,
            low_y_series_threshold=self.low_y_series_threshold,
            backend=self.backend,
            quadrature_backend=self.quadrature_backend,
            normalize_by_rho_v0_sq=self.normalize_by_rho_v0_sq,
            spin2_x_order=self.spin2_x_order,
            spin2_mu_order=self.spin2_mu_order,
            spin2_beta_order=self.spin2_beta_order,
        )


@dataclass(frozen=True)
class SparsePressureCouplingTerm:
    """One ordered angular term for a pressure-tensor family."""

    L: int
    ell: int
    ellp: int
    prefactor: complex
    coupling: float


@dataclass(frozen=True)
class FamilySafety:
    family: str
    coupling: str
    status: Literal["safe", "unsafe", "not_requested", "not_applicable"]
    reason: str
    l_sum_max: int
    dense_angular_terms: int
    sparse_angular_terms: int
    angular_memory_mb_est: float
    radial_chunk_memory_mb_est: float
    chunk_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "coupling": self.coupling,
            "status": self.status,
            "reason": self.reason,
            "l_sum_max": self.l_sum_max,
            "dense_angular_terms": self.dense_angular_terms,
            "sparse_angular_terms": self.sparse_angular_terms,
            "angular_memory_mb_est": self.angular_memory_mb_est,
            "radial_chunk_memory_mb_est": self.radial_chunk_memory_mb_est,
            "chunk_count": self.chunk_count,
        }


def _phase_i_power(delta: int) -> complex:
    return (1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j)[delta % 4]


def _gaunt_legendre_coefficient(ell: int, ellp: int, L: int) -> float:
    """Return the scalar product coefficient ``C_{ell ell' L}``."""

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


def _vector_coupling_from_scalar(C: float, ell: int, ellp: int, L: int) -> float:
    if L == 0 or C == 0.0:
        return 0.0
    ell_factor = ell * (ell + 1.0)
    ellp_factor = ellp * (ellp + 1.0)
    L_factor = L * (L + 1.0)
    return C * (L_factor + ellp_factor - ell_factor) / (2.0 * L_factor)


def _trace_coupling_from_scalar(C: float, ell: int, ellp: int, L: int) -> float:
    if C == 0.0:
        return 0.0
    ell_factor = ell * (ell + 1.0)
    ellp_factor = ellp * (ellp + 1.0)
    return C * (ell_factor + ellp_factor - L * (L + 1.0)) / 2.0


def _candidate_pairs_for_L(l_max: int, L: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for ell in range(l_max + 1):
        ellp_min = max(0, ell - L)
        ellp_max = min(l_max, ell + L)
        for ellp in range(ellp_min, ellp_max + 1):
            if (ell + ellp + L) % 2:
                continue
            if ell + ellp < L:
                continue
            pairs.append((ell, ellp))
    return pairs


@lru_cache(maxsize=16)
def sparse_cvt_coupling_terms(
    l_max: int,
    L_max: int,
    *,
    zero_tol: float = 1.0e-13,
) -> dict[str, tuple[tuple[SparsePressureCouplingTerm, ...], ...]]:
    """Return sparse ``C``, ``V``, and ``T`` terms grouped by family and L."""

    if l_max < 0:
        raise ValueError("l_max must be nonnegative.")
    if L_max < 0 or L_max > MAX_SUPPORTED_MULTIPOLE:
        raise ValueError(f"L_max must lie in [0, {MAX_SUPPORTED_MULTIPOLE}].")

    grouped: dict[str, list[list[SparsePressureCouplingTerm]]] = {
        "rr": [[] for _ in range(L_max + 1)],
        "rtheta": [[] for _ in range(L_max + 1)],
        "plus": [[] for _ in range(L_max + 1)],
    }

    for L in range(L_max + 1):
        for ell, ellp in _candidate_pairs_for_L(l_max, L):
            C = _gaunt_legendre_coefficient(ell, ellp, L)
            if abs(C) < zero_tol:
                continue
            phase = _phase_i_power(ell - ellp)
            ordered = (2 * ell + 1.0) * (2 * ellp + 1.0) * phase
            grouped["rr"][L].append(SparsePressureCouplingTerm(L, ell, ellp, ordered * C, C))

            V = _vector_coupling_from_scalar(C, ell, ellp, L)
            if abs(V) >= zero_tol:
                grouped["rtheta"][L].append(SparsePressureCouplingTerm(L, ell, ellp, ordered * V, V))

            T = _trace_coupling_from_scalar(C, ell, ellp, L)
            if abs(T) >= zero_tol:
                grouped["plus"][L].append(SparsePressureCouplingTerm(L, ell, ellp, ordered * T, T))

    return {
        family: tuple(tuple(group) for group in groups)
        for family, groups in grouped.items()
    }


def sparse_term_count(l_max: int, L_max: int, family: str = "rr") -> int:
    if family == "minus":
        return sum(len(_candidate_pairs_for_L(l_max, L)) for L in range(2, L_max + 1))
    terms = sparse_cvt_coupling_terms(l_max, L_max)
    return sum(len(group) for group in terms[family])


def dense_pair_count(l_max: int, L_max: int) -> int:
    return (L_max + 1) * (l_max + 1) * (l_max + 1)


def _initial_spherical_values(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    j0 = np.sin(z) / z
    y0 = -np.cos(z) / z
    j1 = np.sin(z) / (z * z) - np.cos(z) / z
    y1 = -np.cos(z) / (z * z) - np.sin(z) / z
    return j0, y0, j1, y1


def _needed_order_mask(order: int, k: np.ndarray, config: PressureTensorV2Config) -> np.ndarray:
    if order == 0:
        return np.ones_like(k, dtype=bool)
    buffer = config.buffer_scale * np.power(k, 1.0 / 3.0) + config.buffer_offset + config.L_max
    return order <= k + buffer


def _scatter_order_mask(order: int, k: np.ndarray, config: PressureTensorV2Config) -> np.ndarray:
    if order == 0:
        return np.ones_like(k, dtype=bool)
    buffer = config.buffer_scale * np.power(k, 1.0 / 3.0) + config.buffer_offset
    return order <= k + buffer


def radial_wave_table_recurrence(
    k: np.ndarray,
    config: PressureTensorV2Config,
    l_max: int,
) -> dict[str, np.ndarray | int]:
    """Build pressure radial tables with incident addback-compatible masks."""

    k = np.asarray(k, dtype=float)
    xi = float(config.xi)
    z_boundary = k
    z_eval = k * xi
    shape = (l_max + 1, k.size)

    incident_A = np.zeros(shape, dtype=np.complex128)
    incident_R = np.zeros(shape, dtype=np.complex128)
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
        needed = _needed_order_mask(order, k, config)
        scatter = _scatter_order_mask(order, k, config)

        if order == 0:
            j_eval_prime = -k * j1_x
            y_eval_prime = -k * y1_x
        else:
            factor = (order + 1.0) / z_eval
            j_eval_prime = k * (j_prev_eval - factor * j_eval)
            y_eval_prime = k * (y_prev_eval - factor * y_eval)

        incident_finite = np.isfinite(j_eval) & np.isfinite(j_eval_prime)
        need_good = needed & incident_finite
        if np.any(need_good):
            incident_A[order, need_good] = j_eval[need_good] / xi
            incident_R[order, need_good] = j_eval_prime[need_good]
            total_A[order, need_good] = incident_A[order, need_good]
            total_R[order, need_good] = incident_R[order, need_good]

        hyp = np.hypot(j_boundary, y_boundary)
        cos_alpha = np.divide(y_boundary, hyp, out=np.zeros_like(y_boundary), where=hyp > 0.0)
        sin_alpha = np.divide(j_boundary, hyp, out=np.zeros_like(j_boundary), where=hyp > 0.0)

        real_amplitude = j_eval * cos_alpha - y_eval * sin_alpha
        real_amplitude_prime = j_eval_prime * cos_alpha - y_eval_prime * sin_alpha
        phase = cos_alpha + 1j * sin_alpha
        scatter_finite = (
            np.isfinite(real_amplitude)
            & np.isfinite(real_amplitude_prime)
            & np.isfinite(phase.real)
            & np.isfinite(phase.imag)
        )
        scatter_good = scatter & scatter_finite
        if np.any(scatter_good):
            total_F = real_amplitude[scatter_good] * phase[scatter_good]
            total_A[order, scatter_good] = total_F / xi
            total_R[order, scatter_good] = real_amplitude_prime[scatter_good] * phase[scatter_good]
            active_count += int(np.count_nonzero(scatter_good))

    store_order(0, j0_b, y0_b, j0_x, y0_x, j0_x, y0_x)
    if l_max >= 1:
        store_order(1, j1_b, y1_b, j1_x, y1_x, j0_x, y0_x)

    j_prev_b, j_curr_b = j0_b, j1_b
    y_prev_b, y_curr_b = y0_b, y1_b
    j_prev_x, j_curr_x = j0_x, j1_x
    y_prev_x, y_curr_x = y0_x, y1_x

    for order in range(1, l_max):
        next_order = order + 1
        next_mask = _needed_order_mask(next_order, k, config)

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


def _accumulate_scattered_sparse(
    k0: float,
    weights_by_L: dict[int, np.ndarray],
    table: dict[str, np.ndarray | int],
    terms_by_family: dict[str, tuple[tuple[SparsePressureCouplingTerm, ...], ...]],
    executed_families: tuple[str, ...],
    L_max: int,
) -> dict[str, np.ndarray]:
    total_A = table["total_A"]
    incident_A = table["incident_A"]
    total_R = table["total_R"]
    incident_R = table["incident_R"]

    out = {name: np.zeros(L_max + 1, dtype=float) for name in PRESSURE_FAMILIES}
    pressure_norm = k0 * k0

    for family in executed_families:
        terms_by_L = terms_by_family[family]
        for L in range(L_max + 1):
            weight = weights_by_L[L]
            for term in terms_by_L[L]:
                if family == "rr":
                    pair = correction_pair(
                        total_R[term.ell],
                        total_R[term.ellp],
                        incident_R[term.ell],
                        incident_R[term.ellp],
                    )
                elif family == "rtheta":
                    pair = correction_pair(
                        total_R[term.ell],
                        total_A[term.ellp],
                        incident_R[term.ell],
                        incident_A[term.ellp],
                    )
                else:
                    pair = correction_pair(
                        total_A[term.ell],
                        total_A[term.ellp],
                        incident_A[term.ell],
                        incident_A[term.ellp],
                    )
                out[family][L] += float(np.dot(weight, np.real(term.prefactor * pair))) / pressure_norm

    return out


def estimate_radial_chunk_memory_bytes(l_max: int, chunk_size: int) -> int:
    complex_arrays = 4
    return int((l_max + 1) * chunk_size * complex_arrays * 16)


def _nan_array(L_max: int) -> np.ndarray:
    return np.full(L_max + 1, np.nan, dtype=float)


def _result_with_scattered(
    vacuum: dict[str, np.ndarray],
    scattered: dict[str, np.ndarray],
    skipped_families: tuple[str, ...],
    metadata: dict[str, object],
) -> PressureTensorMultipoles:
    total = {}
    for family in PRESSURE_FAMILIES:
        if family in skipped_families:
            total[family] = _nan_array(len(vacuum[family]) - 1)
            scattered[family] = _nan_array(len(vacuum[family]) - 1)
        else:
            total[family] = vacuum[family] + scattered[family]

    return PressureTensorMultipoles(
        vacuum["rr"],
        vacuum["rtheta"],
        vacuum["plus"],
        vacuum["minus"],
        scattered["rr"],
        scattered["rtheta"],
        scattered["plus"],
        scattered["minus"],
        total["rr"],
        total["rtheta"],
        total["plus"],
        total["minus"],
        metadata,
    )
