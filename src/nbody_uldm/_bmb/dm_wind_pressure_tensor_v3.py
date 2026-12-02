"""Level 1 V3 evaluator for DM wind-pressure tensor multipoles.

V3 keeps the V2 sparse/chunked pressure-tensor machinery, but replaces the
spin-2 ``D`` projection backend by an analytic sparse Wigner-symbol formula.
The high-``kR`` path therefore evaluates all four families without building
the dense spin-2 tensor-product quadrature table.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from . import dm_wind_pressure_tensor_reference as ref
from . import dm_wind_pressure_tensor_v2 as v2


PressureTensorMultipoles = ref.PressureTensorMultipoles
SparsePressureCouplingTerm = v2.SparsePressureCouplingTerm
FamilySafety = v2.FamilySafety
MAX_SUPPORTED_MULTIPOLE = ref.MAX_SUPPORTED_MULTIPOLE
DEFAULT_SIGMA_RATIO = ref.DEFAULT_SIGMA_RATIO
DEFAULT_CHUNK_SIZE = v2.DEFAULT_CHUNK_SIZE
DEFAULT_MEMORY_CAP_MB = v2.DEFAULT_MEMORY_CAP_MB
DEFAULT_MAX_SPARSE_TERMS = v2.DEFAULT_MAX_SPARSE_TERMS
DEFAULT_RECURRENCE_RADIAL_THRESHOLD = v2.DEFAULT_RECURRENCE_RADIAL_THRESHOLD
PRESSURE_FAMILIES = v2.PRESSURE_FAMILIES
FAMILY_TO_COUPLING = v2.FAMILY_TO_COUPLING
SPIN2_FORMULA = (
    "D_ll'L=(2L+1) W3j(l,l',L;0,0,0) W3j(l,l',L;1,1,-2) "
    "* sqrt(l(l+1)l'(l'+1))/sqrt((L-1)L(L+1)(L+2))"
)


@dataclass(frozen=True)
class PressureTensorV3Config:
    """Configuration for the V3 pressure tensor evaluator."""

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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE
    families: tuple[str, ...] = PRESSURE_FAMILIES
    memory_cap_mb: float = DEFAULT_MEMORY_CAP_MB
    max_sparse_terms: int = DEFAULT_MAX_SPARSE_TERMS
    recurrence_radial_threshold: float = DEFAULT_RECURRENCE_RADIAL_THRESHOLD
    spin2_backend: Literal["analytic_wigner"] = "analytic_wigner"
    D_validation_status: str = "not_run"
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
        if self.spin2_backend != "analytic_wigner":
            raise ValueError("V3 spin2_backend must be 'analytic_wigner'.")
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
        )

    def as_v2_config(self) -> v2.PressureTensorV2Config:
        return v2.PressureTensorV2Config(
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
            chunk_size=self.chunk_size,
            families=self.families,
            memory_cap_mb=self.memory_cap_mb,
            max_sparse_terms=self.max_sparse_terms,
            recurrence_radial_threshold=self.recurrence_radial_threshold,
            zero_tol=self.zero_tol,
        )


def default_l_sum_max(k0: float, L_max: int = MAX_SUPPORTED_MULTIPOLE) -> int:
    return ref.default_l_sum_max(k0, L_max)


def _phase_i_power(delta: int) -> complex:
    return v2._phase_i_power(delta)


def _candidate_pairs_for_L(l_max: int, L: int) -> list[tuple[int, int]]:
    return v2._candidate_pairs_for_L(l_max, L)


def _triangle_allowed(j1: int, j2: int, j3: int) -> bool:
    return abs(j1 - j2) <= j3 <= j1 + j2


def _log_factorial(n: int) -> float:
    if n < 0:
        raise ValueError("factorial argument must be nonnegative.")
    return math.lgamma(n + 1.0)


@lru_cache(maxsize=100_000)
def wigner_3j_int(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Return integer-argument Wigner 3j using log-gamma arithmetic."""

    if m1 + m2 + m3 != 0:
        return 0.0
    if min(j1, j2, j3) < 0:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if not _triangle_allowed(j1, j2, j3):
        return 0.0

    log_delta = (
        _log_factorial(j1 + j2 - j3)
        + _log_factorial(j1 - j2 + j3)
        + _log_factorial(-j1 + j2 + j3)
        - _log_factorial(j1 + j2 + j3 + 1)
    )
    log_m = (
        _log_factorial(j1 + m1)
        + _log_factorial(j1 - m1)
        + _log_factorial(j2 + m2)
        + _log_factorial(j2 - m2)
        + _log_factorial(j3 + m3)
        + _log_factorial(j3 - m3)
    )
    log_prefactor_abs = 0.5 * (log_delta + log_m)
    phase = -1.0 if (j1 - j2 - m3) % 2 else 1.0

    z_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    z_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    if z_min > z_max:
        return 0.0

    signed_logs: list[tuple[float, float]] = []
    for z in range(z_min, z_max + 1):
        denominator_log = (
            _log_factorial(z)
            + _log_factorial(j1 + j2 - j3 - z)
            + _log_factorial(j1 - m1 - z)
            + _log_factorial(j2 + m2 - z)
            + _log_factorial(j3 - j2 + m1 + z)
            + _log_factorial(j3 - j1 - m2 + z)
        )
        sign = -1.0 if z % 2 else 1.0
        signed_logs.append((sign, -denominator_log))

    max_log = max(log_abs for _, log_abs in signed_logs)
    scaled_sum = sum(sign * math.exp(log_abs - max_log) for sign, log_abs in signed_logs)
    if scaled_sum == 0.0:
        return 0.0
    return phase * math.exp(log_prefactor_abs + max_log) * scaled_sum


def analytic_spin2_D_coefficient(ell: int, ellp: int, L: int) -> float:
    """Return analytic sparse spin-2 pressure coupling ``D_{ell ell' L}``."""

    if L < 2 or ell < 1 or ellp < 1:
        return 0.0
    if not _triangle_allowed(ell, ellp, L):
        return 0.0
    if (ell + ellp + L) % 2:
        return 0.0

    w000 = wigner_3j_int(ell, ellp, L, 0, 0, 0)
    if w000 == 0.0:
        return 0.0
    w112 = wigner_3j_int(ell, ellp, L, 1, 1, -2)
    if w112 == 0.0:
        return 0.0

    numerator = math.sqrt(ell * (ell + 1.0) * ellp * (ellp + 1.0))
    denominator = math.sqrt((L - 1.0) * L * (L + 1.0) * (L + 2.0))
    return (2 * L + 1.0) * w000 * w112 * numerator / denominator


@lru_cache(maxsize=16)
def sparse_analytic_d_coupling_terms(
    l_max: int,
    L_max: int,
    *,
    zero_tol: float = 1.0e-13,
) -> tuple[tuple[SparsePressureCouplingTerm, ...], ...]:
    """Return sparse analytic ``D`` terms grouped by output multipole."""

    if l_max < 0:
        raise ValueError("l_max must be nonnegative.")
    if L_max < 0 or L_max > MAX_SUPPORTED_MULTIPOLE:
        raise ValueError(f"L_max must lie in [0, {MAX_SUPPORTED_MULTIPOLE}].")

    grouped: list[list[SparsePressureCouplingTerm]] = [[] for _ in range(L_max + 1)]
    for L in range(2, L_max + 1):
        for ell, ellp in _candidate_pairs_for_L(l_max, L):
            coupling = analytic_spin2_D_coefficient(ell, ellp, L)
            if abs(coupling) < zero_tol:
                continue
            phase = _phase_i_power(ell - ellp)
            ordered = (2 * ell + 1.0) * (2 * ellp + 1.0) * phase
            grouped[L].append(SparsePressureCouplingTerm(L, ell, ellp, ordered * coupling, coupling))
    return tuple(tuple(group) for group in grouped)


def sparse_term_count(l_max: int, L_max: int, family: str = "rr") -> int:
    if family == "minus":
        return sum(len(group) for group in sparse_analytic_d_coupling_terms(l_max, L_max))
    return v2.sparse_term_count(l_max, L_max, family)


def dense_pair_count(l_max: int, L_max: int) -> int:
    return v2.dense_pair_count(l_max, L_max)


def estimate_radial_chunk_memory_bytes(l_max: int, chunk_size: int) -> int:
    return v2.estimate_radial_chunk_memory_bytes(l_max, chunk_size)


def preflight_family_safety(
    k0: float,
    config: PressureTensorV3Config = PressureTensorV3Config(),
) -> dict[str, FamilySafety]:
    """Estimate whether each pressure family is safe to execute in V3."""

    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    L_max = config.L_max
    nk = config.nk or 160
    l_sum_max = config.l_sum_max if config.l_sum_max is not None else default_l_sum_max(k0, L_max)
    chunk_size = nk if config.chunk_size is None else min(int(config.chunk_size), nk)
    chunk_count = math.ceil(nk / chunk_size)
    dense_terms = dense_pair_count(l_sum_max, L_max)
    radial_mb = estimate_radial_chunk_memory_bytes(l_sum_max, chunk_size) / 1024.0**2
    requested = set(config.families)
    out: dict[str, FamilySafety] = {}

    for family in PRESSURE_FAMILIES:
        coupling = FAMILY_TO_COUPLING[family]
        if family not in requested:
            out[family] = FamilySafety(
                family,
                coupling,
                "not_requested",
                "family not requested",
                l_sum_max,
                dense_terms,
                0,
                0.0,
                radial_mb,
                chunk_count,
            )
            continue

        sparse_terms = sparse_term_count(l_sum_max, L_max, family)
        if radial_mb > config.memory_cap_mb:
            status: Literal["safe", "unsafe"] = "unsafe"
            reason = "radial chunk memory estimate exceeds cap"
        elif sparse_terms > config.max_sparse_terms:
            status = "unsafe"
            reason = "sparse angular term count exceeds cap"
        elif family == "minus" and config.spin2_backend != "analytic_wigner":
            status = "unsafe"
            reason = "spin-2 backend is not analytic_wigner"
        else:
            status = "safe"
            reason = "sparse analytic coupling path is within configured caps"

        out[family] = FamilySafety(
            family,
            coupling,
            status,
            reason,
            l_sum_max,
            dense_terms,
            sparse_terms,
            0.0,
            radial_mb,
            chunk_count,
        )

    return out


def _result_with_scattered(
    vacuum: dict[str, np.ndarray],
    scattered: dict[str, np.ndarray],
    skipped_families: tuple[str, ...],
    metadata: dict[str, object],
) -> PressureTensorMultipoles:
    return v2._result_with_scattered(vacuum, scattered, skipped_families, metadata)


def evaluate_pressure_tensor_multipoles_v3(
    k0: float,
    config: PressureTensorV3Config = PressureTensorV3Config(),
) -> PressureTensorMultipoles:
    """Evaluate pressure tensor multipoles with V3 sparse analytic ``D``."""

    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    if not config.normalize_by_rho_v0_sq:
        raise NotImplementedError("Only rho_DM*v0^2-normalized output is implemented.")

    start_time = time.perf_counter()
    L_max = config.L_max
    vacuum = ref.vacuum_pressure_multipoles(L_max, config.sigma_ratio)
    safety = preflight_family_safety(k0, config)
    safe_families = tuple(family for family in PRESSURE_FAMILIES if safety[family].status == "safe")
    skipped_families = tuple(family for family in PRESSURE_FAMILIES if family not in safe_families)

    if config.backend == "no_scatter":
        zeros = {name: np.zeros(L_max + 1, dtype=float) for name in PRESSURE_FAMILIES}
        metadata = {
            "k0R_earth": float(k0),
            "xi": float(config.xi),
            "backend": config.backend,
            "normalization": "rho_DM * v0^2",
            "incident_sector": "analytic_vacuum_addback",
            "method": "pressure_tensor_v3_sparse_recurrence",
            "spin2_backend": config.spin2_backend,
            "spin2_formula": SPIN2_FORMULA,
            "D_validation_status": config.D_validation_status,
            "family_safety": {family: item.as_dict() for family, item in safety.items()},
            "executed_families": tuple(PRESSURE_FAMILIES),
            "skipped_families": (),
            "runtime_s": float(time.perf_counter() - start_time),
        }
        return _result_with_scattered(vacuum, zeros, (), metadata)

    if not safe_families:
        zeros = {name: np.zeros(L_max + 1, dtype=float) for name in PRESSURE_FAMILIES}
        metadata = {
            "k0R_earth": float(k0),
            "xi": float(config.xi),
            "backend": config.backend,
            "normalization": "rho_DM * v0^2",
            "incident_sector": "analytic_vacuum_addback",
            "method": "pressure_tensor_v3_sparse_recurrence",
            "spin2_backend": config.spin2_backend,
            "spin2_formula": SPIN2_FORMULA,
            "D_validation_status": config.D_validation_status,
            "family_safety": {family: item.as_dict() for family, item in safety.items()},
            "executed_families": (),
            "skipped_families": skipped_families,
            "runtime_s": float(time.perf_counter() - start_time),
        }
        return _result_with_scattered(vacuum, zeros, skipped_families, metadata)

    nk = config.nk or 160
    l_sum_max = config.l_sum_max if config.l_sum_max is not None else default_l_sum_max(k0, L_max)
    y, wy = ref.gauss_legendre_y_grid(nk, config.y_max)
    k = k0 * y
    weights_by_L = ref.pressure_wind_weights_dimensionless(
        y,
        wy,
        max_multipole=L_max,
        sigma_ratio=config.sigma_ratio,
        low_y_series_threshold=config.low_y_series_threshold,
    )

    cvt_terms = v2.sparse_cvt_coupling_terms(l_sum_max, L_max, zero_tol=config.zero_tol)
    terms_by_family: dict[str, tuple[tuple[SparsePressureCouplingTerm, ...], ...]] = {
        "rr": cvt_terms["rr"],
        "rtheta": cvt_terms["rtheta"],
        "plus": cvt_terms["plus"],
        "minus": sparse_analytic_d_coupling_terms(l_sum_max, L_max, zero_tol=config.zero_tol),
    }

    chunk_size = nk if config.chunk_size is None else min(int(config.chunk_size), nk)
    v2_config = config.as_v2_config()
    scattered = {name: np.zeros(L_max + 1, dtype=float) for name in PRESSURE_FAMILIES}
    active_mode_count = 0
    chunk_count = 0
    radial_method = "recurrence_dirichlet_table"
    for start_idx in range(0, nk, chunk_size):
        end_idx = min(start_idx + chunk_size, nk)
        chunk_weights = {L: weights_by_L[L][start_idx:end_idx] for L in range(L_max + 1)}
        if k0 < config.recurrence_radial_threshold:
            table = ref.radial_wave_table(k[start_idx:end_idx], config.as_reference_config(), l_sum_max)
            radial_method = "dense_reference_radial_table"
        else:
            table = v2.radial_wave_table_recurrence(k[start_idx:end_idx], v2_config, l_sum_max)
        chunk_scattered = v2._accumulate_scattered_sparse(
            k0,
            chunk_weights,
            table,
            terms_by_family,
            safe_families,
            L_max,
        )
        for family in safe_families:
            scattered[family] += chunk_scattered[family]
        active_mode_count += int(table["active_mode_count"])
        chunk_count += 1

    runtime_s = time.perf_counter() - start_time
    sparse_terms = {family: sum(len(group) for group in terms_by_family[family]) for family in PRESSURE_FAMILIES}
    metadata = {
        "k0R_earth": float(k0),
        "xi": float(config.xi),
        "backend": config.backend,
        "nk": int(nk),
        "y_max": float(config.y_max),
        "l_sum_max": int(l_sum_max),
        "chunk_size": int(chunk_size),
        "chunk_count": int(chunk_count),
        "active_mode_count": int(active_mode_count),
        "normalization": "rho_DM * v0^2",
        "incident_sector": "analytic_vacuum_addback",
        "basis": "rr and plus on P_L(mu), rtheta on P_L^1(mu), minus on P_L^2(mu)",
        "R_convention": "R = R_earth; xi = r/R_earth",
        "method": "pressure_tensor_v3_sparse_recurrence",
        "spin2_backend": config.spin2_backend,
        "spin2_formula": SPIN2_FORMULA,
        "D_validation_status": config.D_validation_status,
        "radial_method": radial_method,
        "recurrence_radial_threshold": float(config.recurrence_radial_threshold),
        "family_safety": {family: item.as_dict() for family, item in safety.items()},
        "executed_families": safe_families,
        "skipped_families": skipped_families,
        "sparse_angular_terms_by_family": sparse_terms,
        "dense_angular_terms": int(dense_pair_count(l_sum_max, L_max)),
        "runtime_s": float(runtime_s),
    }
    return _result_with_scattered(vacuum, scattered, skipped_families, metadata)
