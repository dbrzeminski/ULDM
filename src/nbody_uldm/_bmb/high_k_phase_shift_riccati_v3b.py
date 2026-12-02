from __future__ import annotations


import time
from dataclasses import dataclass
from functools import lru_cache


import numpy as np

from numpy.polynomial.legendre import leggauss

try:
    from scipy.special import roots_legendre
except Exception:  # pragma: no cover - SciPy is optional at import time.
    roots_legendre = None


MICROSCOPE_EARTH_RADIUS_KM = 6371.0084
MICROSCOPE_SATELLITE_ALTITUDE_KM = 710.0
XI_PHYS = (
    MICROSCOPE_EARTH_RADIUS_KM + MICROSCOPE_SATELLITE_ALTITUDE_KM
) / MICROSCOPE_EARTH_RADIUS_KM

DEFAULT_RADIUS_RATIO = XI_PHYS
DEFAULT_NK = 4096
DEFAULT_Y_MAX = 4.0
DEFAULT_BUFFER_SCALE = 10.0
DEFAULT_BUFFER_OFFSET = 3.0
DEFAULT_SIGMA_RATIO = 1.0 / np.sqrt(2.0)
DEFAULT_CHUNK_SIZE = 8192
DEFAULT_PANEL_ORDER = 64
DEFAULT_QUADRATURE_BACKEND = "composite"
DEFAULT_MULTIPOLES = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class PhaseShiftRiccatiV3bConfig:
    radius_ratio: float = DEFAULT_RADIUS_RATIO
    y_max: float = DEFAULT_Y_MAX
    sigma_ratio: float = DEFAULT_SIGMA_RATIO
    buffer_scale: float = DEFAULT_BUFFER_SCALE
    buffer_offset: float = DEFAULT_BUFFER_OFFSET
    chunk_size: int | None = DEFAULT_CHUNK_SIZE
    panel_order: int = DEFAULT_PANEL_ORDER
    low_y_series_threshold: float = 1.0e-3
    reference_compatible: bool = True
    backend: str = "chunked_table"
    quadrature_backend: str = DEFAULT_QUADRATURE_BACKEND

    def __post_init__(self) -> None:
        if self.radius_ratio <= 1.0:
            raise ValueError("radius_ratio must be greater than one.")
        if self.y_max <= 0.0:
            raise ValueError("y_max must be positive.")
        if self.sigma_ratio <= 0.0:
            raise ValueError("sigma_ratio must be positive.")
        if self.buffer_scale < 0.0:
            raise ValueError("buffer_scale must be nonnegative.")
        if self.buffer_offset < 0.0:
            raise ValueError("buffer_offset must be nonnegative.")
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError("chunk_size must be positive or None.")
        if self.panel_order < 2:
            raise ValueError("panel_order must be at least 2.")
        if self.low_y_series_threshold <= 0.0:
            raise ValueError("low_y_series_threshold must be positive.")
        if self.backend not in {"chunked_table", "sliding_window"}:
            raise ValueError("backend must be 'chunked_table' or 'sliding_window'.")
        if self.quadrature_backend not in {"composite", "auto", "scipy", "numpy"}:
            raise ValueError("quadrature_backend must be 'composite', 'auto', 'scipy', or 'numpy'.")


def default_l_sum_max(k0: float) -> int:
    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    return int(4.0 * k0 + 3.0)


def nk_for_k0(k0: float) -> int:
    """Return the validated production quadrature schedule for high-k scans."""
    k0 = float(k0)
    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    if k0 < 1.0e2:
        return 256
    if k0 < 3.0e2:
        return 1024
    if k0 < 1.0e3:
        return 4096
    if k0 < 3.0e3:
        return 2**13
    if k0 < 1.0e4:
        return 2**15
    if k0 <= 3.0e4:
        return 2**16
    raise ValueError("k0 exceeds configured validation range 3e4.")


@lru_cache(maxsize=8)
def _cached_legendre_nodes_weights(nk: int, backend: str) -> tuple[np.ndarray, np.ndarray, str]:
    if backend == "auto":
        selected_backend = "scipy" if roots_legendre is not None else "numpy"
    else:
        selected_backend = backend

    if selected_backend == "scipy":
        if roots_legendre is None:
            raise RuntimeError("SciPy roots_legendre requested but scipy.special is unavailable.")
        nodes, weights = roots_legendre(nk)
    elif selected_backend == "numpy":
        nodes, weights = leggauss(nk)
    else:
        raise ValueError("backend must be 'auto', 'scipy', or 'numpy'.")
    return nodes, weights, selected_backend


def gauss_legendre_y_grid(
    nk: int,
    y_max: float = DEFAULT_Y_MAX,
    *,
    quadrature_backend: str = "auto",
    panel_order: int = DEFAULT_PANEL_ORDER,
) -> tuple[np.ndarray, np.ndarray, str]:
    if nk < 2:
        raise ValueError("nk must be at least 2.")
    if y_max <= 0.0:
        raise ValueError("y_max must be positive.")

    if quadrature_backend == "composite":
        if panel_order < 2:
            raise ValueError("panel_order must be at least 2.")
        if nk % panel_order != 0:
            raise ValueError("composite quadrature requires nk to be divisible by panel_order.")
        panel_count = nk // panel_order
        panel_nodes, panel_weights, panel_backend = _cached_legendre_nodes_weights(panel_order, "auto")
        edges = np.linspace(0.0, y_max, panel_count + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        half_widths = 0.5 * np.diff(edges)
        y = centers[:, None] + half_widths[:, None] * panel_nodes[None, :]
        wy = half_widths[:, None] * panel_weights[None, :]
        return y.reshape(-1), wy.reshape(-1), f"composite_{panel_order}_{panel_backend}"

    nodes, weights, selected_backend = _cached_legendre_nodes_weights(nk, quadrature_backend)
    y = 0.5 * (nodes + 1.0) * y_max
    wy = 0.5 * y_max * weights
    return y, wy, selected_backend


def _sinhc(u: np.ndarray) -> np.ndarray:
    u2 = u * u
    out = np.empty_like(u)
    small = np.abs(u) < 1.0e-4
    out[small] = 1.0 + u2[small] / 6.0 + u2[small] * u2[small] / 120.0
    out[~small] = np.sinh(u[~small]) / u[~small]
    return out


def _series_from_coefficients(u: np.ndarray, terms: tuple[tuple[int, float], ...]) -> np.ndarray:
    total = np.zeros_like(u)
    for power, coefficient in terms:
        total = total + coefficient * np.power(u, power)
    return total


_LOW_U_SERIES = {
    0: ((2, 2.0), (4, 1.0 / 3.0), (6, 1.0 / 60.0), (8, 1.0 / 2520.0), (10, 1.0 / 181440.0)),
    1: ((3, 2.0 / 3.0), (5, 1.0 / 15.0), (7, 1.0 / 420.0), (9, 1.0 / 22680.0)),
    2: ((4, 2.0 / 15.0), (6, 1.0 / 105.0), (8, 1.0 / 3780.0), (10, 1.0 / 249480.0)),
    3: ((5, 2.0 / 105.0), (7, 1.0 / 945.0), (9, 1.0 / 41580.0), (11, 1.0 / 3243240.0)),
    4: ((6, 2.0 / 945.0), (8, 1.0 / 10395.0), (10, 1.0 / 540540.0), (12, 1.0 / 48648600.0)),
    5: ((7, 2.0 / 10395.0), (9, 1.0 / 135135.0), (11, 1.0 / 8108100.0), (13, 1.0 / 827026200.0)),
}


def source_weight_array_dimensionless(
    y: np.ndarray,
    wy: np.ndarray,
    *,
    max_multipole: int = 5,
    sigma_ratio: float = DEFAULT_SIGMA_RATIO,
    low_y_series_threshold: float = 1.0e-3,
) -> dict[int, np.ndarray]:
    """Return stable V3 source quadrature weights for `L=0..max_multipole`.

    These are the Level 2 `f_L(k)` weights rewritten in the dimensionless
    variable `y = k/k0`. The closed forms for `L >= 2` contain removable
    cancellations near `y=0`; V3 replaces that region by analytic series in
    `u = y / sigma_ratio**2`.
    """
    if sigma_ratio <= 0.0:
        raise ValueError("sigma_ratio must be positive.")
    if low_y_series_threshold <= 0.0:
        raise ValueError("low_y_series_threshold must be positive.")
    if max_multipole < 0 or max_multipole > 5:
        raise ValueError("max_multipole must lie in [0, 5].")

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
            2: prefactor
            * base
            * 2.0
            * s2
            * ((u * u + 3.0) * _sinhc(u) - 3.0 * cosh_u),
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
                density_by_l[ell][small] = prefactor * base[small] * s2 * _series_from_coefficients(u_small, terms)

    return {ell: wy * density_by_l[ell] for ell in range(0, max_multipole + 1)}


def _initial_spherical_values(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    j0 = np.sin(z) / z
    y0 = -np.cos(z) / z
    j1 = np.sin(z) / z**2 - np.cos(z) / z
    y1 = -np.cos(z) / z**2 - np.sin(z) / z
    return j0, y0, j1, y1


def _active_order_mask(
    order: int,
    k: np.ndarray,
    buffer_scale: float,
    buffer_offset: float,
    reference_compatible: bool,
) -> np.ndarray:
    buffer = buffer_scale * np.power(k, 1.0 / 3.0) + buffer_offset
    if order == 0:
        return np.ones_like(k, dtype=bool)
    if reference_compatible:
        return (order - 1) <= k + buffer
    return order <= k + buffer


def clebsch_l1_p1(l_value: int) -> float:
    return 3.0 * (l_value + 1.0)


def clebsch_l0_p1(l_value: int) -> float:
    return 2.0 * l_value + 1.0


def clebsch_l2_p1(l_value: int) -> float:
    return (
        5.0
        * l_value
        * (l_value + 1.0)
        * (2.0 * l_value + 1.0)
        / ((2.0 * l_value + 3.0) * (2.0 * l_value - 1.0))
    )


def clebsch_l2_p2(l_value: int) -> float:
    return 15.0 * (l_value + 2.0) * (l_value + 1.0) / (2.0 * (2.0 * l_value + 3.0))


def clebsch_l3_p1(l_value: int) -> float:
    return 21.0 * l_value * (l_value + 1.0) * (l_value + 2.0) / (8.0 * l_value * (l_value + 2.0) - 10.0)


def clebsch_l3_p2(l_value: int) -> float:
    return 35.0 * (l_value + 3.0) * (l_value + 2.0) * (l_value + 1.0) / (
        2.0 * (2.0 * l_value + 3.0) * (2.0 * l_value + 5.0)
    )


def clebsch_l4_p1(l_value: int) -> float:
    numerator = 81.0 * (l_value - 1.0) * l_value * (l_value + 1.0) * (l_value + 2.0) * (2.0 * l_value + 1.0)
    denominator = 4.0 * (2.0 * l_value + 5.0) * (2.0 * l_value + 3.0) * (2.0 * l_value - 1.0) * (2.0 * l_value - 3.0)
    return numerator / denominator


def clebsch_l4_p2(l_value: int) -> float:
    return 45.0 * (l_value + 3.0) * (l_value + 2.0) * (l_value + 1.0) * l_value / (
        2.0 * (2.0 * l_value - 1.0) * (2.0 * l_value + 3.0) * (2.0 * l_value + 7.0)
    )


def clebsch_l4_p3(l_value: int) -> float:
    return 315.0 * (l_value + 4.0) * (l_value + 3.0) * (l_value + 2.0) * (l_value + 1.0) / (
        8.0 * (2.0 * l_value + 3.0) * (2.0 * l_value + 5.0) * (2.0 * l_value + 7.0)
    )


def clebsch_l5_p1(l_value: int) -> float:
    numerator = 165.0 * (l_value - 1.0) * l_value * (l_value + 1.0) * (l_value + 2.0) * (l_value + 3.0)
    denominator = 4.0 * (2.0 * l_value + 7.0) * (2.0 * l_value + 5.0) * (2.0 * l_value - 1.0) * (2.0 * l_value - 3.0)
    return numerator / denominator


def clebsch_l5_p2(l_value: int) -> float:
    numerator = 385.0 * (l_value + 4.0) * (l_value + 3.0) * (l_value + 2.0) * (l_value + 1.0) * l_value
    denominator = 8.0 * (2.0 * l_value - 1.0) * (2.0 * l_value + 3.0) * (2.0 * l_value + 5.0) * (2.0 * l_value + 9.0)
    return numerator / denominator


def clebsch_l5_p3(l_value: int) -> float:
    numerator = 693.0 * (l_value + 5.0) * (l_value + 4.0) * (l_value + 3.0) * (l_value + 2.0) * (l_value + 1.0)
    denominator = 8.0 * (2.0 * l_value + 3.0) * (2.0 * l_value + 5.0) * (2.0 * l_value + 7.0) * (2.0 * l_value + 9.0)
    return numerator / denominator


def _phase_shift_riccati_table_chunk(
    k: np.ndarray,
    radius_ratio: float,
    max_order: int,
    *,
    buffer_scale: float,
    buffer_offset: float,
    reference_compatible: bool,
) -> dict[str, np.ndarray | int]:
    n_nodes = len(k)
    z_boundary = k
    z_eval = k * radius_ratio
    shape = (max_order + 1, n_nodes)

    total = np.zeros(shape, dtype=np.complex128)
    total_prime = np.zeros(shape, dtype=np.complex128)
    incident = np.zeros(shape, dtype=float)
    incident_prime = np.zeros(shape, dtype=float)
    active = np.zeros(shape, dtype=bool)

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
        mask = _active_order_mask(
            order,
            k,
            buffer_scale=buffer_scale,
            buffer_offset=buffer_offset,
            reference_compatible=reference_compatible,
        )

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
            np.isfinite(real_amplitude)
            & np.isfinite(real_amplitude_prime)
            & np.isfinite(phase.real)
            & np.isfinite(phase.imag)
        )
        good = mask & finite

        total[order, good] = real_amplitude[good] * phase[good]
        total_prime[order, good] = real_amplitude_prime[good] * phase[good]
        incident[order, good] = j_eval[good]
        incident_prime[order, good] = j_eval_prime[good]
        active[order, good] = True

    store_order(0, j0_b, y0_b, j0_x, y0_x, j0_x, y0_x)
    store_order(1, j1_b, y1_b, j1_x, y1_x, j0_x, y0_x)

    j_prev_b, j_curr_b = j0_b, j1_b
    y_prev_b, y_curr_b = y0_b, y1_b
    j_prev_x, j_curr_x = j0_x, j1_x
    y_prev_x, y_curr_x = y0_x, y1_x

    for order in range(1, max_order):
        next_order = order + 1
        next_mask = _active_order_mask(
            next_order,
            k,
            buffer_scale=buffer_scale,
            buffer_offset=buffer_offset,
            reference_compatible=reference_compatible,
        )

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
        "total": total,
        "total_prime": total_prime,
        "incident": incident,
        "incident_prime": incident_prime,
        "active_mode_count": int(np.count_nonzero(active)),
    }


_MULTIPOLE_TERM_SPECS = {
    0: ((0, clebsch_l0_p1, 1.0, "real"),),
    1: ((1, clebsch_l1_p1, 2.0, "imag"),),
    2: ((0, clebsch_l2_p1, 1.0, "real"), (2, clebsch_l2_p2, -2.0, "real")),
    3: ((1, clebsch_l3_p1, 2.0, "imag"), (3, clebsch_l3_p2, -2.0, "imag")),
    4: (
        (0, clebsch_l4_p1, 1.0, "real"),
        (2, clebsch_l4_p2, -2.0, "real"),
        (4, clebsch_l4_p3, 2.0, "real"),
    ),
    5: (
        (1, clebsch_l5_p1, 2.0, "imag"),
        (3, clebsch_l5_p2, -2.0, "imag"),
        (5, clebsch_l5_p3, 2.0, "imag"),
    ),
}


def _scattered_pair_from_table(
    table: dict[str, np.ndarray | int],
    left: int,
    right: int,
) -> tuple[np.ndarray, np.ndarray]:
    total = table["total"]
    total_prime = table["total_prime"]
    incident = table["incident"]
    incident_prime = table["incident_prime"]
    scattered_left = total[left] - incident[left]
    scattered_right = total[right] - incident[right]
    scattered_prime_left = total_prime[left] - incident_prime[left]
    scattered_prime_right = total_prime[right] - incident_prime[right]
    pair = (
        incident[left] * np.conjugate(scattered_right)
        + scattered_left * incident[right]
        + scattered_left * np.conjugate(scattered_right)
    )
    pair_prime = (
        incident_prime[left] * np.conjugate(scattered_right)
        + incident[left] * np.conjugate(scattered_prime_right)
        + scattered_prime_left * incident[right]
        + scattered_left * incident_prime[right]
        + scattered_prime_left * np.conjugate(scattered_right)
        + scattered_left * np.conjugate(scattered_prime_right)
    )
    return pair, pair_prime


def _project_pair(pair: np.ndarray, projection: str) -> np.ndarray:
    if projection == "real":
        return np.real(pair)
    if projection == "imag":
        return np.imag(pair)
    raise ValueError(f"unknown projection {projection!r}")


def _accumulate_multipole_table_chunk(
    k: np.ndarray,
    weights_by_multipole: dict[int, np.ndarray],
    *,
    radius_ratio: float,
    l_sum_max: int,
    monopole_l_sum_max: int,
    multipoles: tuple[int, ...],
    buffer_scale: float,
    buffer_offset: float,
    reference_compatible: bool,
) -> dict[str, object]:
    table = _phase_shift_riccati_table_chunk(
        k,
        radius_ratio,
        max_order=l_sum_max,
        buffer_scale=buffer_scale,
        buffer_offset=buffer_offset,
        reference_compatible=reference_compatible,
    )

    max_multipole = max(multipoles)
    a_values = np.zeros(max_multipole + 1, dtype=float)
    da_dx_values = np.zeros(max_multipole + 1, dtype=float)
    product_term_count = 0

    for ell in multipoles:
        weight = weights_by_multipole[ell]
        for offset, coefficient_fn, factor, projection in _MULTIPOLE_TERM_SPECS[ell]:
            order_stop = monopole_l_sum_max if ell == 0 else l_sum_max - ell + 1
            for order in range(0, order_stop):
                coefficient = coefficient_fn(order)
                if coefficient == 0.0:
                    continue
                pair, pair_prime = _scattered_pair_from_table(table, order, order + offset)
                a_values[ell] += coefficient * factor * float(np.dot(weight, _project_pair(pair, projection)))
                da_dx_values[ell] += coefficient * factor * float(np.dot(weight, _project_pair(pair_prime, projection)))
                product_term_count += 1

    return {
        "a_values": a_values,
        "da_dx_values": da_dx_values,
        "active_mode_count": int(table["active_mode_count"]),
        "product_term_count": int(product_term_count),
    }


def estimate_dense_table_memory_bytes(k0: float, nk: int, *, l_sum_max: int | None = None) -> int:
    if l_sum_max is None:
        l_sum_max = default_l_sum_max(k0)
    order_count = l_sum_max + 2
    complex_arrays = 2
    float_arrays = 2
    bool_arrays = 1
    return int(order_count * nk * (complex_arrays * 16 + float_arrays * 8 + bool_arrays))


def estimate_chunked_table_memory_bytes(k0: float, chunk_size: int, *, l_sum_max: int | None = None) -> int:
    if l_sum_max is None:
        l_sum_max = default_l_sum_max(k0)
    return estimate_dense_table_memory_bytes(k0, chunk_size, l_sum_max=l_sum_max)


def _normalize_multipoles(multipoles: tuple[int, ...] | list[int] | None) -> tuple[int, ...]:
    if multipoles is None:
        multipoles = DEFAULT_MULTIPOLES
    normalized = tuple(sorted(set(int(ell) for ell in multipoles)))
    if not normalized:
        raise ValueError("at least one multipole must be requested.")
    if normalized[0] < 1 or normalized[-1] > 5:
        raise ValueError("V3 supports multipoles in [1, 5].")
    return normalized


def partial_wave_multipoles_v3b(
    k0: float,
    *,
    nk: int = DEFAULT_NK,
    l_sum_max: int | None = None,
    config: PhaseShiftRiccatiV3bConfig | None = None,
    multipoles: tuple[int, ...] | list[int] | None = None,
    include_b0: bool = True,
) -> dict[str, float | int | str]:
    if k0 <= 0.0:
        raise ValueError("k0 must be positive.")
    if nk < 2:
        raise ValueError("nk must be at least 2.")
    if config is None:
        config = PhaseShiftRiccatiV3bConfig()
    requested_multipoles = _normalize_multipoles(multipoles)
    evaluation_multipoles = ((0,) if include_b0 else ()) + requested_multipoles
    max_multipole = max(requested_multipoles)
    default_l_sum = default_l_sum_max(k0)
    if l_sum_max is None:
        monopole_l_sum_max = default_l_sum
        l_sum_max = max(default_l_sum, max_multipole)
    else:
        monopole_l_sum_max = l_sum_max
    if l_sum_max < max_multipole:
        raise ValueError("l_sum_max must be at least the largest requested multipole.")

    start = time.perf_counter()
    y, wy, selected_quadrature_backend = gauss_legendre_y_grid(
        nk,
        config.y_max,
        quadrature_backend=config.quadrature_backend,
        panel_order=config.panel_order,
    )
    weights_by_multipole = source_weight_array_dimensionless(
        y,
        wy,
        max_multipole=max_multipole,
        sigma_ratio=config.sigma_ratio,
        low_y_series_threshold=config.low_y_series_threshold,
    )
    k = k0 * y

    chunk_size = nk if config.chunk_size is None else min(int(config.chunk_size), nk)
    a_values = np.zeros(max_multipole + 1, dtype=float)
    da_dx_values = np.zeros(max_multipole + 1, dtype=float)
    active_mode_count = 0
    product_term_count = 0
    chunk_count = 0

    for start_idx in range(0, nk, chunk_size):
        end_idx = min(start_idx + chunk_size, nk)
        chunk_weights = {ell: weights_by_multipole[ell][start_idx:end_idx] for ell in evaluation_multipoles}
        if config.backend == "chunked_table":
            chunk = _accumulate_multipole_table_chunk(
                k[start_idx:end_idx],
                chunk_weights,
                radius_ratio=config.radius_ratio,
                l_sum_max=l_sum_max,
                monopole_l_sum_max=monopole_l_sum_max,
                multipoles=evaluation_multipoles,
                buffer_scale=config.buffer_scale,
                buffer_offset=config.buffer_offset,
                reference_compatible=config.reference_compatible,
            )
        else:
            raise ValueError("V3 generalized multipoles currently require backend='chunked_table'.")
        a_values[: len(chunk["a_values"])] += chunk["a_values"]
        da_dx_values[: len(chunk["da_dx_values"])] += chunk["da_dx_values"]
        active_mode_count += int(chunk["active_mode_count"])
        product_term_count += int(chunk["product_term_count"])
        chunk_count += 1

    b_values = -da_dx_values
    t_values = -a_values / config.radius_ratio
    runtime_s = time.perf_counter() - start

    finite_values = []
    if include_b0:
        finite_values.extend([a_values[0], da_dx_values[0]])
    for ell in requested_multipoles:
        finite_values.extend([a_values[ell], da_dx_values[ell]])
    finite = np.isfinite(finite_values).all()
    status = "ok" if finite else "nonfinite"

    dense_memory_bytes = estimate_dense_table_memory_bytes(k0, nk, l_sum_max=l_sum_max)
    v3b_memory_bytes = estimate_chunked_table_memory_bytes(k0, chunk_size, l_sum_max=l_sum_max)

    row: dict[str, float | int | str] = {
        "k0": float(k0),
        "radius_ratio": float(config.radius_ratio),
        "nk": int(nk),
        "y_max": float(config.y_max),
        "sigma_ratio": float(config.sigma_ratio),
        "l_sum_max": int(l_sum_max),
        "max_order": int(l_sum_max),
        "max_multipole": int(max_multipole),
        "multipoles": ",".join(str(ell) for ell in requested_multipoles),
        "include_b0": bool(include_b0),
        "chunk_size": int(chunk_size),
        "chunk_count": int(chunk_count),
        "panel_order": int(config.panel_order),
        "backend": str(config.backend),
        "quadrature_backend": str(selected_quadrature_backend),
        "active_mode_count": int(active_mode_count),
        "product_term_count": int(product_term_count),
        "dense_table_memory_mb_est": float(dense_memory_bytes / 1024.0**2),
        "v3b_working_memory_mb_est": float(v3b_memory_bytes / 1024.0**2),
        "runtime_s": float(runtime_s),
        "status": status,
        "method": f"phase_shift_riccati_v3b_L1_to_L{max_multipole}_{config.backend}",
    }
    for ell in requested_multipoles:
        row[f"a{ell}"] = float(a_values[ell])
        row[f"da{ell}_dx"] = float(da_dx_values[ell])
        row[f"b{ell}"] = float(b_values[ell])
        row[f"t{ell}"] = float(t_values[ell])
    if include_b0:
        row["a0_scattered"] = float(a_values[0])
        row["da0_dx"] = float(da_dx_values[0])
        row["b0"] = float(b_values[0])
    return row
