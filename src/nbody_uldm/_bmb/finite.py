"""BMB exterior multipoles with stable radial functions near and beyond the turning point."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ive, spherical_jn, spherical_yn

from . import dm_wind_momentum_current_optimized as current
from . import dm_wind_pressure_tensor_reference as tensor_ref
from . import dm_wind_pressure_tensor_v2 as tensor_v2
from . import dm_wind_pressure_tensor_v3 as tensor
from . import dm_wind_thin_born_force as wind
from . import high_k_phase_shift_riccati_v3b as gradient
from .quadrature import bmb_quadrature


_MAX_TABLE_ORDER = 8192
_RADIAL_TABLE_BYTES = 32 * 1024**2
_WEAK_SERIES_MAX_U = 1e-8


@dataclass
class _MatchedWave:
    incident: np.ndarray
    incident_derivative: np.ndarray
    scattered: np.ndarray
    scattered_derivative: np.ndarray
    s_matrix: np.ndarray


def _deep_forbidden_ratio(order, x, *, modified):
    """Return x times f_(ell+1)/f_ell by backward continued fraction.

    This is only used in the small-argument or Bessel-underflow regime,
    where the regular solution has no zero near the matching surface.
    """
    sign = 1.0 if modified else -1.0
    depth = max(48, math.ceil(24 * float(max(x)) / (order + 1))) if modified else 48
    ratio = np.zeros_like(x)
    for ell in range(order + depth, order - 1, -1):
        ratio = x * (x / (2 * ell + 3 + sign * ratio))
    return ratio


def _large_modified_ratio(order, x):
    """Scaled half-integer Bessel I ratio with the exponentially tiny branch omitted."""
    def polynomial(ell):
        term = np.ones_like(x)
        value = np.ones_like(x)
        for n in range(1, ell + 1):
            term *= -(ell + n) * (ell - n + 1) / (2 * n * x)
            value += term
            if np.all(np.abs(term) <= 1e-18 * np.abs(value)):
                break
        return value

    return polynomial(order + 1) / polynomial(order)


def _interior_surface_pair(order, k, U):
    """Return a common scaling of D and (D' - ell D) at xi=1."""
    q_squared = k * k - U
    d = np.ones_like(k)
    reduced_derivative = np.zeros_like(k)

    propagating = q_squared > 0.0
    if np.any(propagating):
        q = np.sqrt(q_squared[propagating])
        value = spherical_jn(order, q)
        reduced = -q * spherical_jn(order + 1, q)
        underflow = (value == 0.0) & (reduced == 0.0)
        if np.any(underflow):
            if np.any(q[underflow] >= order + 0.5):
                raise FloatingPointError("Interior propagating Bessel pair is unrepresentable")
            value[underflow] = 1.0
            reduced[underflow] = -_deep_forbidden_ratio(order, q[underflow], modified=False)
        d[propagating] = value
        reduced_derivative[propagating] = reduced

    evanescent = q_squared < 0.0
    if np.any(evanescent):
        p = np.sqrt(-q_squared[evanescent])
        reduced = np.empty_like(p)
        large = p >= 1e7
        if np.any(large):
            reduced[large] = p[large] * _large_modified_ratio(order, p[large])
        if np.any(~large):
            x = p[~large]
            numerator = ive(order + 1.5, x)
            denominator = ive(order + 0.5, x)
            good = (denominator > 0.0) & (numerator > 0.0)
            regular = np.empty_like(x)
            regular[good] = x[good] * (numerator[good] / denominator[good])
            if np.any(~good):
                if not np.isfinite(denominator).all():
                    raise FloatingPointError("Interior modified-Bessel ratio is unrepresentable")
                regular[~good] = _deep_forbidden_ratio(order, x[~good], modified=True)
            reduced[~large] = regular
        reduced_derivative[evanescent] = reduced

    # The threshold solution is xi**ell and its reduced derivative is zero.
    scale = np.maximum(np.abs(d), np.abs(reduced_derivative))
    if np.any(scale == 0) or not np.all(np.isfinite(scale)):
        raise FloatingPointError("The regular interior matching pair is unrepresentable")
    return d / scale, reduced_derivative / scale


def _incident_wave(order, k, xi):
    argument = k * xi
    j = spherical_jn(order, argument)
    derivative = (order / xi) * j - k * spherical_jn(order + 1, argument)
    return j, derivative


def _weak_scattered_wave(order, k, xi, U, j, jp):
    """Evaluate the first term in the surface Wronskian divided by its Neumann partner.

    The ratio starts at -k U int_0^1 r**2 j_ell(k*r)**2 dr. For very
    weak steps the direct determinant loses this leading term by cancellation.
    Keeping the real ratio in the matching formula retains elastic unitarity.
    """
    boundary = spherical_jn(order, k)
    previous = spherical_jn(order - 1, k) if order else np.cos(k) / k
    following = spherical_jn(order + 1, k)
    ratio = (-0.5 * U * k) * (boundary * boundary - previous * following)
    phase = (-ratio + 1j) / (1 + ratio * ratio)

    argument = k * xi
    y = spherical_yn(order, argument)
    yp = (order / xi) * y - k * spherical_yn(order + 1, argument)
    scatter = (phase * ratio) * (j + 1j * y)
    scatter_prime = (phase * ratio) * (jp + 1j * yp)
    return scatter, scatter_prime, 1.0 + 2.0 * phase * ratio


def _matched_scattered_wave(order, k, xi, U, j, jp):
    """Return the outgoing correction and S for the exp(-i omega t) convention."""
    if np.isinf(U):
        # Dirichlet: the phase is fixed by the value of the exterior Bessel pair.
        d, reduced_derivative = 0.0, 1.0
    else:
        d, reduced_derivative = _interior_surface_pair(order, k, U)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # The boundary derivative recurrence cancels the common ell/xi term.
        n_real = reduced_derivative * spherical_jn(order, k) + (d * k) * spherical_jn(order + 1, k)
        n_imag = reduced_derivative * spherical_yn(order, k) + (d * k) * spherical_yn(order + 1, k)
        norm = np.hypot(n_real, n_imag)
        phase = n_real / norm - 1j * (n_imag / norm)

        argument = k * xi
        y_scaled = spherical_yn(order, argument) / norm
        yp_scaled = ((order / xi) * y_scaled
                     - k * (spherical_yn(order + 1, argument) / norm))
        # Multiplying the exterior wave by the reciprocal norm first retains
        # its correction even if the outgoing coefficient itself underflows.
        scatter = (-phase * n_real) * (j / norm + 1j * y_scaled)
        scatter_prime = (-phase * n_real) * (jp / norm + 1j * yp_scaled)
        s_matrix = 1.0 - 2.0 * phase * (n_real / norm)

    if not (np.all(np.isfinite(norm) & (norm > 0.0))
            and np.all(np.isfinite(scatter))
            and np.all(np.isfinite(scatter_prime))):
        raise FloatingPointError(
            f"Exterior matching failed at partial wave ell={order}. "
            "Check the active-order buffer and the representable momentum range."
        )
    return scatter, scatter_prime, s_matrix


def _scattered_wave(order, k, xi, U, j, jp):
    if U > _WEAK_SERIES_MAX_U:
        return _matched_scattered_wave(order, k, xi, U, j, jp)

    # The threshold and deeply evanescent modes have a well-conditioned
    # numerator. Apply the weak-step series only on the propagating side,
    # far enough from threshold that similar Bessel values can cancel.
    use_series = U < 1e-3 * k * k
    if not np.any(use_series):
        return _matched_scattered_wave(order, k, xi, U, j, jp)

    with np.errstate(over="ignore", invalid="ignore"):
        weak = _weak_scattered_wave(order, k[use_series], xi, U, j[use_series], jp[use_series])
    if not all(np.isfinite(array).all() for array in weak):
        raise FloatingPointError(f"Weak-step exterior wave is unrepresentable at ell={order}")
    if np.all(use_series):
        return weak

    direct = ~use_series
    matched = _matched_scattered_wave(order, k[direct], xi, U, j[direct], jp[direct])
    combined = tuple(np.empty_like(k, dtype=complex) for _ in range(3))
    for component, weak_values, matched_values in zip(combined, weak, matched):
        component[use_series] = weak_values
        component[direct] = matched_values
    return combined


def matched_exterior(order, k, xi, U):
    """Evaluate an exterior wave and d/dxi. Infinite U selects Dirichlet."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    if not np.all(np.isfinite(k) & (k > 0.0)):
        raise ValueError("Partial-wave momenta must be finite and positive")
    if (not np.isfinite(xi) or xi <= 1.0 or np.isnan(U) or U < 0.0
            or not isinstance(order, int) or not 0 <= order <= _MAX_TABLE_ORDER):
        raise ValueError("Expected xi > 1, U >= 0, and a supported order")
    j, jp = _incident_wave(order, k, xi)
    if U == 0.0:
        zeros = np.zeros_like(k, dtype=complex)
        return _MatchedWave(j, jp, zeros, zeros.copy(), np.ones_like(zeros))
    scattered, scattered_derivative, s_matrix = _scattered_wave(order, k, xi, U, j, jp)
    return _MatchedWave(j, jp, scattered, scattered_derivative, s_matrix)


def _wave_table(k, xi, U, scatter_max, L, buffer_scale, buffer_offset):
    """Retain incident waves that can couple to an active scattered order."""
    active_last = np.minimum(scatter_max, np.floor(k + buffer_scale * np.cbrt(k) + buffer_offset))
    order_count = int(max(active_last)) + L + 1
    shape = (order_count, k.size)
    j = np.zeros(shape)
    jp = np.zeros(shape)
    scattered = np.zeros(shape, dtype=complex)
    scattered_derivative = np.zeros(shape, dtype=complex)
    active_count = 0
    for order in range(order_count):
        needed = order <= active_last + L
        j[order, needed], jp[order, needed] = _incident_wave(order, k[needed], xi)
        active = order <= active_last
        if np.any(active):
            f, fp, _ = _scattered_wave(order, k[active], xi, U, j[order, active], jp[order, active])
            scattered[order, active] = f
            scattered_derivative[order, active] = fp
            active_count += np.count_nonzero(active)
    return (j, jp, scattered, scattered_derivative), int(active_count)


def _correction(j_left, f_left, j_right, f_right):
    """Evaluate (j+f)_left (j+f)_right* − j_left j_right* stably."""
    return (j_left + f_left) * np.conjugate(f_right) + f_left * j_right


def _field_gradient(table, weights, L, xi):
    j, jp, f, fp = table
    a = np.zeros(L + 1)
    derivative = np.zeros(L + 1)
    for degree in range(L + 1):
        weight = weights[degree]
        for offset, coefficient, phase_factor, projection in gradient._MULTIPOLE_TERM_SPECS[degree]:
            count = j.shape[0] - offset
            if count <= 0:
                continue
            left, right = slice(0, count), slice(offset, offset + count)
            coupling = np.array([coefficient(order) for order in range(count)])
            pair = _correction(j[left], f[left], j[right], f[right])
            pair_prime = (
                _correction(jp[left], fp[left], j[right], f[right])
                + _correction(j[left], f[left], jp[right], fp[right])
            )
            project = np.real if projection == "real" else np.imag
            a[degree] += phase_factor * (coupling @ (project(pair) @ weight))
            derivative[degree] += phase_factor * (coupling @ (project(pair_prime) @ weight))
    polar = -a / xi
    polar[0] = 0.0
    return {"a": a, "da_dxi": derivative, "b": -derivative, "t": polar}


def _wind_moment(table, weights, terms_by_degree, K, L, xi):
    j, jp, f, fp = table
    radial = np.zeros(L + 1)
    polar = np.zeros(L + 1)
    for degree, terms in enumerate(terms_by_degree):
        weight = weights[degree]
        for term in terms:
            left, right = term.ell, term.ellp
            if max(left, right) >= j.shape[0]:
                continue
            pair_r = _correction(jp[right], fp[right], j[left], f[left])
            radial[degree] += np.dot(weight, np.imag(term.radial_prefactor * pair_r)) / K
            if term.Ctheta:
                pair_theta = _correction(j[right], f[right], j[left], f[left]) / xi
                polar[degree] += np.dot(weight, np.imag(term.theta_prefactor * pair_theta)) / K
    return {"r": radial, "theta": polar}


def _tensor_moments(table, weights, angular_terms, K, L, xi):
    j, jp, f, fp = table
    jt, ft = j / xi, f / xi
    pairs = {
        "rr": (jp, fp, jp, fp),
        "rtheta": (jp, fp, jt, ft),
        "plus": (jt, ft, jt, ft),
        "minus": (jt, ft, jt, ft),
    }
    result = {}
    for family, (j_left, f_left, j_right, f_right) in pairs.items():
        scattered = np.zeros(L + 1)
        for degree, terms in enumerate(angular_terms[family]):
            weight = weights[degree]
            for term in terms:
                left, right = term.ell, term.ellp
                if max(left, right) >= j.shape[0]:
                    continue
                pair = _correction(j_left[left], f_left[left], j_right[right], f_right[right])
                scattered[degree] += np.dot(weight, np.real(term.prefactor * pair)) / (K * K)
        result[family] = scattered
    return result


def evaluate(kind, K, xi, L, nk, ell_max, sigma_ratio, y_max, *, U,
             buffer_scale=10.0, buffer_offset=3.0, quadrature_backend="auto",
             panel_order=64, chunk_size=None):
    """Evaluate one matched-sphere observable and report convergence settings.

    ell_max caps scattered waves. Incident partners through ell_max+L are
    available, including when the per-node scattering buffer is narrower. The
    internal infinite-U branch represents the exact Dirichlet sphere.
    """
    if not (U >= 0.0 and np.isfinite(K) and K > 0.0
            and np.isfinite(xi) and xi > 1.0 and np.isfinite(sigma_ratio) and sigma_ratio > 0.0
            and np.isfinite(y_max) and y_max > 0.0
            and np.isfinite(buffer_scale) and buffer_scale >= 0.0
            and np.isfinite(buffer_offset) and buffer_offset >= 0.0):
        raise ValueError("Require finite positive K, dispersion and y_max, xi > 1, U >= 0, and nonnegative buffer")
    if not isinstance(L, int) or not 0 <= L <= 5:
        raise ValueError("Finite multipoles require an integer 0 <= L <= 5")
    if kind not in {"gradient", "field", "wind", "tensor"}:
        raise ValueError(f"Unrecognized finite observable {kind!r}")
    k_edge = K * y_max
    edge = k_edge + buffer_scale * np.cbrt(k_edge) + buffer_offset
    if not np.isfinite(edge):
        raise ValueError("The requested partial-wave range is unrepresentable")
    scatter_max = math.ceil(edge) if ell_max is None else ell_max
    if not isinstance(scatter_max, int) or not 0 <= scatter_max <= _MAX_TABLE_ORDER - L:
        raise ValueError(f"Finite calculations support incident table orders through {_MAX_TABLE_ORDER}")

    grid = bmb_quadrature(nk=nk, sigma_ratio=sigma_ratio, y_max=y_max, L_max=L,
                          quadrature_backend=quadrature_backend, panel_order=panel_order)
    y = grid.y
    quadrature = grid.metadata["quadrature_backend"]
    k = K * y
    exterior = xi * k
    if not np.all(np.isfinite(exterior) & (k > 0.0)):
        raise ValueError("The momentum quadrature is outside the exterior radial numeric range")
    weights = grid.weights

    if kind in {"field", "gradient"}:
        vacuum = {}
        accum = {family: np.zeros(L + 1) for family in ("a", "da_dxi", "b", "t")}
    elif kind == "wind":
        weights = {degree: value * y for degree, value in weights.items()}
        vacuum = wind._force_vacuum_multipoles(y, weights, L)
        accum = {family: np.zeros(L + 1) for family in vacuum}
    else:
        vacuum = tensor_ref.vacuum_pressure_multipoles(L, sigma_ratio)
        accum = {family: np.zeros(L + 1) for family in vacuum}

    order_count = min(scatter_max, math.floor(edge)) + L + 1
    # A row has two real incident and two complex scattered arrays. Leave
    # room within the budget for products and their derivative work arrays.
    budget_nodes = max(1, _RADIAL_TABLE_BYTES // (160 * order_count))
    if chunk_size is not None and (not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError("chunk_size must be a positive integer")
    selected_chunk = min(nk, budget_nodes, nk if chunk_size is None else chunk_size)
    actual_scatter_max = int(min(scatter_max, np.floor(np.max(k + buffer_scale * np.cbrt(k) + buffer_offset))))
    active_count = 0
    if U != 0.0:
        if kind == "wind":
            terms = current.sparse_current_coupling_terms(order_count - 1, L)
        elif kind == "tensor":
            terms = tensor_v2.sparse_cvt_coupling_terms(order_count - 1, L)
            terms["minus"] = tensor.sparse_analytic_d_coupling_terms(order_count - 1, L)
        for start in range(0, nk, selected_chunk):
            selection = slice(start, start + selected_chunk)
            table, active = _wave_table(k[selection], xi, U, scatter_max, L, buffer_scale, buffer_offset)
            active_count += active
            chunk_weights = {degree: value[selection] for degree, value in weights.items()}
            if kind in {"field", "gradient"}:
                result = _field_gradient(table, chunk_weights, L, xi)
            elif kind == "wind":
                result = _wind_moment(table, chunk_weights, terms, K, L, xi)
            else:
                result = _tensor_moments(table, chunk_weights, terms, K, L, xi)
            for family in accum:
                accum[family] += result[family]

    for array in (*accum.values(), *vacuum.values()):
        if not np.isfinite(array).all():
            raise FloatingPointError("Finite-sphere moment contains nonfinite values")
    if kind in {"field", "gradient"}:
        out = accum
    else:
        out = {"vacuum": vacuum, "scattered": accum,
               "total": {family: vacuum[family] + accum[family] for family in vacuum}}
    metadata = {
        "K": K, "U": None if np.isinf(U) else U, "xi": xi, "nk": nk, "L_max": L,
        "ell_max": scatter_max, "l_sum_max": scatter_max,
        "scattered_ell_max_used": actual_scatter_max if U != 0 else None,
        "incident_ell_max_used": actual_scatter_max + L if U != 0 else None,
        "sigma_ratio": sigma_ratio, "y_max": y_max,
        "buffer_scale": buffer_scale, "buffer_offset": buffer_offset,
        "active_order_rule": "ell <= min(ell_max, floor(K*y + buffer_scale*cbrt(K*y) + buffer_offset))",
        "chunk_size": selected_chunk, "active_mode_count": active_count,
        "quadrature_backend": quadrature,
        "method": "dirichlet_stable_sphere" if np.isinf(U) else "finite_uniform_sphere",
        "radial_matching": (
            "dirichlet" if np.isinf(U) else "transparent" if U == 0.0
            else "surface_matching_with_weak_step_series" if U <= _WEAK_SERIES_MAX_U
            else "surface_matching"
        ),
        "status": "ok",
    }
    if kind == "tensor":
        metadata["executed_families"] = tuple(vacuum)
        metadata["skipped_families"] = ()
    return out, metadata
