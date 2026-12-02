"""Height-independent radial wind from local planar atmospheric channels."""

from math import ceil, exp, log, log1p, pi, sqrt

import mpmath as mp
import numpy as np
from scipy.constants import c, electron_volt, hbar
from scipy.special import gammainc

from ._atmosphere_plane import _exact_modes, _intervals, _lower_directions


def _transmission(p, air, solid, scale):
    """Flux transmission of a mode incident on the atmosphere from above."""
    threshold = sqrt(solid)
    if p <= threshold:
        return 0.0, 0.0
    q = sqrt((p - threshold) * (p + threshold))
    if air == 0:
        # The physical limit is exact. The floating-point product can be
        # one ulp above it for almost transparent channels.
        return min(1.0, 4 * (p / (p + q)) * (q / (p + q))), 0.0

    # Use the same propagating WKB channel as the horizontal calculation.
    if (p * p - air) * scale * scale >= 400:
        p_surface = sqrt(p * p - air)
        slope = air / (4 * scale * p_surface**2)
        if slope / p_surface <= 0.02:
            transmission = 4 * p_surface * q / ((p_surface + q)**2 + slope**2)
            return min(1.0, transmission), 0.0

    # At the interface the upper mode is a pure transmitted wave. Its
    # boundary amplitude gives T directly even when reflection rounds to 1.
    with mp.workdps(40):
        upper, _, _, _, q_exact, _ = _exact_modes(p, air, solid, scale, (0.0,))
        transmission = q_exact.real / p * abs(upper[0])**2
        numeric = float(transmission)
    if not np.isfinite(numeric) or numeric > 1 + 16 * np.finfo(float).eps:
        raise ArithmeticError("planar atmospheric transmission violates flux conservation")
    # Retain an upper bound when a positive transmission is too small to
    # have a useful relative representation in double precision.
    if numeric < np.finfo(float).tiny:
        return 0.0, np.finfo(float).tiny
    return min(1.0, numeric), 0.0


def _density(y, boost, escape, direction):
    separation = (y - boost)**2 + 2 * y * boost * (1 - direction)
    return np.where(separation <= escape**2, np.exp(-separation), 0.0)


def _direct_entry_edges(normal, threshold, boost, escape, sign):
    """Cutoff speeds for upper incidence and the first refracted chord."""
    cut2 = escape**2 - boost**2
    upper2 = cut2 - 2 * sign * boost * normal
    q = sqrt((normal - threshold) * (normal + threshold))
    # X=y²-normal². The first chord has
    # y*cos(entry) = [normal*q² + (2*q-normal)*X]/(q²+X).
    constant = normal**2 - cut2
    linear = q**2 + constant - 2 * sign * boost * (2 * q - normal)
    product = q**2 * (constant - 2 * sign * boost * normal)
    discriminant = linear**2 - 4 * product
    edges = [sqrt(upper2)] if upper2 > 0 else []
    if discriminant >= 0:
        root = -0.5 * (linear + np.copysign(sqrt(discriminant), linear))
        for value in (root, product / root if root else 0.0):
            if value > 0:
                edges.append(sqrt(normal**2 + value))
    return edges


def _pole_average(normal, threshold, boost, escape, lo, hi, order, transmission):
    edges = [lo, hi, 1.0, 2.0, 3.0, 4.0]
    if np.isfinite(escape):
        edges.extend([abs(escape - boost)])
        for sign in (-1, 1):
            edges.extend(_direct_entry_edges(normal, threshold, boost, escape, sign))
    speeds, weights = _intervals(np.unique([v for v in edges if lo <= v <= hi]), order)
    measure = speeds**2 * weights
    upper = _density(speeds, boost, escape, np.array([1, -1])[:, None] * normal / speeds)

    # T(1-T)^j is the occupation weight of the jth earlier entry.
    # log1p retains the reflection exponent when T is very small.
    if transmission == 1:
        bounces, weights_by_bounce, tail = np.array([0]), np.ones(1), 0.0
    else:
        decay = log1p(-transmission)
        target = log(1e-10)
        count = 512 if 512 * decay > target else ceil(target / decay)
        bounces = np.arange(count)
        weights_by_bounce = transmission * np.exp(bounces * decay)
        tail = exp(count * decay)
    entry, step = _lower_directions(normal, speeds, threshold)
    cosine = np.cos(entry - bounces[:, None] * step)
    lower = np.array([
        weights_by_bounce @ _density(speeds, boost, escape, sign * cosine)
        for sign in (-1, 1)
    ])
    midpoint = (lower - upper) @ measure
    remainder = tail * np.dot(measure, np.exp(-(speeds - boost)**2))
    rounding = 16 * np.finfo(float).eps * ((lower + upper) @ measure)
    return midpoint, remainder + rounding


def plane_radial_average(mass_eV, earth, halo, coupling, y_min, y_max, order):
    """Pole currents in units of rho_mass*v0² on a whole-halo speed band.

    Returns the overhead and below currents, absolute omission bounds in the
    same order, and closure of all planar channels on the nonempty band.
    Quadrature and propagation errors are assessed separately. The stationary
    normal flux is conserved across all sample heights.
    """
    k0 = mass_eV * electron_volt / (hbar * c) * halo.speed_m_s / c
    boost = halo.boost_m_s / halo.speed_m_s
    escape = np.inf if halo.escape_m_s is None else halo.escape_m_s / halo.speed_m_s
    norm = 1.0 if np.isinf(escape) else gammainc(1.5, escape**2)
    y_min, y_max = float(y_min), min(float(y_max), halo.y_max)
    current, bounds = np.zeros(2), np.zeros(2)
    if y_min >= y_max or (np.isfinite(escape) and y_max <= boost - escape):
        return current, bounds, False
    solid = coupling * earth.earth_potential_per_d_m2
    air = coupling * earth.air_potential_per_d_m2
    scale = earth.scale_height_m
    threshold = sqrt(solid) / k0
    if threshold >= y_max:
        return current, bounds, True
    if boost == 0:
        return current, bounds, False

    edges = [threshold, y_max, y_min, 1.0, 2.0, 3.0, 4.0,
             sqrt(air) / k0, sqrt(air + (20 / scale)**2) / k0]
    if np.isfinite(escape):
        edges.extend([abs(escape - boost), escape + boost])
        for sign in (-1, 1):
            edges.append((y_min**2 + boost**2 - escape**2) / (2 * sign * boost))
            edges.append((y_max**2 + boost**2 - escape**2) / (2 * sign * boost))
    nodes, weights = _intervals(np.unique([v for v in edges if threshold <= v <= y_max]), order)
    factor = 2 / (sqrt(pi) * norm)
    for normal, weight in zip(nodes, weights):
        transmission, small_bound = _transmission(k0 * normal, air, solid, scale)
        lo = max(y_min, normal)
        if small_bound:
            # Either exterior occupation is at most one in this measure.
            bounds += (factor * weight * normal) * small_bound * (y_max**3 - lo**3) / 3
        if transmission == 0:
            continue
        average, omission = _pole_average(normal, threshold, boost, escape, lo, y_max, order, transmission)
        # A unit mode traveling upward inside has flux +qT. The p/q
        # phase-space conversion gives +pT, opposite to the upper −pT.
        weight_flux = factor * weight * normal * transmission
        current += weight_flux * average
        bounds += weight_flux * omission
    # A positive open-channel contribution and its bound may both round to
    # zero after multiplication by the quadrature weights.
    return current, np.maximum(bounds, np.nextafter(0.0, 1.0)), False
