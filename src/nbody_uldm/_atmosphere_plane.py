"""Local planar propagation and halo averaging near a spherical Earth.

The exponential-atmosphere Jost, Airy and WKB modes follow the archived
two_spheres_surface_20261112_v3/v4/v11/v12 studies. The far-side occupations
use incoherently summed interior chords as in v13/ray_occupation.py, and
the speed/normal-speed split is the v18/field_grid.py construction.
"""

from functools import lru_cache
from math import atan, exp, expm1, hypot, log, log1p, pi, sqrt

import mpmath as mp
import numpy as np
from scipy.constants import c, electron_volt, hbar
from scipy.integrate import quad
from scipy.special import airy, airye, erf, i1e, roots_legendre


@lru_cache(maxsize=16)
def _gauss(order):
    return roots_legendre(order)


def _intervals(edges, order):
    nodes, weights = _gauss(order)
    lower, upper = edges[:-1], edges[1:]
    half = 0.5 * (upper - lower)
    return (
        (lower[:, None] + half[:, None] * (1 + nodes)).ravel(),
        (half[:, None] * weights).ravel(),
    )


def _exact_modes(p, air, earth, scale, heights):
    """Complex normal modes with unit laboratory-side/interior incidence."""
    with mp.workdps(40):
        p, air, earth, scale = map(mp.mpf, (p, air, earth, scale))
        q = mp.sqrt(p * p - earth)
        if air == 0:
            reflection = (p - q) / (p + q)
            lower_amplitude = 2 * q / (p + q) if q.imag == 0 else 0
            upper, upper_derivative, lower, lower_derivative = [], [], [], []
            for height in heights:
                out = mp.exp(1j * p * float(height))
                a, b = mp.conj(out), reflection * out
                upper.append(a + b)
                upper_derivative.append(1j * p * (b - a))
                lower.append(lower_amplitude * out)
                lower_derivative.append(1j * p * lower[-1])
            return upper, upper_derivative, lower, lower_derivative, q, reflection

        nu = 2j * p * scale
        t0 = 2 * scale * mp.sqrt(air)
        incoming_norm = mp.gamma(1 + nu) * (t0 / 2) ** (-nu)
        outgoing_norm = mp.conj(incoming_norm)
        admixture = 2 * mp.sin(mp.pi * nu) / mp.pi

        def basis(t):
            regular = mp.besseli(nu, t)
            recessive = mp.besselk(nu, t)
            regular_prime = -t / (4 * scale) * (
                mp.besseli(nu - 1, t) + mp.besseli(nu + 1, t)
            )
            recessive_prime = t / (4 * scale) * (
                mp.besselk(nu - 1, t) + mp.besselk(nu + 1, t)
            )
            return regular, regular_prime, recessive, recessive_prime

        base_i, base_di, base_k, base_dk = basis(t0)
        denominator = base_di + 1j * q * base_i
        robin_mix = -(base_dk + 1j * q * base_k) / denominator
        normal = incoming_norm / (robin_mix - 1 / admixture)
        reflection = normal / (admixture * outgoing_norm)
        if q.imag == 0 and q.real > 0:
            lower_factor = 2j * q / mp.conj(base_di - 1j * q * base_i)
        else:
            lower_factor = 0
        upper, upper_derivative, lower, lower_derivative = [], [], [], []
        for height in heights:
            if height == 0:
                value = -normal / (2 * scale * denominator)
                upper.append(value)
                upper_derivative.append(-1j * q * value)
                regular, regular_prime = base_i, base_di
            else:
                t = t0 * mp.exp(-float(height) / (2 * scale))
                regular, regular_prime, recessive, recessive_prime = basis(t)
                upper.append(normal * (recessive + robin_mix * regular))
                upper_derivative.append(normal * (recessive_prime + robin_mix * regular_prime))
            lower.append(lower_factor * mp.conj(regular))
            lower_derivative.append(lower_factor * mp.conj(regular_prime))
        return upper, upper_derivative, lower, lower_derivative, q, reflection


def _closed_airy(p, air, earth, scale, heights):
    """Flux-normalized closed-channel Airy mode with scaled forbidden tail."""
    kappa = sqrt(earth - p * p)

    def basis(height):
        log_ratio = log(air / (p * p)) - height / scale
        delta = expm1(log_ratio)
        if abs(delta) < 1e-4:
            width = (scale * p) ** (2 / 3)
            g = 1 - 2 * delta / 5 + 43 * delta * delta / 175
            dg = -2 / 5 + 86 * delta / 175
            xi = width * delta * g
            dxi = -width * (1 + delta) * (g + delta * dg) / scale
            factor = (width * g / (p * p)) ** 0.25
            slope = -(1 + delta) * dg / (4 * scale * g)
        else:
            s = sqrt(abs(delta))
            phase = s - atan(s) if delta > 0 else log1p(s) - 0.5 * log_ratio - s
            xi = np.copysign((3 * scale * p * phase) ** (2 / 3), delta)
            dxi = -sqrt(p * p * delta / xi)
            factor = (xi / (p * p * delta)) ** 0.25
            slope = 0.25 * (dxi / xi + (1 + delta) / (scale * delta))
        if xi > 0:
            functions = airye(xi)
            exponent = (2 / 3) * xi ** 1.5
        else:
            functions, exponent = airy(xi), 0.0
        return factor, slope, dxi, functions, exponent

    _, slope0, dxi0, (ai0, aip0, bi0, bip0), exponent0 = basis(0)
    num = dxi0 * aip0 + (slope0 - kappa) * ai0
    den = dxi0 * bip0 + (slope0 - kappa) * bi0
    normalize = 2 * sqrt(pi * p) / hypot(den, num * exp(-2 * exponent0))
    intensity, derivative = [], []
    for height in heights:
        factor, slope, dxi, (ai, aip, bi, bip), exponent = basis(height)
        relative_exp = exp(2 * (exponent - exponent0))
        scaled_ai = den * ai - num * relative_exp * bi
        scaled_aip = den * aip - num * relative_exp * bip
        common = normalize * factor * exp(-exponent)
        intensity.append((common * scaled_ai) ** 2)
        derivative.append(2 * common**2 * scaled_ai * (slope * scaled_ai + dxi * scaled_aip))
    return np.array(intensity), np.array(derivative)


def _channels(p, air, earth, scale, heights):
    """Intensities and height derivatives, including the lower p/q factor."""
    closed = p * p <= earth
    if air == 0:
        q = np.emath.sqrt(p * p - earth)
        reflection = (p - q) / (p + q)
        reflected = reflection * np.exp(2j * p * heights)
        upper = np.abs(1 + reflected) ** 2
        lower = np.full_like(heights, 0.0 if closed else 4 * p * q / (p + q) ** 2)
        return upper, lower, -4 * p * reflected.imag, np.zeros_like(heights), abs(reflection) ** 2
    if closed and p * scale >= 20:
        upper, slope = _closed_airy(p, air, earth, scale, heights)
        return upper, np.zeros_like(heights), slope, np.zeros_like(heights), 1.0

    if not closed and (p * p - air) * scale * scale >= 400:
        q, p0 = sqrt(p * p - earth), sqrt(p * p - air)
        slope0 = -air / (4 * scale * p0 * p0)
        reflection = (p0 - q + 1j * slope0) / (p0 + q - 1j * slope0)
        atmosphere = air * np.exp(-heights / scale)
        local = np.sqrt(p * p - atmosphere)
        phase = np.array([
            quad(lambda h: sqrt(p * p - air * exp(-h / scale)), 0.0, height)[0]
            for height in heights
        ])
        reflected = reflection * np.exp(2j * phase)
        upper = p / local * np.abs(1 + reflected) ** 2
        reflection_probability = abs(reflection) ** 2
        transmission = 4 * p0 * q / ((p0 + q) ** 2 + slope0**2)
        lower = p / local * transmission
        amplitude_derivative = -atmosphere / (2 * scale * local**2)
        return (upper, lower,
                upper * amplitude_derivative - 4 * p * reflected.imag,
                lower * amplitude_derivative, reflection_probability)

    with mp.workdps(40):
        upper, du, lower, dl, q, reflection = _exact_modes(p, air, earth, scale, heights)
        upper_intensity = np.array([float(abs(u)**2) for u in upper])
        upper_slope = np.array([float(2 * mp.re(mp.conj(u) * d)) for u, d in zip(upper, du)])
        if closed:
            return (upper_intensity, np.zeros_like(heights),
                    upper_slope, np.zeros_like(heights), 1.0)
        factor = p / q.real
        lower_intensity = np.array([float(factor * abs(u)**2) for u in lower])
        lower_slope = np.array([float(2 * factor * mp.re(mp.conj(u) * d)) for u, d in zip(lower, dl)])
        return upper_intensity, lower_intensity, upper_slope, lower_slope, float(abs(reflection)**2)


def _halo_speed_cells(lo, hi, boost, escape, normal, order, need_wind):
    cut = abs(escape - boost)
    candidates = [cut, 1.0, 2.0, 3.0, 4.0]
    if need_wind and 0 < boost and normal < escape < np.inf:
        # At fixed normal speed the Galactic cutoff intersects the circle
        # at tangent speed |boost +/- sqrt(escape**2 - normal**2)|.
        transverse_cut = sqrt((escape - normal) * (escape + normal))
        candidates.extend(hypot(normal, boost + sign * transverse_cut) for sign in (-1, 1))
    edges = np.unique([lo, hi, *[v for v in candidates if lo < v < hi]])
    return _intervals(edges, order)


def _halo_angle_parameters(y, boost, escape):
    beta = 2 * y * boost
    minimum_chi = (y*y + boost*boost - escape*escape) / (2 * y * boost)
    return beta, np.clip(minimum_chi, -1.0, 1.0)


def _scalar_moments(y, boost, beta, minimum_chi):
    length = 1 - minimum_chi
    width = length * beta
    area = length * np.divide(-np.expm1(-width), width, out=np.ones_like(width), where=width != 0)
    mean = 1 - 0.5 * length
    small = width < 1e-3
    mean[small] += length[small] * (width[small] / 12 - width[small]**3 / 720)
    mean[~small] = 1 - 1 / beta[~small] + length[~small] / np.expm1(width[~small])
    return 0.5 * area * np.exp(-(y - boost)**2), 3 * mean


def _azimuth_current(y, boost, beta, minimum_chi, sin_entry, order):
    """Full-circle mean of cos(phi) times the unnormalized Galactic density."""
    y, beta, minimum_chi, sin_entry = np.broadcast_arrays(y, beta, minimum_chi, sin_entry)
    magnitude = np.abs(sin_entry)
    argument = beta * magnitude
    exponent = -(y - boost)**2 - beta * (1 - magnitude)
    result = np.zeros_like(magnitude)
    full = minimum_chi <= -magnitude
    result[full] = np.exp(exponent[full]) * i1e(argument[full])
    partial = (minimum_chi > -magnitude) & (minimum_chi < magnitude)
    cutoff = np.arccos(minimum_chi[partial] / magnitude[partial])
    nodes, weights = _gauss(order)
    cosine = np.cos(0.5 * cutoff[:, None] * (1 + nodes))
    result[partial] = cutoff / (2 * pi) * np.sum(
        weights * cosine * np.exp(exponent[partial, None] - argument[partial, None] * (1 - cosine)), axis=1
    )
    return result * np.sign(sin_entry)


def _lower_directions(normal, y, threshold):
    theta = np.arccos(np.clip(normal / y, 0, 1))
    qi = sqrt(max(0.0, (normal - threshold) * (normal + threshold)))
    interior = np.arctan2(np.sqrt((y - normal) * (y + normal)), qi)
    return 2 * interior - theta, pi - 2 * interior


def _lower_azimuth_current(y, boost, beta, minimum_chi, entry, step, reflection, order):
    # The measured tangential direction is the local outgoing ray. At earlier
    # entry points the Galactic occupation sees a different signed angle.
    if reflection <= 0:
        return _azimuth_current(y, boost, beta, minimum_chi, np.sin(entry), order), 0.0
    if reflection >= 1:
        return np.zeros_like(y), 1.0
    # A direct positive-weight average is stable near the escape cutoff.
    terms = min(512, max(1, int(np.ceil(log(1e-10) / log(reflection)))))
    indices = np.arange(terms)[:, None]
    sine = np.sin(entry - indices * step)
    occupations = _azimuth_current(y, boost, beta, minimum_chi, sine, order)
    weights = (1 - reflection) * reflection**indices
    result = np.sum(weights * occupations, axis=0)
    return result, reflection**terms


def plane_average(mass_eV, earth, halo, coupling, heights, y_min, y_max, order,
                  *, need_wind=True):
    """Return S/J multipoles and equatorial wind over the specified speed band.

    The dipoles use the physical wind direction as polar axis. The derivative
    freezes the local near/far-side occupations. Wind is scaled by
    rho_infinity,mass * v0**2. The speed band is not separately normalized.
    wind_omission_bound bounds omitted far-side bounce terms, in the same
    dimensionless units as wind. underflow identifies wholly suppressed
    intensity rows whose positive value lies outside double precision.
    """
    heights = np.atleast_1d(np.asarray(heights, dtype=float))
    k0 = mass_eV * electron_volt / (hbar * c) * halo.speed_m_s / c
    boost = halo.boost_m_s / halo.speed_m_s
    escape = np.inf if halo.escape_m_s is None else halo.escape_m_s / halo.speed_m_s
    norm = 1.0 if np.isinf(escape) else erf(escape) - 2 * escape * exp(-escape**2) / sqrt(pi)
    y_min, y_max = float(y_min), min(float(y_max), escape + boost, float(halo.y_max))
    air, solid = (coupling * earth.air_potential_per_d_m2,
                  coupling * earth.earth_potential_per_d_m2)
    scale = earth.scale_height_m
    output = {name: np.zeros_like(heights) for name in
              ("S0", "J0", "S1", "J1", "wind", "wind_omission_bound")}
    output["underflow"] = np.zeros(heights.shape, dtype=bool)
    if y_min >= y_max:
        return output
    threshold = sqrt(solid) / k0
    edge_candidates = [y_min, escape - boost, 1.0, 2.0, 3.0, 4.0,
                       20 / (k0 * scale), sqrt(air + (20 / scale)**2) / k0, threshold]
    if need_wind and np.isfinite(escape):
        edge_candidates.extend([escape, sqrt(max(0.0, (escape - boost) * (escape + boost)))])
    edge_candidates.extend(sqrt(air * exp(-h / scale)) / k0 for h in heights)
    edges = np.unique([0.0, y_max, *[v for v in edge_candidates if 0 < v < y_max]])
    if air > (k0 * y_max) ** 2:
        # Deep screening confines what survives to the high-normal-speed tail.
        # Resolve this tail in log distance from the support endpoint.
        log_edges = -np.log1p(-edges[:-1] / y_max)
        edges = np.unique([*log_edges, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 28.0, 32.0])
        nodes, weights = _intervals(edges, order)
        weights *= y_max * np.exp(-nodes)
        nodes = -y_max * np.expm1(-nodes)
    elif 0 < threshold < y_max:
        # The square-root onset of the open interior changes the occupation.
        around = threshold * np.array([0.95, 0.995, 1.005, 1.05])
        edges = np.unique([*edges, *around[(around > 0) & (around < y_max)]])
        nodes, weights = _intervals(edges, order)
    else:
        nodes, weights = _intervals(edges, order)

    factor = 2 / (sqrt(pi) * norm)
    for normal, normal_weight in zip(nodes, weights):
        y, y_weight = _halo_speed_cells(max(y_min, normal), y_max, boost, escape, normal, order, need_wind)
        measure = y * y_weight * factor * normal_weight
        if boost == 0:
            beta = np.zeros_like(y)
            minimum_chi = np.where(y <= escape, -1.0, 1.0)
        else:
            beta, minimum_chi = _halo_angle_parameters(y, boost, escape)
        monopole, conditional_dipole = _scalar_moments(y, boost, beta, minimum_chi)
        upper, lower, upper_grad, lower_grad, reflection = _channels(k0 * normal, air, solid, scale, heights)
        isotropic_weight = np.dot(measure, monopole)
        output["S0"] += isotropic_weight * (upper + lower)
        output["J0"] += isotropic_weight * (upper_grad + lower_grad)
        if boost == 0:
            continue
        axial = normal / y
        dipole_upper = np.dot(measure, -axial * conditional_dipole * monopole)
        output["S1"] += dipole_upper * upper
        output["J1"] += dipole_upper * upper_grad
        if need_wind:
            tangent = np.sqrt((1 - axial) * (1 + axial))
            current_measure = measure * y * y * tangent
            azimuth = _azimuth_current(y, boost, beta, minimum_chi, tangent, order)
            output["wind"] += np.dot(current_measure, azimuth) * upper
        if normal <= threshold or not np.any(lower):
            continue
        entry, step = _lower_directions(normal, y, threshold)
        if reflection < 1:
            geometric = (1 - reflection) * np.exp(1j * entry) / (
                (1 - reflection) - reflection * np.expm1(-1j * step)
            )
            dipole_lower = np.dot(measure, geometric.real * conditional_dipole * monopole)
            output["S1"] += dipole_lower * lower
            output["J1"] += dipole_lower * lower_grad
        if not need_wind:
            continue
        azimuth, tail = _lower_azimuth_current(
            y, boost, beta, minimum_chi, entry, step, reflection, order
        )
        output["wind"] += np.dot(current_measure, azimuth) * lower
        output["wind_omission_bound"] += tail * np.dot(
            current_measure, np.exp(-(y - boost)**2)
        ) * lower
    output["underflow"] = output["S0"] == 0
    return output
