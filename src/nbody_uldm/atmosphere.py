"""Earth and exponential-atmosphere response for a repulsive quadratic photon coupling.

Lengths are in metres, masses are rest energies in eV. Wind is the total signed
speed-weighted current along the asymptotic flow at a horizontal-wind site.
Scalar multipoles use the mean incident momentum as their polar axis.
"""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.constants import G, c, electron_volt, hbar
from scipy.special import erf

HBARC = hbar * c / electron_volt
MATERIAL_FACTOR = 4 * np.pi * G / c**2
G_NATURAL = G * electron_volt**2 / (hbar * c**5)


@dataclass(frozen=True)
class EarthAtmosphere:
    radius_m: float = 6371000.0
    scale_height_m: float = 8500.0
    earth_potential_per_d_m2: float = MATERIAL_FACTOR * 5514 * 0.00191823
    air_potential_per_d_m2: float = MATERIAL_FACTOR * 1.225 * 0.001254328126673094

    def __post_init__(self):
        vals = tuple(vars(self).values())
        if not all(np.isfinite(vals)) or min(vals[:2]) <= 0 or min(vals[2:]) < 0:
            raise ValueError(
                "Require positive lengths and nonnegative finite potentials."
            )


@dataclass(frozen=True)
class Halo:
    speed_m_s: float = 220000.0
    boost_m_s: float = 232000.0
    escape_m_s: float | None = 544000.0
    rho_GeV_cm3: float = 0.40
    lab_y_max: float | None = None

    def __post_init__(self):
        if not np.isfinite(self.speed_m_s) or self.speed_m_s <= 0:
            raise ValueError("speed_m_s must be positive and finite")
        if not np.isfinite(self.boost_m_s) or self.boost_m_s < 0:
            raise ValueError("boost_m_s must be finite and nonnegative")
        if not np.isfinite(self.rho_GeV_cm3) or self.rho_GeV_cm3 < 0:
            raise ValueError("invalid halo energy density")
        if self.lab_y_max is None and self.escape_m_s is None:
            raise ValueError("specify lab_y_max for an untruncated Galactic halo")
        for value in (self.escape_m_s, self.lab_y_max):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("velocity cutoffs must be positive and finite")

    @property
    def y_max(self):
        cutoff = (
            np.inf
            if self.escape_m_s is None
            else (self.escape_m_s + self.boost_m_s) / self.speed_m_s
        )
        return min(cutoff, self.lab_y_max) if self.lab_y_max is not None else cutoff

    @property
    def pressure_pa(self):
        return self.rho_GeV_cm3 * 1e15 * electron_volt * (self.speed_m_s / c) ** 2


@dataclass(frozen=True)
class ProbeSphere:
    radius_m: float = 0.01
    density_kg_m3: float = 20000.0
    photon_charge: float = 1e-4 * (
        -1.4 + 8.2 * 79 / 197 + 7.7 * 79 * 78 / 197 ** (4 / 3)
    )

    def __post_init__(self):
        if (
            not all(np.isfinite(tuple(vars(self).values())))
            or min(self.radius_m, self.density_kg_m3) <= 0
            or self.photon_charge < 0
        ):
            raise ValueError(
                "require positive radius and density, nonnegative photon charge"
            )

    def screening_factor(self, coupling):
        """3[1-tanh(s)/s]/s² for a local, slowly varying external gradient."""
        _check_coupling(coupling)
        s2 = (
            self.radius_m**2
            * MATERIAL_FACTOR
            * self.density_kg_m3
            * self.photon_charge
            * coupling
        )
        if s2 < 1e-4:
            return 1 - 2 * s2 / 5 + 17 * s2**2 / 105
        s = np.sqrt(s2)
        return 3 * (1 - np.tanh(s) / s) / s2


def _check_coupling(coupling):
    if not np.isfinite(coupling) or coupling < 0:
        raise ValueError("require finite nonnegative quadratic photon coupling")


def _shift_factor(mass_eV, coupling, halo):
    _check_coupling(coupling)
    if not np.isfinite(mass_eV) or mass_eV <= 0:
        raise ValueError("require positive finite rest energy in eV")
    return (
        2
        * np.pi
        * G_NATURAL
        * halo.rho_GeV_cm3
        * 1e15
        * HBARC**3
        * coupling
        / mass_eV**2
    )


def fractional_alpha_shift(mass_eV, coupling, intensity, halo=Halo()):
    """Time/ensemble-mean delta alpha/alpha for a normalized intensity."""
    return _shift_factor(mass_eV, coupling, halo) * np.asarray(intensity)


def gradient_acceleration(
    mass_eV, coupling, outward_gradient_per_m, probe=ProbeSphere(), halo=Halo()
):
    """Inward acceleration in m/s² of an isolated sphere in the external gradient."""
    return (
        probe.photon_charge
        * c**2
        * probe.screening_factor(coupling)
        * fractional_alpha_shift(mass_eV, coupling, outward_gradient_per_m, halo)
    )


def _heights(heights_m):
    h = np.atleast_1d(np.asarray(heights_m, dtype=float))
    if h.ndim != 1 or not h.size or not np.all(np.isfinite(h)) or np.any(h < 0):
        raise ValueError("require a nonempty vector of nonnegative heights in metres")
    return h


def static_field(coupling, heights_m=(1.0, 10.0), *, earth=EarthAtmosphere()):
    """Return B and outward dB/dh (1/m), with B(infinity)=1."""
    from ._atmosphere_sphere import static_profile

    _check_coupling(coupling)
    return static_profile(earth, coupling, _heights(heights_m))


@dataclass
class AtmosphericMoments:
    """Scalar orientation multipoles about physical wind; current is at the equator.

    Non-requested observables are None. Bounds refer to a possible omission
    of opaque low-speed modes and the planar wind bounce tail, separately
    from discretization or model error.
    """

    S0: np.ndarray | None
    J0: np.ndarray | None
    S1: np.ndarray | None
    J1: np.ndarray | None
    wind_pa: np.ndarray | None
    wind_error_bound_pa: np.ndarray
    S0_error_bound: np.ndarray
    J0_error_bound_per_m: np.ndarray
    methods: tuple


@lru_cache(maxsize=256)
def _gauss(n):
    return leggauss(n)


def _segments(lo, hi, halo, extras=()):
    edges = [lo, hi, *extras]
    if halo.escape_m_s is not None:
        edges.append(abs(halo.escape_m_s - halo.boost_m_s) / halo.speed_m_s)
    return sorted({x for x in edges if lo <= x <= hi})


def _speed_nodes(lo, hi, halo, order, extras=()):
    x, w = _gauss(order)
    edges = _segments(lo, hi, halo, extras)
    for a, b in zip(edges, edges[1:]):
        yield from zip((b - a) * x / 2 + (a + b) / 2, (b - a) * w / 2)


def _angular_measure(y, halo, order):
    """Quadrature for dP/(dy dmu), mu = incident direction dot mean flow."""
    a = halo.boost_m_s / halo.speed_m_s
    minimum = -1.0
    norm = 1.0
    if halo.escape_m_s is not None:
        z = halo.escape_m_s / halo.speed_m_s
        norm = erf(z) - 2 * z * np.exp(-z * z) / np.sqrt(np.pi)
        if a * y > 0:
            minimum = max(-1.0, (y * y + a * a - z * z) / (2 * a * y))
        elif y * y + a * a > z * z:
            minimum = 1.0
    x, w = _gauss(order)
    width = max(0.0, 1 - minimum) / 2
    mu = 1 - width * (1 - x)
    weight = (
        (2 / np.sqrt(np.pi))
        * y
        * y
        / norm
        * np.exp(-((y - a) ** 2) - 2 * y * a * (1 - mu))
        * width
        * w
    )
    return mu, weight


@lru_cache(maxsize=32)
def _free_moments(halo):
    integral = np.zeros(2)
    for y, dy in _speed_nodes(0.0, halo.y_max, halo, 48):
        mu, p = _angular_measure(y, halo, 48)
        integral += dy * np.array([p.sum(), y * y * (p @ mu)])
    return integral


def free_wind_pa(halo=Halo()):
    """Homogeneous-halo signed current in Pa, on the selected lab support."""
    return float(halo.pressure_pa * _free_moments(halo)[1])


@lru_cache(maxsize=128)
def _angular_basis(count):
    # The imaginary current kernel is polynomial in incident cosine of
    # degree <= 2*lmax-1. Azimuthal averaging around the wind axis gives
    # <P_l(khat.rhat)> = P_l(0) P_l(khat.what) at a horizontal-wind site.
    length = max(2 * count, 4)
    x, w = _gauss(length)
    P = legvander(x, length - 1)
    derivative = np.zeros_like(P[:, :count])
    derivative[:, 1:] = (
        np.arange(1, count) * (P[:, : count - 1] - x[:, None] * P[:, 1:count])
    ) / (1 - x[:, None] ** 2)
    axis = legvander(0.0, length - 1).ravel()
    projection = (
        P[:, ::2].T * w * ((np.arange(0, length, 2) + 0.5) * axis[::2])[:, None]
    )
    return P[:, :count], derivative, projection


def _shell(radial, derivative, k0, r, y, mu, p, need_wind):
    ell = np.arange(len(radial))
    scalar = (2 * ell + 1) * p.sum()
    S0 = scalar @ abs(radial) ** 2
    J0 = 2 * scalar @ (radial.conj() * derivative).real
    dipole = 6 * (p @ mu) * ell[1:]
    S1 = dipole @ (radial[:-1] * radial[1:].conj()).imag
    J1 = (
        dipole
        @ (
            derivative[:-1] * radial[1:].conj() + radial[:-1] * derivative[1:].conj()
        ).imag
    )
    wind = np.zeros_like(S0)
    if need_wind:
        P, dP, projection = _angular_basis(len(ell))
        coeff = ((2 * ell + 1) * 1j ** (ell % 4))[:, None] * radial
        kernel = ((P @ coeff).conj() * (dP @ coeff)).imag
        even = legvander(mu, 2 * (len(projection) - 1))[:, ::2]
        wind = ((p * mu) @ even) @ (projection @ kernel) * y / (k0 * r)
    return np.array([S0, J0, S1, J1, wind])


def atmospheric_moments(
    mass_eV,
    coupling,
    heights_m=(1.0, 10.0),
    *,
    earth=EarthAtmosphere(),
    halo=Halo(),
    order=None,
    observables=("field", "gradient", "wind"),
    handoff=100.0,
    ell_extra=0,
    low_k=0.003
):
    """Compute atmospheric moments at the supplied heights.

    handoff is the per-mode k*R split, low_k the small-k expansion ceiling
    (set to zero to use direct spherical modes). order controls integration. Its default is 64 for gradients and 12 otherwise.
    The fractional-shift perturbation and test-body approximations are separate
    applicability conditions. An ArithmeticError indicates unsupported modes.
    """
    from ._atmosphere_sphere import radial_modes

    _check_coupling(coupling)
    h = _heights(heights_m)
    if not np.isfinite(mass_eV) or mass_eV <= 0:
        raise ValueError("require positive finite rest energy in eV")
    if isinstance(observables, str):
        observables = (observables,)
    selected = set(observables)
    if not selected or not selected <= {"field", "gradient", "wind"}:
        raise ValueError("observables must select field, gradient, or wind")
    if order is None:
        order = 64 if "gradient" in selected else 12
    if not isinstance(order, Integral) or not 2 <= order <= 256:
        raise ValueError("quadrature order must be between 2 and 256")
    if not isinstance(ell_extra, Integral) or ell_extra < 0:
        raise ValueError("ell_extra must be a nonnegative integer")
    if (
        not np.isfinite(handoff)
        or handoff <= 0
        or not 0 <= low_k <= 0.01
        or low_k >= handoff
    ):
        raise ValueError(
            "require positive handoff and 0 <= low_k <= 0.01 below handoff"
        )
    k0 = mass_eV / HBARC * halo.speed_m_s / c
    K = k0 * earth.radius_m
    hi = min(halo.y_max, handoff / K)
    lo_end = min(hi, low_k / K)
    total = np.zeros((5, len(h)))
    err = np.zeros((3, len(h)))
    methods = []
    need_wind = "wind" in selected
    earth_V = earth.earth_potential_per_d_m2 * coupling
    air_V = earth.air_potential_per_d_m2 * coupling
    if max(earth_V, air_V) == 0:
        prob, wind = _free_moments(halo)
        total[0], total[4] = prob, wind
        methods.append("transparent")
    else:
        # A rigorous evanescent-layer bound can justify omission at high
        # opacity, including its sign uncertainty. Require negligible absolute
        # S, R*J and normalized W before using this shortcut.
        if air_V > 0 and np.all(h < earth.scale_height_m):
            max_k = hi * k0
            if earth_V >= max(air_V, max_k**2) and air_V * np.exp(-1) > max_k**2:
                from ._atmosphere_sphere import slow_mode_bounds

                sb, jb, wb = slow_mode_bounds(max_k, earth, coupling, h)
                logs = np.array([sb, jb, wb + np.log(hi / k0)])
                if np.max(
                    logs + np.array([0, np.log(earth.radius_m), 0])[:, None]
                ) < np.log(1e-22):
                    # Round a subnormal upper bound UP when converting to double.
                    err = np.exp(np.maximum(logs, np.log(np.finfo(float).tiny)))
                    methods.append("bounded opaque spherical contribution")
                    lo_end = 0.0
                    hi = 0.0

        if lo_end > 0:
            # At leading order R0 is static and 3 R1/k is finite. The first
            # nonzero phase current comes from their interference. Evaluate
            # that coefficient at a small finite wave number, never at k=0.
            probe_K = 0.003
            kp = probe_K / earth.radius_m
            R, dR = radial_modes(kp, earth, coupling, h, ell_extra=ell_extra)
            B, dB = static_field(coupling, h, earth=earth)
            transmission = 3 * (R[0].conj() * R[1]).real / (kp * (earth.radius_m + h))
            s1 = 6 * (R[0] * R[1].conj()).imag
            j1 = 6 * (dR[0] * R[1].conj() + R[0] * dR[1].conj()).imag
            for y, dy in _speed_nodes(0.0, lo_end, halo, order):
                mu, p = _angular_measure(y, halo, max(12, order))
                weight = dy * p.sum()
                directed = dy * y * y * (p @ mu)
                total[0] += weight * B**2
                total[1] += weight * 2 * B * dB
                total[2] += directed * (K / probe_K) ** 2 * s1
                total[3] += directed * (K / probe_K) ** 2 * j1
                total[4] += directed * transmission
            methods.append("low-k finite-mode coefficient")

        if hi > lo_end:
            threshold = np.sqrt(earth_V) / k0
            for y, dy in _speed_nodes(lo_end, hi, halo, order, [threshold]):
                radial, dR = radial_modes(
                    k0 * y, earth, coupling, h, ell_extra=ell_extra
                )
                mu, p = _angular_measure(y, halo, max(12, order, 2 * len(radial) + 3))
                total += dy * _shell(
                    radial, dR, k0, earth.radius_m + h, y, mu, p, need_wind
                )
            methods.append("finite-k spherical")
        split = min(halo.y_max, handoff / K)
        if split < halo.y_max:
            from ._atmosphere_plane import plane_average

            result = plane_average(
                mass_eV,
                earth,
                halo,
                coupling,
                h,
                split,
                halo.y_max,
                order,
                need_wind=need_wind,
            )
            err[2] += result["wind_omission_bound"]
            for i, key in enumerate(("S0", "J0", "S1", "J1", "wind")):
                total[i] += result[key]
            methods.append("planar with far-side occupation")
    if not np.all(np.isfinite(total)):
        raise ArithmeticError("nonfinite atmospheric response")
    return AtmosphericMoments(
        total[0] if "field" in selected else None,
        total[1] if "gradient" in selected else None,
        total[2] if "field" in selected else None,
        total[3] if "gradient" in selected else None,
        total[4] * halo.pressure_pa if need_wind else None,
        err[2] * halo.pressure_pa,
        err[0],
        err[1],
        tuple(methods),
    )


@dataclass(frozen=True)
class VerticalWind:
    """Signed outward current in Pa. Arrays have (orientation, height) axes.

    The bounds cover omitted modes and numerical evaluation estimates returned
    by the kernels. Speed/angle refinement and propagation model discrepancies
    are assessed separately. A closed planar band alone does not imply zero
    total current.
    """
    orientations: tuple[str, str]
    heights_m: np.ndarray
    spherical_pa: np.ndarray
    planar_pa: np.ndarray
    total_pa: np.ndarray
    spherical_error_bound_pa: np.ndarray
    error_bound_pa: np.ndarray
    planar_active: bool
    planar_closed: bool
    exact_zero: np.ndarray
    methods: tuple[str, ...]


def _directed_speed_moment(lo, hi, halo, order):
    """Integral of y² times the incoming directional cosine on one speed band."""
    total = 0.0
    for y, dy in _speed_nodes(lo, hi, halo, order):
        mu, weights = _angular_measure(y, halo, max(16, order))
        total += dy * y**2 * (weights @ mu)
    return total


def vertical_wind(mass_eV, coupling, heights_m=(1., 10.), *, earth=EarthAtmosphere(),
                  halo=Halo(), order=12, ell_extra=0, handoff=100., low_k=.003):
    """Outward speed-weighted current for winds from overhead and from below.

    Each row uses the full Galactic halo. The local radial axis points upward
    in both rows. The planar term is conserved with height. To resolve its
    cancellation in a height difference, difference the spherical term.
    """
    from ._vertical_sphere import low_radial, opaque_radial_logbound, pole_shell
    from ._vertical_plane import plane_radial_average

    _check_coupling(coupling)
    h = _heights(heights_m)
    if not np.isfinite(mass_eV) or mass_eV <= 0:
        raise ValueError("require positive finite rest energy in eV")
    if not isinstance(order, Integral) or not 2 <= order <= 256:
        raise ValueError("quadrature order must be between 2 and 256")
    if not isinstance(ell_extra, Integral) or ell_extra < 0:
        raise ValueError("ell_extra must be a nonnegative integer")
    if not np.isfinite(handoff) or handoff <= 0 or not 0 <= low_k <= .01 or low_k >= handoff:
        raise ValueError("require positive handoff and 0 <= low_k <= 0.01 below handoff")
    k0 = mass_eV / HBARC * halo.speed_m_s / c
    K = k0 * earth.radius_m
    split = min(handoff/K, halo.y_max)
    low_end = min(low_k/K, split)
    shape = (2, h.size)
    sphere = np.zeros(shape)
    serr = np.zeros(shape)
    plane = np.zeros(2)
    perr = np.zeros(2)
    signs = np.array([-1., 1.])
    earth_V = coupling * earth.earth_potential_per_d_m2
    air_V = coupling * earth.air_potential_per_d_m2
    planar_active = split < halo.y_max
    closed = planar_active and k0 * halo.y_max <= np.sqrt(earth_V)
    exact_zero = np.full(shape, halo.rho_GeV_cm3 == 0 or halo.boost_m_s == 0)
    methods = []
    if exact_zero.all():
        methods.append("zero density or isotropic stationary halo")
    elif earth_V == 0 and air_V == 0:
        s = _directed_speed_moment(0., split, halo, 48)
        sphere[:] = (signs*s)[:, None]
        if planar_active:
            plane = signs*_directed_speed_moment(split, halo.y_max, halo, 48)
        methods.append("transparent")
    else:
        omit_sphere = False
        kmax = k0*split
        if (air_V/np.e > kmax**2 and earth_V >= max(air_V, kmax**2)
                and np.all(h < earth.scale_height_m)):
            # Conservative unit probability upper bound for the spherical band.
            log_bound = opaque_radial_logbound(kmax, earth, coupling, h) + np.log(split/k0)
            if np.max(log_bound) < np.log(1e-30):
                serr[:] = np.exp(np.maximum(log_bound, np.log(np.finfo(float).tiny)))
                omit_sphere = True
                methods.append("bounded spherical contribution")

        if not omit_sphere and low_end > 0:
            radial = low_radial(earth, coupling, h)
            directed = _directed_speed_moment(0., low_end, halo, order)
            static_term = signs[:, None]*directed*radial
            sphere += static_term
            # Finite-mode checks at kR=0.003 give deviations up to 1.12e-5.
            # This is a sampled truncation allowance, not an analytic bound.
            serr += 3e-5 * (K*low_end/0.003)**2 * np.abs(static_term)
            methods.append("low-k radial Wronskian")

        if not omit_sphere and split > low_end:
            for y, dy in _speed_nodes(low_end, split, halo, order, [np.sqrt(earth_V)/k0]):
                # The phase-current kernel is a product of two partial-wave sums.
                kr = k0*y*(earth.radius_m + np.max(h))
                nang = max(16, int(np.ceil(1.15*kr + 5*np.cbrt(kr))) + ell_extra + order + 16)
                mu, weights = _angular_measure(y, halo, nang)
                value, error = pole_shell(k0, y, earth, coupling, h, mu, weights, ell_extra=ell_extra)
                sphere += dy*value
                serr += dy*error
            methods.append("finite-k spherical")

        if planar_active:
            plane, perr, closed = plane_radial_average(
                mass_eV, earth, halo, coupling, split, halo.y_max, order)
            methods.append("closed planar band" if closed else "planar transmitted flux")
    scale = halo.pressure_pa
    planar_pa = np.broadcast_to((plane*scale)[:, None], shape).copy()
    spherical_pa = sphere*scale
    total_pa = spherical_pa + planar_pa
    if not all(np.all(np.isfinite(x)) for x in (total_pa, serr, perr)):
        raise ArithmeticError("nonfinite vertical-current result or bound")
    spherical_error = serr*scale
    error = spherical_error + (perr*scale)[:, None]
    return VerticalWind(("overhead", "from_below"), h.copy(), spherical_pa, planar_pa,
                        total_pa, spherical_error, error, planar_active, bool(closed),
                        exact_zero, tuple(methods))
