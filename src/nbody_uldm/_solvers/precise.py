"""Independent arbitrary-precision matching for piecewise radial potentials.

Layer radii are in metres, and rho and shell masses are in SI mass units.
The reported forces use a unit incident profile and the package normalization.
Each signed differential is formed at the precision of the field solution.
"""

from dataclasses import dataclass
from functools import lru_cache

from mpmath import mp


@dataclass(frozen=True)
class Shell:
    inner: mp.mpf
    outer: mp.mpf
    density: mp.mpf

    @property
    def mass(self):
        # Use the density in the wave equation and sum the shell volume in
        # the active multiprecision context before normalizing acceleration.
        return 4 * mp.pi / 3 * self.density * (self.outer**3 - self.inner**3)


@dataclass(frozen=True)
class Region:
    inner: mp.mpf
    outer: mp.mpf
    q_squared: mp.mpf


def _number(value):
    result = mp.mpf(str(value))
    if not mp.isfinite(result):
        raise ValueError("matching inputs must be finite")
    return result


def _model(p):
    shells = [
        Shell(*(_number(row[key]) for key in ("r_in_m", "r_out_m", "rho_kg_m3")))
        for row in p["layers"]
    ]
    if len(shells) < 2:
        raise ValueError("matching requires both test masses")
    previous_outer = mp.zero
    for shell in shells:
        if not (previous_outer <= shell.inner < shell.outer) or shell.density < 0:
            raise ValueError("layers must be ascending, nonoverlapping and of nonnegative density")
        previous_outer = shell.outer
    if any(shell.density <= 0 for shell in shells[:2]):
        raise ValueError("both test masses require positive density")
    d = _number(p["coupling"])
    gamma = _number(p["gamma"])
    if d < 0 or gamma <= 0:
        raise ValueError("coupling must be nonnegative and gamma must be positive")
    return shells, d, gamma


def _regions(shells, k_squared, strength):
    regions = []
    left = mp.zero
    for shell in shells:
        if shell.inner > left:
            regions.append(Region(left, shell.inner, k_squared))
        regions.append(Region(shell.inner, shell.outer, k_squared - strength * shell.density))
        left = shell.outer
    regions.append(Region(left, mp.inf, k_squared))
    return regions


@lru_cache(maxsize=4096)
def _basis(ell, q_squared, radius):
    """Radial values, physical radial derivatives, and basis Wronskian."""
    if q_squared == 0:
        first, second = radius**ell, radius**(-ell - 1)
        return (first, ell * first / radius, second, -(ell + 1) * second / radius,
                -(2 * ell + 1) / radius**2)

    q = mp.sqrt(abs(q_squared))
    z = q * radius
    half = ell + mp.mpf(".5")
    prefactor = mp.sqrt(mp.pi / (2 * z))
    if q_squared > 0:
        regular, irregular = mp.besselj, mp.bessely
        slope_sign = -1
        wronskian = 1 / (q * radius**2)
    else:
        regular, irregular = mp.besseli, mp.besselk
        slope_sign = 1
        wronskian = -mp.pi / (2 * q * radius**2)

    first = prefactor * regular(half, z)
    second = prefactor * irregular(half, z)
    first_derivative = ell * first / radius + slope_sign * q * prefactor * regular(half + 1, z)
    second_derivative = ell * second / radius - q * prefactor * irregular(half + 1, z)
    return first, first_derivative, second, second_derivative, wronskian


class _Mode:
    """Outward real regular solution, with a single complex exterior normalization."""

    def __init__(self, ell, regions):
        self.ell = ell
        self.regions = regions
        self.coefficients = [(mp.one, mp.zero)]
        for previous, current in zip(regions, regions[1:]):
            if previous.q_squared == current.q_squared:
                self.coefficients.append(self.coefficients[-1])
                continue
            radius = current.inner
            raw, slope = self._evaluate(previous, self.coefficients[-1], radius)
            f, fp, g, gp, wronskian = _basis(ell, current.q_squared, radius)
            self.coefficients.append(((raw * gp - slope * g) / wronskian,
                                      (slope * f - raw * fp) / wronskian))
        regular, irregular = self.coefficients[-1]
        # For finite k, A j_l + B y_l divided by A+iB equals
        # j_l+t_l h_l^(1), where t_l=-iB/(A+iB).
        if regions[-1].q_squared > 0:
            self.normalization = 1 / (regular + mp.j * irregular)
            self.outgoing = -mp.j * irregular * self.normalization
        else:
            self.normalization = 1 / regular
            self.outgoing = None

    def _evaluate(self, region, coefficients, radius):
        f, fp, g, gp, _ = _basis(self.ell, region.q_squared, radius)
        first, second = coefficients
        return first * f + second * g, first * fp + second * gp

    def at(self, radius):
        for region, coefficients in zip(self.regions, self.coefficients):
            if radius <= region.outer:
                value, slope = self._evaluate(region, coefficients, radius)
                return self.normalization * value, self.normalization * slope
        raise ArithmeticError("missing region for radius")


def _decimal(value, dps):
    return mp.nstr(value, max(6, dps - 5), strip_zeros=False)


def _check_precision(dps):
    if not isinstance(dps, int) or dps < 25:
        raise ValueError("dps must be an integer of at least 25")


def static_case(p, dps=60):
    """Match u_0 and u_1 with exterior leading terms 1 and r/R_exp."""
    _check_precision(dps)
    with mp.workdps(dps):
        _basis.cache_clear()
        shells, d, gamma = _model(p)
        regions = _regions(shells, mp.zero, d * gamma)
        radius_exp = _number(p.get("R_exp", shells[-1].outer))
        if radius_exp <= 0:
            raise ValueError("R_exp must be positive")
        monopole, dipole = (_Mode(ell, regions) for ell in (0, 1))
        a_sc = -monopole.coefficients[-1][1] * monopole.normalization

        def moment(radius):
            if radius == 0:
                return mp.zero
            u0 = monopole.at(radius)[0]
            u1 = dipole.at(radius)[0] / radius_exp
            return radius**2 * u0 * u1

        factors = [
            radius_exp * (moment(shell.outer) - moment(shell.inner))
            / (shell.outer**3 - shell.inner**3)
            for shell in shells
        ]
        delta = factors[0] - factors[1]
        acceleration = [d * gamma * a_sc * factor for factor in factors[:2]]
        compact = d * gamma * a_sc * delta
        return {
            "a_sc": float(a_sc),
            "T1": float(factors[0]),
            "T2": float(factors[1]),
            "DeltaT": float(delta),
            "Q0": float(compact),
            "Q0_decimal": _decimal(compact, dps),
            "accelerations_over_k2": [float(x) for x in acceleration],
            "accelerations_over_k2_decimal": [_decimal(x, dps) for x in acceleration],
            "R_exp": float(radius_exp),
            "dps": dps,
        }


def _wave_at(modes, radius):
    values, slopes = [], []
    for ell, mode in enumerate(modes):
        value, slope = mode.at(radius)
        incident_coefficient = (2 * ell + 1) * mp.j**ell
        values.append(incident_coefficient * value)
        slopes.append(incident_coefficient * slope)
    return values, slopes


def _intensity_moment(modes, radius):
    if radius == 0:
        return mp.zero
    values, _ = _wave_at(modes, radius)
    # The recurrence for mu P_l and orthogonality select the adjacent waves.
    return 8 * mp.pi * radius**2 * mp.fsum(
        (ell + 1) * mp.re(mp.conj(a) * b) / ((2 * ell + 1) * (2 * ell + 3))
        for ell, (a, b) in enumerate(zip(values, values[1:]))
    )


def _legendre(mu, lmax):
    values, slopes = [mp.one, mu], [mp.zero, mp.one]
    for ell in range(1, lmax):
        factor = 2 * ell + 1
        values.append((factor * mu * values[-1] - ell * values[-2]) / (ell + 1))
        slopes.append((factor * (values[-2] + mu * slopes[-1]) - ell * slopes[-2]) / (ell + 1))
    return values, slopes


@lru_cache(maxsize=12)
def _angular_rule(dps, lmax, order):
    # Precision is included in the cache key. Points and weights are read-only.
    nodes, weights = mp.gauss_quadrature(order, "legendre")
    return [(mu, w, *_legendre(mu, lmax)) for mu, w in zip(nodes, weights)]


def _contour_force(modes, radius, k_squared, angular_rule):
    values, slopes = _wave_at(modes, radius)
    integrand = []
    for mu, weight, legendre, derivatives in angular_rule:
        wave = mp.fdot(values, legendre)
        radial = mp.fdot(slopes, legendre)
        # -sin(theta) * partial_mu / r is the orthonormal polar gradient.
        polar_over_sin = -mp.fdot(values, derivatives) / radius
        sin_squared = 1 - mu**2
        pressure = (abs(radial)**2 - sin_squared * abs(polar_over_sin)**2
                    + k_squared * abs(wave)**2) / 2
        shear = mp.re(mp.conj(radial) * polar_over_sin)
        integrand.append(weight * (mu * pressure - sin_squared * shear))
    return -2 * mp.pi * radius**2 * mp.fsum(integrand)


def _contours(p, shells):
    contours = [_number(radius) for radius in p["contours"]]
    groups = {}
    for index, radius in enumerate(contours):
        if radius <= 0 or any(shell.inner <= radius <= shell.outer for shell in shells):
            raise ValueError("contours must be strictly inside vacuum regions")
        enclosure = sum(shell.outer < radius for shell in shells)
        groups.setdefault(enclosure, []).append(index)
    if 1 not in groups or 2 not in groups:
        raise ValueError("contours must enclose one and two test masses")
    return contours, groups


def finite_case(p, dps=50, lmax=10, angular_order=None):
    """Match the independent finite-k solution and integrate its vacuum stress."""
    _check_precision(dps)
    if not isinstance(lmax, int) or lmax < 1:
        raise ValueError("lmax must be an integer of at least one")
    if angular_order is None:
        angular_order = lmax + 2
    if not isinstance(angular_order, int) or angular_order < 2:
        raise ValueError("angular_order must be an integer of at least two")
    with mp.workdps(dps):
        _basis.cache_clear()
        shells, d, gamma = _model(p)
        contours, groups = _contours(p, shells)
        k = _number(p["k"])
        if k <= 0:
            raise ValueError("wave number must be positive")
        k_squared = k**2
        regions = _regions(shells, k_squared, d * gamma)
        modes = [_Mode(ell, regions) for ell in range(lmax + 1)]

        faces = sorted({radius for shell in shells for radius in (shell.inner, shell.outer)})
        moments = {radius: _intensity_moment(modes, radius) for radius in faces}
        material = [
            -d * gamma * shell.density / 2 * (moments[shell.outer] - moments[shell.inner])
            for shell in shells
        ]
        rule = _angular_rule(dps, lmax, angular_order)
        stress = [_contour_force(modes, radius, k_squared, rule) for radius in contours]
        inner_test = stress[groups[1][0]]
        pair = stress[groups[2][0]]
        contours_test = [inner_test, pair - inner_test]
        masses = [shell.mass for shell in shells]

        def acceleration(forces):
            return [force / (mass * k_squared) for force, mass in zip(forces[:2], masses[:2])]

        material_acc = acceleration(material)
        contour_acc = acceleration(contours_test)
        differential = material_acc[0] - material_acc[1]
        differential_contour = contour_acc[0] - contour_acc[1]
        contour_choices = [
            stress[inner] / (masses[0] * k_squared)
            - (stress[outer] - stress[inner]) / (masses[1] * k_squared)
            for inner in groups[1] for outer in groups[2]
        ]
        outgoing = [mode.outgoing for mode in modes] + [mp.zero]
        transport_force = 4 * mp.pi * mp.fsum(
            (ell + 1) * abs(b - a)**2
            for ell, (a, b) in enumerate(zip(outgoing, outgoing[1:]))
        )

        def vectors(values):
            return [[0., 0., float(value)] for value in values]

        def decimal_vectors(values):
            return [["0", "0", _decimal(value, dps)] for value in values]

        return {
            "material_forces": vectors(material),
            "contour_forces": vectors(stress),
            "contour_test_forces": vectors(contours_test),
            "transport_force": float(transport_force),
            "accelerations_over_k2": [float(x) for x in material_acc],
            "contour_accelerations_over_k2": [float(x) for x in contour_acc],
            "masses_kg_decimal": [_decimal(mass, dps) for mass in masses],
            "material_forces_decimal": decimal_vectors(material),
            "contour_forces_decimal": decimal_vectors(stress),
            "contour_test_forces_decimal": decimal_vectors(contours_test),
            "transport_force_decimal": _decimal(transport_force, dps),
            "accelerations_over_k2_decimal": [_decimal(x, dps) for x in material_acc],
            "contour_accelerations_over_k2_decimal": [_decimal(x, dps) for x in contour_acc],
            "Q": float(differential),
            "Q_decimal": _decimal(differential, dps),
            "Q_contour": float(differential_contour),
            "Q_contour_decimal": _decimal(differential_contour, dps),
            "Q_estimator_difference": float(abs(differential_contour - differential)),
            "Q_contour_spread": float(max(contour_choices) - min(contour_choices)),
            "dps": dps,
            "lmax": lmax,
            "angular_order": angular_order,
        }
