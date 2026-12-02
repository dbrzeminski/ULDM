"""Full finite-wave core--shell solve and tensor observables.

This module adapts the established global radial solver to an exactly radial
piecewise-constant material.  It deliberately contains no output management;
the package worker owns the campaign guard and serialization destination.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .fields import field_gradient, field_values
from .forces import stress_force
from .harmonics import indices
from .incident import plane_wave
from .quadrature import angular_rule
from .radial_v2 import solve_radial
from .transport import transport


class ConcentricMaterial:
    """Diagonal harmonic-space material for a core, gap, and shell."""

    reflections = (True, True)

    def __init__(self, cutoff, radii, potentials):
        self.field_cutoff = int(cutoff)
        # Exact spherical symmetry and +z incidence conserve m=0.  Keeping only
        # that closed sector substantially lowers memory while retaining every
        # partial wave that contributes to this observable.
        self.indices = tuple((int(ell), int(m)) for ell, m in indices(self.field_cutoff) if m == 0)
        self.mode_sector_labels = np.arange(len(self.indices))
        self.core_radius_m, self.shell_inner_radius_m, self.shell_outer_radius_m = radii
        self.core_potential, self.shell_potential = potentials
        self.support_radius_m = self.shell_outer_radius_m
        self.transitions_m = np.asarray(radii, dtype=float)
        self.stats = dict(
            geometry="centered piecewise-constant core-gap-shell",
            diagonal_harmonic_material=True,
            matrix_requests=0,
        )

    def _potential(self, radius):
        if radius < self.core_radius_m:
            return self.core_potential
        if self.shell_inner_radius_m < radius < self.shell_outer_radius_m:
            return self.shell_potential
        return 0.0

    def prepare(self, nodes):
        nodes = np.asarray(nodes, dtype=float)
        self.stats["prepared_node_count"] = int(nodes.size)

    def matrix_per_d(self, radius):
        self.stats["matrix_requests"] += 1
        return np.eye(len(self.indices)) * self._potential(float(radius))


def _stress_tensor(values, gradients, k):
    """Vacuum Cartesian momentum-flux tensor for one incident RHS."""
    values = np.asarray(values)[..., 0]
    gradients = np.asarray(gradients)[..., :, 0]
    dyadic = np.real(gradients.conj()[..., :, None] * gradients[..., None, :])
    scalar = np.sum(abs(gradients) ** 2, axis=-1) - k * k * abs(values) ** 2
    return dyadic - 0.5 * scalar[..., None, None] * np.eye(3)


def _tensor_at(solution, radius, mu):
    transverse = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    xyz = radius * np.stack((transverse, np.zeros_like(mu), mu), axis=-1)
    values, gradients = field_gradient(solution, xyz)
    return _stress_tensor(values, gradients, solution.k)


def _integrated_tensor_force(solution, radius, order):
    normal, weights = angular_rule(order)
    xyz = radius * normal
    values, gradients = field_gradient(solution, xyz)
    tensor = _stress_tensor(values, gradients, solution.k)
    traction = np.einsum("nij,nj->ni", tensor, normal)
    return -radius * radius * np.einsum("n,ni->i", weights, traction)


def _interface_observables(solution, radius, order):
    normal, weights = angular_rule(order)
    values = field_values(solution, radius * normal)[:, 0]
    intensity = abs(values) ** 2
    moment = radius * radius * np.einsum("n,ni,n->i", weights, normal, intensity)
    mean_intensity = float(np.dot(weights, intensity) / (4.0 * math.pi))
    return moment, mean_intensity


def _material_forces(solution, material, coupling, order):
    a = material.core_radius_m
    b = material.shell_inner_radius_m
    c = material.shell_outer_radius_m
    core_moment, _ = _interface_observables(solution, a, order)
    inner_moment, inner_intensity = _interface_observables(solution, b, order)
    outer_moment, outer_intensity = _interface_observables(solution, c, order)
    core = -0.5 * coupling * material.core_potential * core_moment
    shell = -0.5 * coupling * material.shell_potential * (
        outer_moment - inner_moment
    )
    # JSON null explicitly marks a ratio whose denominator is unresolved.
    ratio = inner_intensity / outer_intensity if outer_intensity > 0 else None
    if ratio is not None and not math.isfinite(ratio):
        ratio = None
    shell_face_intensity = dict(
        inner=inner_intensity,
        outer=outer_intensity,
        inner_over_outer=ratio,
    )
    return np.stack((core, shell)), shell_face_intensity


def _transport_force(solution):
    """Extract k^2 sigma_transport from the exterior outgoing coefficients.

    For +z incidence, the real-harmonic coefficient of h_l is
    sqrt(4*pi*(2*l+1))*i^l*t_l.  The adjacent-partial-wave identity then
    gives k^2 sigma_T directly in the package force normalization.
    """
    outer = float(solution.edges_m[-1])
    outer_x = outer / solution.scale_m
    f_outer = solution.coefficients[-1, -1, :, 0] / outer_x
    result = []
    for j, (ell, m) in enumerate(solution.indices):
        if m != 0:
            continue
        z = solution.k * outer
        hankel = spherical_jn(ell, z) + 1j * spherical_yn(ell, z)
        # regular() normalization cancels here because incident_coefficients*J
        # reconstructs the ordinary plane-wave j_l expansion.
        from .boundaries import regular

        J, _ = regular(ell, solution.k * solution.scale_m, outer_x)
        outgoing_at_outer = f_outer[j] - J * solution.incident_coefficients[j, 0]
        beta = outgoing_at_outer / hankel
        normalization = math.sqrt(4.0 * math.pi * (2 * ell + 1)) * (1j) ** ell
        result.append((ell, beta / normalization))
    result.sort()
    if [ell for ell, _ in result] != list(range(len(result))):
        raise ArithmeticError("missing m=0 exterior partial-wave channel")
    coefficients = np.asarray([value for _, value in result], dtype=complex)
    differences = np.diff(np.r_[coefficients, 0j])
    return float(4.0 * math.pi * np.sum(np.arange(1, len(coefficients) + 1) * abs(differences) ** 2))


def _validate(p):
    radii = tuple(float(x) for x in p["radii"])
    potentials = tuple(float(x) for x in p["potentials"])
    if len(radii) != 3 or not all(math.isfinite(x) for x in radii) or not 0 < radii[0] < radii[1] < radii[2]:
        raise ValueError("radii must be finite and satisfy 0 < core < shell_inner < shell_outer")
    if len(potentials) != 2 or not all(math.isfinite(x) and x >= 0 for x in potentials):
        raise ValueError("potentials must contain two finite nonnegative values")
    k = float(p["k"])
    coupling = float(p["coupling"])
    if not math.isfinite(k) or k <= 0 or not math.isfinite(coupling) or coupling < 0:
        raise ValueError("k must be positive and coupling finite and nonnegative")
    contours = tuple(float(x) for x in p["contours"])
    for radius in contours:
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("contours must be finite positive radii")
        if not (radii[0] < radius < radii[1] or radius > radii[2]):
            raise ValueError("each contour must lie strictly in the gap or exterior vacuum")
    mu = np.asarray(p["mu"], dtype=float)
    if mu.ndim != 1 or not len(mu) or not np.isfinite(mu).all() or np.any(abs(mu) > 1):
        raise ValueError("mu must be a nonempty finite one-dimensional array in [-1,1]")
    lmax = int(p["lmax"])
    order = int(p["order"])
    angular_order = int(p["angular_order"])
    max_step = float(p["max_step"])
    if isinstance(p["lmax"], bool) or not 0 <= lmax <= 16:
        raise ValueError("lmax must be an integer in [0,16]")
    if order < 6 or angular_order < 2 or not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("invalid radial or angular resolution")
    return radii, potentials, k, coupling, contours, mu, lmax, order, max_step, angular_order


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return [float(value.real), float(value.imag)]
    return value


def run_case(p):
    """Run one +z unit-plane-wave core--shell case.

    Required payload keys are ``radii``, ``potentials``, ``k``, ``coupling``,
    ``contours``, ``mu``, ``lmax``, ``order``, ``max_step``, and
    ``angular_order``.  The returned object contains only JSON-safe values.
    """
    (radii, potentials, k, coupling, contours, mu, lmax, order,
     max_step, angular_order) = _validate(p)
    material = ConcentricMaterial(lmax, radii, potentials)
    incident = plane_wave(material.indices, k, direction=(0.0, 0.0, 1.0))
    outer_radius = radii[2] + max_step
    solution = solve_radial(
        material,
        coupling,
        k=k,
        incident_coefficients=incident,
        order=order,
        max_step_m=max_step,
        inner_radius_m=0.0,
        outer_radius_m=outer_radius,
    )

    tensor = np.stack([_tensor_at(solution, radius, mu) for radius in contours])
    incident_tensor = np.zeros_like(tensor)
    incident_tensor[..., 2, 2] = k * k
    delta_tensor = tensor - incident_tensor
    contour_forces = np.stack([
        _integrated_tensor_force(solution, radius, angular_order) for radius in contours
    ])
    legacy_contour_forces = np.stack([
        stress_force(solution, (0.0, 0.0, 0.0), radius, angular_order)[:, 0]
        for radius in contours
    ])
    material_forces, shell_face_intensity = _material_forces(
        solution, material, coupling, angular_order
    )
    center = field_values(solution, np.zeros((1, 3)))[0, 0]

    result = dict(
        tensor=tensor,
        incident_tensor=incident_tensor,
        delta_tensor=delta_tensor,
        contour_forces=contour_forces,
        material_forces=material_forces,
        transport_force=_transport_force(solution),
        legacy_contour_forces=legacy_contour_forces,
        diagnostics=solution.diagnostics,
        center_intensity=float(abs(center) ** 2),
        shell_face_intensity=shell_face_intensity,
        geometry=dict(radii=radii, potentials=potentials, k=k, coupling=coupling),
        contours=contours,
        mu=mu,
    )
    if potentials[1] == 0.0:
        result["analytic_core_force"] = float(
            transport(k, V=coupling * potentials[0], R=radii[0], L=lmax)["force"]
        )
    return _json_safe(result)
