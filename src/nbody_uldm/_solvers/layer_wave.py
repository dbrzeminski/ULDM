"""Finite-wave observables for supported concentric piecewise constant layers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .fields import field_values
from .forces import stress_force
from .full_solver import (
    ConcentricMaterial,
    _integrated_tensor_force,
    _interface_observables,
    _json_safe,
    _tensor_at,
    _transport_force,
)
from .incident import plane_wave
from .radial_v2 import solve_radial


@dataclass(frozen=True)
class Layer:
    inner: float
    outer: float
    density: float
    mass: float


class LayeredMaterial(ConcentricMaterial):
    """A diagonal potential for the normalized real harmonics with m=0."""

    def __init__(self, cutoff, layers, gamma):
        # Use the same m=0 mode selection and collocation-node diagnostics as
        # the core-shell benchmark. The intervals below define this potential.
        first = layers[0]
        last = layers[-1]
        self.field_cutoff = cutoff
        self.indices = tuple((ell, 0) for ell in range(cutoff + 1))
        self.mode_sector_labels = np.arange(len(self.indices))
        self.central_vacuum_radius_m = first.inner
        self.support_radius_m = last.outer
        self.transitions_m = np.array(sorted({r for layer in layers
                                              for r in (layer.inner, layer.outer)}))
        self._outer = np.array([layer.outer for layer in layers])
        self._inner = np.array([layer.inner for layer in layers])
        self._potential_per_d = gamma * np.array([layer.density for layer in layers])
        self.stats = dict(
            geometry="centered piecewise-constant radial material",
            diagonal_harmonic_material=True,
            matrix_requests=0,
        )

    def _potential(self, radius):
        index = np.searchsorted(self._outer, radius, side="right")
        if index < len(self._inner) and radius >= self._inner[index]:
            return self._potential_per_d[index]
        return 0.0


def _validated_layers(rows):
    layers = tuple(Layer(
        float(row["r_in_m"]), float(row["r_out_m"]),
        float(row["rho_kg_m3"]), float(row["mass_kg"]),
    ) for row in rows)
    if not layers:
        raise ValueError("at least one material layer is required")
    previous_outer = 0.0
    for layer in layers:
        if not all(map(math.isfinite, (layer.inner, layer.outer, layer.density, layer.mass))):
            raise ValueError("layer radii, density and mass must be finite")
        if not previous_outer <= layer.inner < layer.outer:
            raise ValueError("layers must be ordered, non-overlapping radial intervals")
        if layer.density < 0.0 or layer.mass <= 0.0:
            raise ValueError("layer density must be nonnegative and mass must be positive")
        previous_outer = layer.outer
    return layers


def _validate(payload, layers):
    k, coupling, gamma, step = (
        float(payload[key]) for key in ("k", "coupling", "gamma", "max_step")
    )
    if not all(map(math.isfinite, (k, coupling, gamma, step))):
        raise ValueError("k, coupling, gamma and max_step must be finite")
    if min(k, gamma, step) <= 0.0 or coupling < 0.0:
        raise ValueError("k, gamma and max_step must be positive and coupling nonnegative")
    lmax, order, angular_order = (payload[key] for key in ("lmax", "order", "angular_order"))
    if any(type(n) is not int for n in (lmax, order, angular_order)):
        raise ValueError("lmax, order and angular_order must be integers")
    if not (0 <= lmax <= 16 and order >= 6 and angular_order >= 2):
        raise ValueError("require 0 <= lmax <= 16, order >= 6 and angular_order >= 2")
    contours = tuple(map(float, payload["contours"]))
    if not contours or any(not math.isfinite(r) or r <= 0.0 for r in contours):
        raise ValueError("contours must be finite positive radii")
    if any(layer.inner <= r <= layer.outer for layer in layers for r in contours):
        raise ValueError("stress contours must lie in vacuum away from interfaces")
    mu = np.asarray(payload["mu"], dtype=float)
    if mu.ndim != 1 or not mu.size or not np.isfinite(mu).all() or np.any(abs(mu) > 1):
        raise ValueError("mu must be a nonempty finite array of cosines in [-1, 1]")
    return k, coupling, gamma, step, lmax, order, angular_order, contours, mu


def _modal_moments(solution, radii):
    """Longitudinal interface moments using only adjacent partial waves.

    The m=0 real-harmonic radial coefficients multiply
    Y_l0 = sqrt((2l+1)/(4*pi)) P_l. Legendre orthogonality and the mu P_l
    recurrence then give the angular dipole of |psi|^2 directly, without
    integrating its much larger even part.
    """
    spherical, _ = solution.harmonics(radii)
    coeffs = spherical[..., 0]
    ell = np.arange(coeffs.shape[1] - 1)
    weights = 2.0 * (ell + 1) / np.sqrt((2 * ell + 1) * (2 * ell + 3))
    cross = np.real(coeffs[:, :-1].conj() * coeffs[:, 1:])
    return np.square(radii) * (cross @ weights)


def _interface_forces(solution, layers, d, gamma, angular_order):
    radii = sorted({r for layer in layers for r in (layer.inner, layer.outer)})
    interface = {r: _interface_observables(solution, r, angular_order) for r in radii}
    modal = dict(zip(radii, _modal_moments(solution, radii)))
    prefactors = [-0.5 * d * gamma * layer.density for layer in layers]
    forces = []
    modal_forces = []
    intensities = []
    for layer, prefactor in zip(layers, prefactors):
        inner_moment, inner_intensity = interface[layer.inner]
        outer_moment, outer_intensity = interface[layer.outer]
        intensities.append(dict(inner=inner_intensity, outer=outer_intensity))
        forces.append(prefactor * (outer_moment - inner_moment))
        modal_forces.append([0.0, 0.0, prefactor * (modal[layer.outer] - modal[layer.inner])])
    differential = None
    if len(layers) >= 2:
        # Assemble the signed inner-minus-outer test-mass acceleration from
        # all four face moments in one compensated sum. The field solver and
        # the modal products retain the legacy double working precision.
        test_layers = layers[:2]
        differential = math.fsum(
            method_sign * face_sign * prefactors[i] * modal[radius] / layer.mass
            for i, (method_sign, layer) in enumerate(zip((1, -1), test_layers))
            for face_sign, radius in ((1, layer.outer), (-1, layer.inner))
        ) / solution.k**2
    return forces, modal_forces, intensities, differential


def wave_case(payload):
    """Solve a unit +z plane wave and return tensor, contour and body forces.

    The returned tensors are Cartesian and are sampled at phi=0. Contour
    vectors follow the supplied order. Material vectors follow the layer order.
    Each layer row supplies r_in_m, r_out_m, rho_kg_m3 and mass_kg. The mass
    only enters the optional scaled differential between the first two rows.
    """
    layers = _validated_layers(payload["layers"])
    k, coupling, gamma, step, lmax, order, angular_order, contours, mu = _validate(
        payload, layers
    )
    material = LayeredMaterial(lmax, layers, gamma)
    scale = material.support_radius_m
    inner = material.central_vacuum_radius_m / 2
    solution = solve_radial(
        material,
        coupling,
        k=k,
        scale_m=scale,
        incident_coefficients=plane_wave(material.indices, k, scale_m=scale),
        order=order,
        max_step_m=step,
        inner_radius_m=inner,
        outer_radius_m=material.support_radius_m + step,
    )
    tensor = np.stack([_tensor_at(solution, r, mu) for r in contours])
    incident_tensor = np.zeros_like(tensor)
    incident_tensor[..., 2, 2] = k**2
    contour_forces = [_integrated_tensor_force(solution, r, angular_order) for r in contours]
    legacy_contours = [
        stress_force(solution, (0.0, 0.0, 0.0), r, angular_order)[:, 0] for r in contours
    ]
    forces, modal_forces, intensities, differential = _interface_forces(
        solution, layers, coupling, gamma, angular_order
    )
    center = field_values(solution, np.zeros((1, 3)))[0, 0]
    return _json_safe(dict(
        tensor=tensor,
        delta_tensor=tensor - incident_tensor,
        incident_tensor=incident_tensor,
        contours=contours,
        mu=mu,
        contour_forces=contour_forces,
        legacy_contour_forces=legacy_contours,
        material_forces=forces,
        material_forces_modal=modal_forces,
        differential_acceleration_scaled_modal=differential,
        transport_force=_transport_force(solution),
        diagnostics=solution.diagnostics,
        shell_face_intensity=intensities,
        center_intensity=abs(center)**2,
    ))
