from dataclasses import dataclass
from math import dist, isfinite, sqrt

Vector = tuple[float, float, float]


def _vec(values):
    v = tuple(float(x) for x in values)
    if len(v) != 3 or not all(isfinite(x) for x in v):
        raise ValueError("Expected three finite Cartesian components")
    return v


@dataclass(frozen=True)
class Sphere:
    center: Vector
    radius: float
    potential: float

    def __post_init__(self):
        object.__setattr__(self, "center", _vec(self.center))
        if not isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Sphere radius must be finite and positive")
        if not isfinite(self.potential) or self.potential < 0:
            raise ValueError("v0.1 covers nonnegative potential steps only")


@dataclass(frozen=True)
class ConcentricGeometry:
    """Solid spherical core, vacuum gap, and concentric material shell."""

    core_radius: float
    shell_inner_radius: float
    shell_outer_radius: float
    core_potential: float
    shell_potential: float

    def __post_init__(self):
        radii = (self.core_radius, self.shell_inner_radius, self.shell_outer_radius)
        if not all(isfinite(value) for value in radii) or not 0 < radii[0] < radii[1] < radii[2]:
            raise ValueError("Concentric radii must be finite and satisfy 0 < core < shell inner < shell outer")
        potentials = (self.core_potential, self.shell_potential)
        if not all(isfinite(value) and value >= 0 for value in potentials):
            raise ValueError("Concentric potentials must be finite and nonnegative")


@dataclass(frozen=True)
class PlaneWave:
    direction: Vector

    def __post_init__(self):
        direction = _vec(self.direction)
        norm = sqrt(sum(x*x for x in direction))
        if not isfinite(norm) or norm == 0:
            raise ValueError("Invalid plane-wave direction")
        object.__setattr__(self, "direction", tuple(x/norm for x in direction))


@dataclass(frozen=True)
class Problem:
    spheres: tuple[Sphere, ...]
    k: float
    waves: tuple[PlaneWave, ...]
    boundary: str = "outgoing"

    def __post_init__(self):
        object.__setattr__(self, "spheres", tuple(self.spheres))
        object.__setattr__(self, "waves", tuple(self.waves))
        if not self.spheres or not self.waves:
            raise ValueError("At least one sphere and one wave are required")
        if not all(isinstance(x, Sphere) for x in self.spheres):
            raise TypeError("spheres must contain Sphere objects")
        if not all(isinstance(x, PlaneWave) for x in self.waves):
            raise TypeError("waves must contain PlaneWave objects")
        if not isfinite(self.k) or self.k <= 0:
            raise ValueError("v0.1 requires a finite positive wave number")
        if self.boundary != "outgoing":
            raise ValueError("Only outgoing free-space scattering is supported")
        for i, a in enumerate(self.spheres):
            for b in self.spheres[i+1:]:
                if dist(a.center, b.center) <= a.radius + b.radius:
                    raise ValueError("v0.1 does not cover touching or overlapping spheres")


@dataclass(frozen=True)
class ForceResult:
    backend: str
    forces: tuple[tuple[Vector, ...], ...]
    """Force vectors indexed by sphere, then incident wave, then x/y/z."""
