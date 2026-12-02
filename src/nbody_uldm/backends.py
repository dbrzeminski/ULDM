"""Public adapters for the bundled and research-folder solvers."""

from dataclasses import asdict
import json
from math import isfinite, hypot
from pathlib import Path
import sys

from ._execution import checkout_root, run_directory, run_worker
from .model import ConcentricGeometry, ForceResult, Problem

_DEFAULT_LMAX = {"local_spheres": 16, "global_multipole": 14, "analytic_sphere": 0}
_MARKER = "NBODY_RESULT:"
_CONCENTRIC_MARKER = "NBODY_CONCENTRIC_RESULT:"


def solve(problem: Problem, backend: str, *, checkout: str | Path | None = None,
          python: str | Path = sys.executable, lmax: int | None = None,
          work_dir: str | Path | None = None, inner_radius: float | None = None,
          timeout: float = 180.0) -> ForceResult:
    """Run a bundled backend, or use the research solvers at an explicit checkout.

    Each item in `problem.waves` is a separate unit-amplitude plane-wave
    calculation, not a term in a coherent sum.
    """
    if backend not in _DEFAULT_LMAX:
        raise ValueError(f"Unknown backend: {backend}")
    root = checkout_root(checkout)
    if root is not None and not (root / "screening" / "code" / "exploratory").is_dir():
        raise ValueError("checkout must point to the N-body_ULDM project root")
    lmax = _DEFAULT_LMAX[backend] if lmax is None else lmax
    if not isinstance(lmax, int) or isinstance(lmax, bool) or not 0 <= lmax <= 16:
        raise ValueError("lmax must be an integer in [0, 16] for this adapter")
    if backend == "analytic_sphere" and len(problem.spheres) != 1:
        raise ValueError("analytic_sphere supports exactly one sphere")
    if backend == "local_spheres":
        potential = problem.spheres[0].potential
        zs = [s.center[2] for s in problem.spheres]
        if len(zs) > 3 or zs != sorted(zs) or not 1e-6 <= problem.k <= .8 or potential > 1e8:
            raise ValueError("local_spheres requires 1–3 spheres sorted by z, 1e-6 <= k <= .8, V <= 1e8")
        if any(s.radius != 1 or s.center[:2] != (0, 0) or s.potential != potential
               for s in problem.spheres):
            raise ValueError("local_spheres requires equal unit-radius, equal-potential spheres on z")
    if backend == "global_multipole":
        if work_dir is None or inner_radius is None:
            raise ValueError("global_multipole requires explicit work_dir and inner_radius")
        if not isfinite(inner_radius) or inner_radius < 0:
            raise ValueError("inner_radius must be finite and nonnegative")
        distances = [(hypot(*s.center), s.radius) for s in problem.spheres]
        if any(abs(d-r) < 1e-11*r for d, r in distances):
            raise ValueError("global_multipole cannot place an interface through the origin")
        if inner_radius and inner_radius >= min(max(d-r, 0) for d, r in distances):
            raise ValueError("Positive inner_radius must be strictly inside the central vacuum core")
        work_dir = run_directory(work_dir, root)
    payload = dict(problem=asdict(problem), backend=backend, lmax=lmax,
                   work_dir=str(work_dir) if work_dir is not None else None,
                   inner_radius=inner_radius)
    stdout = run_worker(payload, root, python, timeout)
    matches = [line[len(_MARKER):] for line in stdout.splitlines() if line.startswith(_MARKER)]
    if len(matches) != 1:
        raise RuntimeError(f"{backend} did not return exactly one force result")
    rows = json.loads(matches[0])
    if len(rows) != len(problem.spheres) or any(
        len(body) != len(problem.waves) or any(len(force) != 3 for force in body)
        for body in rows
    ):
        raise RuntimeError(f"{backend} returned force arrays of unexpected shape")
    return ForceResult(backend, tuple(tuple(tuple(f) for f in body) for body in rows))


def solve_concentric(
    geometry: ConcentricGeometry,
    *,
    k: float,
    coupling: float,
    contours,
    mu,
    checkout: str | Path | None = None,
    work_dir: str | Path,
    python: str | Path = sys.executable,
    lmax: int = 10,
    order: int = 14,
    max_step: float = .15,
    angular_order: int = 32,
    born_order: int = 96,
    timeout: float = 300.0,
):
    """Solve a centered core--gap--shell target and its Born reference.

    The incident wave is a unit-amplitude plane wave along positive z. Tensor
    samples use ``mu = cos(theta)`` at ``phi = 0``. Forces retain the checkout's
    historical amplitude-squared normalization.
    """
    if not isinstance(geometry, ConcentricGeometry):
        raise TypeError("geometry must be a ConcentricGeometry")
    if not isfinite(k) or k <= 0:
        raise ValueError("k must be finite and positive")
    if not isfinite(coupling) or coupling < 0:
        raise ValueError("coupling must be finite and nonnegative")
    if not isinstance(lmax, int) or isinstance(lmax, bool) or not 1 <= lmax <= 16:
        raise ValueError("lmax must be an integer in [1, 16]")
    if not isinstance(order, int) or isinstance(order, bool) or order < 6:
        raise ValueError("order must be an integer >= 6")
    if not isinstance(angular_order, int) or isinstance(angular_order, bool) or angular_order < 8:
        raise ValueError("angular_order must be an integer >= 8")
    if not isinstance(born_order, int) or isinstance(born_order, bool) or born_order < 8:
        raise ValueError("born_order must be an integer >= 8")
    if not isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be finite and positive")
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")

    contours = tuple(float(value) for value in contours)
    mu = tuple(float(value) for value in mu)
    if not contours or not all(isfinite(value) and value > 0 for value in contours):
        raise ValueError("contours must contain finite positive radii")
    if not mu or not all(isfinite(value) and -1 <= value <= 1 for value in mu):
        raise ValueError("mu must contain finite values in [-1, 1]")
    gap = [i for i, value in enumerate(contours)
           if geometry.core_radius < value < geometry.shell_inner_radius]
    exterior = [i for i, value in enumerate(contours) if value > geometry.shell_outer_radius]
    if not gap or not exterior:
        raise ValueError("contours must include at least one strict gap radius and one strict exterior radius")
    if len(gap) + len(exterior) != len(contours):
        raise ValueError("every contour must lie strictly in the vacuum gap or exterior")

    root = checkout_root(checkout)
    if root is not None:
        study = root / "n-body/code/exploratory/concentric_spheres_20261123_v1"
        legacy = root / "screening/code/exploratory/multipole_finite_k_forces_20261013_v2"
        if not study.is_dir() or not legacy.is_dir():
            raise ValueError("checkout lacks the concentric study or finite-k radial backend")
    work_dir = run_directory(work_dir, root)

    payload = {
        "backend": "concentric_spheres",
        "work_dir": str(work_dir),
        "problem": {
            "radii": [geometry.core_radius, geometry.shell_inner_radius, geometry.shell_outer_radius],
            "potentials": [geometry.core_potential, geometry.shell_potential],
            "k": float(k),
            "coupling": float(coupling),
            "contours": list(contours),
            "mu": list(mu),
            "lmax": lmax,
            "order": order,
            "max_step": float(max_step),
            "angular_order": angular_order,
            "born_order": born_order,
        },
    }
    stdout = run_worker(payload, root, python, timeout)
    matches = [line[len(_CONCENTRIC_MARKER):] for line in stdout.splitlines()
               if line.startswith(_CONCENTRIC_MARKER)]
    if len(matches) != 1:
        raise RuntimeError("concentric_spheres did not return exactly one result")
    result = json.loads(matches[0])
    forces = result.get("forces")
    if not isinstance(forces, dict) or set(forces) != {"core", "shell", "total"}:
        raise RuntimeError("concentric_spheres returned an invalid named force partition")
    if any(not isinstance(forces[name], list) or len(forces[name]) != 3 for name in forces):
        raise RuntimeError("concentric_spheres returned non-vector named forces")
    return result
