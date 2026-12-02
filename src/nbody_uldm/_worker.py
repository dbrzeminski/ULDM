"""Execute one solver using bundled modules or an explicitly supplied checkout."""

import json
import hashlib
from importlib import import_module
import math
from pathlib import Path
import sys


def solver_module(name, root):
    return import_module(name if root is not None else "nbody_uldm._solvers." + name)


def local_spheres(p, lmax, root):
    if root is None:
        from nbody_uldm._solvers.spheres import prepare
    else:
        from screening.code.exploratory.few_spheres_wave_20261013_v1.spheres import prepare

    spheres = p["spheres"]
    directions = [wave["direction"] for wave in p["waves"]]
    prepared = prepare(
        [s["center"][2] for s in spheres], p["k"], math.sqrt(spheres[0]["potential"]),
        lmax, order=96,
    )
    force = prepared.solve([d[2] for d in directions]).forces(order=96).transpose(0, 2, 1)
    # In the sphere solver all transverse incidence is initially along x.
    for j, (dx, dy, _) in enumerate(directions):
        transverse = math.hypot(dx, dy)
        fx = force[:, j, 0].copy()
        force[:, j, 0] = fx*(dx/transverse) if transverse else 0.0
        force[:, j, 1] = fx*(dy/transverse) if transverse else 0.0
    return force.tolist()


def global_multipole(p, lmax, work_dir, inner_radius, root):
    import numpy as np

    surface_force = solver_module("forces", root).surface_force
    plane_wave = solver_module("incident", root).plane_wave
    materials = solver_module("materials", root)
    solve_radial = solver_module("radial_v2", root).solve_radial
    Run = solver_module("resources", root).Run

    selected = [materials.Sphere(tuple(b["center"]), b["radius"], b["potential"]) for b in p["spheres"]]
    with Run(work_dir) as guard:
        material = materials.SpheresMaterial(lmax, selected, guard.output / "cache")
        coefficients = np.concatenate([
            plane_wave(material.indices, p["k"], direction=wave["direction"])
            for wave in p["waves"]
        ], axis=1)
        sol = solve_radial(
            material, 1., k=p["k"], incident_coefficients=coefficients, order=14,
            max_step_m=.3, inner_radius_m=inner_radius,
            outer_radius_m=material.support_radius_m + .3,
        )
        result = np.stack([
            surface_force(sol, material, i, 36).T for i in range(len(selected))
        ]).tolist()
    return result


def analytic_sphere(p, root):
    transport = solver_module("transport", root).transport

    sphere = p["spheres"][0]
    size = float(transport(p["k"], V=sphere["potential"], R=sphere["radius"])["force"])
    return [[[size*x for x in wave["direction"]] for wave in p["waves"]]]


def concentric_spheres(p, work_dir, root):
    """Run the versioned concentric study under the established resource guard."""
    if root is not None:
        study = root / "n-body/code/exploratory/concentric_spheres_20261123_v1"
        radial_v2 = root / "screening/code/exploratory/multipole_finite_k_forces_20261013_v2"
        radial_v1 = root / "screening/code/exploratory/multipole_finite_k_20261013_v1"
        for path in reversed((study, radial_v2, radial_v1)):
            sys.path.insert(0, str(path))

    Run = solver_module("resources", root).Run
    born = solver_module("born", root)
    full_solver = solver_module("full_solver", root)
    sources = [Path(born.__file__), Path(full_solver.__file__)]
    sources += sorted(Path(__file__).resolve().parent.glob("*.py"))
    sources = [path.resolve() for path in sources if path.is_file()]
    base = root if root is not None else Path(__file__).resolve().parents[1]
    labels = {
        path: (str(path.relative_to(base)) if path.is_relative_to(base) else str(path))
        for path in sources
    }
    before = {labels[path]: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    with Run(work_dir) as guard:
        (guard.output / "concentric_source_snapshot.json").write_text(
            json.dumps(before, indent=2) + "\n"
        )
        result = full_solver.run_case(p)
        if not isinstance(result, dict):
            raise TypeError("full_solver.run_case must return a dictionary")
        result["born"] = born.born_case(p)
        contour_forces = result.get("contour_forces")
        if not isinstance(contour_forces, list) or len(contour_forces) != len(p["contours"]):
            raise ValueError("full solver returned contour forces of unexpected shape")
        gap_index = next(i for i, radius in enumerate(p["contours"])
                         if p["radii"][0] < radius < p["radii"][1])
        exterior_index = next(i for i, radius in enumerate(p["contours"])
                              if radius > p["radii"][2])
        core = contour_forces[gap_index]
        total = contour_forces[exterior_index]
        if len(core) != 3 or len(total) != 3:
            raise ValueError("full solver returned a non-vector contour force")
        result["forces"] = {
            "core": core,
            "shell": [total[i] - core[i] for i in range(3)],
            "total": total,
        }
        result["sampling_basis"] = {
            "tensor_components": "Cartesian xyz",
            "sample_azimuth_rad": 0.0,
            "sample_coordinate": "mu = cos(theta)",
            "incident_direction": [0.0, 0.0, 1.0],
        }
        after = {labels[path]: hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in sources}
        integrity = {name: after[name] == digest for name, digest in before.items()}
        (guard.output / "concentric_source_integrity.json").write_text(
            json.dumps(integrity, indent=2) + "\n"
        )
        result["study_source_hashes"] = before
        result["study_sources_unchanged"] = all(integrity.values())
        serialized = json.dumps(result, allow_nan=False, indent=2)
        (guard.output / "result.json").write_text(serialized + "\n")
    return result


def dispatch(payload, root):
    backend = payload["backend"]
    p = payload["problem"]
    if root is not None and backend in {"analytic_sphere", "global_multipole"}:
        sys.path.insert(0, str(root / "screening/code/exploratory/multipole_finite_k_forces_20261013_v2"))
    if backend == "four_layer":
        work = Path(payload["work_dir"])
        if root is None:
            from nbody_uldm._solvers.layer_run import run
            run(p, work)
        else:
            study = root / "n-body/code/exploratory/four_layer_wind_20261123_v1"
            sys.path.insert(0, str(study))
            from layer_run import run
            run(p, work, Path(__file__).resolve().parent)
        return
    if backend == "analytic_sphere":
        result = analytic_sphere(p, root)
    elif backend == "local_spheres":
        result = local_spheres(p, payload["lmax"], root)
    elif backend == "global_multipole":
        result = global_multipole(p, payload["lmax"], Path(payload["work_dir"]), payload["inner_radius"], root)
    elif backend == "concentric_spheres":
        result = concentric_spheres(p, Path(payload["work_dir"]), root)
        print("NBODY_CONCENTRIC_RESULT:" + json.dumps(result, allow_nan=False))
        return
    else:
        raise ValueError(f"Invalid backend: {backend}")
    print("NBODY_RESULT:" + json.dumps(result, allow_nan=False))


def main():
    # Bootstrap the caller's package even when python= selects an environment
    # containing only the numerical dependencies.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    payload = json.load(sys.stdin)
    if root is not None:
        from nbody_uldm._solvers.resources import shared_worker_lock
        sys.path.insert(0, str(root))
        if payload["backend"] in {"global_multipole", "concentric_spheres", "four_layer"}:
            # The original checkout guard still acquires its own project lock.
            with shared_worker_lock():
                return dispatch(payload, root)
    return dispatch(payload, root)


if __name__ == "__main__":
    main()
