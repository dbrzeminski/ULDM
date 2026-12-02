"""Reproduce the independent finite-k sphere comparison (no FEM)."""

import argparse
import sys
from math import cos, sin, sqrt
from pathlib import Path

from nbody_uldm import PlaneWave, Problem, Sphere, solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Optional legacy N-body project folder")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--work-dir", type=Path, help="Fresh output path in an existing directory")
    args = parser.parse_args()
    options = dict(checkout=args.checkout, python=args.python)
    axial = PlaneWave((0., 0., 1.))
    off_axis = PlaneWave((sqrt(.91)*cos(.4), sqrt(.91)*sin(.4), .3))

    single = Problem((Sphere((0., 0., 0.), 1., 4.),), .2, (axial,))
    exact = solve(single, "analytic_sphere", **options).forces[0][0][2]
    local_single = solve(single, "local_spheres", **options).forces[0][0][2]
    if abs(exact-.13277976501569977) > 1e-10 or abs(exact-local_single) > 1e-10:
        raise SystemExit(f"Single sphere check failed: analytic={exact}, local={local_single}")
    print(f"Single centered sphere: analytic={exact:.12g}, local={local_single:.12g}")

    pair = Problem((Sphere((0., 0., -1.5), 1., 4.), Sphere((0., 0., 1.5), 1., 4.)),
                   .2, (axial, off_axis))
    local = solve(pair, "local_spheres", **options).forces
    reference = (
        ((0., 0., .5253262986969037), (.19520355107434442, .08253073766784125, .3749135897919845)),
        ((0., 0., -.19875273263922216), (.14227897850183888, .06015458727957019, -.26866420077574776)),
    )
    def flatten(x):
        return [component for body in x for direction in body for component in direction]

    if max(abs(x-y) for x, y in zip(flatten(reference), flatten(local))) > 5e-10:
        raise SystemExit(f"Local pair reference mismatch: {local}")
    print(f"Local sphere pair (body, incidence, xyz): {local}")
    if args.work_dir is None:
        print("Global multipole not run; supply --work-dir for the cross-check.")
        return
    global_forces = solve(pair, "global_multipole", **options, work_dir=args.work_dir,
                          inner_radius=.4).forces
    a, b = flatten(local), flatten(global_forces)
    relative = sqrt(sum((x-y)**2 for x,y in zip(a,b))/sum(x*x for x in a))
    print(f"Global multipole forces: {global_forces}")
    print(f"Relative L2 difference across the two bodies and incidences: {relative:.3%}")
    if relative > .02:
        raise SystemExit("Cross-check exceeded the provisional 2% tolerance")


if __name__ == "__main__":
    main()
