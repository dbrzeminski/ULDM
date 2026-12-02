"""Run a bounded core--gap--shell tensor and Born comparison."""

import argparse
import sys
import json
from pathlib import Path

from nbody_uldm import ConcentricGeometry, solve_concentric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path, help="Fresh output path in an existing directory")
    parser.add_argument("--checkout", type=Path, help="Optional legacy N-body project folder")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    geometry = ConcentricGeometry(
        core_radius=1., shell_inner_radius=1.4, shell_outer_radius=2.,
        core_potential=.5, shell_potential=.8,
    )
    result = solve_concentric(
        geometry,
        k=.25,
        coupling=.02,
        contours=(1.15, 1.3, 2.2, 2.5),
        mu=tuple(-.95 + 1.9*i/16 for i in range(17)),
        checkout=args.checkout,
        work_dir=args.work_dir,
        python=args.python,
        lmax=10,
        order=10,
        max_step=.25,
        angular_order=16,
        born_order=48,
    )
    print(json.dumps({
        "forces": result["forces"],
        "born_body_coefficients": result["born"]["body_coefficients"],
    }, indent=2))
    print(f"Complete result: {args.work_dir.resolve() / 'result.json'}")


if __name__ == "__main__":
    main()
