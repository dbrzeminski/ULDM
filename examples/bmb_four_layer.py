"""Average four-layer MICROSCOPE wind forces over a BMB distribution."""

import argparse
from pathlib import Path

from nbody_uldm import solve_four_layer
from nbody_uldm.bmb import average_force_response, bmb_quadrature, four_layer_force_response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensor", choices=("SUEP", "SUREF"))
    parser.add_argument("work_dir", type=Path, help="Fresh output directory")
    parser.add_argument("--k0", type=float, default=0.03,
                        help="Magnitude of the mean wave vector in inverse metres")
    parser.add_argument("--d", type=float, default=1e24, help="Dimensionless coupling")
    parser.add_argument("--nk", type=int, default=16, help="Momentum nodes")
    args = parser.parse_args()

    grid = bmb_quadrature(nk=args.nk)
    wave_numbers = grid.wave_numbers(args.k0)
    args.work_dir.mkdir(exist_ok=False)
    nodes = (
        four_layer_force_response(solve_four_layer(
            args.sensor, k=float(k), d=args.d, precision_digits=60,
            work_dir=args.work_dir / f"node-{index:03d}",
        ))
        for index, k in enumerate(wave_numbers)
    )

    # Convert 0.4 GeV/(c^2 cm^3) to kg/m^3 and form rho_DM * v0^2 in Pa.
    rho = 0.4e15 * 1.602176634e-19 / 299_792_458**2
    averages = average_force_response(
        nodes, quadrature=grid, k0=args.k0, pressure=rho * 300_000**2, precision_digits=60
    )
    for index in range(1, 5):
        print(f"Layer {index}  full {averages[f'force_{index}']:.8e} N"
              f"   Born {averages[f'born_force_{index}']:.8e} N")
    print(f"Inner minus outer  full {averages['Q']:.8e} m/s²"
          f"   Born {averages['Q_born']:.8e} m/s²")


if __name__ == "__main__":
    main()
