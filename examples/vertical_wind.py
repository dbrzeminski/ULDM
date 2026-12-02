"""Generate signed radial dark matter wind contours from an installed wheel."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import csv
from hashlib import sha256
import json
from math import isfinite, log10
from pathlib import Path

# The horizontal example supplies figure helpers and sets numerical thread
# limits before NumPy/SciPy are imported. Both examples ship together.
from atmospheric_wind import (
    COUPLING_RANGE,
    FAR_FIELD_PEAK_LIMIT,
    HBARC_EV_M,
    HEIGHTS,
    MASS_RANGE,
    label_lines,
    peak_coefficient,
)

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq

from nbody_uldm._solvers.resources import Run
from nbody_uldm.atmosphere import EarthAtmosphere, Halo, free_wind_pa, vertical_wind


ORIENTATIONS = (-1, 1)
ORIENTATION_NAMES = ("Wind from overhead", "Wind from below")
PREFIX_FIELDS = ("mass_eV", "d_e", "mu")
GRID_FIELDS = (
    *PREFIX_FIELDS,
    "height_m",
    "spherical_pa",
    "planar_pa",
    "total_pa",
    "wind_over_free_halo",
    "estimated_error_pa",
    "numerical_abs_limit_pa",
    "order_change_pa",
    "handoff_change_pa",
    "solver_error_bound_pa",
    "spherical_error_bound_pa",
    "planar_active",
    "planar_closed",
    "methods",
    "status",
    "detail",
)
DIFFERENCE_FIELDS = (
    *PREFIX_FIELDS,
    "height_low_m",
    "height_high_m",
    "difference_pa",
    "estimated_error_pa",
    "numerical_abs_limit_pa",
    "order_change_pa",
    "handoff_change_pa",
    "spherical_error_bound_pa",
    "status",
    "detail",
)


def evaluate(mass, coupling, earth, halo, order, handoff, extra):
    return vertical_wind(
        mass,
        coupling,
        heights_m=HEIGHTS,
        earth=earth,
        halo=halo,
        order=order,
        handoff=handoff,
        ell_extra=extra,
    )


def resolution(value, order_change, handoff_change, bound, floor, config, exact):
    """Classify a value and give an empirical numerical envelope in Pa."""
    if (
        not all(map(isfinite, (value, order_change, handoff_change, bound)))
        or bound < 0
    ):
        return "unresolved_solver", None, None
    error = order_change + handoff_change + bound
    limit = abs(value) + error
    if exact and limit == 0:
        status = "exact_zero"
    elif limit <= floor:
        status = "bounded_small"
    elif order_change + bound > max(config["order_rtol"] * abs(value), floor):
        status = "unresolved_order"
    elif handoff_change + bound > max(config["handoff_rtol"] * abs(value), floor):
        status = "unresolved_handoff"
    elif abs(value) <= 3 * max(error, floor / 100):
        status = "unresolved_sign"
    else:
        status = "resolved"
    return status, error, limit


def evaluate_cell(mass, coupling, earth, halo, free_pa, config):
    """Evaluate four samples and both height differences on paired refinements."""
    common = [dict(mass_eV=mass, d_e=coupling, mu=mu) for mu in ORIENTATIONS]
    rows = [[dict(row, height_m=height) for height in HEIGHTS] for row in common]
    diff_rows = [
        dict(row, height_low_m=HEIGHTS[0], height_high_m=HEIGHTS[1]) for row in common
    ]

    def flag(status, detail=""):
        for row in [*rows[0], *rows[1], *diff_rows]:
            row.update(status=status, detail=detail)
        return rows, diff_rows

    if peak_coefficient(halo) * coupling / mass**2 >= FAR_FIELD_PEAK_LIMIT:
        return flag("outside_perturbative_domain")

    order, handoff, extra = (config[name] for name in ("order", "handoff", "ell_extra"))
    alternate = config["alternate_handoff"]
    try:
        coarse = evaluate(mass, coupling, earth, halo, order, handoff, extra)
        fine = evaluate(mass, coupling, earth, halo, 2 * order, handoff, extra + 4)
    except ArithmeticError as exc:
        return flag("unresolved_solver", str(exc))

    max_kr = mass / HBARC_EV_M * halo.speed_m_s / c * halo.y_max * earth.radius_m
    alternate_issue = ""
    try:
        shifted = (
            evaluate(mass, coupling, earth, halo, 2 * order, alternate, extra + 4)
            if max_kr > min(alternate, handoff)
            else fine
        )
    except ArithmeticError as exc:
        shifted = None
        alternate_issue = str(exc)
    floor = config["atol_relative_to_free"] * free_pa

    for pole in range(len(ORIENTATIONS)):
        for index, row in enumerate(rows[pole]):
            key = pole, index
            value = float(fine.total_pa[key])
            change = abs(value - coarse.total_pa[key])
            row.update(
                spherical_pa=fine.spherical_pa[key],
                planar_pa=fine.planar_pa[key],
                total_pa=value,
                wind_over_free_halo=value / free_pa,
                order_change_pa=change,
                planar_active=fine.planar_active,
                planar_closed=fine.planar_closed,
                methods="; ".join(fine.methods),
                spherical_error_bound_pa=fine.spherical_error_bound_pa[key],
            )
            if shifted is None:
                row.update(status="unresolved_handoff", detail=alternate_issue)
                continue
            shift = abs(value - shifted.total_pa[key])
            bound = max(x.error_bound_pa[key] for x in (fine, coarse, shifted))
            status, error, limit = resolution(
                value,
                change,
                shift,
                bound,
                floor,
                config,
                all(x.exact_zero[key] for x in (fine, coarse, shifted)),
            )
            row.update(
                handoff_change_pa=shift,
                solver_error_bound_pa=bound,
                status=status,
                estimated_error_pa=error,
                numerical_abs_limit_pa=limit,
            )

        # The plane contribution cancels identically. Taking differences of
        # shared spherical calculations also preserves correlated roundoff
        # and refinement errors across the two heights.
        diff_row = diff_rows[pole]
        fine_diff = float(np.diff(fine.spherical_pa[pole])[0])
        coarse_diff = float(np.diff(coarse.spherical_pa[pole])[0])
        diff_change = abs(fine_diff - coarse_diff)
        diff_row.update(difference_pa=fine_diff, order_change_pa=diff_change)
        if shifted is None:
            diff_row.update(status="unresolved_handoff", detail=alternate_issue)
            continue
        diff_shift = abs(fine_diff - np.diff(shifted.spherical_pa[pole])[0])
        diff_bound = max(
            float(x.spherical_error_bound_pa[pole].sum())
            for x in (fine, coarse, shifted)
        )
        status, error, limit = resolution(
            fine_diff,
            diff_change,
            diff_shift,
            diff_bound,
            floor,
            config,
            all(np.all(x.exact_zero[pole]) for x in (fine, coarse, shifted)),
        )
        diff_row.update(
            handoff_change_pa=diff_shift,
            spherical_error_bound_pa=diff_bound,
            status=status,
            estimated_error_pa=error,
            numerical_abs_limit_pa=limit,
        )
    return rows, diff_rows


def refine_crossings(masses, couplings, grid, earth, halo, config, levels, count):
    """Report representative higher-order crossings from each orientation and height."""
    if count == 0:
        return []
    checks = []
    roots_at = {}
    for pole, mu in enumerate(ORIENTATIONS):
        for index, height in enumerate(HEIGHTS):
            candidates = []
            for mass, row in zip(masses, grid):
                choices = []
                for coupling, next_coupling, cell, next_cell in zip(
                    couplings[:-1], couplings[1:], row[:-1], row[1:]
                ):
                    first, second = cell[pole][index], next_cell[pole][index]
                    if first["status"] != "resolved" or second["status"] != "resolved":
                        continue
                    left, right = first["total_pa"], second["total_pa"]
                    if left * right <= 0:
                        continue
                    for level in levels:
                        target = np.copysign(level, left)
                        if (left - target) * (right - target) < 0:
                            choices.append(
                                (mass, coupling, next_coupling, left, right, target)
                            )
                if choices:
                    candidates.append(max(choices, key=lambda item: abs(item[-1])))

            if not candidates:
                checks.append(
                    dict(mu=mu, height_m=height, status="no_resolved_contour_bracket")
                )
                continue
            selected = np.linspace(
                0, len(candidates) - 1, min(count, len(candidates)), dtype=int
            )
            for candidate in selected:
                mass, lower, upper, left, right, target = candidates[candidate]
                lo, hi = log10(lower), log10(upper)
                linear = lo + (hi - lo) * log10(abs(target / left)) / log10(
                    abs(right / left)
                )
                check = dict(
                    mu=mu,
                    height_m=height,
                    mass_eV=mass,
                    contour_pa=target,
                    grid_interpolation_d_e=10**linear,
                    bracket_d_e=[lower, upper],
                )

                def residual(log_coupling):
                    key = mass, log_coupling
                    if key not in roots_at:
                        roots_at[key] = evaluate(
                            mass,
                            10**log_coupling,
                            earth,
                            halo,
                            3 * config["order"],
                            config["handoff"],
                            config["ell_extra"] + 8,
                        )
                    result = roots_at[key]
                    if result.error_bound_pa[pole, index] > 0.03 * abs(target):
                        raise ArithmeticError(
                            "Error bound is too large at the crossing"
                        )
                    return float(result.total_pa[pole, index]) - target

                try:
                    root = brentq(residual, lo, hi, xtol=0.012, maxiter=16)
                except (ArithmeticError, ValueError, RuntimeError) as exc:
                    check.update(status="unresolved", detail=str(exc))
                else:
                    check.update(
                        status="refined",
                        refined_d_e=10**root,
                        log10_grid_shift=abs(root - linear),
                    )
                checks.append(check)
    return checks


def plot_contours(output, grid, masses, couplings, halo, free_pa, levels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "mathtext.fontset": "stix",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "figure.dpi": 160,
        }
    )
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10.4, 8.0))
    x, y = np.log10(masses), np.log10(couplings)
    mx, my = np.meshgrid(x, y, indexing="ij")
    domain = np.log10(FAR_FIELD_PEAK_LIMIT / peak_coefficient(halo) * masses**2)
    legend = {
        "Domain mask": Patch(facecolor="#f1eeea", label="Outside perturbative model")
    }
    for pole, orientation in enumerate(ORIENTATION_NAMES):
        for index, height in enumerate(HEIGHTS):
            ax = axes[pole, index]
            values_here = [[cell[pole][index] for cell in row] for row in grid]
            status = np.array([[cell["status"] for cell in row] for row in values_here])
            wind = np.array(
                [[cell.get("total_pa", np.nan) for cell in row] for row in values_here]
            )
            ax.fill_between(
                x, np.clip(domain, y[0], y[-1]), y[-1], color="#f1eeea", lw=0
            )
            for mask, marker, color, label in (
                (status == "resolved", ".", "#849699", "Resolved sample"),
                (status == "exact_zero", "o", "#15151e", "Exact zero"),
                (status == "bounded_small", "+", "#76758f", "Below numerical limit"),
                (
                    status == "unresolved_sign",
                    "x",
                    "#72584f",
                    "Sign unresolved",
                ),
                (
                    np.char.startswith(status, "unresolved")
                    & (status != "unresolved_sign"),
                    "s",
                    "#694464",
                    "Other unresolved sample",
                ),
            ):
                if np.any(mask):
                    ax.scatter(
                        mx[mask],
                        my[mask],
                        s=10,
                        marker=marker,
                        c=color,
                        lw=0.65,
                        alpha=0.75,
                    )
                    legend[label] = Line2D(
                        [],
                        [],
                        color=color,
                        marker=marker,
                        linestyle="none",
                        label=label,
                    )
            occupied = []
            for sign, style, color, label in (
                (-1, "--", "#a43f2c", "Downward current"),
                (1, "-", "#135a73", "Upward current"),
            ):
                include = (status == "resolved") & (sign * wind > 0)
                available = (
                    include[:-1, :-1]
                    & include[1:, :-1]
                    & include[:-1, 1:]
                    & include[1:, 1:]
                )
                if not np.any(available):
                    continue
                logwind = np.ma.masked_all(wind.shape)
                logwind[include] = np.log10(abs(wind[include]))
                vertices = np.zeros_like(include)
                vertices[:-1, :-1] |= available
                vertices[1:, :-1] |= available
                vertices[:-1, 1:] |= available
                vertices[1:, 1:] |= available
                loglevels = [
                    log10(level)
                    for level in levels
                    if logwind[vertices].min() < log10(level) < logwind[vertices].max()
                ]
                if not loglevels:
                    continue
                lines = ax.contour(
                    x,
                    y,
                    logwind.T,
                    levels=loglevels,
                    corner_mask=False,
                    colors=color,
                    linestyles=style,
                    linewidths=1.2,
                )
                if any(
                    any(len(seg) > 1 for seg in segments) for segments in lines.allsegs
                ):
                    legend[label] = Line2D(
                        [], [], color=color, linestyle=style, label=label
                    )
                    label_lines(ax, lines, sign, color, occupied, x, y)
            ax.set_title(f"{orientation}, {height:g} m", fontsize=12, pad=8)
            ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
            ax.grid(alpha=0.16)
            if index == 0:
                ax.set_ylabel(r"$\log_{10}d_e^{(2)}$")
            if pole == len(ORIENTATIONS) - 1:
                ax.set_xlabel(r"$\log_{10}(m_\phi/\mathrm{eV})$")
    fig.suptitle("Vertical dark matter wind current", fontsize=19, y=0.976)
    fig.text(
        0.5,
        0.929,
        f"Signed contours in Pa   •   Free-halo magnitude {free_pa:.3e} Pa",
        ha="center",
        fontsize=11,
    )
    fig.legend(
        handles=list(legend.values()),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=min(4, len(legend)),
        fontsize=9,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.09, right=0.975, bottom=0.175, top=0.862, wspace=0.13, hspace=0.24
    )
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"vertical_contours.{suffix}")
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Fresh directory with an existing parent"
    )
    parser.add_argument("--mass-points", type=int, default=17)
    parser.add_argument("--coupling-points", type=int, default=23)
    parser.add_argument("--mass-range", type=float, nargs=2, default=MASS_RANGE)
    parser.add_argument("--coupling-range", type=float, nargs=2, default=COUPLING_RANGE)
    parser.add_argument("--order", type=int, default=8, help="Base quadrature order")
    parser.add_argument("--ell-extra", type=int, default=0)
    parser.add_argument(
        "--handoff", type=float, default=100.0, help="Spherical-to-planar kR threshold"
    )
    parser.add_argument(
        "--crossings", type=int, default=2, help="Crossings to refine per panel"
    )
    args = parser.parse_args()
    for key in ("mass_range", "coupling_range"):
        left, right = getattr(args, key)
        if not all(map(isfinite, (left, right))) or not 0 < left < right:
            parser.error(
                f"{key.replace('_', ' ')} must be positive, finite, and increasing"
            )
    if args.mass_points < 2 or args.coupling_points < 2:
        parser.error("Require at least two points on each grid axis")
    if not 4 <= args.order <= 85 or args.ell_extra < 0 or args.crossings < 0:
        parser.error(
            "Require order in [4, 85], nonnegative ell-extra and nonnegative crossings"
        )
    if not isfinite(args.handoff) or not 0.00375 < args.handoff <= 160.0:
        parser.error("Require handoff above 0.00375 and at most 160")

    earth, halo = EarthAtmosphere(), Halo()
    free_pa = free_wind_pa(halo)
    masses = np.geomspace(*args.mass_range, args.mass_points)
    couplings = np.geomspace(*args.coupling_range, args.coupling_points)
    levels = (1e-23, 1e-21, 1e-19, 1e-17, 1e-15, 1e-13, 1e-12, 1e-11, 3e-11, 5e-11)
    config = dict(
        earth=asdict(earth),
        halo=asdict(halo),
        heights_m=list(HEIGHTS),
        mu=list(ORIENTATIONS),
        masses_eV=masses.tolist(),
        couplings=couplings.tolist(),
        order=args.order,
        ell_extra=args.ell_extra,
        handoff=args.handoff,
        alternate_handoff=0.8 * args.handoff,
        order_rtol=0.05,
        handoff_rtol=0.20,
        atol_relative_to_free=1e-14,
        free_wind_pa=free_pa,
        crossings_per_panel=args.crossings,
        example_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        horizontal_example_sha256=sha256(
            Path(__file__).with_name("atmospheric_wind.py").read_bytes()
        ).hexdigest(),
    )
    with Run(args.output) as run:
        out = run.output
        (out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
        grid = []
        current_counts = [[Counter() for _ in HEIGHTS] for _ in ORIENTATIONS]
        difference_counts = [Counter() for _ in ORIENTATIONS]
        current_partial = out / "vertical_wind_grid.csv.partial"
        diff_partial = out / "height_differences.csv.partial"
        with current_partial.open("w", newline="") as current_io, diff_partial.open(
            "w", newline=""
        ) as diff_io:
            current_writer = csv.DictWriter(current_io, fieldnames=GRID_FIELDS)
            difference_writer = csv.DictWriter(diff_io, fieldnames=DIFFERENCE_FIELDS)
            current_writer.writeheader()
            difference_writer.writeheader()
            for index, mass in enumerate(masses, 1):
                mass_grid = []
                for coupling in couplings:
                    rows, diffs = evaluate_cell(
                        mass, coupling, earth, halo, free_pa, config
                    )
                    for pole, pair in enumerate(rows):
                        current_writer.writerows(pair)
                        for height_index, row in enumerate(pair):
                            current_counts[pole][height_index][row["status"]] += 1
                        difference_counts[pole][diffs[pole]["status"]] += 1
                    difference_writer.writerows(diffs)
                    mass_grid.append(rows)
                current_io.flush()
                diff_io.flush()
                grid.append(mass_grid)
                print(f"Mass row {index}/{len(masses)} at {mass:.5e} eV", flush=True)
        current_partial.rename(out / "vertical_wind_grid.csv")
        diff_partial.rename(out / "height_differences.csv")
        roots = refine_crossings(
            masses, couplings, grid, earth, halo, config, levels, args.crossings
        )
        validation = dict(
            statuses={
                str(mu): {
                    f"{h:g} m": dict(current_counts[pole][i])
                    for i, h in enumerate(HEIGHTS)
                }
                for pole, mu in enumerate(ORIENTATIONS)
            },
            difference_statuses={
                str(mu): dict(difference_counts[pole])
                for pole, mu in enumerate(ORIENTATIONS)
            },
            contour_abs_pa=levels,
            refine_crossings=roots,
            absolute_reporting_floor_pa=config["atol_relative_to_free"] * free_pa,
        )
        (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
        plot_contours(out, grid, masses, couplings, halo, free_pa, levels)


if __name__ == "__main__":
    main()
