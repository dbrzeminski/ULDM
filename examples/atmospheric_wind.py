"""Generate signed horizontal dark matter wind contours from an installed package."""

import argparse
from collections import Counter
from dataclasses import asdict
import csv
from hashlib import sha256
import json
from math import isfinite, log10, pi
import os
from pathlib import Path

# Set before importing NumPy/SciPy to match the installed solver run guard.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.constants import c, electron_volt, hbar
from scipy.optimize import brentq

from nbody_uldm._solvers.resources import Run
from nbody_uldm.atmosphere import EarthAtmosphere, Halo, atmospheric_moments, free_wind_pa


HEIGHTS = (1.0, 10.0)
HBARC_EV_M = hbar * c / electron_volt
MASS_RANGE = (1e-16, 2 * pi * HBARC_EV_M / (10 * (220_000 / c)))
COUPLING_RANGE = (1e8, 1e30)
ALPHA_SHIFT_COEFFICIENT = 1.295525918284645e-61
FAR_FIELD_PEAK_LIMIT = 0.1
FIELDS = (
    "mass_eV", "d_e", "height_m", "wind_pa", "wind_over_free_halo",
    "order_change_pa", "handoff_change_pa", "omission_bound_pa", "methods", "status", "detail",
)


def peak_coefficient(halo):
    return 2 * ALPHA_SHIFT_COEFFICIENT * (halo.rho_GeV_cm3 / 0.4)


def evaluate_cell(mass, coupling, earth, halo, free_pa, config):
    """Return one result per height, with physical and numerical masks separate."""
    rows = [dict(mass_eV=mass, d_e=coupling, height_m=height) for height in HEIGHTS]
    if peak_coefficient(halo) * coupling / mass**2 >= FAR_FIELD_PEAK_LIMIT:
        return [dict(row, status="outside_perturbative_domain") for row in rows]

    order, handoff, margin = (config[name] for name in ("order", "handoff", "ell_extra"))
    alternate_handoff = config["alternate_handoff"]

    def evaluate(quadrature_order, split, extra):
        return atmospheric_moments(
            mass, coupling, heights_m=HEIGHTS, earth=earth, halo=halo,
            observables=("wind",), order=quadrature_order, handoff=split, ell_extra=extra,
        )

    try:
        coarse = evaluate(order, handoff, margin)
        fine = evaluate(2 * order, handoff, margin + 4)
    except ArithmeticError as exc:
        return [dict(row, status="unresolved_solver", detail=str(exc)) for row in rows]

    max_kr = mass / HBARC_EV_M * halo.speed_m_s / c * halo.y_max * earth.radius_m
    if max_kr > min(handoff, alternate_handoff):
        try:
            overlap = evaluate(2 * order, alternate_handoff, margin + 4)
        except ArithmeticError as exc:
            overlap = None
            overlap_issue = str(exc)
    else:
        overlap = fine

    floor = config["atol_relative_to_free"] * free_pa
    for index, row in enumerate(rows):
        value = float(fine.wind_pa[index])
        delta_order = abs(value - float(coarse.wind_pa[index]))
        bounds = [fine.wind_error_bound_pa[index], coarse.wind_error_bound_pa[index]]
        row.update(wind_pa=value, wind_over_free_halo=value / free_pa, order_change_pa=delta_order,
                   methods="; ".join(fine.methods))
        if overlap is None:
            row.update(status="unresolved_handoff", detail=overlap_issue)
            continue
        delta_handoff = abs(value - float(overlap.wind_pa[index]))
        bound = float(max(*bounds, overlap.wind_error_bound_pa[index]))
        row.update(handoff_change_pa=delta_handoff, omission_bound_pa=bound)

        if not all(map(isfinite, (value, delta_order, delta_handoff, bound))):
            row["status"] = "unresolved_solver"
        elif delta_order + bound > max(config["order_rtol"] * abs(value), floor):
            row["status"] = "unresolved_order"
        elif delta_handoff + bound > max(config["handoff_rtol"] * abs(value), floor):
            row["status"] = "unresolved_handoff"
        elif abs(value) <= 3 * max(delta_order + delta_handoff + bound, floor / 100):
            row["status"] = "near_zero_sign_unresolved"
        else:
            row["status"] = "resolved"
    return rows


def checkpoint_rows(path, config, source_hashes):
    """Reuse complete cells from an earlier run with exactly the same inputs."""
    if path is None:
        return {}
    if (json.loads((path / "run_settings.json").read_text()) != config
            or json.loads((path / "source_snapshot.json").read_text()) != source_hashes):
        raise ValueError("The checkpoint inputs or numerical source files differ")
    csv_path = path / "wind_grid.csv"
    if not csv_path.is_file():
        csv_path = path / "wind_grid.csv.partial"
    cells = {}
    with csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("status"):
                key = (float(row["mass_eV"]), float(row["d_e"]))
                cells.setdefault(key, []).append(row)
    return {
        key: rows for key, rows in cells.items()
        if tuple(float(row["height_m"]) for row in rows) == HEIGHTS
    }


def contour_levels(free_pa):
    """Keep the same physical levels in both panels, including near the halo value."""
    levels = (1e-19, 1e-17, 1e-15, 1e-13, 1e-12, 1e-11, 3e-11, 5e-11, 7e-11, 1e-10)
    return tuple(level for level in levels if level < 3 * free_pa)


def refine_crossings(masses, couplings, rows, earth, halo, config, levels, count):
    """Recalculate selected same-sign contour crossings at a higher order."""
    checks = []
    for height_index, height in enumerate(HEIGHTS):
        candidates = []
        for mass_index, mass in enumerate(masses):
            options = []
            for coupling_index, (lower, upper) in enumerate(zip(couplings[:-1], couplings[1:])):
                pair = rows[mass_index][coupling_index][height_index], rows[mass_index][coupling_index + 1][height_index]
                if not all(row["status"] == "resolved" for row in pair):
                    continue
                first, second = (float(row["wind_pa"]) for row in pair)
                if first * second <= 0:
                    continue
                for level in levels:
                    target = np.copysign(level, first)
                    if (first - target) * (second - target) < 0:
                        options.append((mass, lower, upper, first, second, target))
            if options:
                candidates.append(max(options, key=lambda item: abs(item[-1])))
        selection = np.unique(np.linspace(0, len(candidates) - 1, min(count, len(candidates)), dtype=int))
        for candidate_index in selection:
            mass, lower, upper, first, second, target = candidates[candidate_index]
            lo, hi = log10(lower), log10(upper)
            linear = lo + (hi - lo) * (log10(abs(target / first)) / log10(abs(second / first)))
            check = dict(mass_eV=mass, height_m=height, contour_pa=target,
                         grid_interpolation_d_e=10**linear, bracket_d_e=[lower, upper])

            def residual(log_coupling):
                result = atmospheric_moments(
                    mass, 10**log_coupling, heights_m=HEIGHTS, earth=earth, halo=halo,
                    observables=("wind",), order=3 * config["order"], handoff=config["handoff"],
                    ell_extra=config["ell_extra"] + 8,
                )
                if result.wind_error_bound_pa[height_index] > 0.03 * abs(target):
                    raise ArithmeticError("The omission bound dominates the crossing residual")
                return float(result.wind_pa[height_index]) - target

            try:
                root = brentq(residual, lo, hi, xtol=0.012, maxiter=12)
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                check.update(status="unresolved", detail=str(exc))
            else:
                shift = abs(root - linear)
                check.update(status="refined", refined_d_e=10**root, log10_grid_shift=shift)
            checks.append(check)
    return checks


def label_lines(ax, lines, sign, color, occupied, x, y):
    """Place at most one label per level, away from edges and other labels."""
    origin = np.array([x[0], y[0]])
    extent = np.array([x[-1] - x[0], y[-1] - y[0]])
    for level, segments in zip(lines.levels, lines.allsegs):
        candidates = []
        for segment in segments:
            if len(segment) < 2:
                continue
            normalized = (segment - origin) / extent
            distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(normalized, axis=0), axis=1))]
            if distance[-1] < 0.11:
                continue
            positions = np.linspace(0.05, distance[-1] - 0.05, 32)
            points = np.column_stack(
                [np.interp(positions, distance, component) for component in normalized.T]
            )
            for point in points:
                px, py = point
                if not 0.12 < px < 0.88 or not 0.065 < py < 0.935:
                    continue
                if all(abs(px - ox) > 0.14 or abs(py - oy) > 0.070 for ox, oy in occupied):
                    candidates.append(point)
        if candidates:
            point = min(candidates, key=lambda p: abs(p[0] - 0.5))
            occupied.append(point)
            ax.text(*(origin + extent * point), f"{sign * 10**level:.0e}",
                    ha="center", va="center", color=color, fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)


def plot_contours(output, masses, couplings, rows, halo, free_pa, levels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.family": "serif", "font.size": 10.5, "mathtext.fontset": "stix",
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "figure.dpi": 170,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9), sharex=True, sharey=True)
    x, y = np.log10(masses), np.log10(couplings)
    mx, my = np.meshgrid(x, y, indexing="ij")
    colors = {1: "#135a73", -1: "#a03d29"}
    linestyles = {1: "solid", -1: "dashed"}
    status_legend = set()
    for index, (ax, height) in enumerate(zip(axes, HEIGHTS)):
        occupied = []
        height_rows = [[cell[index] for cell in mass_row] for mass_row in rows]
        status = np.array([[row["status"] for row in mass_row] for mass_row in height_rows])
        wind = np.array([[float(row.get("wind_pa") or np.nan) for row in mass_row]
                         for mass_row in height_rows])
        domain = np.log10(FAR_FIELD_PEAK_LIMIT / peak_coefficient(halo) * masses**2)
        ax.fill_between(x, np.clip(domain, y[0], y[-1]), y[-1], color="#f2efea",
                        linewidth=0, zorder=0)
        unresolved = np.char.startswith(status, "unresolved")
        near_zero = status == "near_zero_sign_unresolved"
        resolved = status == "resolved"
        for mask, marker, color, caption in (
            (unresolved, "x", "#816f63", "Unresolved sample"),
            (near_zero, "+", "#777985", "Sign unresolved near zero"),
            (resolved, ".", "#a2aeb0", "Resolved sample"),
        ):
            if np.any(mask):
                ax.scatter(mx[mask], my[mask], s=8, marker=marker, c=color, linewidths=0.55,
                           zorder=2, alpha=0.7)
                status_legend.add((marker, color, caption))
        for sign in (1, -1):
            include = resolved & (sign * wind > 0)
            if not np.any(include):
                continue
            values = np.ma.masked_all(wind.shape)
            values[include] = np.log10(abs(wind[include]))
            # A full same-sign cell is needed to interpolate a log contour.
            available = include[:-1, :-1] & include[1:, :-1] & include[:-1, 1:] & include[1:, 1:]
            if not np.any(available):
                continue
            vertices = np.zeros_like(include)
            for first, second in ((slice(1, None), slice(1, None)), (slice(None, -1), slice(1, None)),
                                  (slice(1, None), slice(None, -1)), (slice(None, -1), slice(None, -1))):
                vertices[first, second] |= available
            low, high = np.min(values[vertices]), np.max(values[vertices])
            log_levels = [log10(level) for level in levels if low < log10(level) < high]
            if not log_levels:
                continue
            lines = ax.contour(x, y, values.T, levels=log_levels, corner_mask=False,
                               colors=colors[sign], linestyles=linestyles[sign],
                               linewidths=1.05, zorder=3)
            status_legend.add((linestyles[sign], colors[sign], "Positive current" if sign > 0 else "Negative current"))
            label_lines(ax, lines, sign, colors[sign], occupied, x, y)
        ax.set_title(f"{height:.0f} m above the surface", pad=10)
        ax.set(xlabel=r"$\log_{10}(m_\phi/\mathrm{eV})$", xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        ax.grid(alpha=0.19, linewidth=0.55)
    axes[0].set_ylabel(r"$\log_{10}d_e^{(2)}$")
    fig.suptitle("Horizontal dark matter wind current", y=0.98, fontsize=17)
    fig.text(0.5, 0.885, f"Signed contours in Pa   •   Free-halo current {free_pa:.3e} Pa",
             ha="center", fontsize=10.5)
    legend = [Patch(facecolor="#f2efea", label="Outside perturbative model")]
    for marker, color, label in sorted(status_legend, key=lambda item: item[2]):
        if marker in linestyles.values():
            legend.append(Line2D([], [], color=color, linestyle=marker, label=label))
        else:
            legend.append(Line2D([], [], color=color, marker=marker, linestyle="none", label=label))
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.045),
               ncol=min(3, len(legend)), frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.083, right=0.976, bottom=0.25, top=0.78, wspace=0.15)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"wind_flux_contours.{extension}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory with an existing parent")
    parser.add_argument("--mass-points", type=int, default=17)
    parser.add_argument("--coupling-points", type=int, default=23)
    parser.add_argument("--mass-range", type=float, nargs=2, default=MASS_RANGE)
    parser.add_argument("--coupling-range", type=float, nargs=2, default=COUPLING_RANGE)
    parser.add_argument("--order", type=int, default=12, help="Base halo quadrature order")
    parser.add_argument("--ell-extra", type=int, default=0, help="Base extra partial waves")
    parser.add_argument("--handoff", type=float, default=100.0, help="Spherical to planar kR")
    parser.add_argument("--crossings", type=int, default=2, help="Crossings to refine per height")
    parser.add_argument("--resume-from", type=Path, help="Read complete cells from a previous run")
    args = parser.parse_args()
    for label in ("mass_range", "coupling_range"):
        left, right = getattr(args, label)
        if not all(map(isfinite, (left, right))) or not 0 < left < right:
            parser.error(f"{label.replace('_', ' ')} must be positive, finite, and increasing")
    maximum_order = 85 if args.crossings else 128
    if (args.mass_points < 2 or args.coupling_points < 2 or not 4 <= args.order <= maximum_order
            or args.ell_extra < 0 or not isfinite(args.handoff) or 0.8 * args.handoff <= 0.003
            or args.crossings < 0):
        parser.error(f"Require at least two grid points per axis, order in [4, {maximum_order}], "
                     "ell-extra >= 0, handoff > 0.00375 and crossings >= 0")

    earth, halo = EarthAtmosphere(), Halo()
    free_pa = free_wind_pa(halo)
    if not isfinite(free_pa) or free_pa <= 0:
        raise ArithmeticError("The benchmark requires a positive free-halo current")
    masses = np.geomspace(*args.mass_range, args.mass_points)
    couplings = np.geomspace(*args.coupling_range, args.coupling_points)
    levels = contour_levels(free_pa)
    config = dict(
        earth=asdict(earth), halo=asdict(halo), heights_m=list(HEIGHTS), masses_eV=masses.tolist(),
        couplings=couplings.tolist(), order=args.order, ell_extra=args.ell_extra, handoff=args.handoff,
        alternate_handoff=0.8 * args.handoff, order_rtol=0.05, handoff_rtol=0.20,
        atol_relative_to_free=1e-10, free_wind_pa=free_pa,
        example_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with Run(args.output) as run:
        output = run.output
        cached = checkpoint_rows(args.resume_from, config, run.source_hashes)
        (output / "run_settings.json").write_text(json.dumps(config, indent=2) + "\n")
        grid = []
        partial = output / "wind_grid.csv.partial"
        with partial.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for index, mass in enumerate(masses, 1):
                mass_cells = []
                for coupling in couplings:
                    cell = cached.get((mass, coupling))
                    if cell is None:
                        cell = evaluate_cell(mass, coupling, earth, halo, free_pa, config)
                    writer.writerows(cell)
                    stream.flush()
                    mass_cells.append(cell)
                grid.append(mass_cells)
                print(f"Mass row {index}/{len(masses)}: m = {mass:.5e} eV", flush=True)
        partial.rename(output / "wind_grid.csv")
        crossings = refine_crossings(masses, couplings, grid, earth, halo, config, levels, args.crossings)
        counts = {f"{height:g} m": dict(Counter(cell[index]["status"] for row in grid for cell in row))
                  for index, height in enumerate(HEIGHTS)}
        validation = dict(status_counts=counts, contour_levels_abs_pa=levels, crossings=crossings,
                          free_halo_pa=free_pa, checkpoint_cells_reused=len(cached))
        (output / "wind_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
        plot_contours(output, masses, couplings, grid, halo, free_pa, levels)


if __name__ == "__main__":
    main()
