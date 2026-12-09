"""Exercise the installed ULDM MCP wheel from outside the checkout.

Run this file with the Python environment that installed the candidate's MCP
extra. The server and direct Python references run one at a time so the
package's numerical guard remains active.
"""

import argparse
import asyncio
from datetime import timedelta
from decimal import Decimal, localcontext
from importlib.metadata import version
from math import isclose, sqrt
from pathlib import Path
import os
import shutil
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np

import nbody_uldm
from nbody_uldm import ConcentricGeometry, solve_concentric, solve_four_layer
from nbody_uldm._solvers.resources import shared_worker_lock
from nbody_uldm.bmb import (
    average_force_response,
    bmb_quadrature,
    concentric_force_response,
    four_layer_force_response,
)
from nbody_uldm.plotting import convert_ordinate


ROLL = "matsumoto_roll_1964"
BRAGINSKII = "matsumoto_braginskii_1972"
EOT_1994 = "matsumoto_eot_wash_1994"
EOT_2008 = "matsumoto_eot_wash_2008_2012"
COOLING = "matsumoto_sn_cooling"
TORSION_CURVES = (ROLL, BRAGINSKII, EOT_1994, EOT_2008)
REVIEW_SHA256 = "bb515aeae5fdeed391ee2d8c9784612e5924282bf4e3d6ff2ec11fae6e7b9b16"


async def call(session, name, arguments):
    reply = await session.call_tool(name, arguments)
    assert not reply.isError, reply.content
    assert isinstance(reply.structuredContent, dict), reply.content
    assert reply.structuredContent["package_version"] == version("nbody-uldm")
    return reply.structuredContent


async def expect_error(session, name, arguments, phrase):
    reply = await session.call_tool(name, arguments)
    assert reply.isError, reply
    detail = " ".join(getattr(item, "text", "") for item in reply.content).lower()
    assert phrase in detail, detail


def check_published_rows(result, mass_eV, expected_sigma, expected_below):
    assert result["mass_eV"] == mass_eV
    assert result["preset_id"] == "torsion_balance"
    assert result["review_snapshot"]["date"] == "2026-12-01"
    assert result["review_snapshot"]["sha256"] == REVIEW_SHA256
    qualification = str(result["interpretation"]).lower()
    assert "incident" in qualification and "harmonic" in qualification
    assert "free-streaming" in qualification
    rows = {row["catalog_id"]: row for row in result["rows"]}
    assert len(result["rows"]) == 5 and rows.keys() == {*TORSION_CURVES, COOLING}
    assert set(result["below_cooling_ids"]) == expected_below
    for curve_id, row in rows.items():
        assert row["source"].startswith("https://") and row["source_figure"]
        assert row["dataset_ids"] and isinstance(row["parent_dataset_ids"], list)
        assert row["owner_decision"] == "Pending"
        if curve_id == COOLING:
            assert row["setting"] == "Astro" and row["review_status"] == "Estimate"
            assert row["earth_response_validity"] == "Not applicable"
        else:
            assert row["setting"] == "Earth-based" and row["review_status"] == "Conditional"
            assert row["earth_response_validity"] == "Incident field assumed"
            assert row["earth_response_note"]
        assert row["availability"] == "available"
        assert float(f"{row['sigma_n_cm2']:.3g}") == expected_sigma[curve_id]
        expected_coupling = convert_ordinate(
            mass_eV, row["sigma_n_cm2"], source="sigma_n_cm2", target="abs_d_n",
        )
        assert isclose(row["abs_d_n"], float(expected_coupling), rel_tol=2e-14), row
        if curve_id != COOLING:
            assert row["below_cooling"] is (curve_id in expected_below)
            assert (row["abs_d_n"] < rows[COOLING]["abs_d_n"]) == row["below_cooling"]


async def check_catalog(session):
    await expect_error(session, "describe_preset", {"preset": "unknown"}, "preset")
    preset = await call(session, "describe_preset", {"preset": "torsion_balance"})
    assert preset["id"] == "torsion_balance"
    await expect_error(session, "compare_terrestrial_recasts", {"mass_eV": -1}, "mass")

    for mass, sigma, below in (
        (0.5, (2.18e-46, 3.83e-48, 1.37e-46, 1.19e-47, 6.12e-46), set(TORSION_CURVES)),
        (1.0, (4.70e-45, 5.77e-47, 1.91e-45, 1.84e-46, 6.12e-46), {BRAGINSKII, EOT_2008}),
    ):
        result = await call(session, "compare_terrestrial_recasts", {"mass_eV": mass})
        check_published_rows(result, mass, dict(zip((*TORSION_CURVES, COOLING), sigma)), below)

    for mass, supported in ((0.01, {ROLL, COOLING}), (1.1, set())):
        result = await call(session, "compare_terrestrial_recasts", {"mass_eV": mass})
        for row in result["rows"]:
            if row["catalog_id"] in supported:
                assert row["availability"] == "available"
            else:
                assert row["availability"] == "outside_support"
                assert row["sigma_n_cm2"] is None and row["abs_d_n"] is None
                assert row["below_cooling"] is None
    print("Torsion-balance checkpoints, Earth-response flags, unavailable values and recovery passed.", flush=True)


def validate_same_number(actual, expected, *, relative="1e-9", absolute="1e-14"):
    actual, expected = Decimal(str(actual)), Decimal(str(expected))
    assert actual.is_finite() and expected.is_finite(), (actual, expected)
    with localcontext() as context:
        context.prec = 60
        difference = abs(actual - expected)
        bound = Decimal(absolute) + Decimal(relative) * abs(expected)
    assert difference <= bound, (actual, expected, difference, bound)


def direct_core(shell_root, coupling):
    geometry = ConcentricGeometry(
        core_radius=1.0, shell_inner_radius=1.4, shell_outer_radius=2.0,
        core_potential=0.5, shell_potential=0.8,
    )
    k0 = 0.25
    grid = bmb_quadrature(
        nk=24, sigma_ratio=1 / sqrt(2), y_max=4, quadrature_backend="composite", panel_order=6,
    )
    shell_root.mkdir()

    def solve(k, run):
        raw = solve_concentric(
            geometry, k=k, coupling=coupling, contours=(1.15, 1.3, 2.2, 2.5),
            mu=np.linspace(-0.95, 0.95, 17), work_dir=shell_root / run,
            lmax=10, order=10, max_step=0.25, angular_order=16, born_order=48,
        )
        area = concentric_force_response(raw, k_m_inv=k)
        with localcontext() as context:
            context.prec = 60
            area["born_force_total"] = area["born_force_core"] + area["born_force_shell"]
            k_squared = Decimal(str(k)) ** 2
            area["transport_force"] = Decimal(str(raw["transport_force"])) / k_squared
            for name, force in zip(("core", "shell"), raw["material_forces"], strict=True):
                area[f"material_force_{name}"] = Decimal(str(force[2])) / k_squared
        return area

    plane = solve(k0, "plane")
    nodes = (solve(float(k), f"node-{i:03d}") for i, k in enumerate(grid.wave_numbers(k0)))
    return plane, average_force_response(nodes, quadrature=grid, k0=k0, pressure=1, precision_digits=60)


def direct_four_layer(sensor_root, sensor):
    k0 = 0.0025 / 0.8150050525494575
    grid = bmb_quadrature(nk=16, y_max=6)
    sensor_root.mkdir()

    def solve(k, run):
        raw = solve_four_layer(
            sensor, k=k, d=1e21, precision_digits=60, lmax=8, angular_order=16,
            work_dir=sensor_root / run,
        )
        return raw, four_layer_force_response(raw)

    raw, plane = solve(k0, "plane")
    labels = [layer["label"] for layer in raw["input"]["layers"]]
    nodes = (solve(float(k), f"node-{i:03d}")[1] for i, k in enumerate(grid.wave_numbers(k0)))
    return labels, plane, average_force_response(
        nodes, quadrature=grid, k0=k0, pressure=1, precision_digits=60,
    )


def check_body_rows(result, names, expected, *, absolute):
    assert result["unit"] == "m^2" and result["definition"], result
    rows = [*result["bodies"], result["assembly"]]
    assert [row["body"] for row in rows] == [*names, "total"], rows
    for row, (full, born) in zip(rows, expected, strict=True):
        assert isinstance(row["full_m2"], str) and isinstance(row["born_m2"], str), row
        validate_same_number(row["full_m2"], full, absolute=absolute)
        validate_same_number(row["born_m2"], born, absolute=absolute)
        with localcontext() as context:
            context.prec = 60
            validate_same_number(row["difference_m2"], full - born, absolute=absolute)
            if born:
                assert row["ratio_status"] == "defined", row
                validate_same_number(row["full_over_born"], full / born)
            else:
                assert row["full_over_born"] is None and row["ratio_status"] == "zero_born", row


def diagnostics_by_name(result):
    checks = {item["check"]: item for item in result["diagnostics"]}
    assert checks and len(checks) == len(result["diagnostics"])
    for item in checks.values():
        with localcontext() as context:
            context.prec = 60
            lhs, rhs = Decimal(item["lhs"]), Decimal(item["rhs"])
            validate_same_number(item["difference"], lhs - rhs, absolute="1e-65")
            absolute = Decimal(item["absolute_tolerance"])
            relative = Decimal(item["relative_tolerance"])
            within_tolerance = abs(lhs - rhs) <= absolute + relative * max(abs(lhs), abs(rhs))
            assert item["passed"] is within_tolerance, item
    return checks


async def check_core(session, root, coupling, notebook):
    result = await call(session, "check_body_born", {"coupling": coupling})
    assert result["preset"] == "core_shell"
    body_names = ("core", "shell")
    direct = direct_core(root / f"core-{coupling}", coupling)
    for index, (mode, ref) in enumerate(zip(("plane_wave", "bmb"), direct, strict=True)):
        reference_rows = [
            (ref[f"force_{body}"], ref[f"born_force_{body}"]) for body in (*body_names, "total")
        ]
        response = result[mode]
        check_body_rows(response, body_names, reference_rows, absolute="1e-14")
        checks = diagnostics_by_name(response)
        assert checks["contour_partition"]["passed"]
        for check, channel in (
            ("core_contour_vs_material", "material_force_core"),
            ("shell_contour_vs_material", "material_force_shell"),
            ("exterior_contour_vs_transport", "transport_force"),
        ):
            validate_same_number(checks[check]["rhs"], ref[channel], absolute="1e-14")
        ratios = [row["full_over_born"] for row in (*response["bodies"], response["assembly"])]
        precision = 4 if index == 0 else 3
        assert tuple(f"{Decimal(ratio):.{precision}f}" for ratio in ratios) == notebook[index]
        discrepant = [name for name, entry in checks.items() if not entry["passed"]]
        assert not discrepant, (coupling, mode, discrepant)
    print(f"Core and shell at g={coupling:g}: paired plane-wave and BMB Born checks passed.", flush=True)


async def check_four_layer(session, root, sensor):
    result = await call(session, "check_body_born", {"preset": sensor})
    assert result["preset"] == sensor
    names, *references = direct_four_layer(root / sensor, sensor)
    for mode, ref in zip(("plane_wave", "bmb"), references, strict=True):
        forces = [(ref[f"force_{i}"], ref[f"born_force_{i}"]) for i in range(1, 5)]
        with localcontext() as context:
            context.prec = 60
            forces.append(tuple(sum(body) for body in zip(*forces, strict=True)))
        response = result[mode]
        check_body_rows(response, names, forces, absolute="1e-70")
        diagnostics = diagnostics_by_name(response)
        validate_same_number(
            diagnostics["exterior_contour_vs_transport"]["rhs"], ref["transport_force"],
            absolute="1e-70",
        )
        differential = response["differential"]
        assert differential["unit"] in {"m²/kg", "m^2/kg"}
        assert "inner" in differential["definition"].lower()
        assert "outer" in differential["definition"].lower()
        for field, key in (("material", "Q"), ("contour", "Q_contour"), ("born", "Q_born")):
            assert isinstance(differential[field], str), differential
            validate_same_number(differential[field], ref[key], absolute="1e-70")
        discrepant = [name for name, entry in diagnostics.items() if not entry["passed"]]
        assert not discrepant, (sensor, mode, discrepant)
        print(f"  {sensor} {mode}, Q material/contour/Born [m²/kg]: "
              f"{Decimal(differential['material']):.8E}, {Decimal(differential['contour']):.8E}, "
              f"{Decimal(differential['born']):.8E}", flush=True)
    print(f"{sensor}: four body forces and compact differential checked against direct Python.", flush=True)


async def run(server, catalog_only):
    with tempfile.TemporaryDirectory(prefix="uldm-mcp-client-") as temporary:
        root = Path(temporary)
        parameters = StdioServerParameters(
            command=str(server), args=[], cwd=root,
            env={"PYTHONPATH": "", "TMPDIR": str(root)},
        )
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(minutes=12)) as session:
                initialized = await session.initialize()
                assert initialized.serverInfo.name
                tools = await session.list_tools()
                assert {tool.name for tool in tools.tools} == {
                    "describe_preset", "compare_terrestrial_recasts", "check_body_born",
                }
                resources = await session.list_resources()
                guide = next(resource.uri for resource in resources.resources if str(resource.uri) == "uldm://guide")
                conventions = await session.read_resource(guide)
                assert "momentum flux" in conventions.contents[0].text
                listing = await call(session, "describe_preset", {})
                assert {preset["id"] for preset in listing["presets"]} == {
                    "torsion_balance", "core_shell", "SUEP", "SUREF",
                }
                await check_catalog(session)
                if catalog_only:
                    return
                await expect_error(session, "check_body_born", {"k_m_inv": -1}, "k_m_inv")
                with shared_worker_lock():
                    await expect_error(session, "check_body_born", {}, "busy")

                zero = await call(session, "check_body_born", {"coupling": 0})
                for mode in ("plane_wave", "bmb"):
                    check_body_rows(
                        zero[mode], ("core", "shell"), [(Decimal(0), Decimal(0))] * 3,
                        absolute="1e-14",
                    )
                print("Busy worker, zero Born denominator and recovery passed.", flush=True)
                await check_core(
                    session, root, 0.02, (("0.9611", "0.9702", "0.9691"), ("0.969", "0.978", "0.977")),
                )
                await check_core(
                    session, root, 0.2, (("0.6846", "0.7505", "0.7431"), ("0.734", "0.806", "0.797")),
                )
                for sensor in ("SUEP", "SUREF"):
                    await check_four_layer(session, root, sensor)
                await call(session, "compare_terrestrial_recasts", {"mass_eV": 1})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=shutil.which("uldm-mcp"),
                        help="Absolute path to the installed uldm-mcp executable")
    parser.add_argument("--catalog-only", action="store_true", help="Skip the numerical solvers")
    args = parser.parse_args()
    if args.server is None or not os.access(args.server, os.X_OK):
        parser.error("install the candidate in this environment or supply --server")
    if not Path(nbody_uldm.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        parser.error("the Python reference must be imported from the installed environment")
    print(f"Testing nbody-uldm {version('nbody-uldm')} via MCP SDK {version('mcp')}.", flush=True)
    asyncio.run(run(args.server.resolve(), args.catalog_only))


if __name__ == "__main__":
    main()
