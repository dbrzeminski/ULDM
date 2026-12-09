"""Named force benchmarks for the local ULDM MCP server."""

from dataclasses import asdict
from decimal import Decimal, localcontext
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from . import ConcentricGeometry, solve_concentric, solve_four_layer
from ._solvers.layer_run import CONTOURS, GAMMA, load_layers
from .bmb import (
    average_force_response,
    bmb_quadrature,
    concentric_force_response,
    four_layer_force_response,
)


FORCE_PRESETS = ("core_shell", "SUEP", "SUREF")
_SOURCE = "https://github.com/dbrzeminski/ULDM/blob/v0.10.0/"
_CORE_GEOMETRY = ConcentricGeometry(1.0, 1.4, 2.0, 0.5, 0.8)
_CORE_SOLVER = {
    "contours": (1.15, 1.3, 2.2, 2.5),
    "mu": tuple(np.linspace(-0.95, 0.95, 17).tolist()),
    "lmax": 10,
    "order": 10,
    "max_step": 0.25,
    "angular_order": 16,
    "born_order": 48,
}
_LAYER_SOLVER = {"precision_digits": 60, "lmax": 8, "angular_order": 16}
_QUADRATURE = {
    "core_shell": {
        "nk": 24, "y_max": 4.0, "quadrature_backend": "composite", "panel_order": 6,
    },
    "four_layer": {"nk": 16, "y_max": 6.0},
}
_REQUEST_SECONDS = 240
_BORN_CANCELLATION_RTOL = Decimal("1e-13")
_CORE_AREA_ATOL = Decimal("1e-11")
_LAYER_AREA_ATOL = Decimal("1e-35")


def describe_force_preset(preset: str) -> dict:
    """Expose the physical inputs and bounded settings before solving."""
    if preset not in FORCE_PRESETS:
        raise ValueError(f"Unknown force preset {preset!r}. Choose core_shell, SUEP or SUREF.")
    core = preset == "core_shell"
    quadrature = {
        "sigma_ratio": 1 / sqrt(2),
        "L_max": 1,
        **_QUADRATURE["core_shell" if core else "four_layer"],
    }
    info = {
        "id": preset,
        "preset": preset,
        "supported_operations": ["check_body_born"],
        "source": _SOURCE + ("examples/getting_started.ipynb" if core else
                             "examples/bmb_four_layer.py"),
        "incident_direction_xyz": [0, 0, 1],
        "bmb_boost_direction_xyz": [0, 0, 1],
        "quadrature": quadrature,
        "request_timeout_s": _REQUEST_SECONDS,
        "born_ratio_cancellation_rtol": str(_BORN_CANCELLATION_RTOL),
        "units": {"coupling": "dimensionless", "k_m_inv": "m^-1"},
    }
    if core:
        info.update(
            geometry=asdict(_CORE_GEOMETRY),
            geometry_units={"radii": "m", "potential_steps": "m^-2"},
            material_order=["core", "shell"],
            coupling_definition="g multiplies both supplied mass-squared steps.",
            defaults={"coupling": 0.02, "k_m_inv": 0.25},
            input_limits={"coupling": [0, 0.2], "k_m_inv": [0.05, 0.25]},
            solver={"name": "solve_concentric", **_CORE_SOLVER},
        )
    else:
        layers = load_layers(preset)
        info.update(
            geometry={"layers": layers, "model": "folded-volume spherical proxy"},
            material_order=[layer["label"] for layer in layers],
            coupling_definition="d is the universal quadratic coupling. The mass-squared "
                                "step of each material is d times gamma times its mass density.",
            potential_per_density_m_kg=GAMMA,
            defaults={"coupling": 1e21, "k_m_inv": 0.0025 / layers[-1]["r_out_m"]},
            input_limits={"coupling": [0, 1e25], "k_m_inv": [1e-4, 0.03]},
            solver={
                "name": "solve_four_layer",
                "contours": CONTOURS.copy(),
                "born_formfactor_order": 32,
                "born_arithmetic": "cancellation-safe double precision",
                **_LAYER_SOLVER,
            },
        )
    return info


def _input(name, value, info):
    if value is None:
        return info["defaults"][name]
    lo, hi = info["input_limits"][name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}] for {info['preset']}")
    return float(value)


def _axial_area(vector, k):
    return Decimal(str(vector[2])) / Decimal(str(k))**2


def _core_node(k, coupling, work_dir, timeout):
    result = solve_concentric(
        _CORE_GEOMETRY, k=k, coupling=coupling, work_dir=work_dir, timeout=timeout,
        **_CORE_SOLVER,
    )
    channels = concentric_force_response(result, k_m_inv=k)
    for body, vector in zip(("core", "shell"), result["material_forces"], strict=True):
        channels[f"material_{body}"] = _axial_area(vector, k)
    channels["transport"] = Decimal(str(result["transport_force"])) / Decimal(str(k))**2
    channels["born_force_total"] = channels["born_force_core"] + channels["born_force_shell"]
    return channels


def _layer_node(sensor, k, coupling, work_dir, timeout):
    result = solve_four_layer(
        sensor, k=k, d=coupling, work_dir=work_dir, timeout=timeout, **_LAYER_SOLVER,
    )
    channels = four_layer_force_response(result)
    channels["force_total"] = sum(channels[f"force_{i}"] for i in range(1, 5))
    channels["born_force_total"] = sum(channels[f"born_force_{i}"] for i in range(1, 5))
    return channels


def _add_born_scales(channels, body_ids):
    for body in body_ids:
        channels[f"born_scale_{body}"] = abs(channels[f"born_force_{body}"])
    channels["born_scale_total"] = sum(channels[f"born_scale_{body}"] for body in body_ids)
    return channels


def _row(label, channels, body, area_floor):
    full, born = (channels[f"{prefix}force_{body}"] for prefix in ("", "born_"))
    ratio = None
    if born == 0:
        status = "zero_born"
    elif abs(born) <= _BORN_CANCELLATION_RTOL * channels[f"born_scale_{body}"]:
        status = "unresolved_born_cancellation"
    elif abs(born) <= area_floor:
        status = "below_comparison_resolution"
    else:
        status = "defined"
        ratio = str(full / born)
    return {
        "body": label,
        "full_m2": str(full),
        "born_m2": str(born),
        "difference_m2": str(full - born),
        "full_over_born": ratio,
        "ratio_status": status,
    }


def _compare(name, lhs, rhs, *, relative_tolerance, absolute_tolerance, unit="m^2"):
    difference = lhs - rhs
    scale = max(abs(lhs), abs(rhs))
    threshold = absolute_tolerance + relative_tolerance * scale
    passed = abs(difference) <= threshold
    status = "consistent" if passed else "discrepancy"
    if passed and scale <= absolute_tolerance:
        status = "below_comparison_resolution"
    return {
        "check": name,
        "lhs": str(lhs),
        "rhs": str(rhs),
        "difference": str(difference),
        "relative_tolerance": str(relative_tolerance),
        "absolute_tolerance": str(absolute_tolerance),
        "unit": unit,
        "passed": passed,
        "status": status,
    }


def _core_diagnostics(channels):
    tolerance = {"relative_tolerance": Decimal("1e-4"), "absolute_tolerance": _CORE_AREA_ATOL}
    force = channels["force_total"]
    partition = _compare(
        "contour_partition", channels["force_core"] + channels["force_shell"], force,
        relative_tolerance=Decimal("1e-6"), absolute_tolerance=Decimal("1e-12"),
    )
    return [
        partition,
        _compare("core_contour_vs_material", channels["force_core"], channels["material_core"],
                 **tolerance),
        _compare("shell_contour_vs_material", channels["force_shell"], channels["material_shell"],
                 **tolerance),
        _compare("exterior_contour_vs_transport", force, channels["transport"], **tolerance),
    ]


def _layer_diagnostics(channels):
    tolerance = {"relative_tolerance": Decimal("1e-8"), "absolute_tolerance": _LAYER_AREA_ATOL}
    inner, pair, exterior = (channels[f"contour_force_{i}"] for i in (2, 4, 6))
    return [
        _compare("inner_test_contour_vs_material", inner, channels["force_1"], **tolerance),
        _compare("outer_test_contour_vs_material", pair - inner, channels["force_2"], **tolerance),
        _compare("payload_and_bus_contour_vs_material", exterior - pair,
                 channels["force_3"] + channels["force_4"], **tolerance),
        _compare("material_total_vs_exterior_contour", channels["force_total"], exterior,
                 **tolerance),
        _compare("exterior_contour_vs_transport", exterior, channels["transport_force"],
                 **tolerance),
        _compare("differential_material_vs_contour", channels["Q"], channels["Q_contour"],
                 relative_tolerance=Decimal("1e-8"), absolute_tolerance=Decimal("1e-35"),
                 unit="m^2/kg"),
    ]


def _result(channels, labels, *, core, bmb):
    area_floor = _CORE_AREA_ATOL if core else _LAYER_AREA_ATOL
    description = (
        "BMB longitudinal response area along the boost axis, summed over speed nodes "
        "with W[1,j] * (k_j/k0)^2. This coefficient multiplies the reference momentum flux."
        if bmb else "Signed axial response area <F_z> / (k^2 <phi^2>_infinity)."
    )
    result = {
        "definition": description,
        "unit": "m^2",
        "comparison_absolute_area_floor_m2": str(area_floor),
        "bodies": [_row(label, channels, body, area_floor) for body, label in labels.items()],
        "assembly": _row("total", channels, "total", area_floor),
        "diagnostics": _core_diagnostics(channels) if core else _layer_diagnostics(channels),
    }
    if not core:
        result["differential"] = {
            "definition": "Signed inner-minus-outer acceleration response per reference "
                          "momentum flux. The coherent Born channel includes d^2.",
            "unit": "m^2/kg",
            "material": str(channels["Q"]),
            "contour": str(channels["Q_contour"]),
            "born": str(channels["Q_born"]),
        }
        result["contour_note"] = (
            "The payload and bus share a material interface. The exterior and test-pair "
            "vacuum contours check their combined force."
        )
    return result


def body_born(preset: str, coupling: float | None = None, k_m_inv: float | None = None) -> dict:
    """Compute full and Born force responses for paired plane-wave and BMB cases."""
    info = describe_force_preset(preset)
    coupling = _input("coupling", coupling, info)
    k_m_inv = _input("k_m_inv", k_m_inv, info)
    core = preset == "core_shell"
    labels = ({"core": "core", "shell": "shell"} if core else
              {str(i): label for i, label in enumerate(info["material_order"], start=1)})
    rule = bmb_quadrature(**info["quadrature"])
    deadline = monotonic() + _REQUEST_SECONDS

    with TemporaryDirectory(prefix="uldm-mcp-") as temporary, localcontext() as context:
        context.prec = 60
        root = Path(temporary)

        def at_node(k, name):
            timeout = deadline - monotonic()
            if timeout <= 0:
                raise TimeoutError("The force comparison exceeded its time limit.")
            if core:
                channels = _core_node(k, coupling, root / name, timeout)
            else:
                channels = _layer_node(preset, k, coupling, root / name, timeout)
            return _add_born_scales(channels, labels)

        plane = at_node(k_m_inv, "plane")
        samples = (
            at_node(float(k), f"bmb-{i}") for i, k in enumerate(rule.wave_numbers(k_m_inv))
        )
        bmb = average_force_response(samples, k0=k_m_inv, quadrature=rule, precision_digits=60)
        return {
            "preset": preset,
            "inputs": {"coupling": coupling, "k_m_inv": k_m_inv, "k0_m_inv": k_m_inv},
            "solver": info["solver"],
            "quadrature": rule.metadata,
            "born_ratio_cancellation_rtol": str(_BORN_CANCELLATION_RTOL),
            "plane_wave": _result(plane, labels, core=core, bmb=False),
            "bmb": _result(bmb, labels, core=core, bmb=True),
        }
