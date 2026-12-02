"""Load the packaged four-layer geometry and run its guarded calculation."""

import csv
import hashlib
import json
import math
from importlib.resources import files

from .resources import Run, source_hashes


GAMMA = 4 * math.pi * 6.67430e-11 / 299792458.0**2
CONTOURS = [.010, .020, .034, .045, .054, .0558, .91, 1.08]


def load_layers(sensor):
    if sensor not in ("SUEP", "SUREF"):
        raise ValueError("sensor must be SUEP or SUREF")

    inputs = files(__package__).joinpath("inputs")
    path = inputs.joinpath("geometry.csv")
    receipt = json.loads(inputs.joinpath("provenance.json").read_text(encoding="utf-8"))
    geometry = path.read_bytes()
    if hashlib.sha256(geometry).hexdigest() != receipt[path.name]["selected_sha256"]:
        raise ValueError("Four-layer geometry SHA-256 mismatch")

    layers = []
    for row in csv.DictReader(geometry.decode("utf-8").splitlines()):
        if row["channel"] != sensor:
            continue
        a, b, rho = (float(row[key]) for key in ("r_in_m", "r_out_m", "rho_kg_m3"))
        volume = 4 * math.pi / 3 * (b-a)*(a*a+a*b+b*b)
        layers.append({
            "layer": int(row["layer"]),
            "label": row["shell_id"],
            "role": row["role"],
            "material": row["material"],
            "r_in_m": a,
            "r_out_m": b,
            "rho_kg_m3": rho,
            "nominal_mass_kg": float(row["mass_kg"]),
            "mass_kg": volume*rho,
        })
    if [layer["layer"] for layer in layers] != [1, 2, 3, 4]:
        raise ValueError("Expected exactly four ordered layers")
    return layers


def run(payload, destination):
    from .born_layers import born_case, form_factor_case

    with Run(destination) as guard:
        p = dict(payload, layers=load_layers(payload["sensor"]), gamma=GAMMA, contours=CONTOURS)
        if p["precision_digits"] is None:
            from .layer_wave import wave_case

            result = wave_case(p)
            result["born"] = born_case(p)
            first, pair = (result["contour_forces"][i] for i in (2, 4))
            outer = [total-inner for inner, total in zip(first, pair)]
            result["test_forces"] = {"inner": first, "outer": outer}
            m1, m2 = (item["mass_kg"] for item in p["layers"][:2])
            result["Q_contour"] = (first[2]/m1-outer[2]/m2)/p["k"]**2
        else:
            from .precise import finite_case, static_case

            result = finite_case(p, dps=p["precision_digits"], lmax=p["lmax"], angular_order=p["angular_order"])
            result["static"] = static_case(p, dps=p["precision_digits"])
            result["born"] = form_factor_case(p)

        result["input"] = p
        result["units"] = {
            "force": "F/<phi^2>_inc in the package normalization",
            "Q": "m^2/kg",
            "tensor": "m^-2",
            "tensor_basis": "Cartesian xyz; phi=0, mu=cos(theta)",
        }
        if source_hashes() != guard.source_hashes:
            raise RuntimeError("An input or solver source changed during the calculation")
        result["source_sha256"] = guard.source_hashes
        (guard.output / "result.json").write_text(
            json.dumps(result, allow_nan=False) + "\n", encoding="utf-8"
        )
