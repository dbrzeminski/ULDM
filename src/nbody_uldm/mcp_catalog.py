"""Published terrestrial wind recasts and their reviewed interpretation."""

import csv
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
from math import exp, isfinite, log

import numpy as np

from .plotting import constraint_data, convert_ordinate

TORSION_PRESET = "torsion_balance"
_COOLING_ID = "matsumoto_sn_cooling"
_CURVE_IDS = (
    "matsumoto_roll_1964",
    "matsumoto_braginskii_1972",
    "matsumoto_eot_wash_1994",
    "matsumoto_eot_wash_2008_2012",
    _COOLING_ID,
)
_REVIEW_DATE = "2026-12-01"
_REVIEW_FILENAME = f"bounds_review_{_REVIEW_DATE}.csv"
_REVIEW_SHA256 = "bb515aeae5fdeed391ee2d8c9784612e5924282bf4e3d6ff2ec11fae6e7b9b16"
_MATSUMOTO_FIGURE = "https://arxiv.org/html/2506.07763v2#S4"
_COOLING_ORIGIN = "https://arxiv.org/abs/0709.3825"
_INTERPRETATION = (
    "Matsumoto et al.'s recasts assume the incident halo at the apparatus. "
    "Propagation through Earth and its atmosphere and each balance's response "
    "at the measured harmonic remain unverified across the published contours. "
    "The separate 1 m study provides a best-orientation benchmark. The cooling "
    "curve is the free-streaming energy-loss edge estimated by Olive and "
    "Pospelov and reproduced by Matsumoto et al."
)


def _review_snapshot():
    return {"date": _REVIEW_DATE, "filename": _REVIEW_FILENAME, "sha256": _REVIEW_SHA256}


@lru_cache(maxsize=1)
def _review_rows():
    path = files("nbody_uldm.plotting").joinpath("data", _REVIEW_FILENAME)
    snapshot = path.read_bytes()
    if sha256(snapshot).hexdigest() != _REVIEW_SHA256:
        raise RuntimeError(f"Unexpected checksum for the installed review snapshot {_REVIEW_FILENAME}")
    rows = {}
    for row in csv.DictReader(snapshot.decode("utf-8-sig").splitlines(keepends=True)):
        curve_id = row["catalog_id"]
        if curve_id in rows:
            raise RuntimeError(f"Duplicate catalog ID {curve_id!r} in {_REVIEW_FILENAME}")
        rows[curve_id] = row
    missing = set(_CURVE_IDS) - rows.keys()
    if missing:
        raise RuntimeError(f"Missing reviewed curve IDs: {', '.join(sorted(missing))}")
    return rows


def describe_torsion_preset() -> dict:
    """Describe the five curves and the mass input to the catalog comparison."""
    return {
        "id": TORSION_PRESET,
        "description": "Four published terrestrial torsion-balance wind recasts "
                       "and the nucleon supernova free-streaming cooling edge.",
        "operation": "compare_terrestrial_recasts",
        "inputs": {
            "mass_eV": {
                "unit": "eV",
                "meaning": "Scalar rest mass expressed as rest energy.",
                "domain": "Finite and positive. Individual curves have finite mass support.",
                "default": None,
            },
        },
        "sources": [_MATSUMOTO_FIGURE, _COOLING_ORIGIN],
        "curve_ids": list(_CURVE_IDS),
        "review_snapshot": _review_snapshot(),
    }


def _sample_native(segments, mass_eV):
    """Sample a line on its finite pieces and return those pieces' intervals."""
    intervals = []
    sigma = None
    for masses, (values,) in segments:
        finite = np.flatnonzero(np.isfinite(values))
        for piece in np.split(finite, np.flatnonzero(np.diff(finite) > 1) + 1):
            if not len(piece):
                continue
            x = masses[piece]
            y = values[piece]
            intervals.append([float(x[0]), float(x[-1])])
            if not x[0] <= mass_eV <= x[-1]:
                continue
            index = int(np.searchsorted(x, mass_eV))
            if x[index] == mass_eV:
                sigma = float(y[index])
            else:
                fraction = (log(mass_eV) - log(x[index - 1])) / (log(x[index]) - log(x[index - 1]))
                sigma = exp(log(y[index - 1]) + fraction * (log(y[index]) - log(y[index - 1])))
    if sigma is not None:
        return sigma, "available", intervals
    if min(low for low, _ in intervals) <= mass_eV <= max(high for _, high in intervals):
        return None, "gap", intervals
    return None, "outside_support", intervals


def terrestrial_recasts(mass_eV: float) -> dict:
    """Compare native cross sections and universal coupling magnitudes at one mass."""
    if isinstance(mass_eV, bool) or not isfinite(mass_eV) or mass_eV <= 0:
        raise ValueError("mass_eV must be finite and positive")
    review = _review_rows()
    rows = []
    for curve_id in _CURVE_IDS:
        reviewed = review[curve_id]
        curve = constraint_data(curve_id, coupling="universal", ordinate="native")
        if curve["ordinate"] != "sigma_n_cm2":
            raise RuntimeError(f"Unexpected native ordinate for {curve_id!r}")
        sigma, availability, support = _sample_native(curve["segments"], mass_eV)
        coupling = None if sigma is None else float(convert_ordinate(
            mass_eV, sigma, source="sigma_n_cm2", target="abs_d_n",
        ))
        is_cooling = curve_id == _COOLING_ID
        rows.append({
            "catalog_id": curve_id,
            "label": reviewed["reported_curve"],
            "catalog_role": reviewed["catalog_role"],
            "availability": availability,
            "mass_support_eV": support,
            "sigma_n_cm2": sigma,
            "abs_d_n": coupling,
            "below_cooling": None,
            "setting": reviewed["setting"],
            "earth_response_validity": reviewed["earth_response_validity"],
            "earth_response_note": reviewed["earth_response_note"],
            "review_status": reviewed["review_status"],
            "review_reason": reviewed["reason"],
            "owner_decision": reviewed["owner_decision"],
            "dataset_ids": reviewed["dataset_ids"].split(" | ") if reviewed["dataset_ids"] else [],
            "parent_dataset_ids": (reviewed["parent_dataset_ids"].split(" | ")
                                   if reviewed["parent_dataset_ids"] else []),
            "source": reviewed["source"],
            "source_figure": reviewed["figure"],
            "credit": ("Olive and Pospelov, as reproduced by Matsumoto et al."
                       if is_cooling else "Matsumoto et al."),
            "original_estimate_source": _COOLING_ORIGIN if is_cooling else None,
        })

    cooling = rows[-1]["sigma_n_cm2"]
    for row in rows[:-1]:
        if row["sigma_n_cm2"] is not None and cooling is not None:
            row["below_cooling"] = row["sigma_n_cm2"] < cooling

    return {
        "preset_id": TORSION_PRESET,
        "mass_eV": mass_eV,
        "rows": rows,
        "below_cooling_ids": [row["catalog_id"] for row in rows if row["below_cooling"]],
        "review_snapshot": _review_snapshot(),
        "coupling_mapping": {
            "source": "sigma_n_cm2",
            "target": "abs_d_n",
            "source_unit": "cm²",
            "target_unit": "dimensionless",
            "target_symbol": "|d^(2)|",
            "assumptions": "Equal proton and neutron contact amplitudes with the universal "
                           "mass-density approximation. The cross section fixes the magnitude.",
        },
        "interpretation": _INTERPRETATION,
    }
