"""CSV parsing and drawing shared by built-in and user-supplied curves."""

import csv
import math
from itertools import groupby

import numpy as np


def positive_range(values, name):
    lo, hi = map(float, values)
    if not 0 < lo < hi < math.inf:
        raise ValueError(f"{name} requires two increasing positive finite endpoints")
    return lo, hi


def _read_table(path, mass_range_eV, *, value_column="d"):
    with path.open("r", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        rows = list(reader)
    if not rows:
        raise ValueError("empty CSV")
    value_fields = fields & {value_column, "lower", "upper"}
    if value_fields not in ({value_column}, {"lower", "upper"}):
        raise ValueError(f"provide {value_column} or lower,upper columns")
    edges = (value_column,) if value_column in value_fields else ("lower", "upper")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("row length differs from CSV header")
    if "mass_eV" not in fields:
        if len(edges) != 1 or len(rows) != 1 or mass_range_eV is None:
            raise ValueError("provide mass_eV or one threshold with mass_range_eV")
        rows = [dict(rows[0], mass_eV=x) for x in positive_range(mass_range_eV, "mass_range_eV")]
    elif mass_range_eV is not None:
        raise ValueError("mass_range_eV applies only to a single threshold d")

    segments = []
    for _, group in groupby(rows, key=lambda row: row.get("segment")):
        block = list(group)
        x = np.array([float(row["mass_eV"]) for row in block])
        if not np.all(np.isfinite(x) & (x > 0)) or np.any(np.diff(x) <= 0):
            raise ValueError("mass_eV must be positive, finite and increasing within each segment")
        ys = [np.array([float(row[edge] or "nan") for row in block]) for edge in edges]
        for y in ys:
            if np.any(np.isinf(y) | (y <= 0)):
                raise ValueError("couplings must be positive and finite, or NaN for a gap")
        if len(ys) == 2 and np.any(ys[0] > ys[1]):
            raise ValueError("lower exceeds upper")
        segments.append((x, ys))
    if not any(np.isfinite(y).any() for _, ys in segments for y in ys):
        raise ValueError("CSV has no finite coupling values")
    return edges, segments


def draw_table(ax, path, *, label, color, linestyle, fill, mass_range_eV):
    try:
        edges, segments = _read_table(path, mass_range_eV)
        allowed = ("none", "above", "below") if len(edges) == 1 else ("none", "between")
        if fill not in allowed:
            raise ValueError(f"fill must be one of {allowed} for columns {edges}")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc

    return draw_segments(ax, segments, label=label, color=color, linestyle=linestyle, fill=fill)


def draw_segments(ax, segments, *, label, color, linestyle, fill, fill_alpha=None, line_alpha=None):
    """Draw positive log-axis lines or bands with explicit segment breaks."""
    handle = None
    for x, ys in segments:
        for y in ys:
            line, = ax.plot(x, y, color=color, linestyle=linestyle, linewidth=1.8, alpha=line_alpha,
                            label=label if handle is None else "_nolegend_")
            if handle is None:
                handle = line
                color = line.get_color()
        if fill == "between":
            ax.fill_between(x, ys[0], ys[1], color=color,
                            alpha=0.16 if fill_alpha is None else fill_alpha, linewidth=0)
        elif fill in ("above", "below"):
            bottom, top = ax.get_ylim()
            boundary = top if fill == "above" else bottom
            visible = ys[0] <= top if fill == "above" else ys[0] >= bottom
            ax.fill_between(x, ys[0], boundary, where=visible, interpolate=True,
                            color=color, alpha=0.13 if fill_alpha is None else fill_alpha, linewidth=0)
    return handle
