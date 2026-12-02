"""Published constraints with explicit native coordinates and per-result mappings."""

from copy import deepcopy
from functools import lru_cache
import json
import numpy as np

from . import _DATA, available_panels, panel_info
from ._curves import _read_table, draw_segments, positive_range

# GeV units. Use the same kappa as the packaged paper panels.
KAPPA = 2.903543424313321e-19
M_E_GEV = 0.00051099895
M_N = 0.939
HBARC_GEV_CM = 1.973269804e-14
GEV_MINUS2_TO_CM3_S = HBARC_GEV_CM**2 * 2.99792458e10

NATIVE_LABELS = {
    "delaunay_electron": r"$|d_{m_e}^{(2)}|$ (Delaunay)",
    "inverse_universal_scale_gev_inv": r"$1/\Lambda$ [GeV$^{-1}$]",
    "day_electron_scale_gev": r"$f_e$ [GeV]",
    "sigma_n_cm2": r"$\sigma_N$ [cm$^2$]",
    "inverse_lambda_n_gev_inv": r"$1/\Lambda_N$ [GeV$^{-1}$]",
    "photon_lambda_GeV": r"$\Lambda_\gamma$ [GeV]",
    "inverse_photon_scale_gev_inv": r"$1/\Lambda_\gamma$ [GeV$^{-1}$]",
    "photon_annihilation_cm3_s": r"$N_\gamma\langle\sigma v\rangle/2$ [cm$^3$ s$^{-1}$]",
    "barbosa_inverse_lambda_gev_inv": r"$1/\Lambda_N$ [GeV$^{-1}$] (Barbosa–Fichet)",
    "sherrill_photon": r"$|d_\gamma^{(2)}|$ (Sherrill)",
    "sherrill_electron_minus_gluon": r"$|d_{m_e}^{(2)}-d_g^{(2)}|$ (Sherrill)",
    "sherrill_light_quark_minus_gluon": r"$|d_q^{(2)}-d_g^{(2)}|$ (Sherrill)",
    "electron_minus_gluon": r"$d_{m_e}^{(2)}-d_g^{(2)}$ (maximum reach)",
    "light_quark_minus_gluon": r"$d_{\hat m}^{(2)}-d_g^{(2)}$ (maximum reach)",
    "isolated_charge_gluon": r"$d_g^{(2)}$ (composition-independent term)",
    "higgs_d": r"$d_H^{(2)}$ (Higgs portal)",
}

_SYMBOL = {
    "universal": "d^{(2)}",
    "photon": "d^{(2)}_e",
    "gluon": "d^{(2)}_g",
    "electron_mass": "d^{(2)}_{m_e}",
    "average_light_quark_mass": r"d^{(2)}_{\hat m}",
    "quark_mass_difference": r"d^{(2)}_{\delta m}",
}

_MAPPING_NOTES = {
    "identity": "Same coefficient in the package convention on the stated one-operator slice.",
    "delaunay_electron": "Reduced Planck convention gives package d_me = 2 d_me(Delaunay).",
    "universal_inverse_scale": "Universal conformal factor gives d = 2/(kappa Lambda)^2.",
    "day_electron_scale": "Day couples phi^2/(2 f_e) to the electron bilinear. |d_me| = 1/(kappa^2 m_e f_e).",
    "sherrill_double": "Package d = 2 times the Sherrill coefficient on this one-operator slice.",
    "sherrill_gluon_slice": "Both Sr/Cs mass differences change for gluon alone. "
                            "Use 2/(1 + 0.07) times the electron-difference limit.",
    "photon_inverse_scale": "Positive photon coefficient d = (Lambda_gamma^-1 / kappa)^2.",
    "maximum_reach": "Burrage maximum reach with one term in the material charge. "
                     "The electron or light-quark slice sets d_g and all other coefficients to zero.",
    "universal_charge": "Equal mass coefficients and zero photon coefficient give "
                        "alpha_A = kappa^2 d for every material in Eq. (4).",
    "photon_scale": "L = phi^2 F^2/(8 Lambda_gamma^2), d_e = 1/(kappa Lambda_gamma)^2.",
    "annihilation_photon": "Match Kasuya Fig. 6 emissivity to a self-conjugate two-photon rate. Physical sigma v is half the plotted ordinate.",
    "sigma_isoscalar": "Equal proton and neutron contact amplitudes. Universal mass-density "
                       "approximation, shown on the positive branch. The cross section fixes "
                       "only the magnitude. Applicability also depends on the individual result.",
}

_NUCLEON = {"sigma_n_cm2", "inverse_lambda_n_gev_inv", "nucleon_lambda_GeV", "abs_d_n"}
_PHOTON = {"photon_lambda_GeV", "inverse_photon_scale_gev_inv", "abs_d_photon",
           "physical_annihilation_cm3_s"}


def convert_ordinate(mass_eV, values, *, source, target):
    """Convert positive native coordinates within one operator, including inverse maps.

    Nucleon conventions: sigma_n_cm2, inverse_lambda_n_gev_inv, nucleon_lambda_GeV,
    abs_d_n. Photon conventions include the scale, inverse scale and
    physical_annihilation_cm3_s for self-conjugate scalars into two photons.
    This physical rate is independent of an author's plotted emissivity convention.
    NaN values propagate as gaps.
    """
    mass, value = np.broadcast_arrays(np.asarray(mass_eV, dtype=float),
                                      np.asarray(values, dtype=float))
    if np.any(~np.isfinite(mass) | (mass <= 0)):
        raise ValueError("mass_eV must be finite and positive")
    if np.any(np.isinf(value) | (value <= 0)):
        raise ValueError("ordinate must be positive and finite or NaN for a gap")
    pair = {source, target}
    if pair <= {"abs_d_electron_mass", "delaunay_electron", "day_electron_scale_gev"}:
        if source == target:
            return value.copy()
        d = value
        if source == "delaunay_electron":
            d = 2 * value
        elif source == "day_electron_scale_gev":
            d = 1 / (KAPPA**2 * M_E_GEV * value)
        if target == "delaunay_electron":
            return d / 2
        if target == "day_electron_scale_gev":
            return 1 / (KAPPA**2 * M_E_GEV * d)
        return d
    if pair <= {"abs_d_universal", "inverse_universal_scale_gev_inv"}:
        if source == target:
            return value.copy()
        if target == "abs_d_universal":
            return 2 * (value / KAPPA)**2
        return KAPPA * np.sqrt(value / 2)
    if not (pair <= _NUCLEON or pair <= _PHOTON):
        raise ValueError(f"No same-operator conversion from {source!r} to {target!r}")
    if source == target:
        return value.copy()
    if pair <= _PHOTON:
        # At threshold, sigma*v = m_phi^2 / (8 pi Lambda_gamma^4).
        rate_factor = GEV_MINUS2_TO_CM3_S * (mass * 1e-9)**2 / (8 * np.pi)
        if source == "photon_lambda_GeV":
            inverse_scale = 1 / value
        elif source == "abs_d_photon":
            inverse_scale = KAPPA * np.sqrt(value)
        elif source == "physical_annihilation_cm3_s":
            inverse_scale = (value / rate_factor)**0.25
        else:
            inverse_scale = value
        if target == "abs_d_photon":
            return (inverse_scale / KAPPA)**2
        if target == "physical_annihilation_cm3_s":
            return rate_factor * inverse_scale**4
        if target == "photon_lambda_GeV":
            return 1 / inverse_scale
        return inverse_scale

    # sigma_cm2 = (g_N / A)^2, with g_N in inverse GeV.
    a = np.sqrt(4 * np.pi) * (1 + mass * 1e-9 / M_N) / HBARC_GEV_CM
    if source == "sigma_n_cm2":
        g = np.sqrt(value) * a
    elif source == "nucleon_lambda_GeV":
        g = 1 / value
    elif source == "abs_d_n":
        g = value * (KAPPA**2 * M_N)
    else:
        g = value
    if target == "sigma_n_cm2":
        return (g / a)**2
    if target == "nucleon_lambda_GeV":
        return 1 / g
    if target == "abs_d_n":
        return g / (KAPPA**2 * M_N)
    return g


@lru_cache(maxsize=1)
def _catalog():
    catalog = {}
    for _, coupling in available_panels("quadratic"):
        panel = panel_info("quadratic", coupling)
        for name, item in panel["curves"].items():
            curve_id = f"paper_{coupling}_{name}"
            default = name == "bbn" or item["role"] in {"bound", "recast", "estimate", "sensitivity"}
            # Gan et al. supply the extended-view photon SN estimate.
            if coupling == "photon" and name == "sn1987a":
                default = False
            catalog[curve_id] = {
                **item, "id": curve_id, "ordinate": "d_" + coupling,
                "source_detail": panel["paper"] + ". " + panel["convention"],
                "resource": f"quadratic/{coupling}/" + item.get("file", name + ".csv"),
                "mappings": {coupling: "identity"}, "default": default,
                "fill": item.get("fill", "none"), "value_column": "d",
            }
    for folder in sorted(_DATA.joinpath("literature").iterdir(), key=lambda f: f.name):
        if not folder.joinpath("catalog.json").is_file():
            continue
        entries = json.loads(folder.joinpath("catalog.json").read_text(encoding="utf-8"))
        for item in entries:
            curve_id = item["id"]
            if curve_id in catalog:
                raise ValueError(f"Duplicate constraint ID {curve_id!r}")
            catalog[curve_id] = {**item, "resource": f"literature/{folder.name}/{item['file']}",
                                 "value_column": "value"}
    lineage = json.loads(_DATA.joinpath("lineage.json").read_text(encoding="utf-8"))
    for group in lineage["legacy_groups"]:
        fields = {k: v for k, v in group.items() if k != "curve_ids"}
        for key in group["curve_ids"]:
            catalog[key].update(fields)
    additions = json.loads(_DATA.joinpath("pass3_lineage.json").read_text(encoding="utf-8"))
    for key, fields in additions["entry_updates"].items():
        catalog[key].update(fields)
    parents = {**lineage["dataset_parents"], **additions["dataset_parents"]}
    for entry in catalog.values():
        ancestors = set(entry.get("parent_dataset_ids", []))
        for ds in [*entry["dataset_ids"], *ancestors]:
            seen = set()
            while ds in parents:
                if ds in seen:
                    raise ValueError(f"Dataset lineage cycle at {ds}")
                seen.add(ds)
                ds = parents[ds]
                ancestors.add(ds)
        entry["parent_dataset_ids"] = sorted(ancestors)
        entry["kind"] = _result_kind(entry["role"])
    return catalog


def _result_kind(role):
    if role in {"projection", "forecast"}:
        return "projection"
    if role in {"screening", "consistency", "matter_affected", "applicability", "perturbativity"}:
        return "applicability"
    return "constraint"


def _check_coupling(coupling):
    if coupling not in _SYMBOL:
        raise ValueError(f"Unknown coupling {coupling!r}. Choose from {', '.join(_SYMBOL)}")


def available_constraints(coupling=None, *, dataset=None, observable=None, analysis=None, kind=None):
    """Return fresh metadata keyed by stable ID. With no filter, include native-only entries."""
    if kind not in {None, "constraint", "projection", "applicability"}:
        raise ValueError("kind must be constraint, projection or applicability")
    if coupling is not None:
        _check_coupling(coupling)
    return {key: {**deepcopy(entry), "mapping_notes": {c: _MAPPING_NOTES[m]
                                             for c, m in entry["mappings"].items()}}
            for key, entry in _catalog().items()
            if (coupling is None or coupling in entry["mappings"])
            and (dataset is None or dataset in entry["dataset_ids"] + entry["parent_dataset_ids"])
            and (observable is None or observable == entry["observable_id"])
            and (analysis is None or analysis == entry["analysis_id"])
            and (kind is None or kind == entry["kind"])}


def projection_index():
    """Discover numerical forecasts and bibliographic forecasts awaiting extraction."""
    records = {k: dict(v, availability="tabulated")
               for k, v in available_constraints(kind="projection").items()}
    refs = json.loads(_DATA.joinpath("projection_references.json").read_text(encoding="utf-8"))
    records.update({v["id"]: dict(v, availability="reference_only", kind="projection") for v in refs})
    return records


def _mapped_values(mass, values, entry, mapping):
    if mapping in {"identity", "maximum_reach", "universal_charge"}:
        return values
    if mapping in {"day_electron_scale", "delaunay_electron", "universal_inverse_scale"}:
        target = "abs_d_universal" if mapping == "universal_inverse_scale" else "abs_d_electron_mass"
        return convert_ordinate(mass, values, source=entry["ordinate"], target=target)
    if mapping == "sherrill_double":
        return 2 * values
    if mapping == "sherrill_gluon_slice":
        return (2 / 1.07) * values
    if mapping == "annihilation_photon":
        return convert_ordinate(mass, values / 2, source="physical_annihilation_cm3_s",
                                target="abs_d_photon")
    if mapping in {"photon_inverse_scale", "photon_scale", "sigma_isoscalar"}:
        target = "abs_d_n" if mapping == "sigma_isoscalar" else "abs_d_photon"
        return convert_ordinate(mass, values, source=entry["ordinate"], target=target)
    raise ValueError(f"Unknown mapping {mapping!r} for {entry['id']}")



def _ordinate_label(ordinate):
    if ordinate in NATIVE_LABELS:
        return NATIVE_LABELS[ordinate]
    symbol = _SYMBOL[ordinate.removeprefix("d_")]
    return f"${symbol}$ (positive branch)"


def _values(entry, coupling, ordinate):
    if ordinate not in {"dilatonic", "native"}:
        raise ValueError("ordinate must be 'dilatonic' or 'native'")
    mapping = None
    if ordinate == "dilatonic":
        mapping = entry["mappings"].get(coupling)
        if mapping is None:
            raise ValueError(f"{entry['id']!r} has no mapping from {entry['ordinate']} "
                             f"to {coupling!r}. Available mappings: {list(entry['mappings'])}")
    path = _DATA.joinpath(*entry["resource"].split("/"))
    edges, segments = _read_table(path, entry.get("mass_range_eV"),
                                  value_column=entry["value_column"])
    fill = entry["fill"]
    side = entry.get("excluded_side", fill if fill != "none" else None)
    if ordinate == "dilatonic":
        fill = entry.get("dilatonic_fill", fill)
    if mapping is not None:
        decreasing = mapping in {"photon_scale", "day_electron_scale"}
        converted = []
        for mass, ys in segments:
            values = [_mapped_values(mass, y, entry, mapping)
                      for y in ys]
            converted.append((mass, values[::-1] if decreasing else values))
        segments = converted
        if decreasing:
            reverse = {"above": "below", "below": "above"}
            fill = reverse.get(fill, fill)
            side = reverse.get(side, side)
    allowed = {"none", "between"} if len(edges) == 2 else {"none", "above", "below"}
    if fill not in allowed:
        raise ValueError(f"Invalid fill {fill!r} for {entry['id']}")
    return {"segments": segments, "ordinate": entry["ordinate"] if ordinate == "native"
            else "d_" + coupling, "fill": fill, "excluded_side": side, "mapping": mapping}


def constraint_data(curve_id, *, coupling="universal", ordinate="dilatonic"):
    """Return segments (mass_eV, [line] or [lower, upper]), fill, and mapping."""
    _check_coupling(coupling)
    catalog = _catalog()
    if curve_id not in catalog:
        raise ValueError(f"Unknown constraint {curve_id!r}")
    return _values(catalog[curve_id], coupling, ordinate)


def _visible_values(data, xlim):
    """Finite displayed values, including interpolation at window edges."""
    visible = []
    for curve in data:
        for mass, ys in curve["segments"]:
            for y in ys:
                inside = (xlim[0] <= mass) & (mass <= xlim[1]) & np.isfinite(y)
                visible.extend(y[inside])
                for edge in xlim:
                    i = np.searchsorted(mass, edge)
                    if 0 < i < len(mass) and np.isfinite(y[i-1:i+1]).all():
                        visible.append(np.exp(np.interp(np.log(edge), np.log(mass[i-1:i+1]),
                                                        np.log(y[i-1:i+1]))))
    return visible


def _limits(data, xlim):
    visible = _visible_values(data, xlim)
    if not visible:
        return (1, 10)
    low, high = min(visible), max(visible)
    padding = 10**max(0.25, 0.06 * (np.log10(high) - np.log10(low)))
    return low / padding, high * padding


def plot_constraints(coupling="universal", *, include=None, ordinate="dilatonic",
                     xlim=None, ylim=None, ax=None, selection="default"):
    """Plot compatible published results; select explicit curve IDs for a native-axis plot."""
    _check_coupling(coupling)
    if ordinate not in {"dilatonic", "native"}:
        raise ValueError("ordinate must be 'dilatonic' or 'native'")
    catalog = _catalog()
    if selection not in {"default", "all_analyses", "projections"}:
        raise ValueError("selection must be default, all_analyses, or projections")
    if include is not None and selection != "default":
        raise ValueError("Use explicit include or select a catalog view")
    if include is None:
        if ordinate == "native":
            raise ValueError("Select compatible native curves with include")
        kind = "projection" if selection == "projections" else "constraint"
        ids = [key for key, v in catalog.items() if v["kind"] == kind
               and (v["default"] or selection != "default") and coupling in v["mappings"]]
    else:
        ids = [include] if isinstance(include, str) else list(include)
    if len(ids) != len(set(ids)):
        raise ValueError("Each constraint ID may be selected once")
    for key in ids:
        if key not in catalog:
            raise ValueError(f"Unknown constraint {key!r}; see available_constraints()")
    data = [_values(catalog[key], coupling, ordinate) for key in ids]
    axis_id = "d_" + coupling
    if ordinate == "native":
        axes = {curve["ordinate"] for curve in data}
        if len(axes) != 1:
            raise ValueError(f"Select curves with one common native ordinate. Found {sorted(axes)}")
        axis_id = axes.pop()
    ylabel = _ordinate_label(axis_id)
    if ordinate == "native" and any(catalog[key].get("coupling_sign") == "negative" for key in ids):
        if any(catalog[key].get("coupling_sign") != "negative" for key in ids):
            raise ValueError("Select one sign branch on a native magnitude axis")
        ylabel = ylabel.split(" (")[0] + " (negative branch, magnitude)"
    if xlim is None:
        # A constant threshold's tabulation floor is arbitrary. Frame the
        # measured mass-dependent curves, while retaining the full native data.
        onsets = [x[0] for key, curve in zip(ids, data) if "mass_range_eV" not in catalog[key]
                  for x, _ in curve["segments"] if x[0] < 1]
        xlim = (min(onsets, default=1e-12), 1.0)
    xlim = positive_range(xlim, "xlim")
    selected = [(k, c) for k, c in zip(ids, data) if _visible_values([c], xlim)]
    ylim = positive_range(_limits(data, xlim) if ylim is None else ylim, "ylim")
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots(figsize=(10.4, 5.8), layout="constrained")
    ax.set(xscale="log", yscale="log", xlim=xlim, ylim=ylim,
           xlabel=r"$m_\phi$ [eV]", ylabel=ylabel)
    ax.grid(which="major", alpha=0.22, linewidth=0.5)
    ax.set_axisbelow(True)
    for key, curve in selected:
        entry = catalog[key]
        label = entry["label"]
        if entry["kind"] == "projection" and not any(t in label.lower() for t in ("forecast", "projection")):
            label += " (projection)"
        if key.startswith("paper_") and key.endswith("sn1987a"):
            label += " (cooling estimate)"
        if key == "sherrill_sr_cs_electron_difference" and coupling == "gluon" and ordinate == "dilatonic":
            label = "Sherrill Sr/Cs (gluon-only response)"
        if entry["role"] == "screening":
            label += " (screening)"
        if ordinate == "native" and entry.get("dilatonic_fill") == "none" and curve["fill"] == "above":
            label += "\n   Published shading, trapping edge unknown"
        draw_segments(ax, curve["segments"], label=label, color=entry.get("color"),
                      linestyle=entry.get("linestyle", "-"), fill=curve["fill"], fill_alpha=0.06,
                      line_alpha=entry.get("line_alpha"))
    if selected:
        title = None
        if any(curve["mapping"] == "sigma_isoscalar" for curve in data):
            title = "Nucleon curves: mass-density approximation"
        ax.legend(fontsize=8, title=title, title_fontsize=8, loc="center left",
                  bbox_to_anchor=(1.01, 0.5), frameon=False)
    return ax.figure, ax
