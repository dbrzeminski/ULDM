"""Plot tabulated scalar coupling results and comparisons on Matplotlib axes."""

import json
from importlib.resources import files

__all__ = ["available_panels", "panel_info", "plot_csv", "plot_parameter_space",
           "available_constraints", "constraint_data", "convert_ordinate", "plot_constraints", "projection_index"]

_DATA = files(__package__).joinpath("data")
_ORDERS = ("linear", "quadratic")


def available_panels(order=None):
    """Return installed (order, coupling) pairs, optionally for one order."""
    if order is not None and order not in _ORDERS:
        raise ValueError("order must be 'linear' or 'quadratic'")
    panels = []
    for name in _ORDERS if order is None else (order,):
        folder = _DATA.joinpath(name)
        if folder.is_dir():
            panels.extend((name, panel.name) for panel in folder.iterdir()
                          if panel.joinpath("panel.json").is_file())
    return sorted(panels)


def _panel_folder(order, coupling):
    panels = available_panels(order)
    if (order, coupling) not in panels:
        choices = ", ".join(name for _, name in panels) or "(none)"
        raise ValueError(f"Unknown {order} panel {coupling!r}. Available: {choices}")
    return _DATA.joinpath(order).joinpath(coupling)


def panel_info(order, coupling):
    """Return the panel's axes, paper selection and curve metadata as a fresh dict."""
    path = _panel_folder(order, coupling).joinpath("panel.json")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_csv(ax, path, *, label, color=None, linestyle="-", fill="none",
             mass_range_eV=None):
    """Add a CSV to existing positive log axes and return its first Line2D.

    Use mass_eV,d for a line, mass_eV,lower,upper for an interval, or a single
    d value and mass_range_eV for a horizontal threshold. An optional segment
    column and missing coupling values break the curve. Set axis limits before
    requesting 'above' or 'below' shading to define the display extent.
    """
    from pathlib import Path
    from ._curves import draw_table

    return draw_table(ax, Path(path), label=label, color=color, linestyle=linestyle,
                      fill=fill, mass_range_eV=mass_range_eV)


def plot_parameter_space(order, coupling, *, curves=None, xlim=None, ylim=None, ax=None):
    """Draw a panel and return (figure, axes). All catalog entries appear by default.

    curves='paper' selects the entries in the original figure. A sequence of
    curve IDs selects a subset, and an empty sequence gives labeled axes only.
    xlim and ylim override the paper's framing.
    """
    folder = _panel_folder(order, coupling)
    panel = json.loads(folder.joinpath("panel.json").read_text(encoding="utf-8"))
    catalog = panel["curves"]
    if curves is None:
        selected = list(catalog)
    elif isinstance(curves, str):
        selected = panel["paper_curves"] if curves == "paper" else [curves]
    else:
        selected = list(curves)
    for name in selected:
        if name not in catalog:
            raise ValueError(f"Unknown curve {name!r} for {order}/{coupling}. "
                             f"Available: {', '.join(catalog)}")

    import matplotlib.pyplot as plt
    from ._curves import draw_table, positive_range

    xlim = positive_range(panel["xlim"] if xlim is None else xlim, "xlim")
    ylim = positive_range(panel["ylim"] if ylim is None else ylim, "ylim")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.set(xscale="log", yscale="log", xlim=xlim, ylim=ylim,
           xlabel=r"$m_{\rm DM}$ [eV]", ylabel=panel["ylabel"])
    ax.set_axisbelow(True)
    ax.grid(which="both", alpha=0.25, linewidth=0.5)
    factor = panel.get("kR_per_eV")
    if factor is not None:
        top = ax.secondary_xaxis("top", functions=(lambda x: x * factor, lambda x: x / factor))
        top.set_xlabel(r"$k R_\oplus$")

    for name in selected:
        entry = catalog[name]
        filename = entry.get("file", name + ".csv")
        draw_table(ax, folder.joinpath(filename), label=entry["label"],
                   color=entry.get("color"), linestyle=entry.get("linestyle", "-"),
                   fill=entry.get("fill", "none"), mass_range_eV=entry.get("mass_range_eV"))
    if selected:
        ax.legend(fontsize="small")
    return ax.figure, ax


from ._constraints import available_constraints, constraint_data, convert_ordinate, plot_constraints, projection_index
