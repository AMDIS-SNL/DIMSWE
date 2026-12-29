"""Look of all figures of a campaign's report: sizes, inks, and one fixed color per model."""

from __future__ import annotations

from typing import Any

INK, INK_SECONDARY, INK_MUTED = "#191919", "#52514e", "#898781"
GRID, AXIS, OTHERS, WINDOW = "#e6e5e0", "#c3c2b7", "#cfcdc6", "#f3f2ee"
#: three hues that can be told apart in any combination, also with color-vision deficiencies. Never more in one panel: other series
#: are gray, or have panels of their own
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQUENTIAL = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

#: color and line style of every model, in all figures
MODELS = {"truth": (INK, "-"), "rates": (BLUE, "-"), "residual": (BLUE, "-"), "mobility": (AQUA, "-"), "blackbox-free": (ORANGE, "-"),
          "blackbox-penalized": (ORANGE, (0, (4, 2)))}

#: text width of the report, and content width of a 16:9 slide, in inches
WIDTHS = {"report": 6.3, "slides": 5.6}
FONT_SIZES = {"report": 8.0, "slides": 8.5}


def apply_style(context: str = "report") -> Any:
    """Set matplotlib's defaults for the report or the slides, and return pyplot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = FONT_SIZES[context]
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": size,
            "axes.titlesize": size,
            "axes.labelsize": size,
            "xtick.labelsize": size - 1,
            "ytick.labelsize": size - 1,
            "legend.fontsize": size - 1,
            "axes.titlelocation": "left",
            "text.color": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.wspace": 0.06,
            "pdf.fonttype": 42,
        }
    )
    return plt


def sequential() -> Any:
    """The one-hue colormap of all magnitudes, light to dark."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)


def stamp(figure: Any, text: str) -> None:
    """Write a warning across a figure, for made-up or incomplete data."""
    figure.text(0.5, 0.5, text, rotation=25, ha="center", va="center", fontsize=26, color="#c0392b", alpha=0.28, weight="bold", zorder=100)
