"""House style for the book's charts: matplotlib, black and white.

    from larch import plots
    fig, ax = plots.fig()
    plots.bars(ax, ["weak", "good", "strong"],
               [0.55, 0.81, 0.95],
               intervals=[(0.45, 0.65), (0.72, 0.88),
                          (0.90, 0.98)])
    ax.set_ylabel("tasks solved")
    plots.save(fig, "ch16-bakeoff")  # images/charts/ch16-...png

Charts print 4.1 inches wide in black and white, so series are
told apart by line style, marker and hatch, never by gray level
alone; text is at least 7.5 pt; axes are thin and the grid is a
light gray hairline. Figures use the Agg canvas directly, so
importing this module never changes pyplot's backend.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

MIN_PT = 7.5
FILLS = ("#555555", "#bbbbbb", "#ffffff", "#888888", "#e6e6e6")
HATCHES = ("", "////", "", "\\\\\\\\", "....")
INKS = ("#000000", "#444444", "#777777", "#000000", "#444444")
STYLES = ("-", "--", ":", "-.", (0, (5, 1.5, 1, 1.5)))
MARKERS = ("o", "s", "^", "D", "v")

STYLE: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": MIN_PT,
    "ytick.labelsize": MIN_PT,
    "legend.fontsize": MIN_PT,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#d0d0d0",
    "grid.linewidth": 0.4,
    "grid.linestyle": "-",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "hatch.linewidth": 0.6,
    "hatch.color": "#000000",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def fig(
    height: float = 2.4, width: float = 4.1
) -> tuple[Figure, Axes]:
    """A figure in house style (inches) and its axes."""
    matplotlib.rcParams.update(STYLE)
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)  # Agg canvas, no pyplot involved
    return figure, figure.add_subplot()


def bars(
    ax: Axes,
    labels: Sequence[str],
    values: Sequence[float] | Mapping[str, Sequence[float]],
    intervals: Any = None,
    hatch: bool = True,
    value_fmt: str | None = None,
) -> list[Any]:
    """Gray bars, hatched in turn so each prints distinctly.

    values:    one number per label, or {series: numbers} for
               grouped bars (then a legend names the series)
    intervals: (low, high) per bar, drawn as error bars (or a
               dict of such lists for grouped bars)
    value_fmt: e.g. "{:.0%}" to print each value above its bar
    """
    series = dict(values) if isinstance(values, Mapping) else {
        "": list(values)}
    spans = (dict(intervals) if isinstance(intervals, Mapping)
             else {"": intervals})
    n = len(series)
    width = 0.8 / n
    drawn = []
    for i, (name, ys) in enumerate(series.items()):
        xs = [j + (i - (n - 1) / 2) * width
              for j in range(len(labels))]
        style = range(len(xs)) if n == 1 else [i] * len(xs)
        fills = [FILLS[s % len(FILLS)] for s in style]
        marks = [HATCHES[s % len(HATCHES)] if hatch else ""
                 for s in style]
        group = ax.bar(xs, ys, width * 0.9, color=fills,
                       edgecolor="#000000", linewidth=0.6,
                       hatch=None, label=name or None, zorder=2)
        for patch, mark in zip(group, marks):
            patch.set_hatch(mark or None)
        drawn.append(group)
        pairs = spans.get(name)
        if pairs is not None:
            low = [y - lo for y, (lo, _) in zip(ys, pairs)]
            high = [hi - y for y, (_, hi) in zip(ys, pairs)]
            ax.errorbar(xs, ys, yerr=[low, high], fmt="none",
                        ecolor="#000000", elinewidth=0.8,
                        capsize=2.5, capthick=0.8, zorder=3)
        if value_fmt:
            tops = [hi for _, hi in pairs] if pairs else ys
            for x, y, top in zip(xs, ys, tops):
                ax.annotate(value_fmt.format(y), (x, top),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha="center", va="bottom",
                            fontsize=MIN_PT)
    # long names wrap at spaces when the bars get narrow
    chars = max(6, 48 // max(1, len(labels)))
    names = [textwrap.fill(str(x), chars, break_long_words=False)
             for x in labels]
    ax.set_xticks(range(len(labels)), names)
    ax.tick_params(axis="x", length=0)
    if n > 1:
        ax.legend(ncols=min(n, 4), loc="best")
    return drawn


def lines(
    ax: Axes,
    x: Sequence[float],
    series: Mapping[str, Sequence[float]],
    labels: str = "auto",
) -> list[Any]:
    """Black and gray lines, each with its own style and marker.

    labels: "direct" (names at the line ends), "legend", or
            "auto" (direct for up to 4 series, else a legend)
    """
    drawn = []
    for i, (name, ys) in enumerate(series.items()):
        (line,) = ax.plot(
            list(x), list(ys), color=INKS[i % len(INKS)],
            linestyle=STYLES[i % len(STYLES)],
            marker=MARKERS[i % len(MARKERS)], markersize=4,
            markerfacecolor="white" if i % 2 else INKS[i % 5],
            label=name, zorder=2, clip_on=False)
        drawn.append(line)
    if labels == "auto":
        labels = "direct" if len(series) <= 4 else "legend"
    if labels == "legend":
        ax.legend(loc="best")
    elif labels == "direct":
        _end_labels(ax, drawn)
    return drawn


def _end_labels(ax: Axes, drawn: list[Any]) -> None:
    """Names at the right end of each line, spread apart."""
    ends = []
    for line in drawn:
        xs, ys = line.get_xdata(), line.get_ydata()
        ends.append([float(xs[-1]), float(ys[-1]),
                     line.get_label()])
    low, high = ax.get_ylim()
    gap = (high - low) * 0.07  # about one line of text
    ends.sort(key=lambda e: e[1])
    for a, b in zip(ends, ends[1:]):
        if b[1] - a[1] < gap:
            b[1] = a[1] + gap
    for x_end, y, name in ends:
        ax.annotate(name, (x_end, y), xytext=(5, 0),
                    textcoords="offset points", va="center",
                    fontsize=MIN_PT, annotation_clip=False)


def _book_dir() -> Path:
    here = Path(__file__).resolve()
    book = here.parents[3]  # the book's own build tree, when present
    if (book / "context").is_dir() and (book / "images").is_dir():
        return book / "images" / "charts"
    return Path.cwd() / "charts"


def save(fig: Figure, name: str,
         out_dir: str | Path | None = None) -> Path:
    """Write <name>.png at 300 dpi and return its path.

    name:    like "ch16-bakeoff" (lowercase, digits, hyphens)
    out_dir: folder; default BOOK/images/charts (or ./charts
             when larch lives outside the book's folder)
    """
    name = name[:-4] if name.endswith(".png") else name
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ValueError(
            f"chart name {name!r}: use lowercase letters, digits "
            "and hyphens, like 'ch16-bakeoff'")
    folder = Path(out_dir) if out_dir is not None else _book_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=300, facecolor="white",
                metadata={"Software": None})
    return path
