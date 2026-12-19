"""Tests of larch.plots: two sample charts in house style."""

from __future__ import annotations

import struct
import subprocess
import sys

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.text import Text

from larch import plots


def png_size(path):
    """(width, height) in pixels and dots per inch of a PNG."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", raw[16:24])
    i = raw.index(b"pHYs")
    ppm = struct.unpack(">I", raw[i + 4:i + 8])[0]
    return w, h, round(ppm * 0.0254)


def gray(color):
    r, g, b, _ = to_rgba(color)
    return abs(r - g) < 1e-6 and abs(g - b) < 1e-6


def texts(figure):
    return [t for t in figure.findobj(Text)
            if t.get_visible() and t.get_text()]


def bar_chart():
    fig, ax = plots.fig()
    groups = plots.bars(
        ax, ["weak", "good", "strong", "good, 40 tools"],
        [0.55, 0.81, 0.95, 0.66],
        intervals=[(0.45, 0.65), (0.73, 0.88), (0.90, 0.98),
                   (0.56, 0.75)], value_fmt="{:.0%}")
    ax.set_ylabel("share of tasks solved")
    return fig, ax, groups


def line_chart(labels="auto"):
    fig, ax = plots.fig(height=2.6)
    drawn = plots.lines(ax, [1, 2, 4, 8, 16], {
        "sequential": [1, 2, 4, 8, 16],
        "threads": [1, 1.1, 1.3, 1.9, 3.2],
        "asyncio": [1, 1.05, 1.15, 1.4, 2.0]}, labels=labels)
    ax.set_xlabel("requests")
    return fig, ax, drawn


def test_sample_bar_chart(tmp_path):
    fig, ax, groups = bar_chart()
    assert isinstance(fig.canvas, FigureCanvasAgg)
    patches = list(groups[0])
    assert len(patches) == 4
    assert all(gray(p.get_facecolor()) for p in patches)
    looks = {(to_rgba(p.get_facecolor()), p.get_hatch())
             for p in patches}
    assert len(looks) == 4  # every bar prints differently
    assert len(ax.collections) >= 1  # the error bars
    words = [t.get_text() for t in texts(fig)]
    assert "95%" in words and "good, 40\ntools" in words
    assert min(t.get_fontsize() for t in texts(fig)) >= 7.5
    path = plots.save(fig, "test-bars", out_dir=tmp_path)
    assert path == tmp_path / "test-bars.png"
    assert png_size(path) == (1230, 720, 300)


def test_sample_line_chart(tmp_path):
    fig, ax, drawn = line_chart()
    assert all(gray(line.get_color()) for line in drawn)
    looks = {(line.get_linestyle(), line.get_marker())
             for line in drawn}
    assert len(looks) == 3
    words = [t.get_text() for t in texts(fig)]
    for name in ("sequential", "threads", "asyncio"):
        assert name in words  # direct labels, no legend
    assert ax.get_legend() is None
    assert min(t.get_fontsize() for t in texts(fig)) >= 7.5
    path = plots.save(fig, "test-lines.png", out_dir=tmp_path)
    assert png_size(path) == (1230, 780, 300)
    fig, ax, _ = line_chart(labels="legend")
    assert ax.get_legend() is not None


def test_grouped_bars_have_a_legend():
    fig, ax = plots.fig()
    plots.bars(ax, ["recall@3", "MRR"],
               {"BM25": [0.62, 0.51], "LSA": [0.74, 0.60]},
               intervals={"BM25": [(0.6, 0.64), (0.5, 0.52)]})
    legend = ax.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [
        "BM25", "LSA"]


def test_save_is_repeatable_and_checks_names(tmp_path):
    a = plots.save(bar_chart()[0], "one", out_dir=tmp_path)
    b = plots.save(bar_chart()[0], "two", out_dir=tmp_path)
    assert a.read_bytes() == b.read_bytes()
    with pytest.raises(ValueError):
        plots.save(bar_chart()[0], "Bad Name", out_dir=tmp_path)


def test_default_folder_is_the_books_charts_folder():
    folder = plots._book_dir()
    assert folder.parts[-2:] == ("images", "charts")
    assert (folder.parent.parent / "context").is_dir()


def test_import_leaves_pyplot_alone():
    code = ("import sys, larch.plots as p; p.fig(); "
            "print('matplotlib.pyplot' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True,
                         timeout=120, check=True).stdout
    assert out.strip() == "False"
