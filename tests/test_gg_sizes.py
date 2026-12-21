"""
Sizes of points, lines and margins against ggplot2 (R).

The numbers below were measured in R's ggplot2 (ragg png, 2 x 2 inch, 600 dpi, theme_void): the width in pixels
of a single point (shapes 19, 21 and 1, stroke 0.5) and the ink of a line in points (ink = the summed darkness
across the line, so it does not depend on anti-aliasing).
"""
import matplotlib

matplotlib.use("Agg")

import io  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402
from plotnine import (aes, element_blank, element_line, geom_abline, geom_errorbar, geom_hline, geom_line,  # noqa: E402
                      geom_point, geom_rect, ggplot, scale_x_continuous, scale_y_continuous, theme, theme_bw,
                      theme_void, xlim, ylim)

from pwf._rcompat import (gg_ggplot_with_margin, gg_linewidth, gg_point_size, gg_theme_linewidth,  # noqa: E402
                          gg_theme_lines)

DPI = 600


def _png(plot, width, height):
    buffer = io.BytesIO()
    plot.save(buffer, format="png", width=width, height=height, dpi=DPI, verbose=False)
    buffer.seek(0)
    return np.array(Image.open(buffer).convert("L")).astype(float)


def _ink(image):
    return 1 - image / 255


def _clusters(values):
    """Ink (points) of each run of dark pixels along a line of pixels."""
    on, runs, start = values > 0.02, [], None
    for i, flag in enumerate(on):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            runs.append(values[start:i].sum() / DPI * 72)
            start = None
    return runs


def _point_width(size, shape_fill):
    data = pd.DataFrame({"x": [1], "y": [1]})
    plot = (ggplot(data, aes("x", "y")) + geom_point(size=size, shape="o", stroke=0.5, fill=shape_fill, color="black")
            + theme_void() + xlim(0, 2) + ylim(0, 2))
    ys, xs = np.where(_png(plot, 2, 2) < 250)
    return xs.max() - xs.min() + 1


# ggplot2 (R): geom_point(size = s, shape = 19 / 21 / 1, stroke = 0.5), width in pixels at 600 dpi
R_POINT_WIDTH = {1: 30, 2: 48, 3: 66, 5: 102}
# ggplot2 shape 16 has no border
R_POINT_WIDTH_16 = {1: 24, 2: 42, 3: 60, 5: 96}


@pytest.mark.parametrize("size", sorted(R_POINT_WIDTH))
@pytest.mark.parametrize("shape_fill", ["black", "none"])
def test_gg_point_size_matches_ggplot2(size, shape_fill):
    """Within one pixel (0.12 pt) of R's point; plotnine's own size is off by up to 13% (89 px against 102)."""
    assert abs(_point_width(gg_point_size(size, 0.5), shape_fill) - R_POINT_WIDTH[size]) <= 1


@pytest.mark.parametrize("size", sorted(R_POINT_WIDTH_16))
def test_gg_point_size_without_border_matches_shape_16(size):
    assert abs(_point_width(gg_point_size(size, 0.5, border=False), "black") - R_POINT_WIDTH_16[size]) <= 1


def test_gg_point_size_values():
    assert gg_point_size(1.5) == pytest.approx(1.6063, abs=1e-3)
    # more stroke, less size: the stroke counts twice in plotnine
    assert gg_point_size(3, 1) < gg_point_size(3, 0.5) + 0.5


def test_default_geom_widths_are_thinner_than_ggplot2():
    """The reason for gg_linewidth(): plotnine's size 0.5 is 0.886 pt, ggplot2's linewidth 0.5 is 1.067 pt."""
    data = pd.DataFrame({"x": [0, 1, 2], "y": [1, 1, 1]})
    for size, expected in ((0.5, 0.886), (gg_linewidth(0.5), 1.067)):
        plot = ggplot(data, aes("x", "y")) + geom_line(size=size) + theme_void() + ylim(0, 2)
        image = _ink(_png(plot, 3, 3))
        assert _clusters(image[:, image.shape[1] // 2])[0] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("make, along_rows", [
    (lambda s: geom_hline(yintercept=1, size=s), False),
    (lambda s: geom_errorbar(aes(ymin=0.5, ymax=1.5), width=0.2, size=s), True),  # measured on its vertical stem
])
def test_gg_linewidth_geoms_match_ggplot2(make, along_rows):
    data = pd.DataFrame({"x": [0, 1, 2], "y": [1, 1, 1]})
    plot = ggplot(data, aes("x", "y")) + make(gg_linewidth(0.5)) + theme_void() + ylim(0, 2)
    image = _ink(_png(plot, 3, 3))
    values = image[image.shape[0] // 2, :] if along_rows else image[:, image.shape[1] // 2 + 1]
    assert _clusters(values)[0] == pytest.approx(1.067, abs=0.01)


def test_gg_linewidth_slanted_abline():
    data = pd.DataFrame({"x": [0, 1], "y": [1, 1]})
    plot = (ggplot(data, aes("x", "y")) + geom_abline(intercept=0, slope=1, size=gg_linewidth(0.5)) + theme_void()
            + xlim(0, 2) + ylim(0, 2))
    image = _ink(_png(plot, 3, 3))
    # a 45 degree line crosses a column over 1.067 * sqrt(2) points
    assert _clusters(image[:, image.shape[1] // 2])[0] == pytest.approx(1.067 * np.sqrt(2), abs=0.01)


def test_gg_theme_linewidth():
    assert gg_theme_linewidth(0.5) == pytest.approx(1.0669, abs=1e-3)  # ggplot2 theme_gray's line at base_size 11
    assert gg_theme_linewidth(0.5) == pytest.approx(gg_linewidth(0.5) * np.sqrt(np.pi))


@pytest.mark.parametrize("base_size, major, minor", [(11, 1.067, 0.534), (15, 1.456, 0.728)])
def test_gg_theme_lines_grid_matches_ggplot2(base_size, major, minor):
    """ggplot2's theme_bw grid lines (R, black here to measure): base_size / 22 and half of it."""
    data = pd.DataFrame({"x": [0, 1, 2, 3], "y": [0, 1, 2, 3]})
    plot = (ggplot(data, aes("x", "y")) + theme_bw(base_size=base_size) + gg_theme_lines(base_size)
            + theme(panel_grid_major=element_line(color="black"), panel_grid_minor=element_line(color="black"),
                    axis_text=element_blank(), axis_title=element_blank(), axis_ticks=element_blank()))
    image = _ink(_png(plot, 3, 3))
    runs = _clusters(image[image.shape[0] // 2 + 7, :])
    assert runs[2] == pytest.approx(minor, abs=0.01)  # after the border and the first major line
    assert runs[3] == pytest.approx(major, abs=0.01)


@pytest.mark.parametrize("size", [(8, 4), (4, 8), (6.4, 4.8)])
def test_plot_margin_is_20_points_whatever_the_figure_size(size):
    """ggplot2's plot.margin = margin(20, 20, 20, 20): 20 pt (1/72.27 inch) on each side, also after a resize."""
    data = pd.DataFrame({"x": [0, 1], "y": [0, 1]})
    plot = (gg_ggplot_with_margin(20) + geom_rect(xmin=-9, xmax=9, ymin=-9, ymax=9, fill="black", inherit_aes=False,
                                                    data=data)
            + theme_void() + scale_x_continuous(expand=(0, 0)) + scale_y_continuous(expand=(0, 0)))
    image = _png(plot, *size)
    rows, cols = np.where(image < 128)
    height, width = image.shape
    expected = 20 / 72.27 * DPI
    for got in (cols.min(), width - 1 - cols.max(), rows.min(), height - 1 - rows.max()):
        assert got == pytest.approx(expected, abs=2)


def test_plot_margin_plot_is_a_ggplot_and_survives_addition():
    plot = gg_ggplot_with_margin(20) + theme_void()
    assert isinstance(plot, ggplot)
    assert type(plot).__name__ == "MarginPlot"


def test_gg_point_size_is_never_negative():
    # small size with a large stroke used to give a negative plotnine size
    from pwf._rcompat import gg_point_size
    assert gg_point_size(0.5, 2) == 0.0
    assert gg_point_size(0, 0.5) == 0.0
    assert gg_point_size(1, 1) > 0


def test_gg_theme_lines_grid_colour_is_grey92():
    from plotnine import theme_bw
    from pwf._rcompat import gg_theme_lines
    t = theme_bw() + gg_theme_lines(11)
    assert t.getp(("panel_grid_major", "color")) == "#EBEBEB"
    assert t.getp(("panel_grid_minor", "color")) == "#EBEBEB"
