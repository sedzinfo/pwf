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


# ggplot2 4.0.5 (R): geom_point(shape = 19 / 16) under theme_void(base_size), default size or 5;
# ggplot_build gives size 1.5 * base_size / 11 and stroke base_size / 22; width in pixels at 600 dpi
R_POINT_WIDTH_BASE = {
    (10, None, True): 36, (10, None, False): 30, (10, 5, True): 100, (10, 5, False): 95,
    (15, None, True): 54, (15, None, False): 46, (15, 5, True): 106, (15, 5, False): 98,
    (20, None, True): 70, (20, None, False): 60, (20, 5, True): 112, (20, 5, False): 100}


@pytest.mark.parametrize("base_size, size, border", sorted(R_POINT_WIDTH_BASE, key=str))
def test_gg_point_follows_base_size(base_size, size, border):
    from pwf._rcompat import gg_point
    data = pd.DataFrame({"x": [1], "y": [1]})
    plot = (ggplot(data, aes("x", "y")) + geom_point(shape="o", fill="black", color="black",
                                                     **gg_point(base_size, size, border))
            + theme_void() + xlim(0, 2) + ylim(0, 2))
    ys, xs = np.where(_png(plot, 2, 2) < 250)
    assert abs(xs.max() - xs.min() + 1 - R_POINT_WIDTH_BASE[(base_size, size, border)]) <= 1


@pytest.mark.parametrize("base_size, expected", [(10, 0.970), (20, 1.940)])
def test_default_linewidth_follows_base_size(base_size, expected):
    """ggplot2 4's default geom_line under theme_void(base_size): base_size / 22 (R, ink in pt)."""
    data = pd.DataFrame({"x": [0, 1, 2], "y": [1, 1, 1]})
    plot = (ggplot(data, aes("x", "y")) + geom_line(size=gg_linewidth(base_size / 22))
            + theme_void() + ylim(0, 2))
    image = _ink(_png(plot, 3, 3))
    assert _clusters(image[:, image.shape[1] // 2])[0] == pytest.approx(expected, abs=0.01)


def test_theme_bw_has_ggplot2_lines():
    """_rcompat.theme_bw carries gg_theme_lines: ggplot2's grid of base_size / 22."""
    from pwf._rcompat import theme_bw as r_theme_bw
    data = pd.DataFrame({"x": [0, 1, 2, 3], "y": [0, 1, 2, 3]})
    plot = (ggplot(data, aes("x", "y")) + r_theme_bw(base_size=15)
            + theme(panel_grid_major=element_line(color="black"),
                    panel_grid_minor=element_line(color="black"), axis_text=element_blank(),
                    axis_title=element_blank(), axis_ticks=element_blank()))
    image = _ink(_png(plot, 3, 3))
    runs = _clusters(image[image.shape[0] // 2 + 7, :])
    assert runs[2] == pytest.approx(0.728, abs=0.01)
    assert runs[3] == pytest.approx(1.456, abs=0.01)
    assert r_theme_bw().getp(("panel_grid_major", "color")) == "#EBEBEB"


def _r_theme_bw_bare(base_size):
    from pwf._rcompat import theme_bw as r_theme_bw
    return r_theme_bw(base_size=base_size) + theme(
        panel_grid=element_blank(), axis_text=element_blank(), axis_title=element_blank(),
        axis_ticks=element_blank())


def test_theme_bw_draws_no_axis_lines():
    """ggplot2's theme_bw has no axis lines; plotnine dropped its blank axis_line_x/y with line."""
    from plotnine import geom_blank
    data = pd.DataFrame({"x": [0, 1], "y": [0, 1]})
    plot = (ggplot(data, aes("x", "y")) + geom_blank() + _r_theme_bw_bare(22)
            + theme(panel_border=element_blank()))
    assert _ink(_png(plot, 3, 3)).sum() == 0
    # an axis line asked for after the theme (plot_mtmm's axis.line = element_line()) is still drawn
    assert _ink(_png(plot + theme(axis_line=element_line()), 3, 3)).sum() > 0


def test_theme_bw_strip_border_matches_ggplot2():
    """ggplot2 clips the strip border as the panel border (R: 1.067 of 2.134 pt at base_size 22)."""
    from plotnine import element_rect, element_text, facet_wrap, geom_blank
    data = pd.DataFrame({"x": [0, 1], "y": [0, 1], "f": "a"})
    plot = (ggplot(data, aes("x", "y")) + geom_blank() + facet_wrap("~f") + _r_theme_bw_bare(22)
            + theme(strip_background=element_rect(fill="white", color="black"),
                    strip_text=element_text(color="white"), panel_border=element_blank()))
    image = _ink(_png(plot, 3, 3))
    rows = np.where((image > 0.02).sum(axis=1) > 0.5 * image.shape[1])[0]
    runs = _clusters(image[(rows.min() + rows.max()) // 2, :])
    assert runs == pytest.approx([1.067, 1.067], abs=0.01)


def test_theme_bw_colours_are_ggplot2s():
    """ggplot2 4's theme_bw (R's calc_element): panel and strip borders #333333, strip #D9D9D9."""
    from pwf._rcompat import theme_bw as r_theme_bw
    t = r_theme_bw(10)
    assert t.getp(("panel_border", "edgecolor")) == "#333333"
    assert t.getp(("strip_background", "edgecolor")) == "#333333"
    assert t.getp(("strip_background", "facecolor")) == "#D9D9D9"


def _layer_sizes(plot):
    return [(type(layer.geom).__name__, layer.geom.aes_params.get("size"),
             layer.geom.aes_params.get("stroke")) for layer in plot.layers]


def test_call_sites_take_rwf_sizes():
    """
    Each layer's size against R's ggplot_build of the same rwf plot (ggplot2 4.0.5): rwf's sizes in
    ggplot2's units, converted with gg_point_size / gg_linewidth.
    """
    from pwf._rcompat import gg_point_size as point
    from pwf.explore_time_series import plot_ts
    from pwf.glm_efa import plot_scree
    from pwf.glm_irt_t import compute_icc_thurstonian, plot_icc_thurstonian
    from pwf.glm_logistic_regression import plot_logistic_model
    # plot_ts, base_size 10: line 0.4545, point size 1 stroke 0.4545, smooth 0.9091
    ts = _layer_sizes(plot_ts(np.arange(20.0)))
    assert ts[0][1] == pytest.approx(gg_linewidth(0.4545), abs=1e-3)
    assert ts[1][1:] == pytest.approx((point(1, 0.4545), 0.4545), abs=1e-3)
    assert ts[2][1] == pytest.approx(gg_linewidth(0.9091), abs=1e-3)
    # plot_scree, base_size 15: lines 0.6818, point size 3.75 (base_size / 4), stroke 0.6818
    data = pd.DataFrame(np.random.default_rng(1).normal(size=(50, 4)), columns=list("abcd"))
    scree = _layer_sizes(plot_scree(data))
    assert [s for _, s, _ in scree[:3]] == pytest.approx([gg_linewidth(0.6818)] * 3, abs=1e-3)
    assert scree[3][1:] == pytest.approx((point(3.75, 0.6818), 0.6818), abs=1e-3)
    # plot_icc_thurstonian, theme_bw() (base_size 11): point 1.5 stroke 0.5, line 0.5
    icc = compute_icc_thurstonian(eta=range(-6, 7), gamma=[.5], lambda_=[1], psi=[1])["icc"]
    layers = _layer_sizes(plot_icc_thurstonian(icc))
    assert layers[0][1:] == pytest.approx((point(1.5, 0.5), 0.5), abs=1e-3)
    assert layers[1][1] == pytest.approx(gg_linewidth(0.5), abs=1e-3)
    # plot_logistic_model, base_size 10: smooth 0.9091, geom_count size 1..6 stroke 0.4545
    df = pd.DataFrame({"outcome": [1] * 10 + [0] * 10, "pc1": np.arange(20.0)})
    plot = plot_logistic_model(df)
    assert _layer_sizes(plot)[0][1] == pytest.approx(gg_linewidth(0.9091), abs=1e-3)
    assert _layer_sizes(plot)[1][2] == pytest.approx(0.4545, abs=1e-3)
    scale = [s for s in plot.scales if "size" in s.aesthetics][0]
    expected = [point(1, 0.4545), point(6, 0.4545)]
    assert scale.palette(np.array([0.0, 1.0])) == pytest.approx(expected, abs=1e-3)


# rwf::plot_cfa_gg(cfa("F =~ E1 + E2 + E3\nG =~ N1 + N2 + N3", df_ocean[1:500, ])), ggsave with
# ragg at 150 dpi: white space to the ink (left, right, top, bottom) in pixels
R_CFA_WHITESPACE = {("tree", 10, 4): (524, 524, 41, 62), ("tree", 14, 4): (824, 824, 41, 62),
                    ("tree", 7, 5): (228, 228, 41, 69), ("circle", 10, 4): (517, 517, 41, 62),
                    ("circle", 7, 5): (219, 219, 41, 69)}


@pytest.fixture(scope="module")
def cfa_fit():
    from pwf.datasets import load_dataset
    from pwf.glm_sem import cfa
    return cfa("F =~ E1 + E2 + E3\nG =~ N1 + N2 + N3", load_dataset("ocean").iloc[:500])


@pytest.mark.parametrize("layout, width, height", sorted(R_CFA_WHITESPACE))
def test_plot_cfa_gg_whitespace_matches_rwf(cfa_fit, layout, width, height):
    """
    plotnine multiplied the title's margin(b = 8) by width / height, so the panel was shorter
    and, with coord_fixed, the sides wider than R's, more so on wide figures (6 pt at 10 x 4 inch).
    """
    from pwf.glm_sem import plot_cfa_gg
    buffer = io.BytesIO()
    plot_cfa_gg(cfa_fit, layout=layout).save(buffer, format="png", width=width, height=height,
                                             dpi=150, verbose=False)
    buffer.seek(0)
    image = np.array(Image.open(buffer).convert("L"))
    rows, cols = np.where(image < 250)
    got = (cols.min(), image.shape[1] - 1 - cols.max(), rows.min(), image.shape[0] - 1 - rows.max())
    assert np.abs(np.array(got) - R_CFA_WHITESPACE[(layout, width, height)]).max() <= 1
