import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from plotnine import aes, geom_point, ggplot  # noqa: E402

from pwf.functions_plot import plot_multiplot, report_pdf  # noqa: E402


@pytest.fixture(scope="module")
def plots():
    data = pd.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9]})
    return [ggplot(data, aes("x", "y")) + geom_point() for _ in range(5)]


def _bounds(page):
    return [np.round(ax.get_position().bounds, 6).tolist() for ax in page.axes]


def test_plot_multiplot_pages_follow_rwf(plots):
    """rwf: ceiling(nplots / max(layout)) pages, a single plot returned as it is."""
    assert plot_multiplot(plots[0]) is plots[0]
    assert [len(page.axes) for page in plot_multiplot(*plots, cols=2)] == [5]
    assert [len(page.axes) for page in plot_multiplot(plotlist=plots, layout=[[1, 2]])] == [2, 2, 1]


def test_plot_multiplot_layout_cells_follow_rwf(plots):
    """A plot whose index fills several cells spans them (R's viewport over the range of rows and columns);
    cells with 0 or NaN stay empty; the grid fills the page, as grid.layout."""
    page = plot_multiplot(plotlist=plots[:3], layout=[[1, 1], [2, 3]])[0]
    assert _bounds(page) == [[0.0, 0.5, 1.0, 0.5], [0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 0.5, 0.5]]
    page = plot_multiplot(plotlist=plots[:2], layout=[[1, np.nan], [0, 2]])[0]
    assert _bounds(page) == [[0.0, 0.5, 0.5, 0.5], [0.5, 0.0, 0.5, 0.5]]


def test_plot_multiplot_takes_seaborn_grids(plots):
    """plot_scatterplot's JointGrids (simulate_cfa_fit's plots) go into a page as the other plots
    do, as in rwf's example plot_multiplot(plotlist = result[[2]][1:2], cols = 2); the grids keep
    their size."""
    import matplotlib.pyplot as plt

    from pwf.glm_linear_regression import plot_scatterplot
    data = pd.DataFrame({"observations": [50, 150, 250, 350], "cfi": [0.9, 0.95, 0.97, 0.99],
                         "rmsea": [0.08, 0.05, 0.04, 0.02]})
    combinations = pd.DataFrame({"x": ["observations", "observations"], "y": ["cfi", "rmsea"]})
    grids = list(plot_scatterplot(df=data, combinations=combinations).values())
    assert all(type(grid).__name__ == "JointGrid" for grid in grids)
    sizes = [grid.figure.get_size_inches().tolist() for grid in grids]
    pages = plot_multiplot(plotlist=grids, cols=2)
    assert len(pages) == 1 and _bounds(pages[0]) == [[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 0.5, 1.0]]
    assert all(np.ptp(ax.images[0].get_array()) > 0 for ax in pages[0].axes)  # the grids were drawn
    assert [grid.figure.get_size_inches().tolist() for grid in grids] == sizes
    pages = plot_multiplot(grids[0], plots[0], cols=2)  # with a plotnine plot on the same page
    assert len(pages[0].axes) == 2
    plt.close("all")


def test_report_pdf_shows_the_plots(plots, shown, tmp_path):
    """print_plot=True shows every plot in its order, as rwf print()s them, and in its own size: w and h are
    the size of the PDF's pages."""
    import re

    import matplotlib.pyplot as plt
    figure = plt.figure(figsize=(4, 3))
    assert report_pdf(plots[0], figure, plotlist=plots[1:2], file=str(tmp_path / "plots"), title="all", w=8,
                      h=5) is None
    assert shown == [plots[0], "figures", plots[1]]
    assert figure.get_size_inches().tolist() == [4, 3] and plt.fignum_exists(figure.number)
    pages = (tmp_path / "plots_all.pdf").read_bytes()
    assert re.findall(rb"/MediaBox \[ 0 0 (\d+) (\d+) \]", pages) == [(b"576", b"360")] * 3
    report_pdf(plots[0], figure, file=str(tmp_path / "plots"), print_plot=False)
    assert len(shown) == 3 and not plt.fignum_exists(figure.number)


def test_plots_are_drawn_from_copies(plots, tmp_path):
    """plotnine's draw() leaves its figure in the plot, and the next drawing goes on top of it (a composition
    stops with a KeyError): the PDF and plot_multiplot's pages leave the plots as they were."""
    import matplotlib.pyplot as plt

    composition = plots[0] | plots[1]
    for _ in range(2):
        report_pdf(plots[0], composition, file=str(tmp_path / "plots"))
        page = plot_multiplot(plots[0], composition)[0]
        assert all(np.ptp(ax.images[0].get_array()) > 0 for ax in page.axes)
        plt.close(page)
    assert "figure" not in vars(plots[0]) and "figure" not in vars(composition)


def test_report_pdf_shows_nothing_without_windows(plots, shown, monkeypatch):
    """Agg and matplotlib's other backends for files have no windows; TkAgg and QtAgg do."""
    import matplotlib.pyplot as plt
    for backend, number in [("agg", 0), ("Cairo", 0), ("pdf", 0), ("QtAgg", 1), ("MacOSX", 2)]:
        monkeypatch.setattr(plt, "get_backend", lambda: backend)
        report_pdf(plots[0])
        assert len(shown) == number, backend


def test_report_pdf_shows_figures_in_a_notebook(plots, shown, monkeypatch):
    """A notebook shows a figure or a seaborn grid at its place among the plots and not again at the end of
    the cell, where matplotlib's inline backend shows the figures that are still open."""
    display = pytest.importorskip("IPython.display")
    import matplotlib.pyplot as plt

    from pwf.glm_linear_regression import plot_scatterplot
    monkeypatch.setattr(plt, "get_backend", lambda: "module://matplotlib_inline.backend_inline")
    monkeypatch.setattr(display, "display", shown.append)
    figure = plt.figure()
    data = pd.DataFrame({"x": [1, 2, 4, 3], "y": [1, 4, 9, 16]})
    grid = plot_scatterplot(df=data, combinations=pd.DataFrame({"x": ["x"], "y": ["y"]})).popitem()[1]
    report_pdf(figure, plots[0], grid)
    assert shown == [figure, plots[0], grid.figure]
    assert not plt.fignum_exists(figure.number) and not plt.fignum_exists(grid.figure.number)


def test_plot_duplicate_y_axis_copies_p2s_axis():
    """rwf pastes p2's left y axis (ticks, labels, title) to the right of p1's panel, in a column of its own
    before the legend: the copy keeps the heights p2's ticks have in p2's panel."""
    import io

    import matplotlib.pyplot as plt

    from pwf.functions_plot import plot_duplicate_y_axis
    data = pd.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9], "z": [100, 300, 500], "g": ["a", "b", "a"]})
    p1 = ggplot(data, aes("x", "y")) + geom_point()
    figure = plot_duplicate_y_axis(p1, p1)
    panel = figure.axes[0]
    mirror = panel.child_axes[0]
    labels = [t.get_text() for t in panel.get_yticklabels()]
    assert all(labels) and [t.get_text() for t in mirror.get_yticklabels()] == labels
    assert mirror.get_ylabel() == "y"
    np.testing.assert_allclose(mirror.get_yticks(), panel.get_yticks())
    assert "figure" not in vars(p1)  # drawn as a copy: p1 is left as it was
    p2 = ggplot(data, aes("x", "z")) + geom_point()
    figure = plot_duplicate_y_axis(p1, p2)
    panel, mirror = figure.axes[0], figure.axes[0].child_axes
    assert len(mirror) == 1 and mirror[0].get_ylabel() == "z"
    figure.savefig(io.BytesIO(), format="png")  # plotnine's figures have the base canvas: laid out when saved
    source = p2.draw().axes[0]
    low, high = source.get_ylim()
    np.testing.assert_allclose(mirror[0].get_ylim(), (low, high))  # p2's range over p1's panel height
    np.testing.assert_allclose(mirror[0].get_yticks(), [t for t in source.get_yticks() if low <= t <= high])
    # with a legend on the right, the axis comes between the panel and the legend
    with_legend = ggplot(data, aes("x", "y", colour="g")) + geom_point()
    figure = plot_duplicate_y_axis(with_legend)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    legends = [artist for artist in figure.artists if type(artist).__name__.endswith("AnchoredOffsetbox")]
    assert legends  # plotnine's legend box
    axis_right = figure.axes[0].child_axes[0].get_tightbbox(renderer).x1
    assert all(axis_right <= legend.get_window_extent(renderer).x0 for legend in legends)
    fig, ax = plt.subplots()  # the earlier pwf form: an Axes
    assert plot_duplicate_y_axis(ax) is ax and len(ax.child_axes) == 1
