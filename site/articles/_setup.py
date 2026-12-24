"""Set-up cell that every article runs first (the cell is hidden on the page): %run _setup.py

The article moves into a temporary folder, so a report that writes .xlsx, .pdf or .log files writes
there and not into the repository; the hidden last cell of the article calls remove_work_folder().
The files of data/ (R's datasets as R wrote them) are copied there, so the article reads them by name.
Every expression of a cell shows its value, as in rwf's articles (IPython shows only the last one),
and pandas prints wide tables, as rwf's articles set options(width = 200). The article imports what
it uses in a cell of its own, so a reader can run its code as it is shown.

Plot sizes: Quarto gives Jupyter only the article's fig-width and fig-height (7 x 6 inches, from
_metadata.yml) and ignores a cell's own. A hidden cell with figure_size(8, 3) before a cell sizes
that cell's plots, as knitr's fig.width and fig.height size a chunk's; the cell after it is back to
the article's size.
"""
import atexit
import os
import shutil
import tempfile

import matplotlib

matplotlib.use("module://matplotlib_inline.backend_inline")
import matplotlib.pyplot as plt
import pandas as pd
import plotnine

_work = tempfile.mkdtemp(prefix="pwf_article_")
# R's datasets that statsmodels' get_rdataset() does not give as R has them are in data/, as R wrote
# them: an article reads them by their name (pd.read_csv("CO2.csv")) from the working folder
if os.path.isdir("data"):
    for _file in os.listdir("data"):
        shutil.copy(os.path.join("data", _file), _work)
os.chdir(_work)


def remove_work_folder():
    """Removes the temporary folder (Quarto stops the kernel without running atexit)."""
    os.chdir(tempfile.gettempdir())
    shutil.rmtree(_work, ignore_errors=True)


atexit.register(shutil.rmtree, _work, ignore_errors=True)  # and when the kernel stops normally

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
# plotnine's plots as matplotlib's: PNG at the site's fig-dpi (Quarto gives plotnine half of it for a
# retina image, which the page shows at half the width of a matplotlib plot)
plotnine.options.figure_format = "png"
plotnine.options.dpi = plt.rcParams["figure.dpi"]
_size = tuple(plt.rcParams["figure.figsize"])  # the article's fig-width and fig-height
_next_size = []


def figure_size(width, height):
    """Sizes the plots of the next cell, in inches (a hidden cell of its own calls it)."""
    _next_size[:] = [(float(width), float(height))]


def size_cell_figures(info):
    """Before each cell: the size figure_size() asked for, or else the article's (Quarto gives
    matplotlib's rcParams and plotnine's options the article's size; this sets both)."""
    size = _next_size.pop() if _next_size and "figure_size(" not in info.raw_cell else _size
    plt.rcParams["figure.figsize"] = size
    plotnine.options.figure_size = size


try:
    get_ipython().ast_node_interactivity = "all"
    get_ipython().events.register("pre_run_cell", size_cell_figures)
except NameError:  # not run by IPython
    pass
