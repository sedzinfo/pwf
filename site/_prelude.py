"""Set-up cell that every example page runs first (the cell is hidden on the page).

pwf's docstring examples are written for a session where pwf's functions and datasets are already in
scope (rwf's examples use its df_* datasets the same way), so this module gives the example the same
start: numpy, pandas and matplotlib, rwf's datasets as df_<name>, and every public pwf function.
It also moves the example into a temporary folder, so a report that writes .xlsx, .pdf or .log
files cannot write into the repository, and draws the plotnine plots that an example creates but
does not print.
"""
import atexit
import importlib
import inspect
import os
import pkgutil
import sys
import tempfile
import warnings

import shutil
from pathlib import Path

_work = Path(tempfile.mkdtemp(prefix="pwf_example_"))
os.chdir(_work)


def remove_work_folder():
    """Removes the temporary folder; pwf_renderer.py calls it in a hidden last cell of the page
    (Quarto stops the kernel without running atexit)."""
    os.chdir(tempfile.gettempdir())
    shutil.rmtree(_work, ignore_errors=True)


atexit.register(shutil.rmtree, _work, ignore_errors=True)  # and when the kernel stops normally

import matplotlib
matplotlib.use("module://matplotlib_inline.backend_inline")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pwf
from pwf.datasets import DATASETS, EXTRA_DATASETS, load_dataset

# some docstrings import the modules by their bare name (from functions_generate_data import ...)
sys.path.insert(0, os.path.dirname(pwf.__file__))

# the names of the function's own module (math, np, helper functions): the namespace a doctest would give
# the example. PWF_MODULE is set by the setup cell of the page.
globals().update({k: v for k, v in vars(importlib.import_module(PWF_MODULE)).items() if not k.startswith("__")})
# examples that read a file of pwf's data folder by its name find it in the working folder
for _file in Path(pwf.__file__).parent.joinpath("data").glob("*"):
    if _file.is_file():
        shutil.copy(_file, _work)

# every expression of an example shows its value, as in a doctest and in rwf's examples (IPython
# shows only the last one of a cell)
try:
    get_ipython().ast_node_interactivity = "all"
except NameError:  # not run by IPython
    pass

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
plt.rcParams["figure.dpi"] = 100
warnings.filterwarnings("ignore", category=DeprecationWarning)

for _name in DATASETS + EXTRA_DATASETS:
    globals()["df_" + _name] = load_dataset(_name)
from pwf.datasets import load_dataset, list_datasets, data_path

for _module in pkgutil.iter_modules(pwf.__path__):
    if _module.name.startswith("_") or _module.name == "download_nltk_data":
        continue
    try:
        _imported = importlib.import_module("pwf." + _module.name)
    except Exception:  # an optional dependency that is not installed: that module's examples fail on their own
        continue
    for _function, _object in inspect.getmembers(_imported, inspect.isfunction):
        if _object.__module__ == _imported.__name__ and not _function.startswith("_"):
            globals().setdefault(_function, _object)
from pwf._sem import cfa, sem, simulate_data
from pwf import set_seed, get_rng

# draw the plotnine plots that an example creates but does not show. A hook on IPython's events would
# break Quarto's own protocol with the kernel, so pwf_renderer.py puts a hidden cell that calls
# show_undrawn_plots() after every example cell.
try:
    import plotnine
    from plotnine import ggplot
    from IPython.display import display

    # plotnine's plots as matplotlib's: PNG at the site's fig-dpi (Quarto gives plotnine half of it for a
    # retina image, which the page shows at half the width of a matplotlib plot)
    plotnine.options.figure_format = "png"
    plotnine.options.dpi = plt.rcParams["figure.dpi"]

    _drawn = set()  # ids of the plots that the example has drawn, one way or another

    def _note(method):
        def noted(self, *args, **kwargs):
            _drawn.add(id(self))
            return method(self, *args, **kwargs)
        return noted

    for _method in ("draw", "show", "_repr_mimebundle_", "__repr__"):  # last expression, print(), p.show()
        setattr(ggplot, _method, _note(getattr(ggplot, _method)))

    def _plots_in(value, depth=0):
        if isinstance(value, ggplot):
            yield value
        elif depth < 2 and isinstance(value, (list, tuple)):
            for item in value:
                yield from _plots_in(item, depth + 1)
        elif depth < 2 and isinstance(value, dict):
            for item in value.values():
                yield from _plots_in(item, depth + 1)

    def show_undrawn_plots():
        shown = set()
        for key, value in list(globals().items()):
            if key.startswith("_"):
                continue
            for plot in _plots_in(value):
                if id(plot) not in _drawn and id(plot) not in shown:
                    shown.add(id(plot))
                    display(plot)
except ImportError:  # without plotnine there is nothing to draw
    def show_undrawn_plots():
        pass


def _format_warning(message, category, filename, lineno, line=None):
    """A warning as its type and text: Python adds the file, a folder of the computer that builds the site."""
    return f"{category.__name__}: {message}\n"


warnings.formatwarning = _format_warning  # at the end, because importing plotnine sets its own
