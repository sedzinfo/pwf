"""Set-up cell that every example page runs first (the cell is hidden on the page).

pwf's docstring examples are written for a session where pwf's functions and datasets are already in
scope (rwf's examples use its df_* datasets the same way), so this module gives the example the same
start: numpy, pandas and matplotlib, rwf's datasets as df_<name>, and every public pwf function.
It also moves the example into a temporary folder, so a report that writes .xlsx, .pdf or .log
files cannot write into the repository, and draws the plotnine plots that an example creates but
does not print.
"""
import importlib
import inspect
import os
import pkgutil
import sys
import tempfile
import warnings

os.chdir(tempfile.mkdtemp(prefix="pwf_example_"))

import matplotlib
matplotlib.use("module://matplotlib_inline.backend_inline")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pwf
from pwf.datasets import DATASETS, EXTRA_DATASETS, load_dataset

# some docstrings import the modules by their bare name (from functions_generate_data import ...)
sys.path.insert(0, os.path.dirname(pwf.__file__))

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
    from plotnine import ggplot
    from IPython.display import display

    _drawn = set()
    _draw = ggplot.draw

    def _draw_and_note(self, *args, **kwargs):
        _drawn.add(id(self))
        return _draw(self, *args, **kwargs)

    ggplot.draw = _draw_and_note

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
