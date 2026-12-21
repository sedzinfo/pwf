# -*- coding: utf-8 -*-
"""
pwf: Python working functions, a port of the R package rwf.

Statistics, psychometrics and machine-learning reports with rwf's function
names, arguments and outputs, verified against rwf and the R packages it
uses. Import the modules directly, e.g. ``from pwf.glm_correlation import
report_correlation``; ``pwf.datasets.load_dataset`` gives rwf's datasets.
``pwf.set_seed(s)`` seeds pwf's random numbers as ``set.seed(s)`` does in R.

Author: Dimitrios Zacharatos. License: GPL-3.0-or-later.
"""
__version__ = "0.2.0"

# R's set.seed and .Random.seed: the generator that pwf's random functions draw from
from pwf._r_random import get_rng, set_seed  # noqa: E402,F401
