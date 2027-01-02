# pwf

# Please do not use this package it it is still in development and results may be wrong

## What it does

Python working functions: statistics, psychometrics and machine-learning reports. pwf is a port of
the R package [rwf](https://github.com/sedzinfo/rwf), which is the original: functions, arguments and
output columns keep rwf's names, and the test suite checks pwf's results against rwf's (and against the
R packages rwf uses: lavaan, psych, car, MASS, nlme, mixlm, irr, pROC, thurstonianIRT). No R
installation is needed to use pwf.

## Installation

### 1. Install Python

Download Python 3.11 or newer from [python.org](https://www.python.org/downloads/), for Windows, macOS or Linux, and run the installer. On Windows, tick **Add python.exe to PATH** on its first screen.

### 2. Install Positron or RStudio

An editor makes Python easier to use. It is optional, and both are free, from Posit:

- [Positron](https://positron.posit.co/download.html), which runs Python and R
- [RStudio Desktop](https://posit.co/download/rstudio-desktop/), which runs Python through the [reticulate](https://rstudio.github.io/reticulate/) package

### 3. Install pwf

pwf is a Python package, so it is not on R-universe, and it is not on PyPI yet. Install it with pip, in a terminal (in Positron: **Terminal > New Terminal**). A virtual environment keeps pwf and the packages it needs apart from the rest of your Python. On macOS and Linux, write `python3` instead of `python` in the first command:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS and Linux
```

#### From GitHub

```bash
pip install "pwf @ git+https://github.com/sedzinfo/pwf.git"         # core
pip install "pwf[full] @ git+https://github.com/sedzinfo/pwf.git"   # plus text analysis, xgboost and path diagrams
```

This needs [Git](https://git-scm.com/downloads). Without Git, install the zip of the `main` branch:

```bash
pip install https://github.com/sedzinfo/pwf/archive/refs/heads/main.zip
```

#### From a clone of the repository

This repository keeps no files in [Git LFS](https://git-lfs.com), so a plain clone has everything:

```bash
git clone https://github.com/sedzinfo/pwf.git
cd pwf
pip install -e .            # core: numpy, pandas, scipy, statsmodels, plotnine, ...
pip install -e ".[full]"    # plus text analysis (nltk, spylls), xgboost and path diagrams (networkx, pydot)
pip install -e ".[dev]"     # plus pytest and pdoc
```

With `-e`, changes to the clone take effect without installing again.

#### R, for the IRT models

pwf needs no R, except `glm_irt` (mirt's IRT models), which runs R's mirt package through rpy2: [install R](https://cran.r-project.org/), run `install.packages("mirt")` in R, and `pip install rpy2`.

## Usage

```python
from pwf.datasets import load_dataset
from pwf.glm_correlation import report_correlation
from pwf.glm_sem import cfa

df_insurance = load_dataset("insurance")
report_correlation(df_insurance[["age", "bmi", "charges"]], scatterplot=False)["r_lower"]
```

Every module also runs as a script with worked examples, e.g. `python -m pwf.glm_logistic_regression`.

## Modules

### Explore

| Module | Contents |
| --- | --- |
| `explore_assumptions` | Outlier plots (`plot_outlier`), normality tests (`report_normality_tests`), Q-Q plots |
| `explore_descriptives` | `compute_descriptives`, `compute_aggregate`, frequency and response tables, cross tables, mosaic plots |
| `explore_time_series` | `plot_ts`, `plot_acf`, `ts_smoothing`, `compute_moving_average` |

### GLM and psychometrics

| Module | Contents |
| --- | --- |
| `glm_means` | t and Wilcoxon tests (`report_ttests`, `report_wtests`), Cohen's d, Wilcoxon r |
| `glm_one_way_anova` | Port of GLM_ANOVA.R: Kruskal-Wallis, Friedman, one-way tests, post hoc tests, `report_oneway`, `report_factorial_anova`, `report_manova`, `compute_aov_es` |
| `glm_anova_plot` | `plot_oneway`, `plot_interaction`, `plot_oneway_diagnostics` |
| `glm_correlation` | `report_correlation` (psych::corr.test), `tetrachoric`, `polychoric`, `polyserial`, `biserial`, `report_choric_serial`, power curves |
| `glm_linear_regression` | `report_regression` (R's lm view of a statsmodels fit), `plot_scatterplot` |
| `glm_logistic_regression` | `report_logistic` (R's glm.fit replica), `plot_logistic_model`, `output_compare_model_logistic` |
| `glm_lda` | `lda` (MASS::lda) and `report_lda` |
| `glm_hlr` | `report_hlr`: multilevel model comparisons (nlme) |
| `glm_efa` | Exploratory factor analysis: `fa` (psych::fa), `report_efa`, scree plots |
| `glm_sem` | CFA and SEM (`cfa`, `sem`, `report_cfa`, path diagrams, `simulate_cfa_fit`) |
| `glm_validity` | `compute_efa_cfa` |
| `glm_reliability` | `report_alpha`, variance components (`random_anova`, `extract_components`), MTMM plots |
| `glm_irt_t` | Thurstonian IRT: comparison matrices, recoding, ICCs, MAP scoring, `fit_tirt`, `extract_tirt_params`, `check_heywood` |
| `glm_irt_u` | Unidimensional IRT: theta, ability, item information |
| `glm_irt` | mirt models (still calls R through rpy2: `pip install rpy2` and R with mirt) |

### Machine learning

| Module | Contents |
| --- | --- |
| `ml_nlp` | Text cleaning, stopwords, part-of-speech tagging, text similarity, spelling statistics |
| `ml_xgboost` | `report_xgboost`, `plot_trees_xgboost` |
| `functions_train_test` | ROC curves, confusion matrices, cut-point search, k-fold and train/test/validation splits, scaling and dummy coding |

### Utilities

| Module | Contents |
| --- | --- |
| `datasets` | `load_dataset("insurance")`: rwf's datasets (`df_insurance`, ...) and example data; `describe_dataset("insurance")`: their help pages |
| `functions` | Data frame and vector helpers (`round_dataframe`, `change_data_type`, `remove_nc`, `dotnames`, ...) |
| `functions_cdf` | Data frame checks (`cdf`, `cdff`) |
| `functions_environment` | `get_fwd`, `combine_files`, `write_txt`, ... |
| `functions_excel` | Formatted Excel output (`report_dataframe`, `excel_critical_value`, `excel_matrix`, `excel_confusion_matrix`) |
| `functions_generate_data` | Synthetic data, correlation matrices, missing values |
| `functions_keys`, `functions_recode`, `functions_matrix`, `functions_mathematical`, `functions_statistical`, `functions_strings`, `functions_unix_time`, `functions_plot` | The matching rwf helper files |

### Engines (private modules)

| Module | Contents |
| --- | --- |
| `_sem` | lavaan-compatible CFA/SEM: ML with listwise deletion or FIML, labels with equality constraints and defined parameters (`:=`), standard errors, standardized solutions, fit measures, modification indices, factor scores |
| `_ordinal` | lavaan-compatible models of ordered indicators: thresholds, polychoric correlations and their asymptotic covariance, WLSMV and ULSMV with labels and linear constraints, robust standard errors and fit measures |
| `_efa` | psych::fa (minres and ml, oblimin rotation, factor statistics) |
| `_rcompat` | R behavior the ports depend on (column positions, `as.character`, `make.names`, `p.adjust`, `abbreviate`, `mixedsort`, ...) |

### Python-only extras

`functions_generic` (older generators), `functions_timestamp`, `helper` (statsmodels' moment conversions),
`plot_corrplot` (heat map of a data frame's correlations; see `glm_correlation.plot_corrplot` for rwf's),
`download_nltk_data`. `functions_train_test_full` is a deprecated alias of `functions_train_test`.

## Layout

```
src/pwf/          the package (one module per rwf R file) and src/pwf/data (the datasets)
tests/            pytest suite; tests/reference holds rwf's outputs as CSV
tests/reference/make_reference.R   regenerates them (needs R with rwf, lavaan, psych, thurstonianIRT, ...)
```

## Tests

```bash
pip install -e ".[dev]"
pytest
make reference RSCRIPT="C:/Program Files/R/R-4.6.2/bin/Rscript.exe"   # regenerate the R references
```

GitHub runs the tests on every push to main and on pull requests ([.github/workflows/main.yml](.github/workflows/main.yml)):
on Ubuntu with Python 3.11, 3.12 and 3.13 and on Windows with 3.13, against pwf installed as a package (not in
editable mode). It also builds the source archive and the wheel and checks them as PyPI would. The R references
are committed, so the runners need no R; for the spelling test the workflow downloads the en_US dictionary of R's
hunspell package from CRAN.

## Documentation

The docstrings (description, Parameters, Returns, Examples) are the reference documentation. To read them in the
browser while you edit them, run `make docs-serve` (or `python -m pdoc pwf`): [pdoc](https://pdoc.dev) shows them
without writing any files.

The help pages, one per function with its examples run, and the articles, rwf's articles with pwf's code, are at <https://sedzinfo.github.io/pwf/> (built with `make site`; see [site/README.md](site/README.md)).

## Acknowledgments

pwf ships rwf's example data sets, which come from the people and groups below.
`describe_dataset()` gives the source and license of each.

- `admission`: the UCLA Statistical Consulting Group, which made up these data for its
  [example of logistic regression](https://stats.oarc.ucla.edu/r/dae/logit-regression/).
- `automotive_data`: Jeffrey Schlimmer, for the [Automobile](https://doi.org/10.24432/C5B01C)
  data of the UCI Machine Learning Repository (CC BY 4.0).
- `blood_pressure`: StataCorp, for `bpwide.dta`, fictional data of the Stata manuals.
- `co2`: Potvin, Lechowicz and Tardif (1990), through R's `datasets::CO2`.
- `crop_yield` and `responses_state`: Corey Bryant, who made them up. Nine of the data sets
  were downloaded from his [Data-sets](https://github.com/Corey-Bryant/Data-sets) repository.
- `difficile`: Andy Field, Jeremy Miles and Zoë Field, for the Viagra example of
  *Discovering Statistics Using R* (2012), also in Andy Field's
  [discovr](https://github.com/profandyfield/discovr) package (GPL-3).
- `insurance`: Brett Lantz, for the simulated data of *Machine Learning with R* (2013).
- `ocean` and `sexual_comp`: the
  [Open-Source Psychometrics Project](https://openpsychometrics.org/_rawdata/), and for the
  items of `ocean`, the [International Personality Item Pool](https://ipip.ori.org/).
- `personality`: Ken Butler, for the data of his book
  [Problems and Solutions in Applied Statistics](https://nxskok.github.io/pasias/), and
  Oliver P. John, for the Big Five Inventory.
- `responses`: Miroslav Sabo, for the
  [Young People Survey](https://www.kaggle.com/datasets/miroslavsabo/young-people-survey) (CC0).
- `titanic`: Thomas E. Cason, for titanic3. Data obtained from http://hbiostat.org/data
  courtesy of the Vanderbilt University Department of Biostatistics.
- `infert` and `iris`: R's datasets package; `tirt_triplets`: the R package thurstonianIRT
  (GPL-3 or later).

## License

GPL-3.0-or-later, as rwf (pwf translates GPL R code from lavaan, psych, GPArotation, mixlm and nortest).

---

![Stars](https://img.shields.io/github/stars/sedzinfo/pwf)
![Watchers](https://img.shields.io/github/watchers/sedzinfo/pwf)
![Repo Size](https://img.shields.io/github/repo-size/sedzinfo/pwf)
![Open Issues](https://img.shields.io/github/issues/sedzinfo/pwf)
![Forks](https://img.shields.io/github/forks/sedzinfo/pwf)
![Last Commit](https://img.shields.io/github/last-commit/sedzinfo/pwf)
![Contributors](https://img.shields.io/github/contributors/sedzinfo/pwf)
![License](https://img.shields.io/github/license/sedzinfo/pwf)
![Workflow Status](https://img.shields.io/github/actions/workflow/status/sedzinfo/pwf/main.yml)
