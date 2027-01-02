# -*- coding: utf-8 -*-
"""
Python port of R rwf::FUNCTIONS_TRAIN_TEST.R: ROC, confusion-matrix and
separability plots, confusion matrices with row/column proportions, the
cut-point search for probabilistic predictions, k-fold and
train/test/validation splits, and min-max scaling with dummy coding.

Matches rwf (tests/test_functions_train_test.py):
  - confusion() takes the R labels of both vectors (a categorical counts
    by its labels), orders them as sort_labels() (functions.py) and labels
    rows "predicted" and columns "observed".
  - confusion_matrix_percent() returns rwf's text table: counts, the
    "sum" row/column and the "p" row (recall) / column (precision), every
    value rounded to 2 decimals and formatted with 2 decimals, as R's
    format(round(x, 2), nsmall = 2).
  - result_confusion_performance() steps the cut point as R's
    seq(min, max, by = step); Mean_proportion averages the column and row
    proportions (not Overall); cut holds every best cut point.
  - plot_roc() returns the two pROC curves (control level first) with
    the direction of predicted (the probability of the last class), not
    pROC's automatic one, and the complete rows, the AUC and DeLong's 95%
    confidence interval in the caption.
  - compute_proportion_accurate() kappas are irr::kappa2's (unweighted, equal,
    squared weights).
  - recode_scale_dummy() dummy codes as psych::dummy.code (columns ordered
    by frequency) with rwf's column names.
  - k_fold() and k_sample() build their xgboost matrices as R's
    data.matrix() (_rcompat.r_data_matrix): text by the levels R sorts
    (a < A < b < B), factors by their levels, logicals as 0 and 1, the
    columns named by the predictors (one predictor has no name). With a
    single text or factor predictor they fail as rwf's (its
    train[, predictors] is then a vector, which data.matrix() turns into a
    character matrix that xgb.DMatrix refuses, or for one row reads as the
    name of a file).

Differences from rwf: plotnine cannot put an x axis on top, so the
confusion plots keep it below; k_fold/k_sample take the model formula as
a string ("y ~ x1 + x2") (their draws are R's: pwf.set_seed(s) first gives
the folds of set.seed(s) in R, and leaves the generator in R's state);
recode_scale_dummy does not reproduce rwf's error when several categorical
columns have the same number of levels; plot_roc does not repeat pROC's
warning that the confidence interval of an AUC of 1 is always 1-1.
functions_train_test_full is a deprecated alias of this module.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import re

import numpy as np
import pandas as pd
from scipy.stats import norm
from plotnine import (
    ggplot, aes, geom_line, geom_abline, geom_tile, geom_text, geom_density, geom_vline,
    labs, theme, element_text, element_blank,
    scale_fill_identity, scale_color_identity, scale_x_continuous, scale_y_continuous,
    scale_x_reverse, scale_linetype_manual, coord_fixed, theme_minimal,
)

try:
    from . import _ldouble as _ld  # R's long double on every platform
    from ._r_random import get_rng
except ImportError:
    import _ldouble as _ld
    from _r_random import get_rng
try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import gg_linewidth, theme_bw
except ImportError:
    from _rcompat import gg_linewidth, theme_bw
try:
    from ._rcompat import (gg_text_size, r_collate_key, r_color_ramp as _r_color_ramp,
                           r_colour_ramp, r_data_matrix, r_density,
                           r_label as _r_label, r_levels, r_make_names, r_make_unique,
                           r_mixedsort_key, r_number, r_rescale, r_round)
except ImportError:
    from _rcompat import (gg_text_size, r_collate_key, r_color_ramp as _r_color_ramp,
                          r_colour_ramp, r_data_matrix, r_density,
                          r_label as _r_label, r_levels, r_make_names, r_make_unique,
                          r_mixedsort_key, r_number, r_rescale, r_round)
try:
    from .functions import sort_labels
except ImportError:
    from functions import sort_labels
##########################################################################################
# R HELPERS
##########################################################################################
_mixedsort_key = r_mixedsort_key
_collate_key = r_collate_key


_MIXEDSORT_NUMBER = re.compile(r"([-+]?(?=[.]?[0-9])[0-9]*(?:[.][0-9]*)?(?:[eE][-+]?[0-9]+)?)")


def _gtools_mixedorder(labels):
    """
    Positions that sort the texts as gtools::mixedorder (decimal numbers, na.last = TRUE, blank.last =
    FALSE): each text is cut into numbers (a sign, decimals and an exponent count) and text, the n-th pieces
    are ranked (numbers by value before text; text upper-cased and collated), and the ranks are compared
    piece by piece. A missing piece ranks as R's rank() ranks a missing value, after every number and before
    every text (a2, a, ab; 09, 09z). Ties keep the input order. Blank texts come first.
    """
    labels = [str(v) for v in labels]
    n = len(labels)
    if n < 2:
        return list(range(n))
    pieces = []
    for label in labels:
        parts = [part for part in _MIXEDSORT_NUMBER.split(label) if part > ""]
        pieces.append([(float(part), None) if _MIXEDSORT_NUMBER.fullmatch(part) else (np.nan, part.upper())
                       for part in parts])
    width = max(len(p) for p in pieces)
    if width == 0:
        return list(range(n))
    rank_numeric = np.full((n, width), np.nan)
    rank_text = np.full((n, width), np.nan)
    for j in range(width):
        numbers = pd.Series([p[j][0] if j < len(p) else np.nan for p in pieces])
        ranked = numbers.rank(method="average").to_numpy().copy()
        # R's rank() puts missing values last, numbered in order of appearance (na.last = TRUE)
        missing = np.isnan(ranked)
        ranked[missing] = np.arange(n - missing.sum() + 1, n + 1)
        rank_numeric[:, j] = ranked
        texts = [p[j][1] if j < len(p) else None for p in pieces]
        present = sorted({t for t in texts if t is not None}, key=_collate_key)
        position = {t: i + 1 for i, t in enumerate(present)}
        rank_text[:, j] = [position[t] if t is not None else np.nan for t in texts]
    rank_numeric[~np.isnan(rank_text)] = 0
    overall = np.where(np.isnan(rank_text), rank_numeric, rank_text + rank_numeric.max())
    overall[[i for i, label in enumerate(labels) if label == ""], :] = -1e99
    return sorted(range(n), key=lambda i: tuple(overall[i]))


def _gtools_mixedsort(labels):
    """gtools::mixedsort of texts (see _gtools_mixedorder)."""
    labels = list(labels)
    return [labels[i] for i in _gtools_mixedorder(labels)]


def _r_seq(start, stop, by):
    """R's seq(start, stop, by = by)."""
    n = int(np.floor((stop - start) / by + 1e-10))
    return start + np.arange(n + 1) * by


def _r_linetypes(n):
    """ggplot2's linetype palette (scales::linetype_pal): solid, 22, 42, 44, 13, 1343, 73, 2262, ... as dash tuples."""
    patterns = ["solid", (0, (2, 2)), (0, (4, 2)), (0, (4, 4)), (0, (1, 3)), (0, (1, 3, 4, 3)), (0, (7, 3)),
                (0, (2, 2, 6, 2)), (0, (1, 2, 1, 2, 7, 2)), (0, (1, 1, 6, 1)), (0, (3, 1, 1, 1)),
                (0, (5, 1, 1, 1)), (0, (1, 2, 1, 1, 1, 1))]
    return [patterns[k % len(patterns)] for k in range(n)]


def _format_nsmall2(values):
    """R's format(round(x, 2), nsmall = 2) of one numeric column: 2 decimals, right-aligned to a common width."""
    texts = [f"{r_round(v, 2):.2f}" for v in values]
    width = max(len(t) for t in texts)
    return [t.rjust(width) for t in texts]
##########################################################################################
# PLOT ROC
##########################################################################################
def _roc(observed, predicted, control, case, direction):
    """
    pROC::roc(observed, predicted, levels = c(control, case), direction = direction, ci = TRUE):
    the AUC, its 95% confidence interval as pROC::ci.auc() gives it by default (DeLong's, from the
    variances of the placement values of the cases and of the controls; NaN with one case or one
    control; the limits kept within 0 and 1) and the curve.
    """
    controls = predicted[observed == control]
    cases = predicted[observed == case]
    sign = 1 if direction == "<" else -1
    a, b = sign * cases, sign * controls
    auc = (np.sum(a[:, None] > b[None, :]) + 0.5 * np.sum(a[:, None] == b[None, :])) / (len(a) * len(b))
    ci = [np.nan, np.nan, np.nan]
    if len(a) > 1 and len(b) > 1:
        psi = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
        placements_cases = psi.mean(axis=1)
        placements_controls = psi.mean(axis=0)
        sd = np.sqrt(np.sum((placements_cases - auc) ** 2) / (len(a) - 1) / len(a)
                     + np.sum((placements_controls - auc) ** 2) / (len(b) - 1) / len(b))
        # R's qnorm(c(0.025, 0.5, 0.975), mean = auc, sd = sd) adds sd times the standard quantile
        ci = [min(1.0, max(0.0, auc + sd * z)) for z in norm.ppf([0.025, 0.5, 0.975])]
    thresholds = np.unique(np.concatenate([a, b]))
    cuts = np.concatenate([[-np.inf], (thresholds[:-1] + thresholds[1:]) / 2, [np.inf]])
    sensitivity = np.array([np.mean(a > t) for t in cuts])
    specificity = np.array([np.mean(b <= t) for t in cuts])
    return {"auc": auc, "ci": ci, "direction": direction, "levels": [control, case],
            "curve": pd.DataFrame({"specificity": specificity, "sensitivity": sensitivity})}


def plot_roc(observed, predicted, base_size=10, title=""):
    """
    ROC curves of a binary outcome, as rwf::plot_roc: one pROC curve with
    each class as the case (the last class as the control first, then the
    first class), sensitivity against reversed specificity and the chance
    diagonal. predicted is the probability of the last class, so the
    direction is set, not left to pROC: ">" with the last class as the
    control, "<" with it as the case, and predictions that point the wrong
    way give an AUC below 50%. The caption gives the rows with both a class
    and a prediction (the others are left out), the AUC with DeLong's 95%
    confidence interval, the control level and the direction.

    Parameters:
    observed (array-like): Observed classes (two values).
    predicted (array-like): Predicted probabilities of the class that comes last when the classes are sorted.
    base_size (int, optional): Base font size. Defaults to 10.
    title (str, optional): Added after "ROC" in the title. Defaults to "".

    Returns:
    dict: Two plotnine plots keyed by their levels as R's toString ("control, case").

    Raises:
    ValueError: when observed does not have two classes, where rwf stops.

    Examples:
    >>> plots = plot_roc(observed=[0, 0, 1, 1], predicted=[0.1, 0.4, 0.35, 0.8])
    """
    missing = np.array([pd.isna(v) for v in observed], dtype=bool)
    labels = np.array([None if m else _r_label(v) for v, m in zip(observed, missing)], dtype=object)
    classes = sorted(set(labels[~missing]), key=_mixedsort_key)
    if len(classes) != 2:
        raise ValueError(f"observed needs two classes, not {len(classes)}")
    predicted = np.asarray(predicted, dtype=float)
    keep = ~missing & ~np.isnan(predicted)
    observed = np.array(labels[keep].tolist(), dtype=str)
    predicted = predicted[keep]

    def percent(value):
        # R's paste0() of round(value * 100, 2): "NA" when there is no value
        return "NA" if np.isnan(value) else r_number(r_round(value * 100, 2))

    plots = {}
    for control, case, direction in [(classes[1], classes[0], ">"), (classes[0], classes[1], "<")]:
        roc = _roc(observed, predicted, control, case, direction)
        caption = (f"Observations:{int(keep.sum())}\nAUC:{percent(roc['auc'])}%"
                   f"\n95% CI:{percent(roc['ci'][0])}% to {percent(roc['ci'][2])}%"
                   f"\nControl Level:{control}\nDirection:{direction}")
        # pROC's ggroc() turns the rows around, so that points with the same specificity join as steps
        curve = roc["curve"].iloc[::-1].reset_index(drop=True)
        plots[f"{control}, {case}"] = (
            ggplot(curve, aes(x="specificity", y="sensitivity"))
            + geom_line(alpha=0.5, size=gg_linewidth(base_size / 22))  # ggplot2 4: from the theme
            # the line of chance, on the reversed axis, where x is minus the specificity
            + geom_abline(intercept=1, slope=1, size=gg_linewidth(base_size / 22))
            + scale_x_reverse()
            + labs(title=f"ROC {title}", caption=caption)
            + theme_bw(base_size=base_size)
            + coord_fixed())
    return plots
##########################################################################################
# PLOT CONFUSION
##########################################################################################
def plot_confusion(observed, predicted, base_size=10, title=""):
    """
    Confusion matrix heatmap, as rwf::plot_confusion: counts of observed
    (x) by predicted (y) classes, with the accuracy, the accuracy counting
    adjacent classes, and the unweighted, linear and squared kappas in the
    caption.

    Parameters:
    observed (array-like): Observed classes.
    predicted (array-like): Predicted classes.
    base_size (int, optional): Base font size. Defaults to 10.
    title (str, optional): Added after "Confusion Matrix" in the title. Defaults to "".

    Returns:
    plotnine.ggplot: The plot. The tiles have rwf's colors, from ggplot2's
    scale_fill_continuous(low = "#fafaff") (high "#56B1F7", interpolated in
    Lab as ggplot2 does; plotnine would interpolate in RGB), given in a
    "fill" column. Unlike rwf, the observed classes are at the bottom:
    plotnine can't put the x axis on top.

    Examples:
    >>> plot_confusion(observed=[1, 2, 3, 1, 2, 3, 1, 2, 3], predicted=[1, 2, 3, 1, 1, 3, 1, 2, 2])
    """
    cmatrix = confusion(observed=observed, predicted=predicted)
    pa = compute_proportion_accurate(observed=observed, predicted=predicted)
    observations = int(cmatrix.to_numpy().sum())
    melted = cmatrix.stack().rename("value").reset_index()
    melted["observed"] = pd.Categorical(melted["observed"], categories=list(cmatrix.columns)[::-1])
    melted["predicted"] = pd.Categorical(melted["predicted"], categories=list(cmatrix.index))
    melted["fill"] = r_colour_ramp(["#fafaff", "#56B1F7"])(r_rescale(melted["value"]))

    def rounded(name):
        return r_number(r_round(pa[name].iloc[0], 2))

    caption = (f"Observations:{observations}\nAccuracy:{rounded('cm_diagonal')}"
               f"\nAccuracy with off diagonals:{rounded('cm_off_diagonal')}"
               f"\nKappa unweighted:{rounded('kappa_unweighted')}\nKappa linear:{rounded('kappa_linear')}"
               f"\nKappa squared:{rounded('kappa_squared')}")
    return (ggplot(melted, aes(x="observed", y="predicted", fill="fill"))
            + geom_tile(color="white", size=gg_linewidth(0.4 * base_size / 22))  # ggplot2 4
            + geom_text(aes(label="value"), color="black", size=gg_text_size(base_size / 2))
            + theme_bw(base_size=base_size)
            + theme(axis_ticks_major_x=element_blank(), axis_ticks_major_y=element_blank(),
                    panel_grid_major=element_blank(), panel_grid_minor=element_blank(),
                    panel_border=element_blank(), panel_background=element_blank(), legend_position="none")
            + scale_fill_identity()
            + labs(title=f"Confusion Matrix {title}", caption=caption)
            + coord_fixed())
##########################################################################################
# PLOT SEPARABILITY
##########################################################################################
def plot_separability(observed, predicted, base_size=10, title=""):
    """
    Density of the predicted values per observed class, as
    rwf::plot_separability.

    Parameters:
    observed (array-like): Observed classes.
    predicted (array-like): Predicted probabilities or scores.
    base_size (int, optional): Base font size. Defaults to 10.
    title (str, optional): Added after the title. Defaults to "".

    Returns:
    plotnine.ggplot: The plot.

    Examples:
    >>> plot_separability(observed=[0, 0, 1, 1, 1], predicted=[0.1, 0.3, 0.6, 0.8, 0.9])
    """
    # as.factor(observed): numbers sorted by value (-1, 1, 2, 10), text in R's collation (a10, a2, B1, b2)
    observed = pd.Series(list(observed))
    df = pd.DataFrame({"observed": pd.Categorical([_r_label(v) if pd.notna(v) else np.nan for v in observed],
                                                  categories=[_r_label(v) for v in r_levels(observed)]),
                       "predicted": np.asarray(predicted, dtype=float)})
    # ggplot2's stat_density: R's density() of each class (bw.nrd0, 512 points) over the range of all
    # predictions; classes with fewer than two values are dropped. plotnine's own density differs (its
    # nrd0 divides the IQR by 1.349, not 1.34, and statsmodels interpolates a coarse grid).
    finite = df[np.isfinite(df["predicted"])]
    curves = []
    for level in df["observed"].cat.categories:
        values = finite.loc[finite["observed"] == level, "predicted"].to_numpy()
        if len(values) >= 2:
            x, y, _ = r_density(values, n=512, from_=finite["predicted"].min(), to=finite["predicted"].max())
            curves.append(pd.DataFrame({"x": x, "density": y, "observed": level}))
    density = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=["x", "density", "observed"])
    density["observed"] = pd.Categorical(density["observed"], categories=df["observed"].cat.categories)
    return (ggplot(df, aes(x="predicted", color="observed"))
            + geom_line(aes(x="x", y="density"), data=density, size=gg_linewidth(1))
            + labs(title=f"Predicted proportion vs Observed category {title}", color="observed",
                   caption=f"Observations:{len(df)}", x="predicted", y="density")
            + theme_bw(base_size=base_size))
##########################################################################################
# CONFUSION PERFORMANCE
##########################################################################################
def result_confusion_performance(observed, predicted, step=.1, base_size=10, title=""):
    """
    Cut-point search for probabilistic predictions, as
    rwf::result_confusion_performance: for every cut point from the
    smallest to the largest prediction in steps of step (R's seq), the
    predictions above it are classed 1 and confusion_matrix_percent gives
    the overall accuracy, the precision of each predicted class
    (Column_Observed.k) and the recall of each observed class
    (Row_Predicted.k), all rounded to 2 decimals as rwf's table. The best
    cut points are those with the largest mean of the precisions and
    recalls (Mean_proportion).

    Parameters:
    observed (array-like): Observed classes (0/1).
    predicted (array-like): Predicted probabilities or scores.
    step (float, optional): Distance between cut points. Defaults to 0.1.
    base_size (int, optional): Base font size of the plot. Defaults to 10.
    title (str, optional): Added after the plot title. Defaults to "".

    Returns:
    dict: plot_performance (plotnine plot), cut_performance (DataFrame,
    one row per cut point), cut (array of the best cut points) and
    confusion_matrix (confusion_matrix_percent at their mean).

    Examples:
    >>> result_confusion_performance(observed=[0, 0, 1, 1, 0, 1], predicted=[0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    """
    observed = np.asarray(observed)
    predicted = np.asarray(predicted, dtype=float)
    rows = []
    for cut in _r_seq(np.nanmin(predicted), np.nanmax(predicted), step):
        table = confusion_matrix_percent(observed=observed, predicted=np.where(predicted > cut, 1, 0))
        values = table.apply(pd.to_numeric).to_numpy()
        precision = values[:-2, -1]
        recall = values[-1, :-2]
        row = {"cut_point": cut, "Overall": values[-1, -1]}
        for name, part in [("Column_Observed", precision), ("Row_Predicted", recall)]:
            for k, value in enumerate(part):
                row[name if len(part) == 1 else f"{name}.{k + 1}"] = value
        rows.append(row)
    df_cut_performance = pd.DataFrame(rows)
    cp = df_cut_performance.melt(id_vars="cut_point")
    # reshape2::melt's variable is a factor in column order, not sorted as text
    cp["variable"] = pd.Categorical(cp["variable"], categories=list(df_cut_performance.columns[1:]))
    df_cut_performance["Mean_proportion"] = df_cut_performance.iloc[:, 2:].mean(axis=1, skipna=True)
    best = df_cut_performance["Mean_proportion"] == df_cut_performance["Mean_proportion"].max()
    mcp = df_cut_performance.loc[best, "cut_point"].to_numpy()
    cmatrixp = confusion_matrix_percent(observed=observed, predicted=np.where(predicted > np.nanmean(mcp), 1, 0))
    cut_text = ", ".join(r_number(r_round(c, 4)) for c in mcp)
    plot_performance = (
        ggplot(cp, aes(x="cut_point", y="value", color="variable", linetype="variable"))
        + geom_line(size=gg_linewidth(1))
        + geom_vline(xintercept=list(mcp), size=gg_linewidth(1))
        + scale_linetype_manual(values=_r_linetypes(cp["variable"].nunique()))
        + labs(title=f"Confusion Matrix Performance {title}", x="Cut Point", y="Proportion Correct",
               caption=f"Observations:{len(df_cut_performance)}\nCut point:{cut_text}", color="", linetype="")
        + theme_bw(base_size=base_size))
    return {"plot_performance": plot_performance, "cut_performance": df_cut_performance, "cut": mcp,
            "confusion_matrix": cmatrixp}
##########################################################################################
# K FOLD AND TRAIN TEST VALIDATION SAMPLES
##########################################################################################
def _formula_variables(model_formula):
    """Outcome and predictor variable names of an "y ~ x1 + x2" formula (R's all.vars of each side)."""
    lhs, rhs = model_formula.split("~", 1)

    def names(side):
        found = re.findall(r"[A-Za-z_.][A-Za-z0-9_.]*", side)
        return list(dict.fromkeys(n for n in found if n not in {"I", "C", "log", "exp", "sqrt"}))

    return names(lhs), names(rhs)


def _xgboost_error(message):
    """xgboost's own error type with R's message (R's has a time stamp in front and a stack trace behind)."""
    from xgboost.core import XGBoostError
    return XGBoostError(message)


def _dmatrix(frame, predictors, outcome):
    import xgboost
    column = frame[predictors[0]] if len(predictors) == 1 else None
    if column is not None and len(frame) and (isinstance(column.dtype, pd.CategoricalDtype)
                                              or any(isinstance(v, str) for v in column.dropna())):
        # rwf's train[, predictors] is a vector for one predictor, which data.matrix() turns into a
        # character matrix for text or a factor, and xgb.DMatrix refuses it (an rwf bug, copied);
        # it takes a single text as the name of a file
        if len(frame) == 1:
            raise _xgboost_error("src/data/file_iterator.cc:27: Check failed: "
                                 "name_args.size() == 2 (1 vs. 2) : URI parameter `format` is "
                                 "required for loading text data: filename?format=csv")
        raise ValueError(f"'data' has class 'character' and length {len(frame)}.\n"
                         "  'data' accepts either a numeric matrix or a single filename.")
    # R's xgb.DMatrix refuses these labels (python's xgboost would take factor codes or text numbers)
    if isinstance(frame[outcome].dtype, pd.CategoricalDtype):
        raise ValueError("'label' must be a numeric variable.")
    if frame[outcome].dtype == object or pd.api.types.is_string_dtype(frame[outcome]):
        raise _xgboost_error("xgboost_R.cc:167: Array or matrix has unsupported type.")
    # R's data.matrix(): factors and text become their codes (text by R's sorted levels), logicals
    # 0 and 1; the matrix of two or more predictors has their names (one predictor is a vector,
    # whose matrix has none), which a model trained on it keeps
    return xgboost.DMatrix(r_data_matrix(frame[predictors]),
                           label=frame[outcome].to_numpy(dtype=float),
                           feature_names=list(predictors) if len(predictors) > 1 else None)


def _r_cut_labels(n, k):
    """R's cut(1:n, breaks = k, labels = FALSE): k equal-width bins of 1..n numbered 1..k (1:0 is c(1, 0))."""
    return _r_cut_values(np.arange(1, n + 1) if n >= 1 else np.array([1, 0]), k)


def _r_cut_values(values, k):
    """R's cut(values, breaks = k, labels = FALSE) of whole numbers: k equal-width bins numbered 1..k."""
    if not k >= 2:  # cut(): "invalid number of intervals" (also for NA), before any random draw in k_fold
        raise ValueError("invalid number of intervals")
    k = int(k)  # cut() takes as.integer(breaks + 1) edges: 2.5 gives 2 intervals
    values = np.asarray(values)
    low, high = values.min(), values.max()
    width = high - low
    if width == 0:  # one value (n = 1): cut() widens the range by a thousandth of the value (or of 1 for 0)
        spread = abs(low) if low != 0 else 1
        edges = np.linspace(low - spread / 1000, high + spread / 1000, k + 1)
    else:
        edges = np.linspace(low, high, k + 1)
        edges[0] -= width / 1000
        edges[-1] += width / 1000
    return np.searchsorted(edges, values, side="left").clip(1, k)


def _r_fold_index(n, k):
    """
    rwf's sample(cut(1:nrow(df), breaks = k, labels = FALSE)): the fold of each row, drawn from the session's
    generator. Two traps of R are copied: for no rows 1:0 is c(1, 0), so two values are permuted, and for one
    row sample() of the single bin number b is a permutation of 1..b (b values, not one).
    """
    labels = _r_cut_labels(n, k)
    if len(labels) == 1:
        return get_rng().sample_int(int(labels[0]))
    return labels[get_rng().sample_int(len(labels)) - 1]


def _select_variables(df, variables):
    """df[variables] as R's get_all_vars: a variable the data lacks fails with R's message."""
    for name in variables:
        if name not in df.columns:
            raise NameError(f"object '{name}' not found")
    return df[variables]


def k_fold(df, model_formula, k=10):
    """
    k-fold cross-validation sets, as rwf::k_fold: rows are put in k
    folds at random (R's sample of cut(1:n, k), drawn from pwf.get_rng(), so
    pwf.set_seed(s) first gives the folds of set.seed(s) in R; k = 1 fails
    as in R, "invalid number of intervals") and each fold is once the
    test set and the rest the training set, with xgboost DMatrix objects
    for each (characters as their factor codes, R's data.matrix).

    Parameters:
    df (pandas.DataFrame): Data.
    model_formula (str): Formula naming the outcome and predictors, e.g. "y ~ x1 + x2".
    k (int, optional): Number of folds. Defaults to 10.

    Returns:
    dict: f (index, train, test, x_test, y_test per fold "f1".."fk"),
    index (fold of each row, 1..k), model_formula, variables,
    predictors, outcome and xgb (train, test, evals, watchlist, ytrain,
    ytest per fold).

    Examples:
    >>> import pwf
    >>> pwf.set_seed(1)
    >>> folds = k_fold(df_insurance, "charges ~ age + bmi", k=5)
    """
    outcome, predictors = _formula_variables(model_formula)
    outcome = outcome[0]
    variables = list(dict.fromkeys([outcome] + predictors))  # get_all_vars lists a variable once
    df = _select_variables(df, variables)
    index = _r_fold_index(len(df), k)
    if len(df) == 0:
        # rwf's 1:nrow(df) is c(1, 0) for no rows, and the first xgb.DMatrix then gets an NA label
        raise _xgboost_error("src/data/data.cc:568: Check failed: valid: Label contains NaN, infinity or a value "
                             "too large.")
    if len(df) == 1:
        # index holds b values (see _r_fold_index): fold 1 is rows[-j] with j the place of the 1, an empty
        # train set for j = 1 and otherwise an NA test row
        if list(index).index(1) == 0:
            raise _xgboost_error("src/data/../collective/../data/array_interface.h:422: Check failed: "
                                 "ptr % alignment == 0 (1 vs. 0) : Input pointer misalignment.")
        raise _xgboost_error("src/data/data.cc:568: Check failed: valid: Label contains NaN, infinity or a value "
                             "too large.")
    rows = np.arange(len(df))
    fold = {"index": {}, "train": {}, "test": {}, "x_test": {}, "y_test": {}}
    xgb = {}
    for i in range(1, int(k) + 1):  # R's 1:k, k being cut()'s whole number of intervals
        name = f"f{i}"
        test_rows = rows[index == i]
        if len(test_rows) == 0 or len(test_rows) == len(rows):
            # rwf's rows[-iteration_index] with no row in the fold is rows[-integer(0)], which is empty, and a
            # fold holding every row (one row in all) leaves nothing either: the train set has no rows and
            # xgb.DMatrix fails (its message in R has a time stamp and a stack trace)
            raise _xgboost_error("src/data/../collective/../data/array_interface.h:422: Check failed: "
                                 "ptr % alignment == 0 (1 vs. 0) : Input pointer misalignment.")
        train, test = df.iloc[np.setdiff1d(rows, test_rows)], df.iloc[test_rows]
        fold["index"][name] = test_rows + 1
        fold["train"][name], fold["test"][name] = train, test
        fold["x_test"][name], fold["y_test"][name] = test[predictors], test[outcome]
        xgb_train, xgb_test = _dmatrix(train, predictors, outcome), _dmatrix(test, predictors, outcome)
        evals = {"train": xgb_train, "test": xgb_test}
        xgb[name] = {"train": xgb_train, "test": xgb_test, "evals": evals, "watchlist": evals,
                     "ytrain": train[outcome], "ytest": test[outcome]}
        # the final "" gives the space before the line end of R's cat(..., "\n")
        print("Fold Cases:", i, "Train:", len(train), "Test:", len(test), "Total:", len(train) + len(test),
              "Unique Train:", train.index.nunique(), "Unique Test:", test.index.nunique(), "")
    return {"f": fold, "index": index, "model_formula": model_formula, "variables": variables,
            "predictors": predictors, "outcome": outcome, "xgb": xgb}


def k_sample(df, model_formula, k=1):
    """
    Train, test and validation sets, as rwf::k_sample: within each of k
    random folds (all rows when k = 1) the shuffled rows are halved into
    train and the rest, and the rest halved into test and validation,
    with xgboost DMatrix objects for each.

    The draws are R's (from pwf.get_rng(), so pwf.set_seed(s) first gives
    the splits of set.seed(s) in R): the fold index of the rows when
    k > 1, then one sample(which(index == i)) per fold. As in rwf, a fold
    of fewer than 3 rows fails (R's split() leaves no test or validation
    half). Copied: in a fold of one row j, rwf's sample(j) draws a
    permutation of the rows 1..j, so that fold holds j rows (and fails
    for j < 4); a fold with no rows draws nothing and fails.

    Parameters:
    df (pandas.DataFrame): Data.
    model_formula (str): Formula naming the outcome and predictors, e.g. "y ~ x1 + x2".
    k (int, optional): Number of folds. Defaults to 1.

    Returns:
    dict: f (index/train/test/validation sets per fold "fold1".."foldk"),
    index, model_formula, variables, predictors, outcome and xgb.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(1)
    >>> samples = k_sample(df_insurance, "charges ~ age + bmi")
    """
    def halves(values):
        """R's sv(v)[[1]] and sv(v)[[2]], sv(v) being split(v, ceiling(seq_along(v) / (length(v) / 2))): one
        value is a single group, so there is no [[2]]."""
        values = np.asarray(values)
        groups = np.ceil(np.arange(1, len(values) + 1) / (len(values) / 2))
        present = np.unique(groups)
        if len(present) < 2:
            raise IndexError("subscript out of bounds: a fold of fewer than 3 rows can't be split into train, "
                             "test and validation sets (rwf fails too)")
        return values[groups == present[0]], values[groups == present[1]]

    outcome, predictors = _formula_variables(model_formula)
    outcome = outcome[0]
    variables = list(dict.fromkeys([outcome] + predictors))  # get_all_vars lists a variable once
    df = _select_variables(df, variables)
    if k is None or k != k:  # R's `if (k > 1)` with k = NA fails before any draw
        raise ValueError("missing value where TRUE/FALSE needed")
    if k > 1:
        index = _r_fold_index(len(df), k)
    else:  # rep(1, n): R draws nothing
        index = np.ones(len(df), dtype=int)
    fold = {"index": {"train": {}, "test": {}, "validation": {}}, "train": {}, "test": {}, "validation": {},
            "x_test": {}, "y_test": {}, "x_validation": {}, "y_validation": {}}
    xgb = {}
    # R's 1:k: whole numbers up to k, and for k < 1 counting down (1, 0, ...); the 0 then has no rows
    # and fails at sv()[[1]] below, as in rwf
    for i in (range(1, int(k) + 1) if k >= 1 else [1, 0]):
        name = f"fold{i}"
        # R's sample(which(index == i)), with 1-based rows; a lone row j (python int) is sample(j) = a
        # permutation of 1..j, as R's trap; no rows draw nothing
        in_fold = np.flatnonzero(index == i) + 1
        drawn = get_rng().sample(int(in_fold[0]) if len(in_fold) == 1 else in_fold)
        train_rows, rest = halves(drawn)
        test_rows, validation_rows = halves(rest)
        if max(np.max(train_rows), np.max(test_rows), np.max(validation_rows)) > len(df):
            # a row past the data (one row: index holds b values) is an NA row in R, and xgb.DMatrix refuses
            # its label
            raise _xgboost_error("src/data/data.cc:568: Check failed: valid: Label contains NaN, infinity or a "
                                 "value too large.")
        for part, part_rows in [("train", train_rows), ("test", test_rows), ("validation", validation_rows)]:
            fold["index"][part][name] = part_rows
            fold[part][name] = df.iloc[part_rows - 1]
        train, test, validation = fold["train"][name], fold["test"][name], fold["validation"][name]
        fold["x_test"][name], fold["y_test"][name] = test[predictors], test[outcome]
        fold["x_validation"][name], fold["y_validation"][name] = validation[predictors], validation[outcome]
        xgb_train, xgb_test = _dmatrix(train, predictors, outcome), _dmatrix(test, predictors, outcome)
        evals = {"train": xgb_train, "test": xgb_test}
        xgb[name] = {"train": xgb_train, "test": xgb_test, "validation": _dmatrix(validation, predictors, outcome),
                     "evals": evals, "watchlist": evals, "ytrain": train[outcome], "ytest": test[outcome],
                     "yvalidation": validation[outcome]}
        print("Fold Cases:", i, "Train:", len(train), "Test:", len(test), "Validation:", len(validation),
              "Total:", len(train) + len(test) + len(validation), "Unique Train:", train.index.nunique(),
              "Unique Test:", test.index.nunique(), "Unique Validation:", validation.index.nunique(), "")
    return {"f": fold, "index": index, "model_formula": model_formula, "variables": variables,
            "predictors": predictors, "outcome": outcome, "xgb": xgb}
##########################################################################################
# SCALE AND DUMMY CODE
##########################################################################################
def _dummy_code(values):
    """
    psych::dummy.code: one column per level, most frequent first (ties in the level order: a factor's own, text
    sorted as R sorts it), a level the factor has but no row uses last with zeros, NA rows NA.
    """
    series = pd.Series(values)
    if isinstance(series.dtype, pd.CategoricalDtype):
        levels = list(series.cat.categories)
    else:
        levels = sorted(series.dropna().unique(), key=lambda v: _collate_key(_r_label(v)))
    counts = series.value_counts()
    levels = sorted(levels, key=lambda v: -counts.get(v, 0))  # stable: ties keep the level order
    result = pd.DataFrame({_r_label(level): (series == level).astype(float) for level in levels},
                          index=series.index)
    result[series.isna()] = np.nan
    return result


def _is_r_text(column):
    """R's is.character(x) | is.factor(x) for a column."""
    return isinstance(column.dtype, pd.CategoricalDtype) or column.dtype == object or \
        pd.api.types.is_string_dtype(column)


def recode_scale_dummy(df, categories=10):
    """
    Min-max scaled numeric columns with dummy-coded categorical columns,
    as rwf::recode_scale_dummy: text/categorical columns with fewer than
    categories values are dummy coded as psych::dummy.code (one 0/1
    column per value, most frequent first), named column.value when there
    are several categorical columns and value alone when there is one;
    numeric columns are scaled to [0, 1]. Names are made syntactic as
    data.frame() does (R's make.names: "New York" is "New.York", "1st"
    is "X1st").

    Copied from rwf, quirks included (rwf bugs, see notes/TODO.md): a lone
    numeric column is dropped (rwf's df[, sapply(df, is.numeric)] is then a
    vector without names), logical columns are ignored, and R's failures are
    raised as ValueError: "nothing to tabulate" (one categorical column
    with categories or more values), "second argument must be a list"
    (all the dummy coded columns have the same number of values, or only
    one of several is coded) and "arguments imply differing number of
    rows: 0, n" (several categorical columns, none coded).

    Parameters:
    df (pandas.DataFrame): Data.
    categories (int, optional): Largest number of values (exclusive) for dummy coding. Defaults to 10.

    Returns:
    pandas.DataFrame: The dummy columns followed by the scaled numeric columns, with df's index.

    Examples:
    >>> out = recode_scale_dummy(pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 6, 8, 11],
    ...                                        "group": ["B", "A", "A", "B", "C"]}))
    >>> list(out.columns)
    ['A', 'B', 'C', 'x', 'y']
    """
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    if len(numeric) == 1:  # R's df[, sapply(df, is.numeric)] is a bare vector: names() is NULL, nothing is scaled
        numeric = []
    categorical = [c for c in df.columns if _is_r_text(df[c])]
    dummy = None
    if len(categorical) > 1:
        # apply() works on the text of the columns: it counts the values that occur
        keep = [c for c in categorical if df[c].nunique(dropna=True) < categories]
        coded = {column: _dummy_code(df[column]) for column in keep}
        if not keep:
            raise ValueError(f"arguments imply differing number of rows: 0, {len(df)}")
        if len(keep) == 1 or len({len(v.columns) for v in coded.values()}) == 1:
            # sapply() simplifies equal-size results to a matrix, and one column is a vector
            raise ValueError("second argument must be a list")
        parts = []
        for column, frame in coded.items():
            frame.columns = [f"{column}.{level}" for level in frame.columns]
            parts.append(frame)
        dummy = pd.concat(parts, axis=1)
    elif len(categorical) == 1:
        column = df[categorical[0]]
        # `length(unique(x)) < categories && is.character(x) | is.factor(x)`: a factor always passes
        if not (isinstance(column.dtype, pd.CategoricalDtype) or column.nunique(dropna=False) < categories):
            raise ValueError("nothing to tabulate")
        dummy = _dummy_code(column)
    values = df[numeric]
    scaled = (values - values.min()) / (values.max() - values.min())
    result = pd.concat(([dummy] if dummy is not None else []) + [scaled], axis=1)
    result.columns = r_make_names(result.columns)
    result.index = df.index
    return result
##########################################################################################
# PROPORTION ACCURATE
##########################################################################################
def _kappa2(observed, predicted, weight):
    """
    irr::kappa2(data.frame(observed, predicted), weight, sort.levels = TRUE)$value, with irr's own
    arithmetic (counts, long double sums) so that a kappa that is 0 in R is exactly 0 here. Rows with a
    missing value are dropped (na.omit). irr sorts the levels as text ("1", "10", "11", "2", ...), which sets
    the distances of the weighted kappas.
    """
    labels_observed, labels_predicted, complete = _complete_labels(observed, predicted)
    labels_observed = [v for v, keep in zip(labels_observed, complete) if keep]
    labels_predicted = [v for v, keep in zip(labels_predicted, complete) if keep]
    levels = sorted(set(labels_observed) | set(labels_predicted), key=_collate_key)
    position = {level: k for k, level in enumerate(levels)}
    a = np.array([position[v] for v in labels_observed])
    b = np.array([position[v] for v in labels_predicted])
    nc = len(levels)
    ns = len(a)
    table = np.zeros((nc, nc))
    np.add.at(table, (a, b), 1)
    steps = np.arange(nc, dtype=float)
    if weight == "unweighted":
        w = np.array([1.0] + [0.0] * (nc - 1))
    elif weight == "equal":
        with np.errstate(invalid="ignore", divide="ignore"):
            w = steps[::-1] / (nc - 1)
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            w = 1 - steps ** 2 / (nc - 1) ** 2
    weights = w[np.abs(np.subtract.outer(np.arange(nc), np.arange(nc)))]

    def total(x):
        """R's sum() of a matrix: column after column, in order, in long double; as a double."""
        return float(_ld.to_double(_ld.seq_sum(_ld.array(np.ravel(x, order="F")))))

    agree = total(table * weights) / ns
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / ns
    chance = total(expected * weights) / ns
    return (agree - chance) / (1 - chance)


def compute_proportion_accurate(observed, predicted):
    """
    Accuracy measures of a classification, as rwf::compute_proportion_accurate:
    the proportion on the diagonal of the confusion matrix, the proportion
    on it or next to it (classes one apart), and irr::kappa2's unweighted,
    linear ("equal") and squared kappas.

    Parameters:
    observed (array-like): Observed classes.
    predicted (array-like): Predicted classes.

    Returns:
    pandas.DataFrame: cm_diagonal, cm_off_diagonal, kappa_unweighted, kappa_linear, kappa_squared.

    Examples:
    >>> compute_proportion_accurate(observed=[1, 2, 3, 4, 5, 10], predicted=[1, 2, 3, 4, 5, 11])
    """
    cmatrix = confusion(observed=observed, predicted=predicted).to_numpy()
    n = len(cmatrix)
    total = cmatrix.sum()
    near = sum(cmatrix[i, j] for i in range(n) for j in (i - 1, i, i + 1) if 0 <= j < n)
    return pd.DataFrame({"cm_diagonal": [np.trace(cmatrix) / total], "cm_off_diagonal": [near / total],
                         "kappa_unweighted": [_kappa2(observed, predicted, "unweighted")],
                         "kappa_linear": [_kappa2(observed, predicted, "equal")],
                         "kappa_squared": [_kappa2(observed, predicted, "squared")]})
##########################################################################################
# CONFUSION
##########################################################################################
def confusion(observed, predicted):
    """
    Confusion matrix, as rwf::confusion: counts of every predicted (rows)
    by observed (columns) class, over the classes of both. A class is the R
    label of a value (as.character()), so a categorical counts by its
    labels; the classes are ordered by sort_labels(): as numbers when they
    all are numbers, otherwise as text in which a run of digits counts as a
    number. A pair with a missing value is not counted.

    Parameters:
    observed (array-like): Observed classes.
    predicted (array-like): Predicted classes.

    Returns:
    pandas.DataFrame: Counts; index "predicted", columns "observed".

    Examples:
    >>> confusion(observed=[1, 2, 3, 4, 5, 10], predicted=[1, 2, 3, 4, 5, 11])
    >>> confusion(observed=[0, 0, 1, 1, 0], predicted=pd.Categorical([0, 1, 1, 1, 0]))
    """
    return _confusion_counts(observed, predicted)


def _complete_labels(observed, predicted):
    """The R labels of both vectors with None for a missing value, and the mask of the pairs without one."""
    def label(v):
        return None if v is None or (not isinstance(v, str) and pd.isna(v)) else _r_label(v)

    observed = [label(v) for v in observed]
    predicted = [label(v) for v in predicted]
    complete = np.array([o is not None and p is not None for o, p in zip(observed, predicted)], dtype=bool)
    return observed, predicted, complete


def _confusion_counts(observed, predicted):
    """
    confusion() of both vectors. As in R, the levels come from every non-missing value of both vectors, in
    sort_labels() order, and table() leaves out the pairs with a missing value.
    """
    observed, predicted, complete = _complete_labels(observed, predicted)
    present = [v for v in observed + predicted if v is not None]
    levels = sort_labels(dict.fromkeys(present))
    table = pd.crosstab(pd.Categorical(np.array(predicted, dtype=object)[complete], categories=levels),
                        pd.Categorical(np.array(observed, dtype=object)[complete], categories=levels),
                        dropna=False)
    table.index = pd.Index(levels, name="predicted")
    table.columns = pd.Index(levels, name="observed")
    return table
##########################################################################################
# CONFUSION MATRIX PERCENT
##########################################################################################
def confusion_matrix_percent(observed, predicted):
    """
    Confusion matrix with totals and proportions, as
    rwf::confusion_matrix_percent: the counts of confusion() with a "sum"
    column and row, a "p" column with each predicted class's precision
    (diagonal / row sum) and a "p" row with each observed class's recall
    (diagonal / column sum), 1 for the sums and the overall accuracy in
    the corner (0 for 0/0). As rwf, every value is rounded to 2 decimals
    and returned as text with 2 decimals, right-aligned per column.

    Parameters:
    observed (array-like): Observed classes.
    predicted (array-like): Predicted classes.

    Returns:
    pandas.DataFrame: The text table.

    Examples:
    >>> confusion_matrix_percent(observed=[1, 2, 2, 2, 2], predicted=[1, 1, 2, 2, 2])
    """
    return _percent_table(confusion(observed=observed, predicted=predicted))


def _percent_table(counts):
    """confusion_matrix_percent's text table from a table of counts."""
    values = counts.to_numpy(dtype=float)
    overall = np.trace(values) / values.sum()
    values = np.column_stack([values, values.sum(axis=1)])
    values = np.vstack([values, values.sum(axis=0)])
    n = len(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.array([values[i, i] / values[i, -1] for i in range(n)])
        recall = np.array([values[i, i] / values[-1, i] for i in range(n)])
    values = np.vstack([np.column_stack([values, precision]), np.append(recall, overall)])
    values[np.isnan(values)] = 0
    # data.frame() makes the row names unique (a class "p" leaves "p.1"); the columns keep theirs
    names = r_make_unique(list(counts.index) + ["sum", "p"])
    columns = list(counts.columns) + ["sum", "p"]
    table = pd.DataFrame(values, index=names, columns=columns)
    return table.apply(_format_nsmall2)
##########################################################################################
# PLOT CONFUSION EXTENDED
##########################################################################################
def plot_confusion_extended(observed, predicted, positive=None, base_size=10, title=""):
    """
    2x2 confusion matrix with its row, column and overall measures (port of
    rwf::plot_confusion_extended): counts shaded blue by size, precision /
    false discovery rate and NPV / false omission rate beside the predicted
    rows, sensitivity / miss rate and specificity / fall-out under the
    observed columns, and accuracy, prevalence and the proportion
    incorrectly classified in the corner.

    plotnine cannot put the x axis on top, so the "Observed" labels sit
    below the grid (above it in rwf). The plot's data (p.data) holds the
    same cells, labels and colors as rwf's.

    Parameters:
    observed (array-like): True class labels, 2 distinct values.
    predicted (array-like): Predicted class labels, same 2 values.
    positive (optional): Label of the positive class. Defaults to the second
        sorted label, as in rwf::confusion().
    base_size (float, optional): Base font size. Defaults to 10.
    title (str, optional): Added after "Confusion Matrix" in the title.

    Returns:
    plotnine.ggplot: The plot.

    Examples:
    >>> plot_confusion_extended(observed=[0, 0, 0, 1, 1, 1, 1], predicted=[0, 0, 0, 1, 1, 1, 0])
    >>> plot_confusion_extended(observed=[0, 0, 0, 1, 1, 1, 1], predicted=[0, 0, 0, 1, 1, 1, 0], positive=0)
    """
    observed = np.array([_r_label(v) for v in observed])
    predicted = np.array([_r_label(v) for v in predicted])
    lvls = sorted(set(observed) | set(predicted))
    if len(lvls) != 2:
        raise ValueError("plot_confusion_extended() only supports a binary (2-class) confusion matrix")
    positive = lvls[1] if positive is None else _r_label(positive)
    negative = next(level for level in lvls if level != positive)

    TP = int(np.sum((predicted == positive) & (observed == positive)))
    TN = int(np.sum((predicted == negative) & (observed == negative)))
    FP = int(np.sum((predicted == positive) & (observed == negative)))
    FN = int(np.sum((predicted == negative) & (observed == positive)))
    total = TP + TN + FP + FN

    def ratio(a, b):
        return a / b if b else np.nan

    accuracy, prevalence, picc = (TP + TN) / total, (TP + FN) / total, (FN + FP) / total
    sensitivity, miss_rate = ratio(TP, TP + FN), ratio(FN, TP + FN)
    specificity, fallout = ratio(TN, FP + TN), ratio(FP, FP + TN)
    precision, fdr = ratio(TP, TP + FP), ratio(FP, TP + FP)
    npv, for_rate = ratio(TN, FN + TN), ratio(FN, FN + TN)

    def pct(x):
        return "NaN%" if np.isnan(x) else f"{x * 100:.1f}%"

    seq_ramp = _r_color_ramp("#cde2fb", "#0d366b", 100)

    def fill_for(n):
        return seq_ramp[int(max(1, min(100, round(n / total * 99) + 1))) - 1]

    ink_primary, ink_secondary, margin_fill = "#0b0b0b", "#52514e", "#f0efec"
    cells = pd.DataFrame({
        "col": [1, 2, 3, 1, 2, 3, 1, 2, 3],
        "row": [3, 3, 3, 2, 2, 2, 1, 1, 1],
        "kind": ["main", "main", "margin", "main", "main", "margin", "margin", "margin", "corner"],
        "n": [TP, FP, np.nan, FN, TN, np.nan, np.nan, np.nan, np.nan],
        "label": [
            f"TP\n{TP}\n({pct(TP / total)})",
            f"FP\n{FP}\n({pct(FP / total)})",
            f"Precision\n{pct(precision)}\nFDR {pct(fdr)}",
            f"FN\n{FN}\n({pct(FN / total)})",
            f"TN\n{TN}\n({pct(TN / total)})",
            f"NPV\n{pct(npv)}\nFOR {pct(for_rate)}",
            f"Sensitivity\n{pct(sensitivity)}\nMiss Rate {pct(miss_rate)}",
            f"Specificity\n{pct(specificity)}\nFall-out {pct(fallout)}",
            f"Accuracy {pct(accuracy)}\nPrevalence {pct(prevalence)}\nIncorrect {pct(picc)}",
        ],
    })
    main = cells["kind"] == "main"
    cells["fill"] = [fill_for(n) if is_main else margin_fill for n, is_main in zip(cells["n"], main)]
    cells["text_color"] = np.where(main & cells["n"].notna() & (cells["n"] / total > 0.5), "#ffffff", ink_primary)

    col_labels = [f"Observed: {positive}", f"Observed: {negative}", ""]
    row_labels = ["", f"Predicted: {negative}", f"Predicted: {positive}"]
    return (ggplot(cells, aes(x="col", y="row"))
            + geom_tile(aes(fill="fill"), color="#fcfcfb", size=gg_linewidth(2), width=0.96,
                        height=0.96)
            + geom_text(aes(label="label", color="text_color"), size=gg_text_size(base_size / 3), fontweight="bold")
            + scale_fill_identity()
            + scale_color_identity()
            + scale_x_continuous(breaks=[1, 2, 3], labels=col_labels, expand=(0.02, 0.02))
            + scale_y_continuous(breaks=[1, 2, 3], labels=row_labels, expand=(0.02, 0.02))
            + coord_fixed()
            + labs(title=f"Confusion Matrix {title}", x="", y="", caption=f"Observations: {total}")
            + theme_minimal(base_size=base_size)
            + theme(axis_text=element_text(color=ink_secondary, weight="bold"),
                    axis_ticks=element_blank(),
                    panel_grid=element_blank(),
                    plot_title=element_text(color=ink_primary, weight="bold"),
                    plot_caption=element_text(color=ink_secondary)))
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    np.random.seed(0)

    print("=" * 80, "\nconfusion / confusion_matrix_percent\n", "=" * 80, sep="")
    print(confusion(observed=[1, 2, 3, 4, 5, 10], predicted=[1, 2, 3, 4, 5, 11]))
    print(confusion_matrix_percent(observed=[1, 2, 2, 2, 2], predicted=[1, 1, 2, 2, 2]))

    print("\n" + "=" * 80, "\ncompute_proportion_accurate\n", "=" * 80, sep="")
    print(compute_proportion_accurate(observed=[1, 2, 3, 4, 5, 10], predicted=[1, 2, 3, 4, 5, 11]))

    print("\n" + "=" * 80, "\nresult_confusion_performance\n", "=" * 80, sep="")
    observed_bin = np.random.binomial(1, 0.4, 200)
    predicted_prob = np.clip(observed_bin * 0.3 + np.random.uniform(0, 0.7, 200), 0, 1)
    performance = result_confusion_performance(observed=observed_bin, predicted=predicted_prob, step=0.05)
    print("best cut points:", performance["cut"])
    print(performance["confusion_matrix"])

    print("\n" + "=" * 80, "\nplots\n", "=" * 80, sep="")
    print(list(plot_roc(observed_bin, predicted_prob, title="Example")))
    plot_confusion(observed=[1, 2, 3, 1, 2, 3, 1, 2, 3], predicted=[1, 2, 3, 1, 1, 3, 1, 2, 2]).draw()
    plot_separability(observed=observed_bin, predicted=predicted_prob).draw()

    print("\n" + "=" * 80, "\nk_fold / k_sample / recode_scale_dummy\n", "=" * 80, sep="")
    df = pd.DataFrame({"y": np.random.normal(size=40), "x1": np.random.normal(size=40),
                       "group": np.random.choice(["a", "b", "c"], 40)})
    folds = k_fold(df, "y ~ x1 + group", k=4)
    samples = k_sample(df, "y ~ x1", k=1)
    print(recode_scale_dummy(df).head())
