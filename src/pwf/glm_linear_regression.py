# -*- coding: utf-8 -*-
"""
Python port of R rwf::GLM_LINEAR_REGRESSION.R: plot_scatterplot and
report_regression, the two functions rwf's file defines. Both match rwf
(tests/test_glm_linear_regression.py); the differences are listed below.

Deviations from the R original, by design:
  - ggExtra::ggMarginal (scatter + marginal histograms) has no plotnine
    equivalent — plotnine doesn't support marginal plots natively. Uses
    seaborn's jointplot(kind="reg") instead, which natively combines a
    scatter plot, OLS regression line with CI band, and marginal
    histograms in one call. Returns a seaborn JointGrid per pair
    (with a real matplotlib Figure at .figure), not a plotnine ggplot
    like the rest of this project's plotting functions.
  - `method` and `formula`, which R forwards to geom_smooth, take the
    choices rwf's examples use: method "lm", "glm" (the same line) or
    "loess" (seaborn's lowess; "gam" and functions are not supported)
    and formula "y ~ x" or "y ~ poly(x, k)". As in rwf, the full
    r/slope/angle caption is shown only for "y ~ x"; otherwise only n.
  - The future/future.apply parallel-plotting branch is not replicated,
    for the same reason as in glm_anova_plot.py and functions_plot.py:
    plot objects don't reliably serialize across process boundaries in
    Python. Runs sequentially, matching R's own sequential fallback path.

report_regression matches rwf (tests/test_glm_linear_regression.py):
  - It takes a statsmodels formula OLS fit (statsmodels.formula.api.ols),
    viewed as R's lm(): columns in R's term order (patsy puts categorical
    terms first, which would change the sequential ANOVA), R's coefficient
    names, Type I ANOVA and lm's effects from the Householder QR.
  - car::outlierTest, car::durbinWatsonTest (bootstrap p value), car::vif
    (type = "predictor") and the standardized coefficients are native.
  - The diagnostic plot is ggfortify::autoplot(model, which = 1:6, ncol = 2)
    ported in glm_anova_plot._autoplot_lm; as in rwf, labs(title = title)
    replaces the six panel titles (blank with the default title "").
  - R's write_txt(block) evaluates the output_separator() calls lazily;
    here their stdout is captured and passed to write_txt.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import ast
import contextlib
import inspect
import io
import math
import os
import re

import numpy as np
import pandas as pd
import scipy.stats
import seaborn as sns
import statsmodels.api as sm
from patsy import ModelDesc
from scipy.stats import t as _tdist

from ._r_random import get_rng

try:
    from . import _ldouble as _ld  # R's long double on every platform
    from ._rcompat import r_lm_influence, r_number, r_qt, r_round
    from .functions import comparison_combinations
    from .functions_strings import output_separator
    from .functions_strings import str_aes as _str_aes  # plot_scatterplot's str_aes argument hides the function
    from .functions_mathematical import rad2deg
    from .functions_environment import write_txt
    from .functions_plot import report_pdf
    from .glm_anova_plot import _autoplot_lm, lm_diagnostics, model_factors, r_row_names
except ImportError:
    import _ldouble as _ld
    from _rcompat import r_lm_influence, r_number, r_qt, r_round
    from functions import comparison_combinations
    from functions_strings import output_separator
    from functions_strings import str_aes as _str_aes
    from functions_mathematical import rad2deg
    from functions_environment import write_txt
    from functions_plot import report_pdf
    from glm_anova_plot import _autoplot_lm, lm_diagnostics, model_factors, r_row_names
##########################################################################################
# SCATTERPLOT
##########################################################################################
def plot_scatterplot(df, method="lm", formula="y ~ x", base_size=10, coord_equal=False, all_orders=False, title="",
                     combinations=None, str_aes=True):
    """
    Scatter plot with a fitted line, CI band, and marginal histograms for
    variable pairs in a data frame. With formula "y ~ x", each plot's
    caption reports pairwise n, Pearson r, explained variance, the
    regression equation, and the regression angle; otherwise only n, as rwf.

    Parameters:
    df (pandas.DataFrame): Numeric variables. When df has exactly 2
        columns and combinations=None, only that one (x, y) pair is used.
    method (str, optional): The smoother, as geom_smooth's: "lm"
        (default), "glm" (gaussian, the lm line) or "loess" (drawn with
        seaborn's lowess).
    formula (str, optional): "y ~ x" (default) or "y ~ poly(x, k)".
    base_size (int, optional): Base font size / figure height driver. Defaults to 10.
    coord_equal (bool, optional): If True, both axes share the same
        scale and limits. Defaults to False.
    all_orders (bool, optional): If True, both (X, Y) and (Y, X)
        orderings are plotted for each pair. Ignored if `combinations`
        is given. Defaults to False.
    title (str, optional): Plot title applied to every panel. Defaults to "".
    combinations (pandas.DataFrame, optional): Two-column frame of
        (x, y) column-name pairs to plot. If None (default), all pairs
        are derived automatically via comparison_combinations.
    str_aes (bool, optional): If True (default), axis labels are
        cleaned via functions_strings.str_aes().

    Returns:
    dict: {"x_y": seaborn.axisgrid.JointGrid or None}, one per pair.
    None when a pair has fewer than 2 complete-case observations.

    Examples:
    >>> plot_scatterplot(df=df_insurance[["age", "bmi", "charges"]], coord_equal=True)
    """
    clean_labels = str_aes
    if method == "glm":  # geom_smooth's gaussian glm draws the same line as lm
        method = "lm"
    if method not in ("lm", "loess", "lowess"):
        raise ValueError(f"method must be 'lm', 'glm' or 'loess' ('gam' and functions are not "
                         f"supported), not {method!r}")
    terms = re.fullmatch(r"y~(?:x|poly\(x,(\d+)\))", re.sub(r"\s", "", formula))
    if terms is None:
        raise ValueError(f"formula must be 'y ~ x' or 'y ~ poly(x, k)', not {formula!r}")
    smoother = {"lowess": True} if method != "lm" else {"order": int(terms.group(1) or 1)}
    if combinations is None:
        combinations = comparison_combinations(df, all_orders=all_orders)
        combinations.columns = ['x', 'y']
    combinations = combinations[combinations.iloc[:, 0] != combinations.iloc[:, 1]]

    plots = {}
    for _, row in combinations.iterrows():
        xcol, ycol = row.iloc[0], row.iloc[1]
        key = f"{xcol}_{ycol}"
        tempdata = df[[xcol, ycol]].dropna()
        if len(tempdata) < 2:
            plots[key] = None
            continue

        x = tempdata[xcol].to_numpy(dtype=float)
        y = tempdata[ycol].to_numpy(dtype=float)
        pearsonr = np.corrcoef(x, y)[0, 1]
        slope, intercept = np.polyfit(x, y, 1)
        degrees = rad2deg(np.arctan(slope))
        if degrees > 180:
            degrees = 360 - degrees

        note = f"Pairwise n = {len(tempdata)}"
        if terms.group(1) is None:  # R's numbers as paste0() prints round()'s results
            note += (f"\nPearson r = {r_number(r_round(pearsonr, 4))}"
                     f"\nExplained Variance = {r_number(r_round(pearsonr ** 2, 4) * 100)}%"
                     f"\ny = {r_number(r_round(slope, 4))}x + {r_number(r_round(intercept, 4))}"
                     f"\nAngle = {r_number(r_round(degrees, 2))} (degrees, in data units)")

        xlabel = _str_aes(xcol) if clean_labels else xcol
        ylabel = _str_aes(ycol) if clean_labels else ycol

        g = sns.jointplot(data=tempdata, x=xcol, y=ycol, kind="reg", height=max(base_size / 1.2, 4),
                          joint_kws={'scatter_kws': {'alpha': 0.3}, **smoother})
        g.ax_joint.set_xlabel(xlabel)
        g.ax_joint.set_ylabel(ylabel)
        g.figure.suptitle(title)
        g.ax_joint.annotate(note, xy=(0.02, -0.3), xycoords='axes fraction',
                             fontsize=max(base_size * 0.6, 6), va='top')

        if x.min() <= 0 <= x.max():
            g.ax_joint.axvline(0, alpha=.5, color='gray')
        if x.min() <= 0 <= x.max():  # rwf tests x's range for the horizontal line too
            g.ax_joint.axhline(0, alpha=.5, color='gray')

        if coord_equal:
            lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
            g.ax_joint.set_xlim(lo, hi)
            g.ax_joint.set_ylim(lo, hi)
            g.ax_joint.set_aspect('equal')

        plots[key] = g

    return plots
##########################################################################################
# R lm() VIEW OF A STATSMODELS FORMULA MODEL (internal)
##########################################################################################
def _r_spelling(text):
    """A patsy formula or term in R's spelling: I(age ** 2) -> I(age^2), np.log(x) -> log(x)."""
    text = re.sub(r"\s*\*\*\s*", "^", text)
    return re.sub(r"\b(?:np|numpy)\.(log|log10|log2|log1p|exp|sqrt|abs)\(", r"\1(", text)


def _r_column_name(name):
    """R's coefficient name of a patsy column: Intercept -> (Intercept), smoker[T.yes] -> smokeryes."""
    if name == "Intercept":
        return "(Intercept)"
    return re.sub(r"\[(?:T\.)?([^\]]*)\]", r"\1", _r_spelling(name))


def _data_frame_names(names, prefix):
    """
    Column names R's data.frame(..., <prefix> = m) gives the columns of a matrix or data frame m,
    as dfbeta = dfbeta(model) or variable = model$model: "<prefix>.<name>", or the bare name when
    m has one column (a one-column matrix or data frame keeps its name).
    """
    if len(names) == 1:
        return list(names)
    return [f"{prefix}.{name}" for name in names]


def _factor_variables(code, columns):
    """The data columns a patsy factor reads, as R's all.vars(): "I(age ** 2)" -> ["age"]."""
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError:
        return [code]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in columns:
            found.append(node.id)
        elif (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Q" and node.args
              and isinstance(node.args[0], ast.Constant) and node.args[0].value in columns):
            found.append(node.args[0].value)
    return list(dict.fromkeys(found)) or [code]


def _design_info(model):
    """patsy DesignInfo of a statsmodels formula fit or model, such as MANOVA (data.model_spec from
    statsmodels 0.15, design_info before)."""
    data = getattr(model, "model", model).data
    return getattr(data, "model_spec", None) or data.design_info


def _r_terms(formula):
    """patsy terms of a formula in R's order: by degree, then by appearance in the formula."""
    return sorted(ModelDesc.from_formula(formula).rhs_termlist, key=lambda term: len(term.factors))


def _deparse_formula(formula):
    """R's deparse() spacing of a formula: spaces around ~ + - * / and after commas, none around : and ^."""
    text = re.sub(r"\s+", "", _r_spelling(formula))
    out = []
    for k, char in enumerate(text):
        previous = text[k - 1] if k else ""
        if char in "~+*/" or (char == "-" and previous not in ("", "~", "+", "*", "/", "(", ",", "-")):
            out.append(f" {char} ")
        elif char == ",":
            out.append(", ")
        else:
            out.append(char)
    return "".join(out).strip()


def _data_name(frame):
    """Name of the variable holding the model's data in a calling frame (R's model$call$data), else "data"."""
    caller = inspect.currentframe().f_back.f_back  # skip this helper and report_regression
    try:
        while caller is not None:
            for name, value in {**caller.f_globals, **caller.f_locals}.items():
                if value is frame and not name.startswith("_"):
                    return name
            caller = caller.f_back
    finally:
        del caller
    return "data"


def _r_lm(model):
    """
    The fitted statsmodels formula OLS model as R's lm() would hold it: the
    model-matrix columns in R's term order with R's coefficient names (refit,
    so every statsmodels result comes out in R's order), lm's assign vector
    and its QR effects (Householder QR, as LINPACK's dqrdc2 used by lm).
    A weighted model (smf.wls, or smf.gls with sigma) is refused, as rwf
    stops on lm(weights = ).
    """
    weights = getattr(model.model, "weights", None)
    whitened = getattr(model.model, "wexog", None)  # the design a GLS sigma has transformed
    if ((weights is not None and not np.all(np.asarray(weights) == 1))
            or (whitened is not None and not np.array_equal(whitened, model.model.exog))):
        raise ValueError("weighted models are not supported")
    design_info = _design_info(model)
    terms = _r_terms(model.model.formula)
    columns, assign, labels = [], [], []
    for k, term in enumerate(terms):
        piece = design_info.term_slices[term]
        columns.extend(range(piece.start, piece.stop))
        assign.extend([k] * (piece.stop - piece.start))
        labels.append(_r_spelling(term.name()))
    exog = np.asarray(model.model.exog)[:, columns]
    names = [_r_column_name(design_info.column_names[c]) for c in columns]
    rows = model.model.data.row_labels
    endog = pd.Series(np.asarray(model.model.endog), index=rows, name=model.model.endog_names)
    fit = sm.OLS(endog, pd.DataFrame(exog, index=rows, columns=names)).fit()
    q, _ = np.linalg.qr(exog, mode="complete")
    has_intercept = bool(terms) and len(terms[0].factors) == 0
    return {"fit": fit, "assign": np.array(assign), "labels": labels, "effects": q.T @ endog.to_numpy(),
            "has_intercept": has_intercept, "formula": model.model.formula}


def _anova_lm(lm):
    """R's anova(lm): sequential sums of squares from the QR effects of each term."""
    fit, assign = lm["fit"], lm["assign"]
    effects = lm["effects"][:len(assign)]
    rows = []
    start = 1 if lm["has_intercept"] else 0
    df_residual, ss_residual = fit.df_resid, float(np.sum(fit.resid ** 2))
    for k in range(start, len(lm["labels"])):
        df = int(np.sum(assign == k))
        ss = float(np.sum(effects[assign == k] ** 2))
        rows.append([df, ss, ss / df])
    # float even with no term rows (an intercept-only model), or the empty object columns break the F tail
    table = pd.DataFrame(rows, columns=["Df", "Sum Sq", "Mean Sq"], index=lm["labels"][start:], dtype=float)
    table["F value"] = table["Mean Sq"] / (ss_residual / df_residual)
    table["Pr(>F)"] = scipy.stats.f.sf(table["F value"], table["Df"], df_residual)
    residuals = pd.DataFrame([[df_residual, ss_residual, ss_residual / df_residual, np.nan, np.nan]],
                             columns=table.columns, index=["Residuals"])
    return pd.concat([table, residuals])
##########################################################################################
# OUTLIER TEST (internal, mirrors car::outlierTest.lm)
##########################################################################################
def _outlier_test(model, cutoff=0.05, n_max=10):
    """Bonferroni-corrected outlier test on externally studentized residuals, as car::outlierTest.

    With no studentized residual at all (a saturated fit, or one residual df: n = 1, n = 2 with an
    intercept only) the table is empty with ``signif`` False, as car's. With one residual df R's own
    ``rstudent`` is 0 or NaN by the last bit of ``lm.influence`` (0/0 against x/0 in its ``sigma``), so
    R returns, by the data, either that empty table or rows of NA; pwf gives the empty table always.
    """
    rstudent = pd.Series(np.nan, index=model.model.data.row_labels)
    if model.df_resid > 1:  # R's rstudent, NaN for a hat value of 1, as car drops it
        rstudent[:] = r_lm_influence(model.model.exog, model.resid)["rstudent"]
    rstudent = rstudent.dropna()
    n = len(rstudent)
    if n == 0:
        return pd.DataFrame({"rstudent": pd.Series(dtype=float), "p": pd.Series(dtype=float),
                             "bonf.p": pd.Series(dtype=float), "signif": pd.Series(dtype=bool),
                             "cutoff": pd.Series(dtype=float)})
    p = pd.Series(2 * _tdist.sf(np.abs(rstudent), model.df_resid - 1), index=rstudent.index)
    bp = n * p
    order = [i for i in bp.sort_values(kind="stable").index if bp[i] <= cutoff]
    if not order:
        which = rstudent.abs().idxmax()
        return pd.DataFrame({"rstudent": [rstudent[which]], "p": [p[which]], "bonf.p": [bp[which]],
                             "signif": [False], "cutoff": [cutoff]}, index=[which])
    order = order[:n_max]
    return pd.DataFrame({"rstudent": rstudent[order], "p": p[order], "bonf.p": bp[order], "signif": True,
                         "cutoff": cutoff})
##########################################################################################
# DURBIN WATSON TEST (internal, mirrors car::durbinWatsonTest.lm, method="resample")
##########################################################################################
def _sum_in_order(v):
    """The sum of ``v`` (along the first axis of a matrix) added in order in double from 0 on, as the reference BLAS
    adds it: ``np.sum`` adds pairwise, and numpy's ``@`` in an order that changes with the processor."""
    v = np.asarray(v, dtype=float)
    return np.add.accumulate(v)[-1] + 0.0 if len(v) else np.zeros(v.shape[1:])  # + 0.0: -0 is 0, as from 0 on


def _dnrm2(v):
    """Reference BLAS ``dnrm2`` (LAPACK 3.10+) for ordinary magnitudes: sqrt of the sequential sum of squares."""
    return math.sqrt(_sum_in_order(v * v))


def _dqrdc2(x, tol=1e-7):
    """R's ``dqrdc2`` (LINPACK with limited column pivoting): Householder QR of ``x`` (a list of columns).

    Returns ``(qr, qraux, jpvt, k)`` as R's ``lm.fit`` gets them (``qr`` a list of columns, ``k`` = rank), every
    operation in the order of the Fortran code (BLAS level 1 as the reference implementation: sequential sums, no
    fused multiply-add), so the doubles are the same ones R computes with the reference BLAS.
    """
    qr = [np.array(col, dtype=float) for col in x]
    p = len(qr)
    n = len(qr[0]) if p else 0
    jpvt = list(range(p))
    qraux = [_dnrm2(qr[j]) for j in range(p)]
    work1 = list(qraux)
    work2 = [v if v != 0.0 else 1.0 for v in qraux]
    k = p + 1
    for l in range(min(n, p)):
        # cycle negligible columns (norm below tol times the original) to the end
        while l + 1 < k and qraux[l] < work2[l] * tol:
            qr.append(qr.pop(l))
            jpvt.append(jpvt.pop(l))
            qraux.append(qraux.pop(l))
            work1.append(work1.pop(l))
            work2.append(work2.pop(l))
            k -= 1
        if l == n - 1:
            continue
        col = qr[l]
        nrmxl = _dnrm2(col[l:])
        if nrmxl == 0.0:
            continue
        if col[l] != 0.0:
            nrmxl = math.copysign(nrmxl, col[l])
        col[l:] = 1.0 / nrmxl * col[l:]
        col[l] = 1.0 + col[l]
        for j in range(l + 1, p):
            cj = qr[j]
            t = -_sum_in_order(col[l:] * cj[l:]) / col[l]
            cj[l:] = cj[l:] + t * col[l:]
            if qraux[j] != 0.0:
                tt = max(1.0 - (abs(cj[l]) / qraux[j]) ** 2, 0.0)
                if abs(tt) < 1e-6:
                    qraux[j] = _dnrm2(cj[l + 1:])
                    work1[j] = qraux[j]
                else:
                    qraux[j] = qraux[j] * math.sqrt(tt)
        qraux[l] = col[l]
        col[l] = -nrmxl
    return qr, qraux, jpvt, min(k - 1, n)


def _dqrsl(qr, qraux, k, y, transpose=False):
    """LINPACK's ``dqrsl`` with the decomposition of ``_dqrdc2``: ``Q y``, or ``Q'y`` with ``transpose``.

    ``y`` is a vector, or a matrix of which every column is transformed. The operations have the order of the Fortran
    code, as in ``_dqrdc2``, so the doubles are R's with the reference BLAS.
    """
    y = np.array(y, dtype=float)
    reflections = range(min(k, len(y) - 1))
    for j in reflections if transpose else reversed(reflections):
        if qraux[j] != 0.0:
            v = np.array(qr[j][j:])
            v[0] = qraux[j]  # dqrsl puts qraux on the diagonal while it applies the transformation
            v = v.reshape((-1,) + (1,) * (y.ndim - 1))
            t = -_sum_in_order(v * y[j:]) / v[0]
            y[j:] = y[j:] + t * v
    return y


def _lm_residuals_exact(X, Y):
    """Residuals of ``lm.fit(X, Y)`` (one fit per column of ``Y``) as R computes them: ``dqrdc2`` on ``X`` and
    ``dqrsl`` (job 1110) on every column, with the reference BLAS's order of operations.

    The bootstrap of ``car::durbinWatsonTest`` compares DW statistics that are equal up to rounding (a column
    that repeats one residual has residuals of exactly 0 in R, a column that reproduces the observed order has
    the observed DW), so the last bit of every residual decides ``p``; statsmodels' own QR has other last bits.
    Vectorised over the columns of ``Y``; the Householder vectors come from ``_dqrdc2``.
    """
    Y = np.asarray(Y, dtype=float)
    n, reps = Y.shape
    qr, qraux, _, k = _dqrdc2(np.asarray(X, dtype=float).T.tolist())
    if k == 0:
        return Y.copy()
    ju = min(k, n - 1)
    if ju == 0:  # n = 1: R's dqrsl sets the one residual to 0
        return np.zeros_like(Y)

    def column(j):
        v = np.array(qr[j])
        v[j] = qraux[j]  # dqrsl puts qraux on the diagonal while it applies the transformation
        return v

    def apply(j, vec):
        v = column(j)
        acc = np.zeros(reps)
        for i in range(j, n):
            acc = acc + v[i] * vec[i]
        t = -acc / v[j]
        for i in range(j, n):
            vec[i] = vec[i] + t * v[i]

    qty = Y.copy()
    for j in range(ju):
        if qraux[j] != 0.0:
            apply(j, qty)
    rsd = np.zeros_like(Y)
    rsd[k:] = qty[k:]
    for j in range(ju - 1, -1, -1):
        if qraux[j] != 0.0:
            apply(j, rsd)
    return rsd


def _rsum(a):
    """
    ``sum()`` of R along axis 0: a sequential sum in 80-bit long double (_ldouble, on every
    platform), rounded once to double.
    """
    return np.asarray(_ld.to_double(_ld.seq_sum(_ld.array(a), axis=0)), dtype=float)


# below these sizes the bootstrap statistics are compared at the last bit (see _durbin_watson_test)
_DW_EXACT_MAX_N = 12
_DW_EXACT_MAX_DF = 3
_DW_EXACT_MAX_CELLS = 4000


def _durbin_watson_test(model, reps=1000, alternative="two.sided"):
    """
    Lag-1 Durbin-Watson test with car's default bootstrap p value (residuals
    resampled onto the fitted values, refit, DW recomputed). The p value is
    random, in R as here: the draws are R's (one ``sample(residuals, n * reps,
    replace = TRUE)`` from the session generator, filled column by column), so
    after ``pwf.set_seed(s)`` the p value and the generator state afterwards
    equal R's after ``set.seed(s)``. Without ``pwf.set_seed`` the generator
    seeds itself from the clock, as R does, and p is not reproducible.

    Degenerate fits follow R. One observation gives NA for r, dw and p. A
    saturated fit (as many coefficients as observations) has residuals of
    exactly 0 in R, so r and dw are NaN and p is NA. Whenever one bootstrap
    column has residuals of exactly 0 (every draw the same residual, which
    happens by chance for small n: n = 2 with only an intercept, half of the
    columns), its DW is NaN and R's p is NA. The draw is always made, so the
    generator state afterwards equals R's.

    Last-bit ties. With few residual degrees of freedom (at most 3), or fewer
    than 13 observations, bootstrap columns repeat one residual or reproduce the
    observed order, so their DW equals the observed dw up to rounding and
    ``dw < DW`` (and whether a residual is exactly 0) is decided by the last bit
    of R's residuals. For those fits (``n * p <= 4000``) the residuals are
    computed as R computes them: LINPACK ``dqrdc2``/``dqrsl`` as in ``lm.fit``,
    BLAS level 1 in the order of the reference BLAS, and sums in long double
    as R's ``sum``. R's own p is not stable there: with a fit that has an
    explanatory variable it changes with the BLAS (R with the default OpenBLAS
    and R with the reference BLAS disagree for about a tenth of such fits, and
    for about a half with 1 residual degree of freedom), and changes when the
    data are perturbed by 1e-15; with only an intercept it does not depend on
    the BLAS. pwf reproduces R with the reference BLAS bit for bit; against R
    with another BLAS the p value of those fits can differ, and that
    difference is R's noise, not a bug. The columns of the design matrix are
    taken in statsmodels' order, which can differ from R's term order for
    models with factors; that also moves last bits. Larger fits use numpy's
    least squares, where no tie is decided by the last bit.

    Examples:
    >>> import numpy as np, pandas as pd, statsmodels.formula.api as smf
    >>> import pwf
    >>> d = pd.DataFrame({"x": np.arange(30.0), "y": np.sin(np.arange(30.0)) + np.arange(30.0) / 9})
    >>> pwf.set_seed(1)
    >>> out = _durbin_watson_test(smf.ols("y ~ x", data=d).fit())
    >>> list(out.columns)
    ['dw.r', 'dw.dw', 'dw.p', 'dw.alternative']
    >>> pwf.set_seed(7)  # two observations, an intercept only: R gives p = NA
    >>> bool(np.isnan(_durbin_watson_test(smf.ols("y ~ 1", data=pd.DataFrame({"y": [2.5, 1.1]})).fit())["dw.p"][0]))
    True
    """
    resid = np.asarray(model.resid, dtype=float)
    n = len(resid)
    X = np.asarray(model.model.exog, dtype=float)
    y = np.asarray(model.model.endog, dtype=float)
    mu = np.asarray(model.fittedvalues, dtype=float)
    # car: matrix(sample(residuals, n * reps, replace = TRUE), n, reps): one draw, filled by column
    nan_row = pd.DataFrame({"dw.r": [np.nan], "dw.dw": [np.nan], "dw.p": [np.nan], "dw.alternative": [alternative]})
    exact = X.shape[1] > 0 and n * X.shape[1] <= _DW_EXACT_MAX_CELLS and (
        n <= _DW_EXACT_MAX_N or n - X.shape[1] <= _DW_EXACT_MAX_DF)
    if exact and n >= 1:
        resid = _lm_residuals_exact(X, y[:, None])[:, 0]  # lm.fit's residuals; its fitted values are y - residuals
        mu = y - resid
    idx = get_rng().sample_int(n, n * reps, replace=True) - 1
    if n < 2:
        return nan_row
    if exact:
        sq = _rsum((resid ** 2)[:, None])[0]
        den = sq
        dw = _rsum(((resid[1:] - resid[:-1]) ** 2)[:, None])[0] / den if den != 0.0 else np.nan
        r = _rsum((resid[1:] * resid[:-1])[:, None])[0] / den if den != 0.0 else np.nan
        Y = resid[idx].reshape((n, reps), order="F") + mu[:, None]
        E = _lm_residuals_exact(X, Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            DW = _rsum((E[1:] - E[:-1]) ** 2) / _rsum(E ** 2)
        if np.isnan(dw) or np.isnan(DW).any():  # R: sum(NA) is NA, so p is NA
            return pd.DataFrame({"dw.r": [r], "dw.dw": [dw], "dw.p": [np.nan], "dw.alternative": [alternative]})
    else:
        den = np.sum(resid ** 2)
        # R's residuals of a saturated fit are exactly 0, so its DW is 0/0 = NaN; here they are rounding noise,
        # so a residual sum of squares at rounding level of the response counts as zero
        if den <= 1e-24 * max(np.sum(y ** 2), 1e-300):
            return nan_row
        dw = np.sum(np.diff(resid) ** 2) / den
        r = np.sum(resid[1:] * resid[:-1]) / den
        Y = resid[idx].reshape((n, reps), order="F") + mu[:, None]
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        E = Y - X @ beta
        DW = np.sum(np.diff(E, axis=0) ** 2, axis=0) / np.sum(E ** 2, axis=0)

    less = dw < DW
    greater = dw > DW
    if alternative == "two.sided":
        p0 = np.mean(less)
        p = 2 * min(p0, 1 - p0)
    elif alternative == "positive":
        p = np.mean(greater)
    else:
        p = np.mean(less)
    return pd.DataFrame({"dw.r": [r], "dw.dw": [dw], "dw.p": [p], "dw.alternative": [alternative]})
##########################################################################################
# GVIF PER PREDICTOR (internal, mirrors car::vif(model, type="predictor"))
##########################################################################################
def _vif_predictor(model):
    """
    Generalized VIF per predictor (Fox & Monette 1992), grouping every
    model-matrix column belonging to a term that involves the predictor
    (directly or via any interaction) into one block, predictors in R's
    order. Raises if the model has fewer than 2 terms, as car::vif. When
    every block has one column car returns plain VIFs: a DataFrame with
    the single column "vif" is returned then.
    """
    di = _design_info(model)
    terms = _r_terms(model.model.formula)
    if not terms or terms[0].factors:
        raise ValueError("no intercept: car::vif fails")
    term_names = [term.name() for term in terms if term.factors]
    if len(term_names) < 2:
        raise ValueError("model contains fewer than 2 terms")
    data_columns = set(map(str, model.model.data.frame.columns))
    # as car, a predictor is a variable: I(age ** 2) belongs to age
    term_vars = {t: list(dict.fromkeys(v for factor in t.split(":") for v in _factor_variables(factor, data_columns)))
                 for t in term_names}
    predictors = list(dict.fromkeys(v for t in term_names for v in term_vars[t]))

    X = np.asarray(model.model.exog)
    intercept_slice = di.term_name_slices.get("Intercept")
    cols_no_intercept = [i for i in range(X.shape[1])
                         if not (intercept_slice and intercept_slice.start <= i < intercept_slice.stop)]
    X_ni = X[:, cols_no_intercept]

    term_of_col = [None] * X.shape[1]
    for t in term_names:
        sl = di.term_name_slices[t]
        for i in range(sl.start, sl.stop):
            term_of_col[i] = t
    term_of_col = [term_of_col[i] for i in cols_no_intercept]

    R = np.corrcoef(X_ni, rowvar=False)
    detR = np.linalg.det(R)
    n_cols = X_ni.shape[1]

    rows = []
    for predictor in predictors:
        which_terms = [t for t in term_names if predictor in term_vars[t]]
        related = set()
        for t in which_terms:
            related.update(term_vars[t])
        unrelated = [p for p in predictors if p not in related]
        if unrelated:
            unrelated_terms = {t for t in term_names if any(u in term_vars[t] for u in unrelated)}
            columns = np.array([i for i in range(n_cols) if term_of_col[i] not in unrelated_terms])
            complement = np.array([i for i in range(n_cols) if i not in columns])
            gvif = np.linalg.det(R[np.ix_(columns, columns)]) * np.linalg.det(R[np.ix_(complement, complement)]) / detR
            other_predictors = ", ".join(unrelated)
        else:
            columns = np.arange(n_cols)
            gvif = 1.0
            other_predictors = "--"
        interacts_with = ", ".join(p for p in predictors if p in related - {predictor}) or "--"
        p = len(columns)
        rows.append({"predictor": predictor, "GVIF": gvif, "Df": p, "GVIF^(1/(2*Df))": gvif ** (1 / (2 * p)),
                     "Interacts With": interacts_with, "Other Predictors": other_predictors})

    result = pd.DataFrame(rows).set_index("predictor")
    if (result["Df"] == 1).all():
        return result[["GVIF"]].rename(columns={"GVIF": "vif"})
    return result
##########################################################################################
# REGRESSION
##########################################################################################
def report_regression(model, base_size=10, title="", file=None, w=10, h=10, plot_diagnostics=True):
    """
    Report of a linear regression, as rwf::report_regression: R squared,
    coefficients (standardized, estimates, t tests, confidence intervals),
    the sequential ANOVA, deviance, coefficient covariances, car's outlier
    and Durbin-Watson tests, VIFs, case diagnostics and the call, plus the
    6-panel diagnostic plot; with file, a text log (file.txt), an Excel
    workbook (file.xlsx) and the plot PDF.

    The statsmodels model is viewed as R's lm(): coefficients, ANOVA rows,
    covariances and diagnostics follow R's term order (terms by degree,
    then formula order; patsy puts categorical terms first, which changes
    the sequential ANOVA) and R's coefficient names ((Intercept),
    smokeryes, ...). As in rwf the coefficient table is merged by row
    name, so the intercept, which has no standardized coefficient, comes
    last; vif is filled only when every predictor has one degree of
    freedom (rwf's tolerance = 1 / car::vif fails on car's GVIF table and
    is caught); the effects are lm's QR effects.

    Differences from rwf: the Durbin-Watson p value is a bootstrap (as
    car's) drawn with R's generator (pwf.set_seed, as set.seed in R; unseeded it
    is time-seeded, as R), so it equals R's (for fits with 1 to 3 residual degrees of
    freedom or fewer than 13 observations R's own p depends on the BLAS: see
    _durbin_watson_test); the call names the data by the variable holding it in a calling
    frame ("data" when none is found).

    Parameters:
    model (statsmodels RegressionResultsWrapper): OLS fitted with statsmodels.formula.api.ols(...).fit().
    base_size (int, optional): Base font size of the diagnostic plot. Defaults to 10.
    title (str, optional): Title of the diagnostic plot. Defaults to "".
    file (str, optional): Output filename without extension. Defaults to None.
    w, h (float, optional): PDF page size in inches. Defaults to 10.
    plot_diagnostics (bool, optional): Draw the diagnostic plot. Defaults to True.

    Returns:
    dict: r, coefficients, anova, deviance, variance_covariance,
    outlier_test, durbin_watson, vif, call and diagnostics (DataFrames,
    with rwf's names).

    Examples:
    >>> import statsmodels.formula.api as smf
    >>> import pwf
    >>> pwf.set_seed(1)  # the Durbin-Watson bootstrap draws R's numbers; unseeded it is time-seeded, as R
    >>> model = smf.ols("charges ~ age * bmi + smoker + region", data=df_insurance).fit()
    >>> result = report_regression(model, plot_diagnostics=False)
    >>> result["coefficients"]
    """
    instruction_coefficients = [
        "Unstandardized coefficients (b's) indicate the change in the outcome resulting from a unit change in the predictor",
        "Standardized coefficients (for more than one predictor): the change in the outcome, in standard deviations of the outcome, for a change of one standard deviation in the predictor",
        "t-test checks if coefficients are significantly different from 0. Coefficients of 0 indicate no predictor effects",
        "Significance value for t-test",
    ]
    instruction_anova = [
        "Sequential (type I) F test of each term: the variance it explains beyond the terms listed before it, so the order of the terms matters. A significant F shows that the term adds to the prediction. The F test of the whole model is in summary(model)",
        "Significance value for the F test of the term",
        "Null hypothesis: the term explains no variance beyond the terms before it",
    ]
    instruction_durbin = [
        "Test the assumption of independent errors.\nTest values may vary between 0 and 4.\nValues above 3 and below 1 are problematic.\nValues of 2 are ideal indicating uncorrelated residuals.\n                        "
        "\nA value greater than 2 indicates a negative correlation between adjacent residuals.\nA value less than 2 indicates a positive correlation between adjacent residuals.",
        "Autocorrelation",
        "Durbin-Watson Statistic",
        "Significance value for Durbin-Watson Statistic, from 1000 bootstrap samples (car::durbinWatsonTest), so it changes a little from run to run",
    ]
    instruction_vif = [
        "Variance Inflation Factor VIF indicates whether a predictor has strong linear relationship with other predictors. If the largest VIF is greater than 10 it is problematic Myers(1990).",
        "Tolerance=1/VIF. Tolerance below .1 indicates a serious problem, below .2 a potential problem (Menard, 1995).",
        "Mean VIF: if the average VIF is substantially greater than 1, the regression may be biased (Bowerman & O'Connell, 1990).",
    ]
    lm = _r_lm(model)
    fit = lm["fit"]
    formula = _deparse_formula(lm["formula"])

    if plot_diagnostics:
        # rwf: autoplot(model, which = 1:6, ncol = 2) + labs(title = title, caption = ...) + theme_bw(base_size) +
        # theme(axis.text.x = element_text(angle = 20, hjust = 1)); labs(title = title) replaces every panel's title
        caption = f"{formula}\nobservations={int(fit.nobs)}"
        diagnostics_plot = _autoplot_lm(lm_diagnostics(fit), r_row_names(fit.model.data.row_labels),
                                        factors=model_factors(model),
                                        which=(1, 2, 3, 4, 5, 6), ncol=2, base_size=base_size, caption=caption,
                                        title=title, axis_angle=20)
        report_pdf(diagnostics_plot, file=file, title=title, w=w, h=h, print_plot=(file is None))

    outlier_test = _outlier_test(fit)
    dw = _durbin_watson_test(fit)

    vif = pd.DataFrame()
    try:
        table = _vif_predictor(model)
        if list(table.columns) == ["vif"]:
            values = table["vif"]
            vif = pd.DataFrame({"vif": values, "tolerance": 1 / values, "mean_vif": values.mean()})
    except Exception:
        pass

    # R's rstandard, rstudent, cooks.distance, dffits, hatvalues, covratio and dfbeta
    influence = r_lm_influence(fit.model.exog, fit.resid)
    names = list(fit.params.index)
    rows = fit.model.data.row_labels
    diagnostics = pd.DataFrame({
        "simple_residuals": fit.resid.to_numpy(),
        "standard_residuals": influence["rstandard"],
        "student_residuals": influence["rstudent"],
        "fitted": fit.fittedvalues.to_numpy(),
        "cooks_distance": influence["cooks"],
        "dffits": influence["dffits"],
        "hatvalues": influence["hat"],
        "covariance_ratio": influence["covratio"],
    }, index=rows)
    # R's dfbeta has no column for an aliased (NA) coefficient
    kept_names = [names[j] for j in influence["kept"]]
    dfbeta = pd.DataFrame(influence["dfbeta"], index=rows,
                          columns=_data_frame_names(kept_names, "dfbeta"))
    diagnostics = pd.concat([diagnostics, dfbeta], axis=1)
    diagnostics["effects"] = lm["effects"]

    # standardized coefficients: b * sd(x) / sd(y), with the sd of the coefficient's own model-matrix column
    exog = fit.model.exog
    y_sd = np.std(fit.model.endog, ddof=1)
    standardized = pd.Series({name: fit.params[name] * np.std(exog[:, k], ddof=1) / y_sd
                              for k, name in enumerate(names) if name != "(Intercept)"}, dtype=float)
    summary_table = pd.DataFrame({"Estimate": fit.params, "Std. Error": fit.bse, "t value": fit.tvalues,
                                  "Pr(>|t|)": fit.pvalues})
    # R's confint.lm(): coefficient + se * qt(c(0.025, 0.975), df.residual)
    lower = (1 - 0.95) / 2
    factor = r_qt(np.array([lower, 1 - lower]), fit.df_resid)
    ci = pd.DataFrame(fit.params.to_numpy()[:, None] + np.outer(fit.bse.to_numpy(), factor),
                      index=fit.params.index, columns=["2.5 %", "97.5 %"])
    summary_table = summary_table.join(ci)
    order = list(standardized.index) + [name for name in names if name not in standardized.index]
    model_coefficients = pd.concat([standardized.rename("standardized"), summary_table], axis=1).loc[order]
    model_coefficients = model_coefficients.rename_axis("Row.names").reset_index()

    result = {
        "r": pd.DataFrame({"r_squared": [fit.rsquared], "adjusted_r_squared": [fit.rsquared_adj]}),
        "coefficients": model_coefficients,
        "anova": _anova_lm(lm),
        "deviance": pd.DataFrame({"deviance": [fit.ssr]}),
        "variance_covariance": fit.cov_params(),
        "outlier_test": outlier_test,
        "durbin_watson": dw,
        "vif": vif,
        "call": pd.DataFrame({"call": [f"lm({formula},data={_data_name(model.model.data.frame)})"]}),
        "diagnostics": diagnostics,
    }

    log_buffer = io.StringIO()
    with contextlib.redirect_stdout(log_buffer):
        output_separator("Summary", output=fit.summary())
        output_separator("Coefficients", output=result["coefficients"], instruction=instruction_coefficients)
        output_separator("ANOVA", output=result["anova"], instruction=instruction_anova)
        output_separator("Deviance", output=result["deviance"])
        output_separator("Outliers", output=result["outlier_test"])
        output_separator("Durbin Watson", output=result["durbin_watson"], instruction=instruction_durbin)
        if len(vif) > 0:
            output_separator("MULTICOLLINEARITY", output=result["vif"], instruction=instruction_vif)
        output_separator("CALL", output=result["call"])
    write_txt(log_buffer.getvalue(), file=file)

    if file is not None:
        try:
            from .functions_excel import excel_critical_value
        except ImportError:
            from functions_excel import excel_critical_value
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            excel_critical_value(result["r"], writer, sheet="r")
            excel_critical_value(
                result["coefficients"], writer, sheet="Coefficients",
                comment={"Estimate": instruction_coefficients[0], "standardized": instruction_coefficients[1],
                          "t value": instruction_coefficients[2], "Pr(>|t|)": instruction_coefficients[3],
                          "Std. Error": "Standard Error of Estimates",
                          "2.5 %": "Lower bound of the 95% confidence interval of the unstandardized Estimate",
                          "97.5 %": "Upper bound of the 95% confidence interval of the unstandardized Estimate"},
                critical={"Pr(>|t|)": "<0.05"})
            # rwf's sheets: names are row names, R's titles
            excel_critical_value(
                result["anova"], writer, sheet="ANOVA", title=instruction_anova[2],
                comment={"F value": instruction_anova[0], "Pr(>F)": instruction_anova[1]},
                critical={"Pr(>F)": "<0.05"})
            excel_critical_value(result["variance_covariance"], writer, sheet="Variance Covariance")
            outliers = result["outlier_test"].copy()
            if isinstance(model.model.data.row_labels, pd.RangeIndex):
                outliers.index = outliers.index + 1  # R's row names count from 1
            excel_critical_value(outliers, writer, sheet="Outliers")
            excel_critical_value(result["durbin_watson"], writer, sheet="Durbin Watson", title=instruction_durbin[0],
                                 comment={"dw.r": instruction_durbin[1], "dw.dw": instruction_durbin[2],
                                          "dw.p": instruction_durbin[3], "dw.alternative": "Alternative hypothesis"})
            if len(vif) > 0:
                # rwf's VIF table has no row names (car's values come unnamed): its sheet shows 1, 2, ...
                excel_critical_value(result["vif"].reset_index(drop=True), writer, sheet="VIF",
                                     title=", ".join(instruction_vif),
                                     comment={"vif": instruction_vif[0], "tolerance": instruction_vif[1],
                                              "mean_vif": instruction_vif[2]})
            excel_critical_value(
                result["diagnostics"], writer, sheet="Diagnostics",
                comment={"standard_residuals": "Standardized residuals are z scores: in a correct model about 5% of cases lie beyond +-1.96, 1% beyond +-2.58 and 0.1% beyond +-3.29. Values beyond +-1.96 are highlighted, but they are a concern only when many more than 5% of cases lie there; values beyond +-3.29 are outliers (Field et al., 2012)",
                          "student_residuals": "Studentized residuals indicate the ability of the model to "
                                               "predict that case. They follow a t distribution",
                          "cooks_distance": "Cook's distance measures the influence of a case on the model as a whole: its residual and leverage combined. Values > 1 are a concern (Cook and Weisberg, 1982).",
                          "hatvalues": "Hat values indicate leverage. The average leverage is p/n, with p the number of coefficients (the intercept included) and n the number of cases; with an intercept, values lie between 1/n and 1. Hoaglin and Welsch (1978) recommend investigating cases with values greater than twice the average (2p/n), Stevens (2002) greater than three times the average (3p/n)",
                          "dffits": "DFFITS: the change in the predicted value of a case when the case is left out of the model fit, in standard errors"},
                critical={"standard_residuals": ["<-1.96", ">1.96"], "cooks_distance": ">1"})
            excel_critical_value(result["call"], writer, sheet="Call")
    return result
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    from pwf.datasets import load_dataset
    import matplotlib
    matplotlib.use("Agg")
    import os

    df_insurance = load_dataset("insurance")

    print("=" * 80, "\nplot_scatterplot\n", "=" * 80, sep="")
    plots = plot_scatterplot(df_insurance[["age", "bmi", "charges"]], coord_equal=False)
    print("keys:", list(plots.keys()))
    plots["age_charges"].figure.savefig("plot_scatterplot_age_charges.png")
    print("saved plot_scatterplot_age_charges.png")

    print("\n" + "=" * 80, "\nreport_regression\n", "=" * 80, sep="")
    import statsmodels.formula.api as smf
    model = smf.ols("charges ~ age * bmi + smoker + region", data=df_insurance).fit()
    res = report_regression(model=model, plot_diagnostics=False)
    for key in ["r", "coefficients", "anova", "durbin_watson", "vif", "call"]:
        print(f"\n{key}:\n", res[key])
