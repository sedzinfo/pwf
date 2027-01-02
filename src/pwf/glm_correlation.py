# -*- coding: utf-8 -*-
"""
Python port of R rwf::GLM_CORRELATION.R.

tetrachoric, polychoric, polyserial and biserial are native ports of
the psych functions of the same names (tests/test_glm_correlation.py
compares them with psych); the bivariate normal probabilities use Genz's
algorithm (as mnormt::sadmvn) and the likelihood is maximized with a port
of R's optimize() (_rcompat.r_optimize), as psych does, so values agree
with psych to about 1e-11.
report_choric_serial matches rwf, including its default type
"tetrachoric".

report_correlation matches rwf on a native port of psych::corr.test
(corr_test), with R's p.adjust and abbreviate (in _rcompat).
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import inspect
import os
import warnings

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats
from plotnine import (
    ggplot, aes, geom_tile, geom_text, theme,
    element_text, element_blank, labs, geom_point, geom_line, lims,
)

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import gg_linewidth, gg_point, theme_bw
except ImportError:
    from _rcompat import gg_linewidth, gg_point, theme_bw

try:
    from . import _ldouble as _ld  # R's long double on every platform
    from ._rcompat import (gg_text_size, r_abbreviate, r_cov, r_label, r_make_names, r_optimize,
                           r_p_adjust, r_round, r_match_alternative, r_qt, r_scale_fill_gradient2)
    from .functions import change_data_type
    from .functions_matrix import matrix_triangle
    from .functions_plot import plot_multiplot, report_pdf
    from .glm_linear_regression import plot_scatterplot
except ImportError:
    import _ldouble as _ld
    from _rcompat import (gg_text_size, r_abbreviate, r_cov, r_label, r_make_names, r_optimize,
                          r_p_adjust, r_round, r_match_alternative, r_qt, r_scale_fill_gradient2)
    from functions import change_data_type
    from functions_matrix import matrix_triangle
    from functions_plot import plot_multiplot, report_pdf
    from glm_linear_regression import plot_scatterplot
##########################################################################################
# CORRELATION MATRIX PLOT
##########################################################################################
def plot_corrplot(mydata, title="", base_size=10, fill_limits=(-1, 0, 1)):
    """
    Correlation matrix heatmap: the upper triangle of a symmetric matrix and
    every cell of any other, such as the x-by-y tables of
    report_choric_serial; values annotated, diverging fill scale.

    Parameters:
    mydata (array-like or pandas.DataFrame): Correlation matrix, or a table
        of the correlations between two sets of variables.
    title (str, optional): Plot title. Defaults to "".
    base_size (int, optional): Base font size for theme_bw(). Defaults to 10.
    fill_limits (tuple, optional): (low, mid, high) values for the fill
        scale. Defaults to (-1, 0, 1).

    Returns:
    plotnine.ggplot

    Examples:
    >>> plot_corrplot(df_insurance.select_dtypes("number").corr(), title="Correlation")
    """
    # R's round(): -0.235 -> -0.23 (pandas' round gives -0.24)
    if not isinstance(mydata, pd.DataFrame):  # R's melt() numbers unnamed rows and columns from 1
        mydata = pd.DataFrame(mydata)
        mydata.index, mydata.columns = mydata.index + 1, mydata.columns + 1
    mydata = mydata.apply(lambda column: column.map(lambda v: r_round(v, 2)))
    cells = mydata.to_numpy(dtype=float)
    # a symmetric matrix holds each correlation twice; a table of x by y variables holds each once
    # (R's isSymmetric(): square, the same row and column names, the same values)
    symmetric = (cells.shape[0] == cells.shape[1] and list(mydata.index) == list(mydata.columns)
                 and np.array_equal(cells, cells.T, equal_nan=True))
    if symmetric:
        cells = matrix_triangle(cells, off_diagonal=np.nan, diagonal=None, type="upper")
    upper_df = pd.DataFrame(cells, index=mydata.index, columns=mydata.columns)

    melted = (upper_df.reset_index()
              .melt(id_vars='index', var_name='var2', value_name='value')
              .rename(columns={'index': 'var1'})
              .dropna(subset=['value']))
    melted['var1'] = pd.Categorical(melted['var1'], categories=list(mydata.index), ordered=True)
    melted['var2'] = pd.Categorical(melted['var2'], categories=list(mydata.columns), ordered=True)
    melted['label'] = melted['value'].map(r_label)  # ggplot2 writes numeric labels with as.character(): 1, not 1.0

    p = (ggplot(melted, aes(x='var2', y='var1', fill='value'))
         + geom_tile(color='white', size=gg_linewidth(0.4 * base_size / 22))  # ggplot2 4: theme's
         # ggplot2's colors (interpolated in Lab), not plotnine's
         + r_scale_fill_gradient2(midpoint=fill_limits[1], limits=(fill_limits[0], fill_limits[2]))
         + geom_text(aes(x='var2', y='var1', label='label'), color='black', size=gg_text_size(base_size / 4))
         + theme_bw(base_size=base_size)
         + theme(axis_text_x=element_text(rotation=45, hjust=1),
                 axis_title_x=element_blank(),
                 axis_title_y=element_blank(),
                 panel_grid_major=element_blank(),
                 panel_grid_minor=element_blank(),
                 panel_border=element_blank(),
                 panel_background=element_blank(),
                 legend_position='none')
         + labs(title=title))
    return p
##########################################################################################
# POWER
##########################################################################################
_PWR_METHOD = "approximate correlation power calculation (arctangh transformation)"  # pwr's spelling


def _pwr_alternative(alternative):
    """R's alternative names; "two-sided" (scipy's spelling) is accepted for "two.sided"."""
    alternative = {"two-sided": "two.sided"}.get(alternative, alternative)
    return r_match_alternative(alternative)


def _pwr_r_test(n, r, sig_level=0.05, alternative="two.sided"):
    """
    pwr::pwr.r.test's power and the r it reports: the critical r of the t test
    with n - 2 df, and atanh(r) + r / (2(n - 1)) as r's Fisher z. A two-sided
    test uses |r|, and "less" negates r (pwr reports the negated r).
    """
    alternative = _pwr_alternative(alternative)
    r = abs(r) if alternative == "two.sided" else -r if alternative == "less" else r
    tail = sig_level / 2 if alternative == "two.sided" else sig_level
    t = r_qt(tail, n - 2, lower_tail=False)
    if abs(r) > 1:  # R's atanh() of |r| > 1 (Inf included) is NaN, with a warning
        warnings.warn("NaNs produced", RuntimeWarning, stacklevel=2)
    with np.errstate(divide="ignore", invalid="ignore"):  # atanh(1) is Inf, without a warning
        zr = np.arctanh(r) + r / (2 * (n - 1))
    zrc = np.arctanh(np.sqrt(t ** 2 / (t ** 2 + n - 2)))
    power = scipy.stats.norm.cdf((zr - zrc) * np.sqrt(n - 3))
    if alternative == "two.sided":
        power += scipy.stats.norm.cdf((-zr - zrc) * np.sqrt(n - 3))
    return power, r


def compute_power_r(n=100, r=None, sig_level=0.05, alternative="two.sided", title="", base_size=10):
    """
    Compute and plot a statistical power curve for a correlation test,
    across sample sizes 10..n.

    Parameters:
    n (int, optional): Maximum sample size, at least 4; the sizes are R's 10:n, which counts
        down when n < 10. Defaults to 100.
    r (float): Correlation coefficient to power against.
    sig_level (float, optional): Alpha (Type I error rate). Defaults to 0.05.
    alternative (str, optional): "two.sided" (default), "less" or "greater", as R's.
    title (str, optional): Plot title. Defaults to "".
    base_size (int, optional): Base font size. Defaults to 10.

    Returns:
    dict: {'plot': plotnine.ggplot, 'power_table': pandas.DataFrame}; the column p
    of power_table holds the alpha (sig_level), not a p value. As
    pwr::pwr.r.test, the table's r is |r| for a two-sided test and -r for
    "less".

    Examples:
    >>> compute_power_r(n=100, r=.5, sig_level=.05, alternative="two.sided")
    """
    alternative = _pwr_alternative(alternative)
    if np.ceil(n) < 4:  # pwr::pwr.r.test stops at the first n of 10:n below 4
        raise ValueError("number of observations must be at least 4")
    # R's 10:n: whole numbers from 10 towards n, counting down when n < 10 (10:8.5 is 10, 9)
    sizes = range(10, int(np.floor(n)) + 1) if n >= 10 else range(10, int(np.ceil(n)) - 1, -1)
    rows = []
    for i in sizes:
        power, reported_r = _pwr_r_test(i, r, sig_level, alternative)
        rows.append({'n': i, 'r': reported_r, 'p': sig_level, 'power': power, 'alternative': alternative,
                     'method': _PWR_METHOD})
    df_power = pd.DataFrame(rows)

    plot = (ggplot(df_power, aes(x='n', y='power'))
            + geom_point(alpha=1, **gg_point(base_size))  # ggplot2 4: sizes from the theme
            + geom_line(size=gg_linewidth(base_size / 22))
            + labs(x="Observations", y="Power", title=title,
                   caption=f"r power curve: r = {r_label(r_round(r, 2))}, alpha = {r_label(sig_level)}, "
                           f"alternative = {df_power['alternative'].iloc[0]}")
            + lims(y=(0, 1))
            + theme_bw(base_size=base_size))
    return {'plot': plot, 'power_table': df_power}


def _abs_r_summary(name, values):
    """
    R's min, max, mean or median of the absolute r's with na.rm = TRUE. With no r's (a 1 x 1
    matrix) min is Inf and max -Inf, each with R's warning, mean NaN and median NA (NaN here).
    """
    if values.size:
        summary = {"Min": np.min, "Max": np.max, "Mean": np.mean, "Median": np.median}[name]
        return float(summary(values))
    if name in ("Min", "Max"):
        bound = np.inf if name == "Min" else -np.inf
        warnings.warn(f"no non-missing arguments to {name.lower()}; returning {r_label(bound)}",
                      RuntimeWarning, stacklevel=3)
        return bound
    return np.nan


def compute_power_r_matrix(m, *args, **kwargs):
    """
    Compute power curves for the min/max/mean/median absolute
    correlation in a correlation matrix.

    Parameters:
    m (array-like): Correlation matrix (diagonal is ignored).
    *args, **kwargs: Forwarded to compute_power_r (e.g. n, sig_level, alternative); as in R,
        the first positional one is n.

    Returns:
    dict: {'plot': list with one matplotlib Figure, the four curves on a
    page (via plot_multiplot), 'power_table': combined pandas.DataFrame}.

    Examples:
    >>> compute_power_r_matrix(m=df_insurance.select_dtypes("number").corr().to_numpy(), n=100)
    """
    m = np.array(m, dtype=float)
    np.fill_diagonal(m, np.nan)
    abs_m = np.abs(m)
    values = abs_m[~np.isnan(abs_m)]

    tables = {}
    for name in ["Min", "Max", "Mean", "Median"]:
        tables[name] = compute_power_r(*args, r=_abs_r_summary(name, values),
                                       title=f"{name} absolute r in Correlation Matrix", **kwargs)
    minimum, maximum, mean_, median_ = tables.values()

    df_power = pd.concat([minimum['power_table'], maximum['power_table'],
                           mean_['power_table'], median_['power_table']], ignore_index=True)
    plot = plot_multiplot(minimum['plot'], maximum['plot'], mean_['plot'], median_['plot'])
    return {'plot': plot, 'power_table': df_power}
##########################################################################################
# CORRELATION MATRIX
##########################################################################################
def _r_cor(x, y, use, method):
    """
    R's cor(x, y, use, method), or cor(x, use, method) when y is None, to the last bit: Pearson
    is cov.c (r_cov); spearman and kendall with use "complete" rank the complete rows and call
    cov.c, and with use "pairwise" rank each pair's complete cases and call cov.c on the two
    vectors (use "all.obs"), as stats::cor does.
    """
    x_values = x.to_numpy(dtype=float)
    y_values = None if y is None else y.to_numpy(dtype=float)
    kendall = method == "kendall"
    if method == "pearson":
        return r_cov(x_values, y_values, use=use, cor=True)
    if use == "complete":
        rows = ~np.isnan(x_values).any(axis=1)
        if y_values is not None:
            rows &= ~np.isnan(y_values).any(axis=1)
            y_values = scipy.stats.rankdata(y_values[rows], axis=0)
        x_values = scipy.stats.rankdata(x_values[rows], axis=0)
        return r_cov(x_values, y_values, use="complete", cor=True, kendall=kendall)
    other = x_values if y_values is None else y_values
    r = np.full((x_values.shape[1], other.shape[1]), np.nan)
    for i in range(x_values.shape[1]):
        for j in range(i + 1 if y_values is None else other.shape[1]):
            a, b = x_values[:, i], other[:, j]
            keep = ~(np.isnan(a) | np.isnan(b))
            if keep.any():
                a, b = scipy.stats.rankdata(a[keep]), scipy.stats.rankdata(b[keep])
                r[i, j] = r_cov(a, b, use="complete", cor=True, kendall=kendall)[0, 0]
            if y_values is None:
                r[j, i] = r[i, j]
    return r


def _fisherz(r):
    with np.errstate(divide="ignore"):
        return 0.5 * np.log((1 + r) / (1 - r))


def _fisherz2r(z):
    return (np.exp(2 * z) - 1) / (1 + np.exp(2 * z))


def _lower_tri(shape, diag=False):
    rows, columns = np.indices(shape)
    return rows > columns if not diag else rows >= columns


def _column_major(matrix, mask):
    """matrix[mask] in R's (column-major) order."""
    return matrix.T[mask.T]


def corr_test(x, y=None, use="pairwise", method="pearson", adjust="holm", alpha=0.05, ci=True, minlength=5):
    """
    Correlations with their t tests, as psych::corr.test(x, y, use, method,
    adjust, alpha, ci) with normal = TRUE.

    r is R's cor (pairwise or complete cases; spearman ranks and kendall's
    tau-b are computed on each pair's complete cases); n counts each pair's
    complete cases and becomes one number when they are all equal or use is
    "complete" (psych then takes the smallest pairwise count). For every r,
    t = r * sqrt(n - 2) / sqrt(1 - r^2), p is its two-sided t probability
    and se = sqrt((1 - r^2) / (n - 2)). Without y the upper triangle of p
    holds the p values adjusted by p.adjust(adjust); with y the adjusted
    values are in p_adj. The confidence intervals use Fisher's z; their
    adjusted bounds use alpha / (2 * number of correlations), or for holm
    alpha / (2 * rank of |z|).

    Parameters:
    x (pandas.DataFrame): Numeric variables.
    y (pandas.DataFrame, optional): Second set of variables. Defaults to None.
    use (str, optional): "pairwise" (default) or "complete".
    method (str, optional): "pearson" (default), "spearman" or "kendall".
    adjust (str, optional): p.adjust method. Defaults to "holm".
    alpha (float, optional): Confidence interval alpha. Defaults to 0.05.
    ci (bool, optional): Compute confidence intervals. Defaults to True.
    minlength (int, optional): Length of the abbreviated names of the CI rows. Defaults to 5.

    Returns:
    dict: r, n, t, p, p_adj, se (DataFrames, or n a number), sef, ci, ci2 and ci_adj (DataFrames), sym, adjust.

    Examples:
    >>> corr_test(df_insurance[["age", "bmi", "charges"]])["ci"]
    """
    x = pd.DataFrame(x).apply(pd.to_numeric, errors="coerce")
    sym = y is None
    y = x if sym else pd.DataFrame(y).apply(pd.to_numeric, errors="coerce")
    r = _r_cor(x, None if sym else y, use, method)
    n = (x.notna().to_numpy(int).T @ y.notna().to_numpy(int)).astype(float)
    if use == "complete" or n.min() == n.max():
        n = float(n.min())
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        p = 2 * scipy.stats.t.sf(np.abs(t), n - 2)
        se = np.sqrt((1 - r * r) / (n - 2))
    p = np.minimum(p, 1)
    pa = p.copy()
    if adjust != "none":
        if sym:
            transposed = p.T.copy()
            pa = r_p_adjust(transposed[_lower_tri(p.shape)], adjust)  # p[upper.tri(p)], column-major
            transposed[_lower_tri(p.shape)] = pa
            p = transposed.T
        else:
            pa = r_p_adjust(p.T.ravel(), adjust).reshape(p.T.shape).T
    names_x, names_y = list(x.columns), list(y.columns)

    def frame(values):
        return pd.DataFrame(values, index=names_x, columns=names_y)

    result = {"r": frame(r), "n": n if np.isscalar(n) else frame(n), "t": frame(t), "p": frame(p),
              "p_adj": pa if sym and adjust != "none" else frame(pa), "se": frame(se), "sef": None,
              "adjust": adjust, "sym": sym, "ci": None, "ci2": None, "ci_adj": None}
    if not ci:
        return result
    if np.min(n) < 4:
        warnings.warn("Number of subjects must be greater than 3 to find confidence intervals.")
    abbreviated_rows = r_abbreviate(names_x, minlength)
    abbreviated_columns = r_abbreviate(names_y, minlength)
    if sym:
        lower = _lower_tri(r.shape)
        z = _fisherz(_column_major(r, lower))
        ncors = len(names_x) * (len(names_x) - 1) / 2
        if adjust != "holm":
            dif_corrected = scipy.stats.norm.ppf(1 - alpha / (2 * ncors))
        else:
            rank = np.empty(len(z))
            rank[np.argsort(np.abs(z), kind="stable")] = np.arange(1, len(z) + 1)
            dif_corrected = scipy.stats.norm.ppf(1 - alpha / (2 * rank))
        dif = scipy.stats.norm.ppf(1 - alpha / 2)
        sef = 1 / np.sqrt((_column_major(n, lower) if not np.isscalar(n) else n) - 3)
        labels = [f"{abbreviated_columns[i]}-{abbreviated_rows[j]}"
                  for i in range(len(names_x) - 1) for j in range(i + 1, len(names_x))]
        p_lower = _column_major(p, lower)
        p_adjusted = _column_major(p.T, lower)
        r_lower = _column_major(r, lower)
        result["ci"] = pd.DataFrame({"lower": _fisherz2r(z - dif * sef), "r": r_lower,
                                     "upper": _fisherz2r(z + dif * sef), "p": p_lower}, index=labels)
        result["ci2"] = result["ci"].assign(**{"p.adj": p_adjusted})
        result["ci_adj"] = pd.DataFrame({"lower.adj": _fisherz2r(z - dif_corrected * sef),
                                         "upper.adj": _fisherz2r(z + dif_corrected * sef)}, index=labels)
    else:
        z = _fisherz(r.T.ravel())
        if adjust != "holm":
            dif_corrected = scipy.stats.norm.ppf(1 - (alpha / 2) / (len(names_x) * len(names_y)))
        else:
            rank = np.empty(len(z))
            rank[np.argsort(np.abs(z), kind="stable")] = np.arange(1, len(z) + 1)
            dif_corrected = scipy.stats.norm.ppf(1 - (alpha / 2) / rank)
        dif = scipy.stats.norm.ppf(1 - alpha / 2)
        sef = 1 / np.sqrt((n.T.ravel() if not np.isscalar(n) else n) - 3)
        labels = [f"{abbreviated_rows[j]}-{abbreviated_columns[i]}"
                  for i in range(len(names_y)) for j in range(len(names_x))]
        r_vector = r.T.ravel()
        result["ci"] = pd.DataFrame({"lower": _fisherz2r(z - dif * sef), "r": r_vector,
                                     "upper": _fisherz2r(z + dif * sef), "p": p.T.ravel()}, index=labels)
        result["ci2"] = result["ci"].assign(pa=pa.T.ravel())
        result["ci_adj"] = pd.DataFrame({"lower.adj": _fisherz2r(z - dif_corrected * sef), "r": r_vector,
                                         "upper.adj": _fisherz2r(z + dif_corrected * sef)}, index=labels)
    result["sef"] = sef
    return result


def _rwf_lower(matrix):
    """rwf's matrix_triangle(m, off_diagonal = NA, diagonal = NA, type = "lower")."""
    values = np.array(matrix, dtype=float)
    values[~_lower_tri(values.shape, diag=True)] = np.nan
    np.fill_diagonal(values, np.nan)
    return values


def report_correlation(x, y=None, use="pairwise", method="pearson", adjust="holm", alpha=.05, ci=True,
                       file=None, w=10, h=10, base_size=20, scatterplot=True):
    """
    Correlation report, as rwf::report_correlation: psych::corr.test
    (ported as corr_test) shown as lower triangles of r, r squared, p,
    adjusted p, t, n and se, the confidence intervals, a corrplot, and
    optionally the scatterplots of every pair; with file, an Excel
    workbook (sheets r, r_squared, p, p_adjusted, t, N, SE, CI, Call) and
    the PDFs file_corrplot.pdf and file_scatterplot.pdf.

    The matrices keep the variable names as their index and, as R's
    data.frame, syntactic names (make.names) as columns. When n is the
    same for every pair n_lower is a one-cell DataFrame with column "n",
    as in rwf. With y the correlations of x with y are reported; as in
    rwf, x and y must then have the same number of columns.

    Parameters:
    x (pandas.DataFrame): Data to correlate (non-numeric columns are made numeric).
    y (pandas.DataFrame, optional): Second set of variables. Defaults to None.
    use (str, optional): "pairwise" (default) or "complete".
    method (str, optional): "pearson" (default), "spearman" or "kendall".
    adjust (str, optional): p.adjust method for the adjusted p values. Defaults to "holm".
    alpha (float, optional): Confidence interval alpha. Defaults to 0.05.
    ci (bool, optional): Compute confidence intervals. Defaults to True.
    file (str, optional): Output filename without extension. Defaults to None.
    w, h (float, optional): PDF page size in inches. Defaults to 10.
    base_size (int, optional): Base font size of the plots. Defaults to 20.
    scatterplot (bool, optional): Also plot every pair. Defaults to True.

    Returns:
    dict: r_lower, r_squared_lower, p_lower, p_lower_adjusted, t_lower,
    n_lower, se_lower (DataFrames), ci (the CI table with its adjusted
    bounds, rows named by abbreviated variable pairs) and call (the
    arguments).

    Examples:
    >>> report_correlation(x=df_insurance[["age", "bmi", "charges"]], scatterplot=False)
    """
    x = pd.DataFrame(x)
    if not all(pd.api.types.is_numeric_dtype(x[c]) for c in x.columns):
        x = change_data_type(x, type="numeric")
    result = corr_test(x, y, use, method, adjust, alpha, ci)
    rows = list(result["r"].index)
    columns = r_make_names(result["r"].columns)

    def frame(values):
        return pd.DataFrame(values, index=rows, columns=columns)

    if np.isscalar(result["n"]):
        n_lower = pd.DataFrame({"n": [result["n"]]})
    else:
        n_lower = frame(_rwf_lower(result["n"]))
    p = result["p"].to_numpy(dtype=float)
    if p.shape[0] != p.shape[1]:
        raise ValueError("length of 'dimnames' [1] not equal to array extent (rwf needs as many y as x columns)")
    # rwf: symmetric_matrix(matrix_triangle(p, type = "upper"), duplicate = "upper") mirrors the adjusted upper
    # triangle into the lower one
    p_adjusted = p.T
    p_adjusted_lower = frame(_rwf_lower(p_adjusted))
    if y is not None:  # symmetric_matrix() names the rows after the columns (y)
        p_adjusted_lower.index = list(result["p"].columns)
    r = result["r"].to_numpy(dtype=float)
    ci_table = pd.concat([result["ci"], result["ci_adj"]], axis=1) if ci else pd.DataFrame()
    if ci:
        ci_table.columns = r_make_names(ci_table.columns)
    correlation_result = {
        "r_lower": frame(_rwf_lower(r)), "r_squared_lower": frame(_rwf_lower(r * r)), "p_lower": frame(_rwf_lower(p)),
        "p_lower_adjusted": p_adjusted_lower, "t_lower": frame(_rwf_lower(result["t"])),
        "n_lower": n_lower, "se_lower": frame(_rwf_lower(result["se"])), "ci": ci_table,
        "call": pd.DataFrame({"function_arguments": ["Use", "Method", "Adjustment for Probability values", "Alpha",
                                                     "Confidence Interval"],
                              "function_values": [use, method, adjust, r_label(alpha), r_label(ci)]}),
    }

    corrplot = plot_corrplot(result["r"], base_size=base_size)
    report_pdf(corrplot, file=file, title="corrplot", w=w, h=h, print_plot=(file is None))
    if scatterplot:
        scatter_plots = plot_scatterplot(x, base_size=base_size, coord_equal=False, all_orders=False)
        figures = [g.figure for g in scatter_plots.values() if g is not None]
        report_pdf(plotlist=figures, file=file, title="scatterplot", w=w, h=h, print_plot=(file is None))

    if file is not None:
        try:
            from .functions_excel import excel_matrix
        except ImportError:
            from functions_excel import excel_matrix
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            for key, sheet, number_format in [("r_lower", "r", "#0.00"), ("r_squared_lower", "r_squared", "#0.00"),
                                              ("p_lower", "p", "#0.00"), ("p_lower_adjusted", "p_adjusted", "#0.00"),
                                              ("t_lower", "t", "#0.00"), ("n_lower", "N", "#0"),
                                              ("se_lower", "SE", "#0.00")]:
                excel_matrix(correlation_result[key], writer, sheet=sheet, numFmt=number_format,
                             conditional_formatting=True)
            excel_matrix(correlation_result["ci"], writer, sheet="CI", numFmt="#0.00")
            excel_matrix(correlation_result["call"], writer, sheet="Call")
    return correlation_result
##########################################################################################
# TETRACHORIC POLYCHORIC BISERIAL POLYSERIAL
##########################################################################################
_GL_WEIGHTS = {
    6: ([0.1713244923791705, 0.3607615730481384, 0.4679139345726904],
        [0.9324695142031522, 0.6612093864662647, 0.2386191860831970]),
    12: ([.04717533638651177, 0.1069393259953183, 0.1600783285433464, 0.2031674267230659, 0.2334925365383547,
          0.2491470458134029],
         [0.9815606342467191, 0.9041172563704750, 0.7699026741943050, 0.5873179542866171, 0.3678314989981802,
          0.1252334085114692]),
    20: ([.01761400713915212, .04060142980038694, .06267204833410906, .08327674157670475, 0.1019301198172404,
          0.1181945319615184, 0.1316886384491766, 0.1420961093183821, 0.1491729864726037, 0.1527533871307259],
         [0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188, 0.7463319064601508,
          0.6360536807265150, 0.5108670019508271, 0.3737060887154196, 0.2277858511416451, 0.07652652113349733]),
}


def _bvn_upper(h, k, r):
    """P(X > h, Y > k) of a standard bivariate normal with correlation r (Genz's BVNU, double precision)."""
    phi = scipy.special.ndtr
    if h == np.inf or k == np.inf:
        return 0.0
    if h == -np.inf:
        return 1.0 if k == -np.inf else float(phi(-k))
    if k == -np.inf:
        return float(phi(-h))
    if r == 0:
        return float(phi(-h) * phi(-k))
    size = 6 if abs(r) < 0.3 else 12 if abs(r) < 0.75 else 20
    w, x = (np.array(v) for v in _GL_WEIGHTS[size])
    w = np.concatenate([w, w])
    x = np.concatenate([1 - x, 1 + x])
    hk = h * k
    if abs(r) < 0.925:
        hs = (h * h + k * k) / 2
        asr = np.arcsin(r) / 2
        sn = np.sin(asr * x)
        bvn = np.sum(w * np.exp((sn * hk - hs) / (1 - sn ** 2)))
        bvn = bvn * asr / (2 * np.pi) + phi(-h) * phi(-k)
    else:
        if r < 0:
            k, hk = -k, -hk
        bvn = 0.0
        if abs(r) < 1:
            a_s = 1 - r ** 2
            a = np.sqrt(a_s)
            bs = (h - k) ** 2
            asr = -(bs / a_s + hk) / 2
            c = (4 - hk) / 8
            d = (12 - hk) / 80
            if asr > -100:
                bvn = a * np.exp(asr) * (1 - c * (bs - a_s) * (1 - d * bs) / 3 + c * d * a_s ** 2)
            if hk > -100:
                b = np.sqrt(bs)
                sp = np.sqrt(2 * np.pi) * phi(-b / a)
                bvn = bvn - np.exp(-hk / 2) * sp * b * (1 - c * bs * (1 - d * bs) / 3)
            a = a / 2
            xs = (a * x) ** 2
            asr = -(bs / xs + hk) / 2
            keep = asr > -100
            xs, asr, wk = xs[keep], asr[keep], w[keep]
            sp = 1 + c * xs * (1 + 5 * d * xs)
            rs = np.sqrt(1 - xs)
            ep = np.exp(-(hk / 2) * xs / (1 + rs) ** 2) / rs
            bvn = (a * np.sum(np.exp(asr) * (sp - ep) * wk) - bvn) / (2 * np.pi)
        if r > 0:
            bvn = bvn + phi(-max(h, k))
        elif h >= k:
            bvn = -bvn
        else:
            low = phi(k) - phi(h) if h < 0 else phi(-h) - phi(-k)
            bvn = low - bvn
    return float(min(1.0, max(0.0, bvn)))


def _cell_probabilities(rho, row_cuts, column_cuts):
    """Bivariate normal probability of every cell of the table cut at row_cuts (first variable) and column_cuts."""
    rows = np.concatenate([[-np.inf], np.asarray(row_cuts, dtype=float), [np.inf]])
    columns = np.concatenate([[-np.inf], np.asarray(column_cuts, dtype=float), [np.inf]])
    cdf = np.array([[_bvn_upper(-a, -b, rho) for b in columns] for a in rows])
    return cdf[1:, 1:] - cdf[:-1, 1:] - cdf[1:, :-1] + cdf[:-1, :-1]


def _poly_f(rho, row_cuts, column_cuts, table):
    """
    psych's polyF: minus the log likelihood of the table, cells of probability zero left out. The
    cells come from differences of the bivariate normal distribution function, where psych's
    polyBinBvn takes the last row and column as what is left of their margins: with an infinite
    threshold (psych's x/y form, y not starting at 1) psych's cells between two infinite cuts hold
    rounding residues of either sign, which decide whether they count, so rho there is not matched.
    """
    p = _cell_probabilities(rho, row_cuts, column_cuts)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.log(np.where(p > 0, p, np.nan))
    log_p[~np.isfinite(log_p)] = np.nan
    if np.shape(table) != np.shape(log_p):
        raise ValueError("non-conformable arrays")  # R's tab * lP
    return -np.nansum(table * log_p)


def _ml_correlation(table, row_cuts, column_cuts):
    """
    Correlation maximizing the bivariate normal likelihood of a contingency
    table with fixed thresholds (psych's polyF/tetraF: cells of probability
    zero are left out of the likelihood).
    """
    def objective(rho):
        return _poly_f(rho, row_cuts, column_cuts, table)

    # psych's optimize(polyF, interval = c(-1, 1)) itself: its default tolerance (~1.2e-4) decides where rho stops
    return float(r_optimize(objective, -1, 1))


def _tetra_f(rho, cc, rc, table):
    """
    psych's tetraF and tetraBinBvn: minus the log likelihood of the 2 x 2 table, whose rows are cut
    at cc and columns at rc; unlike polyF no cell is left out.
    """
    p11 = _bvn_upper(-rc, -cc, rho)  # mnormt::sadmvn(upper = c(rc, cc))
    p12 = scipy.special.ndtr(cc) - p11
    p21 = scipy.special.ndtr(rc) - p11
    p = np.array([[p11, p12], [p21, 1 - scipy.special.ndtr(rc) - p12]])
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(-np.sum(table * np.log(p)))


def _r_tabulate(bins, nbins):
    """R's tabulate(bin, nbins): counts of 1..nbins, bins truncated to integers, others ignored."""
    bins = np.asarray(bins, dtype=float)
    bins = np.trunc(bins[~np.isnan(bins)])
    bins = bins[(bins >= 1) & (bins <= nbins)].astype(int)
    return np.bincount(bins - 1, minlength=nbins).astype(float)


def _table_very_fast(x, y):
    """psych's tableVeryFast(x, y): tabulate(x + 2 * y + 1, 4) as a 2 x 2 table, x in rows."""
    return _r_tabulate(x + 2 * y + 1, 4).reshape(2, 2, order="F")


def _table_fast(x, y, maxx, maxy):
    """psych's tableFast(x, y, 1, maxx, 1, maxy): the maxx x maxy table of x (rows) by y."""
    return _r_tabulate(x - 1 + (y - 1) * maxx + 1, maxx * maxy).reshape(maxx, maxy, order="F")


def _wtd_table(x, y, weight):
    """
    psych's wtd.table: tapply(weight, list(x, y), sum, na.rm = TRUE) with empty cells 0. Rows and
    columns are the values each whole column takes, so a value unseen in the pair still has its row.
    """
    rows, columns = np.unique(x[~np.isnan(x)]), np.unique(y[~np.isnan(y)])
    keep = ~(np.isnan(x) | np.isnan(y) | np.isnan(weight))
    cells = np.searchsorted(rows, x[keep]) * len(columns) + np.searchsorted(columns, y[keep])
    # each cell's sum(): its weights in the order of the cases, added in long double, side by side
    # in the columns of a matrix (a cell's other rows are exact zeros, which change no sum)
    order = np.argsort(cells, kind="stable")
    cells, weights = cells[order], weight[keep][order]
    counts = np.bincount(cells, minlength=len(rows) * len(columns))
    first = np.cumsum(counts) - counts
    padded = np.zeros((int(counts.max()) if counts.size else 0, counts.size))
    padded[np.arange(cells.size) - first[cells], cells] = weights
    sums = _ld.to_double(_ld.seq_sum(_ld.array(padded), axis=0))
    return np.asarray(sums, dtype=float).reshape(len(rows), len(columns))


def _r_weighted_mean(x, weight):
    """
    weighted.mean(x, weight, na.rm = TRUE): cases with a missing x are dropped, then
    sum((x * w)[w != 0]) / sum(w), each sum() in long double (_ldouble) rounded to double, the
    division in double.
    """
    keep = ~np.isnan(x)
    x, weight = x[keep], weight[keep]

    def r_sum(values):
        return np.float64(_ld.to_double(_ld.seq_sum(_ld.array(values))))

    with np.errstate(invalid="ignore", divide="ignore"):
        return r_sum((x * weight)[weight != 0]) / r_sum(weight)


def _cor_smooth(r, eig_tol=1e-12):
    """psych::cor.smooth: rescale the eigenvalues of a correlation matrix that is not positive definite."""
    values, vectors = np.linalg.eigh(r)
    if values.min() >= np.finfo(float).eps:
        return r
    warnings.warn("Matrix was not positive definite, smoothing was done")
    values = np.where(values < eig_tol, 100 * eig_tol, values)
    values = values * len(values) / values.sum()
    smoothed = vectors @ np.diag(values) @ vectors.T
    d = np.sqrt(np.diag(smoothed))
    return smoothed / np.outer(d, d)


def _drop_constant_items(data, na_rm=True, delete=True):
    """
    psych's item check: items whose sd (with na.rm) is 0 or missing are dropped with a warning when
    delete is True, and kept otherwise.
    """
    sd = data.std(skipna=na_rm)
    bad = [column for column in data.columns if not sd[column] > 0]
    if not (bad and delete):
        return data
    for column in bad:
        warnings.warn(f"Item = {column} had no variance and was deleted")
    return data.drop(columns=bad)


def _check_kept_items(data, kept, y, none_left):
    """
    R's errors when fewer than two items are left: psych's x[, -bad] makes one item a vector
    ("dim(X) must have a positive length") and none an empty matrix (none_left); without y, one item
    given stops in psych's pair loop (2:1).
    """
    if kept.shape[1] == 0:
        raise ValueError(none_left)
    if kept.shape[1] == 1 and data.shape[1] > 1:
        raise ValueError("dim(X) must have a positive length")
    if kept.shape[1] == 1 and y is None:
        raise ValueError("subscript out of bounds")


def _tetrachoric_table(x):
    """
    psych::tetrachoric's table forms of x as a 2 x 2 array, or None for item data. psych reads any
    x with as many rows as columns as a table: a data frame with fewer than 4 columns, or a matrix
    with fewer than 4 cells, gives NA (length(tab) < 4); a larger square matrix stops in R.
    """
    if isinstance(x, pd.DataFrame) or np.ndim(x) == 2:
        rows, columns = np.shape(x)
        if rows != columns:
            return None
        if (isinstance(x, pd.DataFrame) and columns < 4) or rows * columns < 4:
            return np.full((2, 2), np.nan)  # psych: rho NA, with its warning
        if isinstance(x, pd.DataFrame):
            raise NotImplementedError("tetrachoric: psych reads a data frame with as many rows as "
                                      "columns as a table; give a 2 x 2 array or more rows")
        if (rows, columns) != (2, 2):
            raise ValueError("non-conformable arrays")
        return np.asarray(x, dtype=float)
    values = np.asarray(x, dtype=float).ravel()
    if len(values) == 4:
        return values.reshape(2, 2, order="F")
    if len(values) == 3:
        q1, q2, p = values  # psych's pqr(): the two marginals and their joint proportion
        return np.array([[p, q2 - p], [q1 - p, 1 - q1 - q2 + p]])
    raise ValueError("Data must be either a 1 x 4 vector, a 2 x 2 matrix, a comorbidity table, "
                     "or a data.frame/matrix of data")


def _tetrac(table, taux, tauy, i, j, correct=0.5, global_=True):
    """
    psych:::tetrac on the table of x (rows) by y: rho, tau and objective. With global_ the
    thresholds are taux and tauy, otherwise those of the table's margins. i and j only name the
    pair in psych's messages; None stands for psych's call without them (the x/y form).
    """
    table = np.array(table, dtype=float)
    if table.size < 4 or np.isnan(table.sum()):
        warnings.warn(f"For i = {i} j = {j}  No variance for either i or j   rho set to NA")
        return {"rho": np.nan, "tau": np.array([np.nan, np.nan]), "objective": np.nan}
    if table.sum() > 1 and table.min() == 0 and correct > 0:
        if i is None:  # psych's message("For i = ", i, ...) without i
            raise ValueError('argument "i" is missing, with no default')
        # psych's message(), shown as the module shows psych's other messages
        warnings.warn(f"For i = {i} j = {j}  A cell entry of 0 was replaced with correct =  "
                      f"{r_label(correct)}.  Check your data!")
        table[table == 0] = correct
    if not table.sum() > 0:
        # psych's spelling
        return {"rho": np.nan, "tau": np.array([np.nan, np.nan]), "objectiv": np.nan}
    if global_:
        cc, rc = taux, tauy
    else:
        table = table / table.sum()
        rc = scipy.stats.norm.ppf(table.sum(axis=0)[0])
        cc = scipy.stats.norm.ppf(table.sum(axis=1)[0])
    if np.isnan(cc) or np.isnan(rc):
        # a missing threshold (a missing weight): mnormt::sadmvn's any(lower > upper) in R
        raise ValueError("missing value where TRUE/FALSE needed")
    rho = float(r_optimize(lambda r: _tetra_f(r, cc, rc, table), -1, 1))
    return {"rho": rho, "tau": np.array([cc, rc]), "objective": _tetra_f(rho, cc, rc, table)}


def _tetrachoric_from_table(table, correct=0.5):
    """psych's tetrac() on a 2 x 2 table (global = FALSE): thresholds from the table's margins."""
    return _tetrac(table, None, None, 1, 1, correct, global_=False)


def _tetrachoric_xy(x, y, correct=0.5):
    """
    psych:::tetra.mat with y: each item of x with each item of y, both shifted to start at 0, on
    tetrac's defaults (global thresholds, no weights) and without smoothing.
    """
    if np.ndim(y) != 2:
        raise ValueError("dim(X) must have a positive length")  # psych's apply(y, 2, ...)
    y = pd.DataFrame(y).apply(pd.to_numeric, errors="coerce")
    x_values = (x - x.min()).to_numpy(dtype=float)
    y_values = (y - y.min()).to_numpy(dtype=float)
    tau_y = -scipy.stats.norm.ppf(np.nanmean(y_values, axis=0))
    if len(x_values) != len(y_values):
        raise ValueError("x and y must have the same number of observations")
    tau_x = -scipy.stats.norm.ppf(np.nanmean(x_values, axis=0))
    rho = np.full((y_values.shape[1], x_values.shape[1]), np.nan)
    for i in range(x_values.shape[1]):
        for j in range(y_values.shape[1]):
            table = _table_very_fast(x_values[:, i], y_values[:, j])
            rho[j, i] = _tetrac(table, tau_x[i], tau_y[j], None, None, correct)["rho"]
    return {"rho": pd.DataFrame(rho, index=y.columns, columns=x.columns),
            "tau": pd.Series(tau_x, index=x.columns), "tauy": pd.Series(tau_y, index=y.columns),
            "n_obs": len(x_values)}


def tetrachoric(x, y=None, correct=0.5, smooth=True, global_=True, weight=None, na_rm=True,
                delete=True):
    """
    Tetrachoric correlations of dichotomous items, as psych::tetrachoric(x).

    Items whose sd (with na_rm) is 0 or missing are dropped with psych's
    warning (delete). Each item is shifted so its smallest value is 0 and
    its threshold is tau = -qnorm(mean), the proportion of the higher value
    taken over the item's non-missing cases (with weight, the weighted
    proportion). For each pair with more than two complete cases the 2 x 2
    table of complete cases is built (with weight, the sums of the weights,
    over the values each whole item takes), empty cells are replaced by
    correct (when the table holds more than one case, with psych's message
    shown as a warning) and rho maximizes the bivariate normal likelihood of
    the table with the items' thresholds (global_), or with the thresholds of
    the table's margins (global_ False). As in psych, a pair whose complete
    cases show one value of an item still gets a correlation; with weight
    an item kept with one value in all its cases (delete False) gets NaN
    ("No variance for either i or j"). The matrix is
    smoothed (psych::cor.smooth) when it is not positive definite and has
    no missing correlations.

    With y, the correlations of each item of x (rows of psych's table) with
    each item of y, as psych: no smoothing, global thresholds and no
    weights whatever global_ and weight say, and no check that the items
    are dichotomous. psych then stops on an empty cell ('argument "i" is
    missing, with no default'), and so does this function.

    rho is found by a port of R's optimize(), as psych does, so values
    agree with psych to about 1e-11.

    As psych 2.6.9 (psych:::tetra.mat ends with cat("\\n")), the correlations
    of items, with or without y, print a blank line once they are computed;
    a table or an error prints nothing. polychoric() prints no blank line
    (only its message for a table), as psych's.

    x can also be a 2 x 2 table of counts or proportions (a 2 x 2 numpy
    array, R's matrix), the four cells as a vector (filled by column, as
    R's matrix(x, 2, 2)), or the two marginal proportions and their joint
    proportion (psych's comorbidity form). The thresholds then come from
    the margins of the table, and the result holds rho (a float), tau (the
    row and column thresholds) and objective, without n_obs, as in psych.
    As psych, any x with as many rows as columns is read as a table: a
    data frame of fewer than 4 columns gives NaN with psych's warning (a
    2 x 2 table must be an array), a larger square array raises R's error
    and a larger square data frame raises NotImplementedError.

    Parameters:
    x (pandas.DataFrame): Dichotomous items (two values each), or a table as above.
    y (pandas.DataFrame, optional): Second set of items (psych's x/y form). Defaults to None.
    correct (float, optional): Value put in empty cells; 0 for none. Defaults to 0.5.
    smooth (bool, optional): Smooth a non positive definite matrix. Defaults to True.
    global_ (bool, optional): Use the items' own thresholds (psych's global). Defaults to True.
    weight (array-like, optional): One weight per case (row). Defaults to None.
    na_rm (bool, optional): Leave missing values out of each item's sd; with False an item
        with a missing value has no sd and is dropped (psych's na.rm). Defaults to True.
    delete (bool, optional): Drop the items without variance. Defaults to True.

    Returns:
    dict: rho (DataFrame of correlations), tau (Series of thresholds) and
    n_obs (number of rows), psych's rho, tau and n.obs; with y also tauy and
    rho has one row per item of y.

    Examples:
    >>> result = tetrachoric(df_ocean[["E1", "E2", "E3"]].gt(3).astype(int))
    >>> result["rho"]
    >>> tetrachoric(df_ocean[["E1", "E2"]].gt(3).astype(int), weight=df_ocean["age"])["rho"]
    """
    if np.ndim(x) < 2:
        table = _tetrachoric_table(x)  # psych makes the vector a table before it checks the weights
    if weight is not None:
        weight = np.asarray(weight, dtype=float).ravel()
        if len(weight) != (np.shape(x)[0] if np.ndim(x) == 2 else 2):
            raise ValueError("The number of weights must match the number of observations")
    if np.ndim(x) == 2:
        table = _tetrachoric_table(x)
    if table is not None:
        return _tetrachoric_from_table(table, correct)
    data = pd.DataFrame(x).apply(pd.to_numeric, errors="coerce")
    kept = _drop_constant_items(data, na_rm, delete)
    _check_kept_items(data, kept, y, "subscript out of bounds")
    data = kept
    if y is not None:
        result = _tetrachoric_xy(data, y, correct)
        print()  # psych's tetra.mat ends with flush(stdout()); cat("\n")
        return result
    names = list(data.columns)
    values = (data - data.min()).to_numpy(dtype=float)
    if np.nanmax(values) > 1:
        raise ValueError("Tetrachoric correlations require dictomous data")
    n = len(names)
    if weight is None:
        tau = -scipy.stats.norm.ppf(np.nanmean(values, axis=0))
    else:
        tau = -scipy.stats.norm.ppf([_r_weighted_mean(values[:, k], weight) for k in range(n)])
    rho = np.eye(n)
    for i in range(1, n):
        for j in range(i):
            value = np.nan  # psych's NA, without a warning, for two complete cases or fewer
            if np.sum(~np.isnan(values[:, i]) & ~np.isnan(values[:, j])) > 2:
                if weight is None:
                    table = _table_very_fast(values[:, i], values[:, j])
                else:
                    table = _wtd_table(values[:, i], values[:, j], weight)
                value = _tetrac(table, tau[i], tau[j], i + 1, j + 1, correct, global_)["rho"]
            rho[i, j] = rho[j, i] = value
    if np.isnan(rho).any():
        warnings.warn("some correlations are missing, smoothing turned off")
    elif smooth:
        rho = _cor_smooth(rho)
    print()  # psych's tetra.mat ends with flush(stdout()); cat("\n")
    return {"rho": pd.DataFrame(rho, index=names, columns=names), "tau": pd.Series(tau, index=names),
            "n_obs": len(data)}


def _polyc(x, y, taux, tauy, global_, weight, correct, gmaxx, gmaxy):
    """
    psych:::polyc for one pair: the table of x (rows) by y over the categories 1..gmaxx and
    1..gmaxy (with weight, the sums of the weights over the values each whole item takes), as
    proportions; returns rho and psych's fixed (1 when cells were corrected or the table is empty).
    """
    table = _table_fast(x, y, gmaxx, gmaxy) if weight is None else _wtd_table(x, y, weight)
    total = table.sum()
    if total == 0:
        return np.nan, 1
    table = table / total
    if global_:
        return _ml_correlation(table, taux, tauy), 0
    if np.isnan(table.sum()):
        return np.nan, 0
    table = table[table.any(axis=1)][:, table.any(axis=0)]
    fixed = 0
    if correct > 0 and (table == 0).any():
        fixed = 1
        table[table == 0] = correct / total
    if min(table.shape) < 2:
        return np.nan, fixed
    row_cuts = scipy.stats.norm.ppf(np.cumsum(table.sum(axis=1))[:-1])
    column_cuts = scipy.stats.norm.ppf(np.cumsum(table.sum(axis=0))[:-1])
    return _ml_correlation(table, row_cuts, column_cuts), fixed


def _polytab(table, correct=0.5):
    """psych:::polytab: the polychoric correlation of a table of counts, cut at its margins."""
    table = np.array(table, dtype=float)
    total = table.sum()
    table = table / total
    if correct > 0:
        table[table == 0] = correct / total
    column_cuts = scipy.stats.norm.ppf(np.cumsum(table.sum(axis=0)[:-1]))
    row_cuts = scipy.stats.norm.ppf(np.cumsum(table.sum(axis=1)[:-1]))
    rho = _ml_correlation(table, row_cuts, column_cuts)
    objective = float(_poly_f(rho, row_cuts, column_cuts, table))
    return {"rho": rho, "objective": objective, "tau_row": row_cuts, "tau_col": column_cuts}


def _category_thresholds(values, n_values, rows):
    """psych's tau: qnorm of the cumulative proportions of tabulate(item, nbins = n_values)."""
    counts = np.column_stack([_r_tabulate(values[:, k], n_values) for k in range(values.shape[1])])
    if rows > n_values:
        raise ValueError("subscript out of bounds")
    cumulative = np.cumsum(counts / counts.sum(axis=0), axis=0)[:rows]
    return scipy.stats.norm.ppf(np.minimum(cumulative, 1))


def _warn_fixed(fixed, correct):
    """psych's warning after the pairs: how many tables got the continuity correction."""
    if fixed > 0 and correct > 0:
        warnings.warn(f"{fixed} cells were adjusted for 0 values using the correction for "
                      "continuity. Examine your data carefully.")


def polychoric(x, y=None, smooth=True, global_=True, polycor=False, ML=False, std_err=False,
               weight=None, correct=0.5, progress=True, na_rm=True, delete=True, max_cat=8):
    """
    Polychoric correlations of ordinal items, as psych::polychoric(x).

    Items whose sd (with na_rm) is 0 or missing are dropped with psych's
    message, shown as a warning (delete). The items are shifted so the
    smallest value over all items is 1. Each item's thresholds are qnorm of
    its cumulative category proportions (over its non-missing cases; weight
    does not change them, as in psych). For each pair the table of complete
    cases is built over all categories (with weight, the sums of the weights
    over the values each whole item takes) and rho maximizes the bivariate
    normal likelihood of the table with the items' own thresholds
    (global = TRUE; cells of probability zero are left out, and correct
    is not used). When the items do not have the same number of response
    alternatives psych sets global = FALSE, with a warning, and so does
    this function: empty rows and columns of the pair's table are
    dropped, empty cells get correct / n and the thresholds come from the
    table's margins; psych's warning then counts the corrected tables. The
    matrix is smoothed (psych::cor.smooth) when it is not positive definite
    and has no missing correlations.

    With y, the correlations of each item of x with each item of y (one row
    per item of y), without smoothing; as psych, y is shifted by its own
    smallest value but its thresholds are sized by the categories of x.
    A 2 x 2 x (psych: prod(dim(x)) == 4) is read as a table of counts: psych
    prints "You seem to have a table, I will return just one correlation."
    and returns rho, objective, tau_row and tau_col (psych's tau.row and
    tau.col). polycor, ML and std_err were removed from psych: they only
    give psych's message (as a warning); progress is not used.

    rho is found by a port of R's optimize(), as psych does, so values
    agree with psych to about 1e-11.

    Parameters:
    x (pandas.DataFrame): Ordinal items with integer categories, or a 2 x 2 table.
    y (pandas.DataFrame, optional): Second set of ordinal items. Defaults to None.
    smooth (bool, optional): Smooth a non positive definite matrix. Defaults to True.
    global_ (bool, optional): Use each item's own thresholds (psych's global). Defaults to True.
    polycor, ML, std_err (bool, optional): Removed from psych; True gives its message.
        Default to False.
    weight (array-like, optional): One weight per case (row). Defaults to None.
    correct (float, optional): Continuity correction of empty cells when global_ is False. Defaults to 0.5.
    progress (bool, optional): Not used, as in psych. Defaults to True.
    na_rm (bool, optional): Leave missing values out of each item's sd (psych's na.rm).
        Defaults to True.
    delete (bool, optional): Drop the items without variance. Defaults to True.
    max_cat (int, optional): Largest number of categories allowed. Defaults to 8.

    Returns:
    dict: rho (DataFrame of correlations), tau (DataFrame of thresholds, one
    row per item), tauy (the same for y, None without y) and n_obs (number
    of rows), psych's rho, tau, tauy and n.obs.

    Examples:
    >>> result = polychoric(df_ocean[["E1", "E2", "E3", "E4", "E5"]])
    >>> result["rho"]
    >>> polychoric(df_ocean[["E1", "E2"]], df_ocean[["N1", "N2"]])["rho"]
    """
    if polycor:
        warnings.warn("The polycor option has been removed from the polychoric function in the "
                      "psych package.  Please fix the call.")
    if ML:
        warnings.warn("The ML option has been removed from the polychoric function in the psych "
                      "package.  Please fix the call.")
    if std_err:
        warnings.warn("The std.error option has been removed from the polychoric function in the "
                      "psych package.  Please fix the call.")
    if weight is not None:
        weight = np.asarray(weight, dtype=float).ravel()
        if len(weight) != len(x):
            raise ValueError("length of the weight vector must match the number of cases")
    if np.ndim(x) == 2 and np.size(x) == 4:
        print('[1] "You seem to have a table, I will return just one correlation."')
        return _polytab(x, correct)
    data = pd.DataFrame(x).apply(pd.to_numeric, errors="coerce")
    n_values = int(np.nanmax(data.to_numpy(dtype=float)) - np.nanmin(data.to_numpy(dtype=float)) + 1)
    if n_values > max_cat:
        # psych's text, without a space after "than"
        raise ValueError(f"You have more than{max_cat} categories for your items, "
                         "polychoric is probably not needed")
    kept = _drop_constant_items(data, na_rm, delete)
    _check_kept_items(data, kept, y, "'x' must be an array of at least two dimensions")
    data = kept
    names = list(data.columns)
    values = data.to_numpy(dtype=float)
    values = values - np.nanmin(values) + 1
    maxima = np.nanmax(values, axis=0)
    if maxima.min() != maxima.max():
        global_ = False
        warnings.warn("The items do not have an equal number of response alternatives, global set to FALSE.")
    categories = int(maxima.max())
    tau = _category_thresholds(values, n_values, n_values - 1)
    tau_columns = [str(k) for k in range(1, n_values)]
    n = len(names)
    fixed = 0
    if y is None:
        rho = np.eye(n)
        for i in range(1, n):
            for j in range(i):
                value, cells = _polyc(values[:, i], values[:, j], tau[:, i], tau[:, j], global_,
                                      weight, correct, categories, categories)
                rho[i, j] = rho[j, i] = value
                fixed += cells
        _warn_fixed(fixed, correct)
        if np.isnan(rho).any():
            warnings.warn("some correlations are missing, smoothing turned off")
        elif smooth:
            rho = _cor_smooth(rho)
        rho = pd.DataFrame(rho, index=names, columns=names)
        tau_y = None
    else:
        y = pd.DataFrame(y).apply(pd.to_numeric, errors="coerce")
        y_values = y.to_numpy(dtype=float)
        y_min = np.nanmin(y_values)
        y_values = y_values - y_min + 1
        y_max = int(np.nanmax(y_values))
        # psych tabulates y over y_max - y_min + 1 categories and keeps as many thresholds as x has
        tau_y = _category_thresholds(y_values, int(y_max - y_min + 1), n_values - 1)
        rho = np.full((y_values.shape[1], n), np.nan)
        for i in range(n):
            for j in range(y_values.shape[1]):
                rho[j, i], cells = _polyc(values[:, i], y_values[:, j], tau[:, i], tau_y[:, j],
                                          global_, weight, correct, categories, y_max)
                fixed += cells
        _warn_fixed(fixed, correct)
        rho = pd.DataFrame(rho, index=y.columns, columns=names)
        tau_y = pd.DataFrame(tau_y.T, index=y.columns, columns=tau_columns)
    return {"rho": rho, "tau": pd.DataFrame(tau.T, index=names, columns=tau_columns), "tauy": tau_y,
            "n_obs": len(data)}


def polyserial(x, y):
    """
    Polyserial correlations between continuous variables and ordinal
    variables, as psych::polyserial(x, y) (the two-step estimator, not ML):
    r = cor(x, y) * sqrt((n - 1) / n) * sd(y) / sum(dnorm(tau)), with the
    thresholds tau from the cumulative category proportions of y over the
    categories min(y)..max(y) of all y variables, clipped to [-1, 1].

    Parameters:
    x (pandas.DataFrame or array-like): Continuous variable(s).
    y (pandas.DataFrame or array-like): Ordinal variable(s) with integer categories.

    Returns:
    pandas.DataFrame: One row per y variable and one column per x variable,
    as psych.

    Examples:
    >>> polyserial(df_ocean[["E1", "E2"]].sum(axis=1).to_frame("E"), df_ocean[["N1", "N2"]])
    """
    x = pd.DataFrame(x).apply(pd.to_numeric, errors="coerce")
    y = pd.DataFrame(y).apply(pd.to_numeric, errors="coerce")
    y_values = y.to_numpy(dtype=float)
    levels = np.arange(np.nanmin(y_values), np.nanmax(y_values) + 1)
    n_cases = len(y)
    counts = np.array([[np.sum(y[column] == level) for level in levels] for column in y.columns], dtype=float)
    cumulative = np.cumsum(counts / counts.sum(axis=1, keepdims=True), axis=1)
    stau = scipy.stats.norm.pdf(scipy.stats.norm.ppf(cumulative[:, :-1])).sum(axis=1)
    rxy = pd.DataFrame({ycol: [x[xcol].corr(y[ycol]) for xcol in x.columns] for ycol in y.columns}, index=x.columns)
    rps = rxy.T * np.sqrt((n_cases - 1) / n_cases)
    rps = rps.mul(y.std().to_numpy() / stau, axis=0)
    return rps.clip(-1, 1)


def _biserial_pair(x, y, i, j):
    """psych:::biserialc for one continuous (or dichotomous) x and one dichotomous y."""
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    levels = np.unique(y)
    if len(levels) != 2:
        if len(np.unique(x)) != 2:
            warnings.warn(f"For x = {i} y = {j} neither x nor y is dichotomous  biserial is not possible.")
            return np.nan
        x, y = y, x
        levels = np.unique(y)
    proportions = np.array([np.mean(y == level) for level in levels])
    zp = scipy.stats.norm.pdf(scipy.stats.norm.ppf(proportions[1]))
    r = (x[y == levels[1]].mean() - x[y == levels[0]].mean()) * proportions.prod() / (zp * x.std(ddof=1))
    if abs(r) > 1:
        warnings.warn(f"For x = {i} y = {j} x seems to be dichotomous, not continuous")
        r = float(np.sign(r))
    return float(r)


def biserial(x, y):
    """
    Biserial correlations between continuous variables and dichotomous
    variables, as psych::biserial(x, y): for each pair of complete cases
    r = (mean of x at the higher y - mean of x at the lower y) * p * q /
    (dnorm(qnorm(p)) * sd(x)), with p the proportion of the higher y value,
    clipped to [-1, 1]. When y is not dichotomous but x is, the two are
    swapped, as in psych.

    Difference from psych: when neither variable is dichotomous psych
    warns but still returns a number computed from the wrong variable;
    this function returns NaN.

    Parameters:
    x (pandas.DataFrame or array-like): Continuous variable(s).
    y (pandas.DataFrame or array-like): Dichotomous variable(s).

    Returns:
    pandas.DataFrame: One row per y variable and one column per x variable,
    as psych.

    Examples:
    >>> biserial(df_ocean[["E1", "E2"]].sum(axis=1).to_frame("E"), df_ocean[["N1"]].gt(3).astype(int))
    """
    x = pd.DataFrame(x).apply(pd.to_numeric, errors="coerce")
    y = pd.DataFrame(y).apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame([[_biserial_pair(x[xcol].to_numpy(float), y[ycol].to_numpy(float), a + 1, b + 1)
                          for a, xcol in enumerate(x.columns)] for b, ycol in enumerate(y.columns)],
                        index=y.columns, columns=x.columns)


def _psych_call_text(function, kwargs):
    """
    rwf's toString(result$Call) of psych's call through report_choric_serial's ...: match.call puts
    the arguments in the order of psych's formals; a constant shows its value, any other expression
    (a vector here, or a negative number, which R parses as a call of -) shows as ..N, its place
    among the ... given.
    """
    order = list(inspect.signature(function).parameters)
    parts = []
    for name in sorted(kwargs, key=order.index):
        value = kwargs[name]
        if value is None:
            parts.append("NULL")
        elif isinstance(value, str) or (np.ndim(value) == 0 and not value < 0):
            parts.append(r_label(value))
        else:
            parts.append(f"..{list(kwargs).index(name) + 1}")
    return ", ".join([f"psych::{function.__name__}", "x"] + parts)


def report_choric_serial(x, y=None, file=None, w=10, h=10, type="tetrachoric", **kwargs):
    """
    Tetrachoric, polychoric, polyserial or biserial correlations with a
    corrplot and an Excel report, as rwf::report_choric_serial.

    type "tetrachoric" and "polychoric" correlate the columns of x (y is
    not used) and return their result dict; the corrplot of rho is shown
    or written to file.pdf and file.xlsx gets the sheets R, R Squared,
    Tau, Observations and Call. type "polyserial" and "biserial" return
    the DataFrame of psych::polyserial(x, y) / psych::biserial(x, y)
    (one row per y variable); its corrplot is shown or written to
    file.pdf, and file.xlsx gets one sheet named after the type.

    Parameters:
    x (pandas.DataFrame): Items (tetrachoric, polychoric) or continuous variables (polyserial,
        biserial); for tetrachoric also a 2 x 2 table, its four cells or the comorbidity form, and
        for polychoric a 2 x 2 table (one correlation, and empty Tau and Observations sheets).
    y (pandas.DataFrame, optional): Ordinal (polyserial) or dichotomous (biserial) variables. Defaults to None.
    file (str, optional): Output filename without extension. Defaults to None.
    w, h (float, optional): PDF page size in inches. Defaults to 10.
    type (str, optional): "tetrachoric" (default), "polychoric", "polyserial" or "biserial".
    **kwargs: Passed to tetrachoric, polychoric, polyserial or biserial (psych's options, such as
        weight, global_, na_rm and delete; psych's y form is not reached, as in rwf). The Call sheet
        lists them as rwf's toString(result$Call) does: in psych's order, a vector as ..N.

    Returns:
    dict or pandas.DataFrame: tetrachoric/polychoric result (rho, tau, n_obs, call) or the correlation table.

    Examples:
    >>> report_choric_serial(df_ocean[["E1", "E2", "E3"]].gt(3).astype(int), type="tetrachoric")
    >>> report_choric_serial(df_ocean[["E1", "E2", "E3"]], type="polychoric", file="polychoric")
    >>> report_choric_serial(x=df_ocean[["E1"]], y=df_ocean[["N1"]].gt(3).astype(int), type="biserial")
    """
    if type == "tetrachoric":
        result = tetrachoric(x, **kwargs)
    elif type == "polychoric":
        result = polychoric(x, **kwargs)
    elif type == "polyserial":
        result = polyserial(x, y, **kwargs)
    elif type == "biserial":
        result = biserial(x, y, **kwargs)
    else:
        raise ValueError("type must be 'tetrachoric', 'polychoric', 'polyserial' or 'biserial'")

    try:
        from .functions_excel import excel_matrix, report_dataframe
    except ImportError:
        from functions_excel import excel_matrix, report_dataframe

    if type in ("polyserial", "biserial"):
        report_pdf(plot_corrplot(result, title=type), w=w, h=h, file=file, title=type, print_plot=(file is None))
        report_dataframe(result, sheet=type, file=file)

    if type in ("tetrachoric", "polychoric"):
        # rwf's toString(result$Call); psych's polytab() (a 2 x 2 polychoric table) returns no Call:
        # toString(NULL) is ""
        call = _psych_call_text(tetrachoric if type == "tetrachoric" else polychoric, kwargs)
        if "tau_row" in result:
            call = ""
        else:
            result["call"] = call
        rho = result["rho"]
        one = not isinstance(rho, pd.DataFrame)  # a 2 x 2 table gives one correlation
        report_pdf(plot_corrplot(np.array([[rho]]) if one else rho, title=type), w=w, h=h,
                   file=file, title=type, print_plot=(file is None))
        if file is not None:
            filename = f"{file}.xlsx"
            if os.path.exists(filename):
                os.remove(filename)
            with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
                # rwf writes data.frame(...) of each table: R's make.names on the column names
                if one:  # data.frame(result$rho) of a number, and of NULL n.obs: no columns
                    r_sheet = pd.DataFrame({"result.rho": [rho]})
                    r_squared = pd.DataFrame({"result.rho...result.rho": [rho * rho]})
                    observations = pd.DataFrame()
                else:
                    r_sheet = rho.set_axis(r_make_names(rho.columns), axis=1)
                    r_squared = r_sheet * r_sheet
                    observations = pd.DataFrame({"Observations": [result["n_obs"]]})
                tau = result.get("tau")  # polytab's tau.row and tau.col: result$tau is NULL in R
                if isinstance(tau, np.ndarray):
                    tau = pd.Series(tau)
                if tau is None:
                    tau = pd.DataFrame()
                elif isinstance(tau, pd.Series):
                    tau = tau.to_frame("result.tau")
                else:
                    tau = tau.set_axis(r_make_names(tau.columns), axis=1)
                excel_matrix(r_sheet, writer, "R", conditional_formatting=True)
                excel_matrix(r_squared, writer, "R Squared", conditional_formatting=True)
                excel_matrix(tau, writer, "Tau")
                excel_matrix(observations, writer, "Observations")
                excel_matrix(pd.DataFrame({"call": [call]}), writer, "Call")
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
    numeric_df = df_insurance[["age", "bmi", "children", "charges"]]

    print("=" * 80, "\nplot_corrplot\n", "=" * 80, sep="")
    p = plot_corrplot(numeric_df.corr(), title="Correlation")
    p.save("plot_corrplot_example.png", verbose=False)
    print("saved plot_corrplot_example.png")

    print("\n" + "=" * 80, "\ncompute_power_r\n", "=" * 80, sep="")
    res = compute_power_r(n=100, r=.5, sig_level=.05, alternative="two.sided")
    print(res['power_table'].tail())

    print("\n" + "=" * 80, "\ncompute_power_r_matrix\n", "=" * 80, sep="")
    res2 = compute_power_r_matrix(m=numeric_df.corr().to_numpy(), n=100)
    print(res2['power_table'].groupby('n', as_index=False).first().head())

    print("\n" + "=" * 80, "\nreport_correlation\n", "=" * 80, sep="")
    result = report_correlation(x=numeric_df, scatterplot=True)
    print("r_lower:\n", result['r_lower'])
    print("ci:\n", result['ci'])

    print("\n" + "=" * 80, "\npolyserial / biserial\n", "=" * 80, sep="")
    import numpy as np
    np.random.seed(1)
    latent = np.random.normal(size=500)
    continuous = latent + np.random.normal(scale=0.5, size=500)
    ordinal = pd.cut(latent, bins=[-np.inf, -1, 0, 1, np.inf], labels=[1, 2, 3, 4]).astype(int)
    dichotomous = (latent > 0).astype(int)
    print("polyserial (expect high, since ordinal derives from latent):\n", polyserial(continuous, ordinal))
    print("biserial (expect high, since dichotomous derives from latent):\n", biserial(continuous, dichotomous))

    print("\n" + "=" * 80, "\nreport_choric_serial\n", "=" * 80, sep="")
    items = pd.DataFrame({f"i{k}": pd.cut(latent + np.random.normal(size=500), bins=[-np.inf, -1, 0, 1, np.inf],
                                           labels=[1, 2, 3, 4]).astype(int) for k in range(1, 5)})
    print(report_choric_serial(items, type="polychoric")["rho"])
    print(report_choric_serial(items.gt(2).astype(int), type="tetrachoric")["rho"])
