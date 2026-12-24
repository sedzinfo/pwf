# -*- coding: utf-8 -*-
"""
Python port of R rwf::GLM_RELIABILITY.R.

Deviations from the R original, by design:
  - report_alpha reimplements psych::alpha()'s statistics directly from
    its R source (not guessed from the docs): raw/standardized alpha,
    Guttman's G6 (via the squared-multiple-correlation identity
    smc = 1 - 1/diag(inv(R))), average/median/variance of inter-item r,
    signal-to-noise ratio, the Feldt-style alpha standard error ("ase"),
    item-total correlations (raw_r, std_r, r_cor, r_drop), and the
    alpha-if-item-removed table. Every one of these was verified to match
    real psych::alpha() output exactly (to full float precision) on a
    shared dataset generated in R and loaded into both languages.
    psych::responseFrequency()'s per-item response-category proportions
    (_response_frequency) match psych's columns too. The bootstrap table
    also has psych's "Unidim" and "Goodfit" columns (alpha.1's two fit
    indices; the point estimates' own copies are not in rwf's output).
  - Edge cases follow psych and rwf, not what would be convenient: a 2-item
    scale gets psych's hand-written alpha-if-dropped rows; an item without
    variance is dropped with psych's warning but still counts in the
    score; fewer than two usable items, NA in the correlations (principal's
    stop), a bootstrap sample that empties psych::smc's correlation matrix
    ("a dimension is zero") and NaN in the bootstrap alpha (quantile) are
    errors, with R's messages (ValueError). R's warnings are RuntimeWarnings
    with R's text and its messages go to stderr; psych's factor.stats
    warnings are reproduced only for a non positive definite correlation
    matrix, a singular model and a negative determinant (the other ones,
    from its fit statistics, are not). The arithmetic follows R's (long
    double sums and means, cov.c's pairwise formulas, dsyevr, svd) so exact
    zeros stay zeros. R's long double is the 80-bit x87 type on Linux and
    Windows alike; where numpy's longdouble is not that type (Windows,
    arm64) _ldouble emulates it, so the results do not depend on the
    platform (with two respondents a correlation is exactly 1 there too,
    and S/N Inf); where psych divides by an exact-zero quantity that R's
    BLAS leaves at +-1e-16 (a singular correlation matrix's SMC, an
    eigenvalue of exactly 1) the sign of that rounding noise differs and
    so can the result, as it does between R builds.
  - The bootstrap CI for alpha (n_iter > 1) resamples rows with
    replacement and recomputes the same statistics each iteration,
    matching psych::alpha()'s own bootstrap procedure — including its
    apparent quirk of labeling the bootstrap table's 6th column "ase"
    while actually storing the raw Feldt Q value there (unlike the
    point-estimate "ase", which is sqrt(Q/n)). Each iteration draws one
    sample.int(nsub, replace = TRUE) from pwf's session generator, so the
    bootstrap is reproducible with pwf.set_seed(s) and equals rwf after
    set.seed(s) when R runs psych::alpha serially (options(mc.cores = 1)),
    generator state afterwards included. With R's default mc.cores the
    forked workers reseed themselves (not reproducible even in R); the
    L'Ecuyer-CMRG variant (worker j takes iterations j, j + cores, ... on
    the j-th of mclapply's successive nextRNGStream() streams, pwf's
    _r_random.next_rng_stream) is not implemented.
  - extract_components takes a model from random_anova() (Python only), a
    port of mixlm::Anova(mixlm::lm(...), type = "III") (rwf passes a mixlm
    model): car's type III sums of squares with sum-to-zero contrasts (model
    comparisons of a contr.treatment glm when coefficients are aliased, as
    car does), mixlm's error terms for fixed and random factors (unrestricted
    or restricted model), Satterthwaite F tests and variance components, also
    for unbalanced and nested designs. No R installation is needed.
  - plot_mtmm's `round(value,2)` + "strip a leading zero" cell label
    (R: str_replace(string = round(value, 2), pattern = "0\\.", replacement = "."),
    with rwf's own str_replace) is reproduced by
    formatting to 2 decimals, stripping trailing zeros the way R's
    automatic numeric-to-character conversion would (so a perfect 1.00
    renders as "1", not "1.00"), then replacing the first "0." substring
    with "." — matching R's actual (slightly quirky) label text, not just
    its intent.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import inspect
import itertools
import re
import sys
import warnings

import numpy as np
import pandas as pd
import scipy.linalg
from scipy import stats
from scipy.linalg import lapack as scipy_lapack

from pwf._r_random import get_rng
from plotnine import (
    ggplot, aes, geom_tile, geom_text, facet_grid, labs, theme,
    element_rect, element_blank, element_line, element_text, scale_fill_brewer,
)

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import gg_linewidth, gg_point, theme_bw
except ImportError:
    from _rcompat import gg_linewidth, gg_point, theme_bw

try:
    from . import _ldouble as _ld  # R's long double on every platform
    from ._rcompat import (_r_pairwise_cells, _sort_key, r_call_text, r_label, r_levels,
                           r_make_names, r_quantile7, r_round, r_sqrt)
except ImportError:
    import _ldouble as _ld
    from _rcompat import (_r_pairwise_cells, _sort_key, r_call_text, r_label, r_levels,
                          r_make_names, r_quantile7, r_round, r_sqrt)
##########################################################################################
# ALPHA (raw Cronbach's alpha from a covariance matrix)
##########################################################################################
def compute_raw_alpha(df):
    """
    Cronbach's alpha computed directly from the (pairwise-complete)
    covariance matrix of a unidimensional set of items.

    Parameters:
    df (pandas.DataFrame): Numeric item columns of a single scale.

    Returns:
    float: Cronbach's alpha.

    Examples:
    >>> import numpy as np, pandas as pd
    >>> import pwf
    >>> pwf.set_seed(12345)   # generate_correlation_matrix draws R's numbers
    >>> from pwf.functions_generate_data import generate_correlation_matrix
    >>> corr = np.full((6, 6), .5)
    >>> np.fill_diagonal(corr, 1)
    >>> df = np.round(generate_correlation_matrix(corr, nrows=1000), 0) + 5
    >>> compute_raw_alpha(df=pd.DataFrame(df))
    """
    cov = df.cov()
    k = df.shape[1]
    numerator = np.trace(cov.to_numpy())
    denominator = cov.to_numpy().sum()
    if k == 1:  # R: Inf * 0
        return float("nan")
    return k / (k - 1) * (1 - numerator / denominator)
##########################################################################################
# ALPHA DIAGNOSTICS
##########################################################################################
def compute_alpha_diagnostics(df):
    """
    Item-total correlations and alpha-if-item-removed for a
    unidimensional scale, as psych::alpha() computes them.

    Missing answers are handled as in psych::alpha(): the uncorrected
    item-total correlation uses the mean of the answered items of each
    respondent, and the corrected one (r drop) comes from the pairwise
    covariance matrix C:
    r_drop_i = sum_{j != i} C_ij / sqrt(C_ii * sum_{j, l != i} C_jl).

    Alpha needs at least two items, so on a two-item scale alpha if item
    removed is NaN (NA in rwf); psych::alpha() reports the covariance of
    the two items divided by the variance of the remaining item there.

    Parameters:
    df (pandas.DataFrame): Numeric item columns of a single scale.

    Returns:
    pandas.DataFrame: One row per item — item, alpha.if.item.removed,
    item.total.correlation, item.total.correlation.r.drop.

    Examples:
    rwf's example, without its psych::alpha(df) (pwf's report_alpha() shows those numbers):

    >>> from pwf import set_seed
    >>> from pwf.functions_generate_data import generate_correlation_matrix
    >>> set_seed(12345)
    >>> correlation_matrix = np.full((6, 6), 0.5)
    >>> np.fill_diagonal(correlation_matrix, 1)
    >>> df = generate_correlation_matrix(correlation_matrix=correlation_matrix, nrows=1000)
    >>> df = df.round(0) + 5
    >>> compute_alpha_diagnostics(df=df)
    """
    covariance_matrix = df.cov().to_numpy()
    total = df.mean(axis=1, skipna=True)
    alpha_if_removed, item_total, item_total_rdrop = [], [], []
    for i, col in enumerate(df.columns):
        rest = df.drop(columns=[col])
        # one item left has no alpha
        alpha_if_removed.append(compute_raw_alpha(rest) if df.shape[1] > 2 else np.nan)
        item_total.append(df[col].corr(total))
        others = [j for j in range(df.shape[1]) if j != i]
        covariance_rest = covariance_matrix[others, i].sum()
        variance_rest = covariance_matrix[np.ix_(others, others)].sum()
        item_total_rdrop.append(covariance_rest / np.sqrt(covariance_matrix[i, i] * variance_rest))
    return pd.DataFrame({
        "item": df.columns, "alpha.if.item.removed": alpha_if_removed,
        "item.total.correlation": item_total, "item.total.correlation.r.drop": item_total_rdrop,
    }, index=df.columns)
##########################################################################################
# MEAN SD
##########################################################################################
def compute_mean_sd_alpha(df, divisor=None):
    """
    Mean and SD of scale scores.

    Parameters:
    df (pandas.DataFrame): Numeric item columns of a single scale.
    divisor (float, optional): If given, scale score = row sum / divisor.
        If None (default), scale score = row mean.

    Returns:
    pandas.DataFrame: One row with columns MEAN, SD (or Mean, SD when
    `divisor` is given, matching R's inconsistent capitalization between
    the two branches).

    Examples:
    >>> from pwf import set_seed
    >>> from pwf.functions_generate_data import generate_correlation_matrix
    >>> set_seed(12345)
    >>> correlation_matrix = np.full((6, 6), 0.5)
    >>> np.fill_diagonal(correlation_matrix, 1)
    >>> df = generate_correlation_matrix(correlation_matrix=correlation_matrix, nrows=1000)
    >>> df = df.round(0) + 5
    >>> compute_mean_sd_alpha(df)
    >>> compute_mean_sd_alpha(df, divisor=100)
    """
    if divisor is None:
        scores = df.mean(axis=1, skipna=True)
        return pd.DataFrame({"MEAN": [scores.mean()], "SD": [scores.std(ddof=1)]})
    scores = df.sum(axis=1, skipna=True) / divisor
    return pd.DataFrame({"Mean": [scores.mean()], "SD": [scores.std(ddof=1)]})
##########################################################################################
# KEY TO CFA MODEL
##########################################################################################
def key_to_cfa_model(key):
    """
    Convert a {factor_name: [item names]} dict into a lavaan CFA model
    syntax string.

    Parameters:
    key (dict): Maps factor/trait names to lists of item column names.

    Returns:
    str: lavaan model specification, one factor definition per line.

    Examples:
    >>> key = {"f1": ["x1", "x2", "x3"], "f2": ["x4", "x5", "x6"]}
    >>> key_to_cfa_model(key)
    """
    parts = []
    for name, items in key.items():
        parts.extend([name, "=~", "+".join(items), "\n"])
    return " ".join(parts).replace(",", "")  # rwf removes every comma of the text
##########################################################################################
# PLOT MTMM
##########################################################################################
def _format_corr_label(v):
    """Round to 2dp, drop trailing zeros the way R's numeric->character conversion would, strip a leading '0.'."""
    if pd.isna(v):
        return ""
    s = f"{r_round(v, 2):.2f}".rstrip("0").rstrip(".")  # R's round()
    if s in ("", "-", "-0"):  # R writes a rounded negative zero as 0
        s = "0"
    return s.replace("0.", ".", 1)


def plot_mtmm(df, key, method, subject, title=""):
    """
    Campbell-Fiske multitrait-multimethod (MTMM) matrix, as a faceted
    tile plot: for each trait x method combination a scale score (row
    mean of items) is built, Cronbach's alpha is placed on the diagonal,
    and all scale-score pairs are correlated and classified into one of
    four MTMM relationship types.

    Parameters:
    df (pandas.DataFrame): Long-format data, one row per subject per method.
    key (dict): Maps trait names to lists of item column names.
    method (str): Column identifying the measurement method per row.
    subject (str): Column identifying the subject (for aligning scores
        across methods).
    title (str, optional): Appended to the plot title. Defaults to "".

    Returns:
    plotnine.ggplot

    Examples:
    rwf's example: lavaan::simulateData is pwf's simulate_data and sample() is get_rng().sample(),
    both on R's random numbers.

    >>> # see glm_reliability.py's __main__ block for a full worked example
    >>> from pwf import get_rng, set_seed
    >>> from pwf._sem import simulate_data
    >>> set_seed(12345)
    >>> population_model = '''t1=~x1+.9*x2+.9*x3
    ...                      t2=~x4+.9*x5+.9*x6
    ...                      t3=~x7+.9*x8+.9*x9'''
    >>> model_data = simulate_data(model=population_model, sample_nobs=1000)
    >>> rows = get_rng().sample(np.arange(1, 1001), size=1000, replace=True)
    >>> model_data = model_data.iloc[rows - 1]
    >>> model_data = pd.concat([model_data, model_data, model_data])
    >>> model_data["method"] = np.repeat(["m1", "m2", "m3"], 1000)
    >>> model_data["id"] = np.tile(np.arange(1, 1001), 3)
    >>> key = {"t1": [f"x{i}" for i in range(1, 4)], "t2": [f"x{i}" for i in range(4, 7)],
    ...        "t3": [f"x{i}" for i in range(7, 10)]}
    >>> plot_mtmm(df=model_data, key=key, method="method", subject="id")
    """
    # R builds `trait` with one row per row of `df` (not per unique subject) and relies
    # on silent vector recycling to fill it from each (usually shorter) per-method subset
    # -- correct only because the R docstring's example data happens to repeat each
    # subject's block in lockstep with `subject`'s own cycle. pandas has no such
    # recycling, and it isn't needed: indexing `trait` by unique subject directly is
    # both robust to row ordering and produces the identical correlation matrix.
    trait = pd.DataFrame(index=pd.Index(df[subject].unique(), name="subject"))
    alpha_result = {}
    for z in df[method].unique():
        subset_rows = df[method] == z
        for i, items in key.items():
            scale_data = df.loc[subset_rows, items]
            scores = scale_data.mean(axis=1, skipna=True)
            scores.index = df.loc[subset_rows, subject].to_numpy()
            trait[f"{i}.{z}"] = scores.reindex(trait.index).to_numpy()
            alpha_result[f"{i}.{z}"] = compute_raw_alpha(scale_data)
    cors = trait.corr()
    corm = cors.reset_index(names="var1").melt(id_vars="var1", var_name="var2", value_name="value")
    corm = corm[corm["var1"] != corm["var2"]]

    rel = pd.DataFrame({"var1": list(alpha_result.keys()), "value": list(alpha_result.values())})
    rel["var2"] = rel["var1"]
    rel = rel[rel["var1"].isin(cors.columns)][["var1", "var2", "value"]]
    corm = pd.concat([corm, rel], ignore_index=True)

    split1 = corm["var1"].str.split(".", n=1, expand=True)
    corm["trait_x"], corm["method_x"] = split1[0], split1[1]
    split2 = corm["var2"].str.split(".", n=1, expand=True)
    corm["trait_y"], corm["method_y"] = split2[0], split2[1]

    # R's sort() of each pair, and factor()'s levels below, follow the locale's collation (m1, m2, M3)
    pairs = [sorted(pair, key=_sort_key) for pair in zip(corm["var1"], corm["var2"])]
    corm["var1_s"] = [pair[0] for pair in pairs]
    corm["var2_s"] = [pair[1] for pair in pairs]

    same_trait = corm["trait_x"] == corm["trait_y"]
    same_method = corm["method_x"] == corm["method_y"]
    corm["type"] = np.select(
        [same_trait & ~same_method, ~same_trait & same_method, ~same_trait & ~same_method, same_trait & same_method],
        ["monotrait-heteromethod (validity)", "heterotrait-monomethod",
         "heterotrait-heteromethod", "monotrait-monomethod (reliability)"],
        default="",
    )

    trait_levels = sorted(corm["trait_x"].unique(), key=_sort_key)
    method_levels = sorted(corm["method_x"].unique(), key=_sort_key)
    corm["trait_x"] = pd.Categorical(corm["trait_x"], categories=trait_levels)
    corm["method_x"] = pd.Categorical(corm["method_x"], categories=method_levels)
    corm["trait_y"] = pd.Categorical(corm["trait_y"], categories=list(reversed(trait_levels)))
    corm["method_y"] = pd.Categorical(corm["method_y"], categories=method_levels)

    corm = corm.sort_values(["method_x", "trait_x"])
    corm = corm.drop_duplicates(subset=["var1_s", "var2_s"])
    corm = corm.rename(columns={"var1_s": "var1.s", "var2_s": "var2.s"})  # rwf's names
    corm["label"] = corm["value"].apply(_format_corr_label)

    return (ggplot(corm)
            + geom_tile(aes(x="trait_x", y="trait_y", fill="type"), size=5)
            # ggplot2 4: the text size of theme_bw(base_size = 10), 10 pt (plotnine's default is 11)
            + geom_text(aes(x="trait_x", y="trait_y", label="label"), size=10)
            + facet_grid("method_y~method_x")
            + labs(x="", y="", title=f"Multitrait Multimethod Matrix {title}")
            + theme_bw(base_size=10)
            + theme(panel_background=element_rect(colour=None), panel_grid_minor=element_blank(),
                    axis_line=element_line(), strip_background=element_blank(), panel_grid=element_blank(),
                    axis_text_x=element_text(angle=45, hjust=1), legend_title=element_blank())
            + scale_fill_brewer(type="seq", palette=1))
##########################################################################################
# R's WARNINGS AND MESSAGES (internal)
##########################################################################################
def _r_warn(message):
    """R's warning(): a RuntimeWarning with R's text (collected by the caller, e.g. pytest.warns)."""
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def _r_message(text):
    """R's message(): the text and a newline on stderr (not a warning, as in R)."""
    sys.stderr.write(text + "\n")


def _r_cov2cor(V):
    """
    stats::cov2cor (R 4.6.2): (Is * V) * Is with Is = sqrt(1 / diag(V)), NaN for a variance that is
    not positive or NA (its row and column are then NaN, with R's warning), the diagonal set to 1.
    R warns too when Is is Inf (a variance below 1 / .Machine$double.xmax).
    """
    V = np.asarray(V, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d = np.diag(V)
        positive = ~np.isnan(d) & (d > 0)
        inv_sd = np.where(positive, np.sqrt(1 / np.where(positive, d, 1.0)), np.nan)
        if not np.all(positive) or not np.all(np.isfinite(inv_sd)):
            _r_warn("diag(V) had non-positive or NA entries; the non-finite result may be dubious")
        r = (inv_sd[:, None] * V) * inv_sd[None, :]
    np.fill_diagonal(r, 1.0)
    return r


def _r_pair(x, y, cor=True):
    """
    One cell of R's cov(use = "pairwise") / cor(use = "pairwise") (see _r_pairwise_cells). Returns
    (covariance, correlation, a constant variable was met).
    """
    cov, value, zero = _r_pairwise_cells(np.reshape(x, (-1, 1)), np.reshape(y, (-1, 1)), cor)
    return float(cov[0]), float(value[0]), bool(zero[0])


def _r_cov_cor(a, cor=True):
    """
    cov(a, use = "pairwise") and cor(a, use = "pairwise") of a matrix, with R's arithmetic (see _r_pair), and
    whether R would warn "the standard deviation is zero".
    """
    a = np.asarray(a, dtype=float)
    p = a.shape[1]
    rows, cols = np.tril_indices(p)
    cov, value, zero = _r_pairwise_cells(a, a, cor, rows, cols)
    C = np.full((p, p), np.nan)
    R = np.full((p, p), np.nan)
    C[rows, cols] = C[cols, rows] = cov
    R[rows, cols] = R[cols, rows] = value
    return C, R, bool(zero.any())


def _r_pairwise(x):
    """cov and cor of a data frame, as R's use = "pairwise" gives them, and the "standard deviation is zero" flag."""
    return _r_cov_cor(x.to_numpy(dtype=float))


# cells (rows x item pairs x draws) of one long double pass of the bootstrap: the emulated long
# double (Windows) costs one vector step per row, so many draws share a pass; this bounds its memory
_BOOT_CELLS = 4_000_000


def _r_boot_covs(values, draws):
    """
    cov(x[draw, ], use = "pairwise") of each draw (row indices of values), each equal to
    _r_cov_cor(values[draw], cor=False)[0]: the draws side by side and the pairs of all of them in
    one _r_pairwise_cells call, whose sums run pair by pair, so a pair's result does not depend
    on the others.

    Parameters:
    values (numpy.ndarray): Items, one column each (NaN for a missing answer).
    draws (list): Row indices (0-based) of each bootstrap sample, all of the same length.

    Returns:
    list: One covariance matrix (numpy.ndarray) per draw.

    Examples:
    >>> values = np.array([[1.0, 2.0], [2.0, 3.0], [4.0, 3.0]])
    >>> _r_boot_covs(values, [np.array([0, 1, 2]), np.array([2, 2, 0])])
    """
    p = values.shape[1]
    rows, cols = np.tril_indices(p)
    pairs = len(rows)
    x = np.concatenate([values[d] for d in draws], axis=1)
    shift = np.repeat(np.arange(len(draws)) * p, pairs)  # draw k's columns start at k * p
    cov = _r_pairwise_cells(x, x, False, np.tile(rows, len(draws)) + shift,
                            np.tile(cols, len(draws)) + shift)[0]
    covs = []
    for k in range(len(draws)):
        C = np.full((p, p), np.nan)
        C[rows, cols] = C[cols, rows] = cov[k * pairs:(k + 1) * pairs]
        covs.append(C)
    return covs


def _r_mean(v):
    """
    R's mean() (summary.c): the long double sum / n, refined by adding the long double sum of the
    residuals / n when finite (NaN removed first).
    """
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan
    vl = _ld.array(v)
    m = _ld.seq_sum(vl) / v.size
    if np.isfinite(_ld.to_double(m)):
        m = m + _ld.seq_sum(vl - m) / v.size
    return float(_ld.to_double(m))


def _r_sd(v):
    """R's sd(v, na.rm = TRUE): the square root of var() (_r_var)."""
    return float(np.sqrt(_r_var(v)))


def _r_sum(a):
    """R's sum(): long double accumulation in column-major order, rounded to double once."""
    values = np.asarray(a, dtype=float).ravel(order="F")
    # np.float64: x / 0 is Inf, not an error
    return np.float64(_ld.to_double(_ld.seq_sum(_ld.array(values))))


def _r_col_sums(a):
    """colSums(a): the same long double accumulation per column."""
    sums = _ld.seq_sum(_ld.array(np.asarray(a, dtype=float)), axis=0)
    return np.asarray(_ld.to_double(sums), dtype=float)


def _r_var(v):
    """var(v, na.rm = TRUE) of one vector (see _r_col_vars); NaN for fewer than two values."""
    v = np.asarray(v, dtype=float)
    return np.float64(_r_col_vars(v[~np.isnan(v)].reshape(-1, 1))[0])


def _r_col_vars(values):
    """
    var(x, na.rm = TRUE) of each column (cov.c's complete-case path): the mean as cov.c's MEAN gives
    it (long double, refined, stored as a double), then the long double sum of the squared
    differences / (n - 1); NaN for fewer than two values. All columns at once: the missing values
    add exact zeros, which leave a long double sum as it is.
    """
    values = np.asarray(values, dtype=float)
    answered = ~np.isnan(values)
    n = answered.sum(axis=0)
    divisor = np.maximum(n, 1).astype(float)
    vl = _ld.array(np.where(answered, values, 0.0))
    m = _ld.seq_sum(vl) / divisor
    finite = np.isfinite(_ld.to_double(m))
    m = _ld.where(finite, m + _ld.seq_sum(_ld.where(answered, vl - m, 0.0)) / divisor, m)
    # (xx[k] - xxm) * (xx[k] - xxm) with the mean as a double, the differences in long double (gcc)
    d = _ld.where(answered, vl - np.asarray(_ld.to_double(m), dtype=float), 0.0)
    var = _ld.to_double(_ld.seq_sum(d * d) / np.maximum(n - 1, 1).astype(float))
    return np.where(n < 2, np.nan, var)


def _r_matmul(a, b):
    """
    a %*% b: for finite numbers the reference BLAS's dgemm (_r_dgemm), with NaN or Inf R's own loop
    (simple_matprod), which adds the products in the same order in double (not long double), so
    _r_dgemm gives it too.
    """
    with np.errstate(invalid="ignore", over="ignore"):  # NaN and Inf as R's IEEE arithmetic
        return _r_dgemm(a, b)


def _r_dgemm(a, b):
    """
    a %*% b as the reference BLAS's dgemm adds it (the BLAS of R for Windows and of the references):
    C[, j] += B[l, j] * A[, l] for l in order, in double. Optimized BLAS (numpy's OpenBLAS) add in
    another order and with fma, so their last bits differ by build and CPU.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    out = np.zeros((a.shape[0], b.shape[1]))
    for k in range(a.shape[1]):
        out = out + a[:, [k]] * b[[k], :]
    return out


def _r_row_scores(values, cumulative):
    """rowSums / rowMeans(x, na.rm = TRUE): long double sums, NaN (0/0) for a row without an answer in the mean."""
    answered = ~np.isnan(values)
    sums = _ld.seq_sum(_ld.array(np.where(answered, values, 0.0)), axis=1)
    if cumulative:
        return np.asarray(_ld.to_double(sums), dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(_ld.to_double(sums / answered.sum(axis=1).astype(float)), dtype=float)


def _r_col_means(values):
    """colMeans(x, na.rm = TRUE): the long double sum over the answered values / their number."""
    answered = ~np.isnan(values)
    sums = _ld.seq_sum(_ld.array(np.where(answered, values, 0.0)), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(_ld.to_double(sums / answered.sum(axis=0).astype(float)), dtype=float)
##########################################################################################
# SMC (internal, mirrors psych::smc, also with NA in the correlations)
##########################################################################################
def _pinv(R):
    """psych::Pinv: the SVD pseudo-inverse (R's svd() refuses empty and non-finite input)."""
    if R.size == 0:
        raise ValueError("a dimension is zero")
    if not np.all(np.isfinite(R)):
        raise ValueError("infinite or missing values in 'x'")
    u, d, vt = np.linalg.svd(R, full_matrices=False)  # R: dgesdd with jobz = "S"
    keep = d > max(np.sqrt(np.finfo(float).eps) * d[0], 0)
    # psych: v %*% (1 / d * t(u)): the scaling goes on t(u) first, as R rounds it
    return _r_dgemm(vt.T[:, keep], (1 / d[keep])[:, None] * u[:, keep].T)


def _na_removal_order(R):
    """
    The variables psych::smc (and principal) drop one round at a time to get rid of the NA in R: each round
    takes the variable(s) with the most NA cells, R[-wcl, -wcl] is tested again, and the next round's positions
    are counted in the already reduced matrix but added to the same list (psych's own quirk, kept). 1-based.
    """
    wcl = []
    reduced = R
    for _ in range(10 * R.shape[0] + 10):
        cells = np.argwhere(np.isnan(reduced))
        counts = np.bincount(cells.ravel(), minlength=reduced.shape[0])
        wcl += [int(i) + 1 for i in np.flatnonzero(counts == counts.max())]
        keep = [i for i in range(R.shape[0]) if (i + 1) not in wcl]
        reduced = R[np.ix_(keep, keep)]
        if not np.isnan(reduced).any():
            return wcl
    raise RuntimeError("psych::smc's NA loop does not end (R hangs here)")


def _smc(R, names=None):
    """
    psych::smc of a correlation matrix: the squared multiple correlation of each variable with the others, from
    the SVD pseudo-inverse, > 1 set to 1 and < 0 set to 0 (a message each). With NA in R the variables with the
    most NA are left out, their values replaced by their largest absolute correlation (a warning), as psych does,
    quirks included; psych's own errors are raised ("a dimension is zero", "infinite or missing values in 'x'").
    """
    R = np.asarray(R, dtype=float)
    p = R.shape[0]
    names = [f"V{i + 1}" for i in range(p)] if names is None else list(names)
    R = _r_cov2cor(R)
    wcl = wcc = maxr = None
    kept = list(range(p))
    if np.isnan(R).any():
        offdiag = R.copy()
        np.fill_diagonal(offdiag, 0)
        maxr = np.nanmax(np.abs(offdiag), axis=0)
        wcl = _na_removal_order(R)
        _r_warn("Missing values (NAs) in the correlation matrix do not allow for SMC's to be found for all "
                "variables.  \nI will try to estimate SMCs for those variables by their non-NA  correlations.")
        print("\nSMC(s) for variables ", *[names[i - 1] for i in wcl],
              "were replaced (if possible) with smcs based upon their  (its) non-NA correlations\n")
        wcc = sorted({int(i) + 1 for i in np.argwhere(np.isnan(R[:, [i - 1 for i in wcl]]))[:, 0]})
        # R[-wcc, -wcc] with an empty wcc selects nothing
        temp = R[np.ix_([i for i in range(p) if (i + 1) not in wcc], [i for i in range(p) if (i + 1) not in wcc])] \
            if wcc else np.empty((0, 0))
        kept = [i for i in range(p) if (i + 1) not in wcl]
        R = R[np.ix_(kept, kept)]
    inverse = _pinv(R)
    with np.errstate(divide="ignore", invalid="ignore"):
        smc = 1 - 1 / np.diag(inverse)
    if wcl is not None and temp.size > 0:
        _pinv(temp)  # psych computes it (and fails on NA in it); only its names are lost, so it is never used
    if np.all(np.isnan(smc)):
        _r_message("Something is seriously wrong the correlation matrix.\nIn smc, smcs were set to 1.0")
        smc[np.isnan(smc)] = 1
    if np.nanmax(smc) > 1:
        _r_message("In smc, smcs > 1 were set to 1.0")
        smc[smc > 1] = 1
    if np.nanmin(smc) < 0:
        _r_message("In smc, smcs < 0 were set to .0")
        smc[smc < 0] = 0
    smc_all = np.full(p, np.nan)
    if wcl is None:
        smc_all[:] = smc
    elif len(kept) > 1:  # a single variable left has no names in R, so nothing is matched
        smc_all[kept] = smc
    if maxr is not None and np.isnan(smc_all).any():
        _r_warn("The SMCs with NA values were replaced by their maximum correlation.")
        print("\nSMC(s) for variables ", *[names[i] for i in np.flatnonzero(np.isnan(smc_all))],
              "were replaced with their maximum correlation \n")
        smc_all[np.isnan(smc_all)] = maxr[np.isnan(smc_all)]
    return smc_all
##########################################################################################
# PRINCIPAL (internal, the checks of psych::principal that psych::alpha runs)
##########################################################################################
def _principal_checks(r, names):
    """
    What psych::principal(x, scores = FALSE) does that psych::alpha shows: an error for NA in the correlations,
    the warnings of factor.stats (a correlation matrix that is not positive definite, a singular model) and the
    first component's loadings, returned.
    """
    if np.isnan(r).any():
        wcl = _na_removal_order(r)
        print("\nLikely variables with missing values are ", *[names[i - 1] for i in wcl], " \n")
        raise ValueError("I am sorry: missing values (NAs) in the correlation matrix do not allow me to "
                         "continue.\nPlease drop those variables and try again.")
    # R's eigen() of a symmetric matrix is LAPACK's dsyevr: its rounding decides whether a zero eigenvalue is
    # -1e-16 or +1e-16, which is what cor.smooth's test sees
    values, vectors = scipy.linalg.eigh(r, driver="evr")
    values, vectors = values[::-1], vectors[:, ::-1]
    eps = np.finfo(float).eps
    loadings = vectors[:, 0] * np.sqrt(max(values[0], eps))
    if loadings.sum() < 0:
        loadings = -loadings
    # fa.stats: r <- cor.smooth(r) (a warning when r is not positive definite), then solve(model, r)
    smoothed = r
    # A singular r has a smallest eigenvalue of pure rounding (-9e-16 in R, +2e-16 in another LAPACK build), so
    # anything within the numerical-rank tolerance counts as not positive definite, which is what R's rounding gives
    # in practice for the rank-deficient matrices that matter here (R: min < .Machine$double.eps).
    if values.min() < max(eps, values.max() * len(values) * eps):
        _r_warn("Matrix was not positive definite, smoothing was done")
        floor = np.where(values < 1e-12, 100e-12, values)
        floor = floor * len(values) / floor.sum()
        smoothed = _r_cov2cor(_r_dgemm(vectors * floor, vectors.T))  # R: two dgemm products
    model = np.outer(loadings, loadings)
    np.fill_diagonal(model, np.diag(r))
    lu, piv, info = scipy_lapack.dgetrf(model)
    rcond = 0.0
    if info == 0:
        rcond = scipy_lapack.dgecon(lu, np.linalg.norm(model, 1), norm="1")[0]
    if info > 0 or rcond < eps:
        _r_warn("the model inverse times the r matrix is singular, replaced with Identity matrix which means "
                "fits are wrong")
    elif np.linalg.slogdet(np.linalg.solve(model, smoothed))[0] < 0:
        _r_warn("NaNs produced")  # log(det(m.inv.r)) of a negative determinant
    return loadings
##########################################################################################
# ALPHA STATS (internal, mirrors psych::alpha's alpha.1(C,R) helper)
##########################################################################################
def _alpha_stats(C, R):
    """
    psych's alpha.1(C, R): raw and standardized alpha, G6, average r, S/N, Feldt's Q, the two goodness-of-fit
    indices (psych's "Unidim" and "Goodfit"), and the variance and median of the inter-item correlations.
    Degenerate matrices (NaN, zero sums) give R's NaN / Inf, not Python errors.
    """
    n = float(C.shape[0])
    with np.errstate(all="ignore"):
        trC = _r_sum(np.diag(C))
        sumC = _r_sum(C)
        alpha_raw = (1 - trC / sumC) * (n / (n - 1))
        sumR = _r_sum(R)
        alpha_std = (1 - n / sumR) * (n / (n - 1))
        smc_r = _smc(R)
        g6 = 1 - (n - _r_sum(smc_r)) / sumR
        av_r = (sumR - n) / (n * (n - 1))
        lower = R[np.tril_indices(int(n), k=-1)]
        var_r = _r_var(lower)  # psych: var/median with na.rm = TRUE
        lower = lower[~np.isnan(lower)]
        med_r = np.median(lower) if lower.size else np.nan
        residual = R - av_r
        gf1 = 1 - _r_sum(residual ** 2) / _r_sum(R ** 2)
        # psych: Rd <- R - diag(R) takes each row's own diagonal element off its whole row
        r_off = R - np.diag(R)[:, None]
        np.fill_diagonal(residual, 0)
        gf1_off = 1 - _r_sum(residual ** 2) / _r_sum(r_off ** 2)
        sn = n * av_r / (1 - av_r)
        cc = _r_matmul(C, C)
        q = (2 * n ** 2 / ((n - 1) ** 2 * (sumC ** 3))) * \
            (sumC * (_r_sum(np.diag(cc)) + trC ** 2) - 2 * (trC * _r_sum(cc)))
    return {"raw": alpha_raw, "std": alpha_std, "G6": g6, "av_r": av_r, "sn": sn, "Q": q, "GF1": gf1,
            "GF1_off": gf1_off, "var_r": var_r, "med_r": med_r}
##########################################################################################
# REVERSE CODE (internal, mirrors psych::reverse.code)
##########################################################################################
def _reverse_code(df, keys, mini=None, maxi=None):
    """
    psych::reverse.code, as rwf uses it: reversed items are renamed "item-", which rwf keeps (data.frame(check.names = FALSE)), not
    "item." (R's make.names). Keys follow psych: a vector of 1 / -1 (any number multiplies the item), or, shorter
    than the number of items, the positions (or names) of the items to reverse. No keys for a scale (None) keep
    every item as it is. Like psych, a result beyond +-999 becomes NA. mini and maxi are one number each (rwf
    repeats them for every item) or None, the item's own minimum and maximum.
    """
    nvar = df.shape[1]
    values = df.to_numpy(dtype=float)
    col_max = np.full(nvar, float(maxi)) if maxi is not None else np.nanmax(values, axis=0)
    col_min = np.full(nvar, float(mini)) if mini is not None else np.nanmin(values, axis=0)
    col_adj = col_max + col_min
    keys = [] if keys is None else list(np.atleast_1d(keys))
    if len(keys) < nvar:
        position = [list(df.columns).index(k) if isinstance(k, str) else int(k) - 1 for k in keys]
        keys = np.ones(nvar)
        keys[position] = -1
    keys = np.asarray(keys, dtype=float)
    adj = np.abs(keys * col_adj)
    adj[keys > 0] = 0
    new = values * keys + adj
    new[np.abs(new) > 999] = np.nan
    out = pd.DataFrame(new, columns=[f"{col}-" if k < 0 else str(col)
                                     for col, k in zip(df.columns, keys)], index=df.index)
    return out
##########################################################################################
# RESPONSE FREQUENCY (internal, mirrors psych::responseFrequency)
##########################################################################################
def _response_frequency(df, max_categories=10):
    """
    psych::responseFrequency: for each item, the share of each response value
    among its answered cases (the values seen in any item, sorted, named as
    R's as.character() names them), then "miss", the share unanswered. Items
    whose range exceeds max_categories are left out; None when there are more
    than max_categories values (counting NA) or the first item has more.
    """
    ranges = df.max() - df.min()
    items = df.loc[:, ranges < max_categories + 1]
    values = pd.unique(items.to_numpy().ravel(order="F"))  # unique(as.vector(unlist(items))), NA included
    if (ranges > max_categories).all() or items.iloc[:, 0].nunique() > max_categories or len(values) > max_categories:
        return None
    observed = sorted(v for v in values if not pd.isna(v))
    # psych counts table() of each item with one row of every value added, minus 1: table's levels
    # are as.character()'s 15 digits, so values that differ further share a level and its count
    # keeps one added row too many (psych's own quirk, kept)
    label_of = {v: r_label(v) for v in observed}
    labels = items.apply(lambda column: column.map(label_of))
    added = pd.Series(list(label_of.values())).value_counts()
    counts = pd.DataFrame({label: (labels == label).sum() + added[label] - 1
                           for label in dict.fromkeys(r_label(v) for v in observed)})
    answered = counts.sum(axis=1)
    frequency = counts.div(answered, axis=0)
    frequency["miss"] = 1 - answered / len(items)
    return frequency
##########################################################################################
# REPORT ALPHA COMMENTS AND CALL (internal, rwf's texts)
##########################################################################################
def _r_to_string(parts):
    """R's toString(): the parts joined by ", "."""
    return ", ".join(parts)


# the classes of George and Mallery (2003), the bounds of alpha_criterion in report_alpha
_ALPHA_BANDS = [
    "\n\n.90 or more: Excellent (however check for multicollinearity problems)", "\n\n.80 to .90: Good",
    "\n\n.70 to .80: Acceptable", "\n\n.60 to .70: Questionable", "\n\n.50 to .60: Poor", "\n\nbelow .50: Unacceptable",
    "\n\nan alpha on a boundary gets the higher class (George & Mallery, 2003)"]

# rwf's comments on report_alpha's column headers
_ALPHA_COMMENT = {
    "raw_alpha": _r_to_string([
        "Cronbach's alpha", "\n\nalpha based on covariances",
        "\n\nLambda 3=(n)/(n-1)(1-tr(Vx)/(Vx) = (n)/(n-1)(Vx-tr(Vx)/Vx=alpha",
        "\n\nred when below .70, the lowest Acceptable alpha", *_ALPHA_BANDS]),
    "std_alpha": "standardized alpha based on correlations",
    "g6(smc)": _r_to_string([
        "Guttman's Lambda 6 reliability", "\nsquared multiple correlation",
        "\n\nconsiders the amount of variance in each item that can be accounted for the linear regression of all "
        "of the other items",
        "\n\nfrom the correlation matrix R: lambda 6 = 1 - sum(1 - smc) / sum(R)", "\n\nif equal item loadings alpha>G6",
        "\nif unequal item loadings alpha<G6", "\nif there is a general factor alpha<G6"]),
    "average_r": "average interitem correlation",
    "median_r": "median interitem correlation",
    "s/n": _r_to_string([
        "signal to noise ratio",
        "\n\nindex of the quality of the test that is linear with the number of items and the average correlation",
        "\n\n s/n = n r/(1-r)"]),
    "ase": "alpha standard error",
    "var_r": "variance of the interitem correlations",
    "dimension": "name of the scale",
    "items": "number of items in the scale",
    "question": "item, followed by its question when questions is given",
    "goodfit": "fit of a one-factor model to the off-diagonal correlations (psych's Goodfit; 1 is a perfect fit)",
    "mean": _r_to_string([
        "for total statistics:",
        "\nmean of the scale formed by averaging or summing the items (depending upon the cumulative option)",
        "\n\nfor item statistics:", "\nmean of each item"]),
    "sd": _r_to_string([
        "for total statistics:", "\nstandard deviation of the scale scores (of the mean scores, or of the sum scores when cumulative = TRUE)", "\n\nfor item statistics:",
        "\nstandard deviation of each item"]),
    "alpha_drop": "A data frame with all of the above for the case of each item being removed one by one.",
    "n": "number of answers to the item",
    "raw_r": "correlation of each item with the total score, not corrected for item overlap",
    "std_r": "correlation of each item with the total score (not corrected for item overlap) if the items were all "
             "standardized",
    "r_cor": "item whole correlation corrected for item overlap and scale reliability",
    "r_drop": "item whole correlation for this item against the scale without this item",
    "scores": _r_to_string([
        "scores are by default the average response for all items that a participant took",
        "\nIf cumulative=TRUE, then these are sum scores."]),
    "boot_ci_2_5%": "lower bound of the 95% bootstrap interval of alpha: the 2.5th percentile of the bootstrap alphas",
    "boot_ci_50%": "median of the bootstrap alphas (the 50th percentile, not an interval bound)",
    "boot_ci_97_5%": "upper bound of the 95% bootstrap interval of alpha: the 97.5th percentile of the bootstrap "
                     "alphas",
    "miss": "proportion of respondents who skipped the item",
    # psych names this column of alpha.drop "alpha se", and ase in the total statistics
    "alpha se": "alpha standard error",
    "med_r": "median interitem correlation",
    "unidim": "index of unidimensionality",
    "kaiser_criterion": "number of eigenvalues > 1",
    "alpha_criterion": _r_to_string(["class of raw_alpha", *_ALPHA_BANDS]),
}

# on the if dropped sheet raw_alpha is the alpha without the item: red when it is higher than the scale's alpha
_ALPHA_COMMENT_DROPPED = {
    **_ALPHA_COMMENT,
    "raw_alpha": "alpha of the scale without this item; red when it is higher than scale_alpha, so removing the item "
                 "would raise alpha",
    "scale_alpha": "alpha of the whole scale; red when below .70",
    "std_alpha": "standardized alpha of the scale without this item",
    "g6(smc)": "Guttman's lambda 6 of the scale without this item",
    "average_r": "average interitem correlation of the scale without this item",
    "s/n": "signal to noise ratio of the scale without this item",
    "alpha se": "standard error of alpha of the scale without this item",
    "var_r": "variance of the interitem correlations of the scale without this item",
    "med_r": "median interitem correlation of the scale without this item",
}

# psych stores Q in the ase column of the bootstrap samples, not a standard error
_ALPHA_COMMENT_BOOT = {
    **_ALPHA_COMMENT,
    "ase": "Q of psych::alpha() for this bootstrap sample, not a standard error: the standard error of alpha is "
           "sqrt(Q / n)",
}


def _alpha_call(df, key, questions, reverse, mini, maxi, file, cumulative, n_iter,
                check_keys=False):
    """The "call" sheet's text, as rwf's (its R call, quotes and spaces removed) from the given arguments."""
    return r_call_text("report_alpha", [
        ("df", df), ("key", key), ("questions", questions), ("reverse", reverse), ("mini", mini), ("maxi", maxi),
        ("file", file), ("cumulative", cumulative or None),
        ("n_iter", n_iter if n_iter != 1 else None), ("check_keys", check_keys or None)],
        inspect.currentframe().f_back.f_back)
##########################################################################################
# PSYCH ALPHA (internal, mirrors the bulk of psych::alpha)
##########################################################################################
def _r_all_equal(target, current, tolerance):
    """
    isTRUE(all.equal(target, current, tolerance)) of two numeric vectors: the same NA, then the
    mean absolute difference of the unequal values, relative to their mean absolute target when
    that is above the tolerance.
    """
    target, current = np.asarray(target, dtype=float), np.asarray(current, dtype=float)
    missing = np.isnan(target)
    if np.any(missing != np.isnan(current)):
        return False
    same = missing | (target == current)
    if same.all():
        return True
    target, current = target[~same], current[~same]
    with np.errstate(invalid="ignore", over="ignore"):
        difference = np.sum(np.abs(target - current)) / target.size
        scale = np.sum(np.abs(target)) / target.size
        if np.isfinite(scale) and scale > tolerance:
            difference = difference / scale
    return not (np.isnan(difference) or difference > tolerance)


def _is_covariance(x):
    """
    psych's isCovariance of a data frame: as many rows as columns and isSymmetric(tol = 10000 *
    eps), whose pre-tests compare rows and columns 1, 2, n - 1 and n with tol1 = 8 * tol first.
    """
    values = x.to_numpy(dtype=float)
    n = values.shape[0]
    if n != values.shape[1]:
        return False
    tolerance = 10000 * np.finfo(float).eps
    for i in dict.fromkeys([0, 1, n - 2, n - 1]):
        if 0 <= i < n and not _r_all_equal(values[i, :], values[:, i], 8 * tolerance):
            return False
    return _r_all_equal(values.ravel(order="F"), values.T.ravel(order="F"), tolerance)


def _psych_alpha(df, cumulative=False, n_iter=1, check_keys=False):
    """
    psych::alpha(df, cumulative = cumulative, n.iter = n_iter, check.keys = check_keys) as rwf
    calls it, step by step in psych's order, so that its warnings, messages and errors come in R's
    order: items without variance are dropped (a warning; the deleted items still count in the
    score), the correlations must have no NA (principal's error), items that correlate negatively
    with the first component warn, and the bootstrap stops with psych's own errors. With check_keys
    those items are reversed instead (named "item-"), by the largest plus the smallest answer of
    all the items, after the response frequencies and correlations were taken.
    """
    x = df
    nvar = x.shape[1]
    nsub = x.shape[0]
    # psych takes square symmetric data for a covariance matrix, and cov2cor refuses a data frame
    if _is_covariance(x):
        raise ValueError("'V' is not a square numeric matrix")
    item_sd = np.sqrt(_r_col_vars(x.to_numpy(dtype=float)))  # apply(x, 2, sd, na.rm = TRUE)
    bad = (item_sd <= 0) | np.isnan(item_sd)
    n_bad = int(bad.sum())
    first_bad = None
    if n_bad:
        for name in x.columns[bad]:
            _r_warn(f"Item = {name} had no variance and was deleted but still is counted in the score")
        first_bad = x.iloc[0][bad]
        x = x.loc[:, ~bad]
        nvar -= n_bad
        if nvar == 0:  # responseFrequency finds no item, then cov() has nothing to work with
            _r_warn("no non-missing arguments to min; returning Inf")
            _r_message("Number of categories should be increased  in order to count frequencies. ")
            raise ValueError("'x' is empty")
        if nvar == 1:  # x[, -bad] is then a vector and apply() fails in responseFrequency
            raise ValueError("dim(X) must have a positive length")
    frequency = _response_frequency(x)
    if frequency is None:
        _r_message("Number of categories should be increased  in order to count frequencies. ")
    C, R, sd_zero = _r_pairwise(x)
    if sd_zero:
        _r_warn("the standard deviation is zero")
    # principal(x): its own cor(x, use = "pairwise"), so the same warning again
    if sd_zero:
        _r_warn("the standard deviation is zero")
    loadings = _principal_checks(R, list(x.columns))
    if np.any(loadings < 0) and check_keys:
        _r_warn("Some items were negatively correlated with the first principal component and were "
                "automatically reversed.\n This is indicated by a negative sign for the variable "
                "name.")
        # psych: keys <- 1 - 2 * (loadings < 0); R and C get the keys' signs, and x is reversed by
        # the largest plus the smallest value of x
        flip = loadings < 0
        signs = np.where(flip, -1.0, 1.0)
        R = R * np.outer(signs, signs)
        C = C * np.outer(signs, signs)
        values = x.to_numpy(dtype=float, copy=True)
        adjust = np.nanmax(values) + np.nanmin(values)
        values[:, flip] = adjust - values[:, flip]
        x = pd.DataFrame(values, index=x.index,
                         columns=[f"{c}-" if f else c for c, f in zip(x.columns, flip)])
    elif np.any(loadings < 0):
        _r_warn("Some items were negatively correlated with the first principal component and probably \n"
                "should be reversed.  \nTo do this, run the function again with the 'check.keys=TRUE' option")
        print("Some items (", *[str(c) for c in x.columns[loadings < 0]],
              ") were negatively correlated with the first principal component and \nprobably should be "
              "reversed.  \nTo do this, run the function again with the 'check.keys=TRUE' option", end="")

    total_scores = pd.Series(_r_row_scores(x.to_numpy(dtype=float), cumulative), index=x.index)
    if n_bad:
        sum_bad = first_bad.sum(skipna=True)
        total_scores = (total_scores + sum_bad if cumulative else
                        (nvar * total_scores + sum_bad) / (nvar + n_bad))
    mean_total = _r_mean(total_scores)
    sd_total = _r_sd(total_scores)
    # cor(total, x, use = "pairwise")
    values = x.to_numpy(dtype=float)
    totals = total_scores.to_numpy(dtype=float)[:, None]
    items = np.arange(values.shape[1])
    _, raw_r, zero = _r_pairwise_cells(totals, values, True, np.zeros_like(items), items)
    if zero.any():
        _r_warn("the standard deviation is zero")

    stats = _alpha_stats(C, R)
    drop_rows = []
    if nvar > 2:
        for i in range(nvar):
            idx = [j for j in range(nvar) if j != i]
            drop_rows.append(_alpha_stats(C[np.ix_(idx, idx)], R[np.ix_(idx, idx)]))
        drop = [[s["raw"], s["std"], s["G6"], s["av_r"], s["sn"], s["Q"], s["var_r"], s["med_r"]]
                for s in drop_rows]
    else:  # two items: psych writes the two rows by hand (no alpha.1), and calls smc(R) for each
        with np.errstate(all="ignore"):
            drop = [[C[0, 1] / C[1, 1], R[0, 1], _smc(R)[0], R[0, 1], R[0, 1] / (1 - R[0, 1]), np.nan, 0.0, R[0, 1]],
                    [C[0, 1] / C[0, 0], R[0, 1], _smc(R)[0], R[0, 1], R[0, 1] / (1 - R[0, 1]), np.nan, 0.0, R[0, 1]]]
    drop = np.array(drop, dtype=float)
    if nsub > nvar:
        drop[:, 5] = r_sqrt(drop[:, 5] / nsub)
        alpha_drop = pd.DataFrame(drop, index=x.columns, columns=[
            "raw_alpha", "std.alpha", "G6(smc)", "average_r", "S/N", "alpha se", "var.r", "med.r"])
    else:
        alpha_drop = pd.DataFrame(np.delete(drop, 5, axis=1), index=x.columns, columns=[
            "raw_alpha", "std.alpha", "G6(smc)", "average_r", "S/N", "var.r", "med.r"])

    with np.errstate(all="ignore"):
        item_r = _r_col_sums(R) / r_sqrt(_r_sum(R))
        rc = R.copy()
        np.fill_diagonal(rc, _smc(R))
        item_rc = _r_col_sums(rc) / r_sqrt(_r_sum(rc))
        r_drop = np.zeros(nvar)
        for i in range(nvar):
            idx = [j for j in range(nvar) if j != i]
            v_drop = _r_sum(C[np.ix_(idx, idx)])
            c_drop = _r_sum(C[:, i]) - C[i, i]
            r_drop[i] = c_drop / r_sqrt(C[i, i] * v_drop)
        item_stats = pd.DataFrame({
            "n": x.notna().sum().to_numpy(), "raw_r": raw_r, "std_r": item_r, "r_cor": item_rc, "r_drop": r_drop,
            "mean": _r_col_means(values), "sd": np.sqrt(_r_col_vars(values)),
        }, index=x.columns)
        ase = r_sqrt(stats["Q"] / nsub)
    # by position: reversed items are renamed, the frequencies keep their names
    if frequency is not None:
        item_stats = pd.concat([item_stats, frequency.set_axis(item_stats.index)], axis=1)
    total = pd.Series({
        "raw_alpha": stats["raw"], "std_alpha": stats["std"], "G6(smc)": stats["G6"],
        "average_r": stats["av_r"], "S/N": stats["sn"], "ase": float(ase),
        "mean": mean_total, "sd": sd_total, "median_r": stats["med_r"],
    })

    boot = None
    boot_ci = None
    if n_iter > 1:
        boot_rows = []
        values = x.to_numpy(dtype=float)
        per_pass = max(1, _BOOT_CELLS // max(1, nsub * nvar * (nvar + 1) // 2))
        for start in range(0, n_iter, per_pass):
            # psych draws a sample and computes its statistics, draw after draw; no statistic draws
            # random numbers, so the draws of a pass come first and their covariances share one
            # long double pass (_r_boot_covs)
            state = get_rng().random_seed
            draws = [get_rng().sample_int(nsub, replace=True) - 1  # x[sample.int(nsub, replace = TRUE), ]
                     for _ in range(min(per_pass, n_iter - start))]
            for k, Ci in enumerate(_r_boot_covs(values, draws)):
                try:
                    s = _alpha_stats(Ci, _r_cov2cor(Ci))  # psych: R <- cov2cor(C), the diagonal 1 even for a constant item
                except Exception:
                    # R stops at this draw: leave its generator where R leaves it
                    get_rng().random_seed = state
                    for _ in range(k + 1):
                        get_rng().sample_int(nsub, replace=True)
                    raise
                boot_rows.append({"raw_alpha": s["raw"], "std.alpha": s["std"], "G6(smc)": s["G6"],
                                   "average_r": s["av_r"], "s/n": s["sn"], "ase": s["Q"], "Unidim": s["GF1"],
                                   "Goodfit": s["GF1_off"], "var.r": s["var_r"], "median.r": s["med_r"]})
        boot = pd.DataFrame(boot_rows)
        if boot["raw_alpha"].isna().any():
            raise ValueError("missing values and NaN's not allowed if 'na.rm' is FALSE")  # quantile()
        q = r_quantile7(boot["raw_alpha"].to_numpy(), [.025, .5, .975])  # R's type 7, with Inf
        boot_ci = {"2.5%": q[0], "50%": q[1], "97.5%": q[2]}

    return {"nvar": nvar, "total": total, "item_stats": item_stats, "alpha_drop": alpha_drop,
            "boot": boot, "boot_ci": boot_ci, "has_frequency": frequency is not None}
##########################################################################################
# REPORT ALPHA HELPERS (internal)
##########################################################################################
def _kaiser_criterion(temp):
    """
    rwf's number of eigenvalues > 1 of cor(temp, use = "pairwise.complete.obs"). When eigen() fails (a NaN in the
    correlations: a constant item) rwf's try() leaves eigenvalues at NA, and length(NA[NA > 1]) is 1.
    """
    _, R, sd_zero = _r_pairwise(temp)
    if sd_zero:
        _r_warn("the standard deviation is zero")
    if not np.all(np.isfinite(R)):
        _r_message("Error in eigen(cor(temp, use = \"pairwise.complete.obs\")) : \n"
                   "  infinite or missing values in 'x'")
        return 1
    return int(np.sum(scipy.linalg.eigh(R, eigvals_only=True, driver="evr") > 1))


def _question_labels(names, labels, given, has_frequency):
    """
    rwf's data.frame(dimension, question = paste(row.names(alpha.drop), questions[[sc]]), raw_alpha,
    result$item.stats, result$response.freq), by R's rules: paste recycles the shorter vector (a scale without
    questions gives "item "); data.frame() recycles whole multiples only and refuses the rest; and a NULL
    response.freq (more than 10 response values) has zero rows, which it refuses for any scale. Returns the
    labels and how many times the item rows are repeated.
    """
    labels = [] if labels is None else list(labels)
    length = max(len(names), len(labels)) if given and labels else len(names)
    rows = [1, length, 1, len(names)] + ([] if has_frequency else [0])
    if not has_frequency or length % len(names):
        unique = list(dict.fromkeys(rows))
        if len(unique) > 1:
            raise ValueError("arguments imply differing number of rows: " + ", ".join(str(r) for r in unique))
    if not given:
        return list(names), 1
    if not labels:
        return [f"{name} " for name in names], 1
    return [f"{names[i % len(names)]} {labels[i % len(labels)]}" for i in range(length)], length // len(names)
##########################################################################################
# ALPHA OUTPUT
##########################################################################################
def report_alpha(df, key=None, questions=None, reverse=None, mini=None, maxi=None, file=None,
                  cumulative=False, n_iter=1, check_keys=False):
    """
    Cronbach's alpha reliability report for one or more scales, with item-
    level diagnostics and optional Excel export. See module docstring for
    exactly which psych::alpha() statistics are reproduced.

    Each scale is classified by its alpha after George and Mallery (2003):
    Excellent .90 or more, Good .80 to .90, Acceptable .70 to .80,
    Questionable .60 to .70, Poor .50 to .60 and Unacceptable below .50;
    an alpha on a boundary gets the higher class. In the workbook, red
    marks alphas below .70, the lowest Acceptable alpha, and, on the if
    dropped sheet, an alpha without the item that is higher than the alpha
    of the scale.

    Parameters:
    df (pandas.DataFrame): All item columns.
    key (dict, optional): Maps scale name -> list of item column names. If
        None (default), all of df's columns form one scale, "dimension".
    questions (dict, optional): Same structure as `key`, question label
        strings appended to item names in the output. Defaults to None.
    reverse (dict, optional): Same structure as `key`, sign vectors (1 =
        keep, -1 = reverse) per scale. Defaults to None (no reversal).
    mini, maxi (float, optional): Lowest and highest possible rating, used
        for item reversal. If None (default), each item's own lowest and
        highest rating in the data is used.
    file (str, optional): Output filename (without extension) of an Excel
        workbook with the sheets total statistics, bootstrap (with
        n_iter > 1), item statistics, if dropped and call. Defaults to None
        (no file).
    cumulative (bool, optional): If True, scale scores are row sums
        instead of row means. Defaults to False.
    n_iter (int, optional): Bootstrap iterations for alpha's CI (rwf: psych's
        n.iter). 1 (default) skips the bootstrap. The draws come from pwf's
        session generator (pwf.set_seed), one sample.int(nsub, replace = TRUE)
        per iteration, scale after scale in the order of `key`: equal to rwf
        after set.seed() with options(mc.cores = 1).
    check_keys (bool, optional): rwf: psych's check.keys. If True, items
        that correlate negatively with the first principal component are
        reversed (a warning), by the highest plus the lowest rating of all
        the scale's items (those without variance left out), and named
        "item-". Defaults to False (a warning that suggests it).

    Returns:
    dict: result_total (the statistics of each scale, with the 2.5th, 50th
    and 97.5th percentiles of the bootstrap alphas when n_iter > 1: a 95%
    percentile interval and its median), result_boot (the statistics of
    each bootstrap sample, one row per sample), result_item_statistics,
    result_dropped.

    Examples:
    >>> import numpy as np, pandas as pd
    >>> import pwf
    >>> from pwf.functions_generate_data import generate_correlation_matrix
    >>> # the data and the bootstrap draws of rwf's example (set.seed, options(mc.cores = 1))
    >>> pwf.set_seed(12345)
    >>> corr = np.full((6, 6), .5)
    >>> np.fill_diagonal(corr, 1)
    >>> df = pd.DataFrame(np.round(generate_correlation_matrix(corr, nrows=1000), 0) + 5,
    ...                   columns=["X1", "X2", "X3", "X4", "X5", "X6"])
    >>> key = {"f1": ["X1", "X2", "X3"], "f2": ["X4", "X5", "X6"]}
    >>> report_alpha(df=df, key=key, cumulative=True, n_iter=1)
    >>> report_alpha(df=df, key=key, reverse={"f1": [1, 1, 1], "f2": [1, 1, 1]}, check_keys=False,
    ...              n_iter=2)
    >>> report_alpha(df=df, key=key, check_keys=False, n_iter=2, file="alpha")
    """
    if key is None:
        key = {"dimension": list(df.columns)}

    total_rows, boot_rows, item_rows, drop_rows = [], [], [], []
    for sc, items in key.items():
        items = [items] if isinstance(items, str) else list(items)  # one item name, not its letters
        if len(items) < 2:
            continue
        missing = [i for i in items if i not in df.columns]
        if missing:
            raise ValueError("undefined columns selected")  # R: df[, key[[sc]]]
        temp = df[items].copy()
        if reverse is not None:
            # rwf reverses every scale when reverse is given: one without keys stays as it is (through psych)
            temp = _reverse_code(temp, reverse.get(sc), mini, maxi)

        result = _psych_alpha(temp, cumulative=cumulative, n_iter=n_iter, check_keys=check_keys)
        kaiser_criterion = _kaiser_criterion(temp)

        total_row = {"dimension": sc, "items": result["nvar"], "kaiser_criterion": kaiser_criterion}
        total_row.update(result["total"].to_dict())
        if result["boot_ci"] is not None:
            for k, v in result["boot_ci"].items():
                total_row[f"boot_ci_{k}"] = v
        total_rows.append(total_row)

        if result["boot"] is not None:
            for _, boot_row in result["boot"].iterrows():
                boot_rows.append({"dimension": sc, "items": result["nvar"],
                                   "kaiser_criterion": kaiser_criterion, **boot_row.to_dict()})

        names = list(result["item_stats"].index)
        question_labels, repeat = _question_labels(names, None if questions is None else questions.get(sc, []),
                                                   questions is not None, result["has_frequency"])
        if repeat > 1:  # R recycles the item rows and drops their names, with a warning for each table
            _r_warn("row names were found from a short variable and have been discarded")
            _r_warn("row names were found from a short variable and have been discarded")
        item_row = pd.concat([result["item_stats"]] * repeat)
        item_row.insert(0, "scale_alpha", result["total"]["raw_alpha"])
        item_row.insert(0, "question", question_labels)
        item_row.insert(0, "dimension", sc)
        item_rows.append(item_row.reset_index(drop=True))

        drop_row = pd.concat([result["alpha_drop"]] * repeat)
        drop_row.insert(0, "scale_alpha", result["total"]["raw_alpha"])
        drop_row.insert(0, "question", question_labels)
        drop_row.insert(0, "dimension", sc)
        drop_rows.append(drop_row.reset_index(drop=True))

    if not total_rows:  # rwf then reads result$boot.ci of a result that was never made
        raise ValueError("object 'result' not found")
    result_total = pd.DataFrame(total_rows)
    result_boot = pd.DataFrame(boot_rows) if boot_rows else pd.DataFrame()
    result_item_statistics = pd.concat(item_rows, ignore_index=True) if item_rows else pd.DataFrame()
    result_dropped = pd.concat(drop_rows, ignore_index=True) if drop_rows else pd.DataFrame()

    result_total.columns = [c.lower().replace(".", "_") for c in result_total.columns]
    if not result_boot.empty:
        result_boot.columns = [c.lower().replace(".", "_") for c in result_boot.columns]
    result_item_statistics.columns = [c.lower().replace(".", "_") for c in result_item_statistics.columns]
    result_dropped.columns = [c.lower().replace(".", "_") for c in result_dropped.columns]

    if not result_total.empty:
        # George and Mallery (2003), as R's cut(right = FALSE): an alpha on a boundary gets the higher class
        result_total["alpha_criterion"] = pd.cut(
            result_total["raw_alpha"], bins=[-np.inf, .5, .6, .7, .8, .9, np.inf], right=False,
            labels=["Unacceptable", "Poor", "Questionable", "Acceptable", "Good", "Excellent"]).astype(object)

    if file is not None:
        try:
            from .functions_excel import excel_critical_value
        except ImportError:
            from functions_excel import excel_critical_value
        call = pd.DataFrame({"call": [_alpha_call(df, key, questions, reverse, mini, maxi, file, cumulative,
                                                   n_iter, check_keys)]})
        from xlsxwriter.utility import xl_rowcol_to_cell
        raw_alpha_critical_value = "<0.70"  # red: below Acceptable
        writer = pd.ExcelWriter(f"{file}.xlsx", engine="xlsxwriter")
        excel_critical_value(result_total, writer, sheet="total statistics",
                             critical={"raw_alpha": raw_alpha_critical_value}, comment=_ALPHA_COMMENT)
        if not result_boot.empty:
            excel_critical_value(result_boot, writer, sheet="bootstrap",
                                 title="One row per bootstrap sample: the statistics of each scale in each of the "
                                       "n.iter bootstrap samples",
                                 critical={"raw_alpha": raw_alpha_critical_value}, comment=_ALPHA_COMMENT_BOOT)
        # the answer columns (named by the answers) get their own comments
        comment_items = {**_ALPHA_COMMENT, "scale_alpha": "alpha of the whole scale; red when below .70"}
        comment_items.update({str(c): f"proportion of the answers to the item that were {c}"
                              for c in result_item_statistics.columns
                              if str(c) not in comment_items and str(c) != "miss"})
        excel_critical_value(result_item_statistics, writer, sheet="item statistics",
                             critical={"scale_alpha": raw_alpha_critical_value}, comment=comment_items)
        excel_critical_value(result_dropped, writer, sheet="if dropped",
                             critical={"scale_alpha": raw_alpha_critical_value}, comment=_ALPHA_COMMENT_DROPPED)
        # raw_alpha there is the alpha without the item: red when it is higher than scale_alpha in its row
        # (+ 1: the first column holds the row names and the first row the header)
        raw_alpha_column = list(result_dropped.columns).index("raw_alpha") + 1
        scale_alpha_column = list(result_dropped.columns).index("scale_alpha") + 1
        alpha_rise = writer.book.add_format({"bg_color": "red", "num_format": "#0.00"})
        both = (result_dropped["raw_alpha"].notna() & result_dropped["scale_alpha"].notna()).to_numpy()
        for row in np.flatnonzero(both) + 1:
            rule = f"={xl_rowcol_to_cell(row, raw_alpha_column)}>{xl_rowcol_to_cell(row, scale_alpha_column)}"
            writer.sheets["if dropped"].conditional_format(row, raw_alpha_column, row, raw_alpha_column,
                                                           {"type": "formula", "criteria": rule, "format": alpha_rise})
        excel_critical_value(call, writer, sheet="call")
        writer.close()  # saves the workbook, once: a _save() before it closed the file twice

    return {"result_total": result_total, "result_boot": result_boot,
            "result_item_statistics": result_item_statistics, "result_dropped": result_dropped}
##########################################################################################
# EXTRACT COMPONENTS
##########################################################################################
class RandomAnova:
    """mixlm's mixed-model ANOVA: anova table, variance components and F tests (mixlm::Anova)."""


_FORMULA_TOKEN = re.compile(r"\s*(?:(r\(\s*[A-Za-z.][\w.]*\s*\))|([A-Za-z.][\w.]*)|(\S))")


def _formula_terms(right):
    """
    Terms of the right side of an R formula, as R's terms() expands +, *, / and : (a * b is
    a + b + a:b, a / b is a + a:b; : binds before * and /), and its variables in order of
    appearance. r(x) and x are different variables, as in R.

    Parameters:
    right (str): The right side of the formula, e.g. "r(time) * r(person) + item".

    Returns:
    tuple: the terms (frozensets of the variables as written, r(x) or x, before R sorts them by
    degree) and the variables (list, in order of appearance).

    Examples:
    >>> _formula_terms("group / r(person) + time")
    """
    tokens = []
    for match in _FORMULA_TOKEN.finditer(right):
        random, name, other = match.groups()
        if random:
            tokens.append(("name", "r(" + random[2:-1].strip() + ")"))
        elif name:
            tokens.append(("name", name))
        else:
            tokens.append(("operator", other))
    variables, position = [], 0

    def peek():
        return tokens[position][1] if position < len(tokens) else None

    def take():
        nonlocal position
        if position == len(tokens):
            raise ValueError(f"random_anova: the formula ends too early: {right!r}")
        position += 1
        return tokens[position - 1]

    def atom():
        kind, text = take()
        if kind == "name":
            if text not in variables:
                variables.append(text)
            return [frozenset([text])]
        if text == "(":
            terms = expression()
            if take()[1] != ")":
                raise ValueError(f"random_anova: unbalanced parentheses in {right!r}")
            return terms
        raise NotImplementedError(f"random_anova: {text!r} in a formula is not supported; write "
                                  "the terms with +, *, / and :")

    def interaction():
        terms = atom()
        while peek() == ":":
            take()
            right_terms = atom()
            terms = [left | other for left in terms for other in right_terms]
        return terms

    def product():
        terms = interaction()
        while peek() in ("*", "/"):
            operator = take()[1]
            right_terms = interaction()
            if operator == "*":
                terms = (terms + right_terms
                         + [left | other for left in terms for other in right_terms])
            else:  # nesting: the right terms within all the factors on the left
                outer = frozenset().union(*terms)
                terms = terms + [outer | other for other in right_terms]
        return terms

    def expression():
        terms = product()
        while peek() == "+":
            take()
            terms = terms + product()
        return terms

    terms = expression()
    if position != len(tokens):
        raise NotImplementedError(f"random_anova: {peek()!r} in a formula is not supported; write "
                                  "the terms with +, *, / and :")
    return terms, variables


def _random_terms(formula):
    """
    The terms of a formula with r() as mixlm reads them (random.worker): the model terms in R's
    order without r(), which of them are random and the factors that are only in random
    interactions. A term is random when one of its factors is written r(x), and, with mixlm's
    warning, when it holds a random main effect. When a factor is written both with and without
    r(), random.worker takes other terms as random, or stops, and so does this function.

    Parameters:
    formula (str): e.g. "response ~ r(time) * r(person) + item" or "response ~ group / r(person)".

    Returns:
    tuple: the response (str), the factors (list, R's order), the terms (list of tuples of
    factors, R's order), whether each term is random (list of bool) and the factors of random
    terms that are not main effects (list).

    Raises:
    ValueError: "subscript out of bounds", R's error, when a factor written with and without r()
        moves a random term past the last term.

    Examples:
    >>> _random_terms("response ~ group / r(person)")
    >>> # person and r(person): random.worker's random terms are person and person:item
    >>> _random_terms("response ~ time * r(person) + item * person")
    """
    response, right = (part.strip() for part in formula.split("~", 1))
    parsed, variables = _formula_terms(right)
    written = []
    for term in parsed:  # R's terms(): each term once, by degree, else in order of appearance
        if term not in written:
            written.append(term)
    written.sort(key=len)
    written = [sorted(term, key=variables.index) for term in written]
    # rparse() drops r(), and terms() of that formula orders the factors as they appear there
    stripped = [[re.sub(r"^r\((.*)\)$", r"\1", key) for key in term] for term in written]
    factors = list(dict.fromkeys(name for names in stripped for name in names))
    terms = []
    for names in stripped:
        term = tuple(sorted(set(names), key=factors.index))
        if term not in terms:
            terms.append(term)
    terms.sort(key=len)
    # random.worker finds the random terms by their positions among the terms written with r()
    # and takes the terms at those positions among the terms without r(). They are the same
    # terms unless a factor is written both with and without r() (time * r(person) + item *
    # person): then the terms shift, and a position past the last term is R's error.
    positions = [i for i, keys in enumerate(written) if any(key.startswith("r(") for key in keys)]
    if any(i >= len(terms) for i in positions):
        raise ValueError("subscript out of bounds")
    random = [i in positions for i in range(len(terms))]
    if not any(random):
        raise ValueError("random_anova needs a random factor, written as r(factor): without one "
                         "mixlm fits an ordinary linear model")
    main = [term[0] for term in terms if len(term) == 1]
    main_random = [term[0] for term, is_random in zip(terms, random)
                   if len(term) == 1 and is_random]
    only_interactions = [name for term, is_random in zip(terms, random) if is_random
                         for name in term if name not in main]
    extra = [i for i, term in enumerate(terms)
             if not random[i] and any(name in main_random for name in term)]
    if extra:  # random.worker's warning
        _r_warn(", ".join(":".join(terms[i]) for i in extra) + " included as random interaction"
                + ("" if len(extra) == 1 else "s"))
        # and R's, as random.worker joins the random terms with cbind(rands, extra.randoms)
        written_random = sum(random)
        if max(written_random, len(extra)) % min(written_random, len(extra)):
            _r_warn("number of rows of result is not a multiple of vector length (arg "
                    + ("1" if written_random < len(extra) else "2") + ")")
        for i in extra:
            random[i] = True
    return response, factors, terms, random, only_interactions


def _r_model_columns(terms, codes, levels, contrasts="contr.sum"):
    """
    R's model.matrix of the terms, with contr.sum for every factor as mixlm::lm makes it, or with
    R's default contr.treatment: a factor of a term is coded by contrasts when the term without it
    is empty or within a term before it, else by indicators (terms.formula's rule, as for a nested
    a:b without b), and the first factor of a term varies fastest.

    Parameters:
    terms (list): Model terms, tuples of factors in R's order.
    codes (dict): Level of each observation (0-based) per factor.
    levels (dict): Number of levels per factor.
    contrasts (str or dict, optional): "contr.sum" or "contr.treatment", for every factor or per
        factor. Defaults to "contr.sum".

    Returns:
    tuple: the model matrix (numpy.ndarray, the intercept first) and the term of each column
    (numpy.ndarray, 0 for the intercept, i + 1 for terms[i]).

    Examples:
    >>> codes = {"a": np.array([0, 0, 1, 1]), "b": np.array([0, 1, 0, 1])}
    >>> _r_model_columns([("a",), ("a", "b")], codes, {"a": 2, "b": 2})
    """
    n = len(next(iter(codes.values())))
    blocks, assign = [np.ones((n, 1))], [0]
    for t, term in enumerate(terms):
        block = np.ones((n, 1))
        for name in term:
            reduced = set(term) - {name}
            contrast = not reduced or any(reduced <= set(other) for other in terms[:t])
            k = levels[name]
            if not contrast:
                coding = np.eye(k)
            elif (contrasts if isinstance(contrasts, str) else contrasts[name]) == "contr.sum":
                coding = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
            else:
                coding = np.vstack([np.zeros((1, k - 1)), np.eye(k - 1)])
            values = coding[codes[name]]
            block = np.hstack([block * values[:, [j]] for j in range(values.shape[1])])
        blocks.append(block)
        assign.extend([t + 1] * block.shape[1])
    return np.hstack(blocks), np.array(assign)


def _r_least_squares(x, y, tol=1e-7):
    """
    The residual sum of squares and the rank of a least-squares fit that may have aliased
    columns. Both depend only on the space the columns span, so a QR decomposition with column
    pivoting finds them, without lm.fit's choice of which columns are aliased (LINPACK's dqrdc2).

    Parameters:
    x (numpy.ndarray): Model matrix.
    y (numpy.ndarray): Response.
    tol (float, optional): A column counts when its part outside the columns before it is
        larger than tol times the largest one, as lm.fit's tolerance. Defaults to 1e-7.

    Returns:
    tuple: the residual sum of squares (R's long double sum) and the rank.

    Examples:
    >>> x = np.column_stack([np.ones(4), [1.0, 1, -1, -1], [1.0, 1, -1, -1]])
    >>> _r_least_squares(x, np.array([1.0, 2, 4, 3]))
    """
    q, r, _ = scipy.linalg.qr(x, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    rank = int(np.sum(diagonal > tol * diagonal[0])) if diagonal.size and diagonal[0] > 0 else 0
    q = q[:, :rank]
    residuals = y - q @ (q.T @ y)
    return _r_sum(residuals ** 2), rank


def _type3_sums_of_squares(terms, codes, levels, y, ordered=()):
    """
    car::Anova(type = "III", singular.ok = TRUE) of mixlm's linear model (contr.sum): Wald tests
    of each term's coefficients, or, when coefficients are aliased (an empty cell, a nested factor
    coded by indicators), car's message and the sums of squares of model comparisons of the glm
    that car refits, which has R's default contrasts, as car's lm2glm passes none: contr.treatment,
    and for an ordered factor contr.poly, which spans the space of contr.sum, so contr.sum stands
    in for it.

    Parameters:
    terms (list): Model terms, tuples of factors in R's order.
    codes (dict): Level of each observation (0-based) per factor.
    levels (dict): Number of levels per factor.
    y (numpy.ndarray): Response.
    ordered (collection, optional): The ordered factors (R's ordered()). Defaults to none.

    Returns:
    tuple: sums of squares and degrees of freedom of the terms and the residuals (numpy.ndarray,
    Residuals last), and car's F values of the model comparisons (None for Wald tests).

    Examples:
    >>> codes = {"a": np.array([0, 0, 1, 1, 1]), "b": np.array([0, 1, 0, 1, 1])}
    >>> _type3_sums_of_squares([("a",), ("b",)], codes, {"a": 2, "b": 2},
    ...                        np.array([1.0, 2, 4, 3, 5]))
    """
    n_terms = len(terms)
    x, assign = _r_model_columns(terms, codes, levels)
    n, p = x.shape
    rss, rank = _r_least_squares(x, y)
    df_res = n - rank
    if df_res == 0:
        raise ValueError("residual df = 0")
    if rss < np.sqrt(np.finfo(float).eps):
        raise ValueError("residual sum of squares is 0 (within rounding error)")
    ss, df = np.zeros(n_terms + 1), np.zeros(n_terms + 1)
    ss[n_terms], df[n_terms] = rss, df_res
    if rank == p:  # linearHypothesis of each term's coefficients
        q_matrix, r_matrix = np.linalg.qr(x)
        coefficients = scipy.linalg.solve_triangular(r_matrix, q_matrix.T @ y)
        r_inverse = scipy.linalg.solve_triangular(r_matrix, np.eye(p))
        vcov = rss / df_res * (r_inverse @ r_inverse.T)
        for t in range(n_terms):
            columns = assign == t + 1
            b = coefficients[columns]
            wald = float(b @ np.linalg.solve(vcov[np.ix_(columns, columns)], b))
            # linearHypothesis.lm: the F statistic times its df, and the sum of squares as the
            # difference of two residual sums of squares
            q = int(columns.sum())
            ss[t] = abs((rss + wald / q * q * rss / df_res) - rss)
            df[t] = q
        return ss, df, None
    _r_message("Note: model has aliased coefficients\n"
               "      sums of squares computed by model comparison")
    contrasts = {name: "contr.sum" if name in ordered else "contr.treatment" for name in levels}
    x, assign = _r_model_columns(terms, codes, levels, contrasts=contrasts)
    rss, rank = _r_least_squares(x, y)  # the glm's deviance, the same space as the lm's
    ss[n_terms] = rss
    f_values = np.full(n_terms + 1, np.nan)
    for t in range(n_terms):  # drop1() of the glm: refit without the term's columns
        rss_reduced, rank_reduced = _r_least_squares(x[:, assign != t + 1], y)
        df[t] = rank - rank_reduced
        # without a lost degree of freedom both fits span the same space: R's difference is 0
        ss[t] = rss_reduced - rss if df[t] != 0 else 0.0
        if df[t] != 0:
            f_values[t] = (ss[t] / df[t]) / (rss / df_res)
    return ss, df, f_values


def _anova_mix(terms, random, only_interactions, ms, df, coefficients, restricted):
    """
    mixlm's AnovaMix after the sums of squares: the error term of each effect, built from the
    mean squares of the interactions that hold it (all of them in the unrestricted model,
    mixlm's default; in the restricted model only those whose other factors are all random),
    its F test with Satterthwaite's degrees of freedom and the variance components of the random
    effects. As in mixlm, the error terms take the coefficients of the expected mean squares as
    equal, as they are in a balanced design.

    Parameters:
    terms (list): Model terms, tuples of factors in R's order.
    random (list): Whether each term is random.
    only_interactions (list): Factors of random terms that are not main effects.
    ms (numpy.ndarray): Mean squares of the terms and the residuals (last).
    df (numpy.ndarray): Their degrees of freedom.
    coefficients (numpy.ndarray): N / (number of cells) of each term.
    restricted (bool): The restricted model (mixlm::lm(unrestricted = FALSE)).

    Returns:
    tuple: F values, p values (1 - pf, as mixlm), variance components (NaN for fixed effects,
    the residual mean square last) and the denominator degrees of freedom (0 for the residuals).

    Examples:
    >>> _anova_mix([("a",), ("b",), ("a", "b")], [False, True, True], [],
    ...            np.array([4.0, 3.0, 2.0, 1.0]), np.array([1.0, 2, 2, 12]),
    ...            np.array([9.0, 6, 3]), restricted=False)
    """
    k = len(terms)
    random_factors = {term[0] for term, is_random in zip(terms, random)
                      if is_random and len(term) == 1} | set(only_interactions)
    approved = []
    for i, term in enumerate(terms):
        approved.append([])
        for j, other in enumerate(terms):
            if j == i or not set(term) < set(other):
                continue
            if restricted:
                ok = all(name in random_factors for name in other if name not in term)
            else:
                ok = any(name in random_factors for name in other)
            if ok:
                approved[i].append(j)
    f_values, p_values = np.full(k + 1, np.nan), np.full(k + 1, np.nan)
    var_comps, denom_df = np.full(k + 1, np.nan), np.zeros(k + 1)
    var_comps[k] = ms[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(k):
            if approved[i]:
                # rows: the expected mean squares of the approved interactions and the residuals;
                # weights that add up to the effect's expected mean square without its component
                size = len(approved[i])
                a = np.zeros((size + 1, k + 1))
                for row, other in enumerate(approved[i]):
                    a[row, approved[other]] = 1
                    a[row, other] = 1
                a[:, k] = 1
                a = a[:, a.sum(axis=0) > 0]
                weights = np.linalg.solve(a.T, np.ones(size + 1))
                ids = np.array(approved[i] + [k])
                ids, weights = ids[weights != 0], weights[weights != 0]
                if len(weights) == 1:
                    denom_df[i] = df[ids[0]]
                else:
                    parts = ms[ids] * weights
                    denom_df[i] = _r_sum(parts) ** 2 / _r_sum(parts ** 2 / df[ids])
            else:
                ids, weights = np.array([k]), np.array([1.0])
                denom_df[i] = df[k]
            error = _r_matmul(ms[ids].reshape(1, -1), weights.reshape(-1, 1))[0, 0]
            if random[i]:
                var_comps[i] = (ms[i] - error) / coefficients[i]
            f_value = ms[i] / error
            if np.isnan(f_value) or f_value < 0:
                continue
            f_values[i] = f_value
            p_values[i] = 1 - stats.f.cdf(f_value, df[i], denom_df[i])
    return f_values, p_values, var_comps, denom_df


def random_anova(formula, data, unrestricted=True):
    """
    Mixed-model ANOVA of factors, random ones written r(factor), with variance components from the
    expected mean squares and F tests with Satterthwaite's degrees of freedom, as
    mixlm::Anova(mixlm::lm(formula, data, unrestricted = unrestricted), type = "III") gives them.
    Python only: it stands in for the mixlm model rwf's extract_components takes.

    The sums of squares are of type III with sum-to-zero contrasts (car::Anova), so they suit
    unbalanced designs too; with an empty cell, or a nested factor coded by indicators, some
    coefficients are aliased and they come from model comparisons, as car's message says, and the
    table has car's F values too (column "F values"). A factor without r() is fixed: its variance
    component is NaN (R's NA). An interaction that holds a random main effect is random, with
    mixlm's warning when it is written without r(). As in mixlm, each error term takes the
    coefficients of the expected mean squares as equal, which they are only in a balanced design,
    and the coefficient of an effect's own component is N / (number of its cells), empty cells
    counted. So in a nested design whose inner factor has its own labels (persons 1 to 10, five in
    each group), the outer factor is aliased with the nested term (its sum of squares and Df are
    0) and the nested component is as many times too large as there are groups, as in mixlm;
    labels that repeat in each group (persons 1 to 5) avoid both.

    Parameters:
    formula (str): e.g. "response ~ r(time) * r(person) + r(item) * r(person)" or
        "response ~ group / r(person)", with +, *, / and :.
    data (pandas.DataFrame): One row per observation; rows with missing values in the formula's
        variables are dropped. Every variable on the right is a factor; its levels are sorted as
        R's factor() sorts them.
    unrestricted (bool, optional): The unrestricted model (mixlm's default): the error term of
        an effect holds every interaction that contains it and a random factor. False gives the
        restricted model, whose error terms hold only the interactions whose other factors are
        all random, so a random person crossed with a fixed time is tested against the
        residuals, not against time:person. Defaults to True.

    Returns:
    RandomAnova: anova (DataFrame indexed by term, with Mean Sq, Sum Sq, Df, F value and
    Pr(>F), and with an aliased model F values before F value, as mixlm orders them), var_comps
    (Series of variance components, NaN for fixed effects, Residuals last), denom_df (Series of
    the F tests' denominator degrees of freedom, 0 for the residuals), restricted and formula.

    Raises:
    ValueError: The formula has no random factor, a factor has one level, or the model leaves no
        residual degrees of freedom or no residual variance (car's messages); mixlm's "subscript
        out of bounds" for some formulas that write a factor both with and without r().

    Examples:
    >>> pwf.set_seed(1)  # as set.seed(1) in R: the data of compute_shrout's example
    >>> rng = pwf.get_rng()
    >>> design = pd.DataFrame([(t, i, p) for p in range(1, 11) for i in range(1, 3)
    ...                        for t in range(1, 4)], columns=["time", "item", "person"])
    >>> # stable differences between people
    >>> person = rng.rnorm(n=10)
    >>> # people change differently over time
    >>> person_time = rng.rnorm(n=30, sd=0.7).reshape((10, 3), order="F")
    >>> # people answer the items differently
    >>> person_item = rng.rnorm(n=20, sd=0.4).reshape((10, 2), order="F")
    >>> p, t, i = (design[name].to_numpy() - 1 for name in ["person", "time", "item"])
    >>> design["response"] = (person[p] + 0.5 * design["time"] + person_time[p, t]
    ...                       + person_item[p, i] + rng.rnorm(n=len(design), sd=0.5))
    >>> # all six effects: every pair of time, person and item crossed
    >>> model = random_anova(
    ...     formula="response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item)",
    ...     data=design)
    >>> model.anova
    >>> model.var_comps
    >>> # time and item fixed: their components are NaN, and person's error term changes
    >>> random_anova(formula="response ~ time * r(person) + item * r(person) + time * item",
    ...              data=design).var_comps
    """
    response, factors, terms, random, only_interactions = _random_terms(formula)
    data = data[[response] + factors].dropna()
    y = data[response].to_numpy(dtype=float)
    n = len(y)
    codes, levels = {}, {}
    for name in factors:
        values = data[name]
        if isinstance(values.dtype, pd.CategoricalDtype):  # model.frame drops unused levels
            values = values.cat.remove_unused_categories()
        names = r_levels(values)
        if len(names) < 2:  # mixlm::lm's contr.sum(1)
            raise ValueError("not enough degrees of freedom to define contrasts")
        codes[name] = pd.Categorical(values, categories=names).codes.astype(np.int64)
        levels[name] = len(names)

    def cell_key(subset):
        key = np.zeros(n, dtype=np.int64)
        for name in subset:
            key = key * levels[name] + codes[name]
        return key

    # balanced: every cell of all the factors crossed holds the same number of observations.
    # Equal counts in the cells of each term are not enough: margins can be equal while the cells
    # are not (counts 2 1 1 / 1 2 1 / 1 1 2), and then the terms are not orthogonal.
    counts = np.unique(np.column_stack([codes[name] for name in factors]), axis=0,
                       return_counts=True)[1]
    cells = 1
    for name in factors:
        cells *= levels[name]
    balanced = np.unique(counts).size == 1 and counts.size == cells
    hierarchical = all(subset in terms for term in terms for size in range(1, len(term))
                       for subset in itertools.combinations(term, size))
    names = [":".join(term) for term in terms] + ["Residuals"]
    f_values_car = None
    if balanced and hierarchical:
        # type III sums of squares of a balanced design: the effects of the cell means
        def cell_means(subset):
            if not subset:
                return np.full(n, y.mean())
            _, inverse, counts = np.unique(cell_key(subset), return_inverse=True,
                                           return_counts=True)
            return (np.bincount(inverse, weights=y) / counts)[inverse]

        rows = []
        for term in terms:
            effect = np.zeros(n)
            for size in range(len(term) + 1):
                for subset in itertools.combinations(term, size):
                    effect += (-1) ** (len(term) - size) * cell_means(subset)
            rows.append((float(effect @ effect), int(np.prod([levels[f] - 1 for f in term]))))
        ss_res = float(np.sum((y - y.mean()) ** 2)) - sum(row[0] for row in rows)
        df_res = n - 1 - sum(row[1] for row in rows)
        if df_res == 0:
            raise ValueError("residual df = 0")
        if ss_res < np.sqrt(np.finfo(float).eps):
            raise ValueError("residual sum of squares is 0 (within rounding error)")
        ss = np.array([row[0] for row in rows] + [ss_res])
        df = np.array([row[1] for row in rows] + [df_res], dtype=float)
    else:
        ordered = [name for name in factors if isinstance(data[name].dtype, pd.CategoricalDtype)
                   and data[name].dtype.ordered]
        ss, df, f_values_car = _type3_sums_of_squares(terms, codes, levels, y, ordered=ordered)
    with np.errstate(divide="ignore", invalid="ignore"):  # 0 / 0 is NaN, as in R
        ms = ss / df
    coefficients = np.array([n / float(np.prod([levels[f] for f in term])) for term in terms])
    f_values, p_values, var_comps, denom_df = _anova_mix(
        terms=terms, random=random, only_interactions=only_interactions, ms=ms, df=df,
        coefficients=coefficients, restricted=not unrestricted)
    columns = {"Mean Sq": ms, "Sum Sq": ss, "Df": df}
    if f_values_car is not None:  # car's table of model comparisons, before mixlm's columns
        columns.update({"F values": f_values_car, "Pr(>F)": p_values, "F value": f_values})
    else:
        columns.update({"F value": f_values, "Pr(>F)": p_values})
    out = RandomAnova()
    out.anova = pd.DataFrame(columns, index=names)
    out.var_comps = pd.Series(var_comps, index=names)
    out.denom_df = pd.Series(denom_df, index=names)
    out.restricted = not unrestricted
    out.formula = formula
    return out


def extract_components(model, title=""):
    """
    Variance components of a mixed model and their percentage of the total
    absolute variance, with a bar chart (port of rwf::extract_components).
    Fixed effects have no component: their VC and vc_percent are NaN (R's
    NA), and the chart leaves them out.

    Parameters:
    model (RandomAnova): A model from random_anova() (rwf: a mixlm::lm model).
    title (str, optional): Plot title. Defaults to "".

    Returns:
    dict: components (DataFrame with component, VC, vc_percent) and plot
    (plotnine.ggplot), as in rwf.

    Examples:
    >>> pwf.set_seed(1)  # as set.seed(1) in R: the data of compute_shrout's example
    >>> rng = pwf.get_rng()
    >>> design = pd.DataFrame([(t, i, p) for p in range(1, 11) for i in range(1, 3)
    ...                        for t in range(1, 4)], columns=["time", "item", "person"])
    >>> # stable differences between people
    >>> person = rng.rnorm(n=10)
    >>> # people change differently over time
    >>> person_time = rng.rnorm(n=30, sd=0.7).reshape((10, 3), order="F")
    >>> # people answer the items differently
    >>> person_item = rng.rnorm(n=20, sd=0.4).reshape((10, 2), order="F")
    >>> p, t, i = (design[name].to_numpy() - 1 for name in ["person", "time", "item"])
    >>> design["response"] = (person[p] + 0.5 * design["time"] + person_time[p, t]
    ...                       + person_item[p, i] + rng.rnorm(n=len(design), sd=0.5))
    >>> # all six effects: every pair of time, person and item crossed
    >>> model = random_anova(
    ...     formula="response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item)",
    ...     data=design)
    >>> extract_components(model=model)["components"]
    """
    if not isinstance(model, RandomAnova):
        raise TypeError("model must come from random_anova() (rwf: mixlm::lm)")
    names = list(model.anova.index)
    var_comps = model.var_comps.to_numpy()
    vc_percent = np.abs(var_comps) / np.nansum(np.abs(var_comps)) * 100
    components = pd.DataFrame({"component": names, "VC": var_comps, "vc_percent": vc_percent})
    plot_data = components.assign(component=pd.Categorical(names, categories=names))
    from plotnine import geom_bar, geom_line, geom_point, coord_flip
    plot = (ggplot(plot_data, aes(x="component", y="vc_percent", group=1))
            + geom_bar(stat="identity")
            + geom_line(color="#404040", size=gg_linewidth(0.5))  # ggplot2's sizes under theme_bw()
            + geom_point(color="#404040", **gg_point(size=5))
            + labs(title=title, x="components", y="Explained variance (%)")
            + coord_flip()
            + theme_bw())
    return {"components": components, "plot": plot}
##########################################################################################
# SHROUT RELIABILITY
##########################################################################################
def _is_one_finite_number(value):
    """rwf's is.numeric(x) && length(x) == 1 && is.finite(x): one finite number, also as a list, array or Series of
    length 1. A bool and a DataFrame are refused, as R refuses TRUE and a data frame; a Python int of any size is
    taken as R takes a double."""
    if isinstance(value, pd.DataFrame):
        return False
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            value = float(value)
        except OverflowError:  # beyond the largest double: Inf in R
            return False
    array = np.asarray(value)
    return array.size == 1 and array.dtype.kind in "iuf" and bool(np.isfinite(array).all())


def compute_shrout(sperson, spersonitem, stime, spersontime, serror, m, k):
    """
    Compute the between-person and within-person reliability coefficients of
    Cranford et al. (2006) and Shrout and Lane (2012) from the variance
    components of a design in which each person answers the same items at
    several time points (port of rwf::compute_shrout).

    With the variance components of person sP, time sT, person by item sPI,
    person by time sPT and error sE, m items and k time points:
        r1f = (sP + sPI/m) / (sP + sPI/m + sE/m)
        r1r = (sP + sPI/m) / (sP + sPI/m + sT + sPT + sE/m)
        rkf = (sP + sPI/m) / (sP + sPI/m + sE/(km))
        rkr = (sP + sPI/m) / (sP + sPI/m + sT/k + sPT/k + sE/(km))
        rc = sPT / (sPT + sE/m)
    r1f and r1r are the between-person reliability of the m-item average at
    one fixed or random time point, rkf and rkr of the average over m items
    and k fixed or random time points, and rc the within-person reliability
    of change over time. Fixed time points are the same for everyone, so the
    effects of time are not error. Random time points are a sample of
    possible ones, as when people are measured on different days, so the
    variance of time and of person by time is error. The items are fixed in
    all five, so the person by item variance is never error: r1f, r1r, rkf
    and rkr count it as true variance, and rc, which looks at change within
    persons, leaves it out.

    Take the components from extract_components() on a random_anova() model
    (rwf: mixlm::lm()) with all six effects: person, item, time and their
    three two-way interactions, as in the example. The three-way interaction
    is the error. When each person answers every item at every time point,
    rkf, r1r, rkr and rc then equal RkF, R1R, RkR and Rc of
    psych::multilevel.reliability(), and r1f, which psych does not report, is
    rkf with k = 1. A model without one of the effects, such as time by item,
    merges that effect into the error, which changes the estimates of all the
    components, and so the coefficients.

    Each argument must be one finite number, so a component name that is not
    in the table stops the function instead of giving wrong or missing
    results. ANOVA estimates of variance components can be negative, mostly
    in small samples. They are used as they are, as in psych, with rwf's
    warning (a RuntimeWarning): a coefficient that uses a negative component
    can be below 0 or above 1.

    Parameters:
    sperson (float): Variance component of person.
    spersonitem (float): Variance component of person by item.
    stime (float): Variance component of time.
    spersontime (float): Variance component of person by time.
    serror (float): Variance component of the error (the residual).
    m (float): Number of items averaged, at least 1.
    k (float): Number of time points averaged, at least 1.

    Returns:
    pandas.DataFrame: One row for each of r1f, r1r, rkf, rkr and rc, with the
    columns measure, result and description.

    Raises:
    ValueError: An argument is not one finite number (as an empty selection
        of a component name that is not in the table, rwf's numeric(0), or a
        missing value), or m or k is below 1; rwf's messages.

    References:
    Cranford, J. A., Shrout, P. E., Iida, M., Rafaeli, E., Yip, T., & Bolger,
    N. (2006). A procedure for evaluating sensitivity to within-person change:
    Can mood measures in diary studies detect change reliably? Personality and
    Social Psychology Bulletin, 32(7), 917-929.
    Shrout, P. E., & Lane, S. P. (2012). Psychometrics. In M. R. Mehl & T. S.
    Conner (Eds.), Handbook of research methods for studying daily life
    (pp. 302-320). Guilford Press.

    Examples:
    >>> pwf.set_seed(1)  # as set.seed(1) in R: the data of rwf's example
    >>> rng = pwf.get_rng()
    >>> design = pd.DataFrame([(t, i, p) for p in range(1, 11) for i in range(1, 3) for t in range(1, 4)],
    ...                       columns=["time", "item", "person"])
    >>> person = rng.rnorm(n=10)  # stable differences between people
    >>> person_time = rng.rnorm(n=30, sd=0.7).reshape((10, 3), order="F")  # people change differently over time
    >>> person_item = rng.rnorm(n=20, sd=0.4).reshape((10, 2), order="F")  # people answer the items differently
    >>> p, t, i = (design[name].to_numpy() - 1 for name in ["person", "time", "item"])
    >>> design["response"] = (person[p] + 0.5 * design["time"] + person_time[p, t] + person_item[p, i]
    ...                       + rng.rnorm(n=len(design), sd=0.5))
    >>> # all six effects: every pair of time, person and item crossed
    >>> model = random_anova(formula="response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item)",
    ...                      data=design)
    >>> v = extract_components(model=model)["components"].set_index("component")["VC"]
    >>> compute_shrout(sperson=v["person"], spersonitem=v["person:item"], stime=v["time"],
    ...                spersontime=v["time:person"], serror=v["Residuals"], m=2, k=3)
    """
    components = {"sperson": sperson, "spersonitem": spersonitem, "stime": stime, "spersontime": spersontime,
                  "serror": serror}
    arguments = {**components, "m": m, "k": k}
    not_number = [name for name, value in arguments.items() if not _is_one_finite_number(value)]
    if not_number:
        raise ValueError("these arguments are not one finite number: " + ", ".join(not_number))
    values = [np.float64(np.asarray(value, dtype=float).item()) for value in arguments.values()]
    sperson, spersonitem, stime, spersontime, serror, m, k = values
    if m < 1 or k < 1:
        raise ValueError("m and k must be at least 1")
    negative = [name for name, value in zip(components, values) if value < 0]
    if negative:
        warnings.warn("negative variance components: " + ", ".join(negative)
                      + "; the coefficients that use them can be below 0 or above 1", RuntimeWarning, stacklevel=2)
    with np.errstate(all="ignore"):  # R's Inf and NaN, without a warning
        between = sperson + spersonitem / m
        km = k * m
        r1f = between / (between + serror / m)
        r1r = between / (between + stime + spersontime + serror / m)
        rkf = between / (between + serror / km)
        rkr = between / (between + stime / k + spersontime / k + serror / km)
        rc = spersontime / (spersontime + serror / m)
    return pd.DataFrame({
        "measure": ["r1f", "r1r", "rkf", "rkr", "rc"],
        "result": [r1f, r1r, rkf, rkr, rc],
        "description": [
            "Reliability (between persons) of the m-item average at one fixed time point",
            "Reliability (between persons) of the m-item average at one random time point",
            "Reliability (between persons) of the average over m items and k fixed time points",
            "Reliability (between persons) of the average over m items and k random time points",
            "Reliability (within persons) of change",
        ],
    })
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    try:
        from .functions_generate_data import generate_correlation_matrix
    except ImportError:
        from functions_generate_data import generate_correlation_matrix

    import pwf
    pwf.set_seed(12345)  # R's generator: generate_correlation_matrix and the bootstrap draw from it
    corr = np.full((6, 6), .5)
    np.fill_diagonal(corr, 1)
    df_scale = pd.DataFrame(np.round(generate_correlation_matrix(corr, nrows=1000), 0) + 5,
                             columns=[f"X{i + 1}" for i in range(6)])

    print("=" * 80, "\ncompute_raw_alpha / compute_alpha_diagnostics / compute_mean_sd_alpha\n", "=" * 80, sep="")
    print("raw alpha:", compute_raw_alpha(df_scale))
    print(compute_alpha_diagnostics(df_scale))
    print(compute_mean_sd_alpha(df_scale))
    print(compute_mean_sd_alpha(df_scale, divisor=100))

    print("\n" + "=" * 80, "\nkey_to_cfa_model\n", "=" * 80, sep="")
    key_cfa = {"f1": [f"x{i}" for i in range(1, 4)], "f2": [f"x{i}" for i in range(4, 7)]}
    print(repr(key_to_cfa_model(key_cfa)))

    print("\n" + "=" * 80, "\nreport_alpha (2 scales, with bootstrap CI)\n", "=" * 80, sep="")
    key = {"f1": ["X1", "X2", "X3"], "f2": ["X4", "X5", "X6"]}
    res = report_alpha(df=df_scale, key=key, n_iter=200)
    print("result_total:\n", res["result_total"])
    print("\nresult_boot head:\n", res["result_boot"].head())
    print("\nresult_item_statistics:\n", res["result_item_statistics"])
    print("\nresult_dropped:\n", res["result_dropped"])

    print("\n" + "=" * 80, "\nreport_alpha (reverse coding, Excel export)\n", "=" * 80, sep="")
    reverse = {"f1": [1, 1, 1], "f2": [1, 1, 1]}
    res2 = report_alpha(df=df_scale, key=key, reverse=reverse, n_iter=1, file="alpha_test")
    print("result_total:\n", res2["result_total"])
    import os
    print("Excel written:", os.path.exists("alpha_test.xlsx"))

    print("\n" + "=" * 80, "\nplot_mtmm\n", "=" * 80, sep="")
    try:
        from ._sem import simulate_data
    except ImportError:
        from _sem import simulate_data
    population_model = "t1 =~ 1*x1 + 0.9*x2 + 0.9*x3; t2 =~ 1*x4 + 0.9*x5 + 0.9*x6; t3 =~ 1*x7 + 0.9*x8 + 0.9*x9"
    sample = simulate_data(population_model, sample_nobs=1000, seed=12345)
    model_data = pd.concat([sample, sample, sample], ignore_index=True)
    model_data["method"] = ["m1"] * 1000 + ["m2"] * 1000 + ["m3"] * 1000
    model_data["id"] = list(range(1, 1001)) * 3
    key_mtmm = {"t1": [f"x{i}" for i in range(1, 4)], "t2": [f"x{i}" for i in range(4, 7)],
                "t3": [f"x{i}" for i in range(7, 10)]}
    p = plot_mtmm(df=model_data, key=key_mtmm, method="method", subject="id")
    print("plot_mtmm built")

    print("\n" + "=" * 80, "\nrandom_anova / extract_components / compute_shrout\n", "=" * 80, sep="")
    pwf.set_seed(1)  # as set.seed(1) in R: the data of rwf's compute_shrout example
    rng = pwf.get_rng()
    design = pd.DataFrame([(t, i, p_) for p_ in range(1, 11) for i in range(1, 3)
                           for t in range(1, 4)], columns=["time", "item", "person"])
    person_index, time_index, item_index = design["person"] - 1, design["time"] - 1, design["item"] - 1
    person = rng.rnorm(n=10)  # stable differences between people
    # people change differently over time
    person_time = rng.rnorm(n=30, sd=0.7).reshape((10, 3), order="F")
    # people answer the items differently
    person_item = rng.rnorm(n=20, sd=0.4).reshape((10, 2), order="F")
    design["response"] = (person[person_index] + 0.5 * design["time"] + person_time[person_index, time_index]
                          + person_item[person_index, item_index]
                          + rng.rnorm(n=len(design), sd=0.5))
    # all six effects, every pair of time, person and item crossed, as compute_shrout needs
    model = random_anova(formula="response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item)",
                         data=design)
    print(model.anova)
    vc = extract_components(model=model)["components"]
    print(vc)
    v = vc.set_index("component")["VC"]
    print(compute_shrout(sperson=v["person"], spersonitem=v["person:item"], stime=v["time"],
                         spersontime=v["time:person"], serror=v["Residuals"], m=2, k=3))
