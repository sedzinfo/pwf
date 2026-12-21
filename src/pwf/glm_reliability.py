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
    (_response_frequency) match psych's columns too. psych's
    "Unidim"/"Goodfit" indices are not computed (both are diagnostics
    returned by alpha.1() but never surfaced in rwf's report_alpha output).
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
    next_rng_substream() streams) is not implemented.
  - extract_components takes a model from random_anova() (Python only), a
    balanced random-effects ANOVA with variance components from the expected
    mean squares and Satterthwaite F tests, which reproduces
    mixlm::Anova(mixlm::lm(...), type = "III") for fully random balanced
    designs (rwf passes a mixlm model). No R installation is needed.
  - plot_mtmm's `round(value,2)` + "strip a leading zero" cell label
    (R: stringr::str_replace(round(value,2),"0\\.",".")) is reproduced by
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

import numpy as np
import pandas as pd
from scipy import stats

from pwf._r_random import get_rng
from plotnine import (
    ggplot, aes, geom_tile, geom_text, facet_grid, labs, theme,
    element_rect, element_blank, element_line, element_text, scale_fill_brewer,
)

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import theme_bw
except ImportError:
    from _rcompat import theme_bw

try:
    from ._rcompat import _sort_key, r_call_text, r_label, r_make_names, r_round
except ImportError:
    from _rcompat import _sort_key, r_call_text, r_label, r_make_names, r_round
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
    >>> np.random.seed(12345)
    >>> from functions_generate_data import generate_correlation_matrix
    >>> corr = np.full((6, 6), .5)
    >>> np.fill_diagonal(corr, 1)
    >>> df = np.round(generate_correlation_matrix(corr, nrows=1000), 0) + 5
    >>> compute_raw_alpha(df=pd.DataFrame(df))
    """
    cov = df.cov()
    k = df.shape[1]
    numerator = np.trace(cov.to_numpy())
    denominator = cov.to_numpy().sum()
    return k / (k - 1) * (1 - numerator / denominator)
##########################################################################################
# ALPHA DIAGNOSTICS
##########################################################################################
def compute_alpha_diagnostics(df):
    """
    Item-total correlations and alpha-if-item-removed for a
    unidimensional scale.

    Parameters:
    df (pandas.DataFrame): Numeric item columns of a single scale.

    Returns:
    pandas.DataFrame: One row per item — item, alpha.if.item.removed,
    item.total.correlation, item.total.correlation.r.drop.

    Examples:
    >>> compute_alpha_diagnostics(df=df)
    """
    row_sum_all = df.sum(axis=1, skipna=True)
    alpha_if_removed, item_total, item_total_rdrop = [], [], []
    for i, col in enumerate(df.columns):
        rest = df.drop(columns=[col])
        alpha_if_removed.append(compute_raw_alpha(rest))
        item_total.append(df[col].corr(row_sum_all))
        item_total_rdrop.append(df[col].corr(rest.sum(axis=1, skipna=True)))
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
    return " ".join(parts)
##########################################################################################
# PLOT MTMM
##########################################################################################
def _format_corr_label(v):
    """Round to 2dp, drop trailing zeros the way R's numeric->character conversion would, strip a leading '0.'."""
    if pd.isna(v):
        return ""
    s = f"{r_round(v, 2):.2f}".rstrip("0").rstrip(".")  # R's round()
    if s in ("", "-"):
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
    >>> # see glm_reliability.py's __main__ block for a full worked example
    >>> plot_mtmm(df=model_data, key={"t1": ["x1", "x2", "x3"]}, method="method", subject="id")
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
    corm = cors.reset_index(names="Var1").melt(id_vars="Var1", var_name="Var2", value_name="value")
    corm = corm[corm["Var1"] != corm["Var2"]]

    rel = pd.DataFrame({"Var1": list(alpha_result.keys()), "value": list(alpha_result.values())})
    rel["Var2"] = rel["Var1"]
    rel = rel[rel["Var1"].isin(cors.columns)][["Var1", "Var2", "value"]]
    corm = pd.concat([corm, rel], ignore_index=True)

    split1 = corm["Var1"].str.split(".", n=1, expand=True)
    corm["trait_x"], corm["method_x"] = split1[0], split1[1]
    split2 = corm["Var2"].str.split(".", n=1, expand=True)
    corm["trait_y"], corm["method_y"] = split2[0], split2[1]

    # R's sort() of each pair, and factor()'s levels below, follow the locale's collation (m1, m2, M3)
    pairs = [sorted(pair, key=_sort_key) for pair in zip(corm["Var1"], corm["Var2"])]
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
    corm = corm.rename(columns={"Var1": "var1", "Var2": "var2", "var1_s": "var1.s", "var2_s": "var2.s"})  # tolower()
    corm["label"] = corm["value"].apply(_format_corr_label)

    return (ggplot(corm)
            + geom_tile(aes(x="trait_x", y="trait_y", fill="type"), size=5)
            + geom_text(aes(x="trait_x", y="trait_y", label="label"))
            + facet_grid("method_y~method_x")
            + labs(x="", y="", title=f"Multitrait Multimethod Matrix {title}")
            + theme_bw(base_size=10)
            + theme(panel_background=element_rect(colour=None), panel_grid_minor=element_blank(),
                    axis_line=element_line(), strip_background=element_blank(), panel_grid=element_blank(),
                    axis_text_x=element_text(angle=45, hjust=1), legend_title=element_blank())
            + scale_fill_brewer(type="seq", palette=1))
##########################################################################################
# SMC (internal, mirrors psych::smc)
##########################################################################################
def _smc(R):
    """Squared multiple correlation of each variable regressed on the rest of R."""
    # psych::smc inverts with Pinv (SVD pseudo-inverse), so a singular bootstrap
    # correlation matrix (tiny n) gives numbers instead of an error.
    if not np.all(np.isfinite(R)):
        # zero-variance resample: psych's NA branch ends with NaN for G6 here
        return np.full(R.shape[0], np.nan)
    u, d, vt = np.linalg.svd(R)
    keep = d > max(np.sqrt(np.finfo(float).eps) * d[0], 0)
    r_inv = (vt.T[:, keep] * (1 / d[keep])) @ u[:, keep].T
    # psych::smc then sets smcs > 1 to 1 and smcs < 0 to 0
    return np.clip(1 - 1 / np.diag(r_inv), 0.0, 1.0)
##########################################################################################
# ALPHA STATS (internal, mirrors psych::alpha's alpha.1(C,R) helper)
##########################################################################################
def _alpha_stats(C, R):
    n = C.shape[0]
    trC = np.trace(C)
    sumC = C.sum()
    alpha_raw = (1 - trC / sumC) * (n / (n - 1))
    sumR = R.sum()
    alpha_std = (1 - n / sumR) * (n / (n - 1))
    smc_r = _smc(R)
    g6 = 1 - (n - smc_r.sum()) / sumR
    av_r = (sumR - n) / (n * (n - 1))
    lower = R[np.tril_indices(n, k=-1)]
    lower = lower[~np.isnan(lower)]  # psych: var/median with na.rm = TRUE
    var_r = np.var(lower, ddof=1) if lower.size > 1 else np.nan
    med_r = np.median(lower) if lower.size else np.nan
    sn = n * av_r / (1 - av_r)
    q = (2 * n ** 2 / ((n - 1) ** 2 * (sumC ** 3))) * \
        (sumC * (np.trace(C @ C) + trC ** 2) - 2 * (trC * np.sum(C @ C)))
    return {"raw": alpha_raw, "std": alpha_std, "G6": g6, "av_r": av_r, "sn": sn, "Q": q,
            "var_r": var_r, "med_r": med_r}
##########################################################################################
# REVERSE CODE (internal, mirrors psych::reverse.code)
##########################################################################################
def _reverse_code(df, keys, mini=None, maxi=None):
    """
    psych::reverse.code, as rwf uses it: reversed items are renamed "item-",
    which rwf's data.frame() turns into "item." (R's make.names).
    """
    df = df.copy()
    names = []
    for j, col in enumerate(df.columns):
        k = keys[j] if hasattr(keys, "__getitem__") else keys
        if k == -1:
            colmax = maxi if maxi is not None else df[col].max()
            colmin = mini if mini is not None else df[col].min()
            df[col] = (colmax + colmin) - df[col]
        names.append(f"{col}-" if k == -1 else str(col))
    df.columns = r_make_names(names)
    return df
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
    counts = pd.DataFrame({r_label(v): (items == v).sum() for v in observed})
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


# rwf's comments on report_alpha's column headers
_ALPHA_COMMENT = {
    "raw_alpha": _r_to_string([
        "Cronbach's alpha", "\n\nalpha based on covariances",
        "\n\nLambda 3=(n)/(n-1)(1-tr(Vx)/(Vx) = (n)/(n-1)(Vx-tr(Vx)/Vx=alpha",
        "\n\n0.91-1.00 Excellent (however check for multicollinearity problems)", "\n\n0.81-0.90 Good",
        "\n\n0.71-0.80 Good and Acceptable", "\n\n0.61-0.70 Acceptable", "\n\n0.56-0.60 Marginally Acceptable",
        "\n\n0.01-0.55 Unacceptable"]),
    "std_alpha": "standardized alpha based on correlations",
    "g6(smc)": _r_to_string([
        "Guttman's Lambda 6 reliability", "\nsquared multiple correlation",
        "\n\nconsiders the amount of variance in each item that can be accounted for the linear regression of all "
        "of the other items",
        "\n\nlambda 6=1-sum(e^2)/Vx = 1-sum(1-r^2(smc))/Vx", "\n\nif equal item loadings alpha>G6",
        "\nif unequal item loadings alpha<G6", "\nif there is a general factor alpha<G6"]),
    "average_r": "average interitem correlation",
    "median_r": "median interitem correlation",
    "s/n": _r_to_string([
        "signal to noise ratio",
        "\n\nindex of the quality of the test that is linear with the number of items and the average correlation",
        "\n\n s/n = n r/(1-r)"]),
    "ase": "alpha standard error",
    "mean": _r_to_string([
        "for total statistics:",
        "\nmean of the scale formed by averaging or summing the items (depending upon the cumulative option)",
        "\n\nfor item statistics:", "\nmean of each item"]),
    "sd": _r_to_string([
        "for total statistics:", "\nstandard deviation of the total score", "\n\nfor item statistics:",
        "\nstandard deviation of each item"]),
    "alpha_drop": "A data frame with all of the above for the case of each item being removed one by one.",
    "n": "number of complete cases for the item",
    "raw_r": "correlation of each item with the total score, not corrected for item overlap",
    "std_r": "correlation of each item with the total score (not corrected for item overlap) if the items were all "
             "standardized",
    "r_cor": "item whole correlation corrected for item overlap and scale reliability",
    "r_drop": "item whole correlation for this item against the scale without this item",
    "response_freq": "the frequency of each item response (if less than 20)",
    "scores": _r_to_string([
        "scores are by default the average response for all items that a participant took",
        "\nIf cumulative=TRUE, then these are sum scores."]),
    "boot_ci_2_5%": "bootstrap confidence interval lower bound 2.5%",
    "boot_ci_50%": "bootstrap confidence interval 50%",
    "boot_ci_97_5%": "bootstrap confidence interval lower bound 97.5%",
    "miss": "proportion of non answered items",
    "alpha se": "alpha standard error",
    "med_r": "median interitem correlation",
    "unidim": "index of unidimensionality",
    "kaiser_criterion": "number of eigenvalues > 1",
}


def _alpha_call(df, key, questions, reverse, mini, maxi, file, cumulative, n_iter):
    """The "call" sheet's text, as rwf's (its R call, quotes and spaces removed) from the given arguments."""
    return r_call_text("report_alpha", [
        ("df", df), ("key", key), ("questions", questions), ("reverse", reverse), ("mini", mini), ("maxi", maxi),
        ("file", file), ("cumulative", cumulative or None), ("n_iter", n_iter if n_iter != 1 else None)],
        inspect.currentframe().f_back.f_back)
##########################################################################################
# PSYCH ALPHA (internal, mirrors the bulk of psych::alpha)
##########################################################################################
def _psych_alpha(df, cumulative=False, n_iter=1):
    n = df.shape[1]
    nsub = df.shape[0]
    C = df.cov(ddof=1).to_numpy()
    R = df.corr().to_numpy()
    stats = _alpha_stats(C, R)
    ase = np.sqrt(stats["Q"] / nsub)

    total_scores = df.sum(axis=1, skipna=True) if cumulative else df.mean(axis=1, skipna=True)
    total = pd.Series({
        "raw_alpha": stats["raw"], "std_alpha": stats["std"], "G6(smc)": stats["G6"],
        "average_r": stats["av_r"], "S/N": stats["sn"], "ase": ase,
        "mean": total_scores.mean(), "sd": total_scores.std(ddof=1), "median_r": stats["med_r"],
    })

    vt = R.sum()
    item_r = R.sum(axis=0) / np.sqrt(vt)
    rc = R.copy()
    np.fill_diagonal(rc, _smc(R))
    vtc = rc.sum()
    item_rc = rc.sum(axis=0) / np.sqrt(vtc)
    raw_r = np.array([df[col].corr(total_scores) for col in df.columns])

    r_drop = np.zeros(n)
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        v_drop = C[np.ix_(idx, idx)].sum()
        c_drop = C[:, i].sum() - C[i, i]
        r_drop[i] = c_drop / np.sqrt(C[i, i] * v_drop)

    item_stats = pd.DataFrame({
        "n": df.notna().sum().to_numpy(), "raw_r": raw_r, "std_r": item_r, "r_cor": item_rc, "r_drop": r_drop,
        "mean": df.mean(skipna=True).to_numpy(), "sd": df.std(ddof=1, skipna=True).to_numpy(),
    }, index=df.columns)
    frequency = _response_frequency(df)
    if frequency is not None:
        item_stats = pd.concat([item_stats, frequency], axis=1)

    drop_rows = []
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        s = _alpha_stats(C[np.ix_(idx, idx)], R[np.ix_(idx, idx)])
        ase_i = np.sqrt(s["Q"] / nsub) if nsub > n else np.nan
        drop_rows.append({"raw_alpha": s["raw"], "std.alpha": s["std"], "G6(smc)": s["G6"],
                           "average_r": s["av_r"], "S/N": s["sn"], "alpha se": ase_i,
                           "var.r": s["var_r"], "med.r": s["med_r"]})
    alpha_drop = pd.DataFrame(drop_rows, index=df.columns)

    boot = None
    boot_ci = None
    if n_iter > 1:
        boot_rows = []
        for _ in range(n_iter):
            xi = df.iloc[get_rng().sample_int(nsub, replace=True) - 1]  # x[sample.int(nsub, replace = TRUE), ]
            Ci = xi.cov(ddof=1).to_numpy()
            # psych: R <- cov2cor(C); xi.corr() would be pairwise and differ with NA
            sd_i = np.sqrt(np.diag(Ci))
            Ri = Ci / np.outer(sd_i, sd_i)
            s = _alpha_stats(Ci, Ri)
            boot_rows.append({"raw_alpha": s["raw"], "std.alpha": s["std"], "G6(smc)": s["G6"],
                               "average_r": s["av_r"], "s/n": s["sn"], "ase": s["Q"],
                               "var.r": s["var_r"], "median.r": s["med_r"]})
        boot = pd.DataFrame(boot_rows)
        q = boot["raw_alpha"].quantile([.025, .5, .975])
        boot_ci = {"2.5%": q.iloc[0], "50%": q.iloc[1], "97.5%": q.iloc[2]}

    return {"nvar": n, "total": total, "item_stats": item_stats, "alpha_drop": alpha_drop,
            "boot": boot, "boot_ci": boot_ci}
##########################################################################################
# ALPHA OUTPUT
##########################################################################################
def report_alpha(df, key=None, questions=None, reverse=None, mini=None, maxi=None, file=None,
                  cumulative=False, n_iter=1):
    """
    Cronbach's alpha reliability report for one or more scales, with item-
    level diagnostics and optional Excel export. See module docstring for
    exactly which psych::alpha() statistics are reproduced.

    Parameters:
    df (pandas.DataFrame): All item columns.
    key (dict, optional): Maps scale name -> list of item column names. If
        None (default), all of df's columns form one scale, "dimension".
    questions (dict, optional): Same structure as `key`, question label
        strings appended to item names in the output. Defaults to None.
    reverse (dict, optional): Same structure as `key`, sign vectors (1 =
        keep, -1 = reverse) per scale. Defaults to None (no reversal).
    mini, maxi (float, optional): Min/max rating used for item reversal.
        If None (default), the empirical min/max is used.
    file (str, optional): Output filename (without extension) for an
        Excel report. Defaults to None.
    cumulative (bool, optional): If True, scale scores are row sums
        instead of row means. Defaults to False.
    n_iter (int, optional): Bootstrap iterations for alpha's CI (rwf: psych's
        n.iter). 1 (default) skips the bootstrap. The draws come from pwf's
        session generator (pwf.set_seed), one sample.int(nsub, replace = TRUE)
        per iteration, scale after scale in the order of `key`: equal to rwf
        after set.seed() with options(mc.cores = 1).

    Returns:
    dict: result_total, result_boot, result_item_statistics, result_dropped.

    Examples:
    >>> import numpy as np, pandas as pd
    >>> import pwf
    >>> from functions_generate_data import generate_correlation_matrix
    >>> np.random.seed(12345)
    >>> corr = np.full((6, 6), .5)
    >>> np.fill_diagonal(corr, 1)
    >>> df = pd.DataFrame(np.round(generate_correlation_matrix(corr, nrows=1000), 0) + 5,
    ...                   columns=["X1", "X2", "X3", "X4", "X5", "X6"])
    >>> key = {"f1": ["X1", "X2", "X3"], "f2": ["X4", "X5", "X6"]}
    >>> report_alpha(df=df, key=key, cumulative=True, n_iter=1)
    >>> pwf.set_seed(12345)   # the bootstrap draws, as set.seed() before rwf's n.iter
    >>> report_alpha(df=df, key=key, reverse={"f1": [1, 1, 1], "f2": [1, 1, 1]}, n_iter=2)
    >>> report_alpha(df=df, key=key, n_iter=2, file="alpha")
    """
    if key is None:
        key = {"dimension": list(df.columns)}

    total_rows, boot_rows, item_rows, drop_rows = [], [], [], []
    for sc, items in key.items():
        items = [items] if isinstance(items, str) else list(items)  # one item name, not its letters
        if len(items) < 2:
            continue
        temp = df[items].copy()
        if reverse is not None and sc in reverse:
            temp = _reverse_code(temp, reverse[sc], mini, maxi)

        result = _psych_alpha(temp, cumulative=cumulative, n_iter=n_iter)
        try:
            eigenvalues = np.linalg.eigvalsh(temp.corr().to_numpy())
        except Exception:
            eigenvalues = np.array([np.nan])
        kaiser_criterion = int(np.sum(eigenvalues > 1))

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

        question_labels = (list(result["item_stats"].index) if questions is None else
                            [f"{q} {questions[sc][i]}" for i, q in enumerate(result["item_stats"].index)])
        item_row = result["item_stats"].copy()
        item_row.insert(0, "raw_alpha", result["total"]["raw_alpha"])
        item_row.insert(0, "question", question_labels)
        item_row.insert(0, "dimension", sc)
        item_rows.append(item_row.reset_index(drop=True))

        drop_row = result["alpha_drop"].copy()
        drop_row.insert(0, "scale_alpha", result["total"]["raw_alpha"])
        drop_row.insert(0, "question", question_labels)
        drop_row.insert(0, "dimension", sc)
        drop_rows.append(drop_row.reset_index(drop=True))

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
        # rwf's bands are open at both ends: an alpha of exactly .6, .7, .8 or .9 gets NA
        alpha = result_total["raw_alpha"]
        criterion = pd.Series(np.nan, index=result_total.index, dtype=object)
        for label, inside in [("Unacceptable", alpha < .6), ("Acceptable", (alpha < .7) & (alpha > .6)),
                              ("Good and Acceptable", (alpha < .8) & (alpha > .7)),
                              ("Good", (alpha < .9) & (alpha > .8)), ("Excellent", alpha > .9)]:
            criterion[inside] = label
        result_total["alpha_criterion"] = criterion

    if file is not None:
        try:
            from .functions_excel import excel_critical_value
        except ImportError:
            from functions_excel import excel_critical_value
        call = pd.DataFrame({"call": [_alpha_call(df, key, questions, reverse, mini, maxi, file, cumulative,
                                                   n_iter)]})
        writer = pd.ExcelWriter(f"{file}.xlsx", engine="xlsxwriter")
        excel_critical_value(result_total, writer, sheet="total statistics", critical={"raw_alpha": ">0.60"},
                             comment=_ALPHA_COMMENT)
        if not result_boot.empty:
            excel_critical_value(result_boot, writer, sheet="bootstrap", critical={"raw_alpha": ">0.60"},
                                 comment=_ALPHA_COMMENT)
        excel_critical_value(result_item_statistics, writer, sheet="item statistics",
                             critical={"raw_alpha": ">0.60"}, comment=_ALPHA_COMMENT)
        excel_critical_value(result_dropped, writer, sheet="if dropped",
                             critical={"scale_alpha": ">0.60", "raw_alpha": ">0.60"}, comment=_ALPHA_COMMENT)
        excel_critical_value(call, writer, sheet="call")
        writer._save()
        writer.close()

    return {"result_total": result_total, "result_boot": result_boot,
            "result_item_statistics": result_item_statistics, "result_dropped": result_dropped}
##########################################################################################
# EXTRACT COMPONENTS
##########################################################################################
class RandomAnova:
    """Balanced random-effects ANOVA: the anova table and variance components (mixlm::Anova)."""


def _random_terms(formula):
    """Response and model terms of "y ~ r(a) * r(b) + r(c) * r(b)", in R's term order."""
    response, right = (part.strip() for part in formula.split("~"))
    factors, groups = [], []
    for addend in right.split("+"):
        names = [re.sub(r"^r\((.*)\)$", r"\1", part.strip()) for part in addend.split("*")]
        groups.append(names)
        for name in names:
            if name not in factors:
                factors.append(name)
    terms = []
    for names in groups:
        for size in range(1, len(names) + 1):
            for subset in itertools.combinations(names, size):
                term = tuple(sorted(subset, key=factors.index))
                if term not in terms:
                    terms.append(term)
    terms.sort(key=len)
    return response, factors, terms


def random_anova(formula, data):
    """
    ANOVA of a balanced design in which every factor is random, with variance components from the
    expected mean squares, as mixlm::Anova(mixlm::lm(formula, data), type = "III") gives them for
    such designs. Python only: it stands in for the mixlm model rwf's extract_components takes.

    Parameters:
    formula (str): e.g. "response ~ r(time) * r(person) + r(item) * r(person)"; every factor is
        random (r() may be left out).
    data (pandas.DataFrame): One row per observation; the design must be balanced (the same number
        of observations in every cell of every term) and hierarchical.

    Returns:
    RandomAnova: anova (DataFrame indexed by term, with Mean Sq, Sum Sq, Df, F value, Pr(>F); F
    tests use expected-mean-square denominators with Satterthwaite degrees of freedom) and
    var_comps (Series of variance components, Residuals last).

    Examples:
    >>> model = random_anova("response ~ r(time) * r(person) + r(item) * r(person)", design)
    >>> model.var_comps
    """
    response, factors, terms = _random_terms(formula)
    data = data[[response] + factors].dropna()
    y = data[response].to_numpy(dtype=float)
    n = len(y)
    codes = {f: pd.factorize(data[f])[0] for f in factors}
    levels = {f: codes[f].max() + 1 for f in factors}

    def cell_means(subset):
        if not subset:
            return np.full(n, y.mean())
        key = np.zeros(n, dtype=np.int64)
        for f in subset:
            key = key * levels[f] + codes[f]
        _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
        return (np.bincount(inverse, weights=y) / counts)[inverse]

    rows, cell_size = [], {}
    for term in terms:
        effect = np.zeros(n)
        for size in range(len(term) + 1):
            for subset in itertools.combinations(term, size):
                effect += (-1) ** (len(term) - size) * cell_means(subset)
        ss = float(effect @ effect)
        df = int(np.prod([levels[f] - 1 for f in term]))
        rows.append((":".join(term), ss, df))
        cell_size[term] = n / np.prod([levels[f] for f in term])
    ss_res = float(np.sum((y - y.mean()) ** 2)) - sum(r[1] for r in rows)
    df_res = n - 1 - sum(r[2] for r in rows)
    names = [r[0] for r in rows] + ["Residuals"]
    ss = np.array([r[1] for r in rows] + [ss_res])
    df = np.array([r[2] for r in rows] + [df_res], dtype=float)
    ms = ss / df
    # expected mean squares: E(MS_T) = sigma_e + sum over model terms U containing T of c_U sigma_U
    k = len(terms)
    ems = np.zeros((k + 1, k + 1))
    for i, term in enumerate(terms):
        for j, other in enumerate(terms):
            if set(term) <= set(other):
                ems[i, j] = cell_size[other]
        ems[i, k] = 1
    ems[k, k] = 1
    var_comps = np.linalg.solve(ems, ms)
    f_values, p_values = np.full(k + 1, np.nan), np.full(k + 1, np.nan)
    for i in range(k):
        target = ems[i].copy()
        target[i] = 0  # the expected mean square without the term's own component
        weights = np.linalg.lstsq(np.delete(ems, i, axis=0).T, target, rcond=None)[0]
        weights = np.insert(weights, i, 0.0)
        denominator = weights @ ms
        f_values[i] = ms[i] / denominator
        df_denominator = denominator ** 2 / np.sum((weights * ms) ** 2 / df)
        p_values[i] = stats.f.sf(f_values[i], df[i], df_denominator)
    out = RandomAnova()
    out.anova = pd.DataFrame({"Mean Sq": ms, "Sum Sq": ss, "Df": df, "F value": f_values, "Pr(>F)": p_values},
                             index=names)
    out.var_comps = pd.Series(var_comps, index=names)
    out.formula = formula
    return out


def extract_components(model, title=""):
    """
    Variance components of a random-effects model and their percentage of
    the total absolute variance, with a bar chart (port of
    rwf::extract_components).

    Parameters:
    model (RandomAnova): A model from random_anova() (rwf: a mixlm::lm model).
    title (str, optional): Plot title. Defaults to "".

    Returns:
    dict: components (DataFrame with component, VC, vc_percent) and plot
    (plotnine.ggplot), as in rwf.

    Examples:
    >>> model = random_anova("response ~ r(time) * r(person) + r(item) * r(person)", design)
    >>> extract_components(model)["components"]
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
            + geom_line(color="#404040")
            + geom_point(size=5, color="#404040")
            + labs(title=title, x="components", y="Explained variance (%)")
            + coord_flip()
            + theme_bw())
    return {"components": components, "plot": plot}
##########################################################################################
# SHROUT RELIABILITY
##########################################################################################
def compute_shrout(sperson, spersonitem, stime, spersontime, serror, m, k):
    """
    Shrout-Fleiss (1979) reliability coefficients from person x item x
    time variance components (see extract_components).

    Parameters:
    sperson (float): Variance component of the person main effect.
    spersonitem (float): Variance component of the person x item interaction.
    stime (float): Variance component of the time main effect.
    spersontime (float): Variance component of the person x time interaction.
    serror (float): Residual error variance component.
    m (int): Number of items averaged over.
    k (int): Number of time points averaged over.

    Returns:
    pandas.DataFrame: One row per coefficient (r1f, rkf, rkr, r1r, rc),
    with columns measure, result, description.

    Examples:
    >>> compute_shrout(sperson=1.2, spersonitem=0.3, stime=0.1,
    ...                spersontime=0.2, serror=0.4, m=3, k=3)
    """
    instruction = pd.DataFrame({
        "measure": ["r1f", "r1r", "rkf", "rkr", "rc"],
        "description": [
            "Reliability (between persons) of measures taken on the same fixed k time",
            "Reliability (between persons) of measures taken on the same random k time",
            "Reliability (between persons) of average measures taken over fixed m items and fixed k times",
            "Reliability (between persons) of different random time with same number of points k between periods",
            "Reliability (within persons) of change",
        ],
    })
    km = m * k
    r1f = (sperson + spersonitem / m) / (sperson + spersonitem / m + serror / m)
    r1r = (sperson + spersonitem / m) / (sperson + spersonitem / m + stime + spersontime + serror / m)
    rkf = (sperson + spersonitem / m) / (sperson + spersonitem / m + serror / km)
    rkr = (sperson + spersonitem / m) / (sperson + spersonitem / m + stime / k + spersontime / k + serror / km)
    rc = spersontime / (spersontime + (serror / m))
    result = pd.DataFrame({"measure": ["r1f", "rkf", "rkr", "r1r", "rc"], "result": [r1f, rkf, rkr, r1r, rc]})
    return result.merge(instruction, on="measure", how="outer")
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

    np.random.seed(12345)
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
    rng = np.random.default_rng(42)
    design = pd.DataFrame([(t, i, p_) for p_ in range(1, 11) for i in range(1, 4) for t in range(1, 4)],
                          columns=["time", "item", "person"])
    design["response"] = design["time"] + design["item"] + rng.normal(0, 1, 10)[design["person"] - 1] \
        + rng.normal(0, 0.5, len(design))
    model = random_anova("response ~ r(time) * r(person) + r(item) * r(person)", design)
    print(model.anova)
    result = extract_components(model)
    vc = result["components"]
    print(vc)
    print(compute_shrout(sperson=vc.loc[1, "VC"], spersonitem=vc.loc[4, "VC"], stime=vc.loc[0, "VC"],
                         spersontime=vc.loc[3, "VC"], serror=vc.loc[5, "VC"], m=3, k=3))
