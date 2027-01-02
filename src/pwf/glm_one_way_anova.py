# -*- coding: utf-8 -*-
"""
Port of rwf GLM_ANOVA.R (compute_kruskal_wallis_test, compute_friedman_test,
compute_one_way_test, compute_posthoc, report_oneway, report_factorial_anova,
report_manova, compute_aov_es) plus
the Python-only compute_games_howell.

report_factorial_anova reproduces ez::ezANOVA as rwf calls it (between,
within and mixed designs, covariates, diff; sums of squares of type 3, 2
or 1; Mauchly's test with the Greenhouse-Geisser and Huynh-Feldt
corrections, Levene's test, HC3 tests for between-only designs) without R;
type 4 is not ported (see its docstring). compute_aov_es takes a
statsmodels ols fit and report_manova a statsmodels MANOVA (R: aov and
manova fits). Original notes:

One-way/factorial ANOVA utilities: Kruskal-Wallis with effect sizes, a
from-scratch one-way F-test (Fisher or Welch), Games-Howell post-hoc
pairwise comparisons, and eta/omega/epsilon effect sizes for a fitted
statsmodels OLS ANOVA model (Type I/II/III sums of squares).

Fixed a real bug in compute_aov_es: its Type III branch hardcoded
`order = ["Treatment", "Residual", "Intercept"]` to reorder the ANOVA
table, which silently dropped every other effect term (e.g. "Type" and
"Treatment:Type") for any model with more than one factor -- confirmed
by running this file's own factorial-model test call. Rewritten to keep
every effect row (in their original order), then Residual, then
Intercept, so it generalizes to any model instead of assuming a factor
literally named "Treatment".
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.formula.api as smf
from patsy import ModelDesc
from statsmodels.stats.anova import anova_lm
import inspect
import os
import re
import sys
import warnings
from itertools import combinations, product
try:
    from ._ptukey import ptukey
    from ._r_random import get_rng
    from ._rcompat import (r_call_text, r_label, r_levels, r_matched_call, r_mean, r_pnf, r_qf,
                           r_records_call, r_round, r_sum, r_var, resolve_columns)
    from .explore_descriptives import compute_aggregate, compute_descriptives
    from .functions import _r_as_number
    from .functions_excel import excel_critical_value
    from .functions_plot import report_pdf
    from .functions_statistical import compute_adjustment
    from .functions_strings import output_separator
    from .glm_anova_plot import plot_oneway, plot_oneway_diagnostics
    from .glm_linear_regression import _design_info, _dqrdc2, _r_terms as _formula_terms
except ImportError:
    from _ptukey import ptukey
    from _r_random import get_rng
    from _rcompat import (r_call_text, r_label, r_levels, r_matched_call, r_mean, r_pnf, r_qf,
                          r_records_call, r_round, r_sum, r_var, resolve_columns)
    from explore_descriptives import compute_aggregate, compute_descriptives
    from functions import _r_as_number
    from functions_excel import excel_critical_value
    from functions_plot import report_pdf
    from functions_statistical import compute_adjustment
    from functions_strings import output_separator
    from glm_anova_plot import plot_oneway, plot_oneway_diagnostics
    from glm_linear_regression import _design_info, _dqrdc2, _r_terms as _formula_terms
##########################################################################################
# KRUSKALL WALLIS TEST WITH EFFECT SIZE
##########################################################################################
def compute_kruskal_wallis_test(formula, df, ci=False, conf_level=0.95, nboot=1000):
    """
    Kruskal-Wallis rank sum test with eta-squared and epsilon-squared effect
    sizes, optionally with percentile bootstrap confidence intervals for both
    (port of rwf::compute_kruskal_wallis_test). Rows with a missing value in
    either variable are dropped.

    Parameters:
    formula (str): "dv ~ group".
    df (pandas.DataFrame): Data containing the DV and group columns.
    ci (bool, optional): If True, adds bootstrap confidence intervals for
        etasq and epsilonsq. Defaults to False.
    conf_level (float, optional): Confidence level. R's conf.level. Defaults to 0.95.
    nboot (int, optional): Number of bootstrap resamples. Defaults to 1000.
        The row indices are drawn with pwf.get_rng() (R's sample.int(n,
        replace = TRUE), one resample after the other), so pwf.set_seed(s)
        gives the same intervals as set.seed(s) in rwf.

    Returns:
    pandas.DataFrame: One row with formula, method, etasq, epsilonsq, H, df,
    p; with ci=True, etasq_lower/etasq_upper follow etasq and
    epsilonsq_lower/epsilonsq_upper follow epsilonsq.

    Examples:
    >>> compute_kruskal_wallis_test(formula="bp_before ~ agegrp", df=df_blood_pressure)
    >>> pwf.set_seed(1)
    >>> compute_kruskal_wallis_test(formula="bp_before ~ agegrp", df=df_blood_pressure, ci=True)
    """
    dv, group = (part.strip() for part in formula.split("~"))
    data = df[[dv, group]].dropna()
    x = data[dv].to_numpy(dtype=float)
    g = data[group].to_numpy()

    def kruskal_h(x, g):
        n = len(x)
        r = stats.rankdata(x)
        rank_sums = pd.Series(r).groupby(g).agg(["sum", "count"])
        h = np.sum(rank_sums["sum"] ** 2 / rank_sums["count"])
        _, ties = np.unique(x, return_counts=True)
        return (12 * h / (n * (n + 1)) - 3 * (n + 1)) / (1 - np.sum(ties ** 3 - ties) / (n ** 3 - n))

    k = len(pd.unique(g))
    n = len(x)
    H = kruskal_h(x, g)
    df_k = k - 1
    p = stats.chi2.sf(H, df_k)
    etasq = (H - k + 1) / (n - k)
    epsilonsq = H / ((n ** 2 - 1) / (n + 1))
    result = {"formula": f"{dv} ~ {group}", "method": "Kruskal-Wallis rank sum test", "etasq": etasq}
    if ci:
        boot = np.empty((nboot, 2))
        # R: replicate(nboot, sample.int(n, replace = TRUE)); one call draws the same numbers in a row
        draws = get_rng().sample_int(n, n * nboot, replace=True).reshape(nboot, n) - 1
        for b in range(nboot):
            i = draws[b]
            k_boot = len(pd.unique(g[i]))
            H_boot = kruskal_h(x[i], g[i])
            boot[b] = ((H_boot - k_boot + 1) / (n - k_boot), H_boot / (n - 1))
        probs = [(1 - conf_level) / 2, 1 - (1 - conf_level) / 2]
        result["etasq_lower"], result["etasq_upper"] = np.nanquantile(boot[:, 0], probs)
        result["epsilonsq"] = epsilonsq
        result["epsilonsq_lower"], result["epsilonsq_upper"] = np.nanquantile(boot[:, 1], probs)
    else:
        result["epsilonsq"] = epsilonsq
    result.update({"H": H, "df": df_k, "p": p})
    return pd.DataFrame([result])
##########################################################################################
# ONE WAY TEST WITH SS AND MS
##########################################################################################
def compute_one_way_test(formula, df, var_equal=True):
    """
    One-way ANOVA F test with sums and mean squares and effect sizes (port of
    rwf::compute_one_way_test): Fisher's test assuming equal variances
    (var_equal=True) or Welch's test (var_equal=False). Rows missing either
    variable are dropped.

    Parameters:
    formula (str): "dv ~ group".
    df (pandas.DataFrame): Data containing both variables.
    var_equal (bool, optional): Assume equal group variances. R's var.equal.
        Defaults to True.

    Returns:
    pandas.DataFrame: One row with formula, method, ss_effect, ss_error,
    ms_effect, ms_error, etasq, partial.etasq, omegasq, partial.omegasq,
    cohens.f, power, statistic, df_effect, df_error, p.

    Examples:
    >>> compute_one_way_test(formula="bp_before ~ agegrp", df=df_blood_pressure, var_equal=True)
    >>> compute_one_way_test(formula="bp_before ~ agegrp", df=df_blood_pressure, var_equal=False)
    """
    y_var, g_var = (part.strip() for part in formula.split("~"))
    data = df[[y_var, g_var]].dropna()
    y = data[y_var].astype(float)
    groups = [group.to_numpy() for _, group in y.groupby(data[g_var].map(r_label), sort=True)]
    # tapply's mean() and var() and R's sum(), all in long double (_rcompat): numpy arrays, so that
    # the NaN variance of a group of one makes the sums NaN, as in R
    n_i = np.array([len(group) for group in groups], dtype=float)
    m_i = np.array([r_mean(group) for group in groups])
    v_i = np.array([r_var(group) for group in groups])
    k = len(n_i)
    with np.errstate(divide="ignore", invalid="ignore"):  # R's arithmetic does not warn
        w_i = n_i / v_i
        sum_w_i = r_sum(w_i)
        n = int(n_i.sum())
        df_effect = k - 1
        if var_equal:
            df_error = n - k
            ss_effect = float(r_sum(n_i * (m_i - r_mean(y)) ** 2))
            ss_error = r_sum((n_i - 1) * v_i)
            ms_effect = np.float64(ss_effect) / df_effect
            ms_error = ss_error / df_error
            method = "Assuming homoscedasticity (Fisher)"
        else:
            tmp = r_sum((1 - w_i / sum_w_i) ** 2 / (n_i - 1)) / (k ** 2 - 1)
            df_error = 1 / (3 * tmp)
            m = float(r_sum(w_i * m_i) / sum_w_i)
            ms_effect = float(r_sum(w_i * (m_i - m) ** 2))
            ms_error = df_effect * (1 + 2 * (k - 2) * tmp)
            ss_effect = ms_effect * df_effect
            ss_error = ms_error * df_error
            method = "Not assuming homoscedasticity (Welch)"
    ss_total = ss_effect + ss_error
    with np.errstate(divide="ignore", invalid="ignore"):
        return _one_way_test_row(y_var, g_var, method, n, ss_effect, ss_error, ms_effect, ms_error,
                                 ss_total, df_effect, df_error)


def _one_way_test_row(y_var, g_var, method, n, ss_effect, ss_error, ms_effect, ms_error, ss_total,
                      df_effect, df_error):
    """Effect sizes, power and the F test of compute_one_way_test, as a one-row DataFrame."""
    statistic = ms_effect / ms_error
    p = stats.f.sf(statistic, df_effect, df_error)
    etasq = ss_effect / ss_total
    partial_etasq = ss_effect / (ss_effect + ss_error)
    omegasq = (ss_effect - df_effect * ms_error) / (ss_total + ms_error)
    partial_omegasq = (df_effect * (ms_effect - ms_error)) / (df_effect * ms_effect + (df_error + 1) * ms_error)
    cohens_f = np.sqrt(etasq / (1 - etasq))
    power = r_pnf(r_qf(0.05, df_effect, df_error, lower_tail=False), df_effect, df_error,
                  cohens_f ** 2 * n, lower_tail=False)
    return pd.DataFrame([{
        "formula": f"{y_var} ~ {g_var}", "method": method,
        "ss_effect": ss_effect, "ss_error": ss_error, "ms_effect": ms_effect, "ms_error": ms_error,
        "etasq": etasq, "partial.etasq": partial_etasq, "omegasq": omegasq, "partial.omegasq": partial_omegasq,
        "cohens.f": cohens_f, "power": power, "statistic": statistic,
        "df_effect": df_effect, "df_error": df_error, "p": p,
    }])
##########################################################################################
# GAMES HOWELL
##########################################################################################
def compute_games_howell(y, x, digits=4):
    """
    Games-Howell pairwise post-hoc comparisons (does not assume equal
    variances or equal group sizes), via a Welch-style t approximation.

    Parameters:
    y (array-like): Continuous outcome values.
    x (array-like): Group labels, same length as y.
    digits (int, optional): Rounding for the returned tables. Defaults to 4.

    Returns:
    dict: {"descriptives": pandas.DataFrame (n, mean, variance per
    group), "posthoc": pandas.DataFrame (t, df, p per pairwise
    comparison, indexed "group_a:group_b")}.

    Examples:
    >>> compute_games_howell(y=df_blood_pressure["bp_before"], x=df_blood_pressure["agegrp"])
    """
    # Remove missing values
    mask = ~pd.isnull(x) & ~pd.isnull(y)
    x = pd.Series(x)[mask].astype('category')
    y = pd.Series(y)[mask]

    group_labels = x.cat.categories
    groups = {level: y[x == level] for level in group_labels}

    n = pd.Series({level: len(g) for level, g in groups.items()})
    means = pd.Series({level: g.mean() for level, g in groups.items()})
    variances = pd.Series({level: g.var(ddof=1) for level, g in groups.items()})
    descriptives = pd.DataFrame({'n': n, 'mean': means, 'variance': variances}).round(digits)

    pair_names = [f"{a}:{b}" for a, b in combinations(group_labels, 2)]

    t_vals, df_vals, p_vals = [], [], []

    for a, b in combinations(group_labels, 2):
      na, nb = n[a], n[b]
      ma, mb = means[a], means[b]
      va, vb = variances[a], variances[b]
      diff = abs(ma - mb)
      se = np.sqrt(va / na + vb / nb)

      t = diff / se
      df_num = (va / na + vb / nb) ** 2
      df_denom = ((va / na) ** 2 / (na - 1)) + ((vb / nb) ** 2 / (nb - 1))
      df_ = df_num / df_denom

      p = stats.t.sf(t * np.sqrt(2), df_)*2
      t_vals.append(t)
      df_vals.append(df_)
      p_vals.append(p)

    result_df = pd.DataFrame({'t': t_vals,'df': df_vals,'p': p_vals},index=pair_names).round(digits)

    return {"descriptives": descriptives, "posthoc": result_df}
##########################################################################################
# ETA PARTIAL ETA OMEGA PARTIAL OMEGA FOR AOV
##########################################################################################
# R's reserved words, which a formula writes in backticks as other names that are not syntactic
_R_RESERVED = {"if", "else", "repeat", "while", "function", "for", "next", "break", "TRUE", "FALSE", "NULL", "Inf",
               "NaN", "NA", "NA_integer_", "NA_real_", "NA_character_", "NA_complex_", "in"}


def _r_name(name):
    """A column name as R writes it in a formula: in backticks when it is not a syntactic name."""
    syntactic = re.fullmatch(r"(?:[^\W\d_]|\.(?!\d))[\w.]*", name) and name not in _R_RESERVED
    return name if syntactic else f"`{name}`"


def _r_model_label(text):
    """R spelling of a statsmodels/patsy term or formula: C(Treatment, Sum) -> Treatment, x ** 2 ->
    x^2, Q("yield") -> yield."""
    text = re.sub(r"""\bQ\(\s*(?:"([^"]*)"|'([^']*)')\s*\)""", lambda m: _r_name(m[1] or m[2] or ""), text)
    text = re.sub(r"\s*\*\*\s*", "^", text)
    return re.sub(r"C\(\s*([^,\)]+?)\s*(,[^\)]*)?\)", r"\1", text)


# two-character operators R's deparse spaces as binary operators
_R_SPACED_PAIRS = ("==", "!=", "<=", ">=", "&&", "||")


def _r_formula_call(formula, cutoff=60):
    """
    R's paste(deparse(formula), collapse = ""): C(x, Sum) becomes x, ** becomes ^; one space around
    ~, the binary + - * and the comparisons and logical operators (== != < > <= >= & | && ||),
    one after a comma, none around : / ^ and after a unary minus. As deparse, a line ends after a
    spaced operator or a comma once it is longer than cutoff characters and the next starts with
    4 spaces (deeper indents of nested breaks are not modeled); cutoff None keeps one line.
    """
    # a space stays only between two names (x and y), as Python needs it, and in a name in backticks
    parts = re.split("(`[^`]*`)", _r_model_label(formula).strip())
    text = "".join(part if i % 2 else re.sub(r"(?<![\w.]) | (?![\w.])", "", re.sub(r"\s+", " ", part))
                   for i, part in enumerate(parts))
    lines, line, k = [], "", 0
    while k < len(text):
        if text[k] == "`":
            end = text.index("`", k + 1) + 1
            line += text[k:end]
            k = end
            continue
        token = text[k:k + 2] if text[k:k + 2] in _R_SPACED_PAIRS else text[k]
        previous = text[k - 1] if k else ""
        k += len(token)
        if token in ("+", "-") and previous in ("", "~", "+", "-", "*", "/", "^", ":", "(", ",",
                                                "=", "<", ">", "&", "|", "!"):
            line += token  # unary
            continue
        if token in _R_SPACED_PAIRS or token in "~+-*,<>&|":
            line += ", " if token == "," else f" {token} "
            if cutoff is not None and len(line) > cutoff:
                lines.append(line)
                line = "    "
        else:
            line += token
    return "".join(lines) + line


def _r_significant(p, adjustment):
    """R's as.character(p < adjustment): "TRUE", "FALSE", or a missing value where p is NaN."""
    p = np.asarray(p, dtype=float)
    return np.where(np.isnan(p), None, np.where(p < adjustment, "TRUE", "FALSE"))


def _formula_term_order(formula):
    """Term names in R's order: by degree, then as written (patsy's design matrix puts numeric terms
    last)."""
    return [term.name() for term in _formula_terms(formula)]


def _sequential_sums_of_squares(x, y, slices, order):
    """Type I sums of squares and degrees of freedom of each term, in the given term order."""
    result, basis = {}, np.zeros((x.shape[0], 0))
    for name in order:
        block = x[:, slices[name]]
        if basis.shape[1]:
            block = block - basis @ (basis.T @ block)
        u, singular, _ = np.linalg.svd(block, full_matrices=False)
        new = u[:, singular > 1e-8 * max(1.0, singular.max(initial=0))]
        effects = new.T @ y
        result[name] = (new.shape[1], effects.T @ effects)
        basis = np.column_stack([basis, new])
    return result


def _least_squares(x, y):
    """
    The residual sum of squares and the rank of R's lm.fit: dqrdc2 finds the aliased columns, those whose part
    outside the columns before them is below 1e-7 of their own norm.

    Parameters:
    x (numpy.ndarray): Model matrix.
    y (numpy.ndarray): Response.

    Returns:
    tuple: the residual sum of squares and the rank.

    Examples:
    >>> x = np.column_stack([np.ones(4), [1.0, 1, -1, -1], [2.0, 2, -2, -2]])
    >>> _least_squares(x, np.array([1.0, 2, 4, 3]))
    """
    _, _, pivot, rank = _dqrdc2(x.T)
    q, _ = np.linalg.qr(x[:, pivot[:rank]])
    residuals = y - q @ (q.T @ y)
    return float(residuals @ residuals), rank


def _comparison_sums_of_squares(x, y, slices, formula):
    """
    Type II sums of squares of a model with aliased coefficients, from comparisons of models as car::Anova
    computes them: how much the residual sum of squares falls when a term joins the terms that don't contain it.

    Parameters:
    x (numpy.ndarray): Model matrix.
    y (numpy.ndarray): Response.
    slices (dict): Columns of the model matrix of each term, by its patsy name.
    formula (str): The model formula.

    Returns:
    dict: (degrees of freedom, sum of squares) by term; the sum of squares of a term that adds no degree of
    freedom is missing, as in R.

    Examples:
    >>> x = np.column_stack([np.ones(4), [1.0, 1, -1, -1], [2.0, 2, -2, -2]])
    >>> _comparison_sums_of_squares(x, np.array([1.0, 2, 4, 3]), {"a": slice(1, 2), "b": slice(2, 3)}, "y ~ a + b")
    """
    terms = [term for term in _formula_terms(formula) if term.factors]

    def fit_without(excluded):
        keep = np.ones(x.shape[1], dtype=bool)
        for term in excluded:
            keep[slices[term.name()]] = False
        return _least_squares(x[:, keep], y)

    result = {}
    for term in terms:
        containing = [other for other in terms if set(term.factors) < set(other.factors)]
        ss_without, rank_without = fit_without(containing + [term])
        ss_with, rank_with = fit_without(containing)
        df = rank_with - rank_without
        result[term.name()] = (df, ss_without - ss_with if df > 0 else np.nan)
    return result


def compute_aov_es(model, ss="I"):
    """
    Eta, partial eta, omega, partial omega and epsilon squared and Cohen's f
    for every term of an ANOVA model, from its Type I, II or III sums of
    squares table (port of rwf::compute_aov_es). Type III needs sum-to-zero
    contrasts, e.g. C(factor, Sum) in the formula.

    A model can have aliased coefficients, such as those of an interaction
    with an empty cell or of a factor that another one determines. As in rwf,
    Type I then leaves out the terms that add no degrees of freedom, and
    Type II compares models (with car's note on stderr): a term that adds no
    degrees of freedom has missing values, and so have the effect sizes that
    use the total sum of squares.

    Parameters:
    model (statsmodels RegressionResultsWrapper): A fitted
        statsmodels.formula.api.ols(...) model (R: an aov fit).
    ss (str, optional): "I" (default), "II" or "III".

    Returns:
    pandas.DataFrame: Columns call, ss, comparisons, Df, Sum Sq, Mean Sq,
    F value, Pr(>F), etasq, partial_etasq, omegasq, partial_omegasq,
    epsilonsq, cohens_f; one row per term, then (Intercept) (Type III) and
    Residuals, whose effect sizes are missing. Term names drop the C(...)
    wrapper, as R prints them.

    Raises:
    ValueError: for Type III with aliased coefficients, where car::Anova stops too.

    Examples:
    >>> import statsmodels.formula.api as smf
    >>> compute_aov_es(smf.ols("uptake ~ Treatment", data=df_co2).fit(), ss="I")
    >>> compute_aov_es(smf.ols("uptake ~ C(Treatment, Sum) * C(Type, Sum)", data=df_co2).fit(), ss="III")
    """
    if ss not in ("I", "II", "III"):
        raise ValueError('ss must be "I", "II" or "III"')
    x, y = np.asarray(model.model.exog, dtype=float), np.asarray(model.model.endog, dtype=float)
    slices = _design_info(model).term_name_slices
    aliased = _least_squares(x, y)[1] < x.shape[1]
    if aliased and ss == "III":
        raise ValueError("there are aliased coefficients in the model")
    table = anova_lm(model, typ={"I": 1, "II": 2, "III": 3}["I" if aliased else ss])
    order = _formula_term_order(model.model.formula)
    terms = [t for t in order if t in table.index and t != "Intercept"]
    sums = None
    if ss == "I":
        # anova_lm follows the design matrix, R's aov the formula; summary.aov has no row for a term
        # that adds no degrees of freedom
        sums = _sequential_sums_of_squares(x, y, slices, order)
        terms = [t for t in terms if sums[t][0] > 0]
    elif aliased:
        sys.stderr.write("Note: model has aliased coefficients\n"
                         "      sums of squares computed by model comparison\n")
        sums = _comparison_sums_of_squares(x, y, slices, model.model.formula)
    if sums is not None:
        table.loc[terms, "df"] = [float(sums[t][0]) for t in terms]
        table.loc[terms, "sum_sq"] = [float(sums[t][1]) for t in terms]
        mean_sq_error = table.loc["Residual", "sum_sq"] / table.loc["Residual", "df"]
        table.loc[terms, "F"] = table.loc[terms, "sum_sq"] / table.loc[terms, "df"] / mean_sq_error
        table.loc[terms, "PR(>F)"] = stats.f.sf(table.loc[terms, "F"], table.loc[terms, "df"],
                                                table.loc["Residual", "df"])
    table = table.loc[[t for t in ["Intercept"] if t in table.index] + terms + ["Residual"]]
    table = pd.DataFrame({
        "Df": table["df"].to_numpy(dtype=float),
        "Sum Sq": table["sum_sq"].to_numpy(dtype=float),
        "Mean Sq": (table["sum_sq"] / table["df"]).to_numpy(dtype=float),
        "F value": table["F"].to_numpy(dtype=float),
        "Pr(>F)": table["PR(>F)"].to_numpy(dtype=float),
    }, index=[{"Intercept": "(Intercept)", "Residual": "Residuals"}.get(t, _r_model_label(t)) for t in table.index])
    if ss == "III":
        intercept, table = table.iloc[:1], table.iloc[1:]
    effects, residual = table.iloc[:-1], table.iloc[-1]
    ss_total = table["Sum Sq"].sum(skipna=False)  # missing with a missing sum of squares, as R's sum()
    n_total = int(model.nobs)
    ms_error, ss_error = residual["Mean Sq"], residual["Sum Sq"]
    df_effect, ss_effect, ms_effect = effects["Df"], effects["Sum Sq"], effects["Mean Sq"]
    partial_eta = ss_effect / (ss_effect + ss_error)
    sizes = pd.DataFrame({
        "etasq": ss_effect / ss_total,
        "partial_etasq": partial_eta,
        "omegasq": (ss_effect - df_effect * ms_error) / (ss_total + ms_error),
        "partial_omegasq": (df_effect * (ms_effect - ms_error)) / (ss_effect + (n_total - df_effect) * ms_error),
        "epsilonsq": (ss_effect - df_effect * ms_error) / ss_total,
        "cohens_f": np.sqrt(partial_eta / (1 - partial_eta)),
    })
    ordered = pd.concat([effects, intercept, table.iloc[-1:]] if ss == "III" else [effects, table.iloc[-1:]])
    result = ordered.join(sizes)
    call = _r_formula_call(model.model.formula)
    result.insert(0, "comparisons", result.index)
    result.insert(0, "ss", ss)
    result.insert(0, "call", call)
    return result.reset_index(drop=True)
##########################################################################################
# FRIEDMAN TEST WITH EFFECT SIZE
##########################################################################################
def _friedman_q(y):
    """Friedman chi-squared with tie correction, for a blocks x groups matrix."""
    n, k = y.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, y)
    ties = 0.0
    for row in y:
        _, counts = np.unique(row, return_counts=True)
        ties += np.sum(counts ** 3 - counts)
    return 12 * np.sum((ranks.sum(axis=0) - n * (k + 1) / 2) ** 2) / (n * k * (k + 1) - ties / (k - 1))


def compute_friedman_test(formula, df, ci=False, conf_level=0.95, nboot=1000):
    """
    Friedman rank sum test for a complete block design (repeated measures),
    with Kendall's W as effect size and optional percentile bootstrap
    confidence interval (port of rwf::compute_friedman_test). Blocks with a
    missing value in any group are dropped.

    Parameters:
    formula (str): "y ~ group | block".
    df (pandas.DataFrame): Long data, at most one row per block and group.
    ci (bool, optional): Add a bootstrap interval for kendall_w. Defaults to False.
    conf_level (float, optional): Confidence level. R's conf.level. Defaults to 0.95.
    nboot (int, optional): Bootstrap resamples. The blocks are drawn with
        pwf.get_rng() (R's sample.int(n, replace = TRUE)), so pwf.set_seed(s)
        gives the same interval as set.seed(s) in rwf.

    Returns:
    pandas.DataFrame: One row with formula, method, kendall_w,
    [kendall_w_lower, kendall_w_upper,] Q, df, n, p.

    Examples:
    >>> compute_friedman_test("uptake ~ conc | Plant", df_co2)
    """
    left, right = formula.split("~")
    y_var = left.strip()
    g_var, b_var = (part.strip() for part in right.split("|"))
    data = df.loc[df[[g_var, b_var]].notna().all(axis=1), [y_var, g_var, b_var]]
    groups, blocks = r_levels(data[g_var]), r_levels(data[b_var])
    if data.groupby([b_var, g_var]).size().max() > 1:
        raise ValueError("each block must have at most one observation per group")
    y = np.full((len(blocks), len(groups)), np.nan)
    block_index = {b: i for i, b in enumerate(blocks)}
    group_index = {g: j for j, g in enumerate(groups)}
    for value, g, b in zip(data[y_var], data[g_var], data[b_var]):
        y[block_index[b], group_index[g]] = value
    y = y[~np.isnan(y).any(axis=1)]
    n, k = y.shape
    q = _friedman_q(y)
    df_q = k - 1
    p = stats.chi2.sf(q, df_q)
    kendall_w = q / (n * (k - 1))
    result = {"formula": f"{y_var} ~ {g_var} | {b_var}", "method": "Friedman rank sum test", "kendall_w": kendall_w}
    if ci:
        draws = get_rng().sample_int(n, n * nboot, replace=True).reshape(nboot, n) - 1
        boot = [_friedman_q(y[draws[b]]) / (n * (k - 1)) for b in range(nboot)]
        probs = [(1 - conf_level) / 2, 1 - (1 - conf_level) / 2]
        result["kendall_w_lower"], result["kendall_w_upper"] = np.nanquantile(boot, probs)
    result.update({"Q": q, "df": df_q, "n": n, "p": p})
    return pd.DataFrame([result])
##########################################################################################
# POSTHOC
##########################################################################################
def compute_posthoc(y, x):
    """
    Tukey (Tukey-Kramer) and Games-Howell pairwise comparisons of the group
    means of y (port of rwf::compute_posthoc). p values come from the
    studentized range distribution (R's ptukey).

    Parameters:
    y (array-like): Outcome values.
    x (array-like): Group labels, same length as y.

    Returns:
    dict: {"input": {"x": x, "y": y}, "output": {"tukey": DataFrame,
    "games.howell": DataFrame}}; each table has columns t, df, p and one row
    per pair of levels, indexed "level1:level2".

    Examples:
    >>> compute_posthoc(df_blood_pressure["bp_before"], df_blood_pressure["agegrp"])
    """
    x_series, y_series = pd.Series(np.asarray(x, dtype=object)), pd.Series(np.asarray(y, dtype=float))
    complete = x_series.notna() & y_series.notna()
    pair_levels = r_levels(x_series[complete])
    levels = r_levels(x_series)
    in_group = [x_series == level for level in levels]
    n = np.array([float(mask.sum()) for mask in in_group])
    means = np.array([y_series[mask].mean(skipna=False) for mask in in_group])
    variances = np.array([y_series[mask].var(ddof=1, skipna=False) for mask in in_group])
    groups = len(n)
    df_error = n.sum() - groups
    error_variance = np.sum((n - 1) * variances) / df_error
    pairs = list(combinations(range(groups), 2))
    names = [f"{r_label(pair_levels[i])}:{r_label(pair_levels[j])}" for i, j in combinations(range(len(pair_levels)), 2)]
    tukey_t = np.array([abs(means[j] - means[i]) / np.sqrt(error_variance * (1 / n[i] + 1 / n[j])) for i, j in pairs])
    tukey_p = ptukey(tukey_t * np.sqrt(2), groups, df_error, lower_tail=False)
    se_parts = variances / n
    gh_df = np.array([(se_parts[i] + se_parts[j]) ** 2 / (se_parts[i] ** 2 / (n[i] - 1) + se_parts[j] ** 2 / (n[j] - 1))
                      for i, j in pairs])
    gh_t = np.array([abs(means[j] - means[i]) / np.sqrt(se_parts[i] + se_parts[j]) for i, j in pairs])
    gh_p = ptukey(gh_t * np.sqrt(2), groups, gh_df, lower_tail=False)
    if np.isnan(np.concatenate([np.ravel(tukey_p), np.ravel(gh_p)])).any():
        warnings.warn("NaNs produced", RuntimeWarning)  # as R's ptukey
    tukey = pd.DataFrame({"t": tukey_t, "df": df_error, "p": tukey_p}, index=names)
    games_howell = pd.DataFrame({"t": gh_t, "df": gh_df, "p": gh_p}, index=names)
    return {"input": {"x": x, "y": y}, "output": {"tukey": tukey, "games.howell": games_howell}}
##########################################################################################
# REPORT ONEWAY
##########################################################################################
_ONEWAY_INSTRUCTIONS = {
    "fisher": "Fisher assumes homoscedasticity (equal variances)",
    "welch": "Welch does not assume homoscedasticity (it allows unequal variances)",
    "kruskal": "Kruskal Wallis procedure does not assume normality but it is not an alternative for violations of heteroscedasticity",
    "tukey": "Post hoc Tukey (Tukey-Kramer): handles unequal sample sizes but assumes equal variances",
    "games_howell": "Post hoc Games Howell: good for unequal sample sizes and heteroscedasticity",
    "homogeneity_instruction": "Significant tests suggest unequal variances (heteroscedasticity): then read Welch and Games-Howell. Levene's test here uses the deviations from the group means, which gives false alarms with skewed data; Bartlett's test assumes normality and gives even more. Large samples make small differences significant",
}


def report_oneway(df, dv, iv, file=None, w=10, h=10, base_size=10, note="", title="", type="ci",
                  plot_means=False, plot_diagnostics=False, pb=False):
    """
    One-way ANOVA report for every dv x iv combination (port of
    rwf::report_oneway): Fisher's and Welch's F tests, Kruskal-Wallis,
    Levene's (mean-centered) and Bartlett's tests, and Tukey and Games-Howell
    post hoc comparisons, with a Bonferroni adjustment for the number of
    combinations. Levels with a single observation are dropped first.

    Parameters:
    df (pandas.DataFrame): Input data.
    dv (str, int or list): Dependent variables, as names or 1-based positions.
    iv (str, int or list): Grouping variables, as names or 1-based positions.
    file (str, optional): Output filename without extension: writes an Excel
        workbook (Fisher, Welch, Kruskal, Homogeneity, Tukey, Games-Howell,
        Descriptives sheets) and, if requested, PDF plots.
    w, h (float, optional): PDF page size in inches. Default 10.
    base_size (float, optional): Base font size of the plots. Default 10.
    note, title (str, optional): Passed to plot_oneway.
    type (str, optional): Error bars of plot_oneway: "ci" (default), "se", "sd" or "" (none).
    plot_means (bool, optional): Write plots of the group means. Default False.
    plot_diagnostics (bool, optional): Write diagnostic plots. Default False.
    pb (bool, optional): Print progress. Default False.

    Returns:
    dict: instructions, fisher, welch, kruskal_wallis, games_howell, tukey,
    homogeneity (Levene and Bartlett), as in rwf.

    Examples:
    >>> report_oneway(df=df_blood_pressure, dv=["bp_before", "bp_after"], iv=["sex", "agegrp"])
    """
    dvs, ivs = resolve_columns(df, dv), resolve_columns(df, iv)
    fisher, welch, kruskal, tukey, games_howell, levene_rows, bartlett_rows = [], [], [], [], [], [], []
    combinations_ = [(factor, variable) for variable in dvs for factor in ivs]
    for i, (factor, variable) in enumerate(combinations_, start=1):
        if pb:
            print(f"report_oneway {i}/{len(combinations_)}")
        temp = df[df[[factor, variable]].notna().all(axis=1)].copy()
        counts = temp[factor].value_counts()
        temp = temp[temp[factor].isin(counts.index[counts > 1])]
        if temp[factor].nunique() <= 1:
            continue
        formula = f"{variable} ~ {factor}"
        fisher.append(pd.concat([pd.DataFrame({"DV": [variable], "IV": [factor]}),
                                 compute_one_way_test(formula, temp, var_equal=True)], axis=1))
        welch.append(pd.concat([pd.DataFrame({"DV": [variable], "IV": [factor]}),
                                compute_one_way_test(formula, temp, var_equal=False)], axis=1))
        kruskal.append(pd.concat([pd.DataFrame({"IV": [factor], "DV": [variable]}),
                                  compute_kruskal_wallis_test(formula, temp)], axis=1))
        samples = [temp.loc[temp[factor] == level, variable].astype(float) for level in r_levels(temp[factor])]
        levene_statistic, levene_p = stats.levene(*samples, center="mean")
        bartlett_statistic, bartlett_p = stats.bartlett(*samples)
        levene_rows.append({"Test": "Levene", "DV": variable, "IV": factor, "Statistic": levene_statistic,
                            "df_1": len(samples) - 1, "df_2": len(temp) - len(samples), "p": levene_p})
        bartlett_rows.append({"Test": "Bartlett", "DV": variable, "IV": factor, "Statistic": bartlett_statistic,
                              "df_1": float(len(samples) - 1), "p": bartlett_p})
        post_hoc = compute_posthoc(temp[variable], temp[factor])["output"]
        for table, label, key, rows in [("tukey", "Tukey", "Method", tukey),
                                        ("games.howell", "Games Howell", "method", games_howell)]:
            out = post_hoc[table]
            rows.append(pd.DataFrame({key: label, "IV": factor, "DV": variable, "LEVEL": out.index,
                                      "t": out["t"].to_numpy(), "df": out["df"].to_numpy(), "p": out["p"].to_numpy()}))
    adjustment = compute_adjustment(0.05, len(combinations_))["bonferroni"]

    def finish(blocks, significant=True):
        table = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
        if len(table):
            table["bonferroni_p"] = adjustment
            if significant:
                table["significant"] = _r_significant(table["p"], adjustment)
        return table

    homogeneity = pd.concat([finish([pd.DataFrame(levene_rows)], False), finish([pd.DataFrame(bartlett_rows)], False)],
                            ignore_index=True)
    homogeneity = homogeneity[["Test", "DV", "IV", "Statistic", "df_1", "df_2", "p", "bonferroni_p"]]
    homogeneity["significant"] = _r_significant(homogeneity["p"], adjustment)
    result = {
        "instructions": dict(_ONEWAY_INSTRUCTIONS),
        "fisher": finish(fisher), "welch": finish(welch), "kruskal_wallis": finish(kruskal),
        "games_howell": finish(games_howell), "tukey": finish(tukey), "homogeneity": homogeneity,
    }

    descriptives = compute_descriptives(df=df, dv=dvs, iv=ivs, file=None)
    if plot_diagnostics:
        diagnostics = plot_oneway_diagnostics(df, dvs, ivs, base_size=base_size)
        report_pdf(plotlist=[p for p in diagnostics.values() if p is not None],
                   file=file, title="diagnostics", w=w, h=h, print_plot=False)
    if plot_means:
        oneway_means = plot_oneway(df, dv=dvs, iv=ivs, base_size=base_size, note=note, title=title, type=type)
        report_pdf(plotlist=[p for p in oneway_means["plots"].values() if p is not None],
                   file=file, title="means", w=w, h=h, print_plot=False)

    if file is not None:
        comment_text = {
            "DV": "Dependent Variable", "IV": "Independent Variable",
            "bonferroni_p": "Bonferroni adjustment\nadjusted critical value of p for familywise error",
            "significant": "Significant test after familywise error (Bonferroni) adjustment",
            "p": "p value of the test, not adjusted. Red when below 0.05; significant compares it with the Bonferroni-adjusted bonferroni_p",
        }
        comment_fisher_welch = {**comment_text,
            "formula": "Model specification",
            "ss_effect": "Sum of Squares\nfor Effect", "ss_error": "Sum of Squares\nfor Error",
            "ms_effect": "Mean Sum of Squares\nfor Effect", "ms_error": "Mean Sum of Squares\nfor Error",
            "df_effect": "Degrees of Freedom\nfor Effect", "df_error": "Degrees of Freedom\nfor Error",
            "etasq": "Effect size\neta squared\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
            "partial.etasq": "Effect size\npartial eta squared\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
            "omegasq": "Effect size\nomega squared\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
            "partial.omegasq": "Effect size\npartial omega squared",
            "cohens.f": "Effect size\nCohen's f\n0.10 ~ small\n0.25 ~ medium\n0.40 ~ large",
            "statistic": "F",
            "method": "Fisher's F test, which assumes equal variances (homoscedasticity)",
            "power": "Observed power: the power of the F test at alpha 0.05 for the effect size found (Cohen's f), not for an effect size chosen in advance",
        }
        # Welch's sums of squares are mean squares times df, so the Fisher notes don't fit them
        comment_welch = {**comment_fisher_welch,
            "method": "Welch's F test, which does not assume equal variances",
            "ss_effect": "Not a sum of squares: ms_effect x df_effect",
            "ss_error": "Not a sum of squares: ms_error x df_error",
            "ms_effect": "Numerator of Welch's F: sum of w (mean - weighted mean)^2 over the groups, with weights w = n / variance",
            "ms_error": "Denominator of Welch's F: df_effect (1 + 2 (k - 2) / (k^2 - 1) sum((1 - w / sum(w))^2 / (n - 1)))",
            "df_error": "Welch's degrees of freedom for error",
            "etasq": "Effect size from Welch's F: F df_effect / (F df_effect + df_error)\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
            "partial.etasq": "Effect size from Welch's F, the same as etasq\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
            "omegasq": "Effect size omega squared, computed from the Welch values on this sheet, which are not sums of squares",
            "partial.omegasq": "Effect size partial omega squared, computed from the Welch values on this sheet, which are not sums of squares",
            "cohens.f": "Effect size Cohen's f, from etasq\n0.10 ~ small\n0.25 ~ medium\n0.40 ~ large",
            "statistic": "Welch's F",
        }
        comment_homogeneity = {**comment_text,
            "Test": "Levene: the test on the deviations from the group means (center = mean). Bartlett: assumes normality, so it gives false alarms with non-normal data",
            "Statistic": "Levene: F. Bartlett: K-squared, compared with chi-square",
            "df_1": "Levene: degrees of freedom of the groups, k - 1. Bartlett: degrees of freedom of the chi-square, k - 1",
            "df_2": "Levene: degrees of freedom of the error, N - k. Empty for Bartlett",
        }
        comment_posthoc = {**{key: comment_text[key] for key in ["DV", "IV", "bonferroni_p", "significant"]},
            "Method": "Post hoc test",
            "method": "Post hoc test",
            "LEVEL": "The pair of groups compared, as group1:group2",
            "t": "Absolute difference of the two means divided by its standard error. It has no sign, so it does not show which mean is larger",
            "p": "p value from the studentized range distribution, already adjusted for the pairs within the combination. Red when below 0.05; significant compares it with bonferroni_p, which also adjusts for the combinations",
        }
        comment_tukey = {**comment_posthoc, "df": "Degrees of freedom of the error, N - k"}
        comment_games_howell = {**comment_posthoc, "df": "Welch's degrees of freedom of the pair"}
        comment_kruskal = {**comment_text, "formula": "Model specification",
                           "etasq": "Effect size\neta squared\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
                           "df": "Degrees of Freedom",
                           "method": "Kruskal-Wallis rank sum test",
                           "H": "Kruskal-Wallis H, corrected for ties, compared with chi-square with df = k - 1",
                           "epsilonsq": "Effect size\nepsilon squared: H / (n - 1)",
                           }
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            # rwf's titles (A1 comments); its instruction$homogeneity partially matches homogeneity_instruction
            for table, sheet, comment, title in [
                    ("fisher", "Fisher", comment_fisher_welch, "fisher"),
                    ("welch", "Welch", comment_welch, "welch"),
                    ("kruskal_wallis", "Kruskal", comment_kruskal, "kruskal"),
                    ("homogeneity", "Homogeneity", comment_homogeneity, "homogeneity_instruction"),
                    ("tukey", "Tukey", comment_tukey, "tukey"),
                    ("games_howell", "Games-Howell", comment_games_howell, "games_howell")]:
                excel_critical_value(result[table], writer, sheet=sheet, comment=comment, critical={"p": "<0.05"},
                                     title=_ONEWAY_INSTRUCTIONS[title])
            excel_critical_value(descriptives, writer, sheet="Descriptives", title="Every group is listed here, also those with one observation, which the tests leave out")
    return result
##########################################################################################
# FACTORIAL ANOVA
##########################################################################################
def _r_terms(factors):
    """
    Terms of R's a*b*c*... expansion in R's order: by degree, then by the binary code of the
    factors involved, first factor the lowest bit (a, b, c, a:b, a:c, b:c, a:d, b:d, c:d, ...).
    """
    subsets = [[f for i, f in enumerate(factors) if code >> i & 1] for code in range(1, 2 ** len(factors))]
    return sorted(subsets, key=len)


def _sum_contrast(k):
    """R's contr.sum(k): k x (k - 1)."""
    return np.vstack([np.eye(k - 1), -np.ones((1, k - 1))]) if k > 1 else np.zeros((1, 0))


def _orthonormal_contrast(k):
    """Orthonormal basis of the contrasts among k levels (k x (k - 1))."""
    q, _ = np.linalg.qr(np.column_stack([np.ones(k), _sum_contrast(k)]))
    return q[:, 1:]


def _term_columns(codes, levels, term):
    """Sum-contrast model matrix columns of one term (row-wise products of the factors' contrasts)."""
    columns = np.ones((len(next(iter(codes.values()))), 1))
    for factor in term:
        contrast = _sum_contrast(len(levels[factor]))[codes[factor]]
        columns = np.einsum("ni,nj->nij", columns, contrast).reshape(len(columns), -1)
    return columns


def _effect_name(between_term, within_term):
    names = list(between_term) + list(within_term)
    return ":".join(names) if names else "(Intercept)"


def _mauchly(error, df, n_cells):
    """
    car's Mauchly test of sphericity on an error SSCP matrix of orthonormal contrasts. As in car,
    one term of w2 uses the total number of within cells (n_cells) instead of the term's p.
    """
    p = error.shape[0]
    log_w = np.log(np.linalg.det(error)) - p * np.log(np.trace(error) / p)
    rho = 1 - (2 * p ** 2 + p + 2) / (6 * p * df)
    w2 = (p + 2) * (p - 1) * (p - 2) * (2 * p ** 3 + 6 * p ** 2 + 3 * n_cells + 2) / (288 * (df * p * rho) ** 2)
    z = -df * rho * log_w
    f = p * (p + 1) / 2 - 1
    pr1, pr2 = stats.chi2.sf(z, f), stats.chi2.sf(z, f + 4)
    return float(np.exp(log_w)), float(pr1 + w2 * (pr2 - pr1))


def _sphericity_epsilons(error, df):
    """Greenhouse-Geisser and Huynh-Feldt epsilons, as car computes them."""
    p = error.shape[0]
    eigenvalues = np.linalg.eigvalsh(error)
    eigenvalues = eigenvalues[eigenvalues > 0]
    gg = (np.sum(eigenvalues) / p) ** 2 / (np.sum(eigenvalues ** 2) / p)
    hf = ((df + 1) * p * gg - 2) / (p * (df - p * gg))
    return float(gg), float(hf)


class _Design:
    """Subjects x within-cells layout of one dependent variable, with factor codings."""

    def __init__(self, data, dv, wid, within, between, order=None):
        self.wid, self.within, self.between = wid, within, between
        # order: the levels of each factor as R's factor() of the original column sorts them
        self.levels = {f: r_levels(data[f]) if order is None or f not in order
                       else [v for v in order[f] if v in set(data[f])] for f in within + between}
        self.subjects = r_levels(data[wid])
        subject_index = {s: i for i, s in enumerate(self.subjects)}
        # cells with the first within factor varying fastest
        self.within_cells = [tuple(reversed(c)) for c in product(*[self.levels[f] for f in reversed(within)])]
        cell_index = {c: j for j, c in enumerate(self.within_cells)}
        y = np.full((len(self.subjects), max(len(self.within_cells), 1)), np.nan)
        between_codes = {f: np.full(len(self.subjects), -1) for f in between}
        for _, row in data.iterrows():
            i = subject_index[row[wid]]
            j = cell_index[tuple(row[f] for f in within)] if within else 0
            y[i, j] = row[dv]
            for f in between:
                code = self.levels[f].index(row[f])
                if between_codes[f][i] not in (-1, code):
                    raise ValueError(f"between-subjects factor {f} varies within {wid} {row[wid]}")
                between_codes[f][i] = code
        if np.isnan(y).any():
            raise ValueError(f"every {wid} needs a value of {dv} in every within-subjects cell")
        self.y = y
        self.between_codes = between_codes
        self.between_terms = [[]] + _r_terms(between)
        blocks = [np.ones((len(self.subjects), 1))] + [
            _term_columns(between_codes, self.levels, t) for t in self.between_terms[1:]]
        self.x = np.column_stack(blocks)
        self.x_blocks = []
        start = 0
        for block in blocks:
            self.x_blocks.append(list(range(start, start + block.shape[1])))
            start += block.shape[1]
        self.within_terms = [[]] + _r_terms(within)

    def within_contrast(self, term):
        """Orthonormal contrast matrix (within cells x p) of a within-subjects term."""
        matrix = np.ones((1, 1))
        for factor in reversed(self.within):
            k = len(self.levels[factor])
            m = _orthonormal_contrast(k) if factor in term else np.ones((k, 1)) / np.sqrt(k)
            matrix = np.kron(matrix, m)
        return matrix


def _covariate_slope(x, y):
    """Slope of lm(y ~ x - mean(x)), as ez fits a numeric covariate; 0 where lm gives NA because x does not vary."""
    centered = x - x.mean()
    sum_of_squares = float((centered ** 2).sum())
    if sum_of_squares == 0:
        return 0.0
    return float((centered * (y - y.mean())).sum() / sum_of_squares)


def _adjust_for_covariates(data, dependent, wid, within, within_full, between, diffs, within_covariates,
                           between_covariates, numeric_covariates, order=None):
    """
    ez's ANCOVA path: the dependent variable is adjusted for each covariate before the ANOVA. The
    between-subjects covariates come first, each fit on the data as they are; then the
    within-subjects ones, each fit on the data adjusted for the between-subjects covariates. The
    adjustments add up.

    A numeric covariate x is centered and fit as a straight line, so y becomes y - b (x - mean(x)),
    with b the slope of lm(y ~ x): for a between-subjects covariate across the participants, on
    their mean y; for a within-subjects covariate within each participant, on their mean y at each
    of their values of x (a participant with one value keeps their y: lm gives no slope). A factor
    covariate is fit with one coefficient per level (Helmert coded), so the fitted value of a level
    is its mean and the intercept is the mean of the level means.

    As in ez, the means keep a missing value (R's mean()), a missing covariate value is a group of
    its own (plyr), and each fit warns or stops as R does (_check_ez_covariate_fit). ez warns about
    a numeric covariate when it comes to it, and fits the participants in R's order of the ids
    (order, the labels of each column in R's level order).
    """
    data = data.copy()
    order = order or {}
    within_keys = list(dict.fromkeys(within + within_full + diffs))

    def factor_levels(cov):
        # None for a numeric covariate; R's levels for a factor (with the unused categories of a
        # categorical)
        if cov in numeric_covariates:
            return None
        return order[cov] if cov in order else r_levels(data[cov].dropna())

    if between_covariates:
        keys = list(dict.fromkeys([wid] + between_covariates + within_keys))
        temp = _r_cell_means(data, keys, dependent)
        temp = _r_cell_means(temp, list(dict.fromkeys([wid] + between_covariates)), dependent)
        for cov in between_covariates:
            if cov in numeric_covariates:
                warnings.warn(_EZ_NUMERIC_COVARIATE.format(cov))
            _check_ez_covariate_fit(temp, cov, dependent, factor_levels(cov))
            if cov in numeric_covariates:
                slope = _covariate_slope(temp[cov], temp[dependent])
                data[dependent] = data[dependent] - slope * (data[cov] - temp[cov].mean())
                continue
            level_means = temp.groupby(cov)[dependent].mean()
            intercept = level_means.mean()
            data[dependent] = data[dependent] - data[cov].map(level_means) + intercept
    if within_covariates:
        keys = list(dict.fromkeys([wid] + within_covariates + within_keys))
        temp = _r_cell_means(data, keys, dependent)
        # ez fits one participant after another, in the order of its data: R's order of the ids
        rank = {label: i for i, label in enumerate(order.get(wid, []))}
        participants = sorted(pd.unique(data[wid]), key=lambda label: rank.get(label, len(rank)))
        for cov in within_covariates:
            per_subject = _r_cell_means(temp, [wid, cov], dependent)
            if cov in numeric_covariates:
                warnings.warn(_EZ_NUMERIC_COVARIATE.format(cov))
            fits = dict(list(per_subject.groupby(wid, sort=False)))
            for subject in participants:
                if subject in fits:
                    _check_ez_covariate_fit(fits[subject], cov, dependent, factor_levels(cov))
            if cov in numeric_covariates:
                # one point per participant and value of the covariate
                slopes = {subject: _covariate_slope(points[cov], points[dependent])
                          for subject, points in per_subject.groupby(wid, sort=True)}
                centers = per_subject.groupby(wid)[cov].mean()
                data[dependent] = data[dependent] - data[wid].map(slopes) * (data[cov] - data[wid].map(centers))
                continue
            intercept = per_subject.groupby(wid)[dependent].transform("mean")
            shift = per_subject.assign(shift=intercept - per_subject[dependent]).set_index([wid, cov])["shift"]
            index = pd.MultiIndex.from_arrays([data[wid], data[cov]])
            data[dependent] = data[dependent] + shift.reindex(index).to_numpy()
    return data


def _check_ez_covariate_fit(points, cov, dependent, levels):
    """
    R's warning and stops in one of ez's fits of lm(dv ~ covariate). lm() leaves out a point whose
    covariate or dependent variable is missing; a numeric covariate is centered first, so one
    missing value makes all of them missing. A factor covariate is given Helmert contrasts first,
    which takes two levels; lm() then warns when the points it keeps lack a level, and stops when
    they have fewer than two. Last, ez's temp$fitted = fitted(fit) stops when lm() left out a
    point.

    Parameters:
    points (pandas.DataFrame): The points of the fit, with the columns cov and dependent.
    cov (str): The covariate.
    dependent (str): The dependent variable.
    levels (list or None): The levels of a factor covariate; None for a numeric covariate.

    Examples:
    >>> points = pd.DataFrame({"c": ["a", "b", np.nan], "y": [1.0, 2.0, 3.0]})
    >>> _check_ez_covariate_fit(points, "c", "y", levels=["a", "b"])
    Traceback (most recent call last):
    ...
    ValueError: replacement has 2 rows, data has 3
    """
    if levels is not None and len(levels) < 2:
        raise ValueError(_R_CONTRASTS_LEVELS)
    known = points[cov].notna()
    if levels is None and not known.all():
        known = known & False
    complete = known & points[dependent].notna()
    if levels is not None:
        left = set(points.loc[complete, cov])
        if len(left) < len(levels):
            warnings.warn(_R_CONTRASTS_DROPPED)
        if len(left) < 2:
            raise ValueError(_R_CONTRASTS_LEVELS)
    kept = int(complete.sum())
    if kept == 0:
        raise ValueError("0 (non-NA) cases")
    if kept < len(points):
        raise ValueError(f"replacement has {kept} rows, data has {len(points)}")


def _aov_anova_table(aov):
    """ez's ezANOVA_aov table (type 1): one row per tested term of every error stratum, effects by order."""
    residual = aov[aov["term"] == "Residuals"].set_index("group", drop=False) if len(aov) else aov
    rows = []
    for _, row in aov[aov["term"] != "Residuals"].iterrows():
        if pd.isna(row["p.value"]):
            continue
        res = residual.loc[row["group"]]
        rows.append({"Effect": row["term"], "DFn": row["df"], "DFd": res["df"], "SSn": row["sumsq"],
                     "SSd": res["sumsq"], "F": row["statistic"], "p": row["p.value"]})
    table = pd.DataFrame(rows)
    return table.iloc[np.argsort(table["Effect"].str.count(":").to_numpy(), kind="stable")].reset_index(drop=True)


def _mlm_univariate_tests(design, white_adjust, type=3):
    """Type II or III univariate tests of every between x within term (car::Anova on an mlm)."""
    x, n = design.x, design.x.shape[0]
    xtx_inv = np.linalg.pinv(x.T @ x)
    df_error = n - np.linalg.matrix_rank(x)
    if not design.within and df_error == 0:
        # car::Anova.lm's first check (one participant in every between cell)
        raise ValueError("residual df = 0")
    rows, sphericity = [], []
    for within_term in design.within_terms:
        z = design.y @ design.within_contrast(within_term) if design.within else design.y
        coef = xtx_inv @ x.T @ z
        residuals = z - x @ coef
        error = residuals.T @ residuals
        if not design.within and error[0, 0] < np.sqrt(np.finfo(float).eps):
            # car::Anova.lm (ez's path for between-only designs) stops on a vanishing residual sum of squares,
            # in absolute terms: a DV scaled down by 1e-5 stops too, and so does a covariate diff that leaves
            # only rounding noise (diff = a within covariate, no within factor)
            raise ValueError("residual sum of squares is 0 (within rounding error)")
        p = z.shape[1]
        if white_adjust and not design.within:
            leverage = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
            meat = x.T @ (x * (residuals[:, 0] ** 2 / (1 - leverage) ** 2)[:, None])
            hc3 = xtx_inv @ meat @ xtx_inv
        for index, (between_term, columns) in enumerate(zip(design.between_terms, design.x_blocks)):
            q = len(columns)
            estimate = coef[columns]
            # type II: the term is tested net of the terms that contain it (car's "relatives")
            relatives = [c for t, b in zip(design.between_terms, design.x_blocks) if set(between_term) < set(t)
                         for c in b] if type == 2 else []
            if type == 2 and not design.within and not between_term:
                continue  # car::Anova.lm type II has no intercept row
            if white_adjust and not design.within:
                if relatives:
                    # car: hypothesis rows conjugate (in the HC3 metric) to the relatives' coefficients
                    s_rr, s_tr = hc3[np.ix_(relatives, relatives)], hc3[np.ix_(columns, relatives)]
                    hyp = np.hstack([np.eye(q), -s_tr @ np.linalg.inv(s_rr)])
                    idx = list(columns) + relatives
                    b = coef[idx][:, 0]
                    wald = float((hyp @ b) @ np.linalg.solve(hyp @ hc3[np.ix_(idx, idx)] @ hyp.T, hyp @ b))
                else:
                    wald = float(estimate[:, 0] @ np.linalg.solve(hc3[np.ix_(columns, columns)], estimate[:, 0]))
                f_value = wald / q
                rows.append({"Effect": _effect_name(between_term, within_term), "DFn": q, "DFd": df_error,
                             "F": f_value, "p": stats.f.sf(f_value, q, df_error)})
                continue
            if type == 2:
                def wald_matrix(cols):
                    return coef[cols].T @ np.linalg.solve(xtx_inv[np.ix_(cols, cols)], coef[cols])
                if not between_term:  # intercept: all coefficients net of all the others
                    rest = [c for b in design.x_blocks[1:] for c in b]
                    hypothesis = wald_matrix(columns + rest) - (wald_matrix(rest) if rest else 0)
                else:
                    hypothesis = wald_matrix(columns + relatives) - (wald_matrix(relatives) if relatives else 0)
            else:
                hypothesis = estimate.T @ np.linalg.solve(xtx_inv[np.ix_(columns, columns)], estimate)
            ssn, ssd = float(np.trace(hypothesis)), float(np.trace(error))
            dfn, dfd = q * p, df_error * p
            f_value = (ssn / dfn) / (ssd / dfd)
            rows.append({"Effect": _effect_name(between_term, within_term), "DFn": dfn, "DFd": dfd,
                         "SSn": ssn, "SSd": ssd, "F": f_value, "p": stats.f.sf(f_value, dfn, dfd)})
            if p > 1:
                w, p_w = _mauchly(error, df_error, design.y.shape[1])
                gg, hf = _sphericity_epsilons(error, df_error)
                hf_used = min(1.0, hf)
                sphericity.append({"Effect": rows[-1]["Effect"], "W": w, "p_W": p_w, "GGe": gg,
                                   "p[GG]": stats.f.sf(f_value, dfn * gg, dfd * gg), "HFe": hf,
                                   "p[HF]": stats.f.sf(f_value, dfn * hf_used, dfd * hf_used)})
    order = ["(Intercept)"] + [":".join(t) for t in _r_terms(design.between + design.within)]
    anova = pd.DataFrame(rows)
    anova = anova.iloc[np.argsort([order.index(e) for e in anova["Effect"]], kind="stable")].reset_index(drop=True)
    sphericity = pd.DataFrame(sphericity)
    if len(sphericity):
        sphericity = sphericity.iloc[np.argsort([order.index(e) for e in sphericity["Effect"]], kind="stable")]
        sphericity = sphericity.reset_index(drop=True)
    return anova, sphericity


def _levene_between(design):
    """ez's Levene test (car::leveneTest, median-centered): one-way ANOVA of |y - cell median|."""
    y = design.y[:, 0]
    cells = pd.Series(list(zip(*[design.between_codes[f] for f in design.between])))
    medians = pd.Series(y).groupby(cells).transform("median")
    absolute = pd.Series(np.abs(y - medians.to_numpy()))
    groups = absolute.groupby(cells)
    grand = absolute.mean()
    ssn = float(sum(len(g) * (g.mean() - grand) ** 2 for _, g in groups))
    ssd = float(sum(((g - g.mean()) ** 2).sum() for _, g in groups))
    dfn, dfd = groups.ngroups - 1, len(y) - groups.ngroups
    f_value = (ssn / dfn) / (ssd / dfd)
    return pd.DataFrame([{"DFn": dfn, "DFd": dfd, "SSn": ssn, "SSd": ssd, "F": f_value,
                          "p": stats.f.sf(f_value, dfn, dfd)}])


class _Strata:
    """Error strata of aov(y ~ between * within + Error(wid / (within))) on long data."""

    def __init__(self, long, dv, wid, within, between, levels):
        self.long, self.dv, self.wid, self.within, self.between = long, dv, wid, within, between
        self.levels = levels
        self.y = long[dv].to_numpy(dtype=float)
        n_subjects = long[wid].nunique()
        if within:
            self.names = [wid] + [":".join([wid] + t) for t in _r_terms(within)]
            self.within_sets = [[]] + _r_terms(within)
            self.ranks = [n_subjects - 1] + [n_subjects * int(np.prod([len(levels[f]) - 1 for f in t]))
                                             for t in _r_terms(within)]
        else:
            self.names, self.within_sets, self.ranks = [None], [None], [len(long) - 1]

    def _average(self, v, keys):
        if not keys:
            return np.full(len(v), v.mean())
        cache = self.__dict__.setdefault("_codes", {})
        key = tuple(keys)
        if key not in cache:
            arrays = [self.long[k].to_numpy() for k in keys]
            codes = (pd.MultiIndex.from_arrays(arrays).factorize()[0] if len(keys) > 1
                     else pd.factorize(arrays[0])[0])
            cache[key] = (codes, np.bincount(codes))
        codes, counts = cache[key]
        return (np.bincount(codes, weights=v) / counts)[codes]

    def project(self, v, stratum):
        """Projection of an observation vector onto one error stratum."""
        within_set = self.within_sets[stratum]
        if within_set is None:
            return v - v.mean()
        result = np.zeros_like(v, dtype=float)
        for size in range(len(within_set) + 1):
            for subset in combinations(within_set, size):
                sign = (-1) ** (len(within_set) - size)
                result += sign * self._average(v, [self.wid] + list(subset))
        if not within_set:
            result -= v.mean()
        return result


def _aov_table(strata):
    """Sequential (Type I) sums of squares per error stratum, as summary(aov) gives them."""
    long = strata.long
    factors = strata.between + strata.within
    codes = {f: np.array([strata.levels[f].index(v) for v in long[f]]) for f in factors}
    terms = _r_terms(factors)
    columns = {":".join(t): _term_columns(codes, strata.levels, t) for t in terms}
    rows, residual_ms = [], []
    for s, name in enumerate(strata.names):
        y_s = strata.project(strata.y, s)
        basis = np.zeros((len(y_s), 0))
        term_rows = []
        for term, x in columns.items():
            x_s = np.column_stack([strata.project(x[:, j], s) for j in range(x.shape[1])])
            if basis.shape[1]:
                x_s = x_s - basis @ (basis.T @ x_s)
            u, singular, _ = np.linalg.svd(x_s, full_matrices=False)
            new = u[:, singular > 1e-8 * max(1.0, singular.max(initial=0))]
            if new.shape[1] == 0:
                continue
            ss = float(np.sum((new.T @ y_s) ** 2))
            term_rows.append({"group": name, "term": term, "sumsq": ss, "df": new.shape[1]})
            basis = np.column_stack([basis, new])
        df_res = strata.ranks[s] - basis.shape[1]
        ss_res = float(y_s @ y_s - sum(r["sumsq"] for r in term_rows))
        ms_res = ss_res / df_res if df_res > 0 else np.nan
        for row in term_rows:
            row["meansq"] = row["sumsq"] / row["df"]
            row["statistic"] = row["meansq"] / ms_res if df_res > 0 else np.nan
            row["p.value"] = stats.f.sf(row["statistic"], row["df"], df_res) if df_res > 0 else np.nan
        rows.extend(term_rows)
        if df_res > 0:
            rows.append({"group": name, "term": "Residuals", "sumsq": ss_res, "df": df_res, "meansq": ms_res,
                         "statistic": np.nan, "p.value": np.nan})
        residual_ms.append((ms_res, df_res))
    return pd.DataFrame(rows), residual_ms


def _anova_stats(table, digits=3):
    """sjstats::anova_stats on a summary(aov) table (every row but the last is treated as a term)."""
    ss, df, ms = table["sumsq"].to_numpy(), table["df"].to_numpy(dtype=float), table["meansq"].to_numpy()
    n_terms = len(table) - 1
    ms_resid, ss_resid, ss_total, n = ms[-1], ss[-1], ss.sum(), df.sum() + 1
    t = slice(0, n_terms)
    etasq = ss[t] / ss_total
    partial_etasq = ss[t] / (ss[t] + ss_resid)
    omegasq = (ss[t] - df[t] * ms_resid) / (ss_total + ms_resid)
    partial_omegasq = (df[t] * (ms[t] - ms_resid)) / (df[t] * ms[t] + (n - df[t]) * ms_resid)
    epsilonsq = (ss[t] - df[t] * ms_resid) / ss_total
    cohens_f = np.sqrt(partial_etasq / (1 - partial_etasq))
    effect = pd.DataFrame({"etasq": etasq, "partial.etasq": partial_etasq, "omegasq": omegasq,
                           "partial.omegasq": partial_omegasq, "epsilonsq": epsilonsq, "cohens.f": cohens_f})
    effect = pd.concat([effect, pd.DataFrame([{c: np.nan for c in effect.columns}])], ignore_index=True)
    out = pd.concat([effect, table.reset_index(drop=True)], axis=1)
    df2 = df[-1]
    if (cohens_f ** 2 < 0).any() or (df[t] < 1).any() or df2 < 1:
        power = [np.nan] * len(out)
    else:
        lam = cohens_f ** 2 * (df[t] + df2 + 1)
        critical = r_qf(0.05, df[t], df2, lower_tail=False)
        power = list(r_pnf(critical, df[t], df2, lam, lower_tail=False)) + [np.nan]
    out["power"] = power
    numeric = out.select_dtypes("number").columns
    # + 0.0 makes a -0 from rounding a 0, as R prints it
    out[numeric] = out[numeric].apply(lambda c: c.map(lambda v: r_round(v, digits) + 0.0))
    return out


def _pairwise_means(strata, aov_ms, factors_subset, family_factors):
    """emmeans pairwise comparisons (Tukey adjusted) of the cells of factors_subset."""
    long = strata.long
    model_factors = strata.between + strata.within
    full_levels = [strata.levels[f] for f in model_factors]
    full_cells = [tuple(reversed(c)) for c in product(*reversed(full_levels))]
    full_index = {c: i for i, c in enumerate(full_cells)}
    obs_cell = np.array([full_index[c] for c in zip(*[long[f].to_numpy() for f in model_factors])])
    counts = np.bincount(obs_cell, minlength=len(full_cells)).astype(float)
    cell_means = np.bincount(obs_cell, weights=strata.y, minlength=len(full_cells)) / counts
    positions = [model_factors.index(f) for f in factors_subset]
    level_lists = [strata.levels[f] for f in factors_subset]
    cells = [tuple(reversed(c)) for c in product(*reversed(level_lists))]  # first factor fastest
    # emmeans writes the factor name before levels that are all numbers (time1) and puts a cell
    # label with -, +, / or * in parentheses: (time-1 a)
    numeric = [all(_r_as_number(r_label(v)) is not None for v in levels) for levels in level_lists]
    names = [[f"{f}{r_label(v)}" if is_numeric else r_label(v) for v in levels]
             for f, levels, is_numeric in zip(factors_subset, level_lists, numeric)]
    labels = [" ".join(names[k][level_lists[k].index(v)] for k, v in enumerate(c)) for c in cells]
    labels = [f"({label})" if re.search(r"[-+/*]", label) else label for label in labels]
    membership = np.array([[tuple(fc[p] for p in positions) == c for fc in full_cells] for c in cells], dtype=float)
    weights = membership / membership.sum(axis=1, keepdims=True)  # equal weights over the other factors
    means = weights @ cell_means
    strata_used = [(s, ms, df_s) for s, (ms, df_s) in enumerate(aov_ms) if df_s > 0]
    rows = []
    for i, j in combinations(range(len(cells)), 2):
        a = ((weights[i] - weights[j]) / counts)[obs_cell]
        parts = []
        for s, ms, df_s in strata_used:
            projected = strata.project(a, s)
            parts.append((ms * float(projected @ projected), df_s))
        variance = sum(v for v, _ in parts)
        df = variance ** 2 / sum(v ** 2 / d for v, d in parts if v > 1e-14 * variance)
        estimate = means[i] - means[j]
        se = np.sqrt(variance)
        t_ratio = estimate / se
        rows.append({"contrast": f"{labels[i]} - {labels[j]}", "estimate": estimate, "SE": se, "df": df,
                     "t.ratio": t_ratio})
    result = pd.DataFrame(rows)
    if len(result):  # one vectorized ptukey call for every comparison (a call per row is the slow way)
        result["p.value"] = ptukey(np.abs(result["t.ratio"].to_numpy()) * np.sqrt(2), len(cells),
                                   result["df"].to_numpy(), lower_tail=False)
    return result


_FACTORIAL_COMMENT = {
    "DFn": "Degrees of Freedom\nfor numerator", "DFd": "Degrees of Freedom\nfor denominator",
    "SSn": "Sum of Squares\nfor numerator", "SSd": "Sum of Squares\nfor denominator",
    "dv": "Dependent Variable", "df": "Degrees of Freedom", "sumsq": "Sum of squares",
    "meansq": "Mean sum of squares",
    "statistic": "F value of the aov model, with sequential (Type I) sums of squares and no HC3 correction, so it can differ from F on the ANOVA sheet",
    "p.value": "p for this F value (Type I, no HC3 correction)",
    "etasq": "Effect size\neta squared\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
    "partial.etasq": "Effect size\npartial eta squared",
    "omegasq": "Effect size\nomega squared\n0.01 ~ small\n0.06 ~ medium\n0.14 ~ large",
    "partial.omegasq": "Effect size\npartial omega squared", "epsilonsq": "Effect size\nepsilon squared",
    "cohens.f": "Effect size\nCohen's f\n0.10 ~ small\n0.25 ~ medium\n0.40 ~ large",
    "power": "Observed power: the power of the F test at alpha 0.05 for the effect size found, not for an effect size chosen in advance",
    "DFn[L]": "Levene test, centered on the medians (Brown-Forsythe): one test across all cells, repeated on every row\nDegrees of Freedom\nfor numerator", "DFd[L]": "Levene test, centered on the medians (Brown-Forsythe): one test across all cells, repeated on every row\nDegrees of Freedom\nfor denominator",
    "SSn[L]": "Levene test, centered on the medians (Brown-Forsythe): one test across all cells, repeated on every row\nSum of squares\nfor numerator", "SSd[L]": "Levene test, centered on the medians (Brown-Forsythe): one test across all cells, repeated on every row\nSum of squares\nfor denominator",
    "F[L]": "Levene test, centered on the medians (Brown-Forsythe): one test across all cells, repeated on every row\nF", "p[L]": "Levene test, centered on the medians (Brown-Forsythe): one test across all cells, repeated on every row\np\nif significant, the assumption of homoscedasticity is violated",
    "W[M]": "Mauchly's Test\nW", "p[M]": "Mauchly's Test\np\nIf significant, the assumption of sphericity is violated",
    "GGe": "Greenhouse-Geisser\nepsilon", "p[GG]": "Greenhouse-Geisser\np adjusted for violated sphericity",
    "HFe": "Huynh-Feldt\n epsilon", "p[HF]": "Huynh-Feldt\np adjusted for violated sphericity",
    "Effect": "Term of the model: a factor or an interaction of factors",
    "term": "Term of the aov model: a factor, an interaction of factors or the residuals",
    "F": "F value of the effect, from the sums of squares of the type in the title; HC3-corrected when white.adjust is TRUE and all factors are between-subjects",
    "p": "p for F. Red when below 0.05. For within-subjects effects it is not corrected for sphericity: see p[GG] and p[HF]",
    "p<.05": "* when p is below 0.05",
    "ges": "Effect size\ngeneralized eta squared (Bakeman, 2005)",
}

# ez's stop() when car::Anova fails on a design with within factors (inside its try())
_EZ_ANOVA_FAILED = ("The car::Anova() function used to compute results and assumption tests seems "
                    "to have failed. Most commonly this is because you have too few subjects "
                    "relative to the number of cells in the within-Ss design. It is possible that "
                    "trying the ANOVA again with \"type=1\" may yield results (but definitely no "
                    "assumption tests).")


# car::Anova's match.arg(type), as R 4.6 writes it
_CAR_TYPE_CHOICES = ("'arg' should be one of "
                     "\u201cII\u201d, \u201cIII\u201d, \u201c2\u201d, \u201c3\u201d")
# ez's warnings, word for word (ezANOVA_main), in the order ez gives them
_EZ_REMOVED_SS = ('You have removed one or more Ss from the analysis. '
                  'Refactoring "{}" for ANOVA.')
_EZ_REMOVED_LEVELS = ('You have removed one or more levels from variable "{}". '
                      'Refactoring for ANOVA.')
_EZ_NONUNIQUE_WID = ("The column supplied as the wid variable contains non-unique values across "
                     "levels of the supplied between-Ss variables. Automatically fixing this by "
                     "generating unique wid labels.")
_EZ_UNBALANCED = ("Data is unbalanced (unequal N per group). Make sure you specified a "
                  "well-considered value for the type argument to ezANOVA().")
_EZ_ANCOVA = ("Implementation of ANCOVA in this version of ez is experimental and not yet fully "
              "validated. Also, note that ANCOVA is intended purely as a tool to increase "
              "statistical power; ANCOVA can not eliminate confounds in the data. Specifically, "
              "covariates should: (1) be uncorrelated with other predictors and (2) should have "
              "effects on the DV that are independent of other predictors. Failure to meet these "
              "conditions may dramatically increase the rate of false-positives.")
_EZ_NUMERIC_COVARIATE = 'Covariate"{}" is numeric and will therefore be fit to a linear effect.'
# R's contrasts<- and model.frame() in ez's lm(dv ~ covariate)
_R_CONTRASTS_LEVELS = "contrasts can be applied only to factors with 2 or more levels"
_R_CONTRASTS_DROPPED = "contrasts dropped from factor ezCov due to missing levels"
_EZ_WITHIN_FULL = ('Collapsing data to cell means first using variables supplied to "within_full", '
                   'then collapsing the resulting means to means for the cells supplied to '
                   '"within".')
_EZ_CELL_MEANS = ('Collapsing data to cell means. *IF* the requested effects are a subset of the '
                  'full design, you must use the "within_full" argument, else results may be '
                  'inaccurate.')
_EZ_DIFF = 'Collapsing "{}" to a difference score ("{}"-"{}") prior to computing statistics.'
_EZ_TYPE1_UNBALANCED = ('Using "type==1" is highly questionable when data are unbalanced and there '
                        'is more than one variable. Hopefully you are doing this for demonstration '
                        'purposes only!')
# texts that R reads as a missing value or NULL when rwf pastes type into the ez call it parses
_R_NA_TEXTS = ("NA", "NaN", "NA_integer_", "NA_real_", "NA_character_", "NA_complex_")


def _ez_type(type):
    """
    type as ez gets it from rwf, which pastes type into the ezANOVA call it parses: a number (TRUE
    is 1, FALSE 0, an imaginary number complex), R's NA as a float NaN, R's NULL as None, or the
    name of an object that R does not find.

    Parameters:
    type: The type given to report_factorial_anova: a number, a bool, None, a missing value, or a
        text that R reads as code ("2", "2L", "0x2", "0x1.8", "0x1p1", "1i", "Inf", "TRUE", "NA",
        "NaN", "NULL"; an empty text is an empty argument, so ezANOVA's default, 2; any other
        text, such as "III", is the name of a missing object).

    Returns:
    tuple: (type, missing_object): missing_object is the text when R reads it as the name of an
    object, else None.

    Examples:
    >>> _ez_type("0x3"), _ez_type("2L"), _ez_type("TRUE"), _ez_type("III")
    ((3, None), (2, None), (1, None), (3, 'III'))
    >>> _ez_type("NA")[0] != _ez_type("NA")[0], _ez_type("NULL"), _ez_type(" ")
    (True, (None, None), (2, None))
    """
    missing_object = None
    if isinstance(type, str):
        literal = type.strip()
        if not literal:
            # rwf's call then has an empty "type=": R takes the default of ezANOVA's type, 2
            type = 2
        elif re.fullmatch(r"[+-]?((\d+\.?\d*|\.\d+)([eE][+-]?\d+)?L?|Inf)", literal):
            type = float(literal.rstrip("L"))
        elif re.fullmatch(r"[+-]?0[xX](?=\.?[0-9a-fA-F])[0-9a-fA-F]*\.?[0-9a-fA-F]*"
                          r"([pP][+-]?\d+)?L?", literal):
            # R's hexadecimal constants: "0x3", "0x1.8", "0x1p1"
            type = float.fromhex(literal.rstrip("L"))
        elif re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?i", literal):
            # an imaginary number ("1i"): never 1, 2 or 3, so another type, as 4
            type = complex(0, float(literal.rstrip("i")))
        elif literal in ("TRUE", "T", "FALSE", "F"):
            type = literal in ("TRUE", "T")
        elif literal in _R_NA_TEXTS:
            type = np.nan
        elif literal == "NULL":
            type = None
        else:
            missing_object, type = type, 3
    elif type is not None and pd.isna(type):
        type = np.nan  # pandas' NA or a NaN: R's NA
    whole = type is not None and not isinstance(type, complex) and np.isfinite(type)
    if whole and type == int(type):
        type = int(type)  # TRUE is 1, as R's type != 1
    return type, missing_object


def _r_literal_warning(type):
    """
    The warning R's parser gives on an integer constant (a number with L) that has a decimal
    point or is not a whole number of R's integer range, when rwf pastes type as a text into the
    ezANOVA call it parses; None for other values.

    Parameters:
    type: The type given to report_factorial_anova.

    Returns:
    str or None: R's warning, word for word.

    Examples:
    >>> _r_literal_warning("3.0L")
    'integer literal 3.0L contains unnecessary decimal point'
    >>> _r_literal_warning("-3.5L")
    'integer literal 3.5L contains decimal; using numeric value'
    >>> _r_literal_warning("1e-1L"), _r_literal_warning("1.5e1L"), _r_literal_warning(3)
    ('non-integer value 1e-1L qualified with L; using numeric value', None, None)
    """
    if not isinstance(type, str):
        return None
    # the sign is an operator of its own: R's warning names the constant without it
    constant = re.fullmatch(r"[+-]?((\d+\.?\d*|\.\d+)([eE][+-]?\d+)?L)", type.strip())
    if constant is None:
        return None
    text, dot, exponent = constant.group(1), "." in constant.group(2), constant.group(3)
    value = float(text[:-1])
    if not (abs(value) <= 2147483647 and value == int(value)):
        if dot and not exponent:
            return f"integer literal {text} contains decimal; using numeric value"
        return f"non-integer value {text} qualified with L; using numeric value"
    if dot and not exponent:
        return f"integer literal {text} contains unnecessary decimal point"
    return None


def _check_car_residuals(design):
    """
    The first checks of car::Anova.lm, which ez's path for a between-only design reaches before
    car reads type (match.arg): the residual degrees of freedom and the residual sum of squares.

    Parameters:
    design (_Design): A between-only design.

    Returns:
    None: raises car's error when the residual df is 0 or the residual sum of squares vanishes.

    Examples:
    >>> long = pd.DataFrame({"id": ["1", "2", "3", "4"], "B": ["a", "a", "b", "b"],
    ...                      "y": [1.0, 2.0, 4.0, 3.0]})
    >>> _check_car_residuals(_Design(long, "y", "id", [], ["B"]))
    >>> _check_car_residuals(_Design(long.iloc[[0, 2]], "y", "id", [], ["B"]))
    Traceback (most recent call last):
    ...
    ValueError: residual df = 0
    """
    x, y = design.x, design.y[:, 0]
    if x.shape[0] - np.linalg.matrix_rank(x) == 0:
        raise ValueError("residual df = 0")
    residual = y - x @ (np.linalg.pinv(x) @ y)
    if residual @ residual < np.sqrt(np.finfo(float).eps):
        raise ValueError("residual sum of squares is 0 (within rounding error)")


def _r_cell_means(data, by, column):
    """
    The mean of column in every cell of by, as ez's ddply() with R's mean(): a cell with a missing
    value has a missing mean (pandas' mean would leave it out).

    Parameters:
    data (pandas.DataFrame): The data.
    by (list): The columns that make the cells.
    column (str): The column to average.

    Returns:
    pandas.DataFrame: one row per cell, sorted by the cells, with the columns of by and column. A
    missing value in by makes a cell of its own, as in plyr.

    Examples:
    >>> d = pd.DataFrame({"id": [1, 1, 2, 2], "y": [1.0, np.nan, 2.0, 4.0]})
    >>> _r_cell_means(d, ["id"], "y")["y"].tolist()
    [nan, 3.0]
    """
    grouped = data.groupby(by, sort=True, dropna=False)[column]
    return grouped.mean().mask((grouped.count() < grouped.size()).to_numpy()).reset_index()


def _ez_balanced(testdata, wid, between):
    """
    ez's balance check: the number of participants is the same in every cell of the between
    factors that has participants (True without between factors). A missing between value is a
    cell of its own, as in plyr.

    Parameters:
    testdata (pandas.DataFrame): The data, one row per participant and cell.
    wid (str): Participant id column.
    between (list): Between-subjects factor columns.

    Returns:
    bool: whether the design is balanced.

    Examples:
    >>> d = pd.DataFrame({"id": [1, 2, 3], "B": ["a", "a", "b"]})
    >>> _ez_balanced(d, "id", ["B"]), _ez_balanced(d[d["id"] != 1], "id", ["B"])
    (False, True)
    """
    if not between:
        return True
    participants = testdata[[wid] + between].drop_duplicates()
    return participants.groupby(between, sort=False, dropna=False).size().nunique() == 1


def _check_ez_design(within, between):
    """
    The first check of ez::ezANOVA on the design, with R's own message: there is at least one
    within or between factor (_check_ez_diff has the checks of diff, which ez makes later).

    Parameters:
    within, between (list): Within- and between-subjects factor columns.

    Returns:
    None: raises R's error when both are empty.

    Examples:
    >>> _check_ez_design(["W"], [])
    >>> _check_ez_design([], [])
    Traceback (most recent call last):
    ...
    ValueError: is.null(within) & is.null(between)
    You must specify at least one independent variable.
    """
    if not within and not between:
        raise ValueError("is.null(within) & is.null(between)\nYou must specify at least one independent variable.")


def _check_ez_diff(testdata, wid, within, diffs):
    """
    ez::ezANOVA's checks of diff, with R's own messages and in R's order: diff names one factor
    with exactly two levels per participant that is not in within. (A diff that is not a column
    stops earlier, when rwf selects the columns of the design.)

    Parameters:
    testdata (pandas.DataFrame): The data, one row per participant and cell.
    wid (str): Participant id column.
    within (list): Within-subjects factor columns.
    diffs (list): The diff column, in a list (empty without diff).

    Returns:
    None: raises R's error when diff is not a two-level within variable.

    Examples:
    >>> d = pd.DataFrame({"id": [1, 1, 2, 2], "D": ["a", "b", "a", "b"]})
    >>> _check_ez_diff(d, "id", [], ["D"])
    >>> _check_ez_diff(d, "id", ["D"], ["D"])
    Traceback (most recent call last):
    ...
    ValueError: Variable supplied to "diff" ("D") does not appear to be a within variable.
    """
    if diffs:
        if len(diffs) > 1:
            raise ValueError('Provide only one value to "diff".')
        diff = diffs[0]
        # ez counts the (participant, diff) pairs; if diff is one of within the table is
        # participant x diff, whose cells hold 1 each, so it never reaches 2
        pairs = testdata[[wid, diff]].drop_duplicates()
        counts = pairs.groupby(wid)[diff].size()
        if diff in within or not (counts == 2).all():
            raise ValueError(f'Variable supplied to "diff" ("{diff}") does not appear to be a within variable.')
        if testdata[diff].nunique() != 2:
            raise ValueError('The column passed as argument "diff" must have precisely 2 levels.')


def _difference_scores(long, dependent, wid, within, between, diff, reverse_diff, order=None):
    """
    ez's diff: the second level of diff minus the first (levels reversed with reverse_diff), per
    cell, with ez's warning that says which. order: the labels of each column in R's level order
    (numbers sorted as numbers); without it the labels are sorted.

    Parameters:
    long (pandas.DataFrame): One row per participant and cell of the design, diff included.
    dependent (str): The dependent variable.
    wid (str): Participant id column.
    within, between (list): Within- and between-subjects factor columns.
    diff (str): The two-level column to collapse.
    reverse_diff (bool): Subtract the second level from the first instead.
    order (dict, optional): Labels of each column in R's level order.

    Returns:
    pandas.DataFrame: one row per participant and cell, the difference in dependent.

    Examples:
    >>> import warnings
    >>> long = pd.DataFrame({"id": ["1", "1", "2", "2"], "D": ["10", "2", "10", "2"],
    ...                      "y": [5.0, 3.0, 4.0, 1.0]})
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     scores = _difference_scores(long, "y", "id", [], [], "D", False,
    ...                                 order={"D": ["2", "10"]})
    >>> scores["y"].tolist(), str(caught[0].message)
    ([2.0, 3.0], 'Collapsing "D" to a difference score ("10"-"2") prior to computing statistics.')
    """
    present = set(long[diff])
    levels = [v for v in order[diff] if v in present] if order else r_levels(long[diff])
    if reverse_diff:
        levels = levels[::-1]
    if len(long) != long[wid].nunique() * int(np.prod([long[f].nunique() for f in within])) * 2:
        raise ValueError("One or more cells is missing data. Try using ezDesign() to check your data.")
    warnings.warn(_EZ_DIFF.format(diff, levels[1], levels[0]))
    keys = [wid] + within + between
    second = long.loc[long[diff] == levels[1], keys + [dependent]]
    first = long.loc[long[diff] == levels[0], keys + [dependent]]
    # merge() matches missing keys with each other, so a participant with a missing between value
    # keeps a score, as plyr keeps NA as a group of its own (pivot_table would drop them)
    wide = second.merge(first, on=keys, suffixes=("", "_first"))
    wide[dependent] = wide[dependent] - wide[dependent + "_first"]
    return wide[keys + [dependent]].sort_values([wid] + between + within, kind="stable") \
        .reset_index(drop=True)


@r_records_call
def report_factorial_anova(df, dv, wid, within=None, within_full=None, between=None, within_covariates=None,
                           between_covariates=None, observed=None, diff=None, reverse_diff=False, type=3,
                           white_adjust=True, detailed=True, return_aov=True, file=None, post_hoc_test=True):
    """
    Factorial ANOVA for between-subjects, within-subjects (repeated measures)
    and mixed designs (port of rwf::report_factorial_anova, which wraps
    ez::ezANOVA, sjstats::anova_stats and emmeans), with Levene's test,
    Mauchly's test and Greenhouse-Geisser / Huynh-Feldt corrections, effect
    sizes and Tukey-adjusted pairwise comparisons of every main effect and
    interaction.

    The data are first averaged per participant and condition. The omnibus
    tests are Type III with sum-to-zero contrasts. With white_adjust=True
    (default) a between-subjects-only design uses HC3 heteroscedasticity
    corrected F tests, and, as in ez, the sums of squares and generalized
    eta-squared (ges) are then not reported. Effect sizes use sequential
    sums of squares per error stratum, as sjstats does. Within-subjects
    designs must be complete: every participant in every within cell.

    Covariates are ez's ANCOVA path, which ez calls experimental: the
    dependent variable is adjusted for each covariate before the ANOVA, and
    the ANOVA gives the covariates no degrees of freedom. A numeric covariate
    x is fit as a straight line, y - b (x - mean(x)) with b the slope of
    lm(y ~ x): a between-subjects covariate across the participants, on their
    mean y; a within-subjects covariate within each participant, on their
    mean y at each of their values of x (one value: no change). A covariate
    that is not numeric is a factor, whose level means are made equal. Each
    covariate is fit on its own and the adjustments add up: the
    between-subjects covariates on the data as they are, the within-subjects
    ones on the data adjusted for the between-subjects ones. A participant who
    has only one level of a within factor covariate stops as in R ("contrasts
    can be applied only to factors with 2 or more levels"); one who lacks some
    levels but has two or more is handled as in R. return_aov is accepted for
    compatibility; the strata tables are returned instead of an aov object.

    diff: ez collapses a two-level within factor that is not in within to the
    difference of its second minus its first level (reverse_diff swaps them),
    per participant and cell of the other factors, then analyzes the
    differences: the intercept tests the mean difference, and each effect its
    interaction with diff in the full design. Where rwf stops, pwf stops with
    R's message: diff in within or between, or with other than two levels per
    participant ('does not appear to be a within variable'), a column of the
    design that is not in df ('undefined columns selected'), no within and no
    between ('You must specify at least one independent variable'). With no
    within factor and a diff on a within covariate, the difference scores are
    rounding noise and car stops with 'residual sum of squares is 0 (within
    rounding error)', as it does for any between-only design whose residual
    sum of squares is below sqrt(eps) (a DV scaled by 1e-5, say).
    within_full: factors that are only in within_full are averaged over, first
    per cell of within_full and then per cell of within, as ez does. The post
    hoc comparisons use the factors of within and between.

    type: 3 (default) is car's type III with sum-to-zero contrasts, 2 car's type II,
    1 ez's sequential aov strata (aov with an Error term). On a balanced
    between-subjects-only design, type 1 stops in R (match.arg) and pwf raises
    R's message. Any other type (4, say) gives car's type III on a within-only
    design, as ez there tests type 3 whatever type says (but 1); with between
    factors car stops: 'arg' should be one of "II", "III", "2", "3" (between
    only) or, with within factors too, ez's "The car::Anova() function used to
    compute results ... seems to have failed" message, and so does pwf. A string
    is read as rwf reads it (it pastes type into the ezANOVA call it parses):
    "4" (or "4L", "0x4") is 4, "TRUE" is 1, and "III" stops with "object 'III' not
    found". A missing type (NaN, "NA", "NaN") stops as in R with "missing value
    where TRUE/FALSE needed", None (or "NULL", R's NULL) with "argument is of
    length zero", but on a balanced between-only design with car's messages
    ('arg' should be one of ..., 'arg' must be of length 1), after car's checks
    of the residuals ("residual df = 0" with one participant per cell). An empty
    text ("") is an empty argument in rwf's ez call, so ez's default, type 2;
    "3.0L" gets R's parser warning ("integer literal 3.0L contains unnecessary
    decimal point"). The titles of the Excel sheets show type as given, and the
    call sheet the arguments as given, defaults that were given included (R's
    match.call()), texts as deparse() writes them (a backslash twice).

    Warnings: ez's warnings, with ez's words and in its order, once for every
    dependent variable: factor (pandas categorical) columns with unused levels,
    or columns with missing values ("You have removed one or more ..."), an id
    that is in more than one group of
    the between factors (ez then gives it a label for each group, such as "1 G"),
    unbalanced between-subjects cells ("Data is unbalanced ..."), covariates
    ("Implementation of ANCOVA ...", 'Covariate"X" is numeric ...'), within_full
    or a factor covariate that splits the cells ("Collapsing data to cell means
    ..."), diff ('Collapsing "W2" to a difference score ("E"-"D") ...', the
    levels sorted as R sorts them, numbers as numbers), and type 1 on unbalanced
    data with more than one factor. ez's errors come where ez gives them: a factor
    with one level, a cell with no value (also a within_full cell with no value:
    R's mean() keeps the NA), a missing within or between cell.

    Parameters:
    df (pandas.DataFrame): Long data, one row per observation.
    dv (str or list): Dependent variables, each analyzed separately.
    wid (str): Participant id column.
    within, within_full, between (list, optional): Factor columns.
    within_covariates, between_covariates (list, optional): Covariate columns:
        numeric ones are fit as straight lines, the others as factors (see above).
    observed (list, optional): Factors that are observed rather than
        manipulated; they change ges (only reported when white_adjust=False).
    diff (str, optional): Two-level within variable to collapse to a difference
        score (see above). Defaults to None.
    reverse_diff (bool, optional): Subtract the second level from the first
        instead. Defaults to False.
    type (int, optional): Sums of squares type: 3 (default), 2, 1 or another value, see above.
    white_adjust (bool, optional): HC3 tests for between-only designs and,
        as in ez, no ges column. R's white.adjust. Defaults to True.
    detailed (bool, optional): If False, drop SSn, SSd and the (Intercept) row, as ez does.
    file (str, optional): Excel filename without extension.
    post_hoc_test (bool, optional): Write the post hoc sheet. Defaults to True.

    Returns:
    dict: omnibus, omnibus_effect_size, post_hoc (DataFrames, as in rwf) and
    object (per dv: the ANOVA, sphericity or Levene tables and the strata table).

    Examples:
    rwf's example; the files go into a new temporary folder (rwf: R's temporary folder).

    >>> import itertools, os, shutil, tempfile
    >>> from pwf import set_seed
    >>> from pwf.functions_generate_data import generate_correlation_matrix
    >>> folder = tempfile.mkdtemp()
    >>> # 36 participants: B1 and B2 vary between participants (4 per cell),
    >>> # W1 and W2 vary within participants (every participant has all 9 conditions)
    >>> set_seed(12345)
    >>> grid = itertools.product(range(1, 37), ["D", "E", "F"], ["A", "B", "C"])
    >>> df = pd.DataFrame([(w1, w2, i) for i, w2, w1 in grid], columns=["W1", "W2", "id"])
    >>> df["B1"] = np.array(["G", "H", "I"])[(df["id"] - 1) % 3]
    >>> df["B2"] = np.array(["J", "K", "L"])[(df["id"] - 1) // 3 % 3]
    >>> df = df[["id", "B1", "B2", "W1", "W2"]]
    >>> correlation_matrix = np.full((4, 4), 0.01)
    >>> np.fill_diagonal(correlation_matrix, 1)
    >>> dvs = generate_correlation_matrix(correlation_matrix, nrows=len(df)) + 10
    >>> dvs.columns = [f"DV{i}" for i in range(1, 5)]
    >>> df = pd.concat([df, dvs.set_index(df.index)], axis=1)
    >>> # DV1 differs across the levels of W1 and B1
    >>> df["DV1"] = (df["DV1"] + df["W1"].map({"A": 1, "B": 2, "C": 3})
    ...              + df["B1"].map({"G": 1, "H": 2, "I": 3}))
    >>> # within-subjects design
    >>> r1 = report_factorial_anova(df=df, wid="id", dv=["DV1", "DV2"],
    ...                             within=["W1", "W2"], within_full=["W1", "W2"],
    ...                             file=os.path.join(folder, "anova_within"))
    >>> # between-subjects design
    >>> r2 = report_factorial_anova(df=df, wid="id", dv=["DV1", "DV2"],
    ...                             between=["B1", "B2"],
    ...                             file=os.path.join(folder, "anova_between"))
    >>> # mixed design
    >>> r3 = report_factorial_anova(df=df, wid="id", dv=["DV1", "DV2"],
    ...                             within=["W1", "W2"], within_full=["W1", "W2"],
    ...                             between=["B1", "B2"],
    ...                             file=os.path.join(folder, "anova_mixed"),
    ...                             post_hoc_test=False)
    >>> # within-subjects design with within-subjects covariates
    >>> r4 = report_factorial_anova(df=df, wid="id", dv=["DV1", "DV2"],
    ...                             within=["W1", "W2"], within_full=["W1", "W2"],
    ...                             within_covariates=["DV3", "DV4"],
    ...                             file=os.path.join(folder, "anova_within_cov"))
    >>> # the difference between the levels E and D of W2, and how it changes across W1
    >>> r5 = report_factorial_anova(df=df[df["W2"].isin(["D", "E"])], wid="id", dv="DV1",
    ...                             within="W1", diff="W2")
    >>> shutil.rmtree(folder)  # R removes its temporary folder when the session ends
    """
    # the arguments as given, for the call sheet (R's match.call())
    call_arguments = r_matched_call()
    # a single name may be given as a string, as in R (list("W1") would split it into letters)
    within, within_full, between = ([v] if isinstance(v, str) else list(v or []) for v in (within, within_full, between))
    observed = [observed] if isinstance(observed, str) else observed  # one name, not its letters
    within_covariates, between_covariates = ([v] if isinstance(v, str) else list(v or [])
                                             for v in (within_covariates, between_covariates))
    # one name, a list of one name (as in R) or none; more than one stops in ez
    diffs = [] if diff is None else [diff] if isinstance(diff, str) else list(diff)
    diff_name = diffs[0] if len(diffs) == 1 else None
    type_given = type  # rwf's title shows type as given
    # rwf pastes type into the ezANOVA call it parses: "2" (or "2L", "0x2") is 2, "TRUE" (or "T")
    # TRUE, "Inf" Inf, "NA" NA, "NULL" NULL, "III" a missing object, which stops R where ez first
    # uses type
    type, missing_object = _ez_type(type)
    literal_warning = _r_literal_warning(type_given)
    if observed is not None and white_adjust:
        observed = None
    dvs = [dv] if isinstance(dv, str) else list(dv)
    # numeric covariates stay numbers, so that ez fits them as straight lines; the other columns of the
    # design become factors, and the data are averaged per participant and cell
    covariates = list(dict.fromkeys(within_covariates + between_covariates))
    numeric_covariates = [c for c in covariates if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
                          and not pd.api.types.is_bool_dtype(df[c])]
    design_columns = list(dict.fromkeys([wid] + within + within_full + between + diffs
                                        + [c for c in covariates if c not in numeric_covariates]))
    if any(column not in df.columns for column in design_columns):
        raise ValueError("undefined columns selected")
    data = df.copy()
    # R's as.factor() sorts numbers as numbers (1, 2, 10) and keeps the order of categories
    order = {column: [r_label(v) for v in r_levels(df[column])] for column in design_columns}
    # ez refactors the factors of the design, not a covariate: a categorical covariate keeps the
    # categories that are not in the data as levels (R's factor), which each of ez's fits then drops
    for column in covariates:
        if column not in within + between and isinstance(df[column].dtype, pd.CategoricalDtype):
            order[column] = [r_label(v) for v in df[column].cat.categories]
    for column in design_columns:
        # plain labels: a Categorical would make pandas 2's groupby add the unobserved combinations
        data[column] = data[column].astype(object).map(lambda v: r_label(v) if pd.notna(v) else v)
    numeric = [c for c in data.columns if c not in design_columns and pd.api.types.is_numeric_dtype(data[c])
               and not pd.api.types.is_bool_dtype(data[c])]
    # ez groups with plyr, which keeps a missing value as a group of its own
    testdata = data.groupby(design_columns, sort=True, dropna=False)[numeric].mean().reset_index()
    _check_ez_design(within, between)
    factor_columns = [c for c in testdata.columns if c in set(within + within_full + between)]
    # the rows of the descriptives follow the levels in R's order
    present = {c: set(testdata[c]) for c in factor_columns}
    in_order = testdata.astype({c: pd.CategoricalDtype([v for v in order[c] if v in present[c]])
                                for c in factor_columns})
    descriptives = compute_aggregate(df=in_order, iv=factor_columns, file=None)
    # ez refactors a factor whose number of values, a missing value counted as one, is not its
    # number of levels: a pandas categorical with levels that are not in the data, or a column
    # with missing values (R's as.factor() makes no level of NA)
    refactored = [c for c in dict.fromkeys([wid] + within + between)
                  if df[c].nunique() + df[c].isna().any()
                  != (len(df[c].cat.categories) if isinstance(df[c].dtype, pd.CategoricalDtype)
                      else df[c].nunique())]
    # a participant in more than one cell of the between factors: ez gives them a label for each
    # cell, the id and the levels as paste() writes them ("1 G", "1 NA")
    ids = testdata[[wid] + between]
    relabeled = bool(between) and ids.drop_duplicates()[wid].duplicated().any()
    if relabeled:
        testdata = testdata.assign(**{wid: ids.fillna("NA").astype(str).agg(" ".join, axis=1)})
        # the new labels are a factor, so ez fits a within-subjects covariate in R's order of them
        # ("1 g" before "1 H"), not in the order of the old ids
        order[wid] = r_levels(testdata[wid])
    balanced = _ez_balanced(testdata, wid, between)
    # the cells of ez's ANOVA: a factor covariate can split them, and ez then averages its levels
    cells = list(dict.fromkeys([wid] + between + within + diffs))

    omnibus, effect_sizes, post_hoc, objects = [], [], [], {}
    for dependent in dvs:
        # rwf parses its ez call once for each dependent variable (R's parser warns on a type such
        # as "3.0L"), then ez gives its warnings and makes its checks, in ez's order
        if literal_warning is not None:
            warnings.warn(literal_warning)
        if wid in refactored:
            warnings.warn(_EZ_REMOVED_SS.format(wid))
        for column in within + between:
            if column in refactored:
                warnings.warn(_EZ_REMOVED_LEVELS.format(column))
            if testdata[column].nunique() == 1:
                raise ValueError(f'"{column}" has only one level."')
        if relabeled:
            warnings.warn(_EZ_NONUNIQUE_WID)
        if not balanced:
            warnings.warn(_EZ_UNBALANCED)
        _check_ez_diff(testdata, wid, within, diffs)
        if within_covariates or between_covariates:
            warnings.warn(_EZ_ANCOVA)
        adjusted = (_adjust_for_covariates(testdata, dependent, wid, within, within_full, between, diffs,
                                           within_covariates, between_covariates,
                                           numeric_covariates, order=order)
                    if within_covariates or between_covariates else testdata)
        # ez collapses over within_full (and diff) first, then over within; its means keep NA (R's
        # mean() without na.rm), so a within_full cell with no value makes the cell NA
        if within_full:
            warnings.warn(_EZ_WITHIN_FULL)
            full_cells = list(dict.fromkeys([wid] + between + within + within_full + diffs))
            adjusted = _r_cell_means(adjusted, full_cells, dependent)
        elif testdata.groupby(cells, dropna=False).size().max() > 1:
            warnings.warn(_EZ_CELL_MEANS)
        long = _r_cell_means(adjusted, cells, dependent)
        if long[dependent].isna().any():
            raise ValueError("One or more cells returned NA when aggregated to a mean. "
                             "Check your data.")
        # every participant in every within cell (diff: _difference_scores), every cell of the
        # between factors (R's table() leaves out a missing value)
        n_cells = int(np.prod([long[f].nunique() for f in within]))
        complete = len(long.dropna(subset=within)) == long[wid].nunique() * n_cells
        crossed = not between or (len(long[between].dropna().drop_duplicates())
                                  == int(np.prod([long[f].nunique() for f in between])))
        if (not diff_name and not complete) or not crossed:
            raise ValueError("One or more cells is missing data. "
                             "Try using ezDesign() to check your data.")
        if diff_name:
            long = _difference_scores(long, dependent, wid, within, between, diff_name,
                                      reverse_diff, order=order)
        # a participant with a missing between value passed ez's checks; the models leave them out
        # (lm's na.omit), and aov() with an Error() stratum then stops (ezANOVA_aov, below)
        missing_between = bool(between) and bool(long[between].isna().any(axis=None))
        if missing_between:
            long = long.dropna(subset=between).reset_index(drop=True)
        design = _Design(long, dependent, wid, within, between, order=order)
        if missing_object is not None:
            raise ValueError(f"object '{missing_object}' not found")
        if type is None or np.isnan(type):
            # R's NULL or NA: ez's first if () on type stops, but a balanced between-only design
            # reaches car's match.arg(type) first
            if between and not within and balanced:
                _check_car_residuals(design)
                raise ValueError("'arg' must be of length 1" if type is None else _CAR_TYPE_CHOICES)
            raise ValueError("argument is of length zero" if type is None
                             else "missing value where TRUE/FALSE needed")
        if type == 1 and not balanced and (len(between) > 1 or within):
            warnings.warn(_EZ_TYPE1_UNBALANCED)
        if type == 1 and not within and diff_name:
            # a diff on a within covariate leaves only rounding noise: ez has reached car's residual check
            # (balanced: before its match.arg) or, unbalanced, aov's strata table, which then fails in R's
            # own indexing
            residual = design.y[:, 0] - design.x @ (np.linalg.pinv(design.x) @ design.y[:, 0])
            if residual @ residual < np.sqrt(np.finfo(float).eps):
                raise ValueError("residual sum of squares is 0 (within rounding error)" if balanced
                                 else "incorrect number of dimensions")
        if type == 1 and not within and balanced:
            # R: car::Anova has no type 1, and ez's match.arg(type) stops, after car's checks of
            # the residuals
            _check_car_residuals(design)
            raise ValueError(_CAR_TYPE_CHOICES)
        if type != 1 and between and type not in (2, 3):
            # car::Anova's match.arg(type); on a design with within factors ez's try() catches it
            if not within:
                _check_car_residuals(design)
                raise ValueError(_CAR_TYPE_CHOICES)
            raise ValueError(_EZ_ANOVA_FAILED)
        if missing_between and within:
            raise ValueError("'qr' and 'y' must have the same number of rows")
        if type == 1:
            sphericity = pd.DataFrame()
        else:
            # ez tests a within-only design with car's type 3 whatever type says (but 1)
            anova, sphericity = _mlm_univariate_tests(design, white_adjust, type if between else 3)
        if type == 1:
            strata_type1 = _Strata(long.copy(), dependent, wid, within, between, design.levels)
            anova = _aov_anova_table(_aov_table(strata_type1)[0])
        tables = {"ANOVA": anova}
        if not white_adjust:
            unique_ssd = anova["SSd"].drop_duplicates().sum()
            if observed:
                obs = anova["Effect"].map(lambda e: any(o in e for o in observed))
                obs_ssn1, obs_ssn2 = (anova["SSn"] * obs).sum(), anova["SSn"] * obs
            else:
                obs_ssn1, obs_ssn2 = 0.0, 0.0
            anova["ges"] = anova["SSn"] / (anova["SSn"] + unique_ssd + obs_ssn1 - obs_ssn2)
        if not detailed:
            # ez keeps only these columns and drops the (Intercept) row
            kept = ("Effect", "DFn", "DFd", "F", "p", "p<.05", "ges")
            keep = [c for c in anova.columns if c in kept]
            intercept = anova["Effect"].str.contains("Intercept")
            anova = anova.loc[~intercept, keep].reset_index(drop=True)
            tables["ANOVA"] = anova
        if type == 1:
            merged = anova
        elif not within:
            levene = _levene_between(design)
            levene.columns = [f"{c}[L]" for c in levene.columns]
            tables["Levene's Test for Homogeneity of Variance"] = levene
            merged = pd.concat([anova, pd.concat([levene] * len(anova), ignore_index=True)], axis=1)
        elif len(sphericity):
            mauchly = sphericity[["Effect", "W", "p_W"]].rename(columns={"W": "W[M]", "p_W": "p[M]"})
            corrections = sphericity[["Effect", "GGe", "p[GG]", "HFe", "p[HF]"]]
            tables["Mauchly's Test for Sphericity"] = mauchly
            tables["Sphericity Corrections"] = corrections
            matched = anova[anova["Effect"].isin(mauchly["Effect"])]
            unmatched = anova[~anova["Effect"].isin(mauchly["Effect"])]
            merged = pd.concat([matched.merge(mauchly, on="Effect").merge(corrections, on="Effect"), unmatched],
                               ignore_index=True)
        else:
            merged = anova
        omnibus.append(pd.concat([pd.DataFrame({"dv": [dependent] * len(merged)}), merged.reset_index(drop=True)],
                                 axis=1))

        long_obs = long.copy()
        strata = _Strata(long_obs, dependent, wid, within, between, design.levels)
        aov, residual_ms = _aov_table(strata)
        if not within:
            aov = aov.drop(columns="group")
        stats_table = _anova_stats(aov)
        effect_sizes.append(pd.concat([pd.DataFrame({"dv": [dependent] * len(stats_table)}), stats_table], axis=1))
        tables["aov"] = aov
        tables["effect_size"] = effect_sizes[-1]

        # the factors of the aov model: ez averages over the factors that are only in within_full and
        # collapses the diff factor
        factors = list(dict.fromkeys(within + between))
        for size in range(1, len(factors) + 1):
            for subset in combinations(factors, size):
                pairs = _pairwise_means(strata, residual_ms, list(subset), factors)
                post_hoc.append(pd.concat([pd.DataFrame({"dv": [dependent] * len(pairs)}), pairs], axis=1))
        objects[dependent] = tables

    omnibus = pd.concat(omnibus, ignore_index=True)
    omnibus_effect_size = pd.concat(effect_sizes, ignore_index=True)
    post_hoc = pd.concat(post_hoc, ignore_index=True) if post_hoc else pd.DataFrame()
    result = {"omnibus": omnibus, "omnibus_effect_size": omnibus_effect_size, "post_hoc": post_hoc, "object": objects}

    if file is not None:
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            # rwf's paste("Sum of Squares type:", type)
            title = f"Sum of Squares type: {r_label(type_given)}"
            if "p[GG]" in omnibus.columns:
                excel_critical_value(omnibus, writer, sheet="ANOVA within", comment=_FACTORIAL_COMMENT, title=title,
                                     critical={"p": "<0.05", "p[M]": "<0.05", "p[GG]": "<0.05", "p[HF]": "<0.05"})
            if "p[L]" in omnibus.columns:
                excel_critical_value(omnibus, writer, sheet="ANOVA between", comment=_FACTORIAL_COMMENT, title=title,
                                     critical={"p": "<0.05", "p[L]": "<0.05"})
            if "p[GG]" not in omnibus.columns and "p[L]" not in omnibus.columns:
                excel_critical_value(omnibus, writer, sheet="ANOVA", comment=_FACTORIAL_COMMENT, title=title,
                                     critical={"p": "<0.05"})
            excel_critical_value(omnibus_effect_size, writer, sheet="effect size", comment=_FACTORIAL_COMMENT,
                                 critical={"p.value": "<0.05"})
            if len(post_hoc) and post_hoc_test:
                excel_critical_value(post_hoc, writer, sheet="post hoc", critical={"p.value": "<0.05"})
            excel_critical_value(descriptives, writer, sheet="descriptives")
            # rwf's call_string: R's deparse(match.call()), quotes and spaces removed: the arguments
            # as given, defaults that were given included
            call = r_call_text("report_factorial_anova",
                               [("white.adjust" if name == "white_adjust" else name, value)
                                for name, value in (call_arguments or {}).items()],
                               inspect.currentframe().f_back, as_given=True)
            excel_critical_value(pd.DataFrame({"call": [call]}), writer, sheet="call")
    return result
##########################################################################################
# MANOVA RESULT
##########################################################################################
def _manova_term_name(name):
    """R's term label for a patsy term name: Intercept -> (Intercept), C(N, Sum):P -> N:P."""
    if name == "Intercept":
        return "(Intercept)"
    parts = []
    for part in name.split(":"):
        match = re.match(r"^C\(\s*([^,\)]+)", part)
        parts.append(match.group(1).strip() if match else part)
    return ":".join(parts)


def _multivariate_test(test, eigenvalues, p, q, df_res):
    """Statistic and approximate F of stats:::summary.manova for one term."""
    eig = np.asarray(eigenvalues)
    if test == "Pillai":
        statistic = np.sum(eig / (1 + eig))
        s, n, m = min(p, q), 0.5 * (df_res - p - 1), 0.5 * (abs(p - q) - 1)
        tmp1, tmp2 = 2 * m + s + 1, 2 * n + s + 1
        return statistic, (tmp2 / tmp1 * statistic) / (s - statistic), s * tmp1, s * tmp2
    if test == "Wilks":
        statistic = np.prod(1 / (1 + eig))
        tmp1 = df_res - 0.5 * (p - q + 1)
        tmp2 = (p * q - 2) / 4
        tmp3 = p ** 2 + q ** 2 - 5
        tmp3 = np.sqrt(((p * q) ** 2 - 4) / tmp3) if tmp3 > 0 else 1
        return (statistic, ((statistic ** (-1 / tmp3) - 1) * (tmp1 * tmp3 - 2 * tmp2)) / p / q,
                p * q, tmp1 * tmp3 - 2 * tmp2)
    if test == "Hotelling-Lawley":
        statistic = np.sum(eig)
        m, n, s = 0.5 * (abs(p - q) - 1), 0.5 * (df_res - p - 1), min(p, q)
        tmp1, tmp2 = 2 * m + s + 1, 2 * (s * n + 1)
        return statistic, (tmp2 * statistic) / s / s / tmp1, s * tmp1, tmp2
    statistic = np.max(eig)
    tmp1 = max(p, q)
    tmp2 = df_res - tmp1 + q
    return statistic, tmp2 * statistic / tmp1, tmp1, tmp2


def _manova_eigenvalues(hypothesis, error):
    """Eigenvalues of E^-1 H (real, non-negative)."""
    values = np.linalg.eigvals(np.linalg.solve(error, hypothesis)).real
    return np.sort(np.clip(values, 0, None))[::-1]


def _r_manova_call(model):
    """
    R's deparse of the manova() call the statsmodels model stands for: the
    outcomes a + b become cbind(a, b), C(x, Sum) and Q("x") become x, and data
    is the name the data frame has in the caller ("data" when it is not found).
    """
    formula = getattr(model, "formula", "") or ""
    outcomes = ", ".join(_r_model_label(term.name()) for term in ModelDesc.from_formula(formula).lhs_termlist)
    rhs = _r_formula_call(f"~{formula.partition('~')[2]}", cutoff=None).partition("~ ")[2]
    frame, name = getattr(getattr(model, "data", None), "frame", None), "data"
    caller = inspect.currentframe().f_back.f_back  # past report_manova
    try:
        while caller is not None and frame is not None:
            found = [k for k, v in {**caller.f_globals, **caller.f_locals}.items() if v is frame and not k.startswith("_")]
            if found:
                name = found[0]
                break
            caller = caller.f_back
    finally:
        del caller
    return f"manova(cbind({outcomes}) ~ {rhs}, data = {name})"


def report_manova(model, file=None):
    """
    MANOVA report (port of rwf::report_manova): Pillai's trace, Wilks' lambda,
    the Hotelling-Lawley trace and Roy's largest root with approximate F tests
    for every term, sequentially (Type I: each term adjusted only for the
    terms before it) as summary(manova) gives them (intercept
    included), and the Type III MANOVA table (Pillai) of car::Anova. Both are
    printed and can be written to an Excel workbook.

    Type III tests need sum-to-zero contrasts, so fit the model with them,
    e.g. MANOVA.from_formula("y1 + y2 ~ C(a, Sum) * C(b, Sum)", data).

    Parameters:
    model (statsmodels.multivariate.manova.MANOVA): A model made with
        MANOVA.from_formula (R: a manova fit).
    file (str, optional): Excel filename without extension (sheets
        "critical" and "call").

    Returns:
    dict: multivariate (Group, Df, Statistic, approx F, num Df, den Df,
    Pr(>F), type), type_three (Df, test stat, approx F, num Df, den Df,
    Pr(>F), one row per term) and call, as in rwf.

    Examples:
    >>> from statsmodels.multivariate.manova import MANOVA
    >>> model = MANOVA.from_formula("bp_before + bp_after ~ C(sex, Sum) * C(agegrp, Sum)", data=df_blood_pressure)
    >>> report_manova(model)
    """
    x = np.asarray(model.exog, dtype=float)
    y = np.asarray(model.endog, dtype=float)
    slices = _design_info(model).term_name_slices
    n, p = y.shape
    rank = np.linalg.matrix_rank(x)
    df_res = n - rank
    xtx_inv = np.linalg.pinv(x.T @ x)
    coef = xtx_inv @ x.T @ y
    residuals = y - x @ coef
    error = residuals.T @ residuals
    residual_rank = np.linalg.matrix_rank(residuals)
    if residual_rank < p:  # summary.manova stops, e.g. when an outcome is the sum of others
        raise ValueError(f"residuals have rank {residual_rank} < {p}")

    # sequential (Type I) hypothesis matrices, in the order of the formula as in R
    order = [t for t in _formula_term_order(model.formula) if t in slices]
    sums = _sequential_sums_of_squares(x, y, slices, order)
    sequential = [(_manova_term_name(name), q, hypothesis)
                  for name, (q, hypothesis) in sums.items()]

    blocks = []
    for test in ["Pillai", "Wilks", "Hotelling-Lawley", "Roy"]:
        rows = []
        for term, q, hypothesis in sequential:
            statistic, f_value, df1, df2 = _multivariate_test(test, _manova_eigenvalues(hypothesis, error),
                                                              p, q, df_res)
            rows.append({"Group": term, "Df": q, "Statistic": statistic, "approx F": f_value, "num Df": df1,
                         "den Df": df2, "Pr(>F)": stats.f.sf(f_value, df1, df2)})
        rows.append({"Group": "Residuals", "Df": df_res, "Statistic": np.nan, "approx F": np.nan,
                     "num Df": np.nan, "den Df": np.nan, "Pr(>F)": np.nan})
        block = pd.DataFrame(rows)
        block["type"] = test
        blocks.append(block)
    pwhr = pd.concat(blocks, ignore_index=True)

    three = []
    for name in order:
        columns = list(range(slices[name].start, slices[name].stop))
        estimate = coef[columns]
        hypothesis = estimate.T @ np.linalg.solve(xtx_inv[np.ix_(columns, columns)], estimate)
        statistic, f_value, df1, df2 = _multivariate_test("Pillai", _manova_eigenvalues(hypothesis, error),
                                                          p, len(columns), df_res)
        three.append({"term": _manova_term_name(name), "Df": len(columns), "test stat": statistic,
                      "approx F": f_value, "num Df": df1, "den Df": df2, "Pr(>F)": stats.f.sf(f_value, df1, df2)})
    type_three = pd.DataFrame(three).set_index("term")
    type_three.index.name = None

    output_separator("Pillai, Wilks, Hotelling-Lawley and Roy statistics, sequential (Type I)", output=pwhr)
    output_separator("type Three", output=type_three)
    # rwf's data.frame(toString(deparse(model$call))): its column is named after that expression
    call = pd.DataFrame({"toString.deparse.model.call..": [_r_manova_call(model)]})
    if file is not None:
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            comment_manova = {
                "Group": "Model term: (Intercept), each term in the order of the formula, and Residuals",
                "Df": "Degrees of freedom of the term",
                "Statistic": "Value of the test named in type: Pillai's trace, Wilks' lambda, the Hotelling-Lawley trace or Roy's largest root",
                "approx F": "Approximate F statistic of the test",
                "num Df": "Numerator degrees of freedom of the approximate F",
                "den Df": "Denominator degrees of freedom of the approximate F",
                "Pr(>F)": "p value of the approximate F test; for Roy's largest root it is a lower bound",
                "type": "Multivariate test",
            }
            excel_critical_value(pwhr, writer, sheet="critical", critical={"Pr(>F)": "<0.05"}, comment=comment_manova,
                                 title="Sequential (Type I) tests: each term is adjusted only for the terms before it "
                                       "in the formula, so with unbalanced data they depend on the order of the terms. "
                                       "The Type III table is in the result, not in this workbook")
            excel_critical_value(call, writer, sheet="call")
    return {"multivariate": pwhr, "type_three": type_three, "call": call}
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    from pwf.datasets import load_dataset
    import os

    df_blood_pressure = load_dataset("blood_pressure")
    df_co2 = load_dataset("co2")

    print("=" * 80, "\ncompute_kruskal_wallis_test\n", "=" * 80, sep="")
    print(compute_kruskal_wallis_test(formula="bp_before~agegrp", df=df_blood_pressure))

    print("\n" + "=" * 80, "\ncompute_one_way_test\n", "=" * 80, sep="")
    print(compute_one_way_test(formula="bp_before ~ agegrp", df=df_blood_pressure, var_equal=True))
    print(compute_one_way_test(formula="bp_before ~ agegrp", df=df_blood_pressure, var_equal=False))

    print("\n" + "=" * 80, "\ncompute_games_howell\n", "=" * 80, sep="")
    result = compute_games_howell(y=df_blood_pressure["bp_before"], x=df_blood_pressure["agegrp"])
    print(result["descriptives"])
    print(result["posthoc"])

    print("\n" + "=" * 80, "\ncompute_aov_es\n", "=" * 80, sep="")
    one_way_between = smf.ols('uptake~Treatment', data=df_co2).fit()
    factorial_between = smf.ols('uptake~Treatment*Type', data=df_co2).fit()
    for ss in ["I", "II", "III"]:
        print(f"one_way_between, ss={ss}:")
        print(compute_aov_es(model=one_way_between, ss=ss))
    for ss in ["I", "II", "III"]:
        print(f"factorial_between, ss={ss}:")
        print(compute_aov_es(model=factorial_between, ss=ss))
