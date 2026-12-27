# -*- coding: utf-8 -*-
"""
Python port of R rwf::GLM_LOGISTIC_REGRESSION.R.

report_logistic matches rwf (tests/test_glm_logistic_regression.py, on
binomial, poisson, gaussian, quasibinomial, quasipoisson and quasi
models; the quasi ones are fits with scale="X2"): the statsmodels formula GLM is
refitted as R's glm.fit (R's starting values, IRLS convergence rule, term
order and coefficient names), because R keeps the working weights, QR,
effects and therefore hat values, dfbeta, dffits and studentized
residuals from the last IRLS iteration, not from the converged fit.
car::vif, psych-style descriptives of the scores, rwf's confusion
results and R's deparsed call are reproduced too.

Differences from rwf: report_logistic also returns the confusion results
(cmatrix, confusion_performance); plot_logistic_model fits its curves with statsmodels. The
diagnostic plot is ggfortify's autoplot of the glm (4 panels, ported in
glm_anova_plot._autoplot_lm) from the values R's glm keeps.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import contextlib
import inspect
import io
import os
import re

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.stats
import statsmodels.api as sm
from patsy import ModelDesc
from plotnine import ggplot, aes, geom_smooth, geom_count, labs, scale_size_continuous

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import gg_linewidth, gg_point_size, theme_bw
except ImportError:
    from _rcompat import gg_linewidth, gg_point_size, theme_bw

try:
    from .explore_descriptives import compute_descriptives
    from .functions_strings import output_separator
    from .functions_environment import write_txt
    from .functions_plot import report_pdf
    from .functions_train_test import confusion_matrix_percent, plot_separability, result_confusion_performance
    from ._rcompat import r_deparse_call as _r_deparse_call
    from .glm_linear_regression import (_data_frame_names, _data_name, _deparse_formula,
                                        _design_info, _dqrdc2, _dqrsl, _r_column_name,
                                        _r_spelling, _r_terms, _sum_in_order)
    from .glm_anova_plot import _autoplot_lm, model_factors, r_row_names
except ImportError:
    from explore_descriptives import compute_descriptives
    from functions_strings import output_separator
    from functions_environment import write_txt
    from functions_plot import report_pdf
    from functions_train_test import confusion_matrix_percent, plot_separability, result_confusion_performance
    from _rcompat import r_deparse_call as _r_deparse_call
    from glm_linear_regression import (_data_frame_names, _data_name, _deparse_formula,
                                       _design_info, _dqrdc2, _dqrsl, _r_column_name,
                                       _r_spelling, _r_terms, _sum_in_order)
    from glm_anova_plot import _autoplot_lm, model_factors, r_row_names
##########################################################################################
# LOGISTIC FUNCTION
##########################################################################################
def compute_y_logistic(intercept, coefficient, x):
    """
    Logistic function value(s) for a given intercept/coefficient/x.

    Parameters:
    intercept (float): Intercept term.
    coefficient (float): Slope/coefficient term.
    x (float or array-like): Predictor value(s).

    Returns:
    float or numpy.ndarray

    Examples:
    >>> compute_y_logistic(0, 1, range(-10, 11))
    >>> compute_y_logistic(0, 1, 1)
    """
    x = np.asarray(x, dtype=float) if not np.isscalar(x) else x
    y = 1 / (1 + np.exp(-(intercept + coefficient * x)))
    return y
##########################################################################################
# PLOT MODEL
##########################################################################################
def plot_logistic_model(df, outcome="outcome", title="", base_size=10):
    """
    Scatter (geom_count) + fitted binomial-GLM smooth curve for every
    predictor column in `df` against a shared binary outcome.

    Parameters:
    df (pandas.DataFrame): Must include `outcome` plus one or more
        predictor columns.
    outcome (str, optional): Name of the binary outcome column. Defaults to "outcome".
    title (str, optional): Appended to the title ("Logistic function <title>"). Defaults to "".
    base_size (int, optional): Base font size. Defaults to 10.

    Returns:
    plotnine.ggplot

    Examples:
    >>> import pandas as pd, numpy as np
    >>> np.random.seed(0)
    >>> df = pd.DataFrame({
    ...     "outcome": [1]*10 + [0]*10,
    ...     "pd1": [1]*11 + [0]*9,
    ...     "pd2": [1]*9 + [0]*11,
    ...     "pc1": np.concatenate([np.random.normal(5, 1, 10), np.random.normal(10, 1, 10)]),
    ...     "pc2": np.concatenate([np.random.normal(5, 1, 10), np.random.normal(20, 1, 10)]),
    ... })
    >>> plot_logistic_model(df=df, base_size=15)
    """
    temp = df.melt(id_vars=outcome, var_name="Predictor", value_name="Value")
    # reshape2::melt's variable is a factor in column order, not sorted as text
    temp["Predictor"] = pd.Categorical(temp["Predictor"], categories=[c for c in df.columns if c != outcome])
    return (ggplot(temp, aes(x="Value", y=outcome, color="Predictor"))
            + labs(x="Observed value", y="Outcome", title=f"Logistic function {title}",
                   caption=f"Observations:{len(df)}")
            # ggplot2 4: the smooth's width (2 * base_size / 22) and the stroke from the theme
            + geom_smooth(method="glm", method_args={"family": sm.families.Binomial()}, se=False,
                          alpha=0.1, size=gg_linewidth(base_size / 11))
            + geom_count(alpha=.5, stroke=base_size / 22)
            + scale_size_continuous(range=(gg_point_size(1, base_size / 22),
                                           gg_point_size(6, base_size / 22)))
            + theme_bw(base_size=base_size))
##########################################################################################
# COMPARE MODELS
##########################################################################################
def output_compare_model_logistic(model1, model2):
    """
    Likelihood-ratio-style comparison of two nested GLMs via their
    deviances (a manual analogue of R's anova(model1, model2, test="Chisq")).

    Parameters:
    model1, model2 (statsmodels GLMResultsWrapper): Two fitted GLMs
        (typically nested — model2 with more predictors than model1).

    Returns:
    pandas.DataFrame: One row with columns "X^2", "df", "p".

    Examples:
    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf
    >>> infert = load_dataset("infert")
    >>> modelcategoricalpredictor = smf.glm("case ~ education", data=infert, family=sm.families.Binomial()).fit()
    >>> modelcontinuouspredictor = smf.glm("case ~ age", data=infert, family=sm.families.Binomial()).fit()
    >>> modeltwopredictors = smf.glm("case ~ education * age", data=infert, family=sm.families.Binomial()).fit()
    >>> output_compare_model_logistic(model1=modelcategoricalpredictor, model2=modeltwopredictors)
    >>> output_compare_model_logistic(model1=modelcontinuouspredictor, model2=modeltwopredictors)
    """
    x2 = model1.deviance - model2.deviance
    x2df = int(round(model1.df_resid - model2.df_resid))  # R's df.residual is an integer
    if x2df == 0:  # R's pchisq(x, 0) is 1 for x > 0 and 0 otherwise; scipy's chi2.cdf is NaN
        x2p = 0.0 if x2 > 0 else 1.0
    else:
        x2p = 1 - scipy.stats.chi2.cdf(x2, x2df)
    return pd.DataFrame({"X^2": [x2], "df": [x2df], "p": [x2p]})
##########################################################################################
# R glm() VIEW OF A STATSMODELS FORMULA GLM (internal)
##########################################################################################
_EPS = np.finfo(float).eps


def _r_family(model):
    """
    R's name of a statsmodels GLM family and its deviance contributions,
    starting values and AIC. A Binomial or Poisson fit with an estimated
    scale (fit(scale="X2") or "dev") is R's quasibinomial or quasipoisson;
    fit(scale=1) is the binomial or poisson itself. A Gaussian fit with
    scale="X2" (or "dev") is R's quasi family (quasi(link = "identity",
    variance = "constant"), the same fit), whose AIC is NA; with the
    default scale it is R's gaussian.
    """
    family = model.model.family
    name = {"Binomial": "binomial", "Poisson": "poisson", "Gaussian": "gaussian", "Gamma": "Gamma",
            "InverseGaussian": "inverse.gaussian"}.get(type(family).__name__)
    if name is None:
        raise ValueError(f"family {type(family).__name__} is not supported")
    scale = getattr(model.model, "scaletype", None)  # fit(scale=): None, 1.0, "x2" or "dev"
    if name in ("binomial", "poisson") and isinstance(scale, float) and scale not in (0, 1):
        raise ValueError("a fixed scale other than 1 has no glm() counterpart")
    quasi = name in ("binomial", "poisson", "gaussian") and isinstance(scale, str)

    def ylogy(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, a * np.log(a / b), 0.0)

    def dev_resids(y, mu, w):
        if name == "binomial":
            return 2 * w * (ylogy(y, mu) + ylogy(1 - y, 1 - mu))
        if name == "poisson":
            return 2 * w * (ylogy(y, mu) - (y - mu))
        if name == "gaussian":
            return w * (y - mu) ** 2
        if name == "Gamma":
            return -2 * w * (np.log(np.where(y == 0, 1, y / mu)) - (y - mu) / mu)
        return w * (y - mu) ** 2 / (y * mu ** 2)

    def mustart(y, w):
        if name == "binomial":
            return (w * y + 0.5) / (w + 1)
        if name == "poisson":
            return y + 0.1
        return y.astype(float)

    def aic(y, mu, w, dev):
        n = len(y)
        if quasi:
            return np.nan
        if name == "binomial":  # binomial()$aic with 0/1 responses: m is the prior weight
            with np.errstate(divide="ignore", invalid="ignore"):
                logpmf = scipy.stats.binom.logpmf(np.round(w * y), np.round(w), mu)
            return -2 * np.sum(np.where(w > 0, logpmf, 0.0))
        if name == "poisson":
            return -2 * np.sum(scipy.stats.poisson.logpmf(y, mu) * w)
        if name == "gaussian":
            return n * (np.log(2 * np.pi * dev / n) + 1) + 2 - np.sum(np.log(w))
        if name == "Gamma":
            dispersion = dev / np.sum(w)
            return -2 * np.sum(scipy.stats.gamma.logpdf(y, 1 / dispersion, scale=mu * dispersion) * w) + 2
        dispersion = dev / np.sum(w)
        return np.sum(w) * (np.log(dispersion * 2 * np.pi) + 1) + 3 * np.sum(np.log(y) * w) + 2

    def validmu(mu):  # the family's validmu
        if name == "binomial":
            return bool(np.all(np.isfinite(mu)) and np.all((mu > 0) & (mu < 1)))
        if name in ("poisson", "Gamma"):
            return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))
        return True

    link_name = type(family.link).__name__

    def valideta(eta):  # make.link()'s valideta
        if link_name == "InversePower":
            return bool(np.all(np.isfinite(eta)) and np.all(eta != 0))
        if link_name in ("InverseSquared", "Sqrt"):
            return bool(np.all(np.isfinite(eta)) and np.all(eta > 0))
        return True

    # quasi(variance = "constant") has the deviance residuals and starting values (mustart = y)
    # of gaussian(), but not its checks of them (_r_start_error())
    r_name = ("quasi" if name == "gaussian" else "quasi" + name) if quasi else name
    return {"name": r_name, "family": family, "dev_resids": dev_resids,
            "mustart": mustart, "aic": aic, "validmu": validmu, "valideta": valideta,
            "estimates_dispersion": quasi or name not in ("binomial", "poisson")}


def _family_text(model, name):
    """
    The family as the call text of rwf's report_logistic writes it: the family name, with
    (link = "...") when the link is not the family's default, as glm(family = binomial(link =
    "probit")).
    """
    link = {"Logit": "logit", "Probit": "probit", "CLogLog": "cloglog", "Cauchy": "cauchit",
            "Log": "log", "Identity": "identity", "InversePower": "inverse", "Sqrt": "sqrt",
            "InverseSquared": "1/mu^2"}.get(type(model.model.family.link).__name__)
    default = {"binomial": "logit", "quasibinomial": "logit", "poisson": "log",
               "quasipoisson": "log", "quasi": "identity",
               "gaussian": "identity", "Gamma": "inverse", "inverse.gaussian": "1/mu^2"}.get(name)
    if link is None or link == default:
        return name
    return f'{name}(link = "{link}")'


def _weights_kind(glm_model):
    """"var" or "freq" for statsmodels' var_weights or freq_weights (R's weights), else None."""
    return ("var" if getattr(glm_model, "_has_var_weights", False)
            else "freq" if getattr(glm_model, "_has_freq_weights", False) else None)


def _weights_name(model):
    """
    The weights argument of R's glm call (model$call$weights) for statsmodels' var_weights or
    freq_weights: a column's name (a Series), else the name of the variable holding the array in
    report_logistic's callers, else "weights". None for a model without weights. With rows
    dropped for NA statsmodels keeps a copy of the model's rows, so the variable is found by its
    values on those rows.
    """
    glm_model = model.model
    kind = _weights_kind(glm_model)
    if kind is None:
        return None
    name = getattr(glm_model, f"_{kind}_weights_name", None)
    if name and name != f"{kind}_weights":
        return name
    weights = getattr(glm_model, f"{kind}_weights")
    n, dropped = len(glm_model.data.frame), getattr(glm_model.data, "missing_row_idx", None)
    keep = np.setdiff1d(np.arange(n), [] if dropped is None else dropped)
    caller = inspect.currentframe().f_back.f_back  # skip this helper and report_logistic
    try:
        while caller is not None:
            for name, value in {**caller.f_globals, **caller.f_locals}.items():
                if not name.startswith("_") and _same_weights(value, weights, keep, n):
                    return name
            caller = caller.f_back
    finally:
        del caller
    return "weights"


def _same_weights(value, weights, keep, n):
    """
    Whether a caller's variable is the model's weights: the same array, or, with rows dropped for
    NA, an array of the data's n rows whose values on the model's rows (keep) are the weights.
    """
    if value is weights:
        return True
    if len(keep) == n or not isinstance(value, (np.ndarray, pd.Series)) or len(value) != n:
        return False
    try:
        return np.array_equal(np.asarray(value, dtype=float)[keep], weights)
    except (TypeError, ValueError):
        return False


def _r_linkinv(link, eta):
    """
    R's linkinv (binomial()$linkinv, make.link) of a statsmodels link, with R's clamps at the
    extremes, which matter for separated data: logit exp(eta) within [DBL_EPSILON, 1 / DBL_EPSILON]
    beyond |eta| = 30, probit and cauchit eta within the quantiles of DBL_EPSILON, cloglog mu within
    [DBL_EPSILON, 1 - DBL_EPSILON], log mu at least DBL_EPSILON.
    """
    name = type(link).__name__
    if name == "Logit":
        x = np.where(eta < -30, _EPS, np.where(eta > 30, 1 / _EPS, np.exp(np.clip(eta, -30, 30))))
        return x / (1 + x)
    if name == "Probit":
        thresh = -scipy.stats.norm.ppf(_EPS)
        return scipy.stats.norm.cdf(np.clip(eta, -thresh, thresh))
    if name == "Cauchy":
        thresh = -scipy.stats.cauchy.ppf(_EPS)
        return scipy.stats.cauchy.cdf(np.clip(eta, -thresh, thresh))
    if name == "CLogLog":
        return np.clip(-np.expm1(-np.exp(eta)), _EPS, 1 - _EPS)
    if name == "Log":
        return np.maximum(np.exp(eta), _EPS)
    if name == "InversePower":  # R's division: numpy's power() can have another last bit
        with np.errstate(divide="ignore"):
            return 1 / eta
    return link.inverse(eta)


def _r_mu_eta(link, eta):
    """R's mu.eta of a statsmodels link, at least DBL_EPSILON for the links R clamps."""
    name = type(link).__name__
    if name == "Logit":
        e = np.exp(np.clip(eta, -30, 30))
        return np.where(np.abs(eta) > 30, _EPS, e / (1 + e) ** 2)
    if name == "Probit":
        return np.maximum(scipy.stats.norm.pdf(eta), _EPS)
    if name == "Cauchy":
        return np.maximum(scipy.stats.cauchy.pdf(eta), _EPS)
    if name == "CLogLog":
        eta = np.minimum(eta, 700)
        return np.maximum(np.exp(eta) * np.exp(-np.exp(eta)), _EPS)
    if name == "Log":
        return np.maximum(np.exp(eta), _EPS)
    if name == "InversePower":
        with np.errstate(divide="ignore"):
            return -1 / eta ** 2
    return link.inverse_deriv(eta)


def _r_start_error(name, link, y, prior=None):
    """
    R's glm() error for a response that the family's initialize or the starting values cannot use,
    or None. binomial() and quasibinomial() take y in [0, 1] (y of a prior weight of 0 counts as 0),
    poisson() and quasipoisson() no negative y, Gamma() and inverse.gaussian() only positive y.
    gaussian()'s initialize (a log link and a response of 0 or less, an inverse link and a response
    of 0) and quasi's valideta (an inverse link and a response of 0) stop with "cannot find valid
    starting values: please specify some"; with quasi's log link, a negative response makes
    d(mu)/d(eta) NaN and a response of 0 the working response infinite in the first iteration of
    glm.fit.

    Parameters:
    name (str): R's family name, such as "binomial", "quasipoisson" or "quasi".
    link (str or None): R's link name, such as "log" or "inverse".
    y (numpy.ndarray): The response.
    prior (numpy.ndarray, optional): The prior weights. Defaults to None (all 1).

    Returns:
    str or None: R's error message, None when R fits the model.

    Examples:
    >>> _r_start_error("quasi", "log", np.array([0.0, 1.0]))
    "NA/NaN/Inf in 'y'"
    >>> _r_start_error("quasipoisson", "log", np.array([-1.0, 1.0]))
    "negative values not allowed for the 'quasiPoisson' family"
    """
    if name in ("binomial", "quasibinomial"):
        y = y if prior is None else np.where(prior == 0, 0, y)
        return "y values must be 0 <= y <= 1" if np.any((y < 0) | (y > 1)) else None
    if name in ("poisson", "quasipoisson"):
        family = "Poisson" if name == "poisson" else "quasiPoisson"
        return f"negative values not allowed for the '{family}' family" if np.any(y < 0) else None
    if name == "Gamma":
        return "non-positive values not allowed for the 'Gamma' family" if np.any(y <= 0) else None
    if name == "inverse.gaussian":
        return ("positive values only are allowed for the 'inverse.gaussian' family"
                if np.any(y <= 0) else None)
    if name not in ("gaussian", "quasi"):
        return None
    if (link == "log" and name == "gaussian" and np.any(y <= 0)) or (
            link == "inverse" and np.any(y == 0)):
        return "cannot find valid starting values: please specify some"
    if link == "log" and np.any(y < 0):
        return "NAs in d(mu)/d(eta)"
    if link == "log" and np.any(y == 0):
        return "NA/NaN/Inf in 'y'"
    return None


def _r_pivot(x, tol):
    """
    The column order and rank of LINPACK's dqrdc2 (R's QR with limited pivoting): a column whose
    norm left after the columns before it is below tol times its own norm moves to the end. The
    norms left are taken from numpy's QR, so a column within rounding of the tolerance could be
    decided otherwise than by dqrdc2's downdated norms.

    Parameters:
    x (numpy.ndarray): The matrix (n x p).
    tol (float): dqrdc2's tolerance.

    Returns:
    tuple: the pivot (numpy array of column numbers) and the rank.

    Examples:
    >>> _r_pivot(np.array([[1.0, 2.0, 1.0], [1.0, 2.0, 2.0], [1.0, 2.0, 3.0]]), 1e-7)
    (array([0, 2, 1]), 2)
    """
    n, p = x.shape
    norms = np.sqrt(np.sum(x ** 2, axis=0))
    norms = np.where(norms == 0, 1.0, norms)
    order = list(range(p))
    k = p + 1  # dqrdc2's k: the columns from position k - 1 on were moved to the end
    for position in range(min(n, p)):
        while position + 1 < k:
            left = np.linalg.qr(x[:, order[:position + 1]], mode="r")[position, position]
            if abs(left) >= norms[order[position]] * tol:
                break
            order.append(order.pop(position))
            k -= 1
    return np.array(order), min(k - 1, n)


def _r_wls(x, y, tol):
    """
    R's Cdqrls in glm.fit: least squares by LINPACK's dqrdc2 (Householder QR, in which a column whose
    norm left after the columns before it is below tol times its own norm moves to the end) and
    dqrsl. The columns beyond the rank get the coefficient 0. Every sum runs in the order of R's
    reference BLAS, so a fit whose coefficients run away takes R's path on every processor.

    Parameters:
    x (numpy.ndarray): The weighted model matrix (n x p).
    y (numpy.ndarray): The weighted working response.
    tol (float): dqrdc2's tolerance, min(1e-7, epsilon / 1000) in glm.fit.

    Returns:
    tuple: the decomposition (_dqrdc2's columns and qraux), qty (R's effects), the coefficients (in
    the order of x's columns), the pivot (numpy array of column numbers) and the rank.

    Examples:
    >>> x = np.array([[1.0, 1.0, 2.0], [1.0, 2.0, 4.0], [1.0, 3.0, 6.0]])
    >>> qr, qty, coefficients, pivot, rank = _r_wls(x, np.array([1.0, 2.0, 2.0]), 1e-11)
    >>> coefficients.round(6).tolist(), rank
    ([0.666667, 0.5, 0.0], 2)
    """
    for name, values in (("x", x), ("y", y)):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"NA/NaN/Inf in '{name}'")
    columns, qraux, pivot, rank = _dqrdc2(x.T, tol)
    pivot = np.array(pivot)
    qty = _dqrsl(columns, qraux, rank, y, transpose=True)
    kept = qty[:rank].copy()
    for j in reversed(range(rank)):  # dqrsl's back substitution
        kept[j] = kept[j] / columns[j][j]
        kept[:j] = kept[:j] - kept[j] * columns[j][:j]
    coefficients = np.zeros(x.shape[1])
    coefficients[pivot[:rank]] = kept
    return (columns, qraux), qty, coefficients, pivot, rank


def _r_eta(x, coefficients):
    """x %*% coefficients as R's reference BLAS (dgemv) adds it: column by column, in double."""
    return _sum_in_order((x * coefficients).T)


def _r_halve_step(X, y, prior, link, family, start, coefold, maxit, valid, loop):
    """
    glm.fit's step halving: the coefficients move halfway back to the last iteration's until
    valid(eta, mu, deviance) holds (a finite deviance in inner loop 1, valid eta and mu in inner
    loop 2), at most maxit times.

    Parameters:
    X, y, prior (numpy.ndarray): The model matrix, the response and the prior weights.
    link: The statsmodels link.
    family (dict): _r_family()'s description.
    start, coefold (numpy.ndarray): This iteration's coefficients and the last iteration's (None
        in the first iteration, where R stops).
    maxit (int): glm.control's maxit.
    valid (callable): The condition.
    loop (int): R's number of the inner loop, for its error.

    Returns:
    tuple: the coefficients, eta, mu and the deviance.

    Examples:
    >>> import statsmodels.api as sm
    >>> family = {"dev_resids": lambda y, mu, w: w * (y - mu) ** 2}
    >>> X, y = np.ones((2, 1)), np.array([1.0, 2.0])
    >>> _r_halve_step(X, y, np.ones(2), sm.families.links.Identity(), family, np.array([8.0]),
    ...               np.array([0.0]), 25, lambda eta, mu, dev: dev < 5, 1)[0]
    array([2.])
    """
    if coefold is None:
        raise ValueError("no valid set of coefficients has been found: please supply starting values")
    eta = _r_eta(X, start)
    mu = _r_linkinv(link, eta)
    dev = np.sum(family["dev_resids"](y, mu, prior))
    halvings = 1
    while not valid(eta, mu, dev):
        if halvings > maxit:
            raise ValueError(f"inner loop {loop}; cannot correct step size")
        halvings += 1
        start = (start + coefold) / 2
        eta = _r_eta(X, start)
        mu = _r_linkinv(link, eta)
        dev = np.sum(family["dev_resids"](y, mu, prior))
    return start, eta, mu, dev


def _r_glm(model, epsilon=1e-8, maxit=25):
    """
    The statsmodels formula GLM refitted as R's glm.fit: model-matrix
    columns in R's term order with R's names, R's starting values and IRLS
    with its convergence rule, keeping (as R) the working weights, QR and
    effects of the last iteration's weighted least squares, then the
    lm.influence quantities R's rstandard, rstudent, dfbeta, dffits,
    hatvalues and cooks.distance use (R 4.6's: Pearson residuals, and the
    dispersion of 1 of binomial and poisson in place of the leave-one-out
    sigma).
    """
    design_info = _design_info(model)
    terms = _r_terms(model.model.formula)
    columns, assign, labels = [], [], []
    for k, term in enumerate(terms):
        piece = design_info.term_slices[term]
        columns.extend(range(piece.start, piece.stop))
        assign.extend([k] * (piece.stop - piece.start))
        labels.append(term.name())
    X = np.asarray(model.model.exog, dtype=float)[:, columns]
    names = [_r_column_name(design_info.column_names[c]) for c in columns]
    y = np.asarray(model.model.endog, dtype=float)
    n, p = X.shape
    prior = np.asarray(model.model.var_weights * model.model.freq_weights, dtype=float)
    family = _r_family(model)
    link = family["family"].link
    has_intercept = bool(terms) and len(terms[0].factors) == 0

    r_link = {"Log": "log", "InversePower": "inverse"}.get(type(link).__name__)
    message = _r_start_error(family["name"], r_link, y, prior)
    if message:  # R's glm() stops before it has a model to report
        raise ValueError(message)
    # glm.fit's IRLS; R's errors are raised (glm() stops), its warnings are left to the fit of the
    # model (statsmodels here, glm() in R): "no observations informative", "non-finite
    # coefficients", "step size truncated" and the warnings after the loop
    tol = min(1e-07, epsilon / 1000)
    mu = family["mustart"](y, prior)
    eta = 1 / mu if r_link == "inverse" else link(mu)  # as _r_linkinv
    mu = _r_linkinv(link, eta)
    if not (family["validmu"](mu) and family["valideta"](eta)):
        raise ValueError("cannot find valid starting values: please specify some")
    devold = np.sum(family["dev_resids"](y, mu, prior))
    coef = coefold = None
    converged = boundary = False
    for iteration in range(1, maxit + 1):
        good = prior > 0
        variance = family["family"].variance(mu)[good]
        if np.any(np.isnan(variance)):
            raise ValueError("NAs in V(mu)")
        if np.any(variance == 0):
            raise ValueError("0s in V(mu)")
        mu_eta = _r_mu_eta(link, eta)
        if np.any(np.isnan(mu_eta[good])):
            raise ValueError("NAs in d(mu)/d(eta)")
        good = (prior > 0) & (mu_eta != 0)
        if not np.any(good):
            break
        z = eta[good] + (y - mu)[good] / mu_eta[good]
        w = np.sqrt(prior[good] * mu_eta[good] ** 2 / family["family"].variance(mu)[good])
        qr, qty, start, pivot, rank = _r_wls(X[good] * w[:, None], z * w, tol)
        if not np.all(np.isfinite(start)):
            break
        eta = _r_eta(X, start)
        mu = _r_linkinv(link, eta)
        dev = np.sum(family["dev_resids"](y, mu, prior))
        boundary = False
        if not np.isfinite(dev):  # step halving towards the last coefficients
            start, eta, mu, dev = _r_halve_step(X, y, prior, link, family, start, coefold, maxit,
                                                lambda eta, mu, dev: np.isfinite(dev), 1)
            boundary = True
        if not (family["valideta"](eta) and family["validmu"](mu)):
            start, eta, mu, dev = _r_halve_step(
                X, y, prior, link, family, start, coefold, maxit,
                lambda eta, mu, dev: family["valideta"](eta) and family["validmu"](mu), 2)
            boundary = True
        if abs(dev - devold) / (abs(dev) + 0.1) < epsilon:
            converged = True
            coef = start
            break
        devold = dev
        coef = coefold = start
    if coef is None:
        raise ValueError("no valid set of coefficients has been found: please supply starting values")
    coefficients = np.where(np.isin(np.arange(p), pivot[rank:]), np.nan, coef)
    working_residuals = (y - mu) / _r_mu_eta(link, eta)
    weights = np.zeros(n)
    weights[good] = w ** 2
    n_ok = n - int(np.sum(prior == 0))
    wtdmu = np.sum(prior * y) / np.sum(prior) if has_intercept else _r_linkinv(link, np.zeros(n))
    null_deviance = np.sum(family["dev_resids"](y, np.broadcast_to(wtdmu, y.shape), prior))
    df_residual = n_ok - rank
    df_null = n_ok - int(has_intercept)
    columns, qraux = qr
    r_inverse = scipy.linalg.solve_triangular(np.column_stack(columns)[:rank, :rank], np.eye(rank))
    unscaled = r_inverse @ r_inverse.T  # summary.glm's cov.unscaled (of the kept columns)
    if rank < p or n_ok != n or int(np.sum(good)) != n_ok:
        # rwf's report_logistic stops on such a model (_r_frame_errors()): the summary's table
        # has a row per estimated coefficient, coef() one per column, and the influence measures
        # a row per case of the last weighted least squares
        return {"names": names, "labels": labels, "assign": np.array(assign),
                "has_intercept": has_intercept, "family": family["name"],
                "coefficients": coefficients, "unscaled": unscaled, "fitted": mu,
                "linear_predictors": eta, "residuals": working_residuals, "weights": weights,
                "prior_weights": prior, "rank": rank, "good": good, "iter": iteration,
                "converged": converged, "boundary": boundary, "deviance": dev,
                "null_deviance": null_deviance, "df_residual": df_residual, "df_null": df_null,
                "epsilon": epsilon, "maxit": maxit, "aic": family["aic"](y, mu, prior, dev) + 2 * rank}
    if family["estimates_dispersion"]:  # summary.glm leaves out the rows of weight 0
        dispersion = np.sum((weights * working_residuals ** 2)[weights > 0]) / df_residual
    else:
        dispersion = 1.0
    se = np.sqrt(np.diag(unscaled) * dispersion)
    statistic = coefficients / se
    if family["estimates_dispersion"]:
        p_values = 2 * scipy.stats.t.sf(np.abs(statistic), df_residual)
        labels_test = ["t value", "Pr(>|t|)"]
    else:
        p_values = 2 * scipy.stats.norm.sf(np.abs(statistic))
        labels_test = ["z value", "Pr(>|z|)"]

    # lm.influence on the last weighted least squares
    e = working_residuals * np.sqrt(weights)
    e = np.where(np.abs(e) < 100 * _EPS * np.median(np.abs(e)), 0.0, e)
    q1 = _dqrsl(columns, qraux, rank, np.eye(n, rank))
    hat = np.sum(q1 ** 2, axis=1)
    hat = np.where(hat >= 1 - 10 * _EPS, 1.0, hat)
    with np.errstate(divide="ignore", invalid="ignore"):
        # lminfl.f: sqrt(RSS / (n - rank - 1)) for a hat value of 1
        sigma = np.where(hat < 1, np.sqrt((np.sum(e ** 2) - e ** 2 / (1 - hat)) / (n - rank - 1)),
                         np.sqrt(np.sum(e ** 2) / (n - rank - 1)))
        dfbeta = (q1 @ r_inverse.T) * np.where(hat == 1, 0, e / (1 - hat))[:, None]
        pearson = (y - mu) * np.sqrt(prior) / np.sqrt(family["family"].variance(mu))
        rstandard = pearson / (np.sqrt(dispersion) * np.sqrt(1 - hat))
        if family["estimates_dispersion"]:
            rstudent = pearson / (sigma * np.sqrt(1 - hat))
            dffits = e * np.sqrt(hat) / (sigma * (1 - hat))
        else:
            rstudent = rstandard
            dffits = e * np.sqrt(hat) / (np.sqrt(dispersion) * (1 - hat))
        cooks = (pearson / (1 - hat)) ** 2 * hat / (dispersion * rank)
    # R's rstandard.glm, dffits and cooks.distance.glm turn Inf into NaN (rstudent.glm of an
    # estimated dispersion does not)
    rstandard, dffits, cooks = (np.where(np.isinf(v), np.nan, v)
                                for v in (rstandard, dffits, cooks))
    if not family["estimates_dispersion"]:
        rstudent = rstandard
    return {
        "names": names, "labels": labels, "assign": np.array(assign), "has_intercept": has_intercept,
        "family": family["name"], "coefficients": coefficients, "se": se, "statistic": statistic,
        "p_values": p_values, "labels_test": labels_test, "unscaled": unscaled, "dispersion": dispersion,
        "fitted": mu, "linear_predictors": eta, "residuals": working_residuals, "weights": weights,
        "prior_weights": prior, "effects": qty, "rank": rank, "iter": iteration, "converged": converged,
        "boundary": boundary, "deviance": dev, "null_deviance": null_deviance, "df_residual": df_residual, "df_null": df_null,
        "aic": family["aic"](y, mu, prior, dev) + 2 * rank, "epsilon": epsilon, "maxit": maxit,
        "hat": hat, "dfbeta": dfbeta, "dffits": dffits, "rstandard": rstandard, "rstudent": rstudent,
        "cooks": cooks,
    }


def _r_frame_errors(fit):
    """
    The errors with which rwf's report_logistic stops when its data frames of scores and
    coefficients do not fit together: a case left out of the last weighted least squares (d(mu)/d(eta)
    of 0) makes lm.influence() fail; a prior weight of 0 leaves the effects and influence measures
    short of the model frame; an aliased coefficient leaves summary()'s table short of coef().

    Parameters:
    fit (dict): _r_glm()'s result.

    Returns:
    None. Raises ValueError with R's message.

    Examples:
    >>> _r_frame_errors({"good": np.ones(3, bool), "prior_weights": np.ones(3), "rank": 1,
    ...                  "coefficients": np.array([1.0, np.nan])})
    Traceback (most recent call last):
    ValueError: arguments imply differing number of rows: 1, 2
    """
    n = len(fit["prior_weights"])
    n_ok = int(np.sum(fit["prior_weights"] != 0))
    if "good" in fit and int(np.sum(fit["good"])) != n_ok:
        raise ValueError("non-NA residual length does not match cases used in fitting")
    if n_ok != n:
        raise ValueError(f"arguments imply differing number of rows: {n}, {n_ok}")
    p = len(fit["coefficients"])
    if fit["rank"] < p:
        raise ValueError(f"arguments imply differing number of rows: {fit['rank']}, {p}")


def _vif_glm(fit):
    """car::vif of a glm (vif.default): GVIF per term from cov2cor of the coefficient covariances."""
    if np.any(np.isnan(fit["coefficients"])):
        raise ValueError("there are aliased coefficients in the model")
    keep = fit["assign"] > 0 if fit["has_intercept"] else np.ones(len(fit["assign"]), bool)
    terms = [label for k, label in enumerate(fit["labels"]) if k > 0 or not fit["has_intercept"]]
    if len(terms) < 2:
        raise ValueError("model contains fewer than 2 terms")
    v = fit["unscaled"][np.ix_(keep, keep)]
    sd = np.sqrt(np.diag(v))
    correlations = v / np.outer(sd, sd)
    det_all = np.linalg.det(correlations)
    assign = fit["assign"][keep]
    rows = []
    for k, term in enumerate(terms, start=1 if fit["has_intercept"] else 0):
        inside = assign == k
        gvif = (np.linalg.det(correlations[np.ix_(inside, inside)])
                * np.linalg.det(correlations[np.ix_(~inside, ~inside)]) / det_all)
        rows.append({"term": term, "GVIF": gvif, "Df": int(inside.sum())})
    table = pd.DataFrame(rows).set_index("term")
    if (table["Df"] == 1).all():
        return table[["GVIF"]].rename(columns={"GVIF": "VIF"})
    table["GVIF^(1/(2*Df))"] = table["GVIF"] ** (1 / (2 * table["Df"]))
    return table.rename(columns=lambda c: f"VIF.{c}")


def _model_frame(model):
    """
    R's model$model: the response and the variables of the formula, in formula order. A function
    term is evaluated as patsy evaluated it for the model (its environment and the memorized
    state of center() or standardize()); C(x, ...) gives x. A model with weights ends with R's
    "(weights)" column.
    """
    desc = ModelDesc.from_formula(model.model.formula)
    factor_infos = _design_info(model).factor_infos
    full = model.model.data.frame
    frame = full.loc[model.model.data.row_labels]
    # a variable from the formula's environment has a value for every row of the data: evaluate
    # on all rows and keep the model's, as R's model.frame drops the rows with NA from all
    dropped = getattr(model.model.data, "missing_row_idx", None)
    keep = np.setdiff1d(np.arange(len(full)), [] if dropped is None else dropped)
    environment = {"np": np, "numpy": np, "I": lambda x: x, "C": lambda x, *args, **kwargs: x,
                   "Q": lambda name: full[name]}
    columns = {}
    for term in list(desc.lhs_termlist) + list(desc.rhs_termlist):
        for factor in term.factors:
            code = factor.code
            if _r_spelling(code) in columns:
                continue
            if code in frame.columns:
                value = frame[code]
            else:
                if factor in factor_infos:
                    value = factor.eval(factor_infos[factor].state, full)
                    value = value.data if type(value).__name__ == "_CategoricalBox" else value
                else:  # the response, which the design of the predictors does not hold
                    try:
                        value = eval(code, environment, full)
                    except NameError:  # from the formula's environment: statsmodels' response
                        endog = model.model.data.orig_endog
                        if np.ndim(endog) > 1 and np.shape(endog)[1] > 1:
                            raise
                        value = np.ravel(np.asarray(endog, dtype=float))  # the model's rows
                value = _model_rows(value, keep, len(full))
            columns[_r_spelling(code)] = value
    kind = _weights_kind(model.model)
    if kind is not None:  # the model's rows of the weights, as R's model.frame keeps them
        columns["(weights)"] = np.asarray(getattr(model.model, f"{kind}_weights"), dtype=float)
    return pd.DataFrame(columns, index=frame.index)


def _model_rows(value, keep, n):
    """The model's rows (positions keep) of a variable evaluated on all n rows of the data."""
    if np.ndim(value) == 0 or len(value) != n:
        return value
    if isinstance(value, pd.Series):
        return value.iloc[keep].to_numpy()
    return value[keep] if isinstance(value, pd.Categorical) else np.asarray(value)[keep]
##########################################################################################
# LOGISTIC
##########################################################################################
def report_logistic(model, validation_data=None, file=None, title="", w=10, h=10, base_size=10, fast=False):
    """
    Report of a generalized linear model, as rwf::report_logistic, meant for
    binomial models with the logit link (the odds ratios, the pseudo R squared
    and the classification assume them): the
    pseudo R squares, the model chi-square, coefficients with odds ratios,
    the fit summary, case scores (working weights, effects, residuals,
    standardized and studentized residuals, dfbeta, dffits, hat values)
    with their descriptives, VIFs, the call, the diagnostic, confusion
    performance and separability plots, and the confusion matrix at the
    best cut point; with file, a text log and an Excel workbook.

    The statsmodels GLM is refitted as R's glm.fit (R's starting values,
    IRLS convergence rule and term order, R's coefficient names), so the
    working weights, effects, iteration count and influence measures,
    which R takes from the last IRLS iteration, match R. VIF is computed
    (car::vif) when the model frame has more than two columns. As in rwf,
    predictions for validation_data are on the response scale
    (probabilities for a binomial model), like the fitted values.

    Differences from rwf: this also returns the confusion results
    (cmatrix and confusion_performance).

    Parameters:
    model (statsmodels GLMResultsWrapper): GLM fitted with statsmodels.formula.api.glm(...).fit()
        (binomial, poisson, gaussian, Gamma or inverse Gaussian family). R's quasibinomial,
        quasipoisson and quasi (identity link and constant variance by default) are a Binomial,
        Poisson or Gaussian fit with fit(scale="X2"): as in R, their AIC is NA. A gaussian or quasi
        model whose response R's glm() cannot start from (such as a log link and a response of 0)
        stops with glm()'s error.
    validation_data (pandas.DataFrame, optional): Data for the confusion and separability results. Defaults to None.
    file (str, optional): Output filename without extension. Defaults to None.
    title (str, optional): Title of the plots. Defaults to "".
    w, h (float, optional): PDF page size in inches. Defaults to 10.
    base_size (int, optional): Base font size of the plots. Defaults to 10.
    fast (bool, optional): Leave the case scores out of the Excel file. Defaults to False.

    Returns:
    dict: model_summary, result_R2_logistic, result_X2_logistic,
    coefficients, logistic_output, scores, score_descriptives, VIF and
    model_call (rwf's result), plus cmatrix and confusion_performance.

    Examples:
    rwf's example. R's quasi family (identity link, constant variance) is a Gaussian fit with
    scale="X2", and R's quasibinomial and quasipoisson a Binomial and a Poisson fit with
    scale="X2". The reports with a file go into a new temporary folder (rwf: R's temporary folder).

    >>> import os, shutil, tempfile
    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf
    >>> folder = tempfile.mkdtemp()
    >>> families = sm.families
    >>> def glm(formula, family, scale=None):
    ...     return smf.glm(formula, data=df_infert, family=family).fit(scale=scale)
    >>> modelcategoricalpredictor0 = glm("case ~ education", families.Binomial())
    >>> modelcategoricalpredictor1 = glm("case ~ education", families.Gaussian())
    >>> modelcategoricalpredictor4 = glm("case ~ education", families.Poisson())
    >>> modelcategoricalpredictor5 = glm("case ~ education", families.Gaussian(), scale="X2")
    >>> modelcategoricalpredictor6 = glm("case ~ education", families.Binomial(), scale="X2")
    >>> modelcategoricalpredictor7 = glm("case ~ education", families.Poisson(), scale="X2")
    >>> modelcontinuouspredictor0 = glm("case ~ stratum", families.Binomial())
    >>> modeltwopredictors0 = glm("case ~ education + stratum", families.Binomial())
    >>> modeltwopredictors1 = glm("case ~ education + stratum", families.Gaussian())
    >>> modeltwopredictors4 = glm("case ~ education + stratum", families.Poisson())
    >>> modeltwopredictors5 = glm("case ~ education + stratum", families.Gaussian(), scale="X2")
    >>> modeltwopredictors6 = glm("case ~ education + stratum", families.Binomial(), scale="X2")
    >>> modeltwopredictors7 = glm("case ~ education + stratum", families.Poisson(), scale="X2")
    >>> report_logistic(model=modelcategoricalpredictor0)
    >>> report_logistic(model=modelcategoricalpredictor1)
    >>> report_logistic(model=modelcategoricalpredictor4)
    >>> report_logistic(model=modelcategoricalpredictor5)
    >>> report_logistic(model=modelcategoricalpredictor6)
    >>> report_logistic(model=modelcategoricalpredictor7)
    >>> report_logistic(model=modelcontinuouspredictor0)
    >>> report_logistic(model=modeltwopredictors0)
    >>> report_logistic(model=modelcategoricalpredictor0,
    ...                 file=os.path.join(folder, "logistic_categorical_predictor"),
    ...                 validation_data=df_infert)
    >>> report_logistic(model=modelcontinuouspredictor0,
    ...                 file=os.path.join(folder, "logistic_continuous_predictor"),
    ...                 validation_data=df_infert)
    >>> report_logistic(model=modeltwopredictors0,
    ...                 file=os.path.join(folder, "logistic_two_predictors"),
    ...                 validation_data=df_infert.iloc[:10])
    >>> shutil.rmtree(folder)  # R removes its temporary folder when the session ends
    """
    score_notes = [
        "Problematic values for standardized residuals > +- 1.96",
        "dfbeta: the change in each coefficient when the case is left out, in the units of the coefficient; the cut-off of 1 is for the standardized DFBETAS, which this table does not have",
        "Problematic values for Hat values (leverage) 2 or 3 times the average p/n where p=number of coefficients (the intercept included) n=number of participants",
    ]
    fit = _r_glm(model)
    names = fit["names"]
    n_obs = len(fit["fitted"])

    model_chisquare = fit["null_deviance"] - fit["deviance"]
    model_df = fit["df_null"] - fit["df_residual"]
    chisquare = pd.DataFrame({
        "Chi.Squared": [model_chisquare], "df": [model_df], "p": [1 - scipy.stats.chi2.cdf(model_chisquare, model_df)],
        "R2": [model_chisquare / fit["null_deviance"]],
        "Note": ["Likelihood-ratio chi-square test of the model against the intercept-only model: significance indicates that the model predicts the outcome better than the intercept alone. R2 is McFadden's R^2"],
    })
    r_l = 1 - fit["deviance"] / fit["null_deviance"]
    r_cs = 1 - np.exp((fit["deviance"] - fit["null_deviance"]) / n_obs)
    r_n = r_cs / (1 - np.exp(-(fit["null_deviance"] / n_obs)))
    pseudor2 = pd.DataFrame({
        "Test": ["McFadden R^2 (likelihood ratio R^2: 1 - deviance / null deviance)", "Cox and Snell R^2", "Nagelkerke R^2"],
        "Statistic": [r_l, r_cs, r_n],
        "Notes": ["", "Cox and Snell R^2 never reaches maximum of 1", ""],
    })
    # rwf's call_to_string: R's deparse() lines of the call joined by ", ", spaces removed
    weights = _weights_name(model)  # R's call has weights = <name> after data
    call_lines = _r_deparse_call("glm", [("formula", _deparse_formula(model.model.formula)),
                                         ("family", _family_text(model, fit["family"])),
                                         ("data", _data_name(model.model.data.frame))]
                                 + ([("weights", weights)] if weights else []))
    model_call = pd.DataFrame({"call": [", ".join(call_lines).replace(" ", "")]})

    frame = _model_frame(model)
    vif = pd.DataFrame()
    if frame.shape[1] > 2:
        try:
            vif = _vif_glm(fit)
        except Exception as error:
            print(error)
    _r_frame_errors(fit)

    variables = frame.reset_index(drop=True)
    variables.columns = _data_frame_names(variables.columns, "variable")
    scores = pd.concat([variables, pd.DataFrame({
        "weights": fit["weights"], "prior_weights": fit["prior_weights"],
        "linear_predictors": fit["linear_predictors"], "effects": fit["effects"], "fitted": fit["fitted"],
        "residuals": fit["residuals"], "standardized_residuals": fit["rstandard"],
        "student_residuals": fit["rstudent"]}),
        pd.DataFrame(fit["dfbeta"], columns=_data_frame_names(names, "dfbeta")),
        pd.DataFrame({"dffits": fit["dffits"], "hatvalues": fit["hat"]})], axis=1)
    scores.index = model.model.data.row_labels

    coefficients = pd.DataFrame({"Estimate": fit["coefficients"], "Std. Error": fit["se"],
                                 fit["labels_test"][0]: fit["statistic"], fit["labels_test"][1]: fit["p_values"],
                                 "Odds Ratio": np.exp(fit["coefficients"])}, index=names)
    logistic_output = pd.DataFrame({
        "AIC": [fit["aic"]], "df.residual": [fit["df_residual"]], "df.null": [fit["df_null"]],
        "deviance": [fit["deviance"]], "null.deviance": [fit["null_deviance"]], "epsilon": [fit["epsilon"]],
        "tol": [min(1e-07, fit["epsilon"] / 1000)], "qr.rank": [fit["rank"]], "rank": [fit["rank"]],
        "maxit": [fit["maxit"]], "iteration": [fit["iter"]], "method": ["glm.fit"], "converged": [fit["converged"]],
        "boundary": [fit["boundary"]], "trace": [False],
    })
    numeric_scores = scores[[c for c in scores.columns if pd.api.types.is_numeric_dtype(scores[c])
                             and not pd.api.types.is_bool_dtype(scores[c])]]
    result = {
        "model_summary": model.summary(),
        "result_R2_logistic": pseudor2,
        "result_X2_logistic": chisquare,
        "coefficients": coefficients,
        "logistic_output": logistic_output,
        "scores": scores,
        "score_descriptives": compute_descriptives(numeric_scores, dv=None),
        "VIF": vif,
        "model_call": model_call,
    }

    if validation_data is None:
        predicted = fit["fitted"]
        observed = frame.iloc[:, 0].to_numpy(dtype=float)
    else:
        predicted = np.asarray(model.predict(validation_data, which="mean"), dtype=float)
        observed = validation_data[frame.columns[0]].to_numpy(dtype=float)
    caption = f"{_deparse_formula(model.model.formula)}\nobservations={n_obs}"
    # rwf: autoplot(model) (panels 1, 2, 3 and 5 of a glm, 2 columns) + labs(title = title, caption = ...) +
    # theme_bw(base_size) + theme(axis.text.x = element_text(angle = 20, hjust = 1))
    # ggfortify's values from R's glm (influence.glm, rstandard.glm, cooks.distance.glm), as the refit keeps them
    family = _r_family(model)
    y, mu = np.asarray(model.model.endog, dtype=float), fit["fitted"]
    deviance_residuals = np.sqrt(np.maximum(family["dev_resids"](y, mu, fit["prior_weights"]), 0))
    deviance_residuals = np.where(y > mu, deviance_residuals, -deviance_residuals)
    hat, dispersion = fit["hat"], fit["dispersion"]
    with np.errstate(divide="ignore", invalid="ignore"):
        glm_values = {"is_glm": True, "fitted": fit["linear_predictors"], "resid": deviance_residuals,
                      "stdresid": fit["rstandard"],
                      "wstdresid": deviance_residuals / (np.sqrt(dispersion) * np.sqrt(1 - hat)), "hat": hat,
                      "cooksd": fit["cooks"], "rank": fit["rank"]}
    diagnostics_fig = _autoplot_lm(glm_values, r_row_names(model.model.data.row_labels), factors=model_factors(model),
                                   which=(1, 2, 3, 5), ncol=2, base_size=base_size, caption=caption, title=title,
                                   axis_angle=20)
    confusion_performance = result_confusion_performance(observed=observed, predicted=predicted,
                                                         base_size=base_size, title=title, step=.01)
    separability = plot_separability(observed=observed, predicted=predicted, base_size=base_size, title=title)
    report_pdf(diagnostics_fig, confusion_performance["plot_performance"], separability,
               file=file, title=title, w=w, h=h, print_plot=(file is None))
    cut = np.nanmean(confusion_performance["cut"])
    cmatrix = confusion_matrix_percent(observed=observed, predicted=(predicted > cut).astype(int))

    log_buffer = io.StringIO()
    with contextlib.redirect_stdout(log_buffer):
        output_separator("Model Summary", output=model.summary())
        output_separator("Summary", output=result["logistic_output"])
        output_separator("Confusion Matrix", output=cmatrix)
        output_separator("Confusion Matrix Performance", output=confusion_performance["cut_performance"])
        output_separator("Confusion Matrix Best Cut", output=confusion_performance["cut"])
        output_separator("Pseudo R^2", output=result["result_R2_logistic"])
        output_separator("X^2", output=result["result_X2_logistic"])
        output_separator("Variance Inflation Factor", output=result["VIF"])
        output_separator("Outlier Descriptives", output=result["score_descriptives"], instruction=score_notes)
        output_separator("Call", output=result["model_call"])
    write_txt(log_buffer.getvalue(), file=file)

    if file is not None:
        try:
            from .functions_excel import excel_critical_value, excel_confusion_matrix
        except ImportError:
            from functions_excel import excel_critical_value, excel_confusion_matrix
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            excel_critical_value(result["logistic_output"], writer, sheet="summary")
            excel_critical_value(result["coefficients"], writer, sheet="coefficients",  # rwf: terms are row names
                                 critical={fit["labels_test"][1]: "<0.05"})
            excel_confusion_matrix(cmatrix, writer, title=f"Rows: predicted class. Columns: observed class. Cut-off of the predicted probability: {round(cut, 4)}. p column: precision; p row: recall; bottom right: accuracy")
            excel_critical_value(confusion_performance["cut_performance"], writer,
                                 sheet="confusion matrix performance")
            excel_critical_value(result["result_X2_logistic"], writer, sheet="X^2")
            excel_critical_value(result["result_R2_logistic"], writer, sheet="pseudo R^2")
            if not fast:
                excel_critical_value(result["scores"], writer, sheet="scores residuals", title=", ".join(score_notes))
            excel_critical_value(result["score_descriptives"], writer, sheet="score residual descriptives",
                                 title=", ".join(score_notes))
            if len(vif) > 0:
                excel_critical_value(vif, writer, sheet="VIF", title="VIFs over 10 are problematic")
            excel_critical_value(result["model_call"], writer, sheet="Call")
    return {**result, "cmatrix": cmatrix, "confusion_performance": confusion_performance}
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    from pwf.datasets import load_dataset
    import matplotlib
    matplotlib.use("Agg")
    import os
    import statsmodels.formula.api as smf

    infert = load_dataset("infert")

    print("=" * 80, "\ncompute_y_logistic\n", "=" * 80, sep="")
    x = list(range(-10, 11))
    print(compute_y_logistic(0, 1, x))
    print(compute_y_logistic(0, 1, 1))

    print("\n" + "=" * 80, "\nplot_logistic_model\n", "=" * 80, sep="")
    np.random.seed(0)
    df_logistic = pd.DataFrame({
        "outcome": [1] * 10 + [0] * 10,
        "pd1": [1] * 11 + [0] * 9,
        "pd2": [1] * 9 + [0] * 11,
        "pc1": np.concatenate([np.random.normal(5, 1, 10), np.random.normal(10, 1, 10)]),
        "pc2": np.concatenate([np.random.normal(5, 1, 10), np.random.normal(20, 1, 10)]),
    })
    p = plot_logistic_model(df=df_logistic, base_size=15)
    p.save("plot_logistic_model.png", verbose=False)
    print("saved plot_logistic_model.png")

    print("\n" + "=" * 80, "\noutput_compare_model_logistic\n", "=" * 80, sep="")
    modelcategoricalpredictor = smf.glm("case ~ education", data=infert, family=sm.families.Binomial()).fit()
    modelcontinuouspredictor = smf.glm("case ~ age", data=infert, family=sm.families.Binomial()).fit()
    modeltwopredictors = smf.glm("case ~ education * age", data=infert, family=sm.families.Binomial()).fit()
    print(output_compare_model_logistic(model1=modelcategoricalpredictor, model2=modeltwopredictors))
    print(output_compare_model_logistic(model1=modelcontinuouspredictor, model2=modeltwopredictors))
    print(output_compare_model_logistic(model1=modelcontinuouspredictor, model2=modelcategoricalpredictor))

    print("\n" + "=" * 80, "\nreport_logistic (single predictor, binomial)\n", "=" * 80, sep="")
    modelcategoricalpredictor0 = smf.glm("case ~ education", data=infert, family=sm.families.Binomial()).fit()
    res = report_logistic(model=modelcategoricalpredictor0)
    print("result_R2_logistic:\n", res["result_R2_logistic"])
    print("\nresult_X2_logistic:\n", res["result_X2_logistic"])
    print("\ncoefficients:\n", res["coefficients"])
    print("\nlogistic_output:\n", res["logistic_output"])
    print("\nVIF (empty expected, 1 term):\n", res["VIF"])
    print("\nscore_descriptives:\n", res["score_descriptives"])

    print("\n" + "=" * 80, "\nreport_logistic (two predictors, with VIF, Excel export)\n", "=" * 80, sep="")
    modeltwopredictors0 = smf.glm("case ~ education + age", data=infert, family=sm.families.Binomial()).fit()
    res2 = report_logistic(model=modeltwopredictors0, file="logistic_two_predictors", validation_data=infert)
    print("VIF:\n", res2["VIF"])
    print("\nscores head:\n", res2["scores"].head())
    print("\nExcel/log written:", os.path.exists("logistic_two_predictors.xlsx"),
          os.path.exists("logistic_two_predictors.log"))

    print("\n" + "=" * 80, "\nreport_logistic (gaussian family)\n", "=" * 80, sep="")
    modelcategoricalpredictor1 = smf.glm("case ~ education", data=infert, family=sm.families.Gaussian()).fit()
    res3 = report_logistic(model=modelcategoricalpredictor1)
    print("logistic_output:\n", res3["logistic_output"])
