# -*- coding: utf-8 -*-
"""
Ordinal (categorical) structural equation modeling as lavaan's WLSMV:
sample statistics of ordered indicators and diagonally weighted least
squares estimation of factor models; also lavaan's ULSMV, DWLS, ULS, WLSM
and ULSM estimators, the delta and theta parameterizations, factor scores
(lavPredict, GHK integration for indicators joined by residual covariances)
and the checks that cfa() and sem() of _sem.py run before they hand a model
with ordered indicators to OrdinalSEM. Models may have regressions among
the latent variables and defined parameters (:=). Not supported
(NotImplementedError): regressions with observed variables (covariates,
which lavaan fits with conditional.x), a mix of ordered and continuous
indicators, estimator "WLS", missing="pairwise" (missing="ml" and the
two-stage options are a ValueError, as lavaan stops) and non-linear
constraints.

Sample statistics follow lavaan's two-step approach (Muthen, 1984): each
variable's thresholds from its marginal proportions (probit), each pair's
polychoric correlation by maximum likelihood with the thresholds fixed
(lavaan's rules for 2 x 2 tables included), and the asymptotic covariance
matrix Gamma of thresholds and correlations from the case-wise scores of
the univariate and bivariate likelihoods (lavaan's muthen1984).
"""
import inspect
import re
import warnings

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.special
import scipy.stats

try:
    from ._rcompat import r_levels, r_optim_bfgs
except ImportError:
    from _rcompat import r_levels, r_optim_bfgs

# the order of lavaan's fitMeasures() of a categorical fit
_FIT_ORDER = ['npar', 'fmin', 'chisq', 'df', 'pvalue', 'chisq.scaled', 'df.scaled', 'pvalue.scaled', 'chisq.scaling.factor', 'baseline.chisq', 'baseline.df', 'baseline.pvalue', 'baseline.chisq.scaled', 'baseline.df.scaled', 'baseline.pvalue.scaled', 'baseline.chisq.scaling.factor', 'cfi', 'tli', 'cfi.scaled', 'tli.scaled', 'cfi.robust', 'tli.robust', 'nnfi', 'rfi', 'nfi', 'pnfi', 'ifi', 'rni', 'nnfi.scaled', 'rfi.scaled', 'nfi.scaled', 'pnfi.scaled', 'ifi.scaled', 'rni.scaled', 'nnfi.robust', 'rni.robust', 'rmsea', 'rmsea.ci.lower', 'rmsea.ci.upper', 'rmsea.ci.level', 'rmsea.pvalue', 'rmsea.close.h0', 'rmsea.notclose.pvalue', 'rmsea.notclose.h0', 'rmsea.scaled', 'rmsea.ci.lower.scaled', 'rmsea.ci.upper.scaled', 'rmsea.pvalue.scaled', 'rmsea.notclose.pvalue.scaled', 'rmsea.robust', 'rmsea.ci.lower.robust', 'rmsea.ci.upper.robust', 'rmsea.pvalue.robust', 'rmsea.notclose.pvalue.robust', 'rmr', 'rmr_nomean', 'srmr', 'srmr_bentler', 'srmr_bentler_nomean', 'crmr', 'crmr_nomean', 'srmr_mplus', 'srmr_mplus_nomean', 'gfi', 'gfi.ci.lower', 'gfi.ci.upper', 'gfi.ci.level', 'gfi.robust', 'gfi.ci.lower.robust', 'gfi.ci.upper.robust', 'cn_05', 'cn_01', 'gfi_lisrel', 'agfi_lisrel', 'pgfi', 'mfi', 'wrmr']

_SQRT_2PI = np.sqrt(2 * np.pi)
_INF = np.inf


def _phi(x):
    """Standard normal density, 0 at +-Inf."""
    x = np.asarray(x, dtype=float)
    with np.errstate(over="ignore"):
        return np.where(np.isfinite(x), np.exp(-0.5 * np.square(np.where(np.isfinite(x), x, 0))) / _SQRT_2PI, 0.0)


def _phi2(x, y, rho):
    """Standard bivariate normal density with correlation rho, 0 when either argument is infinite."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    finite = np.isfinite(x) & np.isfinite(y)
    xs, ys = np.where(finite, x, 0), np.where(finite, y, 0)
    one_minus = 1 - rho * rho
    value = np.exp(-(xs * xs - 2 * rho * xs * ys + ys * ys) / (2 * one_minus)) / (2 * np.pi * np.sqrt(one_minus))
    return np.where(finite, value, 0.0)


def _bvn_upper(h, k, r):
    """P(X > h, Y > k) of a standard bivariate normal with correlation r (Genz's BVNU)."""
    try:
        from .glm_correlation import _bvn_upper as upper
    except ImportError:
        from glm_correlation import _bvn_upper as upper
    return upper(h, k, r)


def _bvn_cdf(x, y, rho):
    """P(X <= x, Y <= y) of a standard bivariate normal (x, y may be +-Inf)."""
    return _bvn_upper(-x, -y, rho)


def _cdf_grid(row_cuts, column_cuts, rho):
    rows = np.concatenate([[-_INF], row_cuts, [_INF]])
    columns = np.concatenate([[-_INF], column_cuts, [_INF]])
    return rows, columns, np.array([[_bvn_cdf(a, b, rho) for b in columns] for a in rows])


def _cell_probabilities(row_cuts, column_cuts, rho):
    _, _, cdf = _cdf_grid(row_cuts, column_cuts, rho)
    return cdf[1:, 1:] - cdf[:-1, 1:] - cdf[1:, :-1] + cdf[:-1, :-1]


def _ghk_points(ndim, npoints=2000):
    """lavaan's lav_predict_ghk_points: a Richtmyer lattice, (r * sqrt(prime)) mod 1."""
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
              83, 89, 97, 101, 103, 107, 109, 113]
    if ndim > len(primes):
        primes = [n for n in range(2, ndim * 20 + 2)
                  if n < 4 or all(n % d for d in range(2, int(n ** 0.5) + 1))]
    r = np.arange(1, npoints + 1, dtype=float)
    return np.column_stack([np.mod(r * np.sqrt(a), 1) for a in primes[:ndim]])


def _ghk_probability(lower, upper, l_chol, u):
    """
    lavaan's lav_predict_ghk_prob: P(lower < X < upper) of X ~ N(0, L L') by the GHK simulator
    on the fixed points u (no random numbers): the mean of the sequential conditional
    probabilities.
    """
    ndim, npoints = len(lower), u.shape[0]
    z = np.zeros((npoints, ndim - 1))
    prob = np.ones(npoints)
    for k in range(ndim):
        shift = z[:, :k] @ l_chol[k, :k] if k > 0 else 0.0
        pa = scipy.special.ndtr((lower[k] - shift) / l_chol[k, k])
        pb = scipy.special.ndtr((upper[k] - shift) / l_chol[k, k])
        pk = pb - pa
        prob = prob * pk
        if k < ndim - 1:
            z[:, k] = scipy.special.ndtri(np.clip(pa + u[:, k] * pk, 1e-15, 1 - 1e-15))
    return np.mean(prob)


def _theta_blocks(resid):
    """
    lavaan's lav_predict_theta_blocks: the groups of indicators joined by residual covariances
    (connected components, in the order of their first indicator), each with two or more indicators.
    A group whose residual covariance matrix is not positive definite is left out with lavaan's
    warning (its indicators are then taken one by one).
    """
    p = resid.shape[0]
    adjacent = resid != 0
    np.fill_diagonal(adjacent, False)
    if not adjacent.any():
        return []
    component = np.zeros(p, dtype=int)
    count = 0
    for i in range(p):
        if component[i] > 0:
            continue
        count += 1
        todo = [i]
        while todo:
            j = todo.pop(0)
            if component[j] == 0:
                component[j] = count
                todo += list(np.flatnonzero(adjacent[j] & (component == 0)))
    blocks, dropped = [], False
    for k in range(1, count + 1):
        members = np.flatnonzero(component == k)
        if len(members) < 2:
            continue
        try:
            np.linalg.cholesky(resid[np.ix_(members, members)])
        except np.linalg.LinAlgError:
            dropped = True
            continue
        blocks.append(members)
    if dropped:
        warnings.warn("The (residual) variance matrix THETA is not positive definite; for the "
                      "indicators involved, the factor scores ignore the residual covariances (and "
                      "assume conditional independence).")
    return blocks
##########################################################################################
# UNIVARIATE: THRESHOLDS AND THEIR SCORES
##########################################################################################
class _Variable:
    """One ordered variable: category codes 0..K-1 (NaN missing), thresholds and case-wise scores."""

    def __init__(self, values, name):
        series = pd.Series(values)
        if isinstance(series.dtype, pd.CategoricalDtype):
            # lavaan takes the order of an R factor's levels, not the sorted values (lexicographic for strings);
            # categories that never occur are dropped, as lavaan's recoding to 1..k does
            present = set(series.dropna().unique())
            levels = [level for level in series.cat.categories if level in present]
            series = series.astype(object)
        else:  # R's factor(): numbers in order, text in the locale's order (a < A < b < B)
            levels = r_levels(series)
        self.name, self.levels = name, levels
        codes = series.map({level: k for k, level in enumerate(levels)})
        self.codes = codes.to_numpy(dtype=float)
        observed = self.codes[~np.isnan(self.codes)].astype(int)
        counts = np.bincount(observed, minlength=len(levels))
        self.proportions = counts / counts.sum()
        self.thresholds = scipy.stats.norm.ppf(np.cumsum(self.proportions)[:-1])
        self.cuts = np.concatenate([[-_INF], self.thresholds, [_INF]])

    @property
    def n_thresholds(self):
        return len(self.thresholds)

    def scores(self):
        """d log P(category) / d threshold for every case (lavaan's lav_uvord_sc): n x (K - 1)."""
        n = len(self.codes)
        result = np.zeros((n, self.n_thresholds))
        valid = ~np.isnan(self.codes)
        k = self.codes[valid].astype(int)
        p = scipy.special.ndtr(self.cuts[k + 1]) - scipy.special.ndtr(self.cuts[k])
        upper = _phi(self.cuts[k + 1]) / p
        lower = _phi(self.cuts[k]) / p
        rows = np.flatnonzero(valid)
        inside_upper = k < self.n_thresholds
        result[rows[inside_upper], k[inside_upper]] += upper[inside_upper]
        inside_lower = k > 0
        result[rows[inside_lower], k[inside_lower] - 1] -= lower[inside_lower]
        return result
##########################################################################################
# BIVARIATE: POLYCHORIC CORRELATION AND ITS SCORES
##########################################################################################
def _pair_table(first, second):
    valid = ~(np.isnan(first.codes) | np.isnan(second.codes))
    table = np.zeros((len(first.levels), len(second.levels)))
    np.add.at(table, (first.codes[valid].astype(int), second.codes[valid].astype(int)), 1)
    return table


def _polychoric(first, second, zero_add=(0.5, 0.0), keep_margins=True):
    """lavaan's lav_bvord_cor_twostep_fit: ML correlation of the pair's table with the thresholds fixed."""
    table = _pair_table(first, second)
    if table.shape == (2, 2):
        zeros = np.flatnonzero(table.ravel(order="F") == 0)
        if len(zeros) == 2:
            return 1.0 if table[0, 0] > 0 else -1.0
        if len(zeros) == 1 and zero_add[0] > 0:
            add = zero_add[0]
            if keep_margins:
                sign = 1 if zeros[0] in (0, 3) else -1
                table = table + sign * add * np.array([[1, -1], [-1, 1]])
            else:
                table = table.copy()
                table.ravel(order="F")[zeros[0]] += add
        if table[0, 0] * table[1, 1] == table[0, 1] * table[1, 0]:
            return 0.0
        if first.thresholds[0] == 0 and second.thresholds[0] == 0:
            return -np.cos(2 * np.pi * table[0, 0] / table.sum())
    elif zero_add[1] > 0:
        table = np.where(table == 0, zero_add[1], table)

    def objective(rho):
        p = _cell_probabilities(first.thresholds, second.thresholds, rho)
        with np.errstate(divide="ignore"):
            log_p = np.log(np.maximum(p, 1e-300))
        return -np.sum(table * log_p)

    result = scipy.optimize.minimize_scalar(objective, bounds=(-0.999, 0.999), method="bounded",
                                            options={"xatol": 1e-12})
    return float(result.x)


def _pair_scores(first, second, rho):
    """
    Case-wise scores of the pair's log-likelihood: with respect to rho (n) and to the thresholds of
    each variable (n x K1-1, n x K2-1), lavaan's lav_bvord_cor_sc / lav_m84_pair_sc.
    """
    n = len(first.codes)
    valid = ~(np.isnan(first.codes) | np.isnan(second.codes))
    a = first.codes[valid].astype(int)
    b = second.codes[valid].astype(int)
    x, y = first.cuts, second.cuts
    s = np.sqrt(1 - rho * rho)
    p = _cell_probabilities(first.thresholds, second.thresholds, rho)[a, b]

    d_rho = (_phi2(x[a + 1], y[b + 1], rho) - _phi2(x[a], y[b + 1], rho)
             - _phi2(x[a + 1], y[b], rho) + _phi2(x[a], y[b], rho)) / p

    def g(u, v):
        """d F(u, v) / d u: phi(u) * Phi((v - rho u) / s), 0 for infinite u."""
        with np.errstate(invalid="ignore"):
            inner = np.where(np.isinf(v), np.where(v > 0, 1.0, 0.0),
                             scipy.special.ndtr((v - rho * np.where(np.isfinite(u), u, 0)) / s))
        return _phi(u) * inner

    upper_first = (g(x[a + 1], y[b + 1]) - g(x[a + 1], y[b])) / p
    lower_first = (g(x[a], y[b + 1]) - g(x[a], y[b])) / p
    upper_second = (g(y[b + 1], x[a + 1]) - g(y[b + 1], x[a])) / p
    lower_second = (g(y[b], x[a + 1]) - g(y[b], x[a])) / p

    rows = np.flatnonzero(valid)
    score_rho = np.zeros(n)
    score_rho[rows] = d_rho
    score_first = np.zeros((n, first.n_thresholds))
    score_second = np.zeros((n, second.n_thresholds))
    for score, k, upper, lower, nth in [(score_first, a, upper_first, lower_first, first.n_thresholds),
                                        (score_second, b, upper_second, lower_second, second.n_thresholds)]:
        inside = k < nth
        score[rows[inside], k[inside]] += upper[inside]
        inside = k > 0
        score[rows[inside], k[inside] - 1] -= lower[inside]
    return score_rho, score_first, score_second
##########################################################################################
# SAMPLE STATISTICS
##########################################################################################
class OrdinalSampleStats:
    """
    Thresholds, polychoric correlations and their asymptotic covariance of
    ordered variables, as lavaan's sample statistics for WLSMV.

    Attributes:
    names: variable names. th: thresholds (variable by variable).
    th_names: lavaan's names ("x|t1", ...). cor: polychoric correlation
    matrix. nacov: N times the asymptotic covariance of (thresholds,
    correlations below the diagonal by columns), lavaan's "gamma".
    wls_v: diagonal DWLS weights, 1 / diag(nacov). n: number of cases.
    """

    def __init__(self, data):
        data = pd.DataFrame(data)
        self.names = list(data.columns)
        self.variables = [_Variable(data[c], c) for c in self.names]
        self.n = len(data)
        self.th = np.concatenate([v.thresholds for v in self.variables])
        self.th_names = [f"{v.name}|t{k + 1}" for v in self.variables for k in range(v.n_thresholds)]
        p = len(self.variables)
        self.cor = np.eye(p)
        self.pairs = [(i, j) for j in range(p) for i in range(j + 1, p)]
        for i, j in self.pairs:
            self.cor[i, j] = self.cor[j, i] = _polychoric(self.variables[j], self.variables[i])
        self.nacov = self._gamma()
        self.wls_v = 1 / np.diag(self.nacov)

    def _gamma(self):
        """lavaan's muthen1984: Gamma = B^-1 (S'S) B^-T with the case-wise scores S."""
        variables, n = self.variables, self.n
        starts = np.cumsum([0] + [v.n_thresholds for v in variables])
        nth = starts[-1]
        npairs = len(self.pairs)
        sc_th = np.hstack([v.scores() for v in variables])
        sc_cor = np.zeros((n, npairs))
        a21 = np.zeros((npairs, nth))
        for k, (i, j) in enumerate(self.pairs):
            score_rho, score_j, score_i = _pair_scores(variables[j], variables[i], self.cor[i, j])
            sc_cor[:, k] = score_rho
            a21[k, starts[i]:starts[i + 1]] = score_rho @ score_i
            a21[k, starts[j]:starts[j + 1]] = score_rho @ score_j
        scores = np.hstack([sc_th, sc_cor])
        inner = scores.T @ scores
        a11 = np.zeros((nth, nth))
        for v, start in enumerate(starts[:-1]):
            block = slice(start, starts[v + 1])
            a11[block, block] = inner[block, block]
        a22_inverse = np.diag(1 / np.sum(sc_cor ** 2, axis=0))
        a11_inverse = np.linalg.inv(a11)
        b_inverse = np.block([[a11_inverse, np.zeros((nth, npairs))],
                              [-a22_inverse @ a21 @ a11_inverse, a22_inverse]])
        return n * (b_inverse @ inner @ b_inverse.T)

    @property
    def cor_vector(self):
        """Correlations below the diagonal, column by column (lavaan's order: x1~~x2, x1~~x3, ...)."""
        return np.array([self.cor[i, j] for i, j in self.pairs])

    @property
    def cor_names(self):
        return [f"{self.names[j]}~~{self.names[i]}" for i, j in self.pairs]

    @property
    def vector(self):
        """The sample statistics DWLS fits: thresholds then correlations."""
        return np.concatenate([self.th, self.cor_vector])
##########################################################################################
# LAVAAN SYNTAX WITH LABELS, START VALUES AND LINEAR CONSTRAINTS
##########################################################################################
_NAME = r"[A-Za-z.][A-Za-z0-9._]*"
# lavaan's operators (lav_parse_options); its regular expression takes the longest at a place
_LAVAAN_OPERATORS = ("=~", "<~", "~*~", "~~", "~", "|~", "==", "<=", ">=", "<", ">", ":=", ":", "|",
                     "%", ":~")
_RELATIONAL = ("=~", "<~", "~*~", "~~", "~", "|~", "|", "%")
# lav_parse_formula_numbers: a line break goes on with the statement after or before these tokens
_GOES_ON_AFTER = {"+", "++", "-", "*", "/", "^", "?", ",", "("}.union(_LAVAAN_OPERATORS) - {":"}
_GOES_ON_BEFORE = {"+", "++", "*", ")"}.union(_LAVAAN_OPERATORS) - {":"}


def _syntax_error(message, model, position):
    """
    lavaan's parser error: its text and the place, as lav_parse_txtloc: the line and position,
    then that line of the syntax and a "^" under the place.

    Parameters:
    message (str): lavaan's text.
    model (str): The syntax.
    position (int): The place in the syntax, counted from 0.

    Returns:
    ValueError: The error, to raise.

    Examples:
    >>> _syntax_error("formula without valid operator", "F =~ x1\\nx2", 8)
    ValueError('formula without valid operator at line 2, pos 1\\nx2\\n^')
    """
    start = model.rfind("\n", 0, position) + 1
    end = model.find("\n", position)
    text = model[start:] if end < 0 else model[start:end]
    line = model.count("\n", 0, position) + 1
    column = position - start + 1
    if re.match(r"[ \t]*\n", model):  # lavaan does not count a blank first line
        line -= 1
    return ValueError(f"{message} at line {line}, pos {column}\n{text}\n{' ' * (column - 1)}^")


def _lavaan_statements(model):
    """
    Splits lavaan syntax into its statements, as lavaan 0.7-4's parser (lav_parse_tokens_open,
    lav_parse_formula_numbers and lav_parse_formulas_open). A comment runs from # or ! to the end of
    the line, outside quotes; ";" ends a statement; a line break ends one unless the line ends with
    an operator, "+", "-", "*", "/", "^", "?", "," or "(", or the next one starts with an operator,
    "+", "*" or ")". A statement with several names on the left of a relational operator ("F + G =~
    x1") is one statement for each. lavaan's errors stop it: a statement without an operator, an
    empty term, an operator with spaces in it, a character lavaan does not read, two names in a row,
    a term of several elements without "*" ("F =~ x1 ~ x2", "x2 - x3"). The "+" of a number
    (2.5E+0) is left out, so that the readers can split the terms on "+".

    Parameters:
    model (str): lavaan syntax.

    Returns:
    list of str: The statements, without comments and line breaks.

    Examples:
    >>> _lavaan_statements("F =~ 1*x1 + 0.8*x2 +\\n 0.6*x3  # a; b\\nx1 ~~ x2; x2 ~~ x3")
    ['F =~ 1*x1 + 0.8*x2 +  0.6*x3', 'x1 ~~ x2', 'x2 ~~ x3']
    """
    text = re.sub("[\u2018\u2019]", "'", re.sub("[\u201c\u201d]", '"', model)) + "\n"
    blank, plain, tokens = list(text), list(text), []  # tokens: [start, end, kind, text]
    for found in re.finditer(r"\"[^\"]*?[\"\n]|'[^']*?['\n]", text):  # quoted strings
        start, end = found.span()
        blank[start + 1:end - 1] = " " * (end - start - 2)
        tokens.append([start, end - (text[end - 1] == "\n"), "string", text[start + 1:end - 1]])
    for found in re.finditer(r"[#!][^\n]*\n", "".join(blank)):  # comments
        start, end = found.span()
        blank[start:end - 1] = plain[start:end - 1] = " " * (end - 1 - start)
        tokens = [token for token in tokens if not start < token[0] < end]
    spaces = re.compile("[\t\r\v\f\u00a0\u2007\u202f\u3000\u200b\ufeff]")
    blank = list(spaces.sub(" ", "".join(blank)))
    plain = list(spaces.sub(" ", "".join(plain)))
    for found in re.finditer(r"[;\n]", "".join(blank)):
        tokens.append([found.start(), found.end(), "newline", found.group()])
        blank[found.start()], plain[found.start()] = "\n", " "
    joined = with_ops = "".join(blank)
    for op in (op for op in _LAVAAN_OPERATORS if len(op) == 2):
        pattern = f"([^=~%])[{re.escape(op[0])}]( +)[{re.escape(op[1])}]([^=~%])"
        spaced = re.search(pattern, joined)
        if spaced:
            raise _syntax_error(f"the operator '{op}' can not contain spaces", text,
                                spaced.start() + 1)
    longest_first = sorted(_LAVAAN_OPERATORS, key=len, reverse=True)
    for found in re.finditer("|".join(re.escape(op) for op in longest_first), joined):
        op = {"<=": "<", ">=": ">"}.get(found.group(), found.group())
        tokens.append([found.start(), found.end(), "operator", op])
        blank[found.start():found.end()] = " " * len(found.group())
    for found in re.finditer(r"\+\+", "".join(blank)):
        tokens.append([found.start(), found.end(), "symbol", "++"])
        blank[found.start():found.end()] = "  "
    joined = "".join(blank)
    places = [found.start() for found in re.finditer(r"[\]\[,()/*?^=]", joined)]
    places += [found.start() for found in re.finditer(r"[-+][^.0-9]", joined)]
    for pattern in (r"[._0-9a-df-zA-DF-Z)] *[-+][.0-9]", r"[^.0-9][eE] *[-+][.0-9]"):
        # on the text with its operators: a sign after an operator is a number's (x1 ~~ +0.5*x1)
        places += [found.end() - 2 for found in re.finditer(pattern, with_ops)
                   if joined[found.end() - 2] in "+-"]
    for place in places:
        tokens.append([place, place + 1, "symbol", joined[place]])
        blank[place] = " "
    words = (("number", r"([ \n][-+][.0-9]|[ \n]\.[0-9]|[ \n][0-9])[-+.0-9eE]*"
                        r"|[ \n][-+]?Inf(?![_.0-9A-Za-z])"),
             ("identifier", r"[ \n](?:[_.]|[^\W\d_])[\w.]*"))
    for kind, pattern in words:  # the leading space or line break stands for the character before
        for found in re.finditer(pattern, " " + "".join(blank)):
            start, end = found.start(), found.end() - 1
            tokens.append([start, end, kind, text[start:end]])
            blank[start:end] = " " * (end - start)
    wrong = re.search(r"[^\"'\n ]", "".join(blank))
    if wrong:
        raise _syntax_error("unexpected character", text, wrong.start())
    tokens.sort(key=lambda token: token[0])
    for before, after in zip(tokens, tokens[1:]):
        if before[2] == "number" and after[2] == "identifier" and after[0] == before[1]:
            raise _syntax_error("identifier can not start with a digit", text, before[0])
    stripped = list(plain)  # relational statements without the + of a number (2.5E+0, ~~ +0.5):
    for token in tokens:  # the readers split their terms on +
        if token[2] == "number" and "+" in token[3]:
            for j in range(token[0], token[1]):
                stripped[j] = "" if stripped[j] == "+" else stripped[j]
    depth = 0
    for before, after in zip(tokens, tokens[1:]):
        depth += (after[3] == "[") - (after[3] == "]") if after[2] == "symbol" else 0
        if depth == 0 and after[2] in ("identifier", "number") and before[2] == "identifier":
            raise _syntax_error(f"unexpected '{after[3]}' after '{before[3]}': a name that "
                                f"contains spaces must be quoted (\"{before[3]} {after[3]}\"), and "
                                "two terms must be separated by an operator", text, after[0])
    # lav_parse_formula_numbers: which line breaks end a statement
    formulas, current = [], []
    for i, token in enumerate(tokens):
        if token[2] != "newline":
            current.append(token)
            continue
        if i + 1 < len(tokens) and tokens[i + 1][2] == "newline":
            continue
        previous = i - 1
        while previous >= 0 and tokens[previous][2] == "newline":
            previous -= 1
        if previous < 0 or i + 1 >= len(tokens):
            continue
        operators = ("symbol", "operator")
        if not any(tokens[j][3] == ";" for j in range(previous + 1, i + 1)) and (
                tokens[previous][2] in operators and tokens[previous][3] in _GOES_ON_AFTER
                or tokens[i + 1][2] in operators and tokens[i + 1][3] in _GOES_ON_BEFORE):
            continue
        if current:
            formulas.append(current)
        current = []
    if current:
        formulas.append(current)
    # lav_parse_formulas_open: the checks of each statement, one statement for each name on the left
    statements = []
    for formula in formulas:
        ops = [j for j, token in enumerate(formula) if token[2] == "operator"]
        if not ops:
            equal = any(token[2] == "symbol" and token[3] == "=" for token in formula)
            message = "formula without valid operator"
            message += ": unexpected '=' (did you mean '=='?)" if equal else ""
            raise _syntax_error(message, text, formula[0][0])
        opi, end = ops[0], formula[-1][1]

        def check_term(k0, k1):  # lav_parse_handle_formule: a term without * or ? is one element
            kinds = [(formula[j][2], formula[j][3]) for j in range(k0, k1 + 1)]
            if k1 > k0 and not {("symbol", "*"), ("symbol", "?"), ("operator", ":")} & set(kinds):
                raise _syntax_error("invalid formula right hand side", text, formula[k0][0])

        if formula[opi][3] not in _RELATIONAL or not any(token[3] == "+" for token in formula):
            source = plain  # constraints and definitions keep the text of their numbers
            if formula[opi][3] in _RELATIONAL:
                check_term(opi + 1, len(formula) - 1)
                source = stripped
            statements.append("".join(source[formula[0][0]:end]).strip())
            continue

        def pluses(first, last):
            depth, found = 0, []
            for j in range(first, last):
                depth += (formula[j][3] == "(") - (formula[j][3] == ")")
                if formula[j][3] == "+" and depth == 0:
                    found.append(j)
            return found

        left, right = pluses(0, opi) + [opi], pluses(opi + 1, len(formula)) + [len(formula)]
        for j, stop in enumerate(left):
            first = 0 if j == 0 else left[j - 1] + 1
            if stop - 1 < first:
                raise _syntax_error("empty term before '+' or the operator", text,
                                    formula[stop][0])
            for k, plus in enumerate(right):
                if plus == opi + 1:
                    continue
                k0, k1 = (opi + 1 if k == 0 else right[k - 1] + 1), plus - 1
                if k1 < k0:
                    raise _syntax_error("empty term: two consecutive '+', or a '+' without a term "
                                        "after it", text, formula[min(plus, len(formula) - 1)][0])
                if formula[opi][3] == "=~" and len(right) > 1 and k1 == k0 \
                        and formula[k0][2] == "number":
                    raise _syntax_error("a number on the right-hand side of =~ (a latent variable "
                                        "without indicators) can not be combined with indicators",
                                        text, formula[k0][0])
                check_term(k0, k1)
            name = "".join(plain[formula[first][0]:formula[stop - 1][1]]).strip()
            statements.append(f"{name} " + "".join(stripped[formula[opi][0]:end]).strip())
    return statements


def _parse_term(term):
    """One right-hand term "mod1 * mod2 * name": (name, fixed value, label, start value, freed by NA)."""
    parts = [part.strip() for part in term.split("*")]
    name, modifiers = parts[-1], parts[:-1]
    fixed = label = start = None
    free = False
    for modifier in modifiers:
        start_match = re.fullmatch(r"start\(\s*([-+0-9.eE]+)\s*\)", modifier)
        # a quoted label, also in label() or equal(): lavaan reads "a#b" or 'a;b' as the label
        quoted = re.fullmatch(r"([\"'])(.*)\1|(?:label|equal)\(\s*([\"'])(.*)\3\s*\)", modifier)
        if start_match:
            start = float(start_match.group(1))
        elif quoted:
            label = quoted.group(2) if quoted.group(1) else quoted.group(4)
        elif modifier.upper() == "NA":
            free = True
        elif re.fullmatch(r"[-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?", modifier):
            fixed = float(modifier)
        elif re.fullmatch(_NAME, modifier):
            label = modifier
        else:
            raise NotImplementedError(f"modifier {modifier!r} is not supported")
    if not re.fullmatch(_NAME, name):
        raise ValueError(f"invalid variable name {name!r}")
    return name, fixed, label, start, free


def _linear(expression):
    """A linear expression of labels and numbers as ({label: coefficient}, constant)."""
    coefficients, constant = {}, 0.0
    text = expression.replace(" ", "")
    if text and text[0] not in "+-":
        text = "+" + text
    for sign, body in re.findall(r"([+-])([^+-]+)", text):
        factor = -1.0 if sign == "-" else 1.0
        pieces = body.split("*")
        number, label = 1.0, None
        for piece in pieces:
            if re.fullmatch(r"[0-9.]+(?:[eE][0-9]+)?", piece):
                number *= float(piece)
            elif re.fullmatch(_NAME, piece) and label is None:
                label = piece
            else:
                raise NotImplementedError(f"constraint term {body!r} is not linear")
        if label is None:
            constant += factor * number
        else:
            coefficients[label] = coefficients.get(label, 0.0) + factor * number
    return coefficients, constant


def _observed_indicators(statements):
    """
    The observed indicators of a model, lavaan's ov.ind: the names on the right of =~ that are
    no factor (a factor measured by factors, a higher-order factor, has factors there), in the
    order of the syntax.

    Parameters:
    statements (list): the statements of parse_lavaan.

    Returns:
    list: The names of the observed indicators.

    Examples:
    >>> model = "F1 =~ x1 + x2 + x3; F2 =~ x4 + x5 + x6; H =~ F1 + F2"
    >>> _observed_indicators(parse_lavaan(model)[0])
    ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
    """
    latent = {s["lhs"] for s in statements if s["op"] == "=~"}
    return list(dict.fromkeys(s["rhs"] for s in statements
                              if s["op"] == "=~" and s["rhs"] not in latent))


def parse_lavaan(model):
    """
    lavaan model syntax as statements and linear equality constraints.

    Statements are dicts lhs, op ("=~", "~~", "~", "|"), rhs, fixed, label,
    start and free; a variable named twice on one left-hand side ("start(1)
    * x + a * x") is one parameter with all the modifiers. A defined
    parameter "name := expression" is a statement with op ":=", the name in
    lhs and the expression (without spaces, as lavaan's rhs) in rhs.
    Constraints "lhs == rhs" are linear: ({label: coefficient}, constant,
    lhs, rhs) meaning sum(coefficient * label) == constant, with the texts of
    the two sides without spaces (as lavaan's rows). lavaan's modifiers
    c(...) are read as in a fit without groups: c(0.7) is the value 0.7 and
    c(a) the label a, and two or more values stop with lavaan's error.

    Parameters:
    model (str): lavaan model syntax.

    Returns:
    tuple: The statements (list of dict) and the constraints (list of tuples).

    Examples:
    >>> parse_lavaan("F =~ x1 + a*x2 + a*x3; G =~ x4 + x5 + x6; G ~ b*F; twice := 2*b")
    >>> parse_lavaan("F =~ x1 + c(0.7)*x2 + c(a)*x3 + c(a)*x4; x1 | c(-0.6)*t1")
    """
    if re.search(r"(?<![\w.])c\(", model):  # one group's syntax, as lavaan's parameter table of one group
        from ._sem import _group_syntax
        model = _group_syntax(model, 1)[0]
    statements, constraints, index = [], [], {}
    for line in _lavaan_statements(model):
        if ":=" in line:
            name, expression = (part.strip() for part in line.split(":=", 1))
            if not re.fullmatch(_NAME, name):
                raise ValueError(f"invalid name of a defined parameter {name!r}")
            statements.append({"lhs": name, "op": ":=", "rhs": expression.replace(" ", ""),
                               "fixed": None, "label": "", "start": None, "free": False})
            continue
        if "==" in line:
            left, right = line.split("==", 1)
            a, ca = _linear(left)
            b, cb = _linear(right)
            coefficients = dict(a)
            for label, value in b.items():
                coefficients[label] = coefficients.get(label, 0.0) - value
            constraints.append((coefficients, cb - ca, left.replace(" ", ""),
                                right.replace(" ", "")))
            continue
        op = next((o for o in ("=~", "~~", "|", "~") if o in line), None)
        if op is None:
            raise ValueError(f"cannot read the model statement {line!r}")
        lhs, rhs = (part.strip() for part in line.split(op, 1))
        for term in rhs.split("+"):
            name, fixed, label, start, free = _parse_term(term.strip())
            key = (lhs, op, name)
            if op == "~~" and key not in index and (name, op, lhs) in index:
                key = (name, op, lhs)
            if key in index:
                row = statements[index[key]]
                row["fixed"] = fixed if fixed is not None else row["fixed"]
                row["label"] = label or row["label"]
                row["start"] = start if start is not None else row["start"]
                row["free"] = row["free"] or free
            else:
                index[key] = len(statements)
                statements.append({"lhs": lhs, "op": op, "rhs": name, "fixed": fixed, "label": label,
                                   "start": start, "free": free})
    return statements, constraints
# R's functions a defined parameter (:=) may use, with R's argument names (lavaan evaluates the
# expression in R)
_R_FUNCTIONS = {
    "exp": np.exp, "log": lambda x, base=np.e: np.log(x) / np.log(base), "sqrt": np.sqrt,
    "abs": np.abs, "log10": np.log10, "log2": np.log2, "log1p": np.log1p, "expm1": np.expm1,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos,
    "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh,
    "acosh": np.arccosh, "atanh": np.arctanh, "sign": np.sign, "floor": np.floor,
    "ceiling": np.ceil, "trunc": np.trunc,
    "pnorm": lambda q, mean=0.0, sd=1.0: scipy.stats.norm.cdf(q, mean, sd),
    "qnorm": lambda p, mean=0.0, sd=1.0: scipy.stats.norm.ppf(p, mean, sd),
    "dnorm": lambda x, mean=0.0, sd=1.0: scipy.stats.norm.pdf(x, mean, sd),
    "plogis": lambda q, location=0.0, scale=1.0: scipy.stats.logistic.cdf(q, location, scale),
    "qlogis": lambda p, location=0.0, scale=1.0: scipy.stats.logistic.ppf(p, location, scale),
    "dlogis": lambda x, location=0.0, scale=1.0: scipy.stats.logistic.pdf(x, location, scale)}
# the ones R computes for complex numbers too (abs gives the modulus, a real number), so that lavaan
# takes the derivatives of the definitions by its complex step
_R_COMPLEX = {"exp", "log", "sqrt", "abs", "log10", "log2", "sin", "cos", "tan", "asin", "acos",
              "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh"}
_R_TOKEN = re.compile(r"(?P<number>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?L?)"
                      r"|(?P<name>[A-Za-z.][A-Za-z0-9._]*)|(?P<other>\*\*|.)")


def _r_arithmetic(expression):
    """
    An R expression of a defined parameter (:=) as Python text: names (R's, with dots, as
    a.1) become _v["name"], R's functions (_R_FUNCTIONS) _f["name"], ^ a power, TRUE and FALSE
    Python's; named arguments (log(a, base = 2)) stay. lavaan's parser refuses %% and %/% there.

    Parameters:
    expression (str): the right-hand side of :=.

    Returns:
    str: Python text to evaluate with _v (the values of the names) and _f (_R_FUNCTIONS).

    Examples:
    >>> _r_arithmetic("a.1^2+log(b,2)")
    "_v['a.1']**2+_f['log'](_v['b'],2)"
    """
    tokens = [token for token in _R_TOKEN.finditer(expression) if not token.group(0).isspace()]
    pieces = []
    for k, token in enumerate(tokens):
        text = token.group(0)
        following = tokens[k + 1].group(0) if k + 1 < len(tokens) else ""
        after = tokens[k + 2].group(0) if k + 2 < len(tokens) else ""
        if token.group("number"):
            pieces.append(text.rstrip("L"))
        elif token.group("name") and following == "(":
            if text not in _R_FUNCTIONS:
                raise NotImplementedError(f"function {text}() is not supported in defined "
                                          "parameters (:=)")
            pieces.append(f"_f[{text!r}]")
        elif token.group("name") and following == "=" and after != "=":
            pieces.append(text)  # a named argument
        elif token.group("name") and text in ("TRUE", "FALSE"):
            pieces.append(text.capitalize())
        elif token.group("name"):
            pieces.append(f"_v[{text!r}]")
        else:
            pieces.append("**" if text == "^" else text)
    return "".join(pieces)
##########################################################################################
# DWLS / ULS STRUCTURAL MODEL OF ORDERED INDICATORS
##########################################################################################
# lavaan's lav_fit_catml_warn: why fitMeasures() gives no robust measures (OrdinalSEM._catml_check)
_CATML_WARNINGS = {
    "th": "The robust fit measures (eg cfi.robust, rmsea.robust) are not available (NA) for this model: they are "
          "based on the fit of the model to the polychoric correlations only, and this is no longer valid if the "
          "thresholds are restricted (eg equal across groups).",
    "scale": "The robust fit measures (eg cfi.robust, rmsea.robust) are not available (NA) for this model: they can "
             "not be computed (yet) if the scaling factors or the residual variances of the ordered indicators "
             "are free parameters."}


class OrdinalSEM:
    """
    Factor model of ordered indicators fitted as lavaan's WLSMV (diagonally
    weighted least squares) or ULSMV (unweighted least squares) estimator:
    least squares on the thresholds and polychoric correlations, robust
    standard errors with lavaan's observed-information bread, and the
    mean- and variance-adjusted (scaled and shifted) test statistic.
    Estimators "DWLS" and "ULS" give the same fit with lavaan's standard test
    only, "WLSM" and "ULSM" with the mean-adjusted (satorra.bentler) test.

    The model is lavaan syntax with factor loadings (=~), factors measured by
    factors (higher-order factors, whose loadings are lavaan's BETA),
    regressions among the factors (~), variances and covariances (~~), fixed
    values (1*x), free values (NA*x), labels (a*x, equal when shared), start
    values (start(1)*x), lavaan's modifiers of one group (c(0.7)*x, c(a)*x),
    linear equality constraints (a == b + c, a == -b, a == 1) and defined
    parameters (ind := a*b, R arithmetic with R's names and common functions,
    with lavaan's delta-method standard errors). With
    parameterization "delta" the variances of the ordered variables that the
    syntax gives are ignored, with lavaan's warning.
    auto=True adds lavaan::cfa()'s and sem()'s defaults (first loading fixed
    to 1, or factor (residual) variances fixed with std_lv; residual and
    factor variances; covariances among the exogenous factors and among the
    predicted factors that predict no other); auto=False is
    lavaan::lavaan(): only the thresholds, scales and fixed intercepts are
    added. With regressions the factors' covariance matrix is
    (I - B)^-1 Psi (I - B)^-T, and the standardized values, R squared
    (of the predicted factors too), factor scores and modification
    indices (with every regression and covariance among the factors that
    the model leaves out) follow lavaan's.

    lavaan's checks warn as lavaan's: before the fit, a covariance whose
    starting value implies a correlation above 1; after it, a model whose
    information matrix is singular (not identified: a factor with one or
    two indicators) has no standard errors (nor, with df above 0, scaled
    test statistics and the measures built on them), and negative residual
    variances or a latent covariance matrix that is not positive definite
    give lavaan's post-fit warnings.

    parameterization "delta" fixes the scale of every latent response at 1
    (residual variances are 1 minus the common variance); "theta" uses the
    residual variances (fixed at 1 by cfa defaults) and derives the scales.

    Known limit: a weakly identified theta model with an equality label (a*E2 + a*E3) is a flat optimum: est
    differ from lavaan's by about 3e-4 and se by 2e-3 (lavaan itself reports "solution has NOT been found"
    when its tolerance is tightened), so no tighter agreement is possible there.
    """

    def __init__(self, model, data, estimator="WLSMV", parameterization="delta", std_lv=False, auto=True):
        if parameterization not in ("delta", "theta"):
            raise ValueError('parameterization must be "delta" or "theta"')
        if estimator.upper() not in _ORDINAL_ESTIMATORS:
            raise ValueError('estimator must be "WLSMV", "ULSMV", "DWLS", "ULS", "WLSM" or "ULSM"')
        statements, constraints = parse_lavaan(model)
        # defined parameters (:=): functions of the labels, listed after the model's parameters
        self.definitions = [(s["lhs"], s["rhs"]) for s in statements if s["op"] == ":="]
        statements = [s for s in statements if s["op"] != ":="]
        latent = list(dict.fromkeys(s["lhs"] for s in statements if s["op"] == "=~"))
        covariates = [n for s in statements if s["op"] == "~" for n in (s["lhs"], s["rhs"])
                      if n not in latent]
        if covariates:
            # lavaan fits them with conditional.x (probit regressions as sample statistics):
            # not ported
            raise NotImplementedError("regressions with observed variables are not supported with "
                                      "ordered indicators (only regressions among latent "
                                      "variables): " + " ".join(dict.fromkeys(covariates)))
        # a factor measured by factors (a higher-order factor): its loadings are regressions of
        # those factors on it, in lavaan's BETA
        indicators = _observed_indicators(statements)
        names = list(dict.fromkeys(n for s in statements for n in (s["lhs"], s["rhs"]) if s["op"] != "|"))
        observed = list(dict.fromkeys(indicators + [n for n in names if n not in latent]))
        self.latent, self.observed = latent, observed
        self.estimator, self.parameterization, self.std_lv = estimator.upper(), parameterization, std_lv
        self.stats = OrdinalSampleStats(pd.DataFrame(data)[observed])
        self.n = self.stats.n
        self.data = pd.DataFrame(data)[observed]
        self.model_syntax = model
        self.p, self.m = len(observed), len(latent)
        self._ov = {v: i for i, v in enumerate(observed)}
        self._lv = {v: i for i, v in enumerate(latent)}
        self.table = self._table(statements, auto)
        self._start_check()
        self._check_definitions()
        self._constraints(constraints)
        self._start()
        self._estimate()
        self._post_check()

    def _start_check(self):
        """
        lavaan's lav_start_check_cov before the fit, for each covariance whose starting value is
        not 0, from the starting values of it and its two variances (lavaan's: the values the
        model fixes or gives with start(), else 0 for a covariance, 0.05 for the variance of a
        latent variable and 1 for that of a latent response). A variance of 0: a free covariance
        starts at 0 instead, with lavaan's warning, and a fixed one stops (ValueError), as
        lavaan's. Variances of opposite signs: R's "NaNs produced" and lavaan's warning, and the
        two variances start at 1 and the covariance at 0, as lavaan's, which changes the values
        of fixed ones too (a lavaan bug, copied); the covariances after it see these values. Else a
        warning when the covariance over the square root of the product of the variances is
        above 1 in absolute value (lavaan's change of the starting values there is not ported).

        Returns:
        list: The pairs of variables of the warnings of correlations above 1.
        """
        def start(row):
            if row["value"] is not None:
                return row["value"]
            if row["lhs"] != row["rhs"]:
                return 0.0
            return 0.05 if row["lhs"] in self._lv else 1.0

        rows = [row for row in self.table if row["op"] == "~~"]
        variance_rows = {row["lhs"]: row for row in rows if row["lhs"] == row["rhs"]}
        variances = {name: start(row) for name, row in variance_rows.items()}
        pairs = []
        for row in rows:
            value = start(row)
            if row["lhs"] == row["rhs"] or value == 0:
                continue
            first, second = variances.get(row["lhs"]), variances.get(row["rhs"])
            if first is None or second is None:
                continue
            involved = f"variables involved are: {row['lhs']} {row['rhs']}"
            if first == 0 or second == 0:
                if not row["free"]:
                    raise ValueError("please provide better fixed values for (co)variances; "
                                     + involved)
                warnings.warn("non-zero covariance element set to zero, due to fixed-to-zero "
                              "variances " + involved)
                row["start"] = 0.0
                continue
            if first * second < 0:  # R's sqrt() of a negative number
                warnings.warn("NaNs produced")
                warnings.warn("starting values imply NaN for a correlation value; " + involved)
                # lavaan changes its starting values in place, so the covariances after this one
                # see the new variances; it changes them for fixed rows too, which then take
                # these values (a lavaan bug, copied)
                for name in (row["lhs"], row["rhs"]):
                    variances[name] = 1.0
                    variance_rows[name]["start" if variance_rows[name]["free"] else "value"] = 1.0
                row["start" if row["free"] else "value"] = 0.0
                continue
            correlation = abs(value / np.sqrt(first * second))
            if correlation > 1:
                warnings.warn("starting values imply a correlation larger than 1; " + involved)
                pairs.append((row["lhs"], row["rhs"]))
        return pairs

    def _post_check(self):
        """
        lavaan's lav_object_post_check after a fit: warnings for negative residual variances of the
        latent responses ("ov variances") and of the factors, then for a latent covariance matrix
        (VETA) or Psi that is not positive semidefinite (an eigenvalue below -eps^(3/4) times the
        largest).

        Returns:
        bool: True when no check warned.
        """
        self._derived_values()
        mats = self._model_matrices()

        def semidefinite(matrix):
            eigen = np.linalg.eigvalsh(matrix)[::-1]
            return not np.any(eigen < -np.finfo(float).eps ** 0.75 * max(1.0, abs(eigen[0])))

        variances = [(row["lhs"] in self._lv, row["value"]) for row in self.table
                     if row["op"] == "~~" and row["lhs"] == row["rhs"]]
        ov_ok = not any(value < 0 for is_lv, value in variances if not is_lv)
        lv_ok = not any(value < 0 for is_lv, value in variances if is_lv)
        if not ov_ok:
            warnings.warn("some estimated ov variances are negative")
        if not lv_ok:
            warnings.warn("some estimated lv variances are negative")
        ok = ov_ok and lv_ok
        if lv_ok and self.m > 0:
            if not semidefinite(mats["phi"]):
                warnings.warn('covariance matrix of latent variables is not positive definite; use '
                              'lavInspect(fit, "cov.lv") to investigate.')
                ok = False
            elif ov_ok and not semidefinite(mats["psi"]):
                warnings.warn("the covariance matrix of the residuals in the structural part of "
                              "the model (psi) is not positive definite; use "
                              'lavInspect(fit, "est")$psi to investigate.')
                ok = False
        return ok

    # ------------------------------------------------------------------ parameter table
    def _table(self, statements, auto):
        # lavaan's lav_model_pt: with parameterization "delta" the variances of the ordered variables
        # are no parameters (each latent response has variance 1), so a variance the syntax gives is
        # ignored, with a warning
        ignored = [s["lhs"] for s in statements if self.parameterization == "delta" and s["op"] == "~~"
                   and s["lhs"] == s["rhs"] and s["lhs"] in self._ov]
        if ignored:
            warnings.warn('variances of ordered variables are ignored when parameterization = "Delta"; '
                          'please remove them from the model syntax or use parameterization = "Theta"; '
                          f"variables involved are: {' '.join(ignored)}")
        table = []
        seen_factor = set()
        for s in statements:
            fixed = s["fixed"]
            if auto and s["op"] == "=~" and s["lhs"] not in seen_factor:
                seen_factor.add(s["lhs"])
                if fixed is None and not s["free"] and not self.std_lv:
                    fixed = 1.0
            if s["op"] == "~~" and s["lhs"] == s["rhs"] and s["lhs"] in ignored:
                fixed = 1.0  # as lavaan's own row of the variance
            table.append({"lhs": s["lhs"], "op": s["op"], "rhs": s["rhs"], "label": s["label"] or "",
                          "free": fixed is None, "value": fixed if fixed is not None else s["start"],
                          "start": s["start"], "user": True})
        existing = {(r["lhs"], r["op"], r["rhs"]) for r in table} | \
                   {(r["rhs"], r["op"], r["lhs"]) for r in table if r["op"] == "~~"}
        user_thresholds = {(r["lhs"], r["rhs"]) for r in table if r["op"] == "|"}
        thresholds = []
        for variable in self.stats.variables:
            for k in range(variable.n_thresholds):
                if (variable.name, f"t{k + 1}") not in user_thresholds:
                    thresholds.append({"lhs": variable.name, "op": "|", "rhs": f"t{k + 1}", "label": "",
                                       "free": True, "value": None, "start": None, "user": False})
        auto_rows = []
        if auto:
            for name in self.observed:
                if (name, "~~", name) not in existing:
                    auto_rows.append({"lhs": name, "op": "~~", "rhs": name, "label": "", "free": False,
                                      "value": 1.0, "start": None, "user": False})
            for name in self.latent:
                if (name, "~~", name) not in existing:
                    auto_rows.append({"lhs": name, "op": "~~", "rhs": name, "label": "", "free": not self.std_lv,
                                      "value": 1.0 if self.std_lv else None, "start": None, "user": False})
            # lavaan's auto.cov.lv.x and auto.cov.y: covariances among the exogenous latent
            # variables (never on the left of ~ nor the indicator of a higher-order factor),
            # then among the endogenous ones that predict no other (lv.y)
            eqs_y = {s["lhs"] for s in statements if s["op"] == "~"}
            eqs_x = {s["rhs"] for s in statements if s["op"] == "~"}
            v_ind = {s["rhs"] for s in statements if s["op"] == "=~"}
            lv_x = [v for v in self.latent if v not in eqs_y and v not in v_ind]
            lv_y = [v for v in self.latent if v in eqs_y and v not in eqs_x and v not in v_ind]
            for names in (lv_x, lv_y):
                for k, a in enumerate(names):
                    for b in names[k + 1:]:
                        if (a, "~~", b) not in existing:
                            auto_rows.append({"lhs": a, "op": "~~", "rhs": b, "label": "",
                                              "free": True, "value": None, "start": None,
                                              "user": False})
            table = table + thresholds + auto_rows
        else:
            table = table + thresholds
        for name in self.observed:
            table.append({"lhs": name, "op": "~*~", "rhs": name, "label": "", "free": False, "value": 1.0,
                          "start": None, "user": False})
        for name in self.observed + self.latent:
            table.append({"lhs": name, "op": "~1", "rhs": "", "label": "", "free": False, "value": 0.0,
                          "start": None, "user": False})
        return table

    def _constraints(self, constraints):
        """Free parameters (labels shared) and the reparameterization slots = p0 + K theta of the constraints."""
        slots, keys = [], {}
        for k, row in enumerate(self.table):
            if not row["free"]:
                row["slot"] = None
                continue
            key = row["label"] or f"#{k}"
            if key not in keys:
                keys[key] = len(slots)
                slots.append(key)
            row["slot"] = keys[key]
        self.slots = slots
        n_slots = len(slots)
        # the user's equality constraints, which parameterEstimates(remove.eq = FALSE) lists
        self.equalities = [(lhs, rhs, coefficients, constant)
                           for coefficients, constant, lhs, rhs in constraints]
        if constraints:
            a = np.zeros((len(constraints), n_slots))
            c = np.zeros(len(constraints))
            for i, (coefficients, constant, _, _) in enumerate(constraints):
                for label, value in coefficients.items():
                    if label not in keys:
                        raise ValueError(f"constraint on unknown label {label!r}")
                    a[i, keys[label]] += value
                c[i] = constant
            u, singular, vt = np.linalg.svd(a)
            rank = int(np.sum(singular > 1e-10 * max(singular.max(), 1)))
            self._p0 = np.linalg.pinv(a) @ c
            self._k = vt[rank:].T
            self._rank = rank
        else:
            self._p0 = np.zeros(n_slots)
            self._k = np.eye(n_slots)
            self._rank = 0
        self.npar = n_slots - self._rank

    def _slots_from_theta(self, theta):
        return self._p0 + self._k @ theta

    def _set(self, theta):
        values = self._slots_from_theta(theta)
        for row in self.table:
            if row["slot"] is not None:
                row["value"] = values[row["slot"]]
        return values

    # ------------------------------------------------------------------ model
    @staticmethod
    def _latent_covariance(psi, beta=None):
        """
        The covariance matrix of the latent variables, lavaan's VETA: (I - B)^-1 Psi (I - B)^-T with
        the regressions among them in B (rows: the outcomes); Psi itself without regressions.

        Parameters:
        psi (numpy.ndarray): (residual) variances and covariances of the latent variables.
        beta (numpy.ndarray, optional): regression coefficients, B[i, j] of latent i on latent j.

        Returns:
        numpy.ndarray: The latent covariance matrix.

        Examples:
        >>> OrdinalSEM._latent_covariance(np.diag([1.0, 0.5]), np.array([[0.0, 0.0], [0.5, 0.0]]))
        """
        if beta is None or not beta.any():
            return psi
        inverse = np.linalg.inv(np.eye(len(psi)) - beta)
        return inverse @ psi @ inverse.T

    def _model_matrices(self, theta=None):
        """
        The model matrices at theta (or at the current values): lam (loadings), psi (latent
        (residual) covariances), beta (regressions among the latent variables), phi (the latent
        covariance matrix), resid (residual covariances of the latent responses), tau (thresholds)
        and scale.
        """
        if theta is not None:
            self._set(theta)
        lam = np.zeros((self.p, self.m))
        psi = np.zeros((self.m, self.m))
        beta = np.zeros((self.m, self.m))
        resid = np.zeros((self.p, self.p))
        tau = {}
        for row in self.table:
            op, lhs, rhs, value = row["op"], row["lhs"], row["rhs"], row["value"]
            if op == "=~" and rhs in self._lv:  # a higher-order loading: lavaan's BETA
                beta[self._lv[rhs], self._lv[lhs]] = value
            elif op == "=~":
                lam[self._ov[rhs], self._lv[lhs]] = value
            elif op == "|":
                tau[(lhs, rhs)] = value
            elif op == "~":
                beta[self._lv[lhs], self._lv[rhs]] = value
            elif op == "~~" and lhs in self._lv:
                psi[self._lv[lhs], self._lv[rhs]] = psi[self._lv[rhs], self._lv[lhs]] = value
            elif op == "~~":
                resid[self._ov[lhs], self._ov[rhs]] = resid[self._ov[rhs], self._ov[lhs]] = value
        phi = self._latent_covariance(psi, beta)
        common = lam @ phi @ lam.T
        if self.parameterization == "delta":
            np.fill_diagonal(resid, 1 - np.diag(common))
            scale = np.ones(self.p)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                scale = 1 / np.sqrt(np.diag(common + resid))
        return {"lam": lam, "psi": psi, "beta": beta, "phi": phi, "resid": resid, "tau": tau,
                "scale": scale}

    def _matrices(self, theta=None):
        """lam, psi, resid, tau and scale of _model_matrices (psi: the parameters, not phi)."""
        mats = self._model_matrices(theta)
        return mats["lam"], mats["psi"], mats["resid"], mats["tau"], mats["scale"]

    def implied(self, theta=None):
        """Model thresholds and correlations of the latent responses, in the order of the sample statistics."""
        mats = self._model_matrices(theta)
        lam, phi, resid = mats["lam"], mats["phi"], mats["resid"]
        tau, scale = mats["tau"], mats["scale"]
        correlations = np.outer(scale, scale) * (lam @ phi @ lam.T + resid)
        thresholds = np.array([tau[(v.name, f"t{k + 1}")] * scale[i]
                               for i, v in enumerate(self.stats.variables) for k in range(v.n_thresholds)])
        return np.concatenate([thresholds, [correlations[i, j] for i, j in self.stats.pairs]])

    def _jacobian(self, theta):
        """d implied / d theta by central differences."""
        theta = np.asarray(theta, dtype=float)
        columns = []
        for k in range(len(theta)):
            step = 1e-6 * max(1.0, abs(theta[k]))
            up, down = theta.copy(), theta.copy()
            up[k] += step
            down[k] -= step
            columns.append((self.implied(up) - self.implied(down)) / (2 * step))
        self._set(theta)
        return np.column_stack(columns)

    @property
    def weights(self):
        """DWLS weights 1 / diag(Gamma) for WLSMV (DWLS, WLSM), ones for ULSMV (ULS, ULSM)."""
        if self.estimator.startswith("U"):
            return np.ones(len(self.stats.vector))
        return self.stats.wls_v

    def _objective(self, theta):
        residual = self.stats.vector - self.implied(theta)
        return float(np.sum(self.weights * residual ** 2))

    # ------------------------------------------------------------------ estimation
    def _start(self):
        """Start values: start() where given, the sample thresholds, 0.5 (with the sign of the correlation to
        the factor's first indicator) for loadings, 1 for variances and 0 for covariances."""
        r = self.stats.cor
        marker = {}
        for row in self.table:
            if row["op"] == "=~" and row["lhs"] not in marker:
                marker[row["lhs"]] = row["rhs"]
        th_index = {name: k for k, name in enumerate(self.stats.th_names)}
        values = np.zeros(len(self.slots))
        for row in self.table:
            if row["slot"] is None:
                continue
            if row["start"] is not None:
                value = row["start"]
            elif row["op"] == "|":
                value = self.stats.th[th_index[f"{row['lhs']}|{row['rhs']}"]]
            elif row["op"] == "=~" and (row["rhs"] in self._lv or marker[row["lhs"]] in self._lv):
                # a higher-order loading, or any loading of a factor whose first indicator is a
                # factor (H =~ F1 + F2 + x7): lavaan starts it at 0.7
                value = 1.0 if row["rhs"] == marker[row["lhs"]] else 0.7
            elif row["op"] == "=~":
                first = marker[row["lhs"]]
                value = 0.5 * (np.sign(r[self._ov[row["rhs"]], self._ov[first]]) or 1.0) \
                    if row["rhs"] != first else 1.0
            elif row["op"] == "~~" and row["lhs"] == row["rhs"]:
                value = 1.0
            else:
                value = 0.0
            values[row["slot"]] = value
        theta = self._k.T @ (values - self._p0)
        self._set(theta)
        self._theta_start = theta

    def _estimate(self, tol=1e-12, max_iter=1000):
        theta = self._theta_start.copy()
        w = self.weights
        s = self.stats.vector
        value = self._objective(theta)
        self.converged = False
        for _ in range(max_iter):
            jac = self._jacobian(theta)
            residual = s - self.implied(theta)
            step = np.linalg.lstsq(jac.T @ (w[:, None] * jac), jac.T @ (w * residual), rcond=None)[0]
            factor = 1.0
            while True:
                candidate = theta + factor * step
                new_value = self._objective(candidate)
                if np.isfinite(new_value) and new_value <= value or factor < 1e-10:
                    break
                factor /= 2
            if not np.isfinite(new_value) or new_value > value:
                break
            small = np.max(np.abs(candidate - theta)) < tol or abs(value - new_value) <= 1e-16 * max(1, value)
            theta, value = candidate, new_value
            if small:
                self.converged = True
                break
        self._set(theta)
        self.theta = theta
        self.fdwls = value
        n = self.n
        # lavaan's least squares objective is fx = (N - 1) / N * F / 2, its test statistic 2 N fx = (N - 1) F
        self.fmin = 0.5 * (n - 1) / n * value
        jac_theta = self._jacobian(theta)
        self._jac = jac_theta
        weighted = w[:, None] * jac_theta
        self.information_expected = jac_theta.T @ weighted
        # lavaan 0.7's WLSMV/ULSMV bread is the observed information, the Hessian of fx
        residual = s - self.implied(theta)
        hessian = jac_theta.T @ weighted - self._second_derivative_term(theta, w * residual)
        self.information_observed = (n - 1) / n * hessian
        bread = np.linalg.pinv(self.information_observed)
        meat = weighted.T @ self.stats.nacov @ weighted
        vcov_theta = bread @ meat @ bread / (n - 1)
        self.vcov = self._k @ vcov_theta @ self._k.T
        # a model that is not identified (a factor with one or two indicators): the information
        # matrix is singular (up to the noise of the numerical derivatives, 1e-17 of its largest
        # eigenvalue). Identified models can come close: 4e-10 for a second-order factor with
        # std_lv whose first factor has almost no residual variance (lavaan's solve() inverts it)
        eigen = np.linalg.eigvalsh(self.information_expected) if len(theta) else np.ones(1)
        self.identified = bool(eigen.min() > 1e-13 * abs(eigen.max()))
        if not self.identified:
            # lavaan's warning when it cannot invert the information matrix; its standard errors
            # are NA. Where lavaan's numerical inverse goes through it warns that the vcov is not
            # positive definite
            warnings.warn("Could not compute standard errors! The information matrix could not be "
                          "inverted. This may be a symptom that the model is not identified.")
            self.vcov = np.full_like(self.vcov, np.nan)
            # with df > 0 lavaan's scaled tests (lav_test_sb) need the inverse too: they are NA
            # (fit_measures), with this warning; DWLS and ULS have the standard test only
            if len(self.stats.vector) > self.npar and self.estimator not in ("DWLS", "ULS"):
                warnings.warn("could not invert information matrix needed for robust test "
                              "statistic")

    def _second_derivative_term(self, theta, weights):
        """sum_k weights_k d2 implied_k / d theta d theta' by central differences."""
        theta = np.asarray(theta, dtype=float)
        k = len(theta)
        steps = 1e-4 * np.maximum(1.0, np.abs(theta))
        result = np.zeros((k, k))
        base = weights @ self.implied(theta)

        def f(delta):
            return weights @ self.implied(theta + delta)

        unit = np.eye(k) * steps
        for i in range(k):
            result[i, i] = (f(unit[i]) - 2 * base + f(-unit[i])) / steps[i] ** 2
            for j in range(i + 1, k):
                value = f(unit[i] + unit[j]) - f(unit[i] - unit[j]) - f(-unit[i] + unit[j]) + f(-unit[i] - unit[j])
                result[i, j] = result[j, i] = value / (4 * steps[i] * steps[j])
        self._set(theta)
        return result

    # ------------------------------------------------------------------ results
    @staticmethod
    def _scaled_shifted(jac, w, gamma, df):
        """lavaan's scaled.shifted constants a (1 / scaling factor) and b (shift) for a model's Jacobian."""
        u = np.diag(w)
        if jac is not None and jac.size:
            weighted = w[:, None] * jac
            u = u - weighted @ np.linalg.pinv(jac.T @ weighted) @ weighted.T
        ug = u @ gamma
        trace1, trace2 = np.trace(ug), np.sum(ug * ug.T)
        a = np.sqrt(df / trace2)
        return a, df - a * trace1

    @staticmethod
    def _satorra_bentler(jac, w, gamma, df):
        """lavaan's satorra.bentler scaling factor tr(U Gamma) / df (WLSM, ULSM)."""
        u = np.diag(w)
        if jac is not None and jac.size:
            weighted = w[:, None] * jac
            u = u - weighted @ np.linalg.pinv(jac.T @ weighted) @ weighted.T
        return np.trace(u @ gamma) / df

    def _derived_values(self):
        """Fill in the residual variances (delta) and scales (theta) lavaan reports but does not estimate."""
        lam, psi, resid, tau, scale = self._matrices()
        for row in self.table:
            if row["op"] == "~~" and row["lhs"] in self._ov and row["lhs"] == row["rhs"] \
                    and self.parameterization == "delta":
                row["value"] = resid[self._ov[row["lhs"]], self._ov[row["lhs"]]]
            elif row["op"] == "~*~":
                row["value"] = scale[self._ov[row["lhs"]]]

    def _standardized(self):
        """std.lv and std.all of every row of the parameter table."""
        mats = self._model_matrices()
        lam, phi, resid = mats["lam"], mats["phi"], mats["resid"]
        # the standard deviations of the latent variables and responses implied by the model
        # (lavaan's VETA and Sigma); a variance of a latent variable is divided by them
        sd_lv = np.sqrt(np.diag(phi))
        sd_ov = np.sqrt(np.diag(lam @ phi @ lam.T + resid))
        std_lv, std_all = [], []
        for row in self.table:
            op, lhs, rhs, value = row["op"], row["lhs"], row["rhs"], row["value"]
            if op == "=~" and rhs in self._lv:  # a higher-order loading: both factors standardized
                standardized = value * sd_lv[self._lv[lhs]] / sd_lv[self._lv[rhs]]
                std_lv.append(standardized)
                std_all.append(standardized)
            elif op == "=~":
                lv_value = value * sd_lv[self._lv[lhs]]
                std_lv.append(lv_value)
                std_all.append(lv_value / sd_ov[self._ov[rhs]])
            elif op == "~":  # a regression among latent variables: the same in std.lv and std.all
                standardized = value * sd_lv[self._lv[rhs]] / sd_lv[self._lv[lhs]]
                std_lv.append(standardized)
                std_all.append(standardized)
            elif op == "|":
                std_lv.append(value)
                std_all.append(value / sd_ov[self._ov[lhs]])
            elif op == "~~" and lhs in self._lv:
                i, j = self._lv[lhs], self._lv[rhs]
                # lavaan's cov.std: a (residual) covariance over the (residual) standard
                # deviations, the square roots of Psi's diagonal (the same as VETA's without
                # regressions), of its absolute values as lavaan's (a negative variance)
                psi = mats["psi"]
                if i == j:
                    scaled = value / (sd_lv[i] * sd_lv[j])
                else:
                    scaled = value / np.sqrt(abs(psi[i, i]) * abs(psi[j, j]))
                std_lv.append(scaled)
                std_all.append(scaled)
            elif op == "~~":
                i, j = self._ov[lhs], self._ov[rhs]
                std_lv.append(value)
                if i == j:
                    std_all.append(value / sd_ov[i] ** 2)
                else:  # lavaan: a residual covariance over the residual standard deviations
                    std_all.append(value / np.sqrt(resid[i, i] * resid[j, j]))
            elif op == "~1":
                std_lv.append(value)
                std_all.append(value)
            else:
                std_lv.append(value)
                std_all.append(1.0)
        return std_lv, std_all

    def parameter_estimates(self, level=0.95, standardized=True, remove_eq=True, rsquare=False):
        """
        lavaan's parameterEstimates(): lhs, op, rhs, label (when the model has labels), est, se, z, pvalue,
        ci.lower, ci.upper and, with standardized, std.lv and std.all. With rsquare=True (rwf's report_cfa)
        the R squared rows (op "r2") follow, and the exo column (0 everywhere: no fixed.x) comes after rhs
        (or label), as lavaan's. With remove_eq=False (lavaan's remove.eq = FALSE, as rwf's
        report_cfa) the model's equality constraints (==) come after the parameters, among the
        definitions (:=) in the order of the syntax, as lavaan's: est is lhs - rhs (0 when the
        constraint holds), se 0, z and pvalue NaN, and std.lv and std.all are lhs - rhs at the
        standardized values of the labels, as lavaan's. Equal labels give no rows (lavaan's own
        == rows of them are hidden).
        """
        self._derived_values()
        # lavaan's lav_model_vcov_se: a negative variance (from rounding) gives NA
        variances = np.diag(self.vcov)
        se_slot = np.sqrt(np.where(variances < 0, np.nan, variances))
        z_crit = scipy.stats.norm.ppf(1 - (1 - level) / 2)
        rows = []
        for row in self.table:
            value = row["value"]
            error = se_slot[row["slot"]] if row["slot"] is not None else 0.0
            error = 0.0 if error < 1e-12 else error
            z = value / error if error > 0 else np.nan
            rows.append({"lhs": row["lhs"], "op": row["op"], "rhs": row["rhs"], "label": row["label"], "est": value,
                         "se": error, "z": z, "pvalue": 2 * scipy.stats.norm.sf(abs(z)) if error > 0 else np.nan,
                         "ci.lower": value - z_crit * error, "ci.upper": value + z_crit * error})
        equalities = [] if remove_eq else self.equalities

        def difference(label_values, coefficients, constant):
            return sum(c * label_values[label] for label, c in coefficients.items()) - constant

        values = self._label_values()
        for lhs, rhs, coefficients, constant in equalities:
            est = difference(values, coefficients, constant)
            rows.append({"lhs": lhs, "op": "==", "rhs": rhs, "label": "", "est": est, "se": 0.0,
                         "z": np.nan, "pvalue": np.nan, "ci.lower": est, "ci.upper": est})
        defined = self._defined_rows(z_crit)
        table = pd.DataFrame(rows + defined)
        if not table["label"].astype(bool).any():
            table = table.drop(columns="label")
        if standardized:
            std_lv, std_all = self._standardized()
            for per_row in (std_lv, std_all):
                labels = self._label_values(per_row[:len(self.table)])
                per_row += [difference(labels, coefficients, constant)
                            for _, _, coefficients, constant in equalities]
            if defined:  # lavaan: the definitions at the standardized values of the labels
                std_lv = std_lv + self._defined_values(self._label_values(std_lv))
                std_all = std_all + self._defined_values(self._label_values(std_all))
            table["std.lv"], table["std.all"] = std_lv, std_all
        if equalities and defined:  # lavaan's table: the == and := rows in the order of the syntax
            table = table.iloc[self._constraint_rows_order()]
            table = table.reset_index(drop=True)
        if rsquare:
            r2 = self.rsquare()
            extra = pd.DataFrame({"lhs": list(r2), "op": "r2", "rhs": list(r2), "est": list(r2.values())})
            if "label" in table.columns:
                extra["label"] = ""
            table = pd.concat([table, extra], ignore_index=True)
            after = "label" if "label" in table.columns else "rhs"
            table.insert(table.columns.get_loc(after) + 1, "exo", 0)
        return table

    def _constraint_rows_order(self):
        """
        The order of the rows of parameter_estimates(remove_eq=False) without its R squared rows:
        the parameters, then the == rows and the := rows in the order of the syntax, as lavaan's
        parameter table. parameter_estimates gives the == rows before the := rows; this is the
        position of each of its rows in lavaan's order. The statements are lavaan's, as parse_lavaan
        reads them, so an == or := in a comment counts for nothing.

        Returns:
        list: The row numbers of parameter_estimates in lavaan's order.

        Examples:
        >>> rng = np.random.default_rng(1)
        >>> latent = rng.normal(size=400)
        >>> data = pd.DataFrame({f"x{i}": np.digitize(0.8 * latent + rng.normal(scale=0.6, size=400),
        ...                                           [-0.5, 0.5]) for i in range(1, 7)})
        >>> fit = OrdinalSEM("F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6; d := a*b; a == b", data)
        >>> fit._constraint_rows_order()[-2:]
        [39, 38]
        """
        n_parameters, n_equalities = len(self.table), len(self.equalities)
        kinds = []
        for line in _lavaan_statements(self.model_syntax):  # the statements, as parse_lavaan's
            if ":=" in line or "==" in line:
                kinds.append(":=" if ":=" in line else "==")
        order = list(range(n_parameters))
        if kinds.count("==") != n_equalities or kinds.count(":=") != len(self.definitions):
            return order + list(range(n_parameters, n_parameters + len(kinds)))
        equality, definition = n_parameters, n_parameters + n_equalities
        for kind in kinds:
            if kind == "==":
                order.append(equality)
                equality += 1
            else:
                order.append(definition)
                definition += 1
        return order

    def _label_values(self, per_row=None):
        """
        The value of each label: of the first row of the parameter table that has it, from per_row
        (a value for every row of the table, such as std.lv) or from the estimates.

        Parameters:
        per_row (list, optional): one value per row of the table. Defaults to the estimates.

        Returns:
        dict: {label: value}.
        """
        result = {}
        for k, row in enumerate(self.table):
            if row["label"] and row["label"] not in result:
                result[row["label"]] = row["value"] if per_row is None else per_row[k]
        return result

    def _check_definitions(self):
        """
        lavaan's checks of the defined parameters (lav_pt_con_def) before the fit, which stop
        (ValueError) for definitions that use one another in a circle, for names that are no label
        of the model and for labels of fixed parameters; sets the order in which the definitions
        are computed: each after the ones it uses, wherever the model gives it (lavaan sorts
        them).

        Returns:
        list: The definitions (name, expression) in the order they are computed.
        """
        defined = [name for name, _ in self.definitions]
        # the names an expression uses (R's all.vars): not the functions (a name before "("), nor
        # numbers such as .5 or the e of 1e5
        # numbers such as .5 or the e of 1e5, nor named arguments (base = 2), TRUE or FALSE
        token = r"(?<![A-Za-z0-9_.])(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9_.]*(?![A-Za-z0-9_.(]|=(?!=))"
        uses = {name: [n for n in dict.fromkeys(re.findall(token, expression))
                       if n not in ("TRUE", "FALSE")]
                for name, expression in self.definitions}
        order, done = [], set()
        while len(order) < len(self.definitions):
            ready = [(name, expression) for name, expression in self.definitions
                     if name not in done and all(n in done for n in uses[name] if n in defined)]
            if not ready:
                name, expression = next((n, e) for n, e in self.definitions if n not in done)
                waiting = " ".join(f'"{n}"' for n in uses[name] if n in defined and n not in done)
                raise ValueError(f"defined parameter `{name}' in `{name} := {expression}' refers "
                                 f"to parameter(s) that are not (yet) defined: {waiting}")
            order.append(ready[0])
            done.add(ready[0][0])
        first = {}  # the first row of each label, as lavaan's match()
        for row in self.table:
            if row["label"] and row["label"] not in first:
                first[row["label"]] = row
        labels = list(dict.fromkeys(n for name in defined for n in uses[name] if n not in defined))
        unknown = [n for n in labels if n not in first]
        if unknown:
            raise ValueError("unknown label(s) in variable definition(s): "
                             + " ".join(f'"{n}"' for n in unknown))
        fixed = [n for n in labels if not first[n]["free"]]
        if fixed:
            raise ValueError("non-free parameter(s) in variable definition(s): "
                             + " ".join(f'"{n}"' for n in fixed))
        self._definition_order = order
        return order

    def _defined_values(self, labels, as_float=True):
        """
        The values of the defined parameters (:=) for the given values of the labels, in the order
        of the model; a definition may use the others, wherever the model gives them (they are
        computed in the order of _check_definitions). The expressions are R arithmetic with R's
        names (a.1) and common functions (_R_FUNCTIONS), read by _r_arithmetic.

        Parameters:
        labels (dict): {label: value}.
        as_float (bool): False keeps the values as they come (complex for complex labels).

        Returns:
        list: One value per definition (Inf for NaN, as lavaan's def.function).
        """
        known = dict(labels)
        namespace = {"__builtins__": {}, "_v": known, "_f": _R_FUNCTIONS}
        values = {}
        with np.errstate(all="ignore"):  # R gives NaN (log(-1)) without stopping
            for name, expression in self._definition_order:
                # the user's model syntax, without builtins
                value = eval(_r_arithmetic(expression), namespace)  # noqa: S307
                known[name] = values[name] = float(value) if as_float else value
        # lavaan's def.function: a NaN definition is Inf (the definitions after it see NaN)
        return [np.inf if np.isnan(values[name]) else values[name] for name, _ in self.definitions]

    def _defined_rows(self, z_crit):
        """
        The := rows of parameter_estimates, as lavaan's: est from the estimates of the labels, se
        by the delta method (the Jacobian of the definitions over the free parameters times their
        covariance matrix; NaN for a negative variance), z, pvalue and the confidence interval with
        the critical value z_crit. The Jacobian is lavaan's (lav_func_jacobian_complex): the
        complex step when R can compute every function of the definitions for complex numbers and
        one of them gives a complex number (the derivative of abs() then counts as 0, as lavaan's),
        else central differences.

        Parameters:
        z_crit (float): the normal quantile of the confidence intervals.

        Returns:
        list: One dict per definition (lhs, op, rhs, label, est, se, z, pvalue, ci.lower, ci.upper).
        """
        if not self.definitions:
            return []
        slots = self._slots_from_theta(self.theta)

        def at(slot_values, as_float=True):
            labels = {}
            for row in self.table:
                if row["label"] and row["label"] not in labels:
                    free = row["slot"] is not None
                    labels[row["label"]] = slot_values[row["slot"]] if free else row["value"]
            return self._defined_values(labels, as_float=as_float)

        estimates = np.array(at(slots))
        jacobian = np.zeros((len(estimates), len(slots)))
        functions = {f for _, expression in self.definitions
                     for f in re.findall(r"([A-Za-z.][A-Za-z0-9._]*)\(", expression)}
        complex_step = functions <= _R_COMPLEX and \
            any(np.iscomplexobj(value) for value in at(slots * 1j, as_float=False))
        eps = np.finfo(float).eps
        for k in range(len(slots)):
            if complex_step:  # lavaan: Im f(x + i h) / h, h = max(eps, |eps x|)
                step = max(eps, abs(eps * slots[k]))
                step = (slots[k] + step) - slots[k]
                shifted = slots.astype(complex)
                shifted[k] += 1j * step
                values = np.array(at(shifted, as_float=False), dtype=complex)
                jacobian[:, k] = np.imag(values) / step
                continue
            step = 1e-6 * max(1.0, abs(slots[k]))
            up, down = slots.copy(), slots.copy()
            up[k] += step
            down[k] -= step
            jacobian[:, k] = (np.array(at(up)) - np.array(at(down))) / (2 * step)
        # lavaan's lav_model_vcov_se: a negative variance (from rounding) gives NA
        variances = np.diag(jacobian @ self.vcov @ jacobian.T)
        errors = np.sqrt(np.where(variances < 0, np.nan, variances))
        rows = []
        for (name, expression), value, error in zip(self.definitions, estimates, errors):
            z = value / error if error > 0 else np.nan  # NaN for a NaN error too
            rows.append({"lhs": name, "op": ":=", "rhs": expression, "label": name, "est": value,
                         "se": error, "z": z,
                         "pvalue": 2 * scipy.stats.norm.sf(abs(z)) if error > 0 else np.nan,
                         "ci.lower": value - z_crit * error, "ci.upper": value + z_crit * error})
        return rows

    def rsquare(self):
        """
        lavaan's inspect(fit, "rsquare"): 1 minus the completely standardized residual variance of
        each indicator and of each latent variable a regression predicts, in the order of their
        variance rows in the parameter table (a variance the model gives comes first), as lavaan's;
        NaN where it is above 1 (a negative residual variance), as lavaan's.
        """
        mats = self._model_matrices()
        lam, psi, phi, resid = mats["lam"], mats["psi"], mats["phi"], mats["resid"]
        sd_ov = np.sqrt(np.diag(lam @ phi @ lam.T + resid))
        result = {name: float(1 - resid[i, i] / sd_ov[i] ** 2)
                  for i, name in enumerate(self.observed)}
        # the factors a regression predicts and those a higher-order factor measures
        outcomes = {row["lhs"] for row in self.table if row["op"] == "~"} | \
            {row["rhs"] for row in self.table if row["op"] == "=~" and row["rhs"] in self._lv}
        for k, name in enumerate(self.latent):
            if name in outcomes:
                result[name] = float(1 - psi[k, k] / phi[k, k])
        order = [row["lhs"] for row in self.table
                 if row["op"] == "~~" and row["lhs"] == row["rhs"] and row["lhs"] in result]
        order = list(dict.fromkeys(order + list(result)))
        return {name: np.nan if result[name] > 1 else result[name] for name in order}

    @property
    def ordered_data(self):
        """lavaan's model@Data@X of ordered items: each recoded to consecutive integers 1..k (unused categories
        and a 0 base are removed), one column per observed variable."""
        return pd.DataFrame({v.name: np.where(np.isnan(v.codes), np.nan, v.codes + 1) for v in self.stats.variables})

    @property
    def sample_cov(self):
        """lavaan's model@SampleStats@cov: the polychoric correlation matrix."""
        return self.stats.cor

    def _full_implied(self, state):
        """
        Thresholds and correlations of the latent responses from a full set of parameter matrices (lavaan's
        extended model: every loading, factor (co)variance, residual (co)variance, scale and threshold may be
        free). state: lam, psi, toff (residual covariances, zero diagonal), tdiag (residual variances, theta
        parameterization), scale (delta parameterization) and tau (thresholds in the order of the statistics).
        """
        phi = self._latent_covariance(state["psi"], state.get("beta"))
        common = state["lam"] @ phi @ state["lam"].T
        if self.parameterization == "delta":
            scale = state["scale"]
            diag = 1 / scale ** 2 - np.diag(common)
        else:
            diag = state["tdiag"]
            # dscale is lavaan's freed ~*~ parameter in theta: an extra amount added to the derived scale
            scale = 1 / np.sqrt(np.diag(common) + diag) + state.get("dscale", 0)
        resid = state["toff"] + np.diag(diag)
        correlations = np.outer(scale, scale) * (common + resid)
        owner = np.array([self._ov[name.split("|")[0]] for name in self.stats.th_names])
        return np.concatenate([state["tau"] * scale[owner], [correlations[i, j] for i, j in self.stats.pairs]])

    def modification_indices(self, delta=0.1, alpha=0.05, high_power=0.75, power=True, sort=True,
                             minimum_value=0.0, na_remove=True):
        """
        lavaan's modificationIndices(fit, standardized = TRUE, cov.std = TRUE, power = TRUE) of a WLSMV fit,
        for both parameterizations and std_lv. lavaan frees every parameter of the extended model: for each
        one, free or fixed (a loading the model does not give the factor, a residual covariance, a loading or
        variance the user fixed, the scales of the delta parameterization, the residual variances of theta)
        the score and expected information of the least squares fit give mi = N g^2 / V,
        V = I11 - I12 I22^-1 I21 (lavaan's score is (N - 1) / N times the gradient of the DWLS function);
        mi.scaled divides by u' W Gamma W u, u = delta_c - Delta I22^-1 Delta' W delta_c (lav_test_meat);
        the model's own free parameters have mi = N g^2 / I22 (numerically zero) and mi.scaled NA;
        epc = mi / (N g); sepc.all and the power columns as lavaan's, with delta the tested change.
        Rows are in lavaan's unsorted order (model parameters, then the extra loadings, then the residual
        covariances) and sorted by mi with ties kept in that order, as R's order(decreasing = TRUE).

        Differences from lavaan: the derivatives of the implied statistics are numerical; the rows of
        equality-labelled parameters are computed one parameter at a time, and intercept rows (always NA in
        lavaan) are not listed. Rows whose mi is zero in theory (the model's own free
        parameters, the thresholds in theta) are lavaan's numerical noise (mi about 1e-10, epc
        about 1e-8, and from them an arbitrary ncp, power and sign of sepc.all); here they are
        exact zeros with ncp and power NaN. Their order among ties and R's row names (lavaan's
        parameter-table ids; here 0 to n - 1) differ too.

        Returns:
        pandas.DataFrame: lhs, op, rhs, mi, mi.scaled, epc, sepc.all, delta, ncp, power and decision.
        """
        if not self.identified:  # lavaan stops the same way
            raise ValueError("could not compute modification indices; information matrix is "
                             "singular")
        self._derived_values()
        mats = self._model_matrices()
        lam, psi, beta, phi = mats["lam"], mats["psi"], mats["beta"], mats["phi"]
        resid, tau, scale = mats["resid"], mats["tau"], mats["scale"]
        n, p, nth = self.n, self.p, len(self.stats.th)
        weights, gamma = self.weights, self.stats.nacov
        sigma = self.implied()
        residual = self.stats.vector - sigma
        jac = self._jac
        i22 = jac.T @ (weights[:, None] * jac)
        delta_param = self.parameterization == "delta"
        state = {"lam": lam, "psi": psi, "beta": beta.copy(),
                 "toff": resid - np.diag(np.diag(resid)),
                 "tdiag": np.diag(resid).copy(), "scale": scale.copy(), "dscale": np.zeros(p),
                 "tau": np.array([tau[tuple(name.split("|"))] for name in self.stats.th_names])}
        # sd_lv: the latent standard deviations the model implies (VETA); sd_psi: the residual
        # ones of Psi's diagonal, which lavaan's cov.std divides a latent covariance by (of their
        # absolute values, as lavaan's)
        sd_lv = np.sqrt(np.diag(phi))
        sd_psi = np.sqrt(np.abs(np.diag(psi)))
        sd_ov = np.sqrt(np.diag(lam @ phi @ lam.T + resid))
        free = {(r["lhs"], r["op"], r["rhs"]): r["free"] for r in self.table}
        free.update({(r["rhs"], r["op"], r["lhs"]): r["free"] for r in self.table if r["op"] == "~~"})
        ov, lv = self._ov, self._lv

        # (order key, lhs, op, rhs, is free, state key, index, sepc.all factor, epc replaced by the estimate)
        entries = []
        for r in self.table:
            if r["op"] == "=~" and r["rhs"] in lv:  # a higher-order loading, in BETA
                k, i = lv[r["lhs"]], lv[r["rhs"]]
                entries.append((0, r["lhs"], "=~", r["rhs"], r["free"], "beta", (i, k),
                                sd_lv[k] / sd_lv[i], False))
            elif r["op"] == "=~":
                k, i = lv[r["lhs"]], ov[r["rhs"]]
                entries.append((0, r["lhs"], "=~", r["rhs"], r["free"], "lam", (i, k), sd_lv[k] / sd_ov[i], False))
        for r in self.table:
            if r["op"] == "~":
                i, j = lv[r["lhs"]], lv[r["rhs"]]
                entries.append((0.5, r["lhs"], "~", r["rhs"], r["free"], "beta", (i, j),
                                sd_lv[j] / sd_lv[i], False))
        for t, name in enumerate(self.stats.th_names):
            a, b = name.split("|")
            entries.append((1, a, "|", b, True, "tau", t, 1 / sd_ov[ov[a]], False))
        if not delta_param:
            for i, name in enumerate(self.observed):
                entries.append((2, name, "~~", name, free.get((name, "~~", name), False), "tdiag", i,
                                1 / sd_ov[i] ** 2, True))
        for k, name in enumerate(self.latent):
            entries.append((2, name, "~~", name, free.get((name, "~~", name), False), "psi", (k, k), 1 / sd_lv[k] ** 2,
                            True))
        # the latent covariances of the model here; the others (left out next to regressions) come
        # after the residual covariances, as in lavaan's extended model
        latent_pairs = [(k, l) for k in range(self.m) for l in range(k + 1, self.m)]
        for k, l in latent_pairs:
            a, b = self.latent[k], self.latent[l]
            if (a, "~~", b) in free:
                entries.append((2, a, "~~", b, free[(a, "~~", b)], "psi", (k, l),
                                1 / (sd_psi[k] * sd_psi[l]), False))
        for r in self.table:
            if r["op"] == "~~" and r["lhs"] in ov and r["lhs"] != r["rhs"]:
                i, j = ov[r["lhs"]], ov[r["rhs"]]
                entries.append((2.5, r["lhs"], "~~", r["rhs"], r["free"], "toff", (i, j),
                                1 / np.sqrt(resid[i, i] * resid[j, j]), False))
        # lavaan lists the scale rows in both parameterizations; in theta the row is NA unless a fixed or
        # equal loading makes freeing the scale informative, which the generic v < eps test below finds.
        for i, name in enumerate(self.observed):
            entries.append((3, name, "~*~", name, False, "scale" if delta_param else "dscale", i, 1.0, False))
        listed = {(e[1], e[2], e[3]) for e in entries} | {(e[3], e[2], e[1]) for e in entries if e[2] == "~~"}
        for k, factor in enumerate(self.latent):
            for i, name in enumerate(self.observed):
                if (factor, "=~", name) not in listed:
                    entries.append((4, factor, "=~", name, False, "lam", (i, k), sd_lv[k] / sd_ov[i], False))
        for i in range(p):
            for j in range(i + 1, p):
                a, b = self.observed[i], self.observed[j]
                if (a, "~~", b) not in listed and (b, "~~", a) not in listed:
                    entries.append((5, a, "~~", b, False, "toff", (i, j), 1 / np.sqrt(resid[i, i] * resid[j, j]),
                                    False))
        for k, l in latent_pairs:
            a, b = self.latent[k], self.latent[l]
            if (a, "~~", b) not in free:
                entries.append((6, a, "~~", b, False, "psi", (k, l), 1 / (sd_psi[k] * sd_psi[l]),
                                False))
        # lavaan's lav_pt_full: a regression of every variable of the regressions (outcomes, then
        # predictors, in the order they appear) on every other
        regressions = [r for r in self.table if r["op"] == "~"]
        eqs = list(dict.fromkeys([r["lhs"] for r in regressions] + [r["rhs"] for r in regressions]))
        for a in eqs:
            for b in eqs:
                if a != b and (a, "~", b) not in free:
                    i, j = lv[a], lv[b]
                    entries.append((7, a, "~", b, False, "beta", (i, j), sd_lv[j] / sd_lv[i],
                                    False))

        def derivative(key, index):
            h = 1e-6
            values = []
            for step in (h, -h):
                changed = {name: value.copy() for name, value in state.items()}
                if key in ("lam", "psi", "toff", "beta"):
                    i, j = index
                    changed[key][i, j] += step
                    if key not in ("lam", "beta"):
                        changed[key][j, i] = changed[key][i, j]
                else:
                    changed[key][index] += step
                values.append(self._full_implied(changed))
            return (values[0] - values[1]) / (2 * h)

        eps = np.finfo(float).eps ** (1 / 3)
        rows = []
        for order, lhs, op, rhs, is_free, key, index, factor, replace in entries:
            c = derivative(key, index)
            g = (c @ (weights * residual)) * (n - 1) / n
            if is_free:
                mi, mi_scaled = n * g * g / (c @ (weights * c)), np.nan
            else:
                cross = c @ (weights[:, None] * jac)
                v = c @ (weights * c) - cross @ np.linalg.solve(i22, cross)
                u = c - jac @ np.linalg.solve(i22, jac.T @ (weights * c))
                denom = (u * weights) @ gamma @ (weights * u)
                mi = n * g * g / v if v >= eps else np.nan
                mi_scaled = n * g * g / denom if (denom >= eps and v >= eps) else np.nan
            epc = mi / (n * g) if abs(n * g) >= 1e-15 else mi
            if replace:  # cov.std: variances are standardized from their estimates, not from the epc
                estimate = (state["tdiag"][index] if key == "tdiag" else psi[index])
                size = abs(estimate)
            else:
                size = abs(epc)
            sepc = np.sign(epc) * (1.0 if key in ("scale", "dscale") else size * factor)  # lavaan: scales give +-1
            rows.append({"lhs": lhs, "op": op, "rhs": rhs, "mi": mi, "mi.scaled": mi_scaled, "epc": epc,
                         "sepc.all": sepc})
        table = pd.DataFrame(rows)
        if power:
            table["delta"] = delta
            with np.errstate(divide="ignore", invalid="ignore"):
                table["ncp"] = (table["mi"] / (table["epc"] ** 2)) * delta ** 2
            table["power"] = 1 - scipy.stats.ncx2.cdf(scipy.stats.chi2.ppf(1 - alpha, 1), 1, table["ncp"])
            significant = scipy.stats.chi2.sf(table["mi.scaled"], 1) < alpha
            strong = table["power"] > high_power
            large = table["epc"].abs() > delta
            decision = np.select([~significant & ~strong, significant & ~strong, ~significant & strong,
                                  significant & strong & ~large, significant & strong & large],
                                 ["(i)", "**(m)**", "(nm)", "epc:nm", "*epc:m*"], default="")
            table["decision"] = np.where(table["mi.scaled"].isna(), "", decision)
        if sort:
            table = table.sort_values("mi", ascending=False, kind="stable")
        if minimum_value > 0:
            table = table[table["mi"].notna() & (table["mi"] > minimum_value)]
        if na_remove:
            table = table[table["mi"].notna()]
        return table.reset_index(drop=True)

    def predict(self):
        """
        lavaan's lavPredict(fit) of a categorical fit (method "EBM", the empirical Bayes modal scores): for each
        case the factor scores that minimise 0.5 eta' Psi^-1 eta minus the log probability of the observed
        categories given eta (lav_predict_eta_ebm_ml: BFGS with reltol 1e-8 and numerical gradient from zero,
        ported as R's optim, so the scores stop where lavaan's do). Cases without any answer give NaN, which only happens when
        OrdinalSEM is built directly: cfa()/sem() delete such cases (missing = "listwise") before the fit.
        Indicators joined by residual covariances enter with their joint probability, as
        lavaan's (lav_predict_theta_blocks): a bivariate normal probability for two, lavaan's GHK
        integration on its fixed lattice of 2000 points (no random numbers) for three or more.
        One column per factor.
        """
        self._derived_values()
        lam, psi, resid, tau, scale = self._matrices()
        if np.any(np.diag(resid) < 0):
            # an improper solution (negative residual variance, a Heywood case): lavaan's scores are all NaN
            warnings.warn("negative residual variance (improper solution): the factor scores are NaN, as lavaan's")
            return pd.DataFrame(np.full((self.n, self.m), np.nan), columns=self.latent)
        theta_sd = np.sqrt(np.diag(resid))
        # the prior of the factors is their implied covariance (lavaan's VETA: Psi without
        # regressions)
        psi_inv = np.linalg.inv(self._model_matrices()["phi"])
        cuts = []
        for v in self.stats.variables:
            values = [tau[(v.name, f"t{k + 1}")] for k in range(v.n_thresholds)]
            cuts.append(np.concatenate([[-np.inf], values, [np.inf]]))
        codes = np.column_stack([v.codes for v in self.stats.variables])
        blocks = _theta_blocks(resid)
        scores = np.full((self.n, self.m), np.nan)
        cache = {}
        for i in range(self.n):
            row = codes[i]
            seen = ~np.isnan(row)
            if not seen.any():
                continue
            key = row.tobytes()
            if key not in cache:
                k = row[seen].astype(int)
                variables = np.flatnonzero(seen)
                upper = np.array([cuts[j][kk + 1] for j, kk in zip(variables, k)])
                lower = np.array([cuts[j][kk] for j, kk in zip(variables, k)])
                load, sd = lam[variables], theta_sd[variables]
                # residual covariances: lavaan (lav_predict_theta_blocks) takes the joint
                # probability of the observed categories of each group of correlated indicators,
                # and the others one by one
                position = {int(v): a for a, v in enumerate(variables)}
                pairs_here, rhos, chains = [], [], []
                single = np.ones(len(variables), dtype=bool)
                for members in blocks:
                    here = [position[int(v)] for v in members if int(v) in position]
                    if len(here) < 2:  # lavaan: a block with one answer is taken one by one
                        continue
                    single[here] = False
                    if len(here) == 2:
                        a, b = here
                        pairs_here.append((a, b))
                        rhos.append(resid[variables[a], variables[b]] / (sd[a] * sd[b]))
                    else:  # three or more: lavaan's GHK integration on its fixed lattice points
                        block = resid[np.ix_(variables[here], variables[here])]
                        chains.append((np.array(here), np.linalg.cholesky(block),
                                       _ghk_points(len(here) - 1)))

                def objective(eta):
                    mean = load @ eta
                    zu, zl = (upper - mean) / sd, (lower - mean) / sd
                    prob = scipy.special.ndtr(zu[single]) - scipy.special.ndtr(zl[single])
                    total = np.sum(np.log(np.maximum(prob, np.finfo(float).eps)))
                    for (a, b), rho in zip(pairs_here, rhos):
                        both = (_bvn_cdf(zu[a], zu[b], rho) - _bvn_cdf(zl[a], zu[b], rho)
                                - _bvn_cdf(zu[a], zl[b], rho) + _bvn_cdf(zl[a], zl[b], rho))
                        total += np.log(both) if np.isfinite(both) and both >= np.finfo(float).eps \
                            else np.log(np.finfo(float).eps)
                    for here, l_chol, points in chains:
                        joint = _ghk_probability(lower[here] - mean[here], upper[here] - mean[here],
                                                 l_chol, points)
                        if not (np.isfinite(joint) and joint >= np.finfo(float).eps):
                            joint = np.finfo(float).eps
                        total += np.log(joint)
                    return 0.5 * eta @ psi_inv @ eta - total

                # R's optim(method = "BFGS", control = list(reltol = 1e-8, fnscale = 1.1)) with its numerical
                # gradient (central differences, ndeps = 1e-3), so the scores stop where lavaan's do
                def scaled(eta):
                    return objective(eta) / 1.1

                def gradient(eta):
                    step = 1e-3
                    return np.array([(scaled(eta + step * e) - scaled(eta - step * e)) / (2 * step)
                                     for e in np.eye(self.m)])

                cache[key] = r_optim_bfgs(scaled, gradient, np.zeros(self.m), reltol=1e-8, maxit=100)["par"]
            scores[i] = cache[key]
        return pd.DataFrame(scores, columns=self.latent)

    def inspect(self, what="est"):
        """lavaan's lavInspect(fit, "est"): lambda, theta, psi, tau (thresholds), nu and delta (scales)."""
        if what not in ("est", "std"):
            raise ValueError('what must be "est" or "std"')
        self._derived_values()
        mats = self._model_matrices()
        lam, psi, beta, phi = mats["lam"], mats["psi"], mats["beta"], mats["phi"]
        resid, tau, scale = mats["resid"], mats["tau"], mats["scale"]
        names = self.stats.th_names
        thresholds = np.array([tau[tuple(name.split("|"))] for name in names])
        if what == "std":
            # lavaan's inspect(fit, "std"): latent responses and factors scaled to unit variance
            sd_lv = np.sqrt(np.diag(phi))
            sd_ov = np.sqrt(np.diag(lam @ phi @ lam.T + resid))
            lam = lam * sd_lv[None, :] / sd_ov[:, None]
            sd_resid = np.sqrt(np.diag(resid))
            resid = resid / np.outer(sd_resid, sd_resid)
            np.fill_diagonal(resid, np.diag(self._matrices()[2]) / sd_ov ** 2)
            # (residual) variances over the implied variances, covariances over Psi's standard
            # deviations (of its absolute values, as lavaan's cov.std)
            sd_psi = np.sqrt(np.abs(np.diag(psi)))
            variances = np.diag(psi) / sd_lv ** 2
            psi = psi / np.outer(sd_psi, sd_psi)
            np.fill_diagonal(psi, variances)
            beta = beta * sd_lv[None, :] / sd_lv[:, None]
            owner = np.array([self._ov[name.split("|")[0]] for name in names])
            thresholds = thresholds / sd_ov[owner]
            scale = np.ones(self.p)  # lavaan: the standardized scales are all 1, in both parameterizations
        result = {"lambda": pd.DataFrame(lam, index=self.observed, columns=self.latent),
                  "theta": pd.DataFrame(resid, index=self.observed, columns=self.observed),
                  "psi": pd.DataFrame(psi, index=self.latent, columns=self.latent)}
        # lavaan has a beta matrix only with regressions or higher-order factors
        if any(row["op"] == "~" or (row["op"] == "=~" and row["rhs"] in self._lv)
               for row in self.table):
            result["beta"] = pd.DataFrame(beta, index=self.latent, columns=self.latent)
        return {**result,
                "nu": pd.DataFrame({"intercept": np.zeros(self.p)}, index=self.observed),
                "alpha": pd.DataFrame({"intercept": np.zeros(self.m)}, index=self.latent),
                "tau": pd.DataFrame({"threshold": thresholds}, index=names),
                "delta": pd.DataFrame({"scales": scale}, index=self.observed)}

    # ------------------------------------------------------------------ fit measures
    def fit_measures(self):
        """
        lavaan's fitMeasures() of a WLSMV fit: the DWLS test, its scaled
        and shifted version, the baseline (independence) model and the
        indices built from them, the robust indices (cfi.robust, ...), the
        GFI family and the CN/MFI. WLSM and ULSM scale the statistics as
        lavaan's satorra.bentler test (the statistic divided by
        tr(U Gamma) / df); DWLS and ULS have lavaan's standard test only, so
        their measures leave out the scaled and robust ones, as lavaan's.
        Restricted thresholds and free scales make the robust measures NA,
        with lavaan's warning (_catml_check).
        """
        reason = self._catml_check()
        if reason:  # lavaan's fitMeasures warns before it computes anything, also for DWLS and ULS
            warnings.warn(_CATML_WARNINGS[reason])
        n = self.n
        w = self.weights
        gamma = self.stats.nacov
        nstat = len(self.stats.vector)
        npar = self.npar
        df = nstat - npar
        if df < 0:
            return self._fit_measures_negative_df(df, nstat)
        chisq = (n - 1) * self.fdwls
        mean_adjusted = self.estimator in ("WLSM", "ULSM")  # lavaan's satorra.bentler test
        if df > 0 and mean_adjusted:
            a, b = 1 / self._satorra_bentler(self._jac, w, gamma, df), 0.0
            chisq_scaled = a * chisq
        elif df > 0:
            a, b = self._scaled_shifted(self._jac, w, gamma, df)
            chisq_scaled = a * chisq + b
        else:  # lavaan: just identified, the scaled statistic is the statistic and the factor is NA
            a, b, chisq_scaled = np.nan, 0.0, chisq

        nth = len(self.stats.th)
        cor_index = np.arange(nth, nstat)
        base_f = float(np.sum(w[cor_index] * self.stats.vector[cor_index] ** 2))
        base_chisq = (n - 1) * base_f
        base_df = len(cor_index)
        base_jac = np.zeros((nstat, nth))
        base_jac[np.arange(nth), np.arange(nth)] = 1.0
        if mean_adjusted:
            base_a, base_b = 1 / self._satorra_bentler(base_jac, w, gamma, base_df), 0.0
        else:
            base_a, base_b = self._scaled_shifted(base_jac, w, gamma, base_df)
        base_chisq_scaled = base_a * base_chisq + base_b

        # lavaan reports no p value for the unscaled DWLS statistic
        out = {"npar": npar, "fmin": self.fmin, "chisq": chisq, "df": df, "pvalue": np.nan,
               "chisq.scaled": chisq_scaled, "df.scaled": df,
               "pvalue.scaled": scipy.stats.chi2.sf(chisq_scaled, df) if df > 0 else np.nan,
               "chisq.scaling.factor": 1 / a,
               "baseline.chisq": base_chisq, "baseline.df": base_df, "baseline.pvalue": np.nan,
               "baseline.chisq.scaled": base_chisq_scaled, "baseline.df.scaled": base_df,
               "baseline.pvalue.scaled": scipy.stats.chi2.sf(base_chisq_scaled, base_df),
               "baseline.chisq.scaling.factor": 1 / base_a}
        for suffix, t, tb in [("", chisq, base_chisq), (".scaled", chisq_scaled, base_chisq_scaled)]:
            out.update({f"{k}{suffix}": v for k, v in _incremental(t, df, tb, base_df).items()})
        # lavaan's WLS family uses N - 1 where ML uses N
        out.update(_rmsea(chisq, df, n - 1, ""))
        if mean_adjusted and df > 0:  # satorra.bentler RMSEA: the statistic on df tr(U Gamma)
            out.update(_rmsea(chisq, df / a, n - 1, ".scaled"))
        else:
            out.update(_rmsea(chisq_scaled, df, n - 1, ".scaled"))
        out.update(self._robust(df, base_df, reason))
        out.update(self._residual_measures())
        out.update(self._gfi(chisq, df, nstat))
        out["mfi"] = np.exp(-0.5 * (chisq - df) / (n - 1))
        out["wrmr"] = np.sqrt((n - 1) * self.fdwls / nstat)
        if not self.identified and df > 0:
            # lavaan could not invert the information for its scaled test: the scaled statistic
            # and every scaled or robust measure are NA; df.scaled and the baseline model's stay
            for k in out:
                if ((".scaled" in k or ".robust" in k or k == "chisq.scaling.factor")
                        and k != "df.scaled" and not k.startswith("baseline.")):
                    out[k] = np.nan
        if self.estimator in ("DWLS", "ULS"):  # standard test only: no scaled or robust measures
            out = {k: v for k, v in out.items()
                   if not (".scaled" in k or ".robust" in k or "scaling" in k)}
        order = [k for k in _FIT_ORDER if k in out] + [k for k in out if k not in _FIT_ORDER]
        return pd.Series({k: out[k] for k in order})

    def _residual_measures(self):
        """
        lavaan's RMR, SRMR and CRMR of a categorical fit: the residual correlations, with (rmr,
        srmr_bentler, crmr) and without (the _nomean ones) the residual thresholds; 0 for a CRMR
        without correlations (one indicator), as lavaan's.

        Returns:
        dict: rmr, rmr_nomean, srmr, srmr_bentler, srmr_bentler_nomean, crmr, crmr_nomean,
        srmr_mplus and srmr_mplus_nomean (NaN, as lavaan's).
        """
        nth = len(self.stats.th)
        residual = self.stats.cor - self._model_correlation()
        squared = np.sum(residual[np.tril_indices(self.p, -1)] ** 2)
        squared_th = np.sum((self.stats.th - self.implied()[:nth]) ** 2)
        with_diagonal, without_diagonal = self.p * (self.p + 1) / 2, self.p * (self.p - 1) / 2
        out = {}
        out["rmr"] = out["srmr_bentler"] = np.sqrt((squared + squared_th) / (with_diagonal + nth))
        out["rmr_nomean"] = out["srmr"] = out["srmr_bentler_nomean"] = np.sqrt(squared / with_diagonal)
        out["crmr"] = np.sqrt((squared + squared_th) / (without_diagonal + nth))
        out["crmr_nomean"] = np.sqrt(squared / without_diagonal) if without_diagonal > 0 else 0.0
        out["srmr_mplus"] = out["srmr_mplus_nomean"] = np.nan
        return out

    def _fit_measures_negative_df(self, df, nstat):
        """
        lavaan's fitMeasures() of a model with more free parameters than sample statistics (df
        below 0, a factor with one or two indicators): no test statistic, so the statistic, the
        baseline model and every index built from them are NA (and chisq.scaling.factor is left
        out); RMSEA is 0 (the scaled one too, but NA with the mean-adjusted test of WLSM and
        ULSM), the residual measures and gfi_lisrel, agfi_lisrel and pgfi are computed as usual.

        Parameters:
        df (int): the degrees of freedom (below 0).
        nstat (int): the number of sample statistics.

        Returns:
        pandas.Series: The fit measures in lavaan's order.
        """
        mean_adjusted = self.estimator in ("WLSM", "ULSM")  # lavaan's satorra.bentler test
        known = {"npar": self.npar, "fmin": self.fmin, "df": df, "df.scaled": df, "rmsea": 0.0,
                 "rmsea.ci.level": 0.90, "rmsea.close.h0": 0.05, "rmsea.notclose.h0": 0.08,
                 "rmsea.scaled": np.nan if mean_adjusted else 0.0, "gfi.ci.level": 0.90}
        known.update(self._residual_measures())
        gfi_lisrel = 1 - self.fdwls / np.sum(self.weights * self.stats.vector ** 2)
        known.update({"gfi_lisrel": gfi_lisrel, "agfi_lisrel": 1 - (nstat / df) * (1 - gfi_lisrel),
                      "pgfi": (df / nstat) * gfi_lisrel})
        names = [k for k in _FIT_ORDER if k != "chisq.scaling.factor"]
        if self.estimator in ("DWLS", "ULS"):  # standard test only: no scaled or robust measures
            names = [k for k in names if not (".scaled" in k or ".robust" in k or "scaling" in k)]
        return pd.Series({k: known.get(k, np.nan) for k in names})

    def _catml_check(self):
        """
        lavaan's lav_fit_catml_check: why the robust fit measures of a categorical fit are NA. "th"
        when the model restricts a threshold (fixed, equal to another or constrained), so that its
        row of Delta K (the derivatives of the model's thresholds and correlations by the free
        parameters) is outside their column space; "scale" when a residual variance of an ordered
        indicator is a free parameter (theta); "" otherwise. The column space comes from an SVD, the
        same as lavaan's qr() when the parameters are identified.

        Returns:
        str: "th", "scale" or "".
        """
        nth = len(self.stats.th)
        leverage = np.zeros(nth)
        if self._jac.size and np.abs(self._jac).max() > 0:
            u, singular, _ = np.linalg.svd(self._jac, full_matrices=False)
            rank = int(np.sum(singular > 1e-7 * singular.max()))
            leverage = np.sum(u[:nth, :rank] ** 2, axis=1)
        if nth and np.all(np.isfinite(leverage)) and np.any(np.abs(1 - leverage) > 1e-6):
            return "th"
        if any(row["free"] and row["op"] == "~~" and row["lhs"] == row["rhs"] and row["lhs"] in self._ov
               for row in self.table):
            return "scale"
        return ""

    def _robust(self, df, base_df, reason=""):
        """
        lavaan's robust CFI, TLI, RNI, RMSEA and GFI of a categorical fit (lav_fit_catml_dwls, Savalei):
        the ML discrepancy of the polychoric correlations from the model correlations at the least squares
        estimates (N times, its baseline -N log|R|), corrected by c = tr(U' V U Gamma) / df with the ML
        weights V of the correlations and U = I - Delta E^-1 Delta' W. NaN when _catml_check gives a
        reason or when the polychoric matrix is not positive definite (lavaan's cat_nonpd = "na").
        """
        names = ["cfi.robust", "tli.robust", "nnfi.robust", "rni.robust", "rmsea.robust", "rmsea.ci.lower.robust",
                 "rmsea.ci.upper.robust", "rmsea.pvalue.robust", "rmsea.notclose.pvalue.robust", "gfi.robust",
                 "gfi.ci.lower.robust", "gfi.ci.upper.robust"]
        if reason:
            return dict.fromkeys(names, np.nan)
        r = self.stats.cor
        if np.linalg.eigvalsh(r).min() < np.sqrt(np.finfo(float).eps):
            return dict.fromkeys(names, np.nan)
        if df == 0:  # lavaan, just identified: perfect fit, the p values are NA
            return {"cfi.robust": 1.0, "tli.robust": 1.0, "nnfi.robust": 1.0, "rni.robust": 1.0, "rmsea.robust": 0.0,
                    "rmsea.ci.lower.robust": 0.0, "rmsea.ci.upper.robust": 0.0, "rmsea.pvalue.robust": np.nan,
                    "rmsea.notclose.pvalue.robust": np.nan, "gfi.robust": 1.0, "gfi.ci.lower.robust": 1.0,
                    "gfi.ci.upper.robust": 1.0}
        n, p = self.n, self.p
        sigma = self._model_correlation()
        inverse = np.linalg.inv(sigma)
        x2 = n * (np.linalg.slogdet(sigma)[1] + np.trace(r @ inverse) - np.linalg.slogdet(r)[1] - p)
        x2_null = -n * np.linalg.slogdet(r)[1]
        pairs = self.stats.pairs
        v = np.array([[inverse[i, k] * inverse[j, l] + inverse[i, l] * inverse[j, k] for k, l in pairs]
                      for i, j in pairs])
        nth = len(self.stats.th)
        jac = self._jac[nth:]
        u = np.eye(len(pairs)) - jac @ np.linalg.pinv(self.information_expected) @ jac.T * self.weights[nth:]
        gamma = self.stats.nacov[nth:, nth:]
        c = np.trace(u.T @ v @ u @ gamma) / df
        c_null = np.trace(gamma) / base_df
        x2_scaled = x2 / c
        t1, t2 = x2 - c * df, x2_null - c_null * base_df
        cfi_den = max(t1, t2, 0)
        out = {"cfi.robust": 1 - max(t1, 0) / cfi_den if cfi_den > 0 else 1.0,
               "tli.robust": 1 - t1 * base_df / (t2 * df), "rni.robust": 1 - t1 / t2}
        out["nnfi.robust"] = out["tli.robust"]

        def ncp(probability):
            f = lambda lam: (scipy.stats.ncx2.cdf(x2_scaled, df, lam) if lam > 0
                             else scipy.stats.chi2.cdf(x2_scaled, df)) - probability
            return 0.0 if f(0) < 0 else scipy.optimize.brentq(f, 0, max(n, 4 * x2_scaled))
        lower, upper = ncp(0.95), ncp(0.05)
        out.update({"rmsea.robust": np.sqrt(max((x2 / n) / df - c / n, 0)),
                    "rmsea.ci.lower.robust": np.sqrt(c * lower / (n * df)),
                    "rmsea.ci.upper.robust": np.sqrt(c * upper / (n * df)),
                    "rmsea.pvalue.robust": 1 - scipy.stats.ncx2.cdf(x2_scaled, df, n * df / c * 0.05 ** 2),
                    "rmsea.notclose.pvalue.robust": scipy.stats.ncx2.cdf(x2_scaled, df, n * df / c * 0.08 ** 2)})
        np_ = n * p
        out.update({"gfi.robust": min(np_ / (np_ + 2 * x2 - 2 * c * df), 1.0),
                    "gfi.ci.lower.robust": min(np_ / (np_ + 2 * c * upper), 1.0),
                    "gfi.ci.upper.robust": min(np_ / (np_ + 2 * c * lower), 1.0)})
        return out

    def _gfi(self, chisq, df, nstat):
        """lavaan's GFI family for a WLS fit (N - 1 in place of N); the robust GFI is in _robust."""
        n1, p = self.n - 1, self.p
        np_ = n1 * p

        def ncp(probability):
            if scipy.stats.chi2.cdf(chisq, df) < probability:
                return 0.0
            return scipy.optimize.brentq(lambda lam: scipy.stats.ncx2.cdf(chisq, df, lam) - probability
                                         if lam > 0 else scipy.stats.chi2.cdf(chisq, df) - probability,
                                         0, max(10 * chisq, 100))
        s, w = self.stats.vector, self.weights
        gfi_lisrel = 1 - self.fdwls / np.sum(w * s * s)
        if df == 0:  # lavaan, just identified: perfect fit, no critical N
            return {"gfi": 1.0, "gfi.ci.lower": 1.0, "gfi.ci.upper": 1.0, "gfi.ci.level": 0.90, "cn_05": np.nan,
                    "cn_01": np.nan, "gfi_lisrel": gfi_lisrel, "agfi_lisrel": 1.0, "pgfi": 0.0}
        return {"gfi": min(np_ / (np_ + 2 * chisq - 2 * df), 1.0),
                "gfi.ci.lower": min(np_ / (np_ + 2 * ncp(0.05)), 1.0),
                "gfi.ci.upper": min(np_ / (np_ + 2 * ncp(0.95)), 1.0), "gfi.ci.level": 0.90,

                "cn_05": scipy.stats.chi2.ppf(0.95, df) / (chisq / n1) + 1,
                "cn_01": scipy.stats.chi2.ppf(0.99, df) / (chisq / n1) + 1,
                "gfi_lisrel": gfi_lisrel, "agfi_lisrel": 1 - (nstat / df) * (1 - gfi_lisrel),
                "pgfi": (df / nstat) * gfi_lisrel}

    def _model_correlation(self):
        mats = self._model_matrices()
        sigma = mats["lam"] @ mats["phi"] @ mats["lam"].T + mats["resid"]
        return np.outer(mats["scale"], mats["scale"]) * sigma


# estimators of OrdinalSEM: lavaan's DWLS estimates (WLSMV, DWLS, WLSM) and ULS estimates (ULSMV,
# ULS, ULSM), with lavaan's robust standard errors; they differ in the test (scaled and shifted,
# standard, satorra.bentler)
_ORDINAL_ESTIMATORS = ("WLSMV", "ULSMV", "DWLS", "ULS", "WLSM", "ULSM")


def OrdinalCFA(model, data, parameterization="delta", std_lv=False, estimator="WLSMV"):
    """lavaan::cfa(model, data, ordered = TRUE, estimator = estimator): OrdinalSEM with cfa()'s defaults."""
    return OrdinalSEM(model, data, estimator=estimator, parameterization=parameterization, std_lv=std_lv, auto=True)


# estimator values lavaan's lav_options_checkvalues accepts (upper case; "DEFAULT" picks ML or WLSMV)
_LAVAAN_ESTIMATORS = {"DEFAULT", "ML", "MLM", "MLMV", "MLMVS", "MLF", "MLR", "GLS", "WLS", "DLS", "DWLS", "WLSM",
                      "WLSMV", "ULS", "ULSM", "ULSMV", "PML", "FML", "REML", "NTRLS", "CATML", "BAYES"}


def _estimator_name(estimator):
    """Upper-case estimator, ValueError for a name lavaan does not know ("invalid value in estimator option")."""
    name = "DEFAULT" if estimator is None else str(estimator).upper()
    if name not in _LAVAAN_ESTIMATORS:
        raise ValueError(f'invalid value in estimator option: "{estimator}"')
    return name


def check_continuous_estimator(estimator, ordered):
    """
    The estimator check of cfa() and sem() without ordered variables: None, "default" or "ML" only. Without
    ordered, lavaan stops for WLSMV, WLSM and DWLS ("typically used with categorical data only") and for a
    name it does not know; it fits WLS, ULS, ULSM, ULSMV, MLR, MLM, GLS, ... on continuous data: those are not
    ported (ValueError for unknown names, NotImplementedError for the valid ones).
    """
    name = _estimator_name(estimator)
    if name in ("DEFAULT", "ML"):
        return
    if ordered is None and name in ("WLSMV", "WLSM", "DWLS"):
        raise ValueError(f'estimator "{name}" is typically used with categorical data only: give ordered = True '
                         "(or the names of the ordered indicators), as lavaan asks")
    raise NotImplementedError(f'estimator "{estimator}" on continuous data is not ported: only "ML" '
                              "(WLSMV, ULSMV, DWLS, ULS, WLSM and ULSM are ported with ordered)")


def check_ordinal_estimator(estimator):
    """
    The estimator of a categorical cfa()/sem(), upper case: "WLSMV" (the default), "ULSMV", "DWLS",
    "ULS", "WLSM" or "ULSM" (lavaan's DWLS or ULS estimates with robust standard errors; the test is
    scaled and shifted, standard or satorra.bentler). lavaan also fits WLS there (full weight
    matrix: NotImplementedError, not ported) and stops for ML, MLR, GLS and the like (ValueError);
    a name it does not know is a ValueError.
    """
    name = _estimator_name(estimator)
    if name == "DEFAULT":
        return "WLSMV"
    if name in _ORDINAL_ESTIMATORS:
        return name
    if name == "WLS":
        raise NotImplementedError(f'estimator "{estimator}" with ordered variables is not ported: '
                                  'only "WLSMV", "ULSMV", "DWLS", "ULS", "WLSM" and "ULSM"')
    raise ValueError(f'estimator "{estimator}" is not supported for ordered data (lavaan stops; use WLSMV)')


def check_missing(missing, categorical):
    """
    lavaan's missing option as the engines use it: "listwise" or "ml" (continuous data only). Case is ignored;
    "default" is listwise, "fiml" and "direct" are "ml"; a value lavaan does not know is a ValueError ("invalid
    value in missing option"). "pairwise" (also "available.cases"), the two-stage options and "ml.x" are
    valid in lavaan but not ported (NotImplementedError); with ordered variables "ml" and its aliases raise
    ValueError, as lavaan stops ("not available in the categorical setting").
    """
    value = str(missing).lower()
    known = {"default", "listwise", "ml", "fiml", "direct", "ml.x", "fiml.x", "direct.x", "pairwise",
             "available.cases", "two.stage", "twostage", "robust.two.stage", "robust.twostage", "doubly.robust"}
    if value not in known:
        raise ValueError(f'invalid value in missing option: "{missing}"')
    if value in ("default", "listwise"):
        return "listwise"
    if value in ("ml", "fiml", "direct"):
        if categorical:
            raise ValueError('missing = "ml" is not available in the categorical setting (lavaan stops the same way)')
        return "ml"
    if value == "doubly.robust":
        raise ValueError('missing = "doubly.robust" is only available for estimator PML (lavaan stops)')
    if categorical and value in ("ml.x", "fiml.x", "direct.x", "two.stage", "twostage", "robust.two.stage",
                                 "robust.twostage"):
        # lavaan's message names the option, not the alias given
        canonical = {"fiml.x": "ml.x", "direct.x": "ml.x", "twostage": "two.stage",
                     "robust.twostage": "robust.two.stage"}.get(value, value)
        raise ValueError(f'missing = "{canonical}" is not available in the categorical setting '
                         '(lavaan stops the same way)')
    raise NotImplementedError(f'missing = "{missing}" is not ported: only "listwise" and "ml" (ml only for '
                              "continuous data)")


def check_cfa_inputs(model, data, indicators_must_vary=False):
    """
    Checks cfa() and sem() make before any fit: data a DataFrame (TypeError), a model with text ("Model syntax
    is empty", as lavaan). With indicators_must_vary (continuous data) an indicator without values or without
    variance is a ValueError, as lavaan's lav_data_full.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with named columns")
    if not str(model).strip():
        raise ValueError("Model syntax is empty.")
    if indicators_must_vary:
        try:  # continuous models may use syntax the ordinal parser lacks: then SEMFit's own checks apply
            statements, _ = parse_lavaan(model)
        except Exception:
            return
        names = [s["rhs"] for s in statements if s["op"] == "=~" and s["rhs"] in data.columns]
        flat = [n for n in dict.fromkeys(names) if pd.api.types.is_numeric_dtype(data[n])
                and not data[n].astype(float).dropna().nunique() > 1]
        if flat:
            raise ValueError("some variables have no values (only missings) or no variance: " + " ".join(flat))


def empty_ordered(ordered):
    """True for ordered = [] (lavaan: no ordered variables, a continuous fit)."""
    return ordered is not None and not isinstance(ordered, (bool, str, np.bool_)) and hasattr(ordered, "__len__") \
        and len(ordered) == 0


def normalize_ordered(ordered):
    """
    The ordered argument of cfa()/sem() as None (continuous data), True, a name or a list of names: numpy
    booleans become bool; any collection of names (Series, Index, array, tuple, set, dict keys, generator)
    becomes a list; an empty collection or "" (lavaan: no ordered variable) becomes None. False stays False.
    """
    if isinstance(ordered, np.bool_):
        ordered = bool(ordered)
    if ordered is None or ordered is False or ordered is True:
        return ordered  # False is lavaan's explicit "no ordered variables"
    if isinstance(ordered, str):
        return ordered if ordered != "" else None
    if isinstance(ordered, (list, tuple)):
        return ordered if len(ordered) else None  # kept as given: the call text names the caller's variable
    try:
        names = list(ordered)
    except TypeError:
        raise TypeError("ordered must be True, the name of a variable or a list of names "
                        "(lavaan: 'ordered argument must be a character vector')") from None
    return names if names else None


def detect_ordered(model, data):
    """
    lavaan's automatic ordered: when ordered is not given, indicator columns that are ordered factors are
    treated as ordered (WLSMV), as lavaan does. Returns True when every indicator is an ordered pandas
    Categorical, None when none is a Categorical. An unordered Categorical is an error in lavaan ("unordered
    factor(s) detected; make them numeric or ordered"), as is ValueError here; ordered Categoricals next to
    numeric indicators (a mixed model, which lavaan fits) raise NotImplementedError.
    """
    if not isinstance(data, pd.DataFrame) or not any(isinstance(t, pd.CategoricalDtype) for t in data.dtypes):
        return None
    try:
        statements, _ = parse_lavaan(model)
    except Exception:
        return None
    indicators = _observed_indicators(statements)
    present = [n for n in indicators if n in data.columns]
    factors = [n for n in present if isinstance(data[n].dtype, pd.CategoricalDtype)]
    if not factors:
        return None
    unordered = [n for n in factors if not data[n].cat.ordered]
    if unordered:
        raise ValueError("unordered factor(s) detected; make them numeric or ordered: " + " ".join(unordered))
    if len(factors) < len(present):
        raise NotImplementedError("ordered factors next to numeric indicators (a mixed ordered/continuous model) "
                                  "are not ported: make every indicator an ordered factor or numeric")
    return True


def categorical_fit(kind, model, data, ordered, std_lv=False, estimator=None, parameterization="delta", missing="listwise",
                    frame=None, detected=False):
    """
    The categorical branch of cfa() and sem(): lavaan's ordered = TRUE (or the names of the ordered variables)
    with estimator WLSMV (default), ULSMV, DWLS, ULS, WLSM or ULSM, fitted by OrdinalSEM;
    fit.r_call holds lavaan's fit@call lines as rwf's report_cfa writes them (the arguments
    given, in the order given, also at their default values; read from the caller's bytecode, or
    the ones that differ from their defaults when the call cannot be read, as with **kwargs).
    Every indicator must be ordered: models mixing ordered and continuous indicators raise
    NotImplementedError. A category left empty by the listwise deletion is a ValueError, as
    lavaan's.
    """
    check_missing(missing, categorical=True)  # raises for ml, fiml, direct and the like; "pairwise" is not ported
    # meanstructure and fixed_x change nothing in lavaan's categorical cfa/sem, with or without
    # regressions among the factors (checked: same rows, estimates and standard errors), so they
    # need no check here
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with named columns")
    given_estimator, given_parameterization = estimator, parameterization  # the call shows them
    estimator = check_ordinal_estimator(estimator)
    parameterization = _parameterization(parameterization)
    statements, _ = parse_lavaan(model)
    indicators = _observed_indicators(statements)
    lost = [n for n in indicators if n not in data.columns]
    if lost:
        raise ValueError("some (observed) variables specified in the model are not found in the dataset: "
                         + " ".join(lost))
    if ordered is not True:
        if isinstance(ordered, str):
            names = [ordered]
        elif isinstance(ordered, (list, tuple, set, pd.Index, np.ndarray)) and all(isinstance(n, str) for n in ordered):
            names = list(ordered)
        else:
            raise TypeError("ordered must be True, the name of a variable or a list of names "
                            "(lavaan: 'ordered argument must be a character vector')")
        absent = [n for n in names if n not in data.columns and n != ""]  # lavaan is silent for ""
        if absent:
            warnings.warn("ordered variable(s): " + ", ".join(absent) + " could not be found in the data and will "
                          "be ignored")
        # names that are no indicator of the model are ignored, as lavaan does
        used = [n for n in indicators if n in names]
        if not used:
            return None  # nothing to treat as ordered: the caller fits the continuous model, as lavaan
        if len(used) < len(indicators):
            raise NotImplementedError("ordered must cover every indicator of the model: mixing ordered and "
                                      "continuous indicators is not ported")
    constant = [n for n in indicators if data[n].nunique() < 2]
    if constant:
        raise ValueError("ordered variable(s) has/have only 1 level: " + " ".join(constant))
    data_used = pd.DataFrame(data)
    many = [n for n in indicators if n in data_used.columns and data_used[n].nunique() > 12]
    if many:
        warnings.warn("some ordered categorical variable(s) have more than 12 levels: "
                      + ", ".join(f'"{n}"' for n in many))
    complete = data_used.dropna(subset=indicators)  # lavaan's missing = "listwise"
    # an ordered factor lavaan finds by itself keeps its levels; ordered = TRUE refactors the whole
    # column before the listwise deletion (its levels are the values that occur there). A level
    # that is empty after the deletion stops lavaan's lav_samp_step1.
    for name in indicators:
        column = data_used[name]
        if isinstance(column.dtype, pd.CategoricalDtype):
            present = set(column.dropna().unique())
            levels = [v for v in column.cat.categories if detected or v in present]
        else:  # R's factor(): text in the locale's order
            levels = r_levels(column)
        counts = complete[name].value_counts(sort=False).reindex(levels, fill_value=0)
        if (counts == 0).any():
            raise ValueError(f"some categories of variable `{name}' are empty in group 1; "
                             "frequencies are [" + ", ".join(str(int(c)) for c in counts) + "]")
    data_used = complete
    fit = OrdinalSEM(model, data_used, estimator=estimator, parameterization=parameterization, std_lv=std_lv,
                     auto=True)
    from ._rcompat import r_deparse_call

    def name_of(value, default):
        caller = frame
        while caller is not None:
            found = [k for k, v in {**caller.f_globals, **caller.f_locals}.items()
                     if v is value and not k.startswith("_")]
            if found:
                return found[0]
            caller = caller.f_back
        return default

    if ordered is True:
        ordered_text = "TRUE"
    elif isinstance(ordered, str):
        ordered_text = name_of(ordered, f'"{ordered}"') if frame is not None else f'"{ordered}"'
    else:
        ordered_text = name_of(ordered, "c(" + ", ".join(f'"{n}"' for n in ordered) + ")")
    arguments = [("model", name_of(model, "model")), ("data", name_of(data, "data"))]
    arguments += [] if detected else [("ordered", ordered_text)]  # ordered factors: lavaan's call has no ordered
    # the other arguments as lavaan's call shows them: the ones given, in the order given, even at
    # their default value; when the call cannot be read, the ones that differ from their defaults
    function = inspect.currentframe().f_back  # cfa() or sem(): meanstructure and fixed_x are theirs
    called = function is not None and function.f_code.co_name in ("cfa", "sem")
    own = function.f_locals if called else {}
    # the parameters of cfa() or sem() in the order of their signature
    code = function.f_code if called else None
    signature = list(code.co_varnames[:code.co_argcount]) if called else None
    meanstructure, fixed_x = own.get("meanstructure", False), own.get("fixed_x", True)
    estimator_text = "NULL" if given_estimator is None else f'"{given_estimator}"'
    texts = {"std_lv": ("std.lv", _r_logical(std_lv)), "missing": ("missing", f'"{missing}"'),
             "meanstructure": ("meanstructure", _r_logical(meanstructure)),
             "fixed_x": ("fixed.x", _r_logical(fixed_x)),
             "estimator": ("estimator", estimator_text),
             "parameterization": ("parameterization", f'"{given_parameterization}"')}
    given = _given_arguments(frame, signature)
    if given is None:
        defaults = {"std_lv": False, "missing": "listwise", "meanstructure": False, "fixed_x": True,
                    "estimator": None, "parameterization": "delta"}
        values = {"std_lv": bool(std_lv), "missing": missing, "meanstructure": bool(meanstructure),
                  "fixed_x": bool(fixed_x), "estimator": given_estimator,
                  "parameterization": given_parameterization}
        given = [name for name in defaults if values[name] != defaults[name]]
    arguments += [texts[name] for name in given if name in texts]
    arguments += [("model.type", f'"{kind}"'), ("cmd", f'"{kind}"'), ("int.ov.free", "TRUE"),
                  ("int.lv.free", "FALSE")]
    arguments += [(name, "TRUE") for name in ["auto.fix.first", "auto.fix.single", "auto.var",
                                              "auto.cov.lv.x", "auto.cov.y", "auto.cov.rv",
                                              "auto.th", "auto.delta", "auto.efa"]]
    lines = r_deparse_call("lavaan::lavaan", arguments, vectors=True)
    fit.r_call = [line.replace(" ", "") for line in lines]
    return fit


def _r_logical(value):
    """R's text of a logical value: TRUE or FALSE."""
    return "TRUE" if value else "FALSE"


# the arguments of cfa() and sem() in the order of their signature (positional arguments are
# taken in it)
_FIT_ARGUMENTS = ["model", "data", "std_lv", "missing", "meanstructure", "fixed_x", "ordered",
                  "estimator", "parameterization"]


def _given_arguments(frame, signature=None):
    """
    The arguments a call of cfa() or sem() gives, in the order given (the positional ones first,
    in the order of the signature), read from the bytecode of the frame that runs the call: the
    keyword names are the constant before CALL_KW (Python 3.13 and later) or of KW_NAMES before
    CALL (3.11 and 3.12).

    Parameters:
    frame (frame): the frame of the caller of cfa() or sem().
    signature (list, optional): the names of the parameters of the function called, in order.
    Defaults to the parameters of cfa() and sem().

    Returns:
    list or None: The names of the arguments given; None when the call cannot be read (no frame,
    or a call with *args or **kwargs).

    Examples:
    >>> import inspect
    >>> def cfa(model, data, std_lv=False, missing="listwise", meanstructure=False, fixed_x=True,
    ...         ordered=None, estimator=None, parameterization="delta"):
    ...     return _given_arguments(inspect.currentframe().f_back)
    >>> cfa("F =~ x1 + x2 + x3", None, ordered=True, std_lv=False)
    """
    import dis
    if frame is None:
        return None
    try:
        instructions = list(dis.get_instructions(frame.f_code))
    except (TypeError, ValueError):
        return None
    # f_lasti is the offset of the call, or in Python 3.11 and 3.12 that of its last inline cache
    # entry, which dis leaves out: the call is the last instruction up to there
    index = sum(ins.offset <= frame.f_lasti for ins in instructions) - 1
    if index < 1 or instructions[index].opname not in ("CALL", "CALL_KW"):
        return None
    call, keywords, previous = instructions[index], [], instructions[index - 1]
    if previous.opname == "PRECALL":  # Python 3.11 has it between KW_NAMES and CALL
        previous = instructions[index - 2]
    if call.opname == "CALL_KW":
        if previous.opname != "LOAD_CONST" or not isinstance(previous.argval, tuple):
            return None
        keywords = list(previous.argval)
    elif previous.opname == "KW_NAMES":  # its argval is unknown to Python 3.11's dis
        keywords = list(frame.f_code.co_consts[previous.arg])
    signature = _FIT_ARGUMENTS if signature is None else signature
    positional = call.arg - len(keywords)
    if positional < 0 or positional > len(signature):
        return None
    return list(signature[:positional]) + keywords


def _parameterization(parameterization):
    """lavaan lowercases the parameterization ("Theta" works); ValueError for anything but delta and theta."""
    value = str(parameterization).lower()
    if value not in ("delta", "theta"):
        raise ValueError(f'invalid value in parameterization option: "{parameterization}"')
    return value


def _incremental(t, df, tb, dfb):
    """lavaan's incremental fit indices from a model and a baseline test statistic."""
    cfi_den = max(tb - dfb, t - df, 0)
    # lavaan's lav_fit_ifi: 1 when the baseline statistic is below df, NA when equal
    ifi = 1.0 if tb - df < 0 else np.nan if abs(tb - df) < 1.5e-8 else (tb - t) / (tb - df)
    if df == 0:  # lavaan: TLI, NNFI, RFI and NFI are 1 for a just identified model
        return {"cfi": 1 - max(t - df, 0) / cfi_den if cfi_den > 0 else 1.0, "tli": 1.0, "nnfi": 1.0, "rfi": 1.0,
                "nfi": 1.0, "pnfi": 0.0, "ifi": ifi, "rni": 1 - (t - df) / (tb - dfb)}
    # lavaan's lav_fit_rfi and lav_fit_nfi: NA when df exceeds the baseline df; RFI is 1 when the
    # model's statistic per df is above the baseline's
    rfi_num = (tb / dfb) - (t / df)
    rfi = np.nan if df > dfb else 1.0 if rfi_num < 0 or tb / dfb < 0 else rfi_num / (tb / dfb)
    return {"cfi": 1 - max(t - df, 0) / cfi_den if cfi_den > 0 else 1.0,
            "tli": ((tb / dfb) - (t / df)) / ((tb / dfb) - 1),
            "nnfi": ((tb / dfb) - (t / df)) / ((tb / dfb) - 1),
            "rfi": rfi,
            "nfi": np.nan if df > dfb else (tb - t) / tb,
            "pnfi": (df / dfb) * (tb - t) / tb,
            "ifi": ifi,
            "rni": 1 - (t - df) / (tb - dfb)}


def _rmsea(t, df, n, suffix):
    """RMSEA with its 90% interval and close-fit tests (lavaan, sample size N)."""
    if df == 0:  # lavaan: RMSEA and its interval are 0, the p values NA
        out = {f"rmsea{suffix}": 0.0, f"rmsea.ci.lower{suffix}": 0.0, f"rmsea.ci.upper{suffix}": 0.0,
               f"rmsea.pvalue{suffix}": np.nan, f"rmsea.notclose.pvalue{suffix}": np.nan}
        if not suffix:
            out.update({"rmsea.ci.level": 0.90, "rmsea.close.h0": 0.05, "rmsea.notclose.h0": 0.08})
        return out

    def ncp_bound(probability):
        if scipy.stats.chi2.cdf(t, df) < probability:
            return 0.0
        return scipy.optimize.brentq(lambda ncp: scipy.stats.ncx2.cdf(t, df, ncp) - probability
                                     if ncp > 0 else scipy.stats.chi2.cdf(t, df) - probability, 0, max(10 * t, 100))
    lower = ncp_bound(0.95)
    upper = ncp_bound(0.05)
    out = {f"rmsea{suffix}": np.sqrt(max(t - df, 0) / (df * n)),
           f"rmsea.ci.lower{suffix}": np.sqrt(lower / (df * n)),
           f"rmsea.ci.upper{suffix}": np.sqrt(upper / (df * n)),
           f"rmsea.pvalue{suffix}": 1 - scipy.stats.ncx2.cdf(t, df, 0.05 ** 2 * df * n),
           f"rmsea.notclose.pvalue{suffix}": scipy.stats.ncx2.cdf(t, df, 0.08 ** 2 * df * n)}
    if not suffix:
        out.update({"rmsea.ci.level": 0.90, "rmsea.close.h0": 0.05, "rmsea.notclose.h0": 0.08})
    return out
