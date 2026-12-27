# -*- coding: utf-8 -*-
"""
A small structural equation modeling engine that reproduces lavaan for the
models rwf fits: confirmatory factor analysis and structural models with
latent and observed variables, estimated by maximum likelihood.

It reads lavaan model syntax (=~, ~, ~~, intercepts y ~ 1, fixed values such
as 0.8*x or y ~ 0*1, NA*x to free a parameter, start(1)*x, ";" or new lines
between statements, # comments) and adds lavaan's automatic parameters: the first loading of each
factor fixed to 1 (or the factor variances fixed to 1 with std_lv=True),
residual variances of every observed and latent variable, and covariances
among exogenous latent variables. Estimates minimize lavaan's ML discrepancy
with the sample covariance computed with divisor N; standard errors come
from the expected information, as lavaan's defaults.

Labels and constraints, as lavaan: parameters sharing a label (a*x1 + a*x2)
are equal; a label shared with a fixed parameter fixes them all; linear
equality constraints (a == b, a == 2*b + 0.1) are kept exactly; defined
parameters (ab := a*b) are reported with delta-method standard errors and
their standardized values. The estimates and standard errors are lavaan's
for the constrained model, npar counts the free parameters less the
constraints, and modification indices respect the constraints (as lavaan's,
which test the model's parameters, not the constraints themselves).

Observed variables in regressions, as lavaan (conditional.x = FALSE): its
classes of variables (lav_pt_vnames: indicators, outcomes, predictors) and
their order; its automatic rows (auto.cov.lv.x, auto.cov.y: covariances of
outcomes that predict nothing); fixed.x (the default), which fixes the
predictors' variances, covariances and means at their sample values (divisor
N), leaves their moments out of the degrees of freedom and their marginal
likelihood out of logl, and with missing="ml" drops cases without a
predictor; and lavaan's LISREL representation (lav_lisrel), in which observed
variables in regressions are dummy latent variables, which inspect(), the
derivatives and lavPredict's factor scores follow. A predictor the syntax
gives a variance or covariance is random (lavaan's warning).

Mean structures, as lavaan: with meanstructure=True, missing="ml" or
intercepts in the syntax, every observed variable gets a free intercept and
every latent variable a mean fixed at 0 unless the syntax says otherwise
(F ~ 1 frees it); with complete data the ML discrepancy and the expected
information gain the mean term (ybar - mu)' Sigma^-1 (ybar - mu).

The fit measures follow lavaan's lav_fit_* functions, also at their edges
(df = 0): the GFI from Browne's residual-based statistic, the classic GFI
with lavaan's ML weights, the RMSEA and GFI intervals with R's uniroot.

Higher-order factors (a latent variable on the right of =~, to any depth) follow lavaan's rules: the
first-order factors keep a residual variance and no covariances among them, the factor on top has a
free variance (std_lv fixes both kinds to 1).

Inequality (a > 0) and non-linear equality (a == b*c) constraints are solved by SLSQP, with lavaan's
augmented-information inverse over the equality constraints and the active inequalities (<= and >=
are < and >; a constraint may name a := parameter or lavaan's .pN. labels).

Missing data and categorical indicators: missing="ml" is lavaan's full information maximum
likelihood (standard errors from the observed information, as lavaan's); ordered= (or ordered pandas
Categoricals) fits lavaan's categorical CFA with the ordinal engine (pwf._ordinal: WLSMV, ULSMV,
DWLS, ULS, WLSM and ULSM, delta or theta parameterization). simulate_data is lavaan's simulateData
on R's random numbers (pwf.set_seed).

Multiple groups, as lavaan's group =, group.equal and group.partial (_GroupFit): one block of
the model per group, lavaan's labels and equality constraints across the groups, the ML discrepancy
sum_g (n_g / N) F_g, and lavaan's fit measures of the whole model (the RMSEA times sqrt(G), the SRMR
and the classic GFI as the n_g / N weighted means of the groups'). Every group has a mean structure.
lavaan's modifiers c(...) give each group its own values, start values or labels (a label in several
groups makes them equal).

Not supported: conditional.x (cfa() and sem() have no conditional_x argument: a TypeError); these
raise NotImplementedError: missing="pairwise" and
"available.cases", every estimator but ML on continuous data, WLS with ordered indicators, with
ordered indicators regressions on observed variables and a mix of ordered and continuous
indicators, and with groups ordered indicators and missing="ml".
"""
import ast
import inspect
import re
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

try:
    from . import _ldouble as _ld  # R's long double on every platform
    from ._ordinal import _NAME, _lavaan_statements, _linear, _parse_term
    from ._rcompat import _blas_chol, r_chol, r_cov, r_deparse_call, r_label, r_optim_bfgs, r_uniroot
except ImportError:
    import _ldouble as _ld
    from _ordinal import _NAME, _lavaan_statements, _linear, _parse_term
    from _rcompat import _blas_chol, r_chol, r_cov, r_deparse_call, r_label, r_optim_bfgs, r_uniroot

_OPERATORS = ("=~", "~~", "~")


def _parse(model):
    """
    lavaan model syntax as parameter statements and the user's constraints and definitions.

    Statements are dicts lhs, op, rhs, fixed, label, start and free; a parameter named twice ("start(1)*x +
    a*x") is one statement with all its modifiers. The constraints and definitions keep their order in the
    syntax, as lavaan's parameter table: {"op": "==", "lhs", "rhs" (lavaan's text, without spaces),
    "linear": ({label: coefficient}, constant)} meaning sum(coefficient * label) == constant, and
    {"op": ":=", "lhs": name, "rhs": expression}.
    """
    statements, extras, index = [], [], {}
    for line in _lavaan_statements(model):
        if ":=" in line:
            name, expression = (part.strip() for part in line.split(":=", 1))
            if not re.fullmatch(_NAME, name):
                raise ValueError(f"invalid name of a defined parameter {name!r}")
            extras.append({"op": ":=", "lhs": name, "rhs": expression.replace(" ", "")})
            continue
        if "==" in line:
            left, right = line.split("==", 1)
            try:
                a, constant_a = _linear(left)
                b, constant_b = _linear(right)
            except NotImplementedError:  # a non-linear equality (a == b*c): solved by the constrained optimizer
                extras.append({"op": "==", "lhs": left.replace(" ", ""), "rhs": right.replace(" ", ""),
                               "linear": None})
                continue
            coefficients = dict(a)
            for label, value in b.items():
                coefficients[label] = coefficients.get(label, 0.0) - value
            extras.append({"op": "==", "lhs": left.replace(" ", ""), "rhs": right.replace(" ", ""),
                           "linear": (coefficients, constant_b - constant_a)})
            continue
        if re.search(r"[<>]", line):
            # lavaan reads <= as < and >= as >
            left, sign, right = re.split(r"(<=?|>=?)", line, maxsplit=1)
            sign = sign[0]
            extras.append({"op": sign, "lhs": left.replace(" ", ""), "rhs": right.replace(" ", ""), "linear": None})
            continue
        op = next((o for o in _OPERATORS if o in line), None)
        if op is None:
            raise ValueError(f"cannot read the model statement {line!r}")
        lhs, rhs = (part.strip() for part in line.split(op, 1))
        if not re.fullmatch(_NAME, lhs):
            raise ValueError(f"invalid variable name {lhs!r}")
        for term in rhs.split("+"):
            term, term_op = term.strip(), op
            if op == "~" and term.split("*")[-1].strip() == "1":
                # an intercept (y ~ 1, y ~ 0*1, F ~ a*1): lavaan's "~1" row, with the usual modifiers
                term_op, name, modifiers = "~1", "", term.rpartition("*")[0]
                _, fixed, label, start, free = _parse_term(f"{modifiers}*intercept" if modifiers else "intercept")
            else:
                name, fixed, label, start, free = _parse_term(term)
            key = (lhs, term_op, name)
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
                statements.append({"lhs": lhs, "op": term_op, "rhs": name, "fixed": fixed, "label": label or "",
                                   "start": start, "free": free})
    return statements, extras


_R_FUNCTIONS = {"sqrt": np.sqrt, "exp": np.exp, "log": np.log, "abs": np.abs}


def _evaluate(expression, values):
    """
    An R arithmetic expression of labels (lavaan's := definitions): numbers, names, + - * / ^ and
    parentheses, sqrt(), exp(), log() and abs(); values maps names to numbers (complex ones too).
    """
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            name = stand_ins.get(node.id, node.id)
            if name not in values:
                raise ValueError(f"{expression!r} names {name!r}, which is not a label or a "
                                 "defined parameter")
            return values[name]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return walk(node.operand) if isinstance(node.op, ast.UAdd) else -walk(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            left, right = walk(node.left), walk(node.right)
            return {ast.Add: lambda: left + right, ast.Sub: lambda: left - right, ast.Mult: lambda: left * right,
                    ast.Div: lambda: left / right, ast.Pow: lambda: left ** right}[type(node.op)]()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _R_FUNCTIONS \
                and len(node.args) == 1 and not node.keywords:
            return _R_FUNCTIONS[node.func.id](walk(node.args[0]))
        raise NotImplementedError(f"the definition {expression!r} is not supported")

    # names with dots (lavaan's .p2. labels, a.b) are no Python names: each gets a stand-in
    stand_ins, of_name = {}, {}

    def stand_in(match):
        name = match.group(0)
        if "." not in name:
            return name
        if name not in of_name:
            of_name[name] = f"_dot{len(of_name)}_"
            stand_ins[of_name[name]] = name
        return of_name[name]

    text = re.sub(r"(?<![0-9A-Za-z_.])(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*", stand_in,
                  expression.replace("^", "**"))
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"cannot read the definition {expression!r}") from error
    return walk(tree)


def _is_number(expression):
    """Whether an expression without labels gives a number (lavaan's numeric bounds 0.5, 1/2)."""
    try:
        return bool(np.isfinite(float(_evaluate(expression, {}))))
    except (ValueError, NotImplementedError, TypeError, ZeroDivisionError):
        return False


def _missing_patterns(x):
    """Rows grouped by which variables are observed: (observed indices, n, mean, covariance with divisor n)."""
    observed_mask = ~np.isnan(x)
    keys, inverse = np.unique(observed_mask, axis=0, return_inverse=True)
    patterns = []
    for k, key in enumerate(keys):
        rows = x[inverse.ravel() == k][:, key]
        mean = rows.mean(axis=0)
        centred = rows - mean
        patterns.append((np.flatnonzero(key), len(rows), mean, centred.T @ centred / len(rows)))
    return patterns


def _em_saturated(x, patterns, tol=1e-12, max_iter=100000):
    """
    Maximum likelihood mean and covariance of incomplete normal data by EM: the unrestricted
    (H1) model lavaan compares a FIML model with.
    """
    p = x.shape[1]
    mu = np.nanmean(x, axis=0)
    sigma = np.diag(np.nanvar(x, axis=0))
    n = sum(n_k for _, n_k, _, _ in patterns)
    for _ in range(max_iter):
        sum_x = np.zeros(p)
        sum_xx = np.zeros((p, p))
        for observed, n_k, mean_k, cov_k in patterns:
            missing = np.setdiff1d(np.arange(p), observed)
            t1 = n_k * mean_k
            t2 = n_k * (cov_k + np.outer(mean_k, mean_k))
            if len(missing) == 0:
                sum_x += t1
                sum_xx += t2
                continue
            b = sigma[np.ix_(missing, observed)] @ np.linalg.inv(sigma[np.ix_(observed, observed)])
            a = mu[missing] - b @ mu[observed]
            conditional = sigma[np.ix_(missing, missing)] - b @ sigma[np.ix_(observed, missing)]
            bt1 = b @ t1
            sum_x[observed] += t1
            sum_x[missing] += n_k * a + bt1
            sum_xx[np.ix_(observed, observed)] += t2
            cross = np.outer(a, t1) + b @ t2
            sum_xx[np.ix_(missing, observed)] += cross
            sum_xx[np.ix_(observed, missing)] += cross.T
            sum_xx[np.ix_(missing, missing)] += (n_k * conditional + n_k * np.outer(a, a) + np.outer(a, bt1)
                                                 + np.outer(bt1, a) + b @ t2 @ b.T)
        new_mu = sum_x / n
        new_sigma = sum_xx / n - np.outer(new_mu, new_mu)
        change = max(np.max(np.abs(new_mu - mu)), np.max(np.abs(new_sigma - sigma)))
        mu, sigma = new_mu, new_sigma
        if change < tol:
            break
    return mu, sigma


def _ncp_interval(x2, df, n, level=0.90):
    """
    lavaan's noncentrality bounds for the RMSEA and GFI intervals (lav_fit_rmsea_ci, lav_fit_gfi_ci): uniroot
    of pchisq(x2, df, ncp) on [0, x2] and [0, max(n, 4 x2)], 0 when a bound does not exist (or df < 1).
    """
    upper_perc, lower_perc = 1 - (1 - level) / 2, (1 - level) / 2

    def cdf(lam):
        return stats.chi2.cdf(x2, df) if lam <= 0 else stats.ncx2.cdf(x2, df, lam)

    def root(probability, upper):
        try:
            return r_uniroot(lambda lam: cdf(lam) - probability, 0, upper)
        except ValueError:  # R's try(uniroot()) gives NA
            return np.nan

    lower = 0.0 if df < 1 or cdf(0) - upper_perc < 0 else root(upper_perc, x2)
    bound = max(n, x2 * 4)
    upper = 0.0 if df < 1 or cdf(bound) - lower_perc > 0 or cdf(0) - lower_perc < 0 else root(lower_perc, bound)
    return lower, upper


def _vmmin(fn, gr, start, maxit=10000, reltol=1e-12, abstol=-np.inf):
    """
    R's optim(method = "BFGS") (vmmin in src/appl/optim.c): a quasi-Newton method with a backtracking line search
    (step reduction 0.2, Armijo constant 1e-4) that restarts from the identity when it stalls. lavaan reaches the
    optimum of models with a mean structure far from their starting values with it, where a Wolfe line search
    (scipy's BFGS) can end in a Heywood optimum. Returns the parameters, the objective and the iteration count.

    A thin wrapper of _rcompat.r_optim_bfgs, the same port of vmmin in R's order of operations
    (this function once had its own numpy copy, which differed from R in the last bits); R's
    iteration count is its gradient count.
    """
    result = r_optim_bfgs(fn, gr, start, reltol=reltol, abstol=abstol, maxit=maxit)
    return result["par"], result["value"], result["counts"][1]


def _positive_definite(sigma):
    """
    lavaan's test of the implied Sigma (lav_model_sigma_extra with its default check.sigma.pd = "chol"): R's chol()
    succeeds. Inf in Sigma can give a factor with NaN or Inf, so the factor must be finite too. A determinant with
    the right sign is not enough: two negative eigenvalues pass that.

    Examples:
    >>> _positive_definite(np.array([[1.0, 0.5], [0.5, 1.0]]))
    True
    >>> _positive_definite(np.diag([-1.0, -2.0, 3.0]))
    False
    """
    factor = r_chol(sigma)
    return factor is not None and bool(np.all(np.isfinite(factor)))


def _inverse(sigma):
    """
    The inverse of a covariance matrix. numpy inverts by LU factorization, which stops at a pivot of exactly 0: a
    numerically singular matrix can have one on one processor and none on another. The inverse is then lavaan's
    (lav_model_sigma_extra): from R's Cholesky factor or, where there is none, MASS::ginv.

    Parameters:
    sigma (numpy.ndarray): The covariance matrix.

    Returns:
    numpy.ndarray: its inverse.

    Examples:
    >>> _inverse(np.array([[2.0, 0.0], [0.0, 4.0]])).tolist()
    [[0.5, 0.0], [0.0, 0.25]]
    >>> _inverse(np.array([[1.0, 1.0], [1.0, 1.0]])).round(6).tolist()  # singular: MASS::ginv
    [[0.25, 0.25], [0.25, 0.25]]
    """
    try:
        return np.linalg.inv(sigma)
    except np.linalg.LinAlgError:
        factor = r_chol(sigma)
        if factor is None:
            return np.linalg.pinv(sigma, rcond=np.sqrt(np.finfo(float).eps))
        half = np.linalg.inv(factor)
        return half @ half.T


def _warn_singular_em(sigma):
    """
    lavaan's warning (lav_mvn_mi_h1_est_moments) that the EM covariance of data with missing = "ml" is singular or
    nearly so: an eigenvalue below 1e-5. The variables with a variance of at most 1e-5 are named V1, V2, ... by
    their position, as in lavaan.

    Parameters:
    sigma (numpy.ndarray): The EM estimate of the covariance matrix.

    Returns:
    None. Warns.

    Examples:
    >>> _warn_singular_em(np.eye(2))
    """
    if not np.all(np.isfinite(sigma)) or np.linalg.eigvalsh(sigma)[0] >= 1e-5:
        return
    names = [f'"V{k + 1}"' for k in np.flatnonzero(np.diag(sigma) <= 1e-5)]
    if names:
        listed = names[0] if len(names) == 1 else f"({', '.join(names)})"
        reason = f"the variances of some variables are (near) zero: {listed}."
    else:
        reason = "its smallest eigenvalue is smaller than 1e-05."
    warnings.warn("The EM estimated variance-covariance matrix (Sigma) is (near) singular: " + reason
                  + " This may cause numerical instabilities; interpret the results with caution.")


def _nfi(x2, df, x2_null, df_null):
    """lavaan's lav_fit_nfi."""
    if df > df_null or np.isclose(x2_null, 0):
        return np.nan
    return (x2_null - x2) / x2_null if df > 0 else 1.0


def _rfi(x2, df, x2_null, df_null):
    """lavaan's lav_fit_rfi."""
    if df > df_null:
        return np.nan
    if df > 0 and df_null > 0:
        t1, t2 = x2_null / df_null - x2 / df, x2_null / df_null
        if not (np.isfinite(t1) and np.isfinite(t2)):
            return np.nan
        return 1.0 if t1 < 0 or t2 < 0 else t1 / t2
    return 1.0


class Parameter:
    def __init__(self, lhs, op, rhs, free, value, user, label="", start=None):
        self.lhs, self.op, self.rhs, self.free, self.value, self.user = lhs, op, rhs, free, value, user
        self.label, self.start = label, start


class SEMFit:
    """A fitted model: parameter table, implied covariance, sample statistics and helpers."""

    def __init__(self, model, data, std_lv=False, missing="listwise", meanstructure=False,
                 fixed_x=True, estimate=True):
        statements, extras = _parse(_group_syntax(model, 1)[0])
        self.model_syntax = model
        self.std_lv = std_lv
        latent = list(dict.fromkeys(s["lhs"] for s in statements if s["op"] == "=~"))
        measured = list(dict.fromkeys(s["rhs"] for s in statements if s["op"] == "=~"))
        # higher-order factors: a latent variable on the right of =~ is lavaan's lv.y (it keeps only a residual
        # variance and no covariances with the other first-order factors); the observed indicators are the rest
        higher = [v for v in latent if v in measured]
        indicators = [v for v in measured if v not in latent]
        regressions = [s for s in statements if s["op"] == "~"]
        eqs_y = list(dict.fromkeys(s["lhs"] for s in regressions))
        eqs_x = list(dict.fromkeys(s["rhs"] for s in regressions))
        # lavaan's variable classes (lav_pt_vnames): outcomes that are no indicators (ov.y), observed predictors
        # that are neither (ov.x), and the order of the observed variables: indicators, outcomes, predictors, then
        # variables named only in covariances (all left-hand sides, then all right-hand sides)
        ov_y = [v for v in eqs_y if v not in latent and v not in indicators]
        ov_x = [v for v in eqs_x if v not in latent and v not in indicators and v not in ov_y]
        covariances = [s for s in statements if s["op"] == "~~"]
        named = [s["lhs"] for s in covariances] + [s["rhs"] for s in covariances]
        named += [s["lhs"] for s in statements if s["op"] == "~1"]
        observed = list(dict.fromkeys(indicators + ov_y + ov_x + [v for v in named if v not in latent]))
        # a predictor the syntax gives a variance, covariance or intercept is random, not exogenous (lavaan warns)
        random_x = [v for v in ov_x if v in named]
        if random_x:
            warnings.warn("model syntax contains variance/covariance/intercept formulas involving (an) exogenous "
                          f"variable(s): [{' '.join(random_x)}]; these variables will now be treated as random "
                          "introducing additional free parameters. If you wish to treat those variables as fixed, "
                          "remove these formulas from the model syntax. Otherwise, consider adding the fixed_x = "
                          "FALSE option.")
        ov_x = [v for v in ov_x if v not in random_x]
        self.latent, self.observed = latent, observed
        self.ov_x, self.fixed_x = ov_x, fixed_x
        self.endogenous = [v for v in eqs_y if v in latent]
        lv_x = [v for v in latent if v not in eqs_y and v not in higher]  # lavaan's lv.x: latent variables that depend on nothing
        # lavaan's lv.y and ov.y: outcomes that predict nothing; their residuals covary (auto.cov.y)
        pure_y = [v for v in latent if v in eqs_y and v not in eqs_x and v not in higher]
        pure_y += [v for v in observed if v in eqs_y and v not in eqs_x and v not in indicators]

        table = []
        first_indicator = {}
        for s in statements:
            fixed = s["fixed"]
            if s["op"] == "=~" and s["lhs"] not in first_indicator:
                first_indicator[s["lhs"]] = s["rhs"]
                if fixed is None and not s["free"] and not std_lv:
                    fixed = 1.0
            table.append(Parameter(s["lhs"], s["op"], s["rhs"], fixed is None, 0.0 if fixed is None else fixed, True,
                                   s["label"], s["start"]))
        # lavaan: a label shared with a fixed parameter fixes every parameter with that label at its value
        fixed_labels = {}
        for prm in table:
            if prm.label and not prm.free:
                fixed_labels.setdefault(prm.label, prm.value)
        for prm in table:
            if prm.free and prm.label in fixed_labels:
                prm.free, prm.value = False, fixed_labels[prm.label]
        labels = {prm.label for prm in table if prm.label}
        defined = [extra["lhs"] for extra in extras if extra["op"] == ":="]
        clash = [name for name in defined if name in labels or defined.count(name) > 1]
        if clash:
            raise ValueError(f"the defined parameter {clash[0]!r} is already a label or defined twice")
        self._extras = extras
        existing = {(p.lhs, p.op, p.rhs) for p in table} | {(p.rhs, p.op, p.lhs) for p in table if p.op == "~~"}

        def add(lhs, rhs, free=True, value=0.0, exo=False):
            if (lhs, "~~", rhs) not in existing:
                existing.update({(lhs, "~~", rhs), (rhs, "~~", lhs)})
                table.append(Parameter(lhs, "~~", rhs, free, value, False))
                table[-1].exo = exo

        # lavaan's automatic rows (lav_pt_flat), in its order
        for name in observed:
            if name not in ov_x:
                add(name, name)
        for name in latent:
            # lavaan's std.lv fixes every latent (residual) variance to 1, endogenous ones included
            add(name, name, free=not std_lv, value=1.0 if std_lv else 0.0)
        for i, a in enumerate(lv_x):  # auto.cov.lv.x
            for b in lv_x[i + 1:]:
                add(a, b)
        for i, a in enumerate(pure_y):  # auto.cov.y
            for b in pure_y[i + 1:]:
                add(a, b)
        for j, a in enumerate(ov_x):  # the predictors' (co)variances: fixed at the sample's with fixed.x
            for b in ov_x[j:]:
                add(a, b, free=not fixed_x, exo=fixed_x)
        if missing not in ("listwise", "ml"):
            raise ValueError('missing must be "listwise" or "ml"')
        self.missing = missing
        # lavaan adds a mean structure with missing = "ml" and when the syntax has intercepts
        self.meanstructure = meanstructure or missing == "ml" or any(prm.op == "~1" for prm in table)
        if self.meanstructure:
            for name in observed:  # free intercepts (int.ov.free), the fixed predictors' at their means
                if (name, "~1", "") not in existing:
                    table.append(Parameter(name, "~1", "", not (fixed_x and name in ov_x), 0.0, False))
                    table[-1].exo = fixed_x and name in ov_x
            for name in latent:  # latent means fixed at 0 (int.lv.free = FALSE) unless the syntax frees them
                if (name, "~1", "") not in existing:
                    table.append(Parameter(name, "~1", "", False, 0.0, False))
        for prm in table:
            prm.exo = getattr(prm, "exo", False)
        self.table = table
        self._setup_representation()

        absent = [v for v in observed if v not in data.columns]
        if absent:
            raise ValueError("data has no column " + ", ".join(absent))
        values = data[observed].apply(pd.to_numeric, errors="coerce")
        if missing == "listwise":
            values = values.dropna()
        else:
            if fixed_x and ov_x:  # lavaan drops the cases without a fixed predictor
                incomplete = values[ov_x].isna().any(axis=1)
                if incomplete.any():
                    warnings.warn(f"{int(incomplete.sum())} cases were deleted due to missing values in exogenous "
                                  "variable(s), while fixed_x = TRUE.")
                values = values[~incomplete]
            else:
                incomplete = pd.Series(False, index=values.index)
            # lav_data_full warns about the empty cases it ignores, by their row numbers in the data
            empty = values.isna().all(axis=1).to_numpy()
            if empty.any():
                numbers = np.flatnonzero(~incomplete.to_numpy())[empty] + 1
                warnings.warn("some cases are empty and will be ignored: "
                              + " ".join(str(k) for k in numbers) + ".")
            values = values.dropna(how="all")
        self.data = values
        self.n = len(values)
        self.p, self.m = len(observed), len(self.lv_names)
        self.free = [p for p in table if p.free]
        self._setup_constraints()
        x = values.to_numpy(dtype=float)
        if missing == "listwise":
            self.sample_mean = x.mean(axis=0)
            centred = x - self.sample_mean
            self.sample_cov = centred.T @ centred / self.n
            if _blas_chol(self.sample_cov) is None:
                # numerically singular: whether lavaan's chol() stops follows from the last bits, which numpy's
                # product computes differently on another processor, so the matrix is R's cov(), as lavaan's
                self.sample_cov = (self.n - 1) / self.n * r_cov(x, use="pairwise")
            self._start_cov = self.sample_cov
        else:
            self._patterns = _missing_patterns(x)
            self.sample_mean, self.sample_cov = _em_saturated(x, self._patterns)
            _warn_singular_em(self.sample_cov)
            # lavaan's lavsamplestats@cov, which the residual variances start from: the pairwise covariances
            # (R's cov(use = "pairwise")) times (N - 1) / N, not the EM estimate the loadings start from
            self._start_cov = values.cov().to_numpy() * (self.n - 1) / self.n
        ov = self._index["ov"]
        for prm in table:  # fixed.x: the predictors' sample (co)variances and means, divisor N
            if prm.exo and prm.op == "~~":
                prm.value = self.sample_cov[ov[prm.lhs], ov[prm.rhs]]
            elif prm.exo:
                prm.value = self.sample_mean[ov[prm.lhs]]
        if not estimate:  # one group of a multi-group fit (_GroupFit starts and estimates it)
            return
        self._start()
        self._estimate()

    def _setup_representation(self):
        """
        lavaan's LISREL representation (lav_lisrel, conditional.x = FALSE): observed variables in regressions,
        and those sharing a covariance with them or with a latent variable, become dummy latent variables (lambda
        1, no residual of their own); the latent variables are the model's followed by the dummies in the order of
        the observed variables. Each parameter's matrix and position: lambda, theta, psi, beta, nu or alpha.
        """
        latent, observed = self.latent, self.observed
        regressions = [p for p in self.table if p.op == "~"]
        names = list(dict.fromkeys([p.lhs for p in regressions] + [p.rhs for p in regressions]))
        dummy = {v for v in names if v not in latent}
        covariances = [p for p in self.table if p.op == "~~"]
        linked = [p for p in covariances if p.lhs in dummy or p.rhs in dummy]
        lhs_linked, rhs_linked = {p.lhs for p in linked}, {p.rhs for p in linked}
        linked += [p for p in covariances if p.lhs in lhs_linked or p.rhs in rhs_linked]
        dummy |= {v for p in linked for v in (p.lhs, p.rhs)}
        dummy |= {p.lhs for p in covariances if p.lhs in observed and p.rhs in latent}
        dummy |= {p.rhs for p in covariances if p.lhs in latent and p.rhs in observed}
        self.dummies = [v for v in observed if v in dummy]
        self.lv_names = latent + self.dummies
        self._index = {"ov": {v: i for i, v in enumerate(observed)}, "lv": {v: i for i, v in enumerate(self.lv_names)}}
        ov, lv = self._index["ov"], self._index["lv"]
        for prm in self.table:
            if prm.op == "=~":
                prm.where = ("beta", lv[prm.rhs], lv[prm.lhs]) if prm.rhs in lv else ("lambda", ov[prm.rhs],
                                                                                       lv[prm.lhs])
            elif prm.op == "~":
                prm.where = ("beta", lv[prm.lhs], lv[prm.rhs])
            elif prm.op == "~1":
                prm.where = ("alpha", lv[prm.lhs], 0) if prm.lhs in lv else ("nu", ov[prm.lhs], 0)
            elif prm.lhs in lv:
                prm.where = ("psi", lv[prm.lhs], lv[prm.rhs])
            else:
                prm.where = ("theta", ov[prm.lhs], ov[prm.rhs])

    # ------------------------------------------------------------------ labels and constraints
    def _setup_constraints(self):
        """
        The free parameters as functions of the parameters the optimizer moves, values = offset + jac @ theta:
        parameters sharing a label share one value, and the linear equality constraints restrict those values
        to an affine subspace of which theta are the coordinates (lavaan's reparameterization of linear
        equality constraints). Without labels and constraints theta are the free parameters themselves.
        """
        keys, slot_of = {}, []
        for k, prm in enumerate(self.free):
            key = prm.label or f"#{k}"
            keys.setdefault(key, len(keys))
            slot_of.append(keys[key])
        slots = np.zeros((len(self.free), len(keys)))
        slots[np.arange(len(self.free)), slot_of] = 1.0
        # lavaan's .pN. labels: the parameter in row N of the table; the defined parameters (:=)
        self._plabels = {}
        for name in set(re.findall(r"(?<![0-9A-Za-z_.])\.p([0-9]+)\.", " ".join(
                e["lhs"] + " " + e["rhs"] for e in self._extras))):
            row = int(name) - 1
            if not 0 <= row < len(self.table) or not self.table[row].free:
                raise ValueError(f"a constraint names .p{name}., which is not a free parameter")
            self._plabels[f".p{name}."] = row
        key_of = dict((label, label) for label in keys)
        for plabel, row in self._plabels.items():
            k = next(j for j, prm in enumerate(self.free) if prm is self.table[row])
            key_of[plabel] = self.free[k].label or f"#{k}"
        self._defined = {e["lhs"]: e["rhs"] for e in self._extras if e["op"] == ":="}
        for e in self._extras:
            if e["op"] == "==" and e["linear"] is not None and any(
                    label in self._defined for label in e["linear"][0]):
                e["linear"] = self._linearize(e)  # None when the equality is not linear
        linear = [extra["linear"] for extra in self._extras if extra["op"] == "==" and extra["linear"] is not None]
        self._nonlinear_eq = [e for e in self._extras if e["op"] == "==" and e["linear"] is None]
        self._inequalities = [e for e in self._extras if e["op"] in (">", "<")]
        self._active_jac = None  # the active constraints' Jacobian in theta, set by the constrained optimizer
        names = r"(?<![0-9A-Za-z_.])(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*"
        labels = {prm.label for prm in self.free if prm.label}
        # a multi-group fit: lavaan finds only the labels written as such, not those of c(...)
        plain = getattr(self, "_plain_labels", None)
        for e in self._inequalities:
            # a simple bound: one parameter's label against a constant (lavaan turns these into box
            # bounds of the optimizer); not a := parameter or a .pN. label (lavaan keeps their row).
            # lav_parse_final_operations: only with the label on the left (0.5 > a keeps its row)
            # and a right side that evaluates to a number (sqrt(2) too)
            left, right = e["lhs"], e["rhs"]
            e["simple"] = left in labels and _is_number(right) and (plain is None or left in plain)
        # lavaan's hidden "==" rows of shared labels, one for every parameter after the first with a
        # label
        self._system_eq = len(self.free) - len(keys)
        # lav_con_parse: cin.simple.only, every inequality a simple bound and no linear equality
        # (shared labels are linear equalities too, as lavaan's default ceq.simple = FALSE)
        cin_simple_only = bool(self._inequalities) and not linear and not self._system_eq \
            and all(e["simple"] for e in self._inequalities)
        # lavaan's augmented information contains the active simple bounds only on its nlminb path:
        # cin.simple.only and no non-linear equality. Otherwise they are box bounds of
        # nlminb.constr, whose parameter keeps its se.
        self._bounds_in_information = cin_simple_only and not self._nonlinear_eq
        # lav_test_df: with cin.simple.only the non-linear equalities are not credited in df; and
        # lav_model_loglik's npar of AIC and BIC does not subtract them either
        self._df_missing_credit = len(self._nonlinear_eq) if cin_simple_only else 0
        allowed = set(key_of) | set(self._defined)
        for extra in self._nonlinear_eq + self._inequalities:
            for name in re.findall(names, extra["lhs"] + " " + extra["rhs"]):
                if name not in allowed and not re.fullmatch(r"sqrt|exp|log|abs", name):
                    raise ValueError(f"a constraint names {name!r}, which is not the label of a free parameter")
        if linear:
            a = np.zeros((len(linear), len(keys)))
            c = np.zeros(len(linear))
            for i, (coefficients, constant) in enumerate(linear):
                for label, value in coefficients.items():
                    if label not in key_of:
                        raise ValueError(f"a constraint names {label!r}, which is not the label of a free parameter")
                    a[i, keys[key_of[label]]] += value
                c[i] = constant
            _, singular, vt = np.linalg.svd(a)
            rank = int(np.sum(singular > 1e-10 * max(singular.max(), 1.0)))
            p0 = np.linalg.pinv(a) @ c
            if not np.allclose(a @ p0, c, rtol=0, atol=1e-10):
                raise ValueError("the equality constraints contradict each other")
            k = vt[rank:].T
        else:
            p0, k = np.zeros(len(keys)), np.eye(len(keys))
        self._slots, self._slot_p0, self._slot_k = slots, p0, k
        self._jac, self._offset = slots @ k, slots @ p0
        self._constrained = len(keys) < len(self.free) or bool(linear) or bool(self._nonlinear_eq) \
            or bool(self._inequalities)
        # lavaan's npar: the free parameters less the (independent) equality constraints; an inequality
        # constraint, active or not, takes none
        self.npar = k.shape[1] - len(self._nonlinear_eq)

    def _rows(self, theta):
        """The free parameters' values from the optimizer's parameters."""
        if not self._constrained:
            return np.asarray(theta, dtype=float)
        return self._offset + self._jac @ np.asarray(theta, dtype=float)

    def _theta(self, rows):
        """The optimizer's parameters of free parameters' values: the first value of each label, projected on the
        constraints."""
        rows = np.asarray(rows, dtype=float)
        if not self._constrained:
            return rows
        first = np.array([rows[np.flatnonzero(self._slots[:, j])[0]] for j in range(self._slots.shape[1])])
        return self._slot_k.T @ (first - self._slot_p0)

    def _constrained_inverse(self, information):
        """
        The inverse of an information matrix of the free parameters under the constraints, J (J' I J)^-1 J':
        what lavaan's augmented inverse (lav_model_information_augment_invert) gives; the plain inverse without
        constraints.
        """
        if not self._constrained:
            return np.linalg.inv(information)
        if self._active_jac is not None and len(self._active_jac):
            # lavaan's lav_model_info_augment_invert: Z (Z' I Z)^-1 Z', Z the null space of the active constraints
            z = self._null_space()
            inner = self._jac.T @ information @ self._jac
            v = z @ np.linalg.solve(z.T @ inner @ z, z.T)
            return self._jac @ ((v + v.T) / 2) @ self._jac.T
        return self._jac @ np.linalg.inv(self._jac.T @ information @ self._jac) @ self._jac.T

    def _null_space(self, first_rows=None):
        """An orthonormal basis (columns) of the null space of the active nonlinear and inequality constraints'
        Jacobian in the optimizer's parameters."""
        _, singular, vt = np.linalg.svd(self._active_jac[:first_rows])
        rank = int(np.sum(singular > 1e-10 * max(singular.max(), 1.0)))
        return vt[rank:].T

    def _linearize(self, extra):
        """
        An equality that names a defined parameter (:=), as lavaan's numeric test of linearity
        (lav_con_linear_idx): ({label: coefficient}, constant) when lhs - rhs is linear in the
        labels (equal complex-step gradients at two points), None otherwise.
        """
        labels = [prm.label for prm in self.free if prm.label] + list(self._plabels)
        labels = list(dict.fromkeys(labels))
        fixed = {prm.label: complex(prm.value) for prm in self.table if prm.label and not prm.free}

        def difference(values):
            names = self._with_definitions(dict(fixed, **values))
            return _evaluate(extra["lhs"], names) - _evaluate(extra["rhs"], names)

        gradients = []
        for point in (np.full(len(labels), 0.5), np.linspace(1.3, 2.1, len(labels))):
            base = dict(zip(labels, point.astype(complex)))
            gradient = []
            for name in labels:
                values = dict(base)
                values[name] += 1e-20j
                gradient.append(np.imag(difference(values)) / 1e-20)
            gradients.append(np.array(gradient))
        if not np.allclose(gradients[0], gradients[1], rtol=0, atol=1e-10):
            return None
        constant = -float(np.real(difference(dict.fromkeys(labels, 0j))))
        return {label: c for label, c in zip(labels, gradients[0]) if c != 0}, constant

    def _with_definitions(self, names):
        """names (label values) with the defined parameters (:=) added, in their order."""
        for extra in self._extras:
            if extra["op"] == ":=":
                names[extra["lhs"]] = _evaluate(extra["rhs"], names)
        return names

    def _constraint_functions(self):
        """The equality (== 0) and inequality (>= 0) constraint values at the optimizer's parameters theta."""
        free_rows = [k for k, prm in enumerate(self.table) if prm.free]
        base = np.array([prm.value for prm in self.table], dtype=float)

        def labels_of(theta):
            values = base.copy()
            values[free_rows] = self._rows(theta)
            names = self._label_values(values)
            return self._with_definitions(names) if self._defined else names

        def equalities(theta):
            values = labels_of(theta)
            return np.array([_evaluate(e["lhs"], values) - _evaluate(e["rhs"], values) for e in self._nonlinear_eq],
                            dtype=float)

        def inequalities(theta):
            values = labels_of(theta)
            out = []
            for e in self._inequalities:
                difference = _evaluate(e["lhs"], values) - _evaluate(e["rhs"], values)
                out.append(difference if e["op"] == ">" else -difference)
            return np.array(out, dtype=float)

        return equalities, inequalities

    @staticmethod
    def _numeric_jacobian(function, theta):
        theta = np.asarray(theta, dtype=float)
        columns = []
        for j in range(len(theta)):
            step = 1e-6 * max(1.0, abs(theta[j]))
            up, down = theta.copy(), theta.copy()
            up[j] += step
            down[j] -= step
            columns.append((function(up) - function(down)) / (2 * step))
        return np.array(columns).T.reshape(len(function(theta)), len(theta))

    # ------------------------------------------------------------------ matrices
    def _where(self, op, lhs, rhs):
        """The matrix and position of a parameter (op, lhs, rhs), as lavaan's representation places it."""
        ov, lv = self._index["ov"], self._index["lv"]
        if op == "=~":
            return ("beta", lv[rhs], lv[lhs]) if rhs in lv else ("lambda", ov[rhs], lv[lhs])
        if op == "~":
            return "beta", lv[lhs], lv[rhs]
        if op == "~1":
            return ("alpha", lv[lhs], 0) if lhs in lv else ("nu", ov[lhs], 0)
        return ("psi", lv[lhs], lv[rhs]) if lhs in lv else ("theta", ov[lhs], ov[rhs])

    def _all_matrices(self, theta=None):
        """lavaan's model matrices: lambda (with 1 for each dummy), theta, psi, beta, nu and alpha."""
        if theta is not None:
            for parameter, value in zip(self.free, theta):
                parameter.value = value
        mats = {"lambda": np.zeros((self.p, self.m)), "theta": np.zeros((self.p, self.p)),
                "psi": np.zeros((self.m, self.m)), "beta": np.zeros((self.m, self.m)), "nu": np.zeros(self.p),
                "alpha": np.zeros(self.m)}
        for name in self.dummies:
            mats["lambda"][self._index["ov"][name], self._index["lv"][name]] = 1.0
        for prm in self.table:
            kind, i, j = prm.where
            if kind in ("nu", "alpha"):
                mats[kind][i] = prm.value
            else:
                mats[kind][i, j] = prm.value
                if kind in ("theta", "psi"):
                    mats[kind][j, i] = prm.value
        return mats

    def _matrices(self, theta=None):
        mats = self._all_matrices(theta)
        return mats["lambda"], mats["theta"], mats["psi"], mats["beta"]

    def implied_mean(self, theta=None):
        """Model-implied means, nu + Lambda (I - B)^-1 alpha (the model's latent means are fixed at 0)."""
        mats = self._all_matrices(theta)
        c = np.linalg.inv(np.eye(self.m) - mats["beta"])
        return mats["nu"] + mats["lambda"] @ c @ mats["alpha"]

    def implied(self, theta=None):
        lam, th, psi, beta = self._matrices(theta)
        c = np.linalg.inv(np.eye(self.m) - beta)
        a = c @ psi @ c.T
        return lam @ a @ lam.T + th

    def _derivatives(self, parameters=None):
        """dSigma/dtheta (p x p) for each (op, lhs, rhs) parameter; by default every free parameter."""
        if parameters is None:
            parameters = [(prm.op, prm.lhs, prm.rhs) for prm in self.free]
        lam, th, psi, beta = self._matrices()
        c = np.linalg.inv(np.eye(self.m) - beta)
        a = c @ psi @ c.T
        ov, lv = self._index["ov"], self._index["lv"]

        def effect(name):
            """How a unit of a variable's disturbance moves the observed variables: through (I - B)^-1 for a
            latent variable or dummy, only itself for any other observed variable."""
            if name in lv:
                return lam @ c[:, lv[name]]
            vector = np.zeros(self.p)
            vector[ov[name]] = 1.0
            return vector

        result = []
        for op, lhs, rhs in parameters:
            # a candidate '~~' may pair an observed variable with a dummy, which has no single matrix position
            kind, i, j = (None, None, None) if op == "~~" else self._where(op, lhs, rhs)
            d = np.zeros((self.p, self.p))
            if op == "~~":
                # a (residual) covariance of two disturbances; for a candidate between a dummy and another
                # observed variable this is lavaan's, which turns that variable into a dummy too
                first, second = effect(lhs), effect(rhs)
                d = np.outer(first, second)
                if lhs != rhs:
                    d = d + d.T
            elif kind == "lambda":
                e = np.zeros((self.p, self.m))
                e[i, j] = 1
                d = e @ a @ lam.T + lam @ a @ e.T
            elif kind == "beta":
                e = np.zeros((self.m, self.m))
                e[i, j] = 1
                dc = c @ e @ c
                d = lam @ (dc @ psi @ c.T + c @ psi @ dc.T) @ lam.T
            result.append(d)  # intercepts (nu, alpha) move the means, not the covariances
        return result

    def _mean_derivatives(self, parameters):
        """dmu/dtheta (length p) for each (op, lhs, rhs) parameter, mu = nu + Lambda (I - B)^-1 alpha."""
        mats = self._all_matrices()
        lam = mats["lambda"]
        c = np.linalg.inv(np.eye(self.m) - mats["beta"])
        eta = c @ mats["alpha"]
        result = []
        for op, lhs, rhs in parameters:
            kind, i, j = self._where(op, lhs, rhs)
            d = np.zeros(self.p)
            if kind == "nu":
                d[i] = 1.0
            elif kind == "alpha":
                d = lam @ c[:, i]
            elif kind == "lambda":
                d[i] = eta[j]
            elif kind == "beta":
                d = lam @ c[:, i] * eta[j]
            result.append(d)
        return result

    def _fixed_x(self):
        """The positions of the fixed predictors (fixed.x) among the observed variables; none without them."""
        return [self._index["ov"][v] for v in self.ov_x] if self.fixed_x else []

    def _without_x(self, d_sigma, d_mu=None):
        """
        The derivatives with the fixed predictors' own moments left out (fixed.x): lavaan's expected information
        zeroes the rows and columns of those moments in the unrestricted model's information, which is the
        same as zeroing the predictors' block of dSigma (and their entries of dmu).
        """
        x = self._fixed_x()
        if not x:
            return d_sigma, d_mu
        d_sigma = [d.copy() for d in d_sigma]
        for d in d_sigma:
            d[np.ix_(x, x)] = 0.0
        if d_mu is not None:
            d_mu = [d.copy() for d in d_mu]
            for d in d_mu:
                d[x] = 0.0
        return d_sigma, d_mu

    def _expected_information(self, parameters):
        """
        Expected information per observation for the given parameters: the complete-data formula,
        or with missing data its sum over the patterns (means included), as lavaan computes it; without the
        fixed predictors' own moments (fixed.x).
        """
        d_sigma = self._derivatives(parameters)
        if self.missing != "ml":
            return self._information(d_sigma, self._mean_derivatives(parameters) if self.meanstructure else None)
        d_sigma, d_mu = self._without_x(d_sigma, self._mean_derivatives(parameters))
        q = len(parameters)
        information = np.zeros((q, q))
        for observed, n_k, _, _ in self._patterns:
            inv = _inverse(self.sigma[np.ix_(observed, observed)])
            products = [inv @ d[np.ix_(observed, observed)] for d in d_sigma]
            means = [inv @ m[observed] for m in d_mu]
            for k in range(q):
                for l in range(k, q):
                    value = 0.5 * np.sum(products[k] * products[l].T) + d_mu[k][observed] @ means[l]
                    information[k, l] += n_k * value
                    if l != k:
                        information[l, k] += n_k * value
        return information / self.n

    def _score(self, parameters):
        """Derivative of -logl / N (lavaan's fmin for complete data) for the given parameters."""
        d_sigma = self._derivatives(parameters)
        if self.missing != "ml":
            inv = _inverse(self.sigma)
            w = inv @ (self.sigma - self.sample_cov) @ inv
            if not self.meanstructure:
                return np.array([0.5 * np.sum(w * d) for d in d_sigma])
            # the mean term (ybar - mu)' Sigma^-1 (ybar - mu) of the discrepancy
            g = inv @ (self.sample_mean - self.implied_mean())
            w = w - np.outer(g, g)
            return np.array([0.5 * np.sum(w * ds) - g @ dm
                             for ds, dm in zip(d_sigma, self._mean_derivatives(parameters))])
        d_mu = self._mean_derivatives(parameters)
        mu = self.implied_mean()
        grad_sigma, grad_mu = np.zeros((self.p, self.p)), np.zeros(self.p)
        for observed, n_k, mean_k, cov_k in self._patterns:
            inv = _inverse(self.sigma[np.ix_(observed, observed)])
            diff = mean_k - mu[observed]
            grad_sigma[np.ix_(observed, observed)] += 0.5 * n_k * (inv - inv @ (cov_k + np.outer(diff, diff)) @ inv)
            grad_mu[observed] -= n_k * inv @ diff
        return np.array([np.sum(grad_sigma * ds) + grad_mu @ dm for ds, dm in zip(d_sigma, d_mu)]) / self.n

    def _information(self, derivatives, mean_derivatives=None):
        """
        Expected information per observation, 0.5 tr(Sigma^-1 dS_k Sigma^-1 dS_l), plus dmu_k' Sigma^-1 dmu_l
        with a mean structure, without the fixed predictors' own moments (fixed.x).
        """
        derivatives, mean_derivatives = self._without_x(derivatives, mean_derivatives)
        inv = _inverse(self.sigma)
        products = [inv @ d for d in derivatives]
        q = len(products)
        information = np.empty((q, q))
        for k in range(q):
            for l in range(k, q):
                value = 0.5 * np.sum(products[k] * products[l].T)
                if mean_derivatives is not None:
                    value += mean_derivatives[k] @ inv @ mean_derivatives[l]
                information[k, l] = information[l, k] = value
        return information

    def _x_logl(self):
        """The fixed predictors' own log-likelihood at their sample moments (lavaan's logl leaves it out)."""
        x = self._fixed_x()
        if not x:
            return 0.0
        logdet = np.linalg.slogdet(self.sample_cov[np.ix_(x, x)])[1]
        return -self.n / 2 * (len(x) * np.log(2 * np.pi) + logdet + len(x))

    # ------------------------------------------------------------------ estimation
    def _fabin_loadings(self):
        """
        lavaan's starting loadings (lav_start with start = "lavaan"): lav_cfa_1fac_fabin, method fabin3, of every
        latent variable measured by observed indicators only (std.lv models keep pwf's simple start). The first
        indicator is the reference; fewer than 4 indicators use lav_cfa_1fac_3ind (a negative triad of
        covariances gives all ones); a negative fixed first loading flips the signs.
        """
        out, ov = {}, self._index["ov"]
        if self.std_lv:
            return out
        for factor in self.latent:
            rows = [prm for prm in self.table if prm.op == "=~" and prm.lhs == factor]
            if not rows or any(prm.rhs not in ov for prm in rows):
                continue
            idx = [ov[prm.rhs] for prm in rows]
            s = self.sample_cov[np.ix_(idx, idx)]
            nvar = len(idx)
            with np.errstate(all="ignore"):
                if nvar < 4:
                    s3 = s
                    if nvar == 1:
                        s3 = np.ones((3, 3))
                    elif nvar == 2:
                        mean_var, max_var = np.mean(np.diag(s)), np.max(np.diag(s))
                        s3 = np.array([[s[0, 0], s[0, 1], mean_var], [s[1, 0], s[1, 1], s[1, 0]],
                                       [mean_var, s[1, 0], max_var]])
                    s11, s22, s33 = s3[0, 0], s3[1, 1], s3[2, 2]
                    s21, s31, s32 = s3[1, 0], s3[2, 0], s3[2, 1]
                    neg = s21 * s31 * s32 < 0
                    lower_psi = s11 - 0.9 * s11
                    l2, l3 = s32 / s31, s32 / s21
                    bounds = [np.sqrt(s22 / lower_psi), np.sqrt(s33 / lower_psi)]
                    l2 = min(max(-bounds[0], l2), bounds[0])
                    l3 = min(max(-bounds[1], l3), bounds[1])
                    lam = np.array([1.0, l2, l3])[:nvar]
                else:
                    neg = False
                    lam = np.ones(nvar)
                    lower_psi = s[0, 0] - 0.9 * s[0, 0]
                    for i in range(1, nvar):
                        rest = [j for j in range(nvar) if j not in (0, i)]
                        s23, s31, s33 = s[i, rest], s[rest, 0], s[np.ix_(rest, rest)]
                        try:
                            tmp = np.linalg.solve(s33, s31)
                            lam[i] = np.sum(s23 * tmp) / np.sum(s31 * tmp)
                        except np.linalg.LinAlgError:
                            lam[i] = np.sum(s23 * s31) / np.sum(s31 ** 2)
                        bound = np.sqrt(s[i, i] / lower_psi)
                        lam[i] = min(max(-bound, lam[i]), bound)
            lam = np.where(np.isfinite(lam), lam, 1.0)
            if neg:
                lam = np.ones(nvar)
            first = rows[0]
            if not first.free and first.value < 0:
                lam = -lam
            for prm, value in zip(rows, lam):
                out[(factor, prm.rhs)] = float(value)
        return out

    def _consistent_mean_start(self):
        """
        A second starting point for models with free latent means: lavaan starts them at 0 while the intercepts
        start at the sample means, which is inconsistent when a marker's intercept is fixed and the data are far
        from 0. Here a latent mean starts at the marker's mean less its fixed intercept, and the other
        indicators' intercepts at their mean less loading x latent mean. None when there is no free latent mean.
        """
        ov = self._index["ov"]
        values = np.array([prm.value for prm in self.free], dtype=float)
        alpha = {}
        for k, prm in enumerate(self.free):
            if prm.op == "~1" and prm.lhs in self.latent:
                loadings = [q for q in self.table if q.op == "=~" and q.lhs == prm.lhs and q.rhs in ov]
                fixed = [q for q in loadings if not q.free and q.value != 0]
                if not fixed:
                    continue
                marker = fixed[0]
                nu = next((q.value for q in self.table if q.op == "~1" and q.lhs == marker.rhs and not q.free), 0.0)
                values[k] = alpha[prm.lhs] = (self.sample_mean[ov[marker.rhs]] - nu) / marker.value
        if not alpha:
            return None
        for k, prm in enumerate(self.free):
            if prm.op == "~1" and prm.lhs in ov:
                for q in self.table:
                    if q.op == "=~" and q.rhs == prm.lhs and q.lhs in alpha:
                        values[k] = self.sample_mean[ov[prm.lhs]] - q.value * alpha[q.lhs]
                        break
        return values

    def _start(self):
        """
        Simple starting values: residual variances half the observed (a random predictor's its whole variance),
        latent variances 0.05, covariances among random predictors the sample's. With missing = "ml" (lav_start)
        the residual variances use the pairwise variances, and a random predictor's (co)variances the EM
        estimate times (N - 1) / N.
        """
        s = self.sample_cov
        ov = self._index["ov"]
        predictors = {p.rhs for p in self.table if p.op == "~"} - {p.lhs for p in self.table if p.op == "~"}
        marker = {}
        for prm in self.table:
            if prm.op == "=~" and not prm.free:
                marker.setdefault(prm.lhs, prm.rhs)
        fabin = self._fabin_loadings()
        for prm in self.free:
            if prm.op == "=~" and (prm.lhs, prm.rhs) in fabin:
                prm.value = fabin[(prm.lhs, prm.rhs)]
            elif prm.op == "=~" and prm.rhs not in ov:  # a higher-order loading: lavaan's start 1
                prm.value = 1.0
            elif prm.op == "=~":
                ref = marker.get(prm.lhs)
                if ref is not None and ref != prm.rhs and ref in ov:  # a latent marker (mixed indicators): the simple start
                    i, j = ov[prm.rhs], ov[ref]
                    prm.value = s[i, j] / s[j, j] if s[j, j] > 0 else 1.0
                else:
                    prm.value = np.sqrt(np.mean(np.diag(s))) * 0.7
            elif prm.op == "~~" and prm.lhs in ov and prm.rhs in ov:
                i, j = ov[prm.lhs], ov[prm.rhs]
                if prm.lhs in predictors and prm.rhs in predictors:  # a random predictor's (co)variance
                    prm.value = s[i, j] * ((self.n - 1) / self.n if self.missing == "ml" else 1.0)
                else:
                    prm.value = 0.5 * self._start_cov[i, i] if i == j else 0.0
            elif prm.op == "~~" and prm.lhs == prm.rhs:
                prm.value = 0.05
            elif prm.op == "~1":
                prm.value = self.sample_mean[ov[prm.lhs]] if prm.lhs in ov else 0.0  # lavaan: latent means at 0
            else:
                prm.value = 0.0
            if prm.start is not None:  # start(1)*x
                prm.value = prm.start

    def _simple_start(self, means=False):
        """
        lavaan's start = "simple" of lav_model_est (attempts 3 and 4 of optim.attempts): free
        loadings 0.7, free variances 1 and every other free parameter 0; start() values are not
        used. With means=True (pwf's own, not lavaan's) the intercepts of observed variables start
        at their sample means.
        """
        ov = self._index["ov"]
        out = np.array([0.7 if prm.op == "=~" else 1.0 if prm.op == "~~" and prm.lhs == prm.rhs
                        else 0.0 for prm in self.free])
        if means:
            for k, prm in enumerate(self.free):
                if prm.op == "~1" and prm.lhs in ov:
                    out[k] = self.sample_mean[ov[prm.lhs]]
        return out

    def _parscale(self):
        """
        lavaan's optim.parscale = "standardized" (lav_model_est_parscale, attempts 2 and 4 of
        optim.attempts): the standardized value of each free parameter when every parameter is 1
        (lav_standardize_all with cov.std = FALSE). The observed variances are
        lavsamplestats@var; without std.lv a latent variance is its marker's variance / marker
        loading^2 (all 1 when the model has dummy latent variables, as lavaan's count of latent
        variables then differs). Values that are not positive and finite are 1.
        """
        ov = self._index["ov"]
        sd = np.sqrt(np.diag(self._start_cov))
        lv_var = dict.fromkeys(self.latent, np.nan)
        if not self.std_lv and not self.dummies:
            for _ in range(4):
                for name in self.latent:
                    if not np.isnan(lv_var[name]):
                        continue
                    markers = [q for q in self.table
                               if q.op == "=~" and q.lhs == name and not q.free and q.value != 0]
                    if not markers:
                        continue
                    marker = markers[0]
                    if marker.rhs in ov:
                        lv_var[name] = sd[ov[marker.rhs]] ** 2 / marker.value ** 2
                    elif marker.rhs in lv_var and not np.isnan(lv_var[marker.rhs]):
                        lv_var[name] = lv_var[marker.rhs] / marker.value ** 2
                if not any(np.isnan(v) for v in lv_var.values()):
                    break
        eta = {name: 1.0 if np.isnan(v) else np.sqrt(v) for name, v in lv_var.items()}

        def sd_of(name):
            return eta[name] if name in eta else sd[ov[name]]

        out = []
        for prm in self.free:
            if prm.op == "=~":
                value = eta[prm.lhs] / sd_of(prm.rhs)
            elif prm.op == "~":
                value = sd_of(prm.rhs) / sd_of(prm.lhs)
            elif prm.op == "~~":
                value = 1.0 / (sd_of(prm.lhs) * sd_of(prm.rhs))
            else:
                value = 1.0 / sd_of(prm.lhs)
            out.append(value)
        out = np.array(out, dtype=float)
        return np.where(np.isfinite(out) & (out > 0), out, 1.0)

    def _runaway(self, rows):
        """
        lavaan's lav_model_est_runaway: free residual variances of observed variables below minus
        their observed variance (the EM estimate with missing = "ml"). Their names; empty when
        none.
        """
        ov = self._index["ov"]
        obs = np.diag(self.sample_cov)
        return [prm.lhs for prm, value in zip(self.free, rows)
                if prm.op == "~~" and prm.lhs == prm.rhs and prm.lhs in ov
                and obs[ov[prm.lhs]] > 0 and value < -obs[ov[prm.lhs]]]

    # ------------------------------------------------------------------ FIML
    def _fiml_logl(self, theta=None):
        """Casewise normal log-likelihood summed over the missing-data patterns; -Inf when the whole Sigma is not
        positive definite, as lavaan's objective is Inf then (lav_model_objective checks Sigma before the
        patterns; a pattern's part can be positive definite when the whole is not)."""
        sigma, mu = self.implied(theta), self.implied_mean()
        if not _positive_definite(sigma):
            return -np.inf
        total = 0.0
        for observed, n_k, mean_k, cov_k in self._patterns:
            sub = sigma[np.ix_(observed, observed)]
            sign, logdet = np.linalg.slogdet(sub)
            if sign <= 0:
                return -np.inf
            diff = mean_k - mu[observed]
            inv = _inverse(sub)
            total -= 0.5 * n_k * (len(observed) * np.log(2 * np.pi) + logdet + np.sum(inv * cov_k)
                                  + diff @ inv @ diff)
        return total

    def _fiml_objective(self, theta):
        value = -self._fiml_logl(theta) / self.n
        return value if np.isfinite(value) else np.inf

    def _fiml_gradient(self, theta):
        sigma, mu = self.implied(theta), self.implied_mean()
        d_sigma = np.zeros((self.p, self.p))
        d_mu = np.zeros(self.p)
        for observed, n_k, mean_k, cov_k in self._patterns:
            inv = _inverse(sigma[np.ix_(observed, observed)])
            diff = mean_k - mu[observed]
            g = inv - inv @ (cov_k + np.outer(diff, diff)) @ inv
            d_sigma[np.ix_(observed, observed)] += 0.5 * n_k * g
            d_mu[observed] -= n_k * inv @ diff
        parameters = [(prm.op, prm.lhs, prm.rhs) for prm in self.free]
        grad = np.array([np.sum(d_sigma * ds) + d_mu @ dm
                         for ds, dm in zip(self._derivatives(parameters), self._mean_derivatives(parameters))])
        return grad / self.n

    def _fiml_hessian(self, theta):
        """Observed information: numerical derivative of the analytic gradient of -logl."""
        q = len(theta)
        hessian = np.empty((q, q))
        for j in range(q):
            step = 1e-5 * max(1.0, abs(theta[j]))
            up, down = theta.copy(), theta.copy()
            up[j] += step
            down[j] -= step
            hessian[:, j] = (self._fiml_gradient(up) - self._fiml_gradient(down)) / (2 * step)
        self._matrices(theta)
        return self.n * (hessian + hessian.T) / 2

    def _discrepancy(self, theta):
        """lavaan's ML discrepancy, with a mean structure + (ybar - mu)' Sigma^-1 (ybar - mu)."""
        sigma = self.implied(theta)
        if not _positive_definite(sigma):  # also by rounding, as with huge variances of opposite signs: infinite
            return np.inf
        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0:
            return np.inf
        inv = _inverse(sigma)
        value = logdet + np.trace(self.sample_cov @ inv) - self._logdet_s - self.p
        if self.meanstructure:
            diff = self.sample_mean - self.implied_mean()
            value += diff @ inv @ diff
        # lav_model_objective_ml: no negative values
        return max(value, 0.0) if np.isfinite(value) else value

    def _gradient(self, theta):
        sigma = self.implied(theta)
        inv = _inverse(sigma)
        w = inv @ (sigma - self.sample_cov) @ inv
        if not self.meanstructure:
            return np.array([np.sum(w * d) for d in self._derivatives()])
        g = inv @ (self.sample_mean - self.implied_mean())
        w = w - np.outer(g, g)
        parameters = [(prm.op, prm.lhs, prm.rhs) for prm in self.free]
        return np.array([np.sum(w * ds) - 2 * g @ dm
                         for ds, dm in zip(self._derivatives(parameters), self._mean_derivatives(parameters))])

    def _constrained_optimum(self, objective, gradient, theta0):
        """The minimum under the non-linear equality and the inequality constraints (SLSQP; lavaan's
        nlminb_constr is an augmented Lagrangian of the same problem)."""
        equalities, inequalities = self._constraint_functions()
        constraints = []
        if self._nonlinear_eq:
            constraints.append({"type": "eq", "fun": equalities,
                                "jac": lambda th: self._numeric_jacobian(equalities, th)})
        if self._inequalities:
            constraints.append({"type": "ineq", "fun": inequalities,
                                "jac": lambda th: self._numeric_jacobian(inequalities, th)})
        theta = np.asarray(theta0, dtype=float)
        # the unconstrained optimum is a good start (the constraints then only move it a little)
        theta = optimize.minimize(objective, theta, jac=gradient, method="BFGS",
                                  options={"gtol": 1e-8, "maxiter": 10000}).x
        result = None
        for _ in range(4):  # restarts tighten the solution
            result = optimize.minimize(objective, theta, jac=gradient, method="SLSQP", constraints=constraints,
                                       options={"ftol": 1e-15, "maxiter": 2000})
            if not np.all(np.isfinite(result.x)):
                raise RuntimeError("the model did not converge")
            moved = np.max(np.abs(result.x - theta))
            theta = result.x
            if moved < 1e-9:
                break
        return result

    def _set_active_constraints(self, theta, gradient):
        """The equality constraints and the active inequalities (lavaan's lav_con_cin_inactive_idx: value within
        1e-5 of 0 and a multiplier of at least 1e-6), as Jacobian rows in theta."""
        equalities, inequalities = self._constraint_functions()
        blocks = []
        if self._nonlinear_eq:
            blocks.append(self._numeric_jacobian(equalities, theta))
        if self._inequalities:
            jac = self._numeric_jacobian(inequalities, theta)
            values = inequalities(theta)
            near = np.flatnonzero((values <= 1e-5) & np.array(
                [self._bounds_in_information or not e["simple"] for e in self._inequalities]))
            candidates = np.vstack(blocks + [jac[near]]) if blocks else jac[near]
            if len(candidates):
                multipliers = np.linalg.lstsq(candidates.T, gradient, rcond=None)[0]
                multipliers = multipliers[len(candidates) - len(near):]
                norms = np.linalg.norm(jac[near], axis=1)
                active = near[multipliers * norms >= 1e-6]
            else:
                active = near
            blocks.append(jac[active])
        self._active_jac = np.vstack(blocks) if blocks else np.zeros((0, len(theta)))

    def _small_variances(self, rows, parscale):
        """lav_model_est with a parscale: variances below 0.01 in the scaled metric start at 0.05
        there."""
        rows = np.array(rows, dtype=float)
        variance = np.array([prm.op == "~~" and prm.lhs == prm.rhs for prm in self.free],
                            dtype=bool)
        small = variance & (np.abs(rows * parscale) < 0.01)
        rows[small] = 0.05 / parscale[small]
        return rows

    def _attempt(self, objective, gradient, rows, parscale=None, scale_start=False, maxiter=10000,
                 lavaan_metric=False):
        """
        One attempt of lavaan's lav_model_est from the free parameters' starting values (rows):
        BFGS, then L-BFGS-B polishes. With parscale (optim.parscale = "standardized") the optimizer
        moves theta times the packed parscale (lav_model_est_parscale_pack) and variances below 0.01
        in that metric start at 0.05 / parscale. With scale_start, a coordinate that starts above 1
        in absolute value is divided by its start (lavaan's scale of nlminb and parscale of optim).
        maxiter caps the BFGS iterations. With lavaan_metric the optimizer moves in lavaan's metric:
        its objective (F / 2, or -logl / N with missing = "ml") and, for shared labels, the
        orthonormal basis K of lav_model_est, which starts a label at the mean of its rows' starting
        values (pwf's theta starts it at the first). Returns the BFGS result, the polish result and
        theta.
        """
        rows = np.array(rows, dtype=float)
        if parscale is not None:
            rows = self._small_variances(rows, parscale)
        theta0 = self._theta(rows)
        basis, factor, jac = np.ones(len(theta0)), 1.0, self._jac  # theta = basis * lavaan's x
        if lavaan_metric:
            factor = 1.0 if self.missing == "ml" else 0.5
            gram = jac.T @ jac
            if self._constrained and np.allclose(gram, np.diag(np.diag(gram)), rtol=0, atol=1e-12):
                basis = 1 / np.sqrt(np.diag(gram))
                jac = jac * basis
                theta0 = basis * (jac.T @ (rows - self._offset))
        scale = np.ones(len(theta0))
        if parscale is not None:
            scale = 1 / np.sqrt(np.sum(jac ** 2 / parscale[:, None] ** 2, axis=0)) \
                if self._constrained else parscale
        scale = scale / basis
        if scale_start:
            scale = scale / np.maximum(np.abs(theta0 * scale), 1.0)

        def scaled_objective(z):
            return factor * objective(z / scale)

        def scaled_gradient(z):
            return factor * gradient(z / scale) / scale

        fit = optimize.minimize(scaled_objective, theta0 * scale, jac=scaled_gradient,
                                method="BFGS", options={"gtol": 1e-10, "maxiter": maxiter})
        if not np.all(np.isfinite(fit.x)):
            return fit, fit, fit.x / scale
        polish = optimize.minimize(scaled_objective, fit.x, jac=scaled_gradient, method="L-BFGS-B",
                                   options={"ftol": 1e-16, "gtol": 1e-12, "maxiter": 10000})
        return fit, polish, (polish.x if polish.fun <= fit.fun else fit.x) / scale

    def _usable(self, theta, objective, gradient):
        """
        lavaan's test of an attempt (unusable() in lav_step11_estoptim): a finite objective, every
        element of the gradient within optim.dx.tol = 1e-3 (check.gradient) and no runaway residual
        variance.
        """
        if not np.all(np.isfinite(theta)) or not np.isfinite(objective(theta)):
            return False
        if np.any(np.abs(gradient(theta)) > 1e-3):
            return False
        return not self._runaway(self._rows(theta))

    def _candidate_search(self, objective, gradient, theta0, consistent):
        """
        The last resort when no attempt is usable. Far from the optimum (a mean structure with the
        data far from 0) the quasi-Newton path decides which optimum is reached, and lavaan's
        nlminb/BFGS paths cannot be reproduced step by step. So the candidates are R's own BFGS
        (vmmin) on lavaan's F and on the discrepancy, and scipy's BFGS, from the starting values and
        from consistent latent means; the lowest objective is polished. Returns the BFGS result, the
        polish result and theta.
        """
        candidates = []
        starts = [theta0]
        if consistent is not None:
            starts.append(self._theta(consistent))
        for begin in starts:
            for scale in (0.5, 1.0):
                try:
                    candidates.append(_vmmin(lambda th, s=scale: s * objective(th),
                                             lambda th, s=scale: s * gradient(th), begin)[0])
                except ValueError:
                    pass
            candidates.append(optimize.minimize(objective, begin, jac=gradient, method="BFGS",
                                                options={"gtol": 1e-10, "maxiter": 10000}).x)
        values = [objective(c) if np.all(np.isfinite(c)) else np.inf for c in candidates]
        start_x = candidates[int(np.argmin(values))]
        fit = optimize.minimize(objective, start_x, jac=gradient, method="BFGS",
                                options={"gtol": 1e-10, "maxiter": 10000})
        if not np.all(np.isfinite(fit.x)):
            return fit, fit, fit.x
        polish = optimize.minimize(objective, fit.x, jac=gradient, method="L-BFGS-B",
                                   options={"ftol": 1e-16, "gtol": 1e-12, "maxiter": 10000})
        return fit, polish, polish.x if polish.fun <= fit.fun else fit.x

    def _sample_logdet(self):
        """
        The log determinant of the sample covariance, as lavaan's lav_samp_icov (complete data,
        not missing="ml"): from its Cholesky factor. A matrix that is not positive definite stops
        with lavaan's error, unless 1e-5 added to the variances of the fixed.x predictors makes it
        positive definite: lavaan then warns and goes on with the log determinant of that matrix.

        Returns:
        float: 2 sum(log(diag(chol(S)))).

        Examples:
        >>> draws = np.random.default_rng(1).normal(size=(50, 3))
        >>> data = pd.DataFrame(draws, columns=["x1", "x2", "x3"])
        >>> data["x4"] = 2 * data["x3"]
        >>> fit = SEMFit("x1 ~ x2 + x3 + x4", data, estimate=False)
        >>> bool(np.isfinite(fit._sample_logdet()))  # warns: ... is not positive-definite
        True
        """
        factor = r_chol(self.sample_cov)
        if factor is None:
            x = self._fixed_x()
            ridged = self.sample_cov.copy()
            ridged[x, x] += 1e-5
            factor = r_chol(ridged) if len(x) else None
            if factor is None:
                raise ValueError("sample covariance matrix is not positive-definite")
            warnings.warn("sample covariance matrix is not positive-definite")
        return 2 * np.sum(np.log(np.diag(factor)))

    def _vcov(self, information):
        """
        lavaan's lav_model_vcov of an ML fit: the inverse of the information. lavaan inverts with
        R's solve() (lav_model_info_augment_invert), which stops where the reciprocal condition
        number is below the machine epsilon (of the information divided by the outer product of the
        square roots of its diagonal when these differ by more than a factor 1e6; with equality
        constraints of Z' I Z, Z an orthonormal basis of the directions they leave free). Without
        constraints lavaan then warns and gives no standard errors; with them it takes the top left
        block of MASS::ginv (tol eps^(3/4)) of the bordered matrix [I + H'H, H'; H, 0], H the
        constraints' rows. A vcov with an eigenvalue below eps^(3/4) (leaving out as many of the
        smallest as there are constraints) makes lavaan warn (lav_model_vcov's check.vcov).
        Inequality and non-linear constraints keep _constrained_inverse.

        Parameters:
        information (numpy.ndarray): The information matrix of the free parameters (times n).

        Returns:
        numpy.ndarray: The covariance matrix of the free parameters (NaN where lavaan has none).

        Examples:
        >>> draws = np.random.default_rng(1).normal(size=(50, 2))
        >>> data = pd.DataFrame(draws, columns=["x1", "x2"])
        >>> bool(np.isnan(SEMFit("f1 =~ x1 + x2", data).vcov).all())  # warns: Could not compute ...
        True
        """
        eps = np.finfo(float).eps
        if self._constrained and (self._nonlinear_eq or self._inequalities):
            return self._constrained_inverse(information)
        basis = np.eye(len(information))
        if self._constrained:
            u, s, _ = np.linalg.svd(self._jac)
            rank = int(np.sum(s > 1e-10 * max(s.max(), 1.0)))
            basis, rows = u[:, :rank], u[:, rank:].T
        scale = np.sqrt(np.abs(np.diag(information)))
        scale[~np.isfinite(scale) | (scale < eps)] = 1.0
        precondition = scale.max() / scale.min() > 1e6
        matrix = information / np.outer(scale, scale) if precondition else information
        inner = basis.T @ (matrix if not self._constrained else information) @ basis
        try:
            singular = not np.all(np.isfinite(inner)) or np.linalg.cond(inner, 1) > 1 / eps
        except np.linalg.LinAlgError:
            singular = True
        if not singular and self._constrained:
            vcov = self._constrained_inverse(information)
        elif not singular:
            vcov = np.linalg.inv(matrix)
            vcov = vcov / np.outer(scale, scale) if precondition else vcov
        elif self._constrained:
            unit = information / self.n  # lavaan borders the information of one case
            border = np.block([[unit + rows.T @ rows, rows.T],
                               [rows, np.zeros((len(rows), len(rows)))]])
            vcov = np.linalg.pinv(border, rcond=eps ** 0.75)[:len(unit), :len(unit)] / self.n
        else:
            warnings.warn("Could not compute standard errors! The information matrix could not be "
                          "inverted. This may be a symptom that the model is not identified.")
            return np.full(information.shape, np.nan)
        values = np.sort(np.linalg.eigvalsh((vcov + vcov.T) / 2))
        smallest = values[len(information) - len(basis.T):].min()
        if smallest < eps ** 0.75:
            where = "is close to zero" if smallest > 0 else "is smaller than zero"
            warnings.warn("The variance-covariance matrix of the estimated parameters (vcov) does "
                          "not appear to be positive definite! The smallest eigenvalue "
                          f"(= {smallest:e}) {where}. This may be a symptom that the model is not "
                          "identified.")
        return vcov

    def _estimate(self):
        if self.missing == "ml":
            self._logdet_s = np.linalg.slogdet(self.sample_cov)[1]
        else:
            self._logdet_s = self._sample_logdet()
        if self.missing == "ml":
            row_objective, row_gradient = self._fiml_objective, self._fiml_gradient
        else:
            row_objective, row_gradient = self._discrepancy, self._gradient
        if self._constrained:  # the optimizer moves theta; the free parameters follow (shared labels, constraints)
            def objective(theta):
                return row_objective(self._rows(theta))

            def gradient(theta):
                return self._jac.T @ row_gradient(self._rows(theta))
        else:
            objective, gradient = row_objective, row_gradient
        rows0 = np.array([p.value for p in self.free])  # the starting values
        theta0 = self._theta(rows0)
        if not _positive_definite(self.implied(self._rows(theta0))):
            # lav_model_est: starting values whose Sigma is not positive definite are not estimated. lavaan warns
            # (once per attempt), reports converged FALSE after 0 iterations and missing standard
            # errors, and fitMeasures() stops. Starting the optimizer from there instead can end at any point
            # where the objective first becomes finite. Each of the 4 optim.attempts checks the
            # model's own starting values, so all fail, and lavaan reports the last attempt's start
            # in the optimizer's metric: start = "simple" times the standardized parscale (for a
            # model with labels or constraints lavaan stops with an error; pwf keeps the starting
            # values).
            for _ in range(4):
                warnings.warn("initial model-implied matrix (Sigma) is not positive definite; "
                              "check your model and/or starting parameters.")
            rows = self._rows(theta0)
            if not self._constrained:
                parscale = self._parscale()
                rows = self._small_variances(self._simple_start(), parscale) * parscale
            self._matrices(rows)
            self.converged = False
            self.sigma = self.implied()
            self.fmin = self.logl = np.nan
            self.vcov = np.full((len(self.free), len(self.free)), np.nan)
            for prm in self.free:
                prm.se = np.nan
            return
        if self._nonlinear_eq or self._inequalities:
            fit = polish = self._constrained_optimum(objective, gradient, theta0)
            theta = fit.x
        else:
            consistent = self._consistent_mean_start()  # before the attempts move the parameters
            # lavaan's optim.attempts = 4 (lav_step11_estoptim): an attempt that is not usable (no
            # convergence by lavaan's gradient check, or a residual variance that ran away) is
            # followed by one with optim.parscale = "standardized", then start = "simple", then
            # both, until one is usable. The attempts use scipy's BFGS, not nlminb, so they can end
            # elsewhere than lavaan's.
            tried = [self._attempt(objective, gradient, rows0)]
            if not self._usable(tried[-1][2], objective, gradient):
                # an attempt still moving after 2000 iterations (seen up to 10000) is not usable
                parscale, simple = self._parscale(), self._simple_start()
                for rows, scaled in ((rows0, True), (simple, False), (simple, True)):
                    tried.append(self._attempt(objective, gradient, rows,
                                               parscale if scaled else None, scale_start=True,
                                               maxiter=2000))
                    if self._usable(tried[-1][2], objective, gradient):
                        break
                else:
                    # pwf's own last resorts: attempt 4 with the intercepts at the sample means (the
                    # simple start puts them at 0, far from data that are not centred), then a
                    # candidate search
                    tried.append(self._attempt(objective, gradient, self._simple_start(means=True),
                                               parscale, scale_start=True, maxiter=2000))
                    # then lavaan's attempts 2-4 again in lavaan's own metric (their path decides
                    # which optimum is reached; E =~ E1 + a*E2 + a*E3 + a*E4 needs it)
                    for rows, scaled in ((rows0, True), (simple, False), (simple, True)):
                        if self._usable(tried[-1][2], objective, gradient):
                            break
                        tried.append(self._attempt(objective, gradient, rows,
                                                   parscale if scaled else None, scale_start=True,
                                                   maxiter=2000, lavaan_metric=True))
                    if not self._usable(tried[-1][2], objective, gradient):
                        tried.append(self._candidate_search(objective, gradient, theta0,
                                                            consistent))
            usable = [self._usable(t[2], objective, gradient) for t in tried]
            values = [objective(t[2]) if np.all(np.isfinite(t[2])) else np.inf for t in tried]
            values = [v if np.isfinite(v) else np.inf for v in values]
            # the first usable attempt, as lavaan; when none is usable the lowest objective
            best = usable.index(True) if any(usable) else int(np.argmin(values))
            fit, polish, theta = tried[best]
            if not np.all(np.isfinite(theta)):
                raise RuntimeError("the model did not converge")
        # At the minimum the objective can no longer be lowered in floating point, so BFGS may stop there with
        # "precision loss" and L-BFGS-B with "ABNORMAL", depending on rounding that differs between platforms.
        # The fit has also converged when the gradient is (near) zero by lavaan's check of the solution
        # (check.gradient, with every element within optim.dx.tol = 1e-3).
        dx = gradient(theta)
        if self._nonlinear_eq or self._inequalities:
            self._set_active_constraints(theta, dx)
            dx = dx - self._active_jac.T @ np.linalg.lstsq(self._active_jac.T, dx, rcond=None)[0] \
                if len(self._active_jac) else dx  # the gradient is zero in the free directions only
        rows = self._rows(theta)
        self._matrices(rows)
        self.converged = bool(fit.success or polish.success or np.all(np.abs(dx) <= 1e-3))
        self.sigma = self.implied()
        if self.missing == "ml":
            self.logl = self._fiml_logl(rows)
            self.vcov = self._constrained_inverse(self._fiml_hessian(rows))
        else:
            self.fmin = 0.5 * self._discrepancy(rows)
            parameters = [(prm.op, prm.lhs, prm.rhs) for prm in self.free]
            means = self._mean_derivatives(parameters) if self.meanstructure else None
            self.vcov = self._vcov(self.n * self._information(self._derivatives(parameters), means))
        variances = np.diag(self.vcov)  # exactly 0 for a parameter the constraints pin down
        with np.errstate(invalid="ignore"):
            ses = np.sqrt(variances)
        # (complete data without inequality and non-linear constraints: lavaan's check in _vcov
        # warns; FIML does not go through _vcov)
        uses_vcov = self.missing != "ml" and not (self._nonlinear_eq or self._inequalities)
        if np.any(variances < 0) and not uses_vcov:
            warnings.warn("some standard errors could not be computed (missing): the information matrix is not "
                          "positive definite at the solution, so the model may not be identified")
        for prm, se in zip(self.free, ses):
            prm.se = se

    # ------------------------------------------------------------------ results
    def latent_variances(self):
        lam, th, psi, beta = self._matrices()
        c = np.linalg.inv(np.eye(self.m) - beta)
        return np.diag(c @ psi @ c.T)

    def _standardized(self, prm):
        """
        (std.lv, std.all, std.nox) of a parameter, as lavaan's lav_standardize_lv, _all and _all_nox (cov.std):
        std.lv scales by the latent variables' standard deviations only (dummies are observed variables),
        std.all by every variable's, std.nox by every variable's but the fixed predictors'. A (residual)
        covariance is scaled by the two residual standard deviations.
        """
        ov, lv = self._index["ov"], self._index["lv"]
        var_lv = self.latent_variances()
        var_ov = np.diag(self.sigma)
        lam, th, psi, beta = self._matrices()
        real = set(self.latent)
        fixed = set(self.ov_x) if self.fixed_x else set()

        def total(name):
            return var_lv[lv[name]] if name in real else var_ov[ov[name]]

        def residual(name):
            return psi[lv[name], lv[name]] if name in lv else th[ov[name], ov[name]]

        def scale(name, kind, variance):
            if (kind == "lv" and name not in real) or (kind == "nox" and name in fixed):
                return 1.0
            with np.errstate(invalid="ignore"):  # a negative residual variance (Heywood case): missing, as lavaan
                return np.sqrt(variance(name))

        value, lhs, rhs = prm.value, prm.lhs, prm.rhs
        out = []
        for kind in ("lv", "all", "nox"):
            if prm.op == "~1":
                out.append(value / scale(lhs, kind, total))
            elif prm.op == "=~":
                out.append(value * scale(lhs, kind, total) / scale(rhs, kind, total))
            elif prm.op == "~":
                out.append(value * scale(rhs, kind, total) / scale(lhs, kind, total))
            elif lhs == rhs:
                out.append(value / (scale(lhs, kind, total) * scale(rhs, kind, total)))
            else:
                # lavaan's cov.std: rv <- sqrt(abs(residual variance)), so a negative one (a Heywood case, also
                # of a second-order factor) still scales a covariance
                out.append(value / (scale(lhs, kind, lambda name: abs(residual(name))) *
                                    scale(rhs, kind, lambda name: abs(residual(name)))))
        return tuple(out)

    def parameter_estimates(self, level=0.95, remove_eq=True, remove_ineq=True):
        """
        lavaan::parameterEstimates(fit, standardized = TRUE, rsquare = TRUE): the parameters, the defined
        parameters (:=, with delta-method standard errors, and standardized as their expressions of the
        standardized parameters), with remove_eq=False (lavaan's remove.eq, as rwf's report_cfa) the user's
        equality constraints (==, est the difference of their sides), then the R squared rows. A label column
        follows rhs when the model has labels; std.nox follows std.all when the model has fixed predictors
        (fixed.x), as lavaan's. The index is lavaan's row numbers: positions in its parameter table, whose hidden
        rows (the constraints of shared labels) are skipped.
        As lavaan's, a standard error below sqrt(eps) is 0 with no z and p value, and a parameter
        on a simple bound (a < 0.5) has no p value.
        """
        z_crit = stats.norm.ppf(1 - (1 - level) / 2)
        standardized = [self._standardized(prm) for prm in self.table]
        self._check_std_def(np.array([s[1] for s in standardized], dtype=float))
        tiny = np.sqrt(np.finfo(float).eps)
        bounds = self._simple_bounds()
        rows, index = [], []
        for k, (prm, (std_lv, std_all, std_nox)) in enumerate(zip(self.table, standardized), start=1):
            se = getattr(prm, "se", 0.0) if prm.free else 0.0
            # lavParameterEstimates: an se below sqrt(eps) is 0, with no z and no p value
            se = 0.0 if prm.free and se < tiny else se
            z = prm.value / se if prm.free and se > 0 else np.nan
            p_value = 2 * stats.norm.sf(abs(z)) if prm.free and se > 0 else np.nan
            if any(abs(prm.value - bound) < tiny for bound in bounds.get(k - 1, [])):
                p_value = np.nan  # lavaan: no p value for a parameter on its lower or upper bound
            rows.append({"lhs": prm.lhs, "op": prm.op, "rhs": prm.rhs, "label": prm.label, "est": prm.value,
                         "se": se, "z": z, "pvalue": p_value, "ci.lower": prm.value - z_crit * se,
                         "ci.upper": prm.value + z_crit * se, "std.lv": std_lv, "std.all": std_all,
                         "std.nox": std_nox})
            index.append(k)
        position = len(self.table) + 1
        simple = {(e["lhs"], e["op"], e["rhs"]) for e in self._inequalities if e["simple"]}
        for row in self._extra_rows(z_crit, standardized):
            if (row["lhs"], row["op"], row["rhs"]) in simple:
                continue  # a simple bound is a bound of the parameter in lavaan's table, not a row
            if row["op"] in (">", "<") and remove_ineq:
                position += 1  # lavaan's remove.ineq = TRUE drops the row but keeps the others' row names
                continue
            if row["op"] in (":=", ">", "<") or not remove_eq:
                rows.append(row)
                index.append(position)
            position += 1
        first_r2 = len(self.table) + len(self._extras) + self._system_eq + 1
        first_r2 -= sum(1 for e in self._inequalities if e["simple"])
        for k, (name, value) in enumerate(self._rsquare_items(), start=first_r2):
            rows.append({"lhs": name, "op": "r2", "rhs": name, "label": "", "est": value, "se": np.nan, "z": np.nan,
                         "pvalue": np.nan, "ci.lower": np.nan, "ci.upper": np.nan, "std.lv": np.nan,
                         "std.all": np.nan, "std.nox": np.nan})
            index.append(k)
        table = pd.DataFrame(rows, index=index)
        if not any(prm.label for prm in self.table) and not any(e["op"] == ":=" for e in self._extras):
            table = table.drop(columns="label")  # lavaan has the column only when the model has labels
        if not any(prm.exo for prm in self.table):
            table = table.drop(columns="std.nox")  # lavaan has the column only with fixed predictors
        return table

    def standardized_solution(self, level=0.95):
        """
        lavaan::standardizedSolution(fit) (type "std.all") of the rows of the parameter table:
        est.std (the std.all column of parameter_estimates()) with delta-method standard errors,
        sqrt(diag(J V J')), where J holds the derivatives of every row's est.std by the free
        parameters (central differences; lavaan takes complex steps) and V is vcov. As lavaan's, a
        negative variance there gives no standard error and one below eps^(1/4) is 0, with no z and
        p value; p is 2 * (1 - pnorm(|z|)). The defined parameters (:=) follow, as lavaan's: their
        expressions of the standardized values of their labels (the first row of a label), with
        delta-method standard errors the same way. A multi-group fit standardizes each group's rows
        with its own matrices and has a group column after rhs (0 for the definitions). A label
        column follows when the model has labels or definitions; the index is lavaan's row numbers.
        """
        theta = np.array([prm.value for prm in self.free], dtype=float)
        blocks = self._sigma_blocks()
        sigmas = [block.sigma for block in blocks]
        definitions = [e for e in self._extras if e["op"] == ":="]

        def set_free(values):
            for prm, value in zip(self.free, values):
                prm.value = value

        def standardized():
            for block in blocks:
                block.sigma = block.implied()
            values = np.array([self._standardized(prm)[1] for prm in self.table], dtype=float)
            if not definitions:
                return values
            defined = self._definitions(values)
            return np.concatenate([values, [float(np.real(defined[e["lhs"]]))
                                            for e in definitions]])

        try:
            est_std = standardized()
            jacobian = np.zeros((len(est_std), len(theta)))
            for k in range(len(theta)):
                step = 1e-6 * max(1.0, abs(theta[k]))
                up, down = theta.copy(), theta.copy()
                up[k] += step
                down[k] -= step
                set_free(up)
                high = standardized()
                set_free(down)
                low = standardized()
                jacobian[:, k] = (high - low) / (2 * step)
        finally:
            set_free(theta)
            for block, sigma in zip(blocks, sigmas):
                block.sigma = sigma
        self._check_std_def(est_std[:len(self.table)])
        with np.errstate(invalid="ignore"):
            variances = np.einsum("ik,kl,il->i", jacobian, self.vcov, jacobian)
            se = np.sqrt(np.where(variances < 0, np.nan, variances))
        se[se < np.finfo(float).eps ** 0.25] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(se == 0, np.nan, est_std / np.where(se == 0, 1.0, se))
        z_crit = stats.norm.ppf(1 - (1 - level) / 2)
        # lavaan's row numbers of the definitions: after the table, among the user's constraints
        # (a simple bound has no row)
        index, position = list(range(1, len(self.table) + 1)), len(self.table) + 1
        for extra in self._extras:
            if extra["op"] in ("<", ">") and extra["simple"]:
                continue
            if extra["op"] == ":=":
                index.append(position)
            position += 1
        table = pd.DataFrame({
            "lhs": [prm.lhs for prm in self.table] + [e["lhs"] for e in definitions],
            "op": [prm.op for prm in self.table] + [":="] * len(definitions),
            "rhs": [prm.rhs for prm in self.table] + [e["rhs"] for e in definitions],
            "label": [prm.label for prm in self.table] + [e["lhs"] for e in definitions],
            "est.std": est_std, "se": se, "z": z, "pvalue": 2 * (1 - stats.norm.cdf(np.abs(z))),
            "ci.lower": est_std - z_crit * se, "ci.upper": est_std + z_crit * se},
            index=index)
        if len(blocks) > 1:  # lavaan's group column (the definitions belong to no group)
            table.insert(3, "group", [prm.group for prm in self.table] + [0] * len(definitions))
        if not any(prm.label for prm in self.table) and not definitions:
            table = table.drop(columns="label")  # lavaan has it only when the model has labels
        return table

    def _sigma_blocks(self):
        """The fits whose sigma the standardized values use: the fit itself (a multi-group fit's
        groups)."""
        return [self]

    def _check_std_def(self, est_std):
        """
        lavaan's lav_partable_check_std_def: a warning when a definition (:=) uses a label that
        several rows of the model share with different standardized values (est_std, one per row
        of the table), as the rows of different groups that are constrained equal, since the
        standardized definition takes the first row's.
        """
        definitions = [e for e in self._extras if e["op"] == ":="]
        labels = [prm.label for prm in self.table]
        flagged_labels, flagged_definitions = [], []
        for label in dict.fromkeys(label for label in labels if label and labels.count(label) > 1):
            values = est_std[[k for k, other in enumerate(labels) if other == label]]
            values = values[np.isfinite(values)]
            if len(values) < 2 or np.ptp(values) <= 1e-8 * max(1.0, np.max(np.abs(values))):
                continue
            pattern = r"\b" + re.escape(label) + r"\b"
            hits = [e["lhs"] for e in definitions if re.search(pattern, e["rhs"])]
            if hits:
                flagged_labels.append(label)
                flagged_definitions += [name for name in hits if name not in flagged_definitions]
        if flagged_labels:
            warnings.warn(
                "the standardized value of the defined parameter(s) "
                + ", ".join(f"\u2018{name}\u2019" for name in flagged_definitions)
                + " is ambiguous: it uses the label(s) "
                + ", ".join(f"\u2018{label}\u2019" for label in flagged_labels)
                + ", which are constrained equal across groups (or equations). Equal "
                "unstandardized coefficients can have different standardized coefficients, so "
                "lavaan reports the standardized defined parameter based on the first occurrence "
                "only. Interpret with caution.")

    def _simple_bounds(self):
        """The simple bounds (lavaan's lower and upper of the table): {row: [bound, ...]}."""
        bounds = {}
        for e in self._inequalities:
            if not e["simple"]:
                continue
            name, other = (e["lhs"], e["rhs"]) if re.fullmatch(_NAME, e["lhs"]) else \
                (e["rhs"], e["lhs"])
            for k in [k for k, prm in enumerate(self.table) if prm.free and prm.label == name]:
                bounds.setdefault(k, []).append(float(_evaluate(other, {})))
        return bounds

    def _label_values(self, values):
        """Each label's value (its first parameter's), given a value for every row of the parameter table."""
        out = {}
        for prm, value in zip(self.table, values):
            if prm.label and prm.label not in out:
                out[prm.label] = value
        for plabel, row in getattr(self, "_plabels", {}).items():  # lavaan's .pN. labels
            out[plabel] = values[row]
        return out

    def _definitions(self, values):
        """The defined parameters (:=) in their order, a later one may use an earlier one, from per-row values."""
        names = self._label_values(values)
        out = {}
        for extra in self._extras:
            if extra["op"] == ":=":
                out[extra["lhs"]] = names[extra["lhs"]] = _evaluate(extra["rhs"], names)
        return out

    def _definition_jacobian(self, names):
        """d(defined parameter)/d(free parameter): complex-step derivatives (lavaan's lav_func_jacobian_complex),
        central differences when a definition uses abs()."""
        free_rows = [k for k, prm in enumerate(self.table) if prm.free]
        base = np.array([prm.value for prm in self.table], dtype=float)
        jacobian = np.zeros((len(names), len(free_rows)))
        complex_step = not any("abs(" in e["rhs"] for e in self._extras if e["op"] == ":=")
        for j, k in enumerate(free_rows):
            if complex_step:
                values = base.astype(complex)
                values[k] += 1e-20j
                defined = self._definitions(values)
                jacobian[:, j] = [np.imag(defined[name]) / 1e-20 for name in names]
            else:
                step = 1e-6 * max(1.0, abs(base[k]))
                up, down = base.copy(), base.copy()
                up[k] += step
                down[k] -= step
                high, low = self._definitions(up), self._definitions(down)
                jacobian[:, j] = [(high[name] - low[name]) / (2 * step) for name in names]
        return jacobian

    def _extra_rows(self, z_crit, standardized):
        """parameterEstimates' rows of the user's definitions (:=) and equality constraints (==), in their order."""
        if not self._extras:
            return []
        values = np.array([prm.value for prm in self.table], dtype=float)
        std_lv = np.array([s[0] for s in standardized], dtype=float)
        std_all = np.array([s[1] for s in standardized], dtype=float)
        std_nox = np.array([s[2] for s in standardized], dtype=float)
        names = [e["lhs"] for e in self._extras if e["op"] == ":="]
        estimates = self._definitions(values)
        defined_lv, defined_all = self._definitions(std_lv), self._definitions(std_all)
        defined_nox = self._definitions(std_nox)
        se = {}
        if names:
            jacobian = self._definition_jacobian(names)
            variances = np.diag(jacobian @ self.vcov @ jacobian.T)
            # a defined parameter with no variance (its parts are constrained equal) has no standard error
            # (lavaan: NA next to simple bounds, 0 next to a non-simple inequality; both unverified elsewhere)
            zero = 0.0 if any(not e["simple"] for e in self._inequalities) else np.nan
            se = dict(zip(names, np.where(variances > 1e-12, np.sqrt(np.clip(variances, 0, None)), zero)))
        # the constraints may name defined parameters too
        labels, labels_lv, labels_all, labels_nox = (self._with_definitions(self._label_values(v))
                                                     for v in (values, std_lv, std_all, std_nox))
        rows = []
        for extra in self._extras:
            if extra["op"] == ":=":
                name = extra["lhs"]
                est, error = float(np.real(estimates[name])), se[name]
                z = est / error if error > 0 else np.nan  # NaN error: no z
                rows.append({"lhs": name, "op": ":=", "rhs": extra["rhs"], "label": name, "est": est, "se": error,
                             "z": z, "pvalue": 2 * stats.norm.sf(abs(z)) if error > 0 else np.nan,
                             "ci.lower": est - z_crit * error, "ci.upper": est + z_crit * error,
                             "std.lv": float(np.real(defined_lv[name])), "std.all": float(np.real(defined_all[name])),
                             "std.nox": float(np.real(defined_nox[name]))})
            elif extra["op"] in (">", "<"):
                # only with remove_ineq = False: lhs - rhs for >, rhs - lhs for < (positive when it
                # holds)
                sign = 1.0 if extra["op"] == ">" else -1.0

                def slack(label_values, extra=extra, sign=sign):
                    return sign * (_evaluate(extra["lhs"], label_values)
                                   - _evaluate(extra["rhs"], label_values))

                est = slack(labels)
                rows.append({"lhs": extra["lhs"], "op": extra["op"], "rhs": extra["rhs"], "label": "", "est": est,
                             "se": 0.0, "z": np.nan, "pvalue": np.nan, "ci.lower": est, "ci.upper": est,
                             "std.lv": slack(labels_lv), "std.all": slack(labels_all),
                             "std.nox": slack(labels_nox)})
            elif extra["linear"] is None:  # a non-linear equality: lhs - rhs of the expressions
                def difference(label_values, extra=extra):
                    return _evaluate(extra["lhs"], label_values) - _evaluate(extra["rhs"], label_values)

                est = difference(labels)
                rows.append({"lhs": extra["lhs"], "op": "==", "rhs": extra["rhs"], "label": "", "est": est,
                             "se": 0.0, "z": np.nan, "pvalue": np.nan, "ci.lower": est, "ci.upper": est,
                             "std.lv": difference(labels_lv), "std.all": difference(labels_all),
                             "std.nox": difference(labels_nox)})
            else:  # lavaan reports the constraint's value, lhs - rhs (0 when it holds), with a zero standard error
                coefficients, constant = extra["linear"]

                def difference(label_values):
                    return sum(c * label_values[label] for label, c in coefficients.items()) - constant

                est = difference(labels)
                rows.append({"lhs": extra["lhs"], "op": "==", "rhs": extra["rhs"], "label": "", "est": est,
                             "se": 0.0, "z": np.nan, "pvalue": np.nan, "ci.lower": est, "ci.upper": est,
                             "std.lv": difference(labels_lv), "std.all": difference(labels_all),
                             "std.nox": difference(labels_nox)})
        return rows

    def fit_measures(self):
        """lavaan::fitMeasures(fit) for ML on complete data, in lavaan's order and names. A fit that did not
        converge has none: RuntimeError, as lavaan's lav_fit() stops."""
        if not self.converged:
            raise RuntimeError("fit measures not available if model did not converge")
        n, p = self.n, self.p
        s, sigma = self.sample_cov, self.sigma
        npar = self.npar  # the free parameters less the equality constraints, as lavaan's fitMeasures
        # with fixed.x the predictors' own moments are no data (lavaan's ndat), and the baseline model keeps them
        x = self._fixed_x()
        nx = len(x)
        moments = p * (p + 1) / 2 + (p if self.meanstructure else 0) - nx * (nx + 1) / 2 - (nx if self.meanstructure
                                                                                            else 0)
        df = moments - npar - self._df_missing_credit
        # the baseline model: the predictors' block (lavaan's ov.x, fixed or not) saturated, the other variables
        # uncorrelated with everything
        bx = [self._index["ov"][v] for v in self.ov_x]
        y = [i for i in range(p) if i not in bx]
        free_x = 0 if self.fixed_x else len(bx) * (len(bx) + 1) / 2 + (len(bx) if self.meanstructure else 0)
        if self.missing == "ml":
            unrestricted = self._pattern_logl(self.sigma_h1(), self.sample_mean)
            chisq = max(2 * (unrestricted - self.logl), 0.0)  # lav_model_test: no negative chisq
            self.fmin = chisq / (2 * n)
            baseline_chisq = 2 * (unrestricted - self._independence_logl())
            baseline_df = moments - 2 * len(y) - free_x
        else:
            chisq = 2 * n * self.fmin
            logdet_x = np.linalg.slogdet(s[np.ix_(bx, bx)])[1] if bx else 0.0
            baseline_f = np.sum(np.log(np.diag(s)[y])) + logdet_x - self._logdet_s
            # the baseline model's free variances, and with a mean structure its free (saturated) means
            baseline_chisq = n * baseline_f
            baseline_df = moments - len(y) * (2 if self.meanstructure else 1) - free_x
        # lavaan's p values are 1 - pchisq(), not the upper tail: a tail under ~1e-16 is exactly 0
        out = {"npar": npar, "fmin": self.fmin, "chisq": chisq, "df": df,
               "pvalue": 1 - stats.chi2.cdf(chisq, df) if df > 0 else np.nan,
               "baseline.chisq": baseline_chisq, "baseline.df": baseline_df,
               "baseline.pvalue": 1 - stats.chi2.cdf(baseline_chisq, baseline_df)}
        d, db = max(chisq - df, 0), max(baseline_chisq - baseline_df, 0)
        out["cfi"] = 1 - d / max(db, d) if max(db, d) > 0 else 1.0
        tli = ((baseline_chisq / baseline_df) - (chisq / df)) / ((baseline_chisq / baseline_df) - 1) if df > 0 else 1.0
        out["tli"] = out["nnfi"] = tli
        out["rfi"] = _rfi(chisq, df, baseline_chisq, baseline_df)
        out["nfi"] = _nfi(chisq, df, baseline_chisq, baseline_df)
        out["pnfi"] = (df / baseline_df) * ((baseline_chisq - chisq) / baseline_chisq) if baseline_df > 0 and \
            baseline_chisq > 0 else np.nan
        out["ifi"] = (baseline_chisq - chisq) / (baseline_chisq - df)
        out["rni"] = 1 - (chisq - df) / (baseline_chisq - baseline_df)
        sign, logdet_sigma = np.linalg.slogdet(sigma)
        inv = _inverse(sigma)
        if self.missing == "ml":
            logl = self.logl
        else:
            logl = -n / 2 * (p * np.log(2 * np.pi) + logdet_sigma + np.trace(s @ inv))
            if self.meanstructure:
                diff = self.sample_mean - self.implied_mean()
                logl -= n / 2 * (diff @ inv @ diff)
            unrestricted = -n / 2 * (p * np.log(2 * np.pi) + self._logdet_s + p)
        out["logl"], out["unrestricted.logl"] = logl - self._x_logl(), unrestricted - self._x_logl()
        logl = out["logl"]
        # lav_model_loglik's npar: the non-linear equalities next to only simple bounds are not
        # subtracted
        npar_logl = npar + self._df_missing_credit
        out["aic"] = -2 * logl + 2 * npar_logl
        out["bic"] = -2 * logl + npar_logl * np.log(n)
        out["ntotal"] = n
        out["bic2"] = -2 * logl + npar_logl * np.log((n + 2) / 24)
        out["rmsea"] = np.sqrt(max(chisq / n / df - 1 / n, 0)) if df > 0 else 0.0

        lambda_lower, lambda_upper = _ncp_interval(chisq, df, n)
        out["rmsea.ci.lower"] = np.sqrt(lambda_lower / (n * df)) if lambda_lower > 0 else 0.0
        out["rmsea.ci.upper"] = np.sqrt(lambda_upper / (n * df)) if lambda_upper > 0 else 0.0
        out["rmsea.ci.level"] = 0.90
        # lav_fit_rmsea_closefit: 1 - pchisq(x2, df, ncp)
        out["rmsea.pvalue"] = (1 - stats.ncx2.cdf(chisq, df, n * df * 0.05 ** 2) if df > 0
                               else np.nan)
        out["rmsea.close.h0"] = 0.05
        out["rmsea.notclose.pvalue"] = stats.ncx2.cdf(chisq, df, n * df * 0.08 ** 2) if df > 0 else np.nan
        out["rmsea.notclose.h0"] = 0.08
        lower = np.tril_indices(p)
        residual = s - sigma
        # with a mean structure the "rmr"/"srmr" family also averages the mean residuals
        mean_residual = self.sample_mean - self.implied_mean() if self.meanstructure else np.zeros(0)

        def root_mean_square(values, means):
            return np.sqrt(np.mean(np.concatenate([values, means]) ** 2))

        sd_s = np.sqrt(np.diag(s))
        scale = np.outer(sd_s, sd_s)
        out["rmr"] = root_mean_square(residual[lower], mean_residual)
        out["rmr_nomean"] = root_mean_square(residual[lower], np.zeros(0))
        bentler_means = mean_residual / sd_s if self.meanstructure else np.zeros(0)
        out["srmr"] = out["srmr_bentler"] = root_mean_square((residual / scale)[lower], bentler_means)
        out["srmr_bentler_nomean"] = root_mean_square((residual / scale)[lower], np.zeros(0))
        corr_s = s / scale
        sd_sigma = np.sqrt(np.diag(sigma))
        corr_sigma = sigma / np.outer(sd_sigma, sd_sigma)
        strict_lower = np.tril_indices(p, -1)
        crmr_means = (self.sample_mean / sd_s - self.implied_mean() / sd_sigma) if self.meanstructure else np.zeros(0)
        # lavaan's crmr (lav_residuals_summary) scales the mean residuals by the observed standard deviations
        out["crmr"] = root_mean_square((corr_s - corr_sigma)[strict_lower], mean_residual / sd_s if self.meanstructure
                                       else np.zeros(0))
        out["crmr_nomean"] = root_mean_square((corr_s - corr_sigma)[strict_lower], np.zeros(0))
        mplus = (corr_s - corr_sigma).copy()
        np.fill_diagonal(mplus, (np.diag(s) - np.diag(sigma)) / np.diag(s))
        out["srmr_mplus"] = root_mean_square(mplus[lower], crmr_means)
        out["srmr_mplus_nomean"] = root_mean_square(mplus[lower], np.zeros(0))
        # lavaan 0.7's gfi is the population estimate n p / (n p + 2 x2 - 2 df), x2 Browne's residual-based
        # statistic (lavTest's "browne.residual.nt.model"; the chi square with FIML); gfi_lisrel is the classic GFI
        np_ = n * p
        x2_rls = chisq if self.missing == "ml" else self._browne_residual_statistic()
        denominator = np_ + 2 * x2_rls - 2 * df
        out["gfi"] = min(np_ / denominator, 1.0) if denominator > 0 else np.nan
        lambda_lower, lambda_upper = _ncp_interval(x2_rls, df, n)
        out["gfi.ci.lower"] = min(np_ / (np_ + 2 * lambda_upper), 1.0)
        out["gfi.ci.upper"] = min(np_ / (np_ + 2 * lambda_lower), 1.0)
        out["gfi.ci.level"] = 0.90
        out["cn_05"], out["cn_01"] = (np.nan, np.nan) if df == 0 and chisq < np.sqrt(np.finfo(float).eps) else (
            stats.chi2.ppf(0.95, df) / (chisq / n) + 1, stats.chi2.ppf(0.99, df) / (chisq / n) + 1)

        # lavaan's 1 - d'Vd / s'Vs (lav_fit_gfi_lisrel) over the means (with a mean structure) and covariances,
        # V the ML weights bdiag(Sigma^-1, D'(Sigma^-1 x Sigma^-1)D / 2) with the fixed predictors' rows zeroed
        # with missing data lavaan's V is lav_mvn_mi_info_expected at the model's moments: the pattern-wise
        # inverses (padded with zeros), weighted by the pattern frequencies over n
        if self.missing == "ml":
            pattern_inverses = []
            for observed, n_k, _, _ in self._patterns:
                padded = np.zeros((p, p))
                padded[np.ix_(observed, observed)] = _inverse(sigma[np.ix_(observed, observed)])
                pattern_inverses.append((n_k / n, padded))
        else:
            pattern_inverses = [(1.0, inv)]

        def weighted(matrix, means):
            matrix = matrix.copy()
            matrix[np.ix_(x, x)] = 0.0
            value = 0.0
            for weight, padded in pattern_inverses:
                value += weight * 0.5 * np.trace(padded @ matrix @ padded @ matrix)
                if self.meanstructure:
                    zeroed = means.copy()
                    zeroed[x] = 0.0
                    value += weight * (zeroed @ padded @ zeroed)
            return value

        gfi_lisrel = 1 - weighted(s - sigma, self.sample_mean - self.implied_mean()) / weighted(s, self.sample_mean)
        out["gfi_lisrel"] = gfi_lisrel
        nel = p * (p + 1) / 2 + (p if self.meanstructure else 0)  # every sample moment, the predictors' too
        out["agfi_lisrel"] = 1 - (nel / df) * (1 - gfi_lisrel) if df > 0 else 1.0
        out["pgfi"] = (df / nel) * gfi_lisrel
        out["mfi"] = np.exp(-0.5 * (chisq - df) / n)
        out["ecvi"] = chisq / n + 2 * npar / n
        if df < 0:  # lav_model_test: no test statistic (NA), so no measure built on it
            for name in ("chisq", "pvalue", "baseline.chisq", "baseline.df", "baseline.pvalue",
                         "cfi", "tli", "nnfi", "rfi", "nfi", "pnfi", "ifi", "rni",
                         "rmsea.ci.lower", "rmsea.ci.upper", "rmsea.pvalue",
                         "rmsea.notclose.pvalue", "gfi", "gfi.ci.lower", "gfi.ci.upper", "cn_05",
                         "cn_01", "mfi", "ecvi"):
                out[name] = np.nan
        if self.missing == "ml":
            # lavaan adds FIML-corrected ("robust") versions (lav_fit_fiml_corrected, version V6)
            robust = {"tli": ["cfi.robust", "tli.robust"], "rni": ["nnfi.robust", "rni.robust"],
                      "rmsea.notclose.h0": ["rmsea.robust", "rmsea.ci.lower.robust", "rmsea.ci.upper.robust",
                                            "rmsea.pvalue.robust", "rmsea.notclose.pvalue.robust"],
                      "gfi.ci.level": ["gfi.robust", "gfi.ci.lower.robust", "gfi.ci.upper.robust"]}
            corrected = self._fiml_corrected(df, baseline_df)
            values = self._robust_indices(corrected, df, baseline_df, n)
            ordered = {}
            for name, value in out.items():
                ordered[name] = value
                for extra in robust.get(name, []):
                    ordered[extra] = values.get(extra, np.nan)
            out = ordered
        return out

    def _fiml_corrected(self, df, baseline_df):
        """
        lavaan's lav_fit_fiml_corrected (version V6, the default test): the model and the baseline refitted to the
        unrestricted (EM) moments as complete data give XX3; the correction c.hat = k / df uses
        k = tr(W_c W_m^-1) - tr(Delta' W_c Delta E^-1), W_m the observed h1 information of the incomplete data at
        the unrestricted moments, W_c the complete-data one, Delta the model's derivatives and E^-1 the inverted
        information (here the h1 information at the unrestricted moments, as lavaan sets it, and under the model's
        constraints Z (Z' I Z)^-1 Z'). The fixed predictors' own moments are zeroed in W_m and W_c; with
        fixed_x = False the baseline keeps the predictors' block saturated (by EM).
        """
        p, n = self.p, self.n
        s, mu = self.sample_cov, self.sample_mean
        basis = []
        for j in range(p):
            for i in range(j, p):
                d = np.zeros((p, p))
                d[i, j] = d[j, i] = 1.0
                basis.append(d)
        q = len(basis)
        # observed h1 information of the incomplete data at the unrestricted moments (per observation)
        wm = np.zeros((p + q, p + q))
        for observed, n_k, mean_k, cov_k in self._patterns:
            a = np.zeros((p, p))
            a[np.ix_(observed, observed)] = np.linalg.inv(s[np.ix_(observed, observed)])
            r = np.zeros(p)
            r[observed] = mean_k - mu[observed]
            c_pad = np.zeros((p, p))
            c_pad[np.ix_(observed, observed)] = cov_k
            m = c_pad + np.outer(r, r)
            ada = [a @ d @ a for d in basis]
            wm[:p, :p] += n_k * a
            for b, d in enumerate(basis):
                cross = a @ d @ a @ r  # d(score of mu)/d sigma_b is -A D A r, the information its negative
                wm[:p, p + b] += n_k * cross
                wm[p + b, :p] += n_k * cross
                derivative = 0.5 * ada[b] - 0.5 * ada[b] @ m @ a - 0.5 * a @ m @ ada[b]
                for e, d_e in enumerate(basis):
                    wm[p + e, p + b] -= n_k * np.sum(d_e * derivative)
        wm /= n
        inv_s = np.linalg.inv(s)
        wc = np.zeros((p + q, p + q))
        wc[:p, :p] = inv_s
        sd = [inv_s @ d for d in basis]
        for b in range(q):
            for e in range(b, q):
                wc[p + b, p + e] = wc[p + e, p + b] = 0.5 * np.sum(sd[b] * sd[e].T)
        # the predictors' own moments are zeroed in W_c always (lavaan refits the model with fixed.x at its default,
        # TRUE) and in W_m with fixed.x
        x = self._fixed_x()
        bx = [self._index["ov"][v] for v in self.ov_x]

        def zero_moments(matrix, positions):
            keep = np.ones(p + q, dtype=bool)
            keep[positions] = False
            for b, (i, j) in enumerate((i, j) for j in range(p) for i in range(j, p)):
                if i in positions and j in positions:
                    keep[p + b] = False
            matrix[~keep, :] = 0.0
            matrix[:, ~keep] = 0.0

        if bx:
            zero_moments(wc, bx)
        if x:
            zero_moments(wm, x)
        wmi = np.linalg.pinv(wm) if x else np.linalg.inv(wm)
        tr1 = np.sum(wc * wmi)

        def moment_derivatives(parameters):
            d_sigma = self._derivatives(parameters)
            d_mu = self._mean_derivatives(parameters)
            return np.array([np.concatenate([m_, [d[i, j] for j in range(p) for i in range(j, p)]])
                             for m_, d in zip(d_mu, d_sigma)]).T

        parameters = [(prm.op, prm.lhs, prm.rhs) for prm in self.free]
        delta = moment_derivatives(parameters)
        # lavaan's information here is h1, unstructured, inverted under the model's constraints
        e_inv = self._constrained_inverse(delta.T @ wm @ delta)
        k = tr1 - np.sum((delta.T @ wc @ delta) * e_inv)
        # lavaan's refit uses optim.method = "none": the FIML estimates stay, and the complete-data ML
        # discrepancy of the unrestricted moments from them (times n) is XX3
        saved = (self.sample_cov, self.sample_mean, self._logdet_s)
        try:
            self._logdet_s = np.linalg.slogdet(s)[1]
            xx3 = n * self._discrepancy(np.array([prm.value for prm in self.free]))
        finally:
            self.sample_cov, self.sample_mean, self._logdet_s = saved
        # the baseline: free means and variances of the other variables (FIML), the predictors' block either
        # fixed (zeroed above) or free and saturated
        data = self.data.to_numpy(dtype=float)
        variances = np.array([np.nanvar(data[:, j]) for j in range(p)])
        y = [j for j in range(p) if j not in bx]
        position = {(i, j): b for b, (i, j) in enumerate((i, j) for j in range(p) for i in range(j, p))}
        columns = [(j, None) for j in y] + [(None, (j, j)) for j in y]
        if bx and not self.fixed_x:
            columns += [(j, None) for j in bx] + [(None, (i, j)) for j in bx for i in bx if i >= j]
        delta_b = np.zeros((p + q, len(columns)))
        for c_, (mean_index, pair) in enumerate(columns):
            if mean_index is not None:
                delta_b[mean_index, c_] = 1.0
            else:
                delta_b[p + position[pair], c_] = 1.0
        e_inv_b = np.linalg.inv(delta_b.T @ wm @ delta_b)
        k_null = tr1 - np.sum((delta_b.T @ wc @ delta_b) * e_inv_b)
        mean_b = np.array([np.nanmean(data[:, j]) for j in range(p)])
        sigma_b = s.copy()  # the predictors' block saturated (fixed: their own moments, else by EM)
        for j in y:
            sigma_b[j, :] = 0.0
            sigma_b[:, j] = 0.0
            sigma_b[j, j] = variances[j]
        mean_b[bx] = mu[bx]
        if bx and not self.fixed_x:
            block = data[:, bx]
            block = block[~np.isnan(block).all(axis=1)]
            mean_x, cov_x = _em_saturated(block, _missing_patterns(block))
            sigma_b[np.ix_(bx, bx)] = cov_x
            mean_b[bx] = mean_x
        diff_b = mu - mean_b
        xx3_null = n * (np.linalg.slogdet(sigma_b)[1] + np.trace(s @ np.linalg.inv(sigma_b))
                        + diff_b @ np.linalg.inv(sigma_b) @ diff_b - np.linalg.slogdet(s)[1] - p)
        return {"xx3": xx3, "c": k / df if df > 0 else 1.0,  # lavaan: c.hat = 1 when df = 0
                "xx3_null": xx3_null,
                "c_null": k_null / baseline_df}

    def _robust_indices(self, corrected, df, baseline_df, n):
        """lavaan's robust ("FIML corrected") CFI, TLI, NNFI, RNI and RMSEA with its interval and p-values."""
        xx3, c, xx3_null, c_null = corrected["xx3"], corrected["c"], corrected["xx3_null"], corrected["c_null"]
        if not np.all(np.isfinite([xx3, c, xx3_null, c_null])):
            return {}
        if df == 0:
            c = 1.0
        scaled = df > 0 and c != 1 and c_null != 1
        t1 = (xx3 - c * df) if scaled else xx3 - df
        t2 = (xx3_null - c_null * baseline_df) if scaled else xx3_null - baseline_df
        cfi = 1.0 if np.isclose(max(t1, 0), 0) and np.isclose(max(t1, t2, 0), 0) else 1 - max(t1, 0) / max(t1, t2, 0)
        tli = 1 - (t1 * baseline_df) / (t2 * df) if df > 0 and abs(t2) > 0 else 1.0
        rni = np.nan if np.isclose(t2, 0) else 1 - t1 / t2
        out = {"cfi.robust": cfi, "tli.robust": tli, "nnfi.robust": tli, "rni.robust": rni}
        scaled_stat = xx3 / c
        out["rmsea.robust"] = np.sqrt(max((xx3 / n) / df - c / n, 0)) if df > 0 else 0.0
        lower, upper = _ncp_interval(scaled_stat, df, n)
        out["rmsea.ci.lower.robust"] = np.sqrt(c * lower / (n * df)) if df >= 1 and lower > 0 else 0.0
        out["rmsea.ci.upper.robust"] = np.sqrt(c * upper / (n * df)) if df >= 1 and upper > 0 else 0.0
        np_ = n * self.p
        denominator = np_ + 2 * xx3 - 2 * c * df
        out["gfi.robust"] = min(np_ / denominator, 1.0) if denominator > 0 else np.nan
        out["gfi.ci.lower.robust"] = min(np_ / (np_ + 2 * c * upper), 1.0)
        out["gfi.ci.upper.robust"] = min(np_ / (np_ + 2 * c * lower), 1.0)
        if df > 0:
            out["rmsea.pvalue.robust"] = 1 - stats.ncx2.cdf(scaled_stat, df, n * df / c * 0.05 ** 2)
            out["rmsea.notclose.pvalue.robust"] = stats.ncx2.cdf(scaled_stat, df, n * df / c * 0.08 ** 2)
        return out

    def _browne_residual_statistic(self):
        """
        lavaan's lavTest(fit, "browne.residual.nt.model") (lav_test_browne, normal theory, model based):
        n [r' G r - b' (D' G D)^-1 b], b = D' G r, with r the residuals of the means (with a mean structure)
        and the covariances (vech), D their derivatives by the free parameters (times the constraints' basis),
        and G the inverse of their normal-theory covariance at the model's Sigma (lav_samp_gamma_nt; with
        fixed predictors Gamma(Sigma) - Gamma(R), R = Sigma less the outcomes' covariance given the predictors,
        and that conditional covariance for the means). Without constraints the fixed predictors' moments are
        left out first; with them lavaan inverts the whole (then singular) matrix by a pseudo-inverse.
        """
        p = self.p
        pairs = [(i, j) for j in range(p) for i in range(j, p)]
        sigma, mu = self.sigma, self.implied_mean()
        parameters = [(prm.op, prm.lhs, prm.rhs) for prm in self.free]
        d_sigma = self._derivatives(parameters)
        residual = [self.sample_cov[i, j] - sigma[i, j] for i, j in pairs]
        delta = [[d[i, j] for d in d_sigma] for i, j in pairs]

        def gamma_nt(cov):  # 2 D+ (cov x cov) D+' in vech coordinates
            return np.array([[cov[i, k] * cov[j, l] + cov[i, l] * cov[j, k] for k, l in pairs] for i, j in pairs])

        x = self._fixed_x()
        if x:
            y = [i for i in range(p) if i not in x]
            conditional = np.zeros((p, p))
            conditional[np.ix_(y, y)] = sigma[np.ix_(y, y)] - sigma[np.ix_(y, x)] @ np.linalg.solve(
                sigma[np.ix_(x, x)], sigma[np.ix_(x, y)])
            gamma, mean_block = gamma_nt(sigma) - gamma_nt(sigma - conditional), conditional
        else:
            gamma, mean_block = gamma_nt(sigma), sigma
        drop = [i in x and j in x for i, j in pairs]
        if self.meanstructure:
            d_mu = self._mean_derivatives(parameters)
            residual = list(self.sample_mean - mu) + residual
            delta = [[d[i] for d in d_mu] for i in range(p)] + delta
            q = len(pairs)
            gamma = np.block([[mean_block, np.zeros((p, q))], [np.zeros((q, p)), gamma]])
            drop = [i in x for i in range(p)] + drop
        residual, delta = np.array(residual), np.array(delta).reshape(len(residual), len(parameters))
        if self._constrained:
            # lavaan's equality-constraint branch keeps the predictors' moments: solve(), else MASS::ginv()
            delta = delta @ self._jac
            if self._nonlinear_eq:  # active inequalities are not used by lavaan here (checked on 7 models)
                delta = delta @ self._null_space(len(self._nonlinear_eq))
            try:
                inverse = np.linalg.inv(gamma)
            except np.linalg.LinAlgError:
                inverse = np.linalg.pinv(gamma)
        else:
            keep = ~np.array(drop)
            residual, delta, gamma = residual[keep], delta[keep], gamma[np.ix_(keep, keep)]
            inverse = np.linalg.inv(gamma)
        weights_residual = inverse @ residual
        a = delta.T @ inverse @ delta
        b = delta.T @ weights_residual
        try:
            correction = b @ np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            correction = b @ np.linalg.pinv(a) @ b
        statistic = residual @ weights_residual - correction
        if -1e-8 < statistic < 0:
            statistic = 0.0
        return self.n * statistic

    def sigma_h1(self):
        """The unrestricted covariance: the sample covariance, or its EM estimate with missing data."""
        return self.sample_cov

    def _pattern_logl(self, sigma, mu):
        """FIML log-likelihood of given moments over the missing-data patterns."""
        total = 0.0
        for observed, n_k, mean_k, cov_k in self._patterns:
            sub = sigma[np.ix_(observed, observed)]
            inv = _inverse(sub)
            diff = mean_k - mu[observed]
            total -= 0.5 * n_k * (len(observed) * np.log(2 * np.pi) + np.linalg.slogdet(sub)[1]
                                  + np.sum(inv * cov_k) + diff @ inv @ diff)
        return total

    def _independence_logl(self):
        """
        Log-likelihood of the baseline model (free means and variances, no covariances) with FIML; with fixed.x
        the predictors (complete: lavaan drops cases without them) keep their sample means and covariances.
        """
        data = self.data.to_numpy(dtype=float)
        x = [self._index["ov"][v] for v in self.ov_x]
        total = 0.0
        for k, column in enumerate(data.T):
            if k in x:
                continue
            values = column[~np.isnan(column)]
            variance = values.var()
            total -= 0.5 * len(values) * (np.log(2 * np.pi) + np.log(variance) + 1)
        if x:  # the predictors' block saturated (by EM when a predictor has missing values)
            block = data[:, x]
            block = block[~np.isnan(block).all(axis=1)]
            patterns = _missing_patterns(block)
            mean, cov = _em_saturated(block, patterns)
            for observed, n_k, mean_k, cov_k in patterns:
                sub = cov[np.ix_(observed, observed)]
                inv = np.linalg.inv(sub)
                diff = mean_k - mean[observed]
                total -= 0.5 * n_k * (len(observed) * np.log(2 * np.pi) + np.linalg.slogdet(sub)[1]
                                      + np.sum(inv * cov_k) + diff @ inv @ diff)
        return total

    def _candidates(self):
        """lavaan's full parameter list (lav_pt_full, strict.exo = FALSE) for modification indices."""
        lv = self.latent
        eqs_y = list(dict.fromkeys(p.lhs for p in self.table if p.op == "~"))
        eqs_x = list(dict.fromkeys(p.rhs for p in self.table if p.op == "~"))
        names = list(dict.fromkeys(eqs_y + eqs_x))
        indicators = {p.rhs for p in self.table if p.op == "=~"}
        nox = [v for v in self.observed if v not in self.ov_x]
        # no loadings on variables in regressions
        rows = [("=~", f, v) for f in lv for v in nox if v not in names]
        # no covariances with variables named only in covariances
        other = {v for v in self.observed if v not in indicators and v not in self.ov_x and v not in names}
        rows += [("~~", nox[j], nox[i]) for j in range(len(nox)) for i in range(j, len(nox))
                 if nox[j] not in other and nox[i] not in other]
        x = self.ov_x
        rows += [("~~", x[j], x[i]) for j in range(len(x)) for i in range(j, len(x))]
        rows += [("~~", lv[j], lv[i]) for j in range(len(lv)) for i in range(j, len(lv))]
        # no regressions of an observed indicator (lavaan's ov.ind) on a latent variable
        rows += [("~", a, b) for a in names for b in names
                 if a != b and not (a in indicators and a not in lv and b in lv)]
        if self.meanstructure:
            rows += [("~1", v, "") for v in self.observed + lv]
        return rows

    def modification_indices(self, delta=0.1, alpha=0.05, high_power=0.75, power=True, free_remove=False,
                             minimum_value=0):
        """
        lavaan::modificationIndices(fit, standardized = TRUE, cov.std = TRUE, information =
        "expected", sort. = TRUE, ...): score tests of every parameter lavaan considers, with
        expected parameter changes. power=True (rwf's report_cfa) adds delta, ncp, power and
        Saris' decision and keeps sepc.all only; power=False (lavaan's default) gives sepc.lv,
        sepc.all and sepc.nox. free_remove=True drops the model's own parameters (lavaan's
        default); rows with an index of minimum_value or less are dropped when it is above 0.
        """
        def key(op, lhs, rhs):
            return (op, *sorted((lhs, rhs))) if op == "~~" else (op, lhs, rhs)

        existing = {key(p.op, p.lhs, p.rhs) for p in self.table}
        model_rows = [(p.op, p.lhs, p.rhs) for p in self.free]
        # fixed parameters of the model (e.g. marker loadings) are candidates too; freeing one is
        # only testable while the model stays identified, otherwise its index is missing
        fixed_rows = [(p.op, p.lhs, p.rhs) for p in self.table if not p.free]
        extra_rows = fixed_rows + [r for r in self._candidates() if key(*r) not in existing]
        information = self._expected_information(model_rows + extra_rows)
        q = len(model_rows)
        i22, i12, i11 = information[:q, :q], information[q:, :q], information[q:, q:]
        # under the model's equality constraints, as lavaan's (which still doesn't test releasing them)
        i22_inv = self._constrained_inverse(i22)
        v_diag = np.diag(i11) - np.einsum("ij,jk,ik->i", i12, i22_inv, i12)
        v_diag = np.where(v_diag < np.finfo(float).eps ** (1 / 3), np.nan, v_diag)
        score = self._score(model_rows + extra_rows)
        n = self.n
        mi = np.concatenate([n * score[:q] ** 2 / np.diag(i22), n * score[q:] ** 2 / v_diag])
        d = -n * score
        d = np.where(np.abs(d) < 1e-15, 1.0, d)
        epc = mi / d
        values = {key(p.op, p.lhs, p.rhs): p.value for p in self.table if not p.exo}
        rows = []
        for (op, lhs, rhs), m, e in zip(model_rows + extra_rows, mi, epc):
            size, small = e, False
            if op == "~~" and lhs == rhs:
                # cov.std: a variance is standardized by itself (not a fixed predictor's, as lavaan's exo == 0)
                size = values.get(key(op, lhs, rhs), e)
                if abs(size) < np.sqrt(np.finfo(float).eps):
                    size, small = np.nan, True
            sepc_lv, sepc_all, sepc_nox = self._standardized(Parameter(lhs, op, rhs, True, abs(size), False))
            if small:  # lavaan: the sepc of such a variance is 0
                sepc_lv = sepc_all = sepc_nox = 0.0
            rows.append({"lhs": lhs, "op": op, "rhs": rhs, "mi": m, "epc": e, "sepc.lv": np.sign(e) * sepc_lv,
                         "sepc.all": np.sign(e) * sepc_all, "sepc.nox": np.sign(e) * sepc_nox,
                         "_model": (op, lhs, rhs) in model_rows})
        table = pd.DataFrame(rows)
        # lavaan's row names: positions in its parameter table (with its rows of definitions and constraints,
        # which are no candidates), then in the candidates it adds
        lavaan_order = [key(p.op, p.lhs, p.rhs) for p in self.table]
        lavaan_order += [None] * (len(self._extras) + self._system_eq)
        lavaan_order += [key(*r) for r in self._candidates() if key(*r) not in existing]
        position = {k: i + 1 for i, k in enumerate(lavaan_order)}
        table.index = [position.get(key(op, lhs, rhs)) for op, lhs, rhs in zip(table["op"], table["lhs"], table["rhs"])]
        if free_remove:
            table = table[~table["_model"]]
        table = table.drop(columns="_model")
        if not power:
            table = table.iloc[np.argsort(-table["mi"].to_numpy(), kind="stable")]
            if minimum_value > 0:
                table = table[table["mi"] > minimum_value]
            return table[table["mi"].notna()]
        table = table.drop(columns=["sepc.lv", "sepc.nox"])
        table["delta"] = delta
        table["ncp"] = (table["mi"] / (table["epc"] * table["epc"])) * delta ** 2
        table["power"] = 1 - stats.ncx2.cdf(stats.chi2.ppf(1 - alpha, 1), 1, table["ncp"])
        significant = table["mi"] > stats.chi2.ppf(1 - alpha, 1)
        high = table["power"] > high_power
        epc_high = table["epc"].abs() > delta
        decision = np.full(len(table), "", dtype=object)
        decision[~significant & ~high] = "(i)"
        decision[significant & ~high] = "**(m)**"
        decision[~significant & high] = "(nm)"
        decision[significant & high & ~epc_high] = "epc:nm"
        decision[significant & high & epc_high] = "*epc:m*"
        table["decision"] = decision
        table = table.iloc[np.argsort(-table["mi"].to_numpy(), kind="stable")]
        if minimum_value > 0:
            table = table[table["mi"] > minimum_value]
        return table[table["mi"].notna()]  # indexed by lavaan's row numbers, as rwf's sheet shows them

    def inspect(self, what="est"):
        """
        lavaan::inspect(fit, "est") or (what="std") the completely standardized estimates, as a dict of
        lavaan's model matrices: lambda, theta, psi, beta (when a parameter is in it: regressions, or the
        loading of an indicator that is also an outcome) and, with a mean structure, nu and alpha. Observed
        variables in regressions are lavaan's dummy latent variables (lambda 1, their (co)variances in psi).
        """
        if what not in ("est", "std"):
            raise ValueError('what must be "est" or "std"')
        mats = {name: m.copy() for name, m in self._all_matrices().items()}
        if what == "std":
            # the same standardization as parameter_estimates' std.all, parameter by parameter; the dummies'
            # loadings of 1 stay 1
            for prm in self.table:
                kind, i, j = prm.where
                value = self._standardized(prm)[1]
                if kind in ("nu", "alpha"):
                    mats[kind][i] = value
                else:
                    mats[kind][i, j] = value
                    if kind in ("theta", "psi"):
                        mats[kind][j, i] = value
        result = {
            "lambda": pd.DataFrame(mats["lambda"], index=self.observed, columns=self.lv_names),
            "theta": pd.DataFrame(mats["theta"], index=self.observed, columns=self.observed),
            "psi": pd.DataFrame(mats["psi"], index=self.lv_names, columns=self.lv_names),
        }
        if any(prm.where[0] == "beta" for prm in self.table):
            result["beta"] = pd.DataFrame(mats["beta"], index=self.lv_names, columns=self.lv_names)
        if self.meanstructure:
            result["nu"] = pd.DataFrame({"intercept": mats["nu"]}, index=self.observed)
            result["alpha"] = pd.DataFrame({"intercept": mats["alpha"]}, index=self.lv_names)
        return result

    def predict(self):
        """
        Factor scores of the latent variables (not lavaan's dummies) by the regression method, as
        lavaan::lavPredict(fit) (lav_predict_eta_normal): E(eta) + VETA Lambda*' Sigma^-1 (y - E(y)), where
        VETA is the latent covariance, Lambda* is lambda with each dummy outcome's row replaced by its row of
        beta (lav_lisrel_lambda), and without a mean structure the dummies' intercepts reproduce their sample
        means (lav_lisrel_alpha0) and E(y) follows lav_lisrel_nu0. With missing data each case is scored from
        the variables it has.
        """
        mats = self._all_matrices()
        lam, psi, beta = mats["lambda"], mats["psi"], mats["beta"]
        c = np.linalg.inv(np.eye(self.m) - beta)
        k = len(self.latent)  # the model's latent variables come first, the dummies after them
        veta = c @ psi @ c.T
        ov, lv = self._index["ov"], self._index["lv"]
        dummy_ov = [ov[v] for v in self.dummies]
        dummy_lv = [lv[v] for v in self.dummies]
        x = self.data.to_numpy(dtype=float)
        if self.meanstructure:
            alpha, nu = mats["alpha"], mats["nu"]
        else:
            sample_mean = x.mean(axis=0)
            alpha = np.zeros(self.m)
            if self.dummies:
                alpha[dummy_lv] = np.linalg.solve((lam @ c)[np.ix_(dummy_ov, dummy_lv)], sample_mean[dummy_ov])
            if any(v in self.ov_x for v in self.dummies):
                nu = sample_mean - lam @ c @ alpha
                nu[dummy_ov] = 0.0
            else:
                nu = sample_mean
        eta = c @ alpha
        expected_y = nu + lam @ eta
        lam_star = lam.copy()
        for name in self.dummies:
            if name not in self.ov_x:  # a dummy outcome: its regression on the other latent variables
                lam_star[ov[name]] = beta[lv[name]]
        if self.missing != "ml":
            weights = veta @ lam_star.T @ _inverse(self.sigma)
            scores = eta + (x - expected_y) @ weights.T
        else:
            scores = np.empty((len(x), self.m))
            for i, row in enumerate(x):
                observed = np.flatnonzero(~np.isnan(row))
                weights = veta @ lam_star[observed].T @ _inverse(self.sigma[np.ix_(observed, observed)])
                scores[i] = eta + (row[observed] - expected_y[observed]) @ weights.T
        return pd.DataFrame(scores[:, :k], columns=self.latent, index=self.data.index)

    def _rsquare_items(self):
        """The (variable, R squared) pairs of parameter_estimates' r2 rows."""
        return list(self.rsquare().items())

    def rsquare(self):
        """
        lavaan's R squared (lav_inspect_rsquare): 1 - std.all of the (residual) variance of every indicator and
        every variable on the left of a regression, in the order of those variances in the parameter table;
        above 1 (after a negative residual variance) it is missing.
        """
        outcomes = {p.rhs for p in self.table if p.op == "=~"} | {p.lhs for p in self.table if p.op == "~"}
        result = {}
        for prm in self.table:
            if prm.op == "~~" and prm.lhs == prm.rhs and prm.lhs in outcomes and prm.lhs not in result:
                value = 1 - self._standardized(prm)[1]
                result[prm.lhs] = np.nan if value > 1 else value
        return result


# lavaan's group.equal keywords that pwf ports (lav_pt_labels)
_GROUP_EQUAL = ("loadings", "intercepts", "means", "residuals", "residual.covariances",
                "lv.variances", "lv.covariances", "regressions")
# the other values lavaan accepts (lav_options_default); thresholds and composites are in no
# model pwf fits with groups, so these keywords change nothing, as in lavaan
_GROUP_EQUAL_OTHER = ("", "none", "all", "thresholds", "composite.loadings", "composite.weights")


def _group_equal_keywords(group_equal):
    """
    lavaan's group.equal as lav_options_set reads it: "none" first or only empty strings mean no
    equal parameters, "all" every kind; a value lavaan does not know stops as in lavaan.

    Examples:
    >>> _group_equal_keywords("none"), _group_equal_keywords(["loadings", "thresholds"])
    ([], ['loadings', 'thresholds'])
    >>> _group_equal_keywords("all")[:3]
    ['loadings', 'composite.weights', 'intercepts']
    """
    values = _as_list(group_equal)
    unknown = [v for v in values if v not in _GROUP_EQUAL + _GROUP_EQUAL_OTHER]
    if unknown:
        raise ValueError(f'invalid value in group_equal option: "{unknown[0]}"')  # lavaan's
    if not values or values[0] == "none" or all(v == "" for v in values):
        return []
    if "all" in values:
        return ["loadings", "composite.weights", "intercepts", "means", "thresholds",
                "regressions", "residuals", "residual.covariances", "lv.variances",
                "lv.covariances"]
    return values


def _as_list(value):
    """None, a string or a list of strings (R's character vector) as a list."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _srmr_family(s, sigma, mean, mu):
    """
    The rmr, srmr (Bentler), crmr and srmr_mplus of one group with a mean structure, and their
    _nomean versions: the single-group formulas of SEMFit.fit_measures (lavaan's
    lav_fit_srmr_lavobject).

    Examples:
    >>> s = np.array([[1.0, 0.5], [0.5, 1.0]])
    >>> round(float(_srmr_family(s, np.eye(2), np.zeros(2), np.zeros(2))["srmr_bentler"]), 4)
    0.2236
    """
    p = len(s)
    lower, strict_lower = np.tril_indices(p), np.tril_indices(p, -1)
    residual, mean_residual, none = s - sigma, mean - mu, np.zeros(0)

    def root_mean_square(values, means):
        return np.sqrt(np.mean(np.concatenate([values, means]) ** 2))

    sd_s = np.sqrt(np.diag(s))
    scale = np.outer(sd_s, sd_s)
    out = {"rmr": root_mean_square(residual[lower], mean_residual),
           "rmr_nomean": root_mean_square(residual[lower], none),
           "srmr_bentler": root_mean_square((residual / scale)[lower], mean_residual / sd_s),
           "srmr_bentler_nomean": root_mean_square((residual / scale)[lower], none)}
    sd_sigma = np.sqrt(np.diag(sigma))
    correlation_residual = s / scale - sigma / np.outer(sd_sigma, sd_sigma)
    out["crmr"] = root_mean_square(correlation_residual[strict_lower], mean_residual / sd_s)
    out["crmr_nomean"] = root_mean_square(correlation_residual[strict_lower], none)
    mplus = correlation_residual.copy()
    np.fill_diagonal(mplus, (np.diag(s) - np.diag(sigma)) / np.diag(s))
    out["srmr_mplus"] = root_mean_square(mplus[lower], mean / sd_s - mu / sd_sigma)
    out["srmr_mplus_nomean"] = root_mean_square(mplus[lower], none)
    return out


def _browne_moments(block):
    """
    One group's pieces of Browne's residual-based statistic (lavaan's lav_test_browne, normal
    theory, model based, as SEMFit._browne_residual_statistic): the residuals of the means and the
    covariances (vech), their derivatives by the group's free parameters, the normal-theory Gamma at
    the model's moments (with fixed predictors Gamma(Sigma) - Gamma(R)) and which moments are the
    fixed predictors' own.
    """
    p = block.p
    pairs = [(i, j) for j in range(p) for i in range(j, p)]
    sigma, mu = block.sigma, block.implied_mean()
    parameters = [(prm.op, prm.lhs, prm.rhs) for prm in block.free]
    d_sigma, d_mu = block._derivatives(parameters), block._mean_derivatives(parameters)
    residual = np.concatenate([block.sample_mean - mu,
                               [block.sample_cov[i, j] - sigma[i, j] for i, j in pairs]])
    d_cov = np.array([[d[i, j] for d in d_sigma] for i, j in pairs])
    delta = np.vstack([np.array(d_mu).T.reshape(p, len(parameters)),
                       d_cov.reshape(len(pairs), len(parameters))])

    def gamma_nt(cov):
        return np.array([[cov[i, k] * cov[j, l] + cov[i, l] * cov[j, k] for k, l in pairs]
                         for i, j in pairs])

    x = block._fixed_x()
    if x:
        y = [i for i in range(p) if i not in x]
        conditional = np.zeros((p, p))
        conditional[np.ix_(y, y)] = sigma[np.ix_(y, y)] - sigma[np.ix_(y, x)] @ np.linalg.solve(
            sigma[np.ix_(x, x)], sigma[np.ix_(x, y)])
        gamma, mean_block = gamma_nt(sigma) - gamma_nt(sigma - conditional), conditional
    else:
        gamma, mean_block = gamma_nt(sigma), sigma
    q = len(pairs)
    gamma = np.block([[mean_block, np.zeros((p, q))], [np.zeros((q, p)), gamma]])
    drop = np.array([i in x for i in range(p)] + [i in x and j in x for i, j in pairs], dtype=bool)
    return residual, delta, gamma, drop


class _GroupFit(SEMFit):
    """
    A multi-group fit, as lavaan's cfa()/sem() with group =: one SEMFit block per group (its rows,
    data and moments, in the order the groups first appear in the data, and its syntax: the values and
    labels of lavaan's c(...) modifiers, see _group_syntax), the stacked parameter table
    with lavaan's group.equal labels (.pN. of the first group's row) less the group.partial rows,
    the constraints and definitions (==, <, >, :=) of the whole model on the labels of any group
    (SEMFit's code on the stacked table), and the ML discrepancy F = sum_g (n_g / N) F_g. Every
    group has a mean structure, as lavaan's. The results are lavaan's: the parameters stacked by
    group (block and group columns; 0 for the constraints and definitions), the standardized
    solution of each group, fit measures of the whole model (the RMSEA times sqrt(G), the SRMR
    family as the n_g / N weighted mean of the groups'), and per group dicts of inspect(),
    rsquare() and predict().
    """

    def __init__(self, model, data, group, group_equal=None, group_partial=None, std_lv=False,
                 missing="listwise", meanstructure=False, fixed_x=True):
        if missing != "listwise":
            raise NotImplementedError('missing = "ml" with groups is not ported')
        if group not in data.columns:
            raise ValueError(f"grouping variable {group!r} not found")  # lavaan's message
        group_equal = _group_equal_keywords(group_equal)  # as lavaan's options: "all" expanded
        partial = {re.sub(r"\s+", "", name) for name in _as_list(group_partial)}
        # the group labels as lavaan writes them: R's as.character (2.0 is "2", 1e5 is "1e+05")
        text = [r_label(v) if pd.notna(v) else None for v in data[group]]
        self.group, self.group_equal = group, group_equal
        self.group_partial = _as_list(group_partial)
        # lavaan: order of appearance
        self.groups = list(dict.fromkeys(t for t in text if t is not None))
        if not self.groups:
            raise ValueError(f"grouping variable {group!r} has no values")
        # lavaan's c(...) modifiers: each group's block has its own values and labels
        syntaxes = _group_syntax(model, len(self.groups))
        # the constraints and definitions (==, <, >, :=) belong to the whole model (lavaan's block
        # 0, after every group's rows): they may name the labels of several groups
        _, extras = _parse(syntaxes[0])
        syntaxes = [_without_constraints(syntax) for syntax in syntaxes]
        self._plain_labels = _plain_labels(model)
        self.blocks = []
        for k, label in enumerate(self.groups):
            with warnings.catch_warnings():
                if k > 0:  # lavaan warns once about the syntax
                    warnings.simplefilter("ignore")
                rows = data.loc[np.array([t == label for t in text])]
                self.blocks.append(SEMFit(syntaxes[k], rows, std_lv=std_lv, missing=missing,
                                          meanstructure=True, fixed_x=fixed_x, estimate=False))
            if not _positive_definite(self.blocks[-1].sample_cov):  # lav_samp_icov stops
                raise ValueError("sample covariance matrix is not positive-definite")
        if self._plain_labels and not group_equal:  # lav_model_pt
            warnings.warn("using a single label per parameter in a multiple group setting implies "
                          "imposing equality constraints across all the groups; If this is not "
                          "intended, either remove the label(s), or use a vector of labels (one "
                          "for each group); See the Multiple groups section in the man page of "
                          "model.syntax.")
        first = self.blocks[0]
        latent, nox = first.latent, [v for v in first.observed if v not in first.ov_x]
        # lavaan's lav_pt_flat for groups 2..G: with equal intercepts the latent means are free
        # (unless the means are equal too), with std.lv and equal loadings the latent variances
        for block in self.blocks[1:]:
            for prm in block.table:
                if prm.user:
                    continue
                if prm.op == "~1" and prm.lhs in latent and "intercepts" in group_equal \
                        and "means" not in group_equal:
                    prm.free = True
                if std_lv and "loadings" in group_equal and prm.op == "~~" and prm.lhs == prm.rhs \
                        and prm.lhs in latent:
                    prm.free = True

        def is_equal(prm):  # lav_pt_labels: the rows each keyword of group.equal makes equal
            if prm.op in ("=~", "~"):
                kind = "loadings" if prm.op == "=~" else "regressions"
            elif prm.op == "~1":
                return ("intercepts" in group_equal and prm.lhs in nox) or ("means" in group_equal
                                                                            and prm.lhs in latent)
            elif prm.lhs in nox:
                kind = "residuals" if prm.lhs == prm.rhs else "residual.covariances"
            elif prm.lhs in latent:
                kind = "lv.variances" if prm.lhs == prm.rhs else "lv.covariances"
            else:
                return False
            return kind in group_equal

        # equal rows share the label .pN. of their first group's row; a fixed one fixes them all,
        # unlabeled
        for k, prm in enumerate(first.table):
            twins = [block.table[k] for block in self.blocks]
            if not is_equal(prm) or f"{prm.lhs}{prm.op}{prm.rhs}" in partial \
                    or any(t.label for t in twins):
                continue
            if any(not t.free for t in twins):
                fixed = next(t for t in twins if not t.free)
                for t in twins:
                    t.free, t.value = False, fixed.value
            else:
                for t in twins:
                    t.label = f".p{k + 1}."
        self.table = []
        for g, block in enumerate(self.blocks, start=1):
            for prm in block.table:
                prm.group = g
            block.free = [prm for prm in block.table if prm.free]
            block._start()  # lavaan's starting values per group, from the group's own moments
            self.table += block.table
        self.model_syntax, self.std_lv, self.missing, self.fixed_x = model, std_lv, missing, fixed_x
        self.meanstructure = True
        for name in ("latent", "observed", "ov_x", "endogenous", "dummies", "lv_names", "_index",
                     "p", "m"):
            setattr(self, name, getattr(first, name))
        self.n_g = [block.n for block in self.blocks]
        # lavaan's norig: rows before deletion
        self.n_original = [text.count(label) for label in self.groups]
        self.n = sum(self.n_g)
        self._weights = np.array(self.n_g, dtype=float) / self.n
        self.data = pd.concat([block.data for block in self.blocks])
        self.sample_cov = [block.sample_cov for block in self.blocks]
        self.sample_mean = [block.sample_mean for block in self.blocks]
        self._start_cov = [block._start_cov for block in self.blocks]
        self.free = [prm for prm in self.table if prm.free]
        labels = {prm.label for prm in self.table if prm.label}
        defined = [extra["lhs"] for extra in extras if extra["op"] == ":="]
        clash = [name for name in defined if name in labels or defined.count(name) > 1]
        if clash:  # as SEMFit's
            raise ValueError(f"the defined parameter {clash[0]!r} is already a label or defined "
                             "twice")
        self._extras = extras
        self._setup_constraints()
        self._estimate()

    # ------------------------------------------------------------------ estimation
    def _set(self, rows):
        """Puts the free parameters' values into the table (and so into the groups' tables)."""
        for prm, value in zip(self.free, rows):
            prm.value = value

    def _discrepancy(self, theta):
        """sum_g (n_g / N) times each group's discrepancy (twice lavaan's F_g)."""
        self._set(theta)
        total = 0.0
        for weight, block in zip(self._weights, self.blocks):
            value = block._discrepancy(None)
            if not np.isfinite(value):
                return np.inf
            total += weight * value
        return total

    def _gradient(self, theta):
        self._set(theta)
        return np.concatenate([weight * block._gradient(None)
                               for weight, block in zip(self._weights, self.blocks)])

    def _runaway(self, rows):
        out, start = [], 0
        for block in self.blocks:
            out += block._runaway(rows[start:start + len(block.free)])
            start += len(block.free)
        return out

    def _parscale(self):
        return np.concatenate([block._parscale() for block in self.blocks])

    def _simple_start(self, means=False):
        return np.concatenate([block._simple_start(means) for block in self.blocks])

    def _group_information(self):
        """sum_g n_g I_g, the expected information of the stacked free parameters (block
        diagonal)."""
        q = len(self.free)
        information, start = np.zeros((q, q)), 0
        for block in self.blocks:
            parameters = [(prm.op, prm.lhs, prm.rhs) for prm in block.free]
            k = len(parameters)
            information[start:start + k, start:start + k] = block.n * block._information(
                block._derivatives(parameters), block._mean_derivatives(parameters))
            start += k
        return information

    def _group_inverse(self, information, warn=False):
        """
        _constrained_inverse, or for a computationally singular matrix (a model that is not
        identified, such as the scalar model of a higher-order factor, whose latent means are all
        free) its generalized inverse, as lavaan's lav_model_info_augment_invert: R's solve() stops
        when the reciprocal condition number is below the machine epsilon, and lavaan then takes
        MASS::ginv with tol eps^(3/4); its lav_model_vcov warns.
        """
        inner = self._jac.T @ information @ self._jac if self._constrained else information
        try:
            singular = np.linalg.cond(inner, 1) > 1 / np.finfo(float).eps
        except np.linalg.LinAlgError:
            singular = True
        if not singular:
            try:
                return self._constrained_inverse(information)
            except np.linalg.LinAlgError:
                pass
        if warn:
            warnings.warn("The variance-covariance matrix of the estimated parameters (vcov) does "
                          "not appear to be positive definite! This may be a symptom that the "
                          "model is not identified.")
        inverse = np.linalg.pinv(inner, rcond=np.finfo(float).eps ** 0.75)
        return self._jac @ inverse @ self._jac.T if self._constrained else inverse

    def _estimate(self):
        for block in self.blocks:
            block._logdet_s = np.linalg.slogdet(block.sample_cov)[1]
        if self._constrained:
            def objective(theta):
                return self._discrepancy(self._rows(theta))

            def gradient(theta):
                return self._jac.T @ self._gradient(self._rows(theta))
        else:
            objective, gradient = self._discrepancy, self._gradient
        rows0 = np.array([prm.value for prm in self.free], dtype=float)
        self._set(self._rows(self._theta(rows0)))
        if not all(_positive_definite(block.implied()) for block in self.blocks):
            for _ in range(4):  # lavaan's 4 optim.attempts each warn and none estimates
                warnings.warn("initial model-implied matrix (Sigma) is not positive definite; "
                              "check your model and/or starting parameters.")
            self._set(rows0)
            self.converged = False
            for block in self.blocks:
                block.sigma = block.implied()
            self.sigma = [block.sigma for block in self.blocks]
            self.fmin = self.logl = np.nan
            self.vcov = np.full((len(self.free), len(self.free)), np.nan)
            for prm in self.free:
                prm.se = np.nan
            return
        if self._nonlinear_eq or self._inequalities:  # as SEMFit._estimate
            fit = polish = self._constrained_optimum(objective, gradient, self._theta(rows0))
            theta = fit.x
        else:
            # lavaan's optim.attempts, as SEMFit._estimate (pwf's own last resorts are not used)
            tried = [self._attempt(objective, gradient, rows0)]
            if not self._usable(tried[-1][2], objective, gradient):
                parscale, simple = self._parscale(), self._simple_start()
                for rows, scaled in ((rows0, True), (simple, False), (simple, True)):
                    tried.append(self._attempt(objective, gradient, rows,
                                               parscale if scaled else None, scale_start=True,
                                               maxiter=2000))
                    if self._usable(tried[-1][2], objective, gradient):
                        break
            usable = [self._usable(t[2], objective, gradient) for t in tried]
            values = [objective(t[2]) if np.all(np.isfinite(t[2])) else np.inf for t in tried]
            values = [v if np.isfinite(v) else np.inf for v in values]
            fit, polish, theta = tried[usable.index(True) if any(usable) else
                                       int(np.argmin(values))]
            if not np.all(np.isfinite(theta)):
                raise RuntimeError("the model did not converge")
        dx = gradient(theta)
        if self._nonlinear_eq or self._inequalities:
            self._set_active_constraints(theta, dx)
            if len(self._active_jac):  # the gradient is zero in the free directions only
                dx = dx - self._active_jac.T @ np.linalg.lstsq(self._active_jac.T, dx,
                                                               rcond=None)[0]
        rows = self._rows(theta)
        self._set(rows)
        self.converged = bool(fit.success or polish.success or np.all(np.abs(dx) <= 1e-3))
        for block in self.blocks:
            block.sigma = block.implied()
        self.sigma = [block.sigma for block in self.blocks]
        self.fmin = 0.5 * self._discrepancy(rows)
        self.vcov = self._group_inverse(self._group_information(), warn=True)
        variances = np.diag(self.vcov)
        with np.errstate(invalid="ignore"):
            ses = np.sqrt(variances)
        if np.any(variances < 0):
            warnings.warn("some standard errors could not be computed (missing): the information "
                          "matrix is not positive definite at the solution, so the model may not "
                          "be identified")
        for prm, se in zip(self.free, ses):
            prm.se = se

    # ------------------------------------------------------------------ results
    def _block_of(self, prm):
        return self.blocks[prm.group - 1]

    def implied(self, theta=None):
        """The model-implied covariance matrix of every group (a list)."""
        if theta is not None:
            self._set(theta)
        return [block.implied() for block in self.blocks]

    def implied_mean(self, theta=None):
        """The model-implied means of every group (a list)."""
        if theta is not None:
            self._set(theta)
        return [block.implied_mean() for block in self.blocks]

    def _standardized(self, prm):
        return self._block_of(prm)._standardized(prm)

    def _rsquare_items(self):
        return [(name, value) for values in self.rsquare().values()
                for name, value in values.items()]

    def parameter_estimates(self, level=0.95, remove_eq=True, remove_ineq=True):
        """
        lavaan::parameterEstimates(fit, standardized = TRUE, rsquare = TRUE) of a multi-group fit:
        the rows of every group in turn, the definitions (:=) and constraints (==, <, >; with
        remove_eq or remove_ineq False) of the whole model, with block and group 0 as lavaan's, then
        the R squared rows of every group, with lavaan's block and group columns after rhs (std.lv
        and std.all are standardized within each group); see SEMFit.parameter_estimates.
        """
        table = SEMFit.parameter_estimates(self, level=level, remove_eq=remove_eq,
                                           remove_ineq=remove_ineq)
        r2 = [g for g, values in enumerate(self.rsquare().values(), start=1) for _ in values]
        groups = [prm.group for prm in self.table]
        groups += [0] * (len(table) - len(groups) - len(r2)) + r2
        table.insert(3, "block", groups)
        table.insert(4, "group", groups)
        return table

    def _sigma_blocks(self):
        """The groups, whose own sigma standardizes their rows (SEMFit.standardized_solution)."""
        return self.blocks

    def inspect(self, what="est"):
        """lavaan::inspect(fit, "est"/"std") of a multi-group fit: {group label: the group's
        matrices}."""
        return {label: block.inspect(what) for label, block in zip(self.groups, self.blocks)}

    def rsquare(self):
        """lavaan's R squared per group: {group label: {variable: R squared}}."""
        return {label: block.rsquare() for label, block in zip(self.groups, self.blocks)}

    def predict(self):
        """lavaan::lavPredict(fit) of a multi-group fit: {group label: the group's factor
        scores}."""
        return {label: block.predict() for label, block in zip(self.groups, self.blocks)}

    def _group_statistics(self):
        """
        Every group's pieces of the fit (lavaan's stat.group, baseline stat.group, loglik.group,
        fx.group and SRMR): one row per group with nobs, chisq = 2 n_g F_g, baseline_chisq, logl,
        unrestricted_logl, fx = F_g, srmr_bentler (with the means) and srmr_mplus.
        """
        rows = []
        for g, (label, block) in enumerate(zip(self.groups, self.blocks), start=1):
            s, n_g, p = block.sample_cov, block.n, block.p
            fx = 0.5 * block._discrepancy(None)
            inv = _inverse(block.sigma)
            diff = block.sample_mean - block.implied_mean()
            logl = -n_g / 2 * (p * np.log(2 * np.pi) + np.linalg.slogdet(block.sigma)[1]
                               + np.trace(s @ inv) + diff @ inv @ diff)
            unrestricted = -n_g / 2 * (p * np.log(2 * np.pi) + block._logdet_s + p)
            bx = [block._index["ov"][v] for v in block.ov_x]
            y = [i for i in range(p) if i not in bx]
            logdet_x = np.linalg.slogdet(s[np.ix_(bx, bx)])[1] if bx else 0.0
            srmr = _srmr_family(s, block.sigma, block.sample_mean, block.implied_mean())
            baseline = n_g * (np.sum(np.log(np.diag(s)[y])) + logdet_x - block._logdet_s)
            rows.append({"group": g, "label": label, "nobs": n_g, "chisq": 2 * n_g * fx,
                         "baseline_chisq": baseline, "logl": logl - block._x_logl(),
                         "unrestricted_logl": unrestricted - block._x_logl(), "fx": fx,
                         "srmr_bentler": srmr["srmr_bentler"], "srmr_mplus": srmr["srmr_mplus"]})
        return pd.DataFrame(rows)

    def _browne_residual_statistic(self):
        """
        lavaan's lavTest(fit, "browne.residual.nt.model") of a multi-group fit (lav_test_browne):
        without equality constraints the sum of the groups' statistics; with them N (q1 - q2) over
        the stacked groups, q1 = r' W r, q2 = r' W D (D' W D)^+ D' W r, W = bdiag(Gamma_g^-1 n_g /
        N) and D the stacked derivatives times the constraints' basis.
        """
        pieces = [_browne_moments(block) for block in self.blocks]
        if not self._constrained:
            total = 0.0
            for block, (residual, delta, gamma, drop) in zip(self.blocks, pieces):
                keep = ~drop
                residual, delta, gamma = residual[keep], delta[keep], gamma[np.ix_(keep, keep)]
                inverse = np.linalg.inv(gamma)
                b = delta.T @ inverse @ residual
                a = delta.T @ inverse @ delta
                try:
                    correction = b @ np.linalg.solve(a, b)
                except np.linalg.LinAlgError:
                    correction = b @ np.linalg.pinv(a) @ b
                statistic = residual @ inverse @ residual - correction
                total += block.n * (0.0 if -1e-8 < statistic < 0 else statistic)
            return total
        rows = sum(len(residual) for residual, _, _, _ in pieces)
        delta_all, weights = np.zeros((rows, len(self.free))), []
        row, column = 0, 0
        for block, (residual, delta, gamma, _) in zip(self.blocks, pieces):
            delta_all[row:row + len(residual), column:column + delta.shape[1]] = delta
            row, column = row + len(residual), column + delta.shape[1]
            try:
                inverse = np.linalg.inv(gamma)
            except np.linalg.LinAlgError:
                inverse = np.linalg.pinv(gamma)
            weights.append(inverse * block.n / self.n)
        residual_all = np.concatenate([piece[0] for piece in pieces])
        w = np.zeros((rows, rows))
        start = 0
        for block_w in weights:
            w[start:start + len(block_w), start:start + len(block_w)] = block_w
            start += len(block_w)
        d = delta_all @ self._jac
        if self._nonlinear_eq:  # as SEMFit's: the null space of the non-linear equalities
            d = d @ self._null_space(len(self._nonlinear_eq))
        wr = w @ residual_all
        q1 = residual_all @ wr
        q2 = (d.T @ wr) @ np.linalg.pinv(d.T @ w @ d) @ (d.T @ wr)
        return self.n * (q1 - q2)

    def fit_measures(self):
        """
        lavaan::fitMeasures(fit) of a multi-group fit, in lavaan's order and names: chisq, df, the
        baseline and the log-likelihoods of the whole model (sums over the groups), the RMSEA and
        its interval times sqrt(G) (its p values with ncp N df h0^2 / G), the SRMR family and the
        classic GFI (gfi_lisrel) as the n_g / N weighted mean of the groups', the GFI from Browne's
        statistic with N and the first group's p.
        """
        if not self.converged:
            raise RuntimeError("fit measures not available if model did not converge")
        n, p, groups, npar = self.n, self.p, len(self.blocks), self.npar
        x = self._fixed_x()
        nx = len(x)
        moments = groups * (p * (p + 1) / 2 + p - nx * (nx + 1) / 2 - nx)
        df = moments - npar - self._df_missing_credit  # as SEMFit.fit_measures
        bx = [self._index["ov"][v] for v in self.ov_x]
        y = [i for i in range(p) if i not in bx]
        free_x = 0 if self.fixed_x else len(bx) * (len(bx) + 1) / 2 + len(bx)
        statistics = self._group_statistics()
        chisq = 2 * n * self.fmin
        baseline_chisq = float(statistics["baseline_chisq"].sum())
        baseline_df = moments - groups * (2 * len(y) + free_x)
        out = {"npar": npar, "fmin": self.fmin, "chisq": chisq, "df": df,
               "pvalue": 1 - stats.chi2.cdf(chisq, df) if df > 0 else np.nan,
               "baseline.chisq": baseline_chisq, "baseline.df": baseline_df,
               "baseline.pvalue": 1 - stats.chi2.cdf(baseline_chisq, baseline_df)}
        d, db = max(chisq - df, 0), max(baseline_chisq - baseline_df, 0)
        out["cfi"] = 1 - d / max(db, d) if max(db, d) > 0 else 1.0
        baseline_ratio = baseline_chisq / baseline_df
        tli = (baseline_ratio - chisq / df) / (baseline_ratio - 1) if df > 0 else 1.0
        out["tli"] = out["nnfi"] = tli
        out["rfi"] = _rfi(chisq, df, baseline_chisq, baseline_df)
        out["nfi"] = _nfi(chisq, df, baseline_chisq, baseline_df)
        out["pnfi"] = (df / baseline_df) * ((baseline_chisq - chisq) / baseline_chisq) \
            if baseline_df > 0 and baseline_chisq > 0 else np.nan
        out["ifi"] = (baseline_chisq - chisq) / (baseline_chisq - df)
        out["rni"] = 1 - (chisq - df) / (baseline_chisq - baseline_df)
        out["logl"] = logl = float(statistics["logl"].sum())
        out["unrestricted.logl"] = float(statistics["unrestricted_logl"].sum())
        npar_logl = npar + self._df_missing_credit  # as SEMFit.fit_measures
        out["aic"] = -2 * logl + 2 * npar_logl
        out["bic"] = -2 * logl + npar_logl * np.log(n)
        out["ntotal"] = n
        out["bic2"] = -2 * logl + npar_logl * np.log((n + 2) / 24)
        root_g = np.sqrt(groups)  # lav_fit_rmsea and its interval: times sqrt(G)
        out["rmsea"] = np.sqrt(max(chisq / n / df - 1 / n, 0)) * root_g if df > 0 else 0.0
        lambda_lower, lambda_upper = _ncp_interval(chisq, df, n)
        out["rmsea.ci.lower"] = np.sqrt(lambda_lower / (n * df)) * root_g \
            if lambda_lower > 0 else 0.0
        out["rmsea.ci.upper"] = np.sqrt(lambda_upper / (n * df)) * root_g \
            if lambda_upper > 0 else 0.0
        out["rmsea.ci.level"] = 0.90
        out["rmsea.pvalue"] = (1 - stats.ncx2.cdf(chisq, df, n * df * 0.05 ** 2 / groups) if df > 0
                               else np.nan)
        out["rmsea.close.h0"] = 0.05
        out["rmsea.notclose.pvalue"] = stats.ncx2.cdf(chisq, df, n * df * 0.08 ** 2 / groups) \
            if df > 0 else np.nan
        out["rmsea.notclose.h0"] = 0.08
        families = [_srmr_family(block.sample_cov, block.sigma, block.sample_mean,
                                 block.implied_mean()) for block in self.blocks]
        for name in ("rmr", "rmr_nomean", "srmr", "srmr_bentler", "srmr_bentler_nomean", "crmr",
                     "crmr_nomean", "srmr_mplus", "srmr_mplus_nomean"):
            source = "srmr_bentler" if name == "srmr" else name
            out[name] = float(sum(w * family[source] for w, family in zip(self._weights, families)))
        np_ = n * p
        x2_rls = self._browne_residual_statistic()
        denominator = np_ + 2 * x2_rls - 2 * df
        out["gfi"] = min(np_ / denominator, 1.0) if denominator > 0 else np.nan
        lambda_lower, lambda_upper = _ncp_interval(x2_rls, df, n)
        out["gfi.ci.lower"] = min(np_ / (np_ + 2 * lambda_upper), 1.0)
        out["gfi.ci.upper"] = min(np_ / (np_ + 2 * lambda_lower), 1.0)
        out["gfi.ci.level"] = 0.90
        if df == 0 and chisq < np.sqrt(np.finfo(float).eps):
            out["cn_05"], out["cn_01"] = np.nan, np.nan
        else:
            out["cn_05"] = stats.chi2.ppf(0.95, df) / (chisq / n) + 1
            out["cn_01"] = stats.chi2.ppf(0.99, df) / (chisq / n) + 1
        # lav_fit_gfi_lisrel: each group's 1 - d'Vd / s'Vs (ML weights, the fixed predictors'
        # moments zeroed), weighted by n_g / N; nel counts the moments of every group
        gfi_groups = []
        for block in self.blocks:
            inv = _inverse(block.sigma)

            def weighted(matrix, means, inv=inv):
                matrix, means = matrix.copy(), means.copy()
                matrix[np.ix_(x, x)] = 0.0
                means[x] = 0.0
                return 0.5 * np.trace(inv @ matrix @ inv @ matrix) + means @ inv @ means

            residual = weighted(block.sample_cov - block.sigma,
                                block.sample_mean - block.implied_mean())
            gfi_groups.append(1 - residual / weighted(block.sample_cov, block.sample_mean))
        gfi_lisrel = float(np.dot(self._weights, gfi_groups))
        out["gfi_lisrel"] = gfi_lisrel
        nel = groups * (p * (p + 1) / 2 + p)
        out["agfi_lisrel"] = 1 - (nel / df) * (1 - gfi_lisrel) if df > 0 else 1.0
        out["pgfi"] = (df / nel) * gfi_lisrel
        out["mfi"] = np.exp(-0.5 * (chisq - df) / n)
        out["ecvi"] = chisq / n + 2 * npar / n
        return out

    def modification_indices(self, delta=0.1, alpha=0.05, high_power=0.75, power=True,
                             free_remove=False, minimum_value=0):
        """
        lavaan::modificationIndices() of a multi-group fit: the score test of
        SEMFit.modification_indices on the stacked groups (each group's information and score
        weighted by n_g / N, under the model's equality constraints), with lavaan's block, group and
        level columns after rhs. The fixed rows of the table come first, then each group's
        candidates.
        """
        def key(op, lhs, rhs):
            return (op, *sorted((lhs, rhs))) if op == "~~" else (op, lhs, rhs)

        model_parts, fixed_parts, candidate_parts, information, score = [], [], [], [], []
        for weight, block in zip(self._weights, self.blocks):
            existing = {key(p.op, p.lhs, p.rhs) for p in block.table}
            model = [(p.op, p.lhs, p.rhs) for p in block.free]
            fixed = [(p.op, p.lhs, p.rhs) for p in block.table if not p.free]
            candidates = [r for r in block._candidates() if key(*r) not in existing]
            rows = model + fixed + candidates
            information.append(weight * block._expected_information(rows))
            score.append(weight * block._score(rows))
            model_parts.append(model)
            fixed_parts.append(fixed)
            candidate_parts.append(candidates)
        # the global order: every group's model rows, then every group's fixed rows, then every
        # group's candidates
        order = []  # (group, position in its block's rows)
        for g, model in enumerate(model_parts):
            order += [(g, k) for k in range(len(model))]
        q = len(order)
        for g, (model, fixed) in enumerate(zip(model_parts, fixed_parts)):
            order += [(g, len(model) + k) for k in range(len(fixed))]
        for g, candidates in enumerate(candidate_parts):
            first = len(model_parts[g]) + len(fixed_parts[g])
            order += [(g, first + k) for k in range(len(candidates))]
        total = len(order)
        full = np.zeros((total, total))
        groups_of = np.array([g for g, _ in order])
        for g in range(len(self.blocks)):
            index = np.flatnonzero(groups_of == g)
            positions = [order[i][1] for i in index]
            full[np.ix_(index, index)] = information[g][np.ix_(positions, positions)]
        i22, i12, i11 = full[:q, :q], full[q:, :q], full[q:, q:]
        i22_inv = self._group_inverse(i22)
        v_diag = np.diag(i11) - np.einsum("ij,jk,ik->i", i12, i22_inv, i12)
        v_diag = np.where(v_diag < np.finfo(float).eps ** (1 / 3), np.nan, v_diag)
        scores = np.array([score[g][k] for g, k in order])
        n = self.n
        mi = np.concatenate([n * scores[:q] ** 2 / np.diag(i22), n * scores[q:] ** 2 / v_diag])
        d = -n * scores
        d = np.where(np.abs(d) < 1e-15, 1.0, d)
        epc = mi / d
        values = {key(p.op, p.lhs, p.rhs) + (p.group,): p.value for p in self.table if not p.exo}
        parts = [m + f + c for m, f, c in zip(model_parts, fixed_parts, candidate_parts)]
        rows = []
        for i, ((g, k), m, e) in enumerate(zip(order, mi, epc)):
            op, lhs, rhs = parts[g][k]
            size, small = e, False
            if op == "~~" and lhs == rhs:
                size = values.get(key(op, lhs, rhs) + (g + 1,), e)
                if abs(size) < np.sqrt(np.finfo(float).eps):
                    size, small = np.nan, True
            sepc_lv, sepc_all, sepc_nox = self.blocks[g]._standardized(
                Parameter(lhs, op, rhs, True, abs(size), False))
            if small:
                sepc_lv = sepc_all = sepc_nox = 0.0
            rows.append({"lhs": lhs, "op": op, "rhs": rhs, "block": g + 1, "group": g + 1,
                         "level": 1, "mi": m, "epc": e, "sepc.lv": np.sign(e) * sepc_lv,
                         "sepc.all": np.sign(e) * sepc_all, "sepc.nox": np.sign(e) * sepc_nox,
                         "_model": i < q})
        table = pd.DataFrame(rows)
        # lavaan's row names: positions in its table (the hidden == rows included), then in its
        # candidates
        lavaan_order = [key(p.op, p.lhs, p.rhs) + (p.group,) for p in self.table]
        lavaan_order += [None] * self._system_eq
        lavaan_order += [key(*r) + (g + 1,) for g, candidates in enumerate(candidate_parts)
                         for r in candidates]
        position = {k: i + 1 for i, k in enumerate(lavaan_order)}
        table.index = [position.get(key(op, lhs, rhs) + (g,)) for op, lhs, rhs, g in
                       zip(table["op"], table["lhs"], table["rhs"], table["group"])]
        if free_remove:
            table = table[~table["_model"]]
        table = table.drop(columns="_model")
        if not power:
            table = table.iloc[np.argsort(-table["mi"].to_numpy(), kind="stable")]
            if minimum_value > 0:
                table = table[table["mi"] > minimum_value]
            return table[table["mi"].notna()]
        table = table.drop(columns=["sepc.lv", "sepc.nox"])
        table["delta"] = delta
        table["ncp"] = (table["mi"] / (table["epc"] * table["epc"])) * delta ** 2
        table["power"] = 1 - stats.ncx2.cdf(stats.chi2.ppf(1 - alpha, 1), 1, table["ncp"])
        significant = table["mi"] > stats.chi2.ppf(1 - alpha, 1)
        high = table["power"] > high_power
        epc_high = table["epc"].abs() > delta
        decision = np.full(len(table), "", dtype=object)
        decision[~significant & ~high] = "(i)"
        decision[significant & ~high] = "**(m)**"
        decision[~significant & high] = "(nm)"
        decision[significant & high & ~epc_high] = "epc:nm"
        decision[significant & high & epc_high] = "*epc:m*"
        table["decision"] = decision
        table = table.iloc[np.argsort(-table["mi"].to_numpy(), kind="stable")]
        if minimum_value > 0:
            table = table[table["mi"] > minimum_value]
        return table[table["mi"].notna()]


def _lav_test_lrt(*fits, model_names=None):
    """
    lavaan::lavTestLRT(fit1, fit2, ...) of nested ML fits (rwf has no wrapper; for the tests): the
    fits sorted by df, their Df, AIC, BIC and Chisq, and for each fit after the first the difference
    to the one before it (Chisq diff, Df diff, Pr(>Chisq)) with lavaan's RMSEA of the difference,
    sqrt(max(Chisq diff - Df diff, 0) / (Df diff N)) sqrt(G).

    Examples:
    >>> import pandas as pd
    >>> rng = np.random.default_rng(1)
    >>> f = rng.normal(size=(200, 1))
    >>> df = pd.DataFrame(f @ np.ones((1, 4)) + rng.normal(size=(200, 4)),
    ...                   columns=["a", "b", "c", "d"])
    >>> df["g"] = np.repeat(["one", "two"], 100)
    >>> free = sem("F =~ a + b + c + d", df, group="g")
    >>> equal = sem("F =~ a + b + c + d", df, group="g", group_equal="loadings")
    >>> _lav_test_lrt(free, equal, model_names=["configural", "metric"])["Df diff"].tolist()
    [nan, 3.0]
    """
    names = list(model_names) if model_names is not None \
        else [f"fit{k + 1}" for k in range(len(fits))]
    measures = [fit.fit_measures() for fit in fits]
    order = np.argsort([m["df"] for m in measures], kind="stable")
    rows = []
    for position, k in enumerate(order):
        m = measures[k]
        row = {"Df": m["df"], "AIC": m["aic"], "BIC": m["bic"], "Chisq": m["chisq"],
               "Chisq diff": np.nan, "RMSEA": np.nan, "Df diff": np.nan, "Pr(>Chisq)": np.nan}
        if position > 0:
            before = measures[order[position - 1]]
            difference, df_difference = m["chisq"] - before["chisq"], m["df"] - before["df"]
            groups = len(getattr(fits[k], "blocks", [None]))
            row["Chisq diff"], row["Df diff"] = difference, df_difference
            excess = max(difference - df_difference, 0)
            row["RMSEA"] = np.sqrt(excess / (df_difference * m["ntotal"])) * np.sqrt(groups)
            row["Pr(>Chisq)"] = stats.chi2.sf(difference, df_difference)
        rows.append(row)
    return pd.DataFrame(rows, index=[names[k] for k in order])


def sem(model, data, std_lv=False, missing="listwise", meanstructure=False, fixed_x=True, ordered=None,
        estimator=None, parameterization="delta", group=None, group_equal=None, group_partial=None):
    """
    Fit a structural equation model given in lavaan syntax, like lavaan::sem
    (and lavaan::cfa, which has the same defaults for these models).

    Parameters:
    model (str): lavaan model syntax.
    data (pandas.DataFrame): Observed variables.
    std_lv (bool, optional): Fix the latent variances to 1 instead of the
        first loadings. R's std.lv. Defaults to False.
    missing (str, optional): "listwise" (default) drops rows with a missing
        value; "ml" uses every available value (full information maximum
        likelihood, with intercepts and standard errors from the observed
        information, as lavaan's missing = "ml"). Rows without any value are
        dropped.
    meanstructure (bool, optional): Estimate intercepts (and the latent
        means the syntax frees with F ~ 1); implied by missing="ml" and by
        intercepts in the syntax (y ~ 1), as lavaan. Defaults to False.
    fixed_x (bool, optional): R's fixed.x. True (default) fixes the
        variances, covariances (and means) of observed predictors at their
        sample values, as lavaan; with missing="ml" cases without a
        predictor are then dropped. False estimates them.
    ordered (bool, str or list of str, optional): True (all the variables of the model) or the names of the
        ordered (categorical) indicators, R's ordered. It gives lavaan's categorical CFA, fitted with the
        ordinal engine (pwf._ordinal.OrdinalSEM). Names that are no indicator are ignored and names missing
        from the data give a warning, as lavaan's; [] and "" mean no ordered variable. Every indicator must be
        ordered; regressions among latent variables are ported for it, regressions on observed
        variables and higher-order factors are not. Without ordered, indicator columns that are
        ordered pandas Categoricals are fitted as ordered, as lavaan does with ordered factors (the
        order of the categories is the order of the levels; an unordered Categorical is a ValueError,
        a mix of ordered and numeric indicators raises NotImplementedError). Defaults to None
        (continuous data).
    estimator (str, optional): None, "default" or "ML" (continuous data). With ordered: "WLSMV"
        (default), "ULSMV", "DWLS", "ULS", "WLSM" or "ULSM", case ignored. WLSMV, DWLS and WLSM
        give the diagonally weighted least squares estimates, ULSMV, ULS and ULSM the unweighted
        ones, all with lavaan's robust standard errors; they differ in the test: scaled and shifted
        (WLSMV, ULSMV), mean adjusted (satorra.bentler: WLSM, ULSM) or the unscaled statistic only
        (DWLS, ULS, whose fit measures have no scaled or robust ones), as lavaan. A name lavaan
        does not know is a ValueError; WLS with ordered and every estimator but ML on continuous
        data are valid in lavaan but not ported (NotImplementedError); ML, MLR, GLS and the like
        with ordered, and WLSMV, WLSM or DWLS without ordered, raise ValueError as lavaan stops.
    parameterization (str, optional): "delta" (default) or "theta", case ignored; only used with ordered, as
        in lavaan (lavaan ignores it on continuous data).
    group (str, optional): The column of data that holds the groups, R's group: a multi-group fit,
        as lavaan's. The groups are in the order they first appear in the data (their labels are the
        values as text) and rows without a group are dropped. Every group has a mean structure, as
        in lavaan. Constraints and definitions (==, <, >, :=) may name the labels of several
        groups (c(a1, a2)*x2; a1 == a2). Not ported with groups: ordered indicators and
        missing="ml": NotImplementedError. A column with one value gives, as lavaan, the
        single-group fit with a mean structure. Defaults to None (one group).
    group_equal (str or list of str, optional): R's group.equal: the parameters held equal across
        the groups, any of "loadings", "intercepts", "means", "residuals", "residual.covariances",
        "lv.variances", "lv.covariances" and "regressions" (lavaan's labels .pN. of the first
        group's rows), or "all" for all of them; "none" first means none, and "thresholds",
        "composite.loadings" and "composite.weights" change nothing here, as in lavaan for these
        models. Other values raise ValueError, as lavaan stops. As lavaan, equal intercepts free
        the latent means of the other groups (unless the means are equal too), and with std_lv
        equal loadings free their latent variances. Defaults to None.
    group_partial (str or list of str, optional): R's group.partial: parameters that stay free
        across the groups although group_equal names their kind, in lavaan syntax ("visual =~ x2",
        "x3 ~ 1"). Defaults to None.

    missing is lowercased: "default" is "listwise", "fiml" and "direct" are "ml". With ordered, "listwise" is the
    only missing: rows with a missing indicator are dropped, "ml" and its aliases raise ValueError (lavaan
    stops); "pairwise" and "available.cases" raise NotImplementedError (also on continuous data, as the
    two-stage options); meanstructure and fixed_x change nothing with ordered (as lavaan).

    Not ported with ordered: mixed ordered/continuous indicators, regressions on observed variables,
    higher-order factors, missing="pairwise" and estimator="WLS". Factor scores (predict) score
    indicators joined by residual covariances together, as lavaan: three or more with lavaan's GHK
    integration (its fixed lattice of 2000 points). A factor with one or two indicators gives
    lavaan's warnings (its standard errors cannot be computed).

    Returns:
    SEMFit: The fitted model; with ordered an OrdinalSEM (parameter_estimates(), fit_measures(),
    inspect(), rsquare(), predict()), which plot_cfa and plot_cfa_gg accept. With group a
    multi-group SEMFit: its parameter_estimates() and modification_indices() have lavaan's block and
    group columns, inspect(), rsquare() and predict() give a dict with one entry per group.

    Examples:
    >>> from pwf.datasets import load_dataset
    >>> df_ocean = load_dataset("ocean")
    >>> fit = sem("E =~ E1 + E2 + E3; N =~ N1 + N2 + N3", df_ocean)
    >>> fit.parameter_estimates()
    >>> # 0 is an unanswered item in df_ocean
    >>> sem("E =~ E1 + E2 + E3", df_ocean.replace(0, np.nan), missing="ml")
    >>> sem("E =~ E1 + E2 + E3; E ~ age + gender", df_ocean)
    >>> fit = sem("E =~ E1 + E2 + E3; N =~ N1 + N2 + N3", df_ocean, ordered=True,
    ...           parameterization="theta")
    >>> fit.fit_measures()
    >>> sem("E =~ E1 + E2 + E3 + E4; E1 ~~ E2; E2 ~~ E3", df_ocean, ordered=True).predict()
    >>> fit = sem("E =~ E1 + E2 + E3; N =~ N1 + N2 + N3", df_ocean, group="gender",
    ...           group_equal=["loadings", "intercepts"], group_partial="E =~ E2")
    >>> fit.parameter_estimates()
    """
    from ._ordinal import (categorical_fit, check_cfa_inputs, check_continuous_estimator, check_missing,
                           detect_ordered, normalize_ordered)
    check_cfa_inputs(model, data)
    if group is not None:
        return _group_fit("sem", model, data, group, group_equal, group_partial, std_lv, missing,
                          meanstructure, fixed_x, ordered, estimator,
                          inspect.currentframe().f_back)
    ordered = normalize_ordered(ordered)  # [] and "" mean no ordered variables
    detected = False
    if ordered is None:  # lavaan treats ordered factor columns as ordered without being told
        detected = bool(detect_ordered(_first_group_syntax(model), data))
        ordered = True if detected else None
    if ordered is not None and ordered is not False:
        fit = categorical_fit("sem", model, data, ordered, std_lv=std_lv, estimator=estimator,
                              parameterization=parameterization, missing=missing, frame=inspect.currentframe().f_back,
                              detected=detected)
        if fit is not None:
            return fit
        ordered = None  # none of the names is an indicator: lavaan fits the continuous model
    check_continuous_estimator(estimator, ordered)  # parameterization only acts with ordered, as in lavaan
    missing = check_missing(missing, categorical=False)
    check_cfa_inputs(_first_group_syntax(model), data, indicators_must_vary=True)
    fit = SEMFit(model, data, std_lv=std_lv, missing=missing, meanstructure=meanstructure, fixed_x=fixed_x)
    fit.r_call = _lavaan_call("sem", inspect.currentframe().f_back, model, data, std_lv, missing, meanstructure,
                              fixed_x, estimator=estimator)
    return fit


def cfa(model, data, std_lv=False, missing="listwise", meanstructure=False, fixed_x=True, ordered=None,
        estimator=None, parameterization="delta", group=None, group_equal=None, group_partial=None):
    """
    lavaan::cfa: the same fit as sem() (the defaults are the same for these
    models); only the call text rwf reports says cfa.

    Parameters:
    model, data, std_lv, missing, meanstructure, fixed_x: see sem().
    ordered (bool, str or list of str, optional): True (all the variables of the model) or the names of the
        ordered (categorical) indicators, R's ordered. It gives lavaan's categorical CFA, fitted with the
        ordinal engine (pwf._ordinal.OrdinalSEM). Names that are no indicator are ignored and names missing
        from the data give a warning, as lavaan's; [] and "" mean no ordered variable. Every indicator must be
        ordered; regressions among latent variables are ported for it, regressions on observed
        variables and higher-order factors are not. Without ordered, indicator columns that are
        ordered pandas Categoricals are fitted as ordered, as lavaan does with ordered factors (the
        order of the categories is the order of the levels; an unordered Categorical is a ValueError,
        a mix of ordered and numeric indicators raises NotImplementedError). Defaults to None
        (continuous data).
    estimator (str, optional): None, "default" or "ML" (continuous data). With ordered: "WLSMV"
        (default), "ULSMV", "DWLS", "ULS", "WLSM" or "ULSM", case ignored. WLSMV, DWLS and WLSM
        give the diagonally weighted least squares estimates, ULSMV, ULS and ULSM the unweighted
        ones, all with lavaan's robust standard errors; they differ in the test: scaled and shifted
        (WLSMV, ULSMV), mean adjusted (satorra.bentler: WLSM, ULSM) or the unscaled statistic only
        (DWLS, ULS, whose fit measures have no scaled or robust ones), as lavaan. A name lavaan
        does not know is a ValueError; WLS with ordered and every estimator but ML on continuous
        data are valid in lavaan but not ported (NotImplementedError); ML, MLR, GLS and the like
        with ordered, and WLSMV, WLSM or DWLS without ordered, raise ValueError as lavaan stops.
    parameterization (str, optional): "delta" (default) or "theta", case ignored; only used with ordered, as
        in lavaan (lavaan ignores it on continuous data).
    group, group_equal, group_partial: a multi-group fit; see sem().

    Returns:
    SEMFit, or with ordered an OrdinalSEM (lavaan's categorical CFA); see sem() for what ordered
    allows and what is not ported.

    Examples:
    >>> from pwf.datasets import load_dataset
    >>> df_ocean = load_dataset("ocean")
    >>> fit = cfa("E =~ E1 + E2 + E3 + E4 + E5", df_ocean)
    >>> fit = cfa("E =~ E1 + E2 + E3 + E4 + E5", df_ocean, ordered=True)
    >>> fit.parameter_estimates()
    >>> cfa("E =~ E1 + E2 + E3 + E4 + E5", df_ocean, ordered=True, estimator="ULSMV",
    ...     parameterization="theta")
    >>> cfa("E =~ E1 + E2 + E3 + E4 + E5", df_ocean, ordered=True, estimator="DWLS").fit_measures()
    >>> metric = cfa("E =~ E1 + E2 + E3 + E4 + E5", df_ocean, group="gender",
    ...              group_equal="loadings")
    >>> metric.fit_measures()
    """
    from ._ordinal import (categorical_fit, check_cfa_inputs, check_continuous_estimator, check_missing,
                           detect_ordered, normalize_ordered)
    check_cfa_inputs(model, data)
    if group is not None:
        return _group_fit("cfa", model, data, group, group_equal, group_partial, std_lv, missing,
                          meanstructure, fixed_x, ordered, estimator,
                          inspect.currentframe().f_back)
    ordered = normalize_ordered(ordered)  # [] and "" mean no ordered variables
    detected = False
    if ordered is None:  # lavaan treats ordered factor columns as ordered without being told
        detected = bool(detect_ordered(_first_group_syntax(model), data))
        ordered = True if detected else None
    if ordered is not None and ordered is not False:
        fit = categorical_fit("cfa", model, data, ordered, std_lv=std_lv, estimator=estimator,
                              parameterization=parameterization, missing=missing, frame=inspect.currentframe().f_back,
                              detected=detected)
        if fit is not None:
            return fit
        ordered = None  # none of the names is an indicator: lavaan fits the continuous model
    check_continuous_estimator(estimator, ordered)  # parameterization only acts with ordered, as in lavaan
    missing = check_missing(missing, categorical=False)
    check_cfa_inputs(_first_group_syntax(model), data, indicators_must_vary=True)
    fit = SEMFit(model, data, std_lv=std_lv, missing=missing, meanstructure=meanstructure, fixed_x=fixed_x)
    fit.r_call = _lavaan_call("cfa", inspect.currentframe().f_back, model, data, std_lv, missing, meanstructure,
                              fixed_x, estimator=estimator)
    return fit


def _group_fit(kind, model, data, group, group_equal, group_partial, std_lv, missing, meanstructure,
               fixed_x, ordered, estimator, frame):
    """
    cfa() and sem() with group: lavaan's multi-group fit of continuous data (_GroupFit), with
    lavaan's call. Ordered indicators (given or ordered pandas Categoricals) raise
    NotImplementedError. A group column with one value gives, as lavaan, the single-group fit
    with a mean structure of the rows that have a group (a SEMFit, with flat inspect(),
    rsquare() and predict() and no block and group columns).
    """
    from ._ordinal import (check_cfa_inputs, check_continuous_estimator, check_missing,
                           detect_ordered, normalize_ordered)
    ordered = normalize_ordered(ordered)
    if (ordered is not None and ordered is not False) or detect_ordered(_first_group_syntax(model), data):
        raise NotImplementedError("ordered indicators with groups are not ported")
    check_continuous_estimator(estimator, None)
    missing = check_missing(missing, categorical=False)
    check_cfa_inputs(_first_group_syntax(model), data, indicators_must_vary=True)
    _group_equal_keywords(group_equal)  # lavaan checks the options before the data
    if group in data.columns and data[group].dropna().nunique() == 1:
        fit = SEMFit(model, data[data[group].notna()], std_lv=std_lv, missing=missing,
                     meanstructure=True, fixed_x=fixed_x)
    else:
        fit = _GroupFit(model, data, group, group_equal=group_equal, group_partial=group_partial,
                        std_lv=std_lv, missing=missing, meanstructure=meanstructure,
                        fixed_x=fixed_x)
    fit.r_call = _lavaan_call(kind, frame, model, data, std_lv, missing, meanstructure, fixed_x,
                              estimator=estimator, group=group, group_equal=group_equal,
                              group_partial=group_partial)
    return fit


def _lavaan_call(kind, frame, model, data, std_lv, missing, meanstructure, fixed_x=True,
                 estimator=None, group=None, group_equal=None, group_partial=None):
    """
    Lines of lavaan's fit@call as rwf's report_cfa writes them (deparse, spaces removed): the
    arguments given, then the ones lavaan::sem/cfa add; model and data by the names they have in the
    caller. group follows data (a formal argument of lavaan::cfa); the other arguments are R's ...
    in the order group.equal, group.partial, std.lv, estimator (as given), missing, meanstructure
    and fixed.x.
    """
    def name_of(value, default):
        caller = frame
        while caller is not None:
            found = [k for k, v in {**caller.f_globals, **caller.f_locals}.items()
                     if v is value and not k.startswith("_")]
            if found:
                return found[0]
            caller = caller.f_back
        return default

    def character(values):  # R's deparse of a character vector
        if len(values) == 1:
            return f'"{values[0]}"'
        return "c(" + ", ".join(f'"{v}"' for v in values) + ")"

    arguments = [("model", name_of(model, "model")), ("data", name_of(data, "data"))]
    arguments += [("group", f'"{group}"')] if group is not None else []
    if _as_list(group_equal):
        arguments += [("group.equal", character(_as_list(group_equal)))]
    if _as_list(group_partial):
        arguments += [("group.partial", character(_as_list(group_partial)))]
    arguments += [("std.lv", "TRUE")] if std_lv else []
    arguments += [("estimator", f'"{estimator}"')] if estimator is not None else []
    arguments += [("missing", '"ml"')] if missing == "ml" else []
    arguments += [("meanstructure", "TRUE")] if meanstructure else []
    arguments += [("fixed.x", "FALSE")] if not fixed_x else []
    arguments += [("model.type", f'"{kind}"'), ("cmd", f'"{kind}"')]
    arguments += [(name, "TRUE") for name in ["int.ov.free"]] + [("int.lv.free", "FALSE")]
    arguments += [(name, "TRUE") for name in ["auto.fix.first", "auto.fix.single", "auto.var", "auto.cov.lv.x",
                                              "auto.cov.y", "auto.cov.rv", "auto.th", "auto.delta", "auto.efa"]]
    return [line.replace(" ", "") for line in r_deparse_call("lavaan::lavaan", arguments)]


def _simulate_thresholds(model):
    """
    Splits the threshold lines ("x1 | -0.5*t1 + 0.5*t2") off lavaan syntax, as lavaan::simulateData
    reads them: the rest of the syntax and, for each ordered variable, its thresholds sorted (a
    threshold without a value is 0, lavaan's default for every unspecified parameter). Equal
    thresholds of a variable stop with R's cut() error ("'breaks' are not unique").

    Parameters:
    model (str): lavaan syntax.

    Returns:
    tuple: The syntax without threshold lines (str) and a dict {variable: sorted thresholds}.

    Examples:
    >>> _simulate_thresholds("F =~ 1*x1 + 0.8*x2; x1 | 0.5*t2 + -0.5*t1")
    ('F =~ 1*x1 + 0.8*x2', {'x1': [-0.5, 0.5]})
    """
    kept, thresholds = [], {}
    for line in _lavaan_statements(model):
        if "|" not in line:
            kept.append(line)
            continue
        name, terms = (part.strip() for part in line.split("|", 1))
        if not re.fullmatch(_NAME, name):
            raise ValueError(f"invalid variable name {name!r}")
        values = []
        for term in terms.split("+"):
            threshold, fixed, _, start = _parse_term(term.strip())[:4]
            if not re.fullmatch(r"t[0-9]+", threshold):
                raise ValueError(f"cannot read the threshold {term.strip()!r}")
            value = fixed if start is None else start  # lavaan's ustart: a start value first
            values.append(0.0 if value is None else value)
        thresholds[name] = sorted(thresholds.get(name, []) + values)
        if len(set(thresholds[name])) < len(thresholds[name]):  # R's cut() stops
            raise ValueError("'breaks' are not unique")
    return "; ".join(kept), thresholds


def _simulate_population(model, ov_var=None, ordered=(), standardized=False, residuals=None,
                         found=None, group_variances=None):
    """
    The population moments lavaan::simulateData draws from, for lavaan syntax with values: names of the
    observed variables (lavaan's order: indicators, outcomes, predictors, then variables only in covariances or
    intercepts, those in covariances as lav_pt_covariance_reorder writes the statements, the
    variable that comes first on the left), their covariance matrix and their mean vector.

    Unspecified parameters take the defaults of lav_data_simulate_sl: loadings and variances 1,
    regressions 0 (with lavaan's warning), covariances and intercepts 0. Observed variables in
    regressions, and those sharing a covariance with a latent variable or with such a variable, are
    dummy latent variables (lambda 1, no residual of their own, their (residual) variance in Psi),
    as in lavaan's LISREL representation, so Sigma = Lambda (I - B)^-1 Psi (I - B)^-T Lambda' +
    Theta and mu = nu + Lambda (I - B)^-1 alpha. An indicator may be regressed or covary with other
    variables then (a dummy whose factor loading is in B).

    ov_var (one variance per observed variable, in the order returned) rescales the values as
    lavaan's lav_unstandardize_ov(cov.std = TRUE) does, with s_j the square root of the variance of
    observed variable j: a loading on j times s_j, a regression of j times s_j and on j divided by
    s_j, the (residual) variance of j times s_j^2, the intercept of j times s_j, and a covariance
    of observed variables j and k times \\sqrt{|\\theta_{jj}| |\\theta_{kk}|}, the rescaled
    (residual) variances: the covariance is read as a correlation. A covariance of an observed
    and a latent variable stays as it is (lavaanify writes it latent ~~ observed, which
    lav_unstandardize_ov leaves alone).

    Ordered variables (those with thresholds) have lavaan's delta parameterization with delta 1:
    their residual variance is 1 minus the rest of their implied variance, so that it is 1, and
    their mean is 0, as lav_model_mu gives it (their thresholds take its place). lavaan's warnings
    about thresholds of exogenous predictors and about variances of ordered variables (ignored)
    come too.

    standardized is lavaan's standardized = TRUE: unspecified loadings are 0.7, and the residual
    variance of every observed variable but the predictors (indicators, outcomes and variables
    only in covariances or intercepts) is 1 minus the rest of its implied variance when all of
    them have variance 1 (lavaan fits the model with correlation = TRUE); a negative one becomes
    1. Predictors and latent variables keep their variances. lavaan warns about loadings or
    regressions of 1 or more and about residual variances in the syntax. With ov_var too, the
    standardized values are rescaled, as lavaan does.

    Parameters:
    model (str): lavaan syntax with values, without threshold lines.
    ov_var (array-like, optional): lavaan's ov.var. Defaults to None (no rescaling).
    ordered (iterable of str, optional): The ordered variables. Defaults to ().
    standardized (bool, optional): lavaan's standardized. Defaults to False.
    residuals (dict, optional): Residual variances {variable: value} of observed variables that
        replace the model's before ov_var rescales them (the standardized ones). Defaults to None.
    found (dict, optional): A dict that receives the residual variances standardized sets.
        Defaults to None.
    group_variances (dict, optional): A dict that receives, with standardized, the (residual)
        variances of lavaan's ov.nox (every observed variable but the predictors in no ~~ or ~1
        statement) and lv.nox (latent outcomes and indicators): the rows lavaan's standardized =
        TRUE sets in each group to their values in the first group (_simulate_groups). Defaults to
        None.

    Returns:
    tuple: The names of the observed variables, their covariance matrix and their means.

    Examples:
    >>> _simulate_population("F =~ 1*x1 + 0.5*x2", ov_var=[4, 1])[1]
    array([[8.  , 1.  ],
           [1.  , 1.25]])
    >>> _simulate_population("F =~ x1 + 0.5*x2", standardized=True)[1]
    array([[1.  , 0.35],
           [0.35, 1.  ]])
    """
    if standardized and ov_var is not None and residuals is None:
        # lavaan standardizes first; lav_unstandardize_ov then rescales the standardized values
        residuals = {}
        _simulate_population(model, ordered=ordered, standardized=True, found=residuals)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the warnings came already
            return _simulate_population(model, ov_var=ov_var, ordered=ordered, standardized=True,
                                        residuals=residuals)
    # lavaan's ustart, the value simulateData uses: a start value, also next to a fixed one, or the
    # fixed value
    statements = [dict(s, fixed=s["fixed"] if s["start"] is None else s["start"]) for s in _parse(model)[0]]
    latent = list(dict.fromkeys(s["lhs"] for s in statements if s["op"] == "=~"))
    indicators = [v for v in dict.fromkeys(s["rhs"] for s in statements if s["op"] == "=~") if v not in latent]
    regressions = [s for s in statements if s["op"] == "~"]
    ov_y = [v for v in dict.fromkeys(s["lhs"] for s in regressions) if v not in latent and v not in indicators]
    ov_x = [v for v in dict.fromkeys(s["rhs"] for s in regressions)
            if v not in latent and v not in indicators and v not in ov_y]
    covariances = [s for s in statements if s["op"] == "~~"]
    intercepts = [s["lhs"] for s in statements if s["op"] == "~1"]
    named = [s["lhs"] for s in covariances] + [s["rhs"] for s in covariances] + intercepts
    observed = list(dict.fromkeys(indicators + ov_y + ov_x + [v for v in named if v not in latent]))
    # lav_pt_covariance_reorder: a covariance whose left variable comes after its right one
    # (latent variables first, then the observed ones in this order) is swapped, and the variables
    # only in covariances take the order of the swapped statements
    rank = {v: i for i, v in enumerate(latent + observed)}
    pairs = [(s["lhs"], s["rhs"]) if rank[s["lhs"]] <= rank[s["rhs"]] else (s["rhs"], s["lhs"])
             for s in covariances]
    swapped = [pair[0] for pair in pairs] + [pair[1] for pair in pairs] + intercepts
    observed = list(dict.fromkeys(indicators + ov_y + ov_x
                                  + [v for v in swapped if v not in latent]))
    # lavaan's warnings about ordered variables: thresholds of exogenous predictors (lavaan's ov.x,
    # predictors in no ~~ or ~1 statement), then variances, which the delta parameterization ignores
    exogenous = [v for v in ov_x if v in ordered and v not in named]
    if exogenous:
        warnings.warn("thresholds are defined for exogenous variables: "
                      + ", ".join(f'"{v}"' for v in exogenous))
    ignored = list(dict.fromkeys(s["lhs"] for s in covariances
                                 if s["lhs"] == s["rhs"] and s["lhs"] in ordered))
    if ignored:
        warnings.warn('variances of ordered variables are ignored when parameterization = "Delta"; '
                      'please remove them from the model syntax or use parameterization = "Theta"; '
                      f"variables involved are: {' '.join(ignored)}")
    # the dummies: every observed variable that is no indicator, the indicators in regressions, and
    # then those covarying with a latent variable or a dummy (until none is added)
    dummy = {v for v in observed if v not in indicators}
    dummy |= {s[side] for s in regressions for side in ("lhs", "rhs") if s[side] in indicators}
    grown = True
    while grown:
        linked = {v for s in covariances if s["lhs"] != s["rhs"] and (
            s["lhs"] in dummy or s["rhs"] in dummy or s["lhs"] in latent or s["rhs"] in latent)
            for v in (s["lhs"], s["rhs"]) if v not in latent}
        grown = not linked <= dummy
        dummy |= linked
    dummies = [v for v in observed if v in dummy]
    eta = latent + dummies
    lv, ov = {v: i for i, v in enumerate(eta)}, {v: i for i, v in enumerate(observed)}
    m, p = len(eta), len(observed)
    lam, theta, psi, beta = np.zeros((p, m)), np.zeros((p, p)), np.zeros((m, m)), np.zeros((m, m))
    nu, alpha = np.zeros(p), np.zeros(m)
    if ov_var is None:
        sd = {}
    else:  # lav_unstandardize_ov: the square roots of ov.var, in the order of the observed
        # variables
        ov_var = np.atleast_1d(np.asarray(ov_var, dtype=float))
        if ov_var.size < p:  # lavaan goes on with NA values here (not ported)
            raise ValueError(f"ov_var needs one variance for each of the {p} observed variables "
                             f"({', '.join(observed)})")
        sd = dict(zip(observed, np.sqrt(ov_var[:p])))  # of a longer one the first p, as lavaan

    def variance(v, value):  # an observed variable's (residual) variance is rescaled by sd^2
        return value * sd[v] * sd[v] if v in sd else value

    for v in dummies:
        lam[ov[v], lv[v]] = 1.0
    for v in indicators:
        if v not in dummy:
            theta[ov[v], ov[v]] = variance(v, 1.0)
    for v in eta:  # every variance not given is 1
        psi[lv[v], lv[v]] = variance(v, 1.0)
    unspecified_regression = False
    covariances_of_observed = []
    for s in statements:
        lhs, op, rhs, fixed = s["lhs"], s["op"], s["rhs"], s["fixed"]
        if op == "=~":
            value = (0.7 if standardized else 1.0) if fixed is None else fixed
            value = value * sd[rhs] if rhs in sd else value
            if rhs in lv:  # a latent variable or a dummy on the right (a higher-order factor)
                beta[lv[rhs], lv[lhs]] = value
            else:
                lam[ov[rhs], lv[lhs]] = value
        elif op == "~":
            if fixed is None:
                unspecified_regression = True
            value = 0.0 if fixed is None else fixed
            value = value * sd[lhs] if lhs in sd else value
            beta[lv[lhs], lv[rhs]] = value / sd[rhs] if rhs in sd else value
        elif op == "~1":
            value = 0.0 if fixed is None else fixed
            value = value * sd[lhs] if lhs in sd else value
            if lhs in lv:
                alpha[lv[lhs]] = value
            else:
                nu[ov[lhs]] = value
        elif lhs == rhs:
            value = variance(lhs, 1.0 if fixed is None else fixed)
            if lhs in lv:
                psi[lv[lhs], lv[lhs]] = value
            else:
                theta[ov[lhs], ov[lhs]] = value
        elif fixed is not None:
            if lhs in sd and rhs in sd:
                # read as a correlation: rescaled after every variance is known
                covariances_of_observed.append((lhs, rhs, fixed))
            elif lhs in lv:  # both are latent variables or dummies (a covariance of an observed
                # and a latent variable is not rescaled: lavaanify puts the latent one on the left)
                psi[lv[lhs], lv[rhs]] = psi[lv[rhs], lv[lhs]] = fixed
            else:  # two indicators
                theta[ov[lhs], ov[rhs]] = theta[ov[rhs], ov[lhs]] = fixed
    for v, value in (residuals or {}).items():  # the standardized residual variances, rescaled
        if v in lv:
            psi[lv[v], lv[v]] = variance(v, value)
        else:
            theta[ov[v], ov[v]] = variance(v, value)
    for lhs, rhs, fixed in covariances_of_observed:
        residual = [psi[lv[v], lv[v]] if v in lv else theta[ov[v], ov[v]] for v in (lhs, rhs)]
        value = fixed * np.sqrt(abs(residual[0])) * np.sqrt(abs(residual[1]))
        if lhs in lv:
            psi[lv[lhs], lv[rhs]] = psi[lv[rhs], lv[lhs]] = value
        else:
            theta[ov[lhs], ov[rhs]] = theta[ov[rhs], ov[lhs]] = value
    if unspecified_regression:
        warnings.warn("some regression coefficients are unspecified and will be set to zero")
    if standardized:
        if any(s["op"] == "=~" and s["fixed"] is not None and s["fixed"] >= 1 for s in statements):
            warnings.warn("standardized=TRUE but factor loadings are >= 1.0")
        if any(s["op"] == "~" and s["fixed"] is not None and s["fixed"] >= 1 for s in statements):
            warnings.warn("standardized=TRUE but regression coefficients are >= 1.0")
        # lavaan's lv.x: latent variables that are neither outcomes nor indicators
        lv_x = set(latent) - {s["lhs"] for s in regressions} - {
            s["rhs"] for s in statements if s["op"] == "=~"}
        if any(s["op"] == "~~" and s["lhs"] == s["rhs"] and s["lhs"] not in lv_x
               for s in statements):
            warnings.warn("if residual variances are specified, please use standardized=FALSE")
    for v in ordered:
        if v not in ov:
            raise NotImplementedError(f"thresholds of {v!r}, which is in no other statement")
    c = np.linalg.inv(np.eye(m) - beta)
    lam_c = lam @ c
    # the residual variances that make the variances 1: of the ordered variables (the delta
    # parameterization, delta 1) or, standardized, of the indicators and outcomes (predictors keep
    # their variances); recomputed until those of the variables they depend on are final (the
    # model is recursive)
    if standardized and residuals is None:
        # every observed variable but the predictors: lavaan's fit with correlation = TRUE resets
        # the variances of variables only in covariances or intercepts too
        targets = [v for v in observed if v not in ov_x or v in ordered]
    else:
        targets = [v for v in observed if v in ordered]
    place = {v: (psi, lv[v]) if v in lv else (theta, ov[v]) for v in targets}
    for _ in range(len(targets) + 1):
        changed = False
        for v in targets:
            matrix, k = place[v]
            old = matrix[k, k]
            matrix[k, k] = 0.0
            row = lam_c[ov[v]]
            matrix[k, k] = 1.0 - (row @ psi @ row + theta[ov[v], ov[v]])
            changed = changed or matrix[k, k] != old
        if not changed:
            break
    if standardized and residuals is None:  # lavaan sets a negative (or not finite) one to 1
        for v in targets:
            matrix, k = place[v]
            # (the delta parameterization keeps the one of an ordered variable)
            if v not in ordered and (not np.isfinite(matrix[k, k]) or matrix[k, k] < 0):
                matrix[k, k] = 1.0
            if found is not None:
                found[v] = matrix[k, k]
        if group_variances is not None:
            ov_x_lavaan = {v for v in ov_x if v not in named}
            for v in [v for v in observed if v not in ov_x_lavaan] + [v for v in latent if v not in lv_x]:
                matrix, k = (psi, lv[v]) if v in lv else (theta, ov[v])
                group_variances[v] = matrix[k, k]
    sigma = lam @ c @ psi @ c.T @ lam.T + theta
    mu = nu + lam @ c @ alpha
    for v in ordered:  # lav_model_mu: the mean of an ordered variable is 0 (its thresholds)
        mu[ov[v]] = 0.0
    return observed, (sigma + sigma.T) / 2, mu


def _lav_mvrnorm(n, mu, sigma, rng, empirical=False):
    """
    lavaan's lav_mvrnorm (method "eigen") on R's generator: matrix(rnorm(n * p), n, p) %*% R + mu, the matrix
    filled by column, R the symmetric square root of sigma from its eigen decomposition.

    With empirical, lav_mvrnorm(empirical = TRUE): the draws are centered (colMeans, a long
    double sum as R's), rotated onto their right singular vectors (svd(x, nu = 0)$v, LAPACK's
    dgesdd as R's) and scaled to sum of squares n - 1 (R's scale(), a long double sum), so that
    their sample covariance (divisor n - 1) is exactly sigma.

    Parameters:
    n (int): Number of rows.
    mu (numpy.ndarray): Means.
    sigma (numpy.ndarray): Covariance matrix.
    rng: pwf's R generator (get_rng()).
    empirical (bool, optional): lavaan's empirical. Defaults to False.

    Returns:
    numpy.ndarray: n x p draws.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(1)
    >>> x = _lav_mvrnorm(20, np.zeros(2), np.array([[1.0, 0.5], [0.5, 1.0]]), pwf.get_rng(), True)
    >>> np.round(np.cov(x, rowvar=False), 12)
    array([[1. , 0.5],
           [0.5, 1. ]])
    """
    p = len(mu)
    values, vectors = np.linalg.eigh(sigma)
    if not np.all(values >= -1e-06 * abs(values[-1])):  # lavaan's tol = 1e-6
        warnings.warn("sigma is numerically not positive semidefinite.")
    root = vectors @ (vectors.T * np.sqrt(np.maximum(values, 0.0))[:, None])
    z = rng.rnorm(n * p).reshape((n, p), order="F")
    if empirical:
        z = _empirical_draws(z)
    return z @ root.T + mu


def _empirical_draws(z):
    """
    The empirical = TRUE step of lav_mvrnorm and MASS::mvrnorm: the draws centered (colMeans, a
    long double sum as R's), rotated onto their right singular vectors (svd(x, nu = 0)$v, LAPACK's
    dgesdd as R's) and scaled to sum of squares n - 1 (R's scale(), a long double sum).

    Parameters:
    z (numpy.ndarray): n x p normal draws.

    Returns:
    numpy.ndarray: The draws, with means 0 and the identity as sample covariance (divisor n - 1).

    Examples:
    >>> z = _empirical_draws(np.random.default_rng(1).normal(size=(10, 2)))
    >>> bool(np.allclose(np.cov(z, rowvar=False), np.eye(2)))
    True
    """
    n = len(z)
    z = z - _ld.to_double(_ld.seq_sum(_ld.array(z), axis=0) / n)
    z = z @ np.linalg.svd(z, full_matrices=False)[2].T  # R: dgesdd, jobz = "S"
    return z / np.sqrt(_ld.to_double(_ld.seq_sum(_ld.array(z * z), axis=0)) / max(1, n - 1))


def _mass_mvrnorm(n, mu, sigma, rng, empirical=False):
    """
    MASS::mvrnorm (lavaan's mass = TRUE) on R's generator: eigen(Sigma, symmetric = TRUE) (LAPACK's
    dsyevr, as R's), matrix(rnorm(p * n), n), and mu + V diag(sqrt(pmax(values, 0))) times the
    draws.
    The eigenvectors' signs are the LAPACK's, so the numbers equal R's only with the LAPACK R uses
    (see functions_generate_data._r_eigen_symmetric); the distribution is the same with any.

    Parameters:
    n (int): Number of rows.
    mu (numpy.ndarray): Means.
    sigma (numpy.ndarray): Covariance matrix.
    rng: pwf's R generator (get_rng()).
    empirical (bool, optional): MASS's empirical (see _empirical_draws). Defaults to False.

    Returns:
    numpy.ndarray: n x p draws.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(1)
    >>> _mass_mvrnorm(5, np.zeros(2), np.array([[1.0, 0.5], [0.5, 1.0]]), pwf.get_rng()).shape
    (5, 2)
    """
    try:
        from .functions_generate_data import _r_eigen_symmetric
    except ImportError:
        from functions_generate_data import _r_eigen_symmetric
    p = len(mu)
    values, vectors = _r_eigen_symmetric(np.asarray(sigma, dtype=float))
    if not np.all(values >= -1e-06 * abs(values[0])):  # MASS's tol = 1e-6
        raise ValueError("'Sigma' is not positive definite")
    z = rng.rnorm(n * p).reshape((n, p), order="F")
    if empirical:
        z = _empirical_draws(z)
    return z @ (vectors * np.sqrt(np.maximum(values, 0.0))).T + mu


def _fleishman(skewness, kurtosis):
    """
    Fleishman's (1978) coefficients a, b, c, d of y = a + b z + c z^2 + d z^3 (z standard normal)
    with mean 0, variance 1 and the given skewness and excess kurtosis, as lavaan's
    lav_data_valemaurelli1983 finds them: the least squares solution of
    \\deqn{b^2 + 6bd + 2c^2 + 15d^2 = 1,}
    \\deqn{2c(b^2 + 24bd + 105d^2 + 2) = \\gamma_1,}
    \\deqn{24[bd + c^2(1 + b^2 + 28bd) + d^2(12 + 48bd + 141c^2 + 225d^2)] = \\gamma_2,}
    from b = 1, c = d = 0, and a = -c. lavaan minimizes the sum of squares with nlminb, which stops
    within about 1e-9 of the root; pwf solves to the root (scipy's Levenberg-Marquardt, then
    Newton steps). Where no root exists both end in the same local minimum of the sum of squares,
    with lavaan's warning.

    Parameters:
    skewness (float): Skewness.
    kurtosis (float): Excess kurtosis.

    Returns:
    numpy.ndarray: a, b, c and d.

    Examples:
    >>> np.round(_fleishman(1, 2), 6)
    array([-0.147211,  0.904758,  0.147211,  0.023861])
    """
    def equations(x):
        b, c, d = x
        return np.array([
            b * b + 6 * b * d + 2 * c * c + 15 * d * d - 1,
            2 * c * (b * b + 24 * b * d + 105 * d * d + 2) - skewness,
            24 * (b * d + c * c * (1 + b * b + 28 * b * d)
                  + d * d * (12 + 48 * b * d + 141 * c * c + 225 * d * d)) - kurtosis])

    def jacobian(x):
        b, c, d = x
        return np.array([
            [2 * b + 6 * d, 4 * c, 6 * b + 30 * d],
            [2 * c * (2 * b + 24 * d), 2 * (b * b + 24 * b * d + 105 * d * d + 2),
             2 * c * (24 * b + 210 * d)],
            [24 * (d + c * c * (2 * b + 28 * d) + 48 * d ** 3),
             24 * (2 * c * (1 + b * b + 28 * b * d) + 282 * c * d * d),
             24 * (b + 28 * b * c * c + 2 * d * (12 + 48 * b * d + 141 * c * c + 225 * d * d)
                   + d * d * (48 * b + 450 * d))]])

    fit = optimize.least_squares(equations, np.array([1.0, 0.0, 0.0]), jac=jacobian, method="lm",
                                 xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=10000)
    x = fit.x
    if np.sum(equations(x) ** 2) < 1e-10:  # a root: Newton steps to the last bits
        for _ in range(5):
            step = np.linalg.solve(jacobian(x), equations(x))
            x = x - step
            if np.all(np.abs(step) <= 1e-16 * np.maximum(np.abs(x), 1.0)):
                break
    if np.sum(equations(x) ** 2) > 1e-05:
        warnings.warn("lav_data_valemaurelli1983 method did not converge, or it did not find the "
                      "roots")
    b, c, d = x
    return np.array([-c, b, c, d])


def _intermediate_correlation(first, second, r):
    """
    Vale and Maurelli's (1983) intermediate correlation rho of two standard normals whose Fleishman
    transforms (coefficients b, c, d of each) correlate r: the root of
    \\deqn{\\rho(b_1 b_2 + 3 b_1 d_2 + 3 d_1 b_2 + 9 d_1 d_2) + 2 \\rho^2 c_1 c_2
    + 6 \\rho^3 d_1 d_2 = r}
    near r (lavaan's nlminb from start r; pwf's Newton steps, or least squares where there is no
    root, with lavaan's warning).

    Parameters:
    first (array-like): b, c and d of the first variable.
    second (array-like): b, c and d of the second variable.
    r (float): The correlation of the transformed variables.

    Returns:
    float: The correlation of the normal variables.

    Examples:
    >>> round(float(_intermediate_correlation([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.5)), 12)
    0.5
    """
    b1, c1, d1 = first
    b2, c2, d2 = second
    linear = b1 * b2 + 3 * b1 * d2 + 3 * d1 * b2 + 9 * d1 * d2
    square, cube = 2 * c1 * c2, 6 * d1 * d2
    fit = optimize.least_squares(
        lambda x: [x[0] * linear + x[0] ** 2 * square + x[0] ** 3 * cube - r], np.array([r]),
        method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
    rho = fit.x[0]
    for _ in range(5):
        slope = linear + 2 * rho * square + 3 * rho * rho * cube
        if slope == 0:
            break
        rho -= (rho * linear + rho * rho * square + rho ** 3 * cube - r) / slope
    if (rho * linear + rho * rho * square + rho ** 3 * cube - r) ** 2 > 1e-05:
        warnings.warn("no convergence")
    return float(rho)


def _vale_maurelli(n, cor, skewness, kurtosis, rng, mass=False):
    """
    lavaan's lav_data_valemaurelli1983: n rows of nonnormal data with correlation matrix cor and the
    given skewness and excess kurtosis (one value, or one per variable; None for 0). Each
    variable is the Fleishman transform a + b z + c z^2 + d z^3 of a normal z, and the normals,
    drawn with lav_mvrnorm (MASS::mvrnorm with mass), have the intermediate correlations. With one
    variable it stops, as lavaan's does ("subscript out of bounds").

    Parameters:
    n (int): Number of rows.
    cor (numpy.ndarray): Correlation matrix.
    skewness (float, array-like or None): Skewness.
    kurtosis (float, array-like or None): Excess kurtosis.
    rng: pwf's R generator (get_rng()).
    mass (bool, optional): lavaan's mass: draw the normals with MASS::mvrnorm. Defaults to False.

    Returns:
    numpy.ndarray: n x p data.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(1)
    >>> _vale_maurelli(3, np.array([[1.0, 0.5], [0.5, 1.0]]), 1, 2, pwf.get_rng()).shape
    (3, 2)
    """
    nvar = cor.shape[0]
    moments = []
    for name, value in (("skewness", skewness), ("kurtosis", kurtosis)):
        value = np.zeros(nvar) if value is None else np.atleast_1d(np.asarray(value, dtype=float))
        if value.size not in (1, nvar):
            raise ValueError(f"{name} has wrong length")
        moments.append(np.broadcast_to(value, (nvar,)))
    table = np.array([_fleishman(moments[0][i], moments[1][i]) for i in range(nvar)])
    if nvar == 1:  # lavaan's for (j in 1:(nvar - 1L)) runs j = 1, 0 and reads cor_1[2, 1], after
        # it checked the lengths and found the Fleishman coefficients
        raise IndexError("subscript out of bounds (lavaan's Vale-Maurelli needs two variables)")
    icor = np.eye(nvar)
    for j in range(nvar - 1):
        for i in range(j + 1, nvar):
            if cor[i, j] != 0:
                icor[i, j] = icor[j, i] = _intermediate_correlation(table[i, 1:], table[j, 1:],
                                                                    cor[i, j])
    z = (_mass_mvrnorm if mass else _lav_mvrnorm)(n, np.zeros(nvar), icor, rng)
    return table[:, 0] + table[:, 1] * z + table[:, 2] * z * z + table[:, 3] * z * z * z


def _group_syntax(model, ngroups):
    """
    The lavaan syntax of each group, for cfa(), sem() and simulate_data. lavaan's parameter table has
    a row of each parameter for each group, and a modifier c(v1, ..., vG) gives group g the value
    or label vg, so the syntax of group g has vg in its place (R's c(0.8) is one value, every
    group's; a label in several groups makes them equal). In a vector with a label every element is
    a label ("0.5" in c(a, 0.5) too), so the parameter has no value; NA leaves it without a value
    too (free in a fit, the default in simulate_data). Any other number of values stops with
    lavaan's error.

    Parameters:
    model (str): lavaan syntax.
    ngroups (int or None): The number of groups (of the group column or of sample_nobs). None gives
        the syntax of the first group whatever the lengths, for the checks that read only names.

    Returns:
    list of str: The syntax of each group, without c(...) modifiers.

    Examples:
    >>> _group_syntax("F =~ x1 + c(0.8, 0.5)*x2 + start(c(1, 2))*x3; x1 | c(a, 0.5)*t1", 2)
    ['F =~ x1 + 0.8*x2 + start(1)*x3; x1 | a*t1', 'F =~ x1 + 0.5*x2 + start(2)*x3; x1 | t1']
    """
    vector = re.compile(r"(?<![\w.])c\(([^()]*)\)")
    number = re.compile(r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|NA")
    first_only = ngroups is None
    ngroups = 1 if first_only else ngroups
    syntaxes = [[] for _ in range(ngroups)]
    for line in _lavaan_statements(model):
        parts = re.fullmatch(r"(.+?)\s*(=~|~~|~|\|)\s*(.+)", line) if vector.search(line) else None
        if parts is None:
            for syntax in syntaxes:
                syntax.append(line)
            continue
        lhs, op, rhs = parts.groups()
        terms = [[] for _ in range(ngroups)]
        for term in (term.strip() for term in rhs.split("+")):
            *modifiers, name = (part.strip() for part in term.split("*"))
            element = f"{lhs} ~1" if op == "~" and name == "1" else f"{lhs} {op} {name}"
            kept = [[] for _ in range(ngroups)]
            for modifier in modifiers:
                found = vector.search(modifier)
                if found is None:
                    for group in kept:
                        group.append(modifier)
                    continue
                values = [value.strip() for value in found.group(1).split(",")]
                labels = not all(number.fullmatch(value) for value in values)
                if len(values) not in (1, ngroups) and not first_only:
                    shown = ", ".join(value if value == "NA" else f'"{value}"' for value in values) if labels else ""
                    raise ValueError(f"wrong number of arguments in modifier ({shown}) of element {element}")
                for g, group in enumerate(kept):
                    value = values[g if len(values) == ngroups and not first_only else 0]
                    if labels and not re.fullmatch(_NAME, value):
                        continue  # a label that is no name gives no value
                    group.append(modifier[:found.start()] + value + modifier[found.end():])
            for g in range(ngroups):
                terms[g].append("*".join(kept[g] + [name]))
        for g, syntax in enumerate(syntaxes):
            syntax.append(f"{lhs} {op} " + " + ".join(terms[g]))
    return ["; ".join(line for line in syntax if line) for syntax in syntaxes]


def _first_group_syntax(model):
    """The syntax of the first group (_group_syntax), for the checks that read only names."""
    return _group_syntax(model, None)[0] if isinstance(model, str) else model


def _without_constraints(syntax):
    """
    A group's syntax (one of _group_syntax's) without the constraints and definitions (==, <, >,
    <=, >=, :=), which lavaan keeps once for the whole model, after the rows of every group. The
    statements are lavaan's (_lavaan_statements: comments, ";", and lines that go on).

    Parameters:
    syntax (str): lavaan syntax, of one group or of the model.

    Returns:
    str: The parameter statements, separated by "; ".

    Examples:
    >>> _without_constraints("F =~ x1 + a1*x2 + x3; a1 == 0.5; d := 2*a1 -\\n 1; a1 > 0  # a; b")
    'F =~ x1 + a1*x2 + x3'
    """
    kept = _lavaan_statements(syntax)
    return "; ".join(line for line in kept if not re.search(r":=|==|<(?!~)|>", line))


def _plain_labels(model):
    """
    The labels a lavaan syntax writes alone (a*x2, also c(a)*x2), not in a vector of the groups'
    labels (c(a1, a2)*x2): lavaan's single labels, which label the parameter in every group (and
    lav_model_pt warns about them without group.equal) and the only ones a simple bound (a < 0.5)
    finds (lav_parse_final_operations looks the label up in the syntax's table, where a vector of
    labels is not), so a bound on a label of c(...) stays an inequality constraint.

    Parameters:
    model (str): lavaan syntax.

    Returns:
    set of str: The labels.

    Examples:
    >>> sorted(_plain_labels("F =~ x1 + a*x2 + c(b1, b2)*x3 + c(e)*x4 + start(1)*x5; a > .5"))
    ['a', 'e']
    """
    statements = _without_constraints(model)
    # a vector of one label is that label; the other vectors go
    statements = re.sub(r"(?<![\w.])c\(\s*([A-Za-z.][\w.]*)\s*\)", r"\1", statements)
    statements = re.sub(r"(?<![\w.])c\([^()]*\)", "", statements)
    found = re.findall(r"(?<![\w.])((?:[A-Za-z]|\.(?![0-9]))[\w.]*)\s*\*", statements)
    return {name for name in found if name != "NA"}


def _merge_in_order(lists):
    """The distinct items of several lists, each list's items in its own order (a warning once)."""
    merged = []
    for items in lists:
        position = 0
        for item in items:
            if item in merged:
                position = merged.index(item) + 1
            else:
                merged.insert(position, item)
                position += 1
    return merged


def _simulate_groups(model, ngroups, ov_var=None, standardized=False):
    """
    The population of each group of lavaan::simulateData, from the syntax of each group
    (_group_syntax): the names of the observed variables, their covariance matrix, their
    means and the thresholds of the ordered ones (see _simulate_population). lavaan checks the
    parameter table of all groups at once, so each of its warnings comes once (the one about
    variances of ordered variables names them for each group).

    With standardized and several groups, lavaan's lav_data_simulate_sl sets the (residual)
    variance of every observed variable but the predictors in no ~~ or ~1 statement (ov.nox), and of
    every latent outcome or indicator (lv.nox), in every group to its value in the first group: its
    assignment of the groups' values to one row takes the first, with R's warning "number of items
    to replace is not a multiple of replacement length" for each row (a lavaan bug; the delta
    parameterization still gives each ordered variable its own).

    Parameters:
    model (str): lavaan syntax with values, threshold lines too.
    ngroups (int): The number of groups.
    ov_var (array-like, optional): lavaan's ov.var, the same for every group. Defaults to None.
    standardized (bool, optional): lavaan's standardized. Defaults to False.

    Returns:
    list of tuple: For each group the observed variables, their covariance matrix, their means and
        the thresholds {variable: sorted thresholds}.

    Examples:
    >>> [float(population[1][1, 1]) for population in _simulate_groups("F =~ x1 + c(0.8, 0.5)*x2", 2)]
    [1.6400000000000001, 1.25]
    """
    syntaxes = _group_syntax(model, ngroups)
    if ngroups == 1:
        text, thresholds = _simulate_thresholds(syntaxes[0])
        return [(*_simulate_population(text, ov_var=ov_var, ordered=list(thresholds),
                                       standardized=standardized), thresholds)]
    shared, caught_lists, populations = None, [], []
    for syntax in syntaxes:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            text, thresholds = _simulate_thresholds(syntax)
            if standardized and shared is None:  # the first group's variances (its warnings come next)
                shared = {}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _simulate_population(text, ordered=list(thresholds), standardized=True,
                                         group_variances=shared)
            population = _simulate_population(text, ov_var=ov_var, ordered=list(thresholds),
                                              standardized=standardized, residuals=shared)
        caught_lists.append([(str(warning.message), warning.category) for warning in caught])
        populations.append((*population, thresholds))
    # lavaan names an ordered variable whose variance the syntax gives once for each group's row
    ignored, involved = "variances of ordered variables are ignored", "variables involved are: "
    names = [message.split(involved, 1)[1] for caught in caught_lists for message, _ in caught
             if message.startswith(ignored)]
    for message, category in _merge_in_order(caught_lists):
        if message.startswith(ignored):
            if not names:
                continue
            message, names = message.split(involved, 1)[0] + involved + " ".join(names), []
        warnings.warn(message, category, stacklevel=3)
    for _ in range(ngroups * len(shared or {})):
        warnings.warn("number of items to replace is not a multiple of replacement length", stacklevel=3)
    return populations


def _r_cov2cor(v):
    """R's cov2cor: sqrt(1/diag(V)) on both sides, the diagonal set to 1."""
    scale = np.sqrt(1 / np.diag(v))
    r = scale[:, None] * v * scale[None, :]
    np.fill_diagonal(r, 1.0)
    return r


def simulate_data(model, sample_nobs=500, orthogonal=False, seed=None, model_type="sem",
                  return_type="data.frame", ov_var=None, skewness=None, kurtosis=None,
                  empirical=False, standardized=False, ordered_center=True, mass=False):
    """
    Data from a model with fixed values: R's lavaan::simulateData(model, model.type,
    return.type, sample.nobs, orthogonal, seed, ov.var, skewness, kurtosis, empirical,
    ordered.center, mass) with lavaan's defaults. A start value is a value too, as lavaan's ustart
    (start(0.8)*x2 and 0.6*start(0.8)*x2 are 0.8). Every parameter the syntax gives no value is
    1 for a loading or a variance, 0 for a regression (lavaan warns) and 0 for a covariance or an intercept,
    so F =~ x1 + x2 + x3 has loadings 1 and latent variables are uncorrelated unless covariances are
    written. Observed variables, indicators too, may be regressed on each other and on latent
    variables, and may covary with any variable. The columns are
    lavaan's: indicators, outcomes, predictors. The draws are R's (lav_mvrnorm on rnorm), from pwf's session
    generator: after pwf.set_seed(s) the data equal those of set.seed(s); simulateData(...) in R. With seed
    given the generator is seeded first, as lavaan does with set.seed(seed), so the data equal
    simulateData(..., seed = seed) and the generator is left in R's state.

    Threshold lines ("x1 | -0.5*t1 + 0.5*t2") make a variable ordered, as in lavaan: its
    residual variance makes its variance 1 (the delta parameterization), its mean is 0, and its
    normal draws, centered on their mean (ordered_center), are cut at the sorted thresholds into
    1, 2, ..., K + 1.
    skewness and kurtosis draw nonnormal data with the method of Vale and Maurelli (1983), as
    lavaan's lav_data_valemaurelli1983 (see _fleishman: lavaan's nlminb stops within about 1e-9 of
    the Fleishman coefficients, so these data agree with R's to about 1e-8, not to the last bit).
    standardized and ov_var change the population moments (see _simulate_population).

    Several groups (a list sample_nobs) have the same moments unless a modifier c(v1, v2, ...)
    gives each group its own value, of any parameter, threshold or start value
    ("F =~ x1 + c(0.8, 0.5)*x2"; see _group_syntax and, for standardized, the lavaan bug
    in _simulate_groups).

    With mass the draws are MASS::mvrnorm's (_mass_mvrnorm): they equal R's only with the LAPACK R
    uses, which decides the signs of the eigenvectors.

    Not supported: multilevel models and return.fit (a TypeError or NotImplementedError).

    Parameters:
    model (str): lavaan syntax with fixed values, e.g. "F =~ 1*x1 + 0.8*x2 + 0.5*x3".
    sample_nobs (int or list of int, optional): Number of rows, R's sample.nobs. A list gives one group
        per number (rows stacked, a column "group" of 1, 2, ...), with the same moments unless the
        model's c(...) modifiers give the groups their own values. Defaults to 500.
    orthogonal (bool, optional): R's orthogonal. It only stops lavaan adding covariances among latent
        variables, which are 0 when unspecified anyway, so it changes nothing here. Defaults to False.
    seed (int, optional): Seeds the session generator (set.seed(seed)) before drawing. Without it the
        draws continue the session generator, so call pwf.set_seed(s) first.
    model_type (str, optional): R's model.type ("cfa", "sem" or "growth"). lavaan's simulateData does not pass it
        on, so it changes nothing. Defaults to "sem".
    return_type (str, optional): "data.frame" (a DataFrame), "matrix" (a numpy array, as R's matrix
        without column names; a list of them with several groups, as R's list) or "cov" (the
        sample covariance matrix, divisor n - 1, of each group, a numpy array without names as
        R's). Defaults to "data.frame".
    ov_var (array-like, optional): R's ov.var: the variances of the observed variables, one per
        column in the order of the columns (of a longer one the first values, as lavaan). The
        values of the model are then read in the standardized metric and rescaled as lavaan's
        lav_unstandardize_ov (see _simulate_population). Defaults to None.
    skewness (float or array-like, optional): R's skewness, one value or one per column. Defaults to
        None (0).
    kurtosis (float or array-like, optional): R's kurtosis (excess kurtosis), one value or one per
        column. Defaults to None (0).
    empirical (bool, optional): R's empirical: the sample covariance matrix (divisor n) and means
        of each group are exactly the model's. Not with nonzero skewness or kurtosis. Defaults to
        False.
    standardized (bool, optional): R's standardized: unspecified loadings are 0.7 and the
        residual variances make the variance of every indicator and outcome 1. Defaults to False.
    ordered_center (bool, optional): R's ordered.center: center the normal draws of an ordered
        variable on their mean before cutting them at the thresholds. Defaults to True.
    mass (bool, optional): R's mass: draw with MASS::mvrnorm instead of lavaan's lav_mvrnorm, also
        the normals of skewness and kurtosis. Defaults to False.

    Returns:
    pandas.DataFrame, numpy.ndarray or list: One column per observed variable (and group), or the
        matrix or the covariance matrix; a list of them (one per group) for "matrix" and "cov"
        with several groups.

    Examples:
    >>> import pwf
    >>> pwf.set_seed(1)
    >>> data = simulate_data("F =~ 1*x1 + 0.5*x2 + 1.5*x3", sample_nobs=200)
    >>> list(data.columns), data.shape
    (['x1', 'x2', 'x3'], (200, 3))
    >>> simulate_data("y ~ 0.5*x", sample_nobs=5, seed=1).columns.tolist()
    ['y', 'x']
    >>> data = simulate_data("F =~ 1*x1 + 0.8*x2", sample_nobs=50, seed=1, empirical=True)
    >>> np.round(data.cov().to_numpy() * 49 / 50, 12)
    array([[2.  , 0.8 ],
           [0.8 , 1.64]])
    >>> data = simulate_data("F =~ 1*x1 + 0.8*x2", sample_nobs=50, seed=1, skewness=1, kurtosis=2)
    >>> data = simulate_data("F =~ 1*x1 + 0.8*x2; x1 | -0.5*t1 + 0.5*t2", sample_nobs=50, seed=1)
    >>> sorted(data["x1"].unique().tolist())
    [1.0, 2.0, 3.0]
    >>> data = simulate_data("F =~ 1*x1 + 0.8*x2", sample_nobs=50, seed=1, ov_var=[4, 9])
    """
    if model_type not in ("sem", "cfa", "growth"):
        raise ValueError('model_type must be "sem", "cfa" or "growth"')
    if return_type not in ("data.frame", "matrix", "cov"):
        raise ValueError('return_type must be "data.frame", "matrix" or "cov"')
    try:
        from ._r_random import get_rng, set_seed
    except ImportError:
        from _r_random import get_rng, set_seed
    # lav_data_simulate_sl: all-zero skewness or kurtosis is none
    if skewness is not None and np.all(np.asarray(skewness, dtype=float) == 0):
        skewness = None
    if kurtosis is not None and np.all(np.asarray(kurtosis, dtype=float) == 0):
        kurtosis = None
    if empirical and (skewness is not None or kurtosis is not None):
        raise ValueError("empirical = TRUE is not supported when nonzero skewness or kurtosis "
                         "values are provided")
    if seed is not None:
        set_seed(seed)
    groups = [int(n) for n in np.atleast_1d(sample_nobs)]
    populations = _simulate_groups(model, len(groups), ov_var=ov_var, standardized=standardized)
    parts = []
    for n, (observed, sigma, mu, thresholds) in zip(groups, populations):
        cov_1 = sigma * n / (n - 1) if empirical else sigma
        if skewness is None and kurtosis is None:
            draw = _mass_mvrnorm if mass else _lav_mvrnorm
            x = draw(n, mu, cov_1, get_rng(), empirical=empirical)
        else:  # R: scale(z, center = FALSE, scale = 1/sqrt(diag(cov_1))), then + mu
            z = _vale_maurelli(n, _r_cov2cor(cov_1), skewness, kurtosis, get_rng(), mass=mass)
            x = z / (1 / np.sqrt(np.diag(cov_1))) + mu
        for name, values in thresholds.items():  # as.integer(cut(x, c(-Inf, thresholds, Inf)))
            column = x[:, observed.index(name)]
            if ordered_center:  # R's mean(): a long double sum, refined by the residuals' mean
                total = _ld.seq_sum(_ld.array(column)) / n
                total = total + _ld.seq_sum(_ld.array(column) - total) / n
                column = column - float(_ld.to_double(total))
            x[:, observed.index(name)] = 1.0 + np.searchsorted(np.asarray(values), column,
                                                               side="left")
        parts.append(pd.DataFrame(x, columns=observed))
    if return_type == "cov":  # R's cov() of matrices without column names
        covariances = [part.cov().to_numpy() for part in parts]
        return covariances[0] if len(parts) == 1 else covariances
    if return_type == "matrix":  # lavaan's matrices: no column names, one per group (not stacked)
        matrices = [part.to_numpy() for part in parts]
        return matrices[0] if len(parts) == 1 else matrices
    if len(parts) == 1:
        return parts[0]
    data = pd.concat(parts, ignore_index=True)
    data["group"] = np.repeat(np.arange(1, len(parts) + 1), groups)
    return data
