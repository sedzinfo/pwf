"""
Factor scores of psych::factor.scores, with its methods and options.

psych::fa() (and principal()) hand the loadings, the factor correlations and the data to factor.scores(), which
returns the score weights, the scores, the correlations between the scores (r.scores) and the R square of the
scores with the factors (R2). This module is that function, written to give psych's numbers:

- "Thurstone" (psych's name for "regression"): W = R^-1 F Phi.
- "tenBerge": correlation preserving weights (ten Berge, Krijnen, Wansbeek and Shapiro, 1999).
- "Anderson": uncorrelated scores (Anderson and Rubin, 1956).
- "Bartlett": weighted least squares, W = U^-2 F (F' U^-2 F)^-1.
- "Harman": W = (F F'Phi' with a unit diagonal)^-1 F.
- "components": the loadings themselves are the weights, applied to the data as given (not standardized).
- "none": no weights and no scores.

Private module: fa() of _efa.py calls it for its `scores` argument; principal() only uses its matrix
helpers (psych::principal computes its component scores itself, not with factor.scores).
"""
import warnings

import numpy as np
import pandas as pd

_EPS = np.finfo(float).eps

_METHODS = ("Thurstone", "tenBerge", "Anderson", "Bartlett", "Harman", "components", "none")


class FactorScores:
    """
    Result of factor_scores(), psych's list: scores (None for a correlation matrix input), weights (None for
    method "none"), r_scores (correlations between the scores), missing (None for a correlation matrix input)
    and R2 (R square of the scores with the factors).
    """


def _r_message(text):
    """R's message(): a line on stderr."""
    import sys
    print(text, file=sys.stderr)


def _is_symmetric(x):
    """base::isSymmetric for a numeric matrix: all.equal() within 100 * eps (mean relative difference)."""
    x = np.asarray(x, dtype=float)
    if x.shape[0] != x.shape[1]:
        return False
    diff = np.abs(x - x.T)
    scale = np.abs(x).mean()
    return bool((diff.mean() / scale if scale > 0 else diff.mean()) < 100 * _EPS) if diff.size else True


def _is_correlation(x):
    """psych::isCorrelation: square, symmetric, unit diagonal (product), within -1 and 1."""
    x = np.asarray(x, dtype=float)
    if x.shape[0] != x.shape[1] or not _is_symmetric(x):
        return False
    prod = np.prod(np.diag(x))
    if not abs(prod - 1) < 1.5e-8 * max(1.0, abs(prod)):
        return False
    tol = 10000 * _EPS
    return bool(np.nanmin(x) >= -1 - tol and np.nanmax(x) <= 1 + tol)


def _is_covariance(x):
    """psych::isCovariance: square and symmetric."""
    x = np.asarray(x, dtype=float)
    return x.shape[0] == x.shape[1] and _is_symmetric(x)


def _eigen(x):
    """R's eigen(): symmetric input by the symmetric solver, values in decreasing order."""
    x = np.asarray(x, dtype=float)
    if _is_symmetric(x):
        values, vectors = np.linalg.eigh((x + x.T) / 2)
        return values[::-1], vectors[:, ::-1]
    values, vectors = np.linalg.eig(x)
    order = np.argsort(-values.real)
    return values[order].real, vectors[:, order].real


def _r_diag(values):
    """
    R's diag(x) for a vector. A vector of length one is not a diagonal of one value: diag(5.3) is the 5 x 5
    identity (as.integer(x) is the size). psych's matSqrt() and invMatSqrt() build their eigenvalue matrix with
    it, so for one factor the result is the identity of size trunc(value): 1 x 1 only for a value in [1, 2),
    and R then stops with "non-conformable arguments" for any other (diag(0.5) is empty, diag(2.5) is 2 x 2).
    """
    values = np.asarray(values, dtype=float)
    if values.size == 1:
        size = int(values[0])
        if size != 1:
            raise ValueError("non-conformable arguments (R's diag() of a single value makes an identity of that size)")
        return np.eye(1)
    return np.diag(values)


def _mat_sqrt(x):
    """psych::matSqrt: negative eigenvalues become eps before the square root."""
    values, vectors = _eigen(x)
    values = np.where(values < 0, _EPS, values)
    return vectors @ _r_diag(np.sqrt(values)) @ vectors.T


def _inv_mat_sqrt(x):
    """psych::invMatSqrt: eigenvalues below eps become 100 * eps before the inverse square root."""
    values, vectors = _eigen(x)
    values = np.where(values < _EPS, 100 * _EPS, values)
    return vectors @ _r_diag(1 / np.sqrt(values)) @ vectors.T


def _pinv(x):
    """psych::Pinv: SVD pseudo inverse that drops singular values below sqrt(eps) times the largest."""
    u, d, vt = np.linalg.svd(np.asarray(x, dtype=float), full_matrices=False)
    keep = d > max(np.sqrt(_EPS) * d[0], 0)
    return vt.T[:, keep] @ ((1 / d[keep])[:, None] * u[:, keep].T)


def _solve(a, b):
    """
    base::solve(a, b): R stops when the reciprocal condition number of `a` is below eps ("computationally
    singular"), which numpy does not; both raise here, so the callers can fall back as psych does.
    """
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)) or 1 / np.linalg.cond(a, 1) < _EPS:
        raise np.linalg.LinAlgError("system is computationally singular")
    return np.linalg.solve(a, b)


def _cov2cor(x):
    """stats::cov2cor."""
    s = 1 / np.sqrt(np.diag(x))
    out = x * s[:, None] * s[None, :]
    np.fill_diagonal(out, 1.0)
    return out


def _cor_smooth(x, eig_tol=1e-12):
    """psych::cor.smooth: eigenvalues below eps are lifted, rescaled to sum to p, and the matrix is a correlation."""
    if not _is_correlation(x) and not _is_covariance(x):
        x = pd.DataFrame(x).corr().to_numpy()
        _r_message("Pearson correlations of the raw data were found")
    values, vectors = _eigen(x)
    if values.min() < _EPS:
        warnings.warn("Matrix was not positive definite, smoothing was done")
        values = np.where(values < eig_tol, 100 * eig_tol, values)
        values = values * x.shape[0] / values.sum()
        x = _cov2cor(vectors @ np.diag(values) @ vectors.T)
    return x


def _scale(x):
    """base::scale(x): columns centred and divided by their standard deviation (n - 1), NaN left out."""
    centred = x - np.nanmean(x, axis=0)
    return centred / np.nanstd(x, axis=0, ddof=1)


def _fsi(f, phi, r, grice):
    """psych:::fsi (the diagonal only): R square of the scores with the factors; Grice's version uses r."""
    if grice:
        s = f @ phi
        w = _pinv(r) @ s
        r2 = np.diag(w.T @ s).copy()
        r2[r2 > 1] = 1
        return r2
    h2 = np.minimum((f ** 2).sum(axis=1), 1)
    big = np.hstack([f @ phi, np.diag(np.sqrt(1 - h2))])
    return np.diag(_pinv(big) @ big)[:f.shape[1]].copy()


def factor_scores(x, f, phi=None, method="tenBerge", rho=None, missing=False, impute="none", grice=False):
    """
    Factor score weights and scores, as psych::factor.scores(x, f, Phi, method, rho, missing, impute, Grice).

    Parameters:
    x (pandas.DataFrame or numpy.ndarray): Raw data, or the correlation matrix of the variables. psych takes
        a table with as many rows as there are variables for a correlation matrix (only weights, r_scores
        and R2 are then returned).
    f (pandas.DataFrame, numpy.ndarray or object with loadings and Phi): The loadings (pattern loadings),
        variables in rows, factors in columns. An fa() result is accepted: its loadings and Phi are used,
        and with one factor the method becomes "Thurstone", as psych does.
    phi (numpy.ndarray, optional): The factor correlations. None for uncorrelated factors. Passing None
        for an oblique solution is psych's oblique.scores = TRUE: the weights are then those of the pattern.
    method (str, optional): "Thurstone" ("regression" is accepted), "tenBerge" (also "tenberge", "Tenberge",
        "TenBerge"), "Anderson", "Bartlett", "Harman", "components" or "none". psych's default is
        "tenBerge" (fa() itself passes its own `scores`, "regression" by default). Defaults to "tenBerge".
    rho (numpy.ndarray, optional): Correlation matrix to use instead of the pairwise correlations of x.
    missing (bool, optional): Whether x has missing values to impute. Defaults to False.
    impute (str, optional): "none", "mean" or "median". With missing=True and impute other than "none",
        the missing values are replaced by the column median (or mean); with impute other than "none" the scores
        are the mean of the weighted items present (psych:::factorScoresSapa), rescaled. Defaults to "none".
    grice (bool, optional): R2 by Grice's (2001) formula from the correlation matrix. Defaults to False.

    Returns:
    FactorScores: scores (None when x is a correlation matrix), weights, r_scores, missing and R2.

    Examples:
    >>> rng = np.random.default_rng(1)
    >>> data = pd.DataFrame(rng.normal(size=(50, 4)), columns=list("abcd"))
    >>> loadings = pd.DataFrame([[.8, .1], [.7, .2], [.1, .9], [.2, .6]], index=data.columns)
    >>> factor_scores(data, loadings, method="Bartlett").scores.shape
    (50, 2)
    """
    if isinstance(method, (list, tuple)):
        method = "tenBerge"
    if method == "regression":
        method = "Thurstone"
    if method in ("tenberge", "Tenberge", "tenBerge", "TenBerge"):
        method = "tenBerge"
    if method not in _METHODS:
        # psych's switch() leaves w undefined
        raise ValueError(f"object 'w' not found (psych::factor.scores has no method {method!r}; "
                         f"use one of {_METHODS} or \"regression\")")
    if hasattr(f, "loadings"):
        phi = None if getattr(f, "Phi", None) is None else np.asarray(f.Phi, dtype=float)
        f = f.loadings
        if np.asarray(f).shape[1] == 1:
            method = "Thurstone"
    names = (list(f.index), list(f.columns)) if isinstance(f, pd.DataFrame) else (None, None)
    f = np.asarray(f, dtype=float)
    nf = f.shape[1]
    phi = np.eye(nf) if phi is None else np.asarray(phi, dtype=float)
    x_index = x.index if isinstance(x, pd.DataFrame) else None
    square = np.asarray(x).shape[0] == f.shape[0]
    if square:
        r = np.asarray(x, dtype=float)
    elif rho is not None:
        r = np.asarray(rho, dtype=float)
    else:
        r = pd.DataFrame(np.asarray(x, dtype=float)).corr().to_numpy()
    s = f @ phi

    w = None
    if method == "Thurstone":
        try:
            w = _solve(r, s)
        except np.linalg.LinAlgError:
            _r_message("In factor.scores, the correlation matrix is singular, the pseudo inverse is  used")
            w = _pinv(r) @ s
    elif method == "tenBerge":
        big_l = f @ _mat_sqrt(phi)
        r_half = _inv_mat_sqrt(r)
        r = _cor_smooth(r)
        try:
            inv_r = _solve(r, np.eye(r.shape[0]))
        except np.linalg.LinAlgError:
            warnings.warn("The tenBerge based scoring could not invert the correlation matrix, regression "
                          "scores found instead")
            values, vectors = _eigen(r)
            values = np.where(values < _EPS, 100 * _EPS, values)
            r = vectors @ np.diag(values) @ vectors.T
            np.fill_diagonal(r, 1.0)
            w = _solve(r, f)
        else:
            c = r_half @ big_l @ _inv_mat_sqrt(big_l.T @ inv_r @ big_l)
            w = r_half @ c @ _mat_sqrt(phi)
    elif method == "Harman":
        m = f @ s.T
        np.fill_diagonal(m, 1.0)
        w = _solve(m, np.eye(m.shape[0])) @ f
    elif method == "Anderson":
        inv_u2 = 1 / (1 - np.diag(f @ phi @ f.T))
        fu = inv_u2[:, None] * f
        w = fu @ _inv_mat_sqrt(fu.T @ r @ fu)
    elif method == "Bartlett":
        inv_u2 = 1 / (1 - np.diag(f @ phi @ f.T))
        fu = inv_u2[:, None] * f
        w = fu @ np.linalg.inv(f.T @ fu)
    elif method == "components":
        w = f

    out = FactorScores()
    if w is None:
        out.scores = out.weights = None
        return out

    r2 = _fsi(f, phi, r, grice)
    # psych caps R2 above 1 at .999 and turns values at or below 0 into NA, but only when something is wrong
    with np.errstate(invalid="ignore"):
        if np.any(r2 > 1) or np.any(np.isnan(r2)) or np.prod(r2) < 0:
            r2[np.abs(r2) > 1] = 0.999
            r2[r2 <= 0] = np.nan
        out.r_scores = _cov2cor(w.T @ r @ w)
    out.R2 = r2

    def named(matrix, index, columns):
        return pd.DataFrame(matrix, index=index, columns=columns) if names[0] is not None else matrix

    if square:
        out.scores = None
        out.weights = named(w, names[0], names[1])
        out.missing = None
        return out

    values = np.array(np.asarray(x.to_numpy() if isinstance(x, pd.DataFrame) else x), dtype=float)
    if missing and impute != "none":
        rows, columns = np.where(np.isnan(values))
        fill = np.nanmean(values, axis=0) if impute == "mean" else np.nanmedian(values, axis=0)
        values[rows, columns] = fill[columns]
    if method != "components":
        z = _scale(values)
        if impute != "none":
            # psych:::factorScoresSapa: the mean of the weighted items present, then scale()
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                scores = _scale(np.column_stack([np.nanmean(w[:, j] * z, axis=1) for j in range(nf)]))
        else:
            scores = z @ w
    else:
        scores = values @ w
    out.scores = pd.DataFrame(scores, index=x_index, columns=names[1]) if x_index is not None else scores
    out.weights = named(w, names[0], names[1])
    out.missing = missing
    return out
