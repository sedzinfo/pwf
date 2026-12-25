# -*- coding: utf-8 -*-
"""
Exploratory factor analysis that reproduces psych::fa (psych 2.6.9 with
GPArotation 2026.8.2): psych's extraction methods (fm = "minres", "uls",
"ols", "wls", "gls", "ml", "minchi", "old.min", "pa" and "alpha"; their
objectives, gradients, starts and bounds, optimized by a port of R's
optim(method = "L-BFGS-B") because psych's wls, gls, minchi and old.min
use the ML gradient and so stop where R's optimizer stops, not at an
optimum), its rotations (stats::varimax, psych's promax/Promax and equamax,
and GPArotation's gradient projection rotations: Varimax, quartimax,
bentlerT, geominT, oblimin, quartimin, simplimax, geominQ, bentlerQ, with
GPArotation's Barzilai-Borwein steps), psych's sign and order conventions,
and psych's fit statistics (factor.stats: objective, chi square, RMSEA with
its confidence interval, TLI, CFI, rms). With missing values the
correlations are pairwise, as psych's default use = "pairwise".

psych::fa rotates from 20 starts (n.rotations = 20, psych's faRotations: the
identity and 19 random orthogonal matrices, qr.Q of R's normal random
numbers) and keeps the one with the most loadings in the hyperplane, then
the lowest complexity. pwf draws the same starts from its port of R's random
numbers (fa_rotations), so after pwf.set_seed(s) fa() gives psych's result
after set.seed(s) and leaves the random numbers where R leaves them. Every
rotation draws the starts, varimax, promax and equamax too, which ignore them.

Not ported: fm = "minrank" (psych's glb.algebraic needs the Rcsdp
semidefinite programming solver), psych's placeholder rotations
specialT and specialQ, n.iter > 1 (bootstrapped confidence intervals) and
nfactors between 1 and 2 that are not whole (NotImplementedError); fa() has
no covar, symmetric, correct or weight, and its cor takes only "cor",
"spearman" and "kendall" (others: NotImplementedError). The target, bifactor,
biquartimin, cluster and varimin rotations of fa() come from
_gparotation.py, the score methods other than "regression" from
_factor_scores.py.

Also principal (psych::principal, with the rotations varimax, quartimax,
bentlerT, geominT, equamax, promax, Promax, targetT, TargetT, bifactor,
varimin, cluster and biquartimin (RC), oblimin, quartimin, simplimax, geominQ,
bentlerQ and targetQ (TC), and psych's n.rotations; specialT and specialQ
raise NotImplementedError; other names, "Varimax", "TargetQ" and "target"
among them, are not rotated, with psych's message "Specified rotation not
found"), fa_values (the eigenvalues psych::fa keeps in values, which
psych::fa.parallel uses), score_adequacy, fa_sort (psych::fa.sort),
critical_loading and model_loadings (rwf::model_loadings).
"""
import functools
import inspect
import sys
import warnings as _warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

try:
    from . import _ldouble as _ld  # R's long double on every platform
    from ._rcompat import r_round, r_uniroot, r_label, r_deparse_call
    from ._lbfgsb import r_optim_lbfgsb
    from ._gparotation import rotate_psych, ROTATE_VALUES as _GP_ROTATIONS
    from ._factor_scores import factor_scores, _cor_smooth, _fsi, _pinv, _solve as _r_solve
except ImportError:
    import _ldouble as _ld
    from _rcompat import r_round, r_uniroot, r_label, r_deparse_call
    from _lbfgsb import r_optim_lbfgsb
    from _gparotation import rotate_psych, ROTATE_VALUES as _GP_ROTATIONS
    from _factor_scores import factor_scores, _cor_smooth, _fsi, _pinv, _solve as _r_solve

_FM_ALIASES = {"mle": "ml", "MLE": "ml", "ML": "ml"}
_FM_METHODS = ("pa", "alpha", "minrank", "wls", "gls", "minres", "minchi", "uls", "ml", "ols", "old.min")
# psych's column names (its second switch); "ols" has none: rwf's data frames show X1, X2, ...
_FM_PREFIX = {"alpha": "alpha", "wls": "WLS", "pa": "PA", "gls": "GLS", "ml": "ML", "minres": "MR", "minrank": "MRFA",
              "uls": "ULS", "old.min": "oldmin", "minchi": "MC", "ols": "X"}
_ORTHOGONAL = ("varimax", "Varimax", "quartimax", "bentlerT", "geominT", "equamax")
_OBLIQUE = ("oblimin", "quartimin", "simplimax", "geominQ", "bentlerQ", "promax", "Promax")
_NOT_PORTED = ("specialT", "specialQ")
# psych::equamax and stats::promax take no Target: psych stops with "unused argument (Target = ...)"
_NO_TARGET = ("equamax", "promax")


def _r_message(text):
    """R's message(): a line on stderr."""
    print(text, file=sys.stderr)


def _r_eigen(matrix):
    """eigen(x, symmetric = TRUE): values in decreasing order with their vectors."""
    values, vectors = np.linalg.eigh(matrix)
    return values[::-1], vectors[:, ::-1]


def _smc(r, messages=False):
    """psych::smc: 1 - 1 / diag(Pinv(R)), with values above 1 set to 1 and below 0 to 0.

    psych uses the pseudo-inverse, so singular matrices (such as the random
    ones of a parallel analysis on a few cases) still give a result. With messages, psych's
    messages when it sets them ("In smc, smcs < 0 were set to .0"), as fa() prints them.
    """
    u, d, vt = np.linalg.svd(r)
    keep = d > max(np.sqrt(np.finfo(float).eps) * d[0], 0)
    inv = (vt[keep].T * (1 / d[keep])) @ u[:, keep].T
    smc = 1 - 1 / np.diag(inv)
    if np.all(np.isnan(smc)):
        if messages:
            _r_message("Something is seriously wrong the correlation matrix.\nIn smc, smcs were "
                       "set to 1.0")
        smc = np.ones_like(smc)
    if np.nanmax(smc) > 1:
        if messages:
            _r_message("In smc, smcs > 1 were set to 1.0")
        smc = np.where(smc > 1, 1.0, smc)
    if np.nanmin(smc) < 0:
        if messages:
            _r_message("In smc, smcs < 0 were set to .0")
        smc = np.where(smc < 0, 0.0, smc)
    return smc


def _fa_objective(psi, s, nf, nf_given=None):
    """psych's FAfn; its - nf + nrow(S) takes nfactors as given (2.5 for 2 factors)."""
    sc = np.diag(1 / np.sqrt(psi))
    values = np.linalg.eigvalsh(sc @ s @ sc)[::-1]
    e = values[nf:]
    return -(np.sum(np.log(e) - e) - (nf if nf_given is None else nf_given) + s.shape[0])


def _fa_gradient(psi, s, nf):
    sc = np.diag(1 / np.sqrt(psi))
    values, vectors = np.linalg.eigh(sc @ s @ sc)
    values, vectors = values[::-1], vectors[:, ::-1]
    load = vectors[:, :nf] * np.sqrt(np.maximum(values[:nf] - 1, 0))
    load = np.sqrt(psi)[:, None] * load
    g = load @ load.T + np.diag(psi) - s
    return np.diag(g) / psi ** 2


def _fa_loadings(psi, s, nf):
    sc = np.diag(1 / np.sqrt(psi))
    values, vectors = np.linalg.eigh(sc @ s @ sc)
    values, vectors = values[::-1], vectors[:, ::-1]
    load = vectors[:, :nf] * np.sqrt(np.maximum(values[:nf] - 1, 0))
    return np.sqrt(psi)[:, None] * load


def _minres_gradient(psi, s, nf):
    """psych's FAgr.minres."""
    values, vectors = np.linalg.eigh(s - np.diag(psi))
    values, vectors = values[::-1], vectors[:, ::-1]
    load = vectors[:, :nf] * np.sqrt(np.maximum(values[:nf], 0))
    g = load @ load.T + np.diag(psi) - s
    return np.diag(g)


def _minres_loadings(psi, s, nf):
    """psych's FAout.wls."""
    reduced = s.copy()
    np.fill_diagonal(reduced, np.diag(s) - psi)
    values, vectors = np.linalg.eigh(reduced)
    values, vectors = values[::-1], vectors[:, ::-1]
    return vectors[:, :nf] * np.sqrt(np.maximum(values[:nf], 0))


def _fit_residuals(psi, s, nf, s_inv, fm, np_obs):
    """psych's fit.residuals (inside fac): the objective of uls, wls, gls, minchi and old.min."""
    s = s.copy()
    np.fill_diagonal(s, 1 - psi)
    values, vectors = _r_eigen(s)
    values = np.where(values < np.finfo(float).eps, 100 * np.finfo(float).eps, values)
    load = vectors[:, :nf] * np.sqrt(values[:nf])
    residual = s - load @ load.T
    if fm == "wls":
        weights = 1 / np.diag(s_inv)  # sd.inv %*% residual^2 %*% sd.inv with sd.inv diagonal
        return np.sum(weights[:, None] * residual ** 2 * weights[None, :])
    if fm == "gls":
        return np.sum((s_inv @ residual) ** 2)
    if fm == "uls":
        return np.sum(residual ** 2)
    if fm == "minchi":
        weighted = residual ** 2 * np_obs
        np.fill_diagonal(weighted, 0)
        return np.sum(weighted)
    return np.sum(residual[np.tril_indices_from(residual, -1)] ** 2)  # minres, old.min


def _minres2_gradient(psi, s, nf, fm, np_obs):
    """psych's FAgr.minres2: the ML gradient, which psych uses for wls, gls, minchi and old.min."""
    sc = np.diag(1 / np.sqrt(psi))
    values, vectors = _r_eigen(sc @ s @ sc)
    load = vectors[:, :nf] * np.sqrt(np.maximum(values[:nf] - 1, 0))
    load = np.sqrt(psi)[:, None] * load
    g = load @ load.T + np.diag(psi) - s
    if fm == "minchi":
        g = g * np_obs
    return np.diag(g) / psi ** 2


def _ols_objective(psi, s, nf):
    """psych's FA.OLS (optimized with optim's numerical gradient)."""
    values, vectors = _r_eigen(s - np.diag(psi))
    d = np.maximum(values[:nf], 0)
    load = vectors[:, :nf] * np.sqrt(d)
    model = load @ load.T
    np.fill_diagonal(model, np.diag(s))
    return np.sum((s - model) ** 2) / 2


def _fit(r, nf, fm, np_obs, nf_given=None, smc_given=None):
    """
    psych's fit() inside fac: the uniquenesses (res$par) and unrotated loadings of an optimized
    method. nf_given is psych's nfactors when it is not whole (FAfn's constant); smc_given is
    psych's SMC when it is a vector of numbers (S.smc: the upper bound, and the start of "ml" and
    "ols").
    """
    if smc_given is None:
        smc = _smc(r, messages=True)  # psych: S.smc <- smc(S, covar)
    else:
        smc = np.asarray(smc_given, dtype=float)  # psych: S.smc <- SMC
    upper = max(np.max(smc), 1)
    s_inv = np.linalg.inv(r) if fm in ("wls", "gls") else None
    gradient = None
    if fm == "ml":
        start = np.full(nf, 0.5) if (np.sum(smc) == nf and nf > 1) else np.diag(r) - smc
        objective = lambda p: _fa_objective(p, r, nf, nf_given)  # noqa: E731
        gradient = lambda p: _fa_gradient(p, r, nf)  # noqa: E731
    elif fm == "ols":  # psych: smc(S, covar) again (with its messages), or SMC itself
        start = np.diag(r) - _smc(r, messages=True) if smc_given is None else smc
        objective = lambda p: _ols_objective(p, r, nf)  # noqa: E731
    elif fm in ("minres", "uls"):  # psych: smc(S, covar) again, whatever SMC is
        start = np.diag(r) - _smc(r, messages=True)
        objective = lambda p: _fit_residuals(p, r, nf, None, fm, np_obs)  # noqa: E731
        gradient = lambda p: _minres_gradient(p, r, nf)  # noqa: E731
    else:  # wls, gls, minchi, old.min: smc(S, covar) again
        start = _smc(r, messages=True)
        objective = lambda p: _fit_residuals(p, r, nf, s_inv, fm, np_obs)  # noqa: E731
        gradient = lambda p: _minres2_gradient(p, r, nf, fm, np_obs)  # noqa: E731
    result = r_optim_lbfgsb(objective, start, gr=gradient, lower=0.005, upper=upper,
                            parscale=np.full(len(start), 0.01))
    psi = np.asarray(result["par"], dtype=float)
    loadings = _fa_loadings(psi, r, nf) if fm in ("ml", "minchi") else _minres_loadings(psi, r, nf)
    return psi, loadings


def _principal_axis(r, r_mat, nf, min_err, max_iter, warn):
    """psych's fm = "pa" iterations: loadings, eigen values and the summed communality."""
    comm = err = np.sum(np.diag(r_mat))
    iteration = 1
    comm1 = np.nan
    while err > min_err:
        values, vectors = _r_eigen(r_mat)
        with np.errstate(invalid="ignore"):
            loadings = vectors[:, :nf] * np.sqrt(values[:nf])
        new = np.diag(loadings @ loadings.T).copy()
        comm1 = np.sum(new)
        np.fill_diagonal(r_mat, new)
        err = abs(comm - comm1)
        if np.isnan(err):
            _warnings.warn("imaginary eigen value condition encountered in fa\n Try again with SMC=FALSE \n exiting fa")
            break
        comm = comm1
        iteration += 1
        if iteration > max_iter:
            if warn:
                _r_message("maximum iteration exceeded")
            err = 0
    return loadings, values, comm1


def _alpha_factoring(r, r_mat, nf, min_err, max_iter, warn):
    """psych's fm = "alpha" iterations: loadings, psych's 'values' (sqrt(H2) * eigen values) and sum(H2)."""
    err = np.sum(np.diag(r_mat))
    iteration = 1
    h2 = np.diag(r_mat).copy()
    while err > min_err:
        scale = np.sqrt(1 / np.diag(r_mat))  # cov2cor(), with an exact unit diagonal
        r_mat = scale[:, None] * r_mat * scale[None, :]
        np.fill_diagonal(r_mat, 1)
        values, vectors = _r_eigen(r_mat)
        if nf == 1:
            # psych's diag(sqrt(values[1])) of one number is an identity matrix of that size (R's diag()), so
            # one factor runs only when 1 <= sqrt(value) < 2, with unscaled loadings, and fails otherwise
            if int(np.floor(np.sqrt(values[0]))) != 1:
                raise ValueError("non-conformable arguments (psych's alpha factoring of one factor: "
                                 "diag(sqrt(eigens$values[1])) is not a 1 x 1 matrix)")
            loadings = vectors[:, :1].copy()
        else:
            loadings = vectors[:, :nf] * np.sqrt(values[:nf])
        new_h2 = h2 * np.diag(loadings @ loadings.T)
        err = np.sum(np.abs(h2 - new_h2))
        r_mat = r.copy()
        np.fill_diagonal(r_mat, new_h2)
        h2 = new_h2
        iteration += 1
        if iteration > max_iter:
            if warn:
                _r_message("maximum iteration exceeded")
            err = 0
    return np.sqrt(h2)[:, None] * loadings, np.sqrt(h2) * values, np.sum(h2)


# GPArotation's rotation criteria (vgQ.*): each returns the criterion f and its gradient Gq
def _vgq_oblimin(loadings, gam=0):
    squared = loadings ** 2
    x = squared.sum(axis=1, keepdims=True) - squared
    if gam != 0:
        x = x - (gam / loadings.shape[0]) * x.sum(axis=0)
    return np.sum(squared * x) / 4, loadings * x


def _vgq_quartimin(loadings):
    k = loadings.shape[1]
    squared = loadings ** 2
    x = squared @ (np.ones((k, k)) - np.eye(k))
    return np.sum(squared * x) / 4, loadings * x


def _vgq_quartimax(loadings):
    return -np.sum(loadings ** 4) / 4, -loadings ** 3


def _vgq_varimax(loadings):
    squared = loadings ** 2
    centred = squared - squared.mean(axis=0)
    return -np.sum(centred ** 2) / 4, -loadings * centred


def _vgq_geomin(loadings, delta=0.01):
    k = loadings.shape[1]
    squared = loadings ** 2 + delta
    product = np.exp(np.log(squared).mean(axis=1))
    return np.sum(product), (2 / k) * (loadings / squared) * product[:, None]


def _vgq_bentler(loadings):
    squared = loadings ** 2
    m = squared.T @ squared
    dm = np.diag(m)
    f = -(np.linalg.slogdet(m)[1] - np.sum(np.log(dm))) / 4
    return f, -loadings * (squared @ (np.linalg.inv(m) - np.diag(1 / dm)))


def _vgq_simplimax(loadings, k=None):
    squared = loadings ** 2
    if k is None:
        k = loadings.shape[0] * (loadings.shape[1] - 1)
    flat = squared.ravel(order="F")
    chosen = np.zeros(flat.size, dtype=bool)
    chosen[np.argsort(flat, kind="stable")[:k]] = True  # R's order(): column-major, ties by position
    chosen = chosen.reshape(squared.shape, order="F")
    return np.sum(squared[chosen]), 2 * chosen * loadings


def _vgq_cf(loadings, kappa=0):
    squared = loadings ** 2
    row_rest = squared.sum(axis=1, keepdims=True) - squared
    column_rest = squared.sum(axis=0, keepdims=True) - squared
    f = (1 - kappa) * np.sum(squared * row_rest) / 4 + kappa * np.sum(squared * column_rest) / 4
    return f, (1 - kappa) * loadings * row_rest + kappa * loadings * column_rest


_VGQ = {"oblimin": _vgq_oblimin, "quartimin": _vgq_quartimin, "quartimax": _vgq_quartimax,
        "varimax": _vgq_varimax, "geomin": _vgq_geomin, "bentler": _vgq_bentler, "simplimax": _vgq_simplimax,
        "cf": _vgq_cf}


def gpf_oblique(a, method="oblimin", eps=1e-5, maxit=2000, fwindow=10, tmat=None, return_th=False,
                **method_args):
    """
    GPArotation::GPFoblq(A, Tmat, method = method) with its default Barzilai-Borwein steps, from
    the identity or from the start tmat (psych's random starts): returns the rotated loadings and
    the factor correlations Phi, and with return_th also GPArotation's Th.
    """
    criterion = _VGQ[method]
    k = a.shape[1]
    t = np.eye(k) if tmat is None else np.array(tmat, dtype=float)
    alpha = 1.0
    t_prev = gp_prev = None
    t_inv = np.linalg.inv(t)
    loadings = a @ t_inv.T
    f, gq = criterion(loadings, **method_args)
    g = -(loadings.T @ gq @ t_inv).T
    history = []
    converged = False
    for _ in range(maxit + 1):
        gp = g - t @ np.diag(np.sum(t * g, axis=0))
        s = np.sqrt(np.sum(gp ** 2))
        history.append(f)
        if s < eps:
            converged = True
            break
        if t_prev is not None:
            dt, dgp = t - t_prev, gp - gp_prev
            if np.sum(dgp ** 2) > 0:
                alpha = np.sum(dt ** 2) / abs(np.sum(dt * dgp))
                alpha = max(1e-10, min(alpha, 20))
        else:
            alpha = 2 * alpha
        target = max(history[-fwindow:])
        for _ in range(11):
            x = t - alpha * gp
            t_new = x / np.sqrt(np.sum(x ** 2, axis=0))
            t_new_inv = np.linalg.inv(t_new)
            loadings = a @ t_new_inv.T
            f_new, gq = criterion(loadings, **method_args)
            if target - f_new > 0.5 * s ** 2 * alpha:
                break
            alpha /= 2
        t_prev, gp_prev = t, gp
        t, f = t_new, f_new
        g = -(loadings.T @ gq @ t_new_inv).T
    if not converged:
        _gparotation().convergence_warning("GPFoblq", maxit, s, eps, t.T @ t)
    if return_th:
        return loadings, t.T @ t, t
    return loadings, t.T @ t


def gpf_orthogonal(a, method="varimax", eps=1e-5, maxit=2000, fwindow=10, tmat=None, **method_args):
    """
    GPArotation::GPForth(A, Tmat, method = method) with its default Barzilai-Borwein steps, from
    the identity or from the start tmat (psych's random starts): returns the rotated loadings and
    the rotation matrix Th.
    """
    criterion = _VGQ[method]
    t = np.eye(a.shape[1]) if tmat is None else np.array(tmat, dtype=float)
    alpha = 1.0
    t_prev = gp_prev = None
    loadings = a @ t
    f, gq = criterion(loadings, **method_args)
    g = a.T @ gq
    history = []
    converged = False
    for _ in range(maxit + 1):
        m = t.T @ g
        gp = g - t @ ((m + m.T) / 2)
        s = np.sqrt(np.sum(gp ** 2))
        history.append(f)
        if s < eps:
            converged = True
            break
        if t_prev is not None:
            dt, dgp = t - t_prev, gp - gp_prev
            if np.sum(dgp ** 2) > 0:
                alpha = np.sum(dt ** 2) / abs(np.sum(dt * dgp))
                alpha = max(1e-10, min(alpha, 20))
        else:
            alpha = 2 * alpha
        target = max(history[-fwindow:])
        for _ in range(11):
            u, _, vt = np.linalg.svd(t - alpha * gp)
            t_new = u @ vt
            loadings = a @ t_new
            f_new, gq = criterion(loadings, **method_args)
            if target - f_new > 0.5 * s ** 2 * alpha:
                break
            alpha /= 2
        t_prev, gp_prev = t, gp
        t, f = t_new, f_new
        g = a.T @ gq
    if not converged:
        _gparotation().convergence_warning("GPForth", maxit, s, eps)
    return loadings, t


def r_varimax(x, normalize=True, eps=1e-5):
    """stats::varimax: Kaiser's varimax (with row normalization by default); returns loadings and rotmat."""
    if x.shape[1] < 2:
        return x, None
    if normalize:
        sc = np.sqrt(np.sum(x ** 2, axis=1))
        x = x / sc[:, None]
    p, nc = x.shape
    tt = np.eye(nc)
    d = 0.0
    for _ in range(1000):
        z = x @ tt
        b = x.T @ (z ** 3 - z @ np.diag(np.sum(z ** 2, axis=0)) / p)
        u, singular, vt = np.linalg.svd(b)
        tt = u @ vt
        d_past, d = d, np.sum(singular)
        if d < d_past * (1 + eps):
            break
    z = x @ tt
    if normalize:
        z = z * sc[:, None]
    return z, tt


def _promax(x, m=4, tmat=None):
    """
    psych::Promax: GPArotation's Varimax (from tmat, psych's Tmat) followed by the promax power
    target; returns loadings and Phi.
    """
    rotated, th = gpf_orthogonal(x, "varimax", tmat=tmat)
    q = rotated * np.abs(rotated) ** (m - 1)
    u = np.linalg.lstsq(rotated, q, rcond=None)[0]  # lm.fit(x, Q)$coefficients
    try:
        d = np.diag(np.linalg.inv(u.T @ u))
    except np.linalg.LinAlgError:
        _warnings.warn("Factors are exactly uncorrelated and the model produces a singular matrix. An approximation "
                      "is used")
        values, vectors = _r_eigen(u.T @ u)
        values = np.where(values < np.finfo(float).eps, 100 * np.finfo(float).eps, values)
        uu = vectors @ np.diag(values) @ vectors.T
        np.fill_diagonal(uu, 1)
        d = np.diag(np.linalg.inv(uu))
    u = u @ np.diag(np.sqrt(d))
    z = rotated @ u
    ui = np.linalg.inv(th @ u)
    return z, ui @ ui.T


def _rotate(loadings, rotate, target=None, n_rotations=20, hyper=0.15):
    """
    psych's rotation of unrotated loadings: loadings, Phi and rot.mat (taken before psych's sign
    flip and ordering, as psych keeps it). With n_rotations > 1 psych's faRotations (see
    fa_rotations(); hyper bounds its hyperplane count), else fac's one rotation from the identity.
    The rotations of _gparotation.py go through rotate_psych(), with the Target for the rotations
    that take one; the others ignore the Target, as psych does, except equamax and promax, where
    psych stops.
    """
    if target is not None and rotate in _NO_TARGET:
        if n_rotations > 1:  # psych's faRotations draws its starts before the rotation fails
            _random_starts(loadings.shape[1], int(n_rotations))
        raise TypeError(f'unused argument (Target = ...): psych::fa(rotate = "{rotate}") does not '
                        'take a Target')
    if rotate in _GP_ROTATIONS:
        # faRotations calls bifactor without psych's ..., so there the Target is dropped
        takes_target = rotate != "bifactor" or n_rotations <= 1
        rotation = rotate_psych(loadings, rotate, target=target if takes_target else None,
                                n_rotations=n_rotations, hyper=hyper)
        return rotation.loadings, rotation.phi, rotation.rot_mat
    if n_rotations > 1:
        return fa_rotations(loadings, rotate, target=target, n_rotations=n_rotations, hyper=hyper)
    if rotate not in _ORTHOGONAL + _OBLIQUE:  # psych's fac does not rotate other names
        _r_message("Specified rotation not found, rotate='none' used")
        return loadings, None, None
    if rotate == "varimax":
        rotated, rot_mat = r_varimax(loadings)
        return rotated, None, rot_mat
    if rotate in ("Varimax", "quartimax", "bentlerT", "geominT", "equamax"):
        if rotate == "equamax":  # psych's: GPArotation::cfT(kappa = k / (2 p), maxit = 1000)
            kappa = loadings.shape[1] / (2 * loadings.shape[0])
            rotated, th = gpf_orthogonal(loadings, "cf", maxit=1000, kappa=kappa)
        elif rotate == "geominT":
            rotated, th = gpf_orthogonal(loadings, "geomin", delta=0.01)
        else:
            method = {"Varimax": "varimax", "quartimax": "quartimax", "bentlerT": "bentler"}[rotate]
            rotated, th = gpf_orthogonal(loadings, method)
        return rotated, None, np.linalg.inv(th).T  # psych's t(solve(Th))
    if rotate == "Promax":
        rotated, phi = _promax(loadings)
    elif rotate == "promax":  # psych's kaiser(loadings, rotate = "Promax"): rows normalized
        h2 = np.sqrt(np.diag(loadings @ loadings.T))
        rotated, phi = _promax(loadings / h2[:, None])
        rotated = rotated * h2[:, None]
    else:
        method = {"oblimin": "oblimin", "quartimin": "quartimin", "simplimax": "simplimax",
                  "geominQ": "geomin", "bentlerQ": "bentler"}[rotate]
        rotated, phi = gpf_oblique(loadings, method)
    # psych's rot.mat (t(solve(Th)), or Promax's Th %*% U): rotated = loadings %*% rot.mat
    return rotated, phi, np.linalg.lstsq(loadings, rotated, rcond=None)[0]


##########################################################################################
# PSYCH'S RANDOM STARTS (faRotations)
##########################################################################################
# psych's list of the rotations faRotations calls again, without the Target, after its loop
_FA_ROTATIONS_GPA = ("Varimax", "quartimax", "bentlerQ", "bentlerT", "geominT", "geominQ",
                     "targetT", "targetQ", "TargetT", "quartimin", "oblimin", "simplimax")
_FA_ROTATIONS_OBLIQUE = {"oblimin": "oblimin", "quartimin": "quartimin", "simplimax": "simplimax",
                         "geominQ": "geomin", "bentlerQ": "bentler"}
_FA_ROTATIONS_ORTHOGONAL = {"Varimax": "varimax", "quartimax": "quartimax", "bentlerT": "bentler",
                            "geominT": "geomin"}
# what R's try() prints when GPArotation's targetT and targetQ get no Target, and when psych asks
# GPArotation for its own TargetT
_TRY_ERRORS = {
    "targetT": "Error in (function (A, Tmat = NULL, Target = NULL, normalize = FALSE,  : \n"
               "  Argument 'Target' must be specified.",
    "TargetT": "Error in get(x, envir = ns, inherits = FALSE) : \n  object 'TargetT' not found"}
_TRY_ERRORS["targetQ"] = _TRY_ERRORS["targetT"]
_PROMAX_INSTEAD = ("The requested transformaton failed, Promax was used instead as an oblique "
                   "transformation")


def _gparotation():
    """_gparotation.py, imported when needed (it imports this module lazily too)."""
    try:
        from . import _gparotation as module
    except ImportError:
        import _gparotation as module
    return module


def r_qr_q(x):
    """
    R's qr.Q(qr(x)) of a square matrix: LINPACK's dqrdc2 (as qr() without LAPACK = TRUE) and
    dqrqy, which applies the Householder reflections to the columns of the identity in reverse
    order, with the sequential sums of the reference BLAS, so the doubles are R's.

    Parameters:
    x (numpy.ndarray): A square matrix.

    Returns:
    numpy.ndarray: The orthogonal matrix Q.

    Examples:
    >>> q = r_qr_q(np.array([[2.0, 1.0], [1.0, 3.0]]))
    >>> np.allclose(q.T @ q, np.eye(2))
    True
    """
    try:
        from .glm_linear_regression import _dqrdc2
    except ImportError:
        from glm_linear_regression import _dqrdc2
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    qr, qraux, _, rank = _dqrdc2(x.T.tolist())
    ju = min(rank, n - 1)
    q = np.zeros((n, n))
    for column in range(n):
        y = [0.0] * n
        y[column] = 1.0
        for j in range(ju - 1, -1, -1):  # dqrsl's job 10000: Q y
            if qraux[j] == 0.0:
                continue
            v = list(qr[j])
            v[j] = qraux[j]
            dot = 0.0
            for i in range(j, n):
                dot += v[i] * y[i]
            t = -dot / v[j]
            for i in range(j, n):
                y[i] = y[i] + t * v[i]
        q[:, column] = y
    return q


def _random_starts(k, n_rotations, rng=None):
    """
    psych's starts of faRotations: n_rotations matrices qr.Q(qr(matrix(rnorm(k^2), k, k))),
    drawn in order from R's random numbers (pwf.set_seed), the first then replaced by the identity.
    """
    try:
        from ._r_random import get_rng
    except ImportError:
        from _r_random import get_rng
    rng = get_rng() if rng is None else rng
    starts = [r_qr_q(rng.rnorm(k * k).reshape((k, k), order="F")) for _ in range(n_rotations)]
    if starts:
        starts[0] = np.eye(k)
    return starts


def _rotate_start(loadings, rotate, tmat, target):
    """
    One rotation of psych's faRotations from the start tmat: loadings, Phi and rot.mat. As psych:
    stats::varimax, equamax, varimin, promax, cluster and (in the loop) TargetQ ignore the start;
    targetT and TargetT rotate towards the Target; targetQ is handled by fa_rotations().
    """
    gp = _gparotation()
    if rotate == "varimax":
        rotated, rot_mat = r_varimax(loadings)
        return rotated, None, rot_mat
    if rotate in _FA_ROTATIONS_ORTHOGONAL:
        method_args = {"delta": 0.01} if rotate == "geominT" else {}
        rotated, th = gpf_orthogonal(loadings, _FA_ROTATIONS_ORTHOGONAL[rotate], tmat=tmat,
                                     **method_args)
        return rotated, None, np.linalg.inv(th).T
    if rotate == "equamax":  # psych::equamax passes Tmat = diag(ncol(L)) to cfT
        kappa = loadings.shape[1] / (2 * loadings.shape[0])
        rotated, th = gpf_orthogonal(loadings, "cf", maxit=1000, kappa=kappa)
        return rotated, None, np.linalg.inv(th).T
    if rotate in _FA_ROTATIONS_OBLIQUE:
        rotated, phi, th = gpf_oblique(loadings, _FA_ROTATIONS_OBLIQUE[rotate], tmat=tmat,
                                       return_th=True)
        return rotated, phi, np.linalg.inv(th).T
    if rotate in ("Promax", "promax"):
        if rotate == "Promax":  # psych::Promax(loadings, Tmat = initial): Varimax from the start
            rotated, phi = _promax(loadings, tmat=tmat)
        else:  # psych's kaiser(loadings, rotate = "Promax"): rows normalized, the identity
            h2 = np.sqrt(np.diag(loadings @ loadings.T))
            rotated, phi = _promax(loadings / h2[:, None])
            rotated = rotated * h2[:, None]
        return rotated, phi, np.linalg.lstsq(loadings, rotated, rcond=None)[0]
    if rotate in ("targetT", "TargetT"):
        result = gp.target_t(loadings, target, tmat=tmat)
    elif rotate == "TargetQ":  # psych::TargetQ: GPFoblq(maxit = 1000)
        result = gp.target_q(loadings, target[0], tmat=tmat, maxit=gp.PSYCH_MAXIT)
    elif rotate == "bifactor":
        result = gp.psych_bifactor(loadings, tmat=tmat)
    elif rotate == "biquartimin":
        result = gp.biquartimin(loadings, tmat=tmat)
    elif rotate == "varimin":
        result = gp.varimin(loadings)
    elif rotate == "cluster":
        rotated, rot_mat, phi = gp.target_rot(r_varimax(loadings)[0])
        return rotated, phi, rot_mat
    else:
        raise ValueError(f"Specified rotation not found: {rotate!r}")
    return result.loadings, result.phi, result.rot_mat


def _r_complexity(loadings):
    """psych's mean item complexity, with R's long double sum() and mean()."""
    squares = _ld.to_double(_ld.seq_sum(_ld.array((loadings ** 2).T), axis=0))
    fourths = _ld.to_double(_ld.seq_sum(_ld.array((loadings ** 4).T), axis=0))
    return _r_mean(np.asarray(squares) ** 2 / np.asarray(fourths))


def fa_rotations(loadings, rotate="oblimin", target=None, n_rotations=10, hyper=0.15, rng=None):
    """
    psych::faRotations(loadings, rotate, hyper, n.rotations, Target): rotates from n_rotations
    starts and keeps the one with the most loadings in the hyperplane, as psych::fa (n.rotations =
    20) and psych::principal (n.rotations > 1) do. The starts are qr.Q(qr(matrix(rnorm(k^2), k,
    k))), drawn from R's random numbers (pwf.set_seed(s) gives R's after set.seed(s)), the first
    replaced by the identity; all are drawn, whatever the rotation, so R's random state moves on by
    n_rotations k^2 normal numbers. Each start is rotated and sign-flipped; the best has the
    largest share of absolute loadings below hyper, then (psych's code) the position of the
    smallest mean item complexity among those tied, taken as an index of all starts. That start is
    rotated again, as psych does, without the Target: targetT, TargetT and targetQ fail there
    (psych's try() message and its warning "The requested transformaton failed, Promax was used
    instead ...") and leave the loadings unrotated, with rot.mat None and, for targetQ, the Phi of
    psych::Promax from the loop. targetQ fails in the loop too, where psych calls it without the
    Target, and Promax is used, with the same warning for every start.

    Parameters:
    loadings (numpy.ndarray): The unrotated loadings (p x k, k >= 2).
    rotate (str, optional): A rotation of psych::fa. Defaults to "oblimin", as psych.
    target (numpy.ndarray or list, optional): psych's Target, for "targetT" and "TargetT" (a
        matrix) and "TargetQ" (a list holding the matrix).
    n_rotations (int, optional): The number of starts. Defaults to 10, as psych.
    hyper (float, optional): The bound of the hyperplane count. Defaults to 0.15.
    rng (RRandom, optional): The generator. Defaults to pwf.get_rng().

    Returns:
    tuple: The rotated loadings (before psych's sign flip and ordering), Phi (None for an
    orthogonal rotation) and rot.mat (None when the rotation failed).

    Examples:
    >>> rng = np.random.default_rng(1)
    >>> unrotated = rng.normal(size=(9, 3)) * 0.3 + np.repeat(np.eye(3), 3, axis=0) * 0.5
    >>> import pwf
    >>> pwf.set_seed(1)
    >>> rotated, phi, rot_mat = fa_rotations(unrotated, "oblimin", n_rotations=5)
    >>> rotated.shape, phi.shape
    ((9, 3), (3, 3))
    """
    loadings = np.asarray(loadings, dtype=float)
    n_rotations = int(n_rotations)
    starts = _random_starts(loadings.shape[1], n_rotations, rng)
    known = rotate in ("varimax", "equamax", "Promax", "promax", "targetT", "TargetT", "TargetQ",
                       "bifactor", "biquartimin", "varimin", "cluster", "targetQ") \
        or rotate in _FA_ROTATIONS_ORTHOGONAL or rotate in _FA_ROTATIONS_OBLIQUE
    hyperplane, complexity = [], []
    phi = None
    for initial in starts:
        if not known:
            _r_message("Specified rotation not found, rotate='none' used")
            rotated, phi = loadings, None
        elif rotate == "targetQ":  # psych calls GPArotation's targetQ here without the Target
            _r_message(_TRY_ERRORS["targetQ"])
            _warnings.warn(_PROMAX_INSTEAD)
            rotated, phi = _promax(loadings)
        else:  # psych's loop calls TargetQ without Tmat: the identity
            start = None if rotate == "TargetQ" else initial
            rotated, phi, _ = _rotate_start(loadings, rotate, start, target)
        signs = np.sign(rotated.sum(axis=0))
        signs[signs == 0] = 1
        rotated = rotated * signs
        if phi is not None:
            phi = np.diag(signs) @ phi @ np.diag(signs)
        hyperplane.append(np.mean(np.abs(rotated) < hyper))
        complexity.append(_r_complexity(rotated))
    if not known:
        raise ValueError(f"object 'rot.mat' not found (psych's faRotations with "
                         f"rotate = {rotate!r})")
    hyperplane, complexity = np.array(hyperplane), np.array(complexity)
    best = np.flatnonzero(hyperplane == hyperplane.max())
    if len(best) > 1:
        # psych's which() of the tied starts gives positions among them, used as start numbers
        best = np.flatnonzero(complexity[best] == complexity[best].min())
    tmat = starts[best[0]]
    if rotate in ("targetT", "targetQ", "TargetT"):  # called again without the Target
        _r_message(_TRY_ERRORS[rotate])
        _warnings.warn(_PROMAX_INSTEAD)
        return loadings, phi, None
    # the orthogonal rotations keep the loop's Phi, which is None for them too
    return _rotate_start(loadings, rotate, tmat, target)


def _r_mean(x):
    """
    R's mean() of doubles (summary.c): the long double sum (_ldouble, added in order), divided, then
    refined by the mean of the deviations when finite.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return np.nan
    xl = _ld.array(x)
    total = _ld.seq_sum(xl) / x.size
    if np.isfinite(_ld.to_double(total)):
        total = total + _ld.seq_sum(xl - total) / x.size
    return float(_ld.to_double(total))


def r_harmonic_mean(x):
    """
    psych::harmonic.mean(x): 1 / mean(1 / x) with R's mean(), so that 30 equal numbers give 30 and not
    29.99999999999999 as scipy's hmean() does.

    Examples:
    >>> r_harmonic_mean(np.full(100, 30.0))
    30.0
    """
    x = np.asarray(x, dtype=float).ravel()
    with np.errstate(divide="ignore"):
        inverse = 1 / x
    inverse = inverse[~np.isnan(inverse)]  # na.rm = TRUE
    return 1 / _r_mean(inverse)


def _r_is_symmetric(values, tol):
    """R's isSymmetric(): square, and all.equal(x, t(x), tolerance = tol) (mean relative difference)."""
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        return False
    if not np.array_equal(np.isnan(values), np.isnan(values.T)):
        return False
    keep = ~np.isnan(values)
    target, current = values[keep], values.T[keep]
    if target.size == 0:
        return True
    scale = np.mean(np.abs(target))
    difference = np.mean(np.abs(target - current))
    return bool((difference / scale if np.isfinite(scale) and scale > tol else difference) < tol)


def is_matrix_input(data):
    """
    psych's test for a correlation or covariance matrix: !(isCorrelation(r) | isCovariance(r)) is false, that is a
    square, symmetric table (psych::isCovariance; a correlation matrix is one too).

    Parameters:
    data (pandas.DataFrame or numpy.ndarray): The input of fa() or principal().

    Returns:
    bool: True for a square symmetric table.

    Examples:
    >>> is_matrix_input(np.array([[1, .3], [.3, 1]]))
    True
    >>> is_matrix_input(np.random.normal(size=(10, 3)))
    False
    """
    values = np.asarray(data)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not np.issubdtype(values.dtype, np.number):
        return False
    tol = 10000 * np.finfo(float).eps if isinstance(data, pd.DataFrame) else 100 * np.finfo(float).eps
    return _r_is_symmetric(values.astype(float), tol)


def is_correlation(data):
    """
    psych::isCorrelation: a square, symmetric table with a product of the diagonal equal to 1 (all.equal) and all
    values between -1 and 1 (within 10000 * machine epsilon); a covariance matrix is not one.

    Parameters:
    data (pandas.DataFrame or numpy.ndarray): The table.

    Returns:
    bool: True for a correlation matrix.

    Examples:
    >>> is_correlation(np.array([[1, .3], [.3, 1]]))
    True
    >>> is_correlation(np.array([[2, .3], [.3, 1]]))
    False
    """
    if not is_matrix_input(data):
        return False
    values = np.asarray(data, dtype=float)
    tol = 10000 * np.finfo(float).eps
    product = np.prod(np.diag(values))
    difference = abs(product - 1)  # all.equal(prod(diag(x)), 1): relative to the target when it is not tiny
    if (difference / abs(product) if abs(product) > 1.5e-8 else difference) >= 1.5e-8:
        return False
    return bool(np.nanmin(values) >= -1 - tol and np.nanmax(values) <= 1 + tol)


def _cov2cor(matrix):
    """stats::cov2cor: the matrix divided by the standard deviations on both sides, with an exact unit diagonal."""
    scale = 1 / np.sqrt(np.diag(matrix))
    result = matrix * scale[:, None] * scale[None, :]
    np.fill_diagonal(result, 1.0)
    return result


# the argument names of psych::fa and psych::principal, in the order match.call() writes them
_R_NAMES = {"data": "r", "n_obs": "n.obs", "min_err": "min.err", "max_iter": "max.iter",
            "oblique_scores": "oblique.scores", "n_rotations": "n.rotations", "target": "Target",
            "grice": "Grice", "smc": "SMC", "np_obs": "np.obs", "n_iter": "n.iter"}
# Target goes through psych's ..., which match.call() writes after the formals
_FA_FORMALS = ("r", "nfactors", "n.obs", "n.iter", "rotate", "scores", "residuals", "SMC", "covar", "missing",
               "impute", "min.err", "max.iter", "symmetric", "warnings", "fm", "alpha", "p", "oblique.scores",
               "np.obs", "use", "cor", "correct", "weight", "n.rotations", "hyper", "smooth",
               "Grice", "Target")
_PRINCIPAL_FORMALS = ("r", "nfactors", "residuals", "rotate", "n.obs", "covar", "scores", "missing",
                      "impute", "oblique.scores", "method", "use", "cor", "correct", "weight",
                      "n.rotations", "hyper", "Target")


def _records_call(function, formals):
    """
    Decorator that gives the result the call psych would keep in model$Call: R's deparse() lines of
    function(r = <data>, nfactors = 2, ...) with the arguments the caller gave, in psych's order. The data
    is written by the name it has in the calling code ("df" when it has none, as the other call texts of
    pwf); rwf's call_to_string() then turns the lines into the text of the call sheet.
    """
    def decorate(function_):
        signature = inspect.signature(function_)

        @functools.wraps(function_)
        def wrapper(*args, **kwargs):
            result = function_(*args, **kwargs)
            caller = sys._getframe(1)

            def name_of(value):
                frame = caller
                while frame is not None:
                    found = [k for k, v in {**frame.f_globals, **frame.f_locals}.items()
                             if v is value and not k.startswith("_")]
                    if found:
                        return found[0]
                    frame = frame.f_back
                return "df"

            def text(value):
                if isinstance(value, (pd.DataFrame, np.ndarray)):
                    return name_of(value)
                if isinstance(value, str):
                    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
                if isinstance(value, (list, tuple)) and not value:  # R's logical(0)
                    return "logical(0)"
                if isinstance(value, (list, tuple)) and all(np.ndim(v) == 0 for v in value):
                    # a vector, as R's c(TRUE, FALSE)
                    return "c(" + ", ".join(text(v) for v in value) + ")"
                if isinstance(value, (list, tuple)):  # TargetQ's list(<matrix>)
                    return "list(" + ", ".join(text(v) for v in value) + ")"
                if value is pd.NA:
                    return "NA"
                if isinstance(value, (float, np.floating)) and np.isnan(value):
                    return "NaN"
                return r_label(value)

            given = {_R_NAMES.get(k, k): v for k, v in signature.bind(*args, **kwargs).arguments.items()
                     if v is not None}
            result.Call = r_deparse_call(function, [(k, text(given[k])) for k in formals if k in given])
            return result
        return wrapper
    return decorate


def _fa_nfactors(nfactors):
    """
    The number of factors psych::fa fits for its nfactors: psych's fac takes the columns
    1:nfactors, so a number that is not whole gives its whole part (2.5 is 2) and a text is read
    as a number ("2" is 2; R's 1:"abc" warns "NAs introduced by coercion" and stops), while it
    keeps nfactors as given in model$factors. Below 1 a number stops, as in psych (0, FALSE and
    0.5: "non-conformable arguments", -1: "only 0's may be mixed with negative subscripts");
    between 1 and 2 a number that is not whole fails in psych's rotations, which pwf does not
    copy.

    Parameters:
    nfactors (int, float, bool or str): psych's nfactors.

    Returns:
    int: The number of factors.

    Examples:
    >>> _fa_nfactors(2.5), _fa_nfactors("3"), _fa_nfactors(True)
    (2, 3, 1)
    """
    if isinstance(nfactors, (bool, np.bool_)):
        number = float(nfactors)
    elif isinstance(nfactors, str):
        try:
            number = float(nfactors)
        except ValueError:
            _warnings.warn("NAs introduced by coercion")
            raise ValueError("NA/NaN argument") from None
    else:
        number = float(nfactors)
    if number <= -1:  # psych's 1:nf has negative and positive subscripts
        raise ValueError("only 0's may be mixed with negative subscripts")
    if number < 1:
        raise ValueError("non-conformable arguments")
    if number.is_integer():
        return int(number)
    if number < 2:
        raise NotImplementedError(f"nfactors = {nfactors!r} is not ported (psych fits one factor "
                                  "and then fails in its rotations)")
    return int(np.floor(number))


def _r_at_most(value, n):
    """R's value <= n for psych's nfactors <= n: a text is compared as text ("2" <= "10" is false).

    Parameters:
    value (int, float or str): The number of factors as given.
    n (int): The number of variables.

    Returns:
    bool: True when R finds value <= n.

    Examples:
    >>> _r_at_most("2", 10)
    False
    """
    if isinstance(value, str):
        return value <= str(n)
    return float(value) <= n


# R's cor(use = ...), matched as R's pmatch() does
_R_USE = ("all.obs", "complete.obs", "pairwise.complete.obs", "everything", "na.or.complete")


def _r_cor(data, use="pairwise", method="pearson"):
    """
    R's cor(data, use, method) for psych::fa's cor = "cor", "spearman" and "kendall": pairwise
    ("pairwise.complete.obs", psych's default), the complete cases ("complete.obs",
    "na.or.complete"), "everything" (NA for a variable with missing values) or "all.obs" (R's
    error when a value is missing).

    Parameters:
    data (pandas.DataFrame): The raw data.
    use (str, optional): R's use, or the start of one. Defaults to "pairwise".
    method (str, optional): "pearson", "spearman" or "kendall". Defaults to "pearson".

    Returns:
    numpy.ndarray: The correlation matrix.

    Examples:
    >>> df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [2.0, 1.0, 4.0, 3.0]})
    >>> float(_r_cor(df, use="complete")[0, 1])
    0.6546536707079772
    """
    matches = [value for value in _R_USE if value.startswith(use)]
    if len(matches) != 1:
        raise ValueError("invalid 'use' argument")
    use = matches[0]
    if use == "all.obs" and data.isna().any().any():
        raise ValueError("missing observations in cov/cor")
    if use in ("complete.obs", "na.or.complete"):
        data = data.dropna()
    r = data.corr(method=method).to_numpy().copy()  # writable, for the NA of "everything"
    if use == "everything":  # NA for every pair with a missing value
        missing = data.isna().any().to_numpy()
        r[missing, :] = np.nan
        r[:, missing] = np.nan
    return r


class FAResult:
    """Result of fa() or principal(): psych's main elements, with Python attribute names."""


@_records_call("psych::fa", _FA_FORMALS)
def fa(data, nfactors=1, rotate="oblimin", fm="minres", alpha=0.1, oblique_scores=False, min_err=0.001, max_iter=50,
       warnings=True, n_obs=None, scores="regression", missing=False, impute="none", n_rotations=20,
       grice=False, target=None, hyper=0.15, smc=True, smooth=True, np_obs=None, n_iter=1, p=0.05,
       residuals=False, use="pairwise", cor="cor"):
    """
    Exploratory factor analysis, as psych::fa(data, nfactors, rotate, fm,
    oblique.scores, min.err, max.iter, warnings, n.obs, scores, missing, impute, n.rotations,
    Grice, Target, hyper, SMC, smooth, np.obs, n.iter, p, residuals, use, cor).

    Parameters:
    data (pandas.DataFrame or numpy.ndarray): Raw data (correlations are computed pairwise), or a correlation or
        covariance matrix: psych's test is a square symmetric table (see is_matrix_input()), so a data frame
        that happens to be square and symmetric is taken as a matrix too. A covariance matrix is turned into a
        correlation matrix, as psych does. An array has no variable names: V1, V2, ... are used.
    nfactors (int, optional): Number of factors. Defaults to 1. As psych, which fits the factors
        1:nfactors, a number that is not whole fits its whole part (2.5 fits 2 factors) and a text
        is read as a number ("2"); the result keeps nfactors as given (factors). A text is compared
        as text where psych compares it with the number of variables ("2" <= "10" is false: psych's
        message that too many factors were requested, and "pa" and "alpha" start from 1s instead
        of the SMCs), and fm = "ml" stops with a text (R's "non-numeric argument to binary
        operator"). A text of 2 or more that sorts before "1" ("02") stops as in psych, whose
        nfactors > 1 is then false. Numbers below 1 stop as in psych; between 1 and 2 they are not
        ported.
    rotate (str, optional): "oblimin" (default), "none", "varimax", "Varimax",
        "quartimax", "bentlerT", "geominT", "equamax", "promax", "Promax",
        "quartimin", "simplimax", "geominQ", "bentlerQ", "targetT", "TargetT", "targetQ",
        "TargetQ" (these four need target; "targetQ" runs without one, or with one of another
        shape, falling back on Promax as in psych), "bifactor", "biquartimin" (3 or more factors),
        "varimin" or "cluster", as psych. psych's placeholders "specialT" and "specialQ" are not
        ported. As psych, other names print "Specified rotation not found, rotate='none' used" and
        leave the loadings unrotated; with n_rotations > 1 they print it once per start and then
        stop with R's "object 'rot.mat' not found".
    fm (str, optional): "minres" (default, as psych), "ml", "uls", "ols",
        "wls", "gls", "minchi", "old.min", "pa" or "alpha". "mle", "MLE" and "ML" mean "ml"; an unknown method is
        minres, with psych's message.
    alpha (float, optional): 1 minus the RMSEA confidence level. Defaults to 0.1.
    oblique_scores (bool, optional): psych's oblique.scores: True bases the
        score weights on the pattern loadings alone (R^-1 F), False (psych's
        default) on the structure (R^-1 F Phi). Defaults to False.
    min_err (float, optional): Convergence criterion of "pa" and "alpha". Defaults to 0.001.
    max_iter (int, optional): Iteration limit of "pa" and "alpha". Defaults to 50.
    warnings (bool, optional): psych's warnings: its "maximum iteration
        exceeded" and SMC messages. Defaults to True.
    n_obs (int, optional): psych's n.obs: the number of cases a correlation matrix comes from; ignored for raw
        data (the number of rows). Without it a matrix gives n_obs NaN, as psych's NA: the fit statistics that
        need it (STATISTIC, RMSEA, TLI, CFI, BIC, SABIC) are None, PVAL, EBIC and ESABIC are NaN, and
        model_loadings() and the functions that need the number of cases stop, as rwf's do.
    scores (str, optional): psych's scores, the factor score method: "regression" (default, also
        "Thurstone"), "tenBerge", "Anderson", "Bartlett", "Harman", "components" or "none" (see
        _factor_scores.py). As in psych, "components" stops for a raw data frame (R's x %*% w needs
        a matrix) unless missing is True; a numpy array works.
    missing (bool, optional): psych's missing: with raw data, score the cases with missing values
        after imputing them (the median, or the mean with impute="mean"). Defaults to False.
    impute (str, optional): "none" (default), "median" or "mean"; with missing=True, anything but
        "mean" imputes the median, and anything but "none" scores the items present
        (psych:::factorScoresSapa).
    n_rotations (int, optional): psych's n.rotations. Above 1 (and with more than one factor)
        psych rotates from n_rotations starts, the identity and random orthogonal matrices from
        R's random numbers, and keeps the one with the most loadings in the hyperplane, then the
        lowest complexity; pwf draws the same starts (fa_rotations(); pwf.set_seed() sets them).
        Copied from psych: "targetT", "TargetT" and "targetQ" fail in the last rotation (psych
        calls it without the Target) and leave the loadings unrotated, with psych's warning "The
        requested transformaton failed, Promax was used instead ...", and "targetQ" fails at
        every start too (Promax instead). Defaults to 20, as psych.
    grice (bool, optional): psych's Grice: R2 by Grice's (2001) formula. Defaults to False.
    target (numpy.ndarray or list, optional): psych's Target (passed on through ...) for the target
        rotations: a loadings-shaped matrix (NaN cells are free for "targetT" and "targetQ"); for
        "TargetQ" a list holding the matrix, as the installed GPArotation needs (a bare matrix
        fails, as in R). Rotations that take no Target ignore it, except "equamax", "promax",
        "biquartimin", "varimin", "cluster" and (n_rotations = 1) "bifactor", where psych stops with
        "unused argument (Target = ...)" (TypeError). "TargetQ" is psych's own function, which
        stops after 1000 iterations (GPArotation's "targetQ" after 2000), with GPArotation's
        warning "Convergence not obtained in GPFoblq. 1000 iterations used. ...".
    hyper (float, optional): psych's hyper: the bound below which an absolute loading is in the
        hyperplane. It chooses among the random starts (n_rotations > 1) and gives hyperplane.
        Defaults to 0.15, as psych.
    smc (bool or array-like, optional): psych's SMC: True (default, None too) starts "pa" and
        "alpha" from the squared multiple correlations, False from 1s; a vector of numbers is
        their start, and for the other methods the upper bound of the uniquenesses (the largest
        of it and 1) and the start of "ml" (1 minus it) and "ols" (itself), as psych.
    smooth (bool, optional): psych's smooth: the objective, the null model, R2 and r_scores
        come from the smoothed correlations (psych's cor.smooth). Defaults to True.
    np_obs (array-like, optional): psych's np.obs, the numbers of cases of each pair of variables
        of a correlation matrix: without n_obs, n_obs is their largest; the residual statistics
        (chi, rms, EBIC, ...) weight each residual by its count, and "minchi" can be used. psych
        counts the pairs of raw data itself, so for raw data it is ignored.
    n_iter (int, optional): psych's n.iter: above 1 psych bootstraps confidence intervals of the
        loadings, which is not ported (NotImplementedError); for a correlation matrix without
        n_obs psych stops first ("You must specify the number of subjects ..."). Defaults to 1.
    p (float, optional): psych's p, the probability of those intervals (unused with n_iter 1).
        Defaults to 0.05.
    residuals (bool, optional): psych's residuals, which has no effect in psych (its result
        always has the residuals). Defaults to False.
    use (str, optional): psych's use, R's cor(use = ...) of raw data: "pairwise" (default),
        "complete", "everything", "all.obs" or "na.or.complete" (or the start of one). The counts
        of pairs stay pairwise, as psych's.
    cor (str, optional): psych's cor for raw data: "cor" (default, Pearson), "spearman" or
        "kendall". psych's others ("cov", "tet", "poly", "mixed", "wtd", "Yuleb", "YuleQ",
        "YuleY", ...) are not ported (NotImplementedError).

    Returns:
    FAResult: loadings (pattern), Structure, Phi (None for one factor or an
    orthogonal rotation), residual, model, communality, uniquenesses, RMSEA
    (Series: RMSEA, lower, upper, confidence), rms, CFI, TLI, STATISTIC, dof,
    objective, null_chisq, null_dof, n_obs (NaN for a matrix without n_obs), rot_mat (psych's
    rot.mat: the rotation matrix before the sign flip and ordering; None without a rotation),
    hyperplane (the number of absolute loadings below hyper: a Series by factor, a number for
    nfactors 1),
    method (scores), weights, scores, R2_scores (R2 of factor.scores), R2 and r_scores (psych's
    factor.stats), Call (the lines psych's
    model$Call would deparse to, for call_to_string()). For a matrix, np_obs and scores are None. Factors are ordered by the
    variance they explain, as in psych, and labeled by method (ML1, MR1,
    PA1, ...; X1, X2, ... for "ols", whose columns psych leaves unnamed, as
    rwf's tables show them) in that order. psych's labels of the same columns depend on R's random
    number state (after set.seed(1) they are pwf's; set.seed(2) gives ML1,
    ML3, ML2): the values and column order are the same. communalities is
    psych's: 1 minus the optimized uniquenesses, or for "pa" and "alpha" the
    sum of the final communality estimates (one number, as psych).

    Examples:
    >>> from pwf.datasets import load_dataset
    >>> df_ocean = load_dataset("ocean")
    >>> model = fa(df_ocean[["E1", "E2", "E3", "E4", "E5"]], nfactors=1)
    >>> model.loadings
    >>> fa(df_ocean[["E1", "E2", "E3", "N1", "N2", "N3"]], nfactors=2, fm="pa", rotate="varimax").loadings
    >>> fa(df_ocean[["E1", "E2", "E3", "E4", "E5"]].corr(), nfactors=1, n_obs=len(df_ocean)).n_obs
    """
    fm = _FM_ALIASES.get(fm, fm)
    given_nfactors = nfactors  # psych keeps it as given in model$factors
    if is_correlation(data) and n_obs is None and n_iter > 1:  # psych::fa, before fac
        raise ValueError("You must specify the number of subjects if giving a correlation matrix "
                         "and doing confidence intervals")
    if n_iter > 1:
        raise NotImplementedError("n_iter > 1 (psych's bootstrapped confidence intervals) is not "
                                  "ported")
    matrix_input = is_matrix_input(data)
    if matrix_input and fm == "minchi" and np_obs is None:
        _r_message("factor method minchi does not make sense unless we know the sample size, minres used instead")
        fm = "minres"
    if fm == "minrank":
        raise NotImplementedError('fm = "minrank" is not ported (psych\'s glb.algebraic needs the Rcsdp solver)')
    if fm not in _FM_METHODS:
        _r_message("factor method not specified correctly, minimum residual (unweighted least squares  used")
        fm = "minres"
    data_frame_input = isinstance(data, pd.DataFrame)
    if matrix_input and not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(np.asarray(data), columns=[f"V{i + 1}" for i in range(np.asarray(data).shape[1])])
    data = pd.DataFrame(data).apply(pd.to_numeric, errors="coerce")
    names = list(data.columns)
    if matrix_input:
        # psych: the counts of pairs np.obs as given (NULL), n.obs as given (NA, or the largest
        # count), cov2cor() of the matrix
        given_matrix = data.to_numpy(dtype=float)
        r = _cov2cor(given_matrix)
        np_obs = None if np_obs is None else np.asarray(np_obs, dtype=float)
        if np_obs is not None and np_obs.ndim == 0:  # R recycles one number over the pairs
            np_obs = np.full(r.shape, float(np_obs))
        if n_obs is None and np_obs is not None:
            n_obs = np.max(np_obs)
        n_obs = np.nan if n_obs is None else float(n_obs)
    else:
        # psych scores x.matrix: the data, with missing = TRUE the matrix of the data with its
        # missing values imputed (the mean for impute = "mean", else the median); the correlations
        # stay those of the data
        x_matrix = data
        if missing:
            values = data.to_numpy(dtype=float).copy()
            rows, cols = np.where(np.isnan(values))
            fill = np.nanmean(values, axis=0) if impute == "mean" else np.nanmedian(values, axis=0)
            values[rows, cols] = fill[cols]
            x_matrix = pd.DataFrame(values, index=data.index, columns=names)
        if cor not in ("cor", "spearman", "kendall"):
            raise NotImplementedError(f'cor = "{cor}" is not ported')
        r = _r_cor(data, use=use, method="pearson" if cor == "cor" else cor)
        # psych counts the pairs of every two variables (used for rms) and takes n.obs as the number of rows
        mask = data.notna().to_numpy().astype(float)
        np_obs = mask.T @ mask
        n_obs = len(data)
    if np.isnan(r).any():
        raise ValueError("I am sorry: missing values (NAs) in the correlation matrix do not allow me to continue.\n"
                         "Please drop those variables and try again.")
    n = r.shape[0]

    e_values = np.linalg.eigvalsh(r)[::-1]
    # psych: if (SMC) if (nfactors <= n), whatever fm is, before it reads nfactors as a number
    smc = True if smc is None else smc
    smc_logical = isinstance(smc, (bool, np.bool_))
    smc_diagonal = smc_logical and bool(smc) and _r_at_most(given_nfactors, n)
    if smc_logical and smc and not smc_diagonal and warnings:
        _r_message("In fa, too many factors requested for this number of variables to use SMC for "
                   "communality estimates, 1s are used instead")
    nfactors = _fa_nfactors(given_nfactors)
    if fm == "ml" and isinstance(given_nfactors, str):  # psych's FAfn: - nf + nrow(S)
        raise ValueError("non-numeric argument to binary operator")
    # other names than psych's: _rotate() prints psych's "Specified rotation not found" and leaves
    # the loadings unrotated, or with n_rotations > 1 prints it once per start and then stops
    if nfactors > 1 and rotate != "none" and rotate in _NOT_PORTED:
        raise NotImplementedError(f'rotate = "{rotate}" is not ported')
    # psych: diag(r.mat) <- smc(r), whatever fm is (its messages too), 1 for SMC = FALSE, or SMC
    smc_values = _smc(r, messages=True) if smc_diagonal else None
    if fm in ("pa", "alpha"):
        r_mat = r.copy()
        if smc_diagonal:
            np.fill_diagonal(r_mat, smc_values)
        elif smc_logical and not smc:
            np.fill_diagonal(r_mat, 1.0)
        elif not smc_logical:
            np.fill_diagonal(r_mat, np.asarray(smc, dtype=float))
        iterate = _principal_axis if fm == "pa" else _alpha_factoring
        loadings, values, communalities = iterate(r, r_mat, nfactors, min_err, max_iter, warnings)
    else:
        nf_given = None if isinstance(given_nfactors, str) else float(given_nfactors)
        psi, loadings = _fit(r, nfactors, fm, np_obs, nf_given=nf_given,
                             smc_given=None if smc_logical else smc)
        communalities = pd.Series(1 - psi, index=names)
        reduced = r.copy()
        np.fill_diagonal(reduced, np.diag(loadings @ loadings.T))
        values = np.linalg.eigvalsh(reduced)[::-1]
    if isinstance(given_nfactors, str) and nfactors > 1 and not given_nfactors > "1":
        # psych's if (nfactors > 1) compares a text as text: "02" > "1" is false, so psych names
        # the two columns "MR1"
        raise ValueError("length of 'dimnames' [2] not equal to array extent")
    if nfactors > 1:
        signs = np.sign(loadings.sum(axis=0))
        signs[signs == 0] = 1
        loadings = loadings * signs
    elif loadings.sum() < 0:
        loadings = -loadings
    loadings = np.where(loadings == 0, 1e-15, loadings)
    unrotated_model = loadings @ loadings.T
    phi = rot_mat = None
    if nfactors > 1 and rotate != "none":
        loadings, phi, rot_mat = _rotate(loadings, rotate, target=target, n_rotations=n_rotations,
                                         hyper=hyper)
    signs = np.sign(loadings.sum(axis=0))
    signs[signs == 0] = 1
    loadings = loadings * signs
    if phi is not None:
        phi = np.diag(signs) @ phi @ np.diag(signs)
    columns = [f"{_FM_PREFIX[fm]}{i + 1}" for i in range(nfactors)]
    if nfactors > 1:
        variance = np.diag(loadings.T @ loadings) if phi is None else np.diag(phi @ loadings.T @ loadings)
        order = np.argsort(-variance, kind="stable")
        loadings, columns = loadings[:, order], [columns[i] for i in order]
        if phi is not None:
            phi = phi[np.ix_(order, order)]
    if fm == "ols":  # unnamed in psych (its sign flip by %*% drops "MR1"): data.frame() numbers them in order
        columns = [f"X{i + 1}" for i in range(nfactors)]

    out = FAResult()
    out.loadings = pd.DataFrame(loadings, index=names, columns=columns)
    out.Phi = None if phi is None else pd.DataFrame(phi, index=columns, columns=columns)
    model = unrotated_model
    out.model = pd.DataFrame(model, index=names, columns=names)
    out.Structure = pd.DataFrame(loadings @ (np.eye(nfactors) if phi is None else phi), index=names, columns=columns)
    out.communality = pd.Series(np.diag(model), index=names)
    out.uniquenesses = pd.Series(np.diag(r - model), index=names)
    out.r = pd.DataFrame(r, index=names, columns=names)
    out.n_obs = n_obs
    out.np_obs = None if np_obs is None else pd.DataFrame(np_obs, index=names, columns=names)
    out.factors = given_nfactors
    # psych: colSums(abs(loadings) < hyper), or the sum for nfactors 1
    below = np.abs(loadings) < hyper
    out.hyperplane = (pd.Series(below.sum(axis=0), index=columns) if nfactors != 1
                      else int(below.sum()))
    out.fm = fm
    out.rotation = rotate
    out.values = values
    out.e_values = e_values
    out.communalities = communalities
    out.rot_mat = rot_mat
    # psych's factor.stats works from the rotated loadings and Phi
    phi_model = np.eye(nfactors) if phi is None else phi
    smoothed = _factor_stats(out, r, loadings @ phi_model @ loadings.T, nfactors, n_obs, np_obs,
                             alpha, smooth=smooth)
    if np.max(out.communality) > 1:  # psych warns after factor.stats (and its smoothing warning)
        _warnings.warn("An ultra-Heywood case was detected.  Examine the results carefully")
    out.complexity = pd.Series((loadings ** 2).sum(axis=1) ** 2 / (loadings ** 4).sum(axis=1), index=names)

    # psych's factor.stats: R2 (Grice's with Grice = TRUE) and r.scores, from the smoothed
    # correlations and the regression weights Pinv(r) F Phi; fa keeps these two, its weights and
    # scores come from factor.scores
    phi_stats = np.eye(nfactors) if phi is None else phi
    w_stats = _pinv(smoothed) @ loadings @ phi_stats  # psych::Pinv
    r2 = _fsi(loadings, phi_stats, smoothed, grice)
    r2[np.abs(r2) > 1] = 0.999
    if np.prod(r2[~np.isnan(r2)]) < 0:  # psych's rule for a singular weights matrix
        r2[r2 <= 0] = np.nan
    out.R2 = r2
    out.r_scores = pd.DataFrame(_cov2cor(w_stats.T @ smoothed @ w_stats), index=columns,
                                columns=columns)

    # factor scores of psych::factor.scores(x.matrix, loadings, Phi, method = scores, missing,
    # impute, Grice), with Phi = NULL for oblique.scores = TRUE. For a matrix input it solves with
    # the matrix as it came (the correlation or covariance matrix) and there are no cases to score
    if scores == "components" and not matrix_input and data_frame_input and not missing:
        raise TypeError("requires numeric/complex matrix/vector arguments (psych::factor.scores' "
                        "x %*% w with a data frame: pass a numpy array, or missing=True)")
    fs = factor_scores(given_matrix if matrix_input else x_matrix,
                       pd.DataFrame(loadings, index=names, columns=columns),
                       phi=None if oblique_scores else phi, method=scores, missing=missing,
                       impute=impute, grice=grice)
    out.method = scores
    out.weights = None
    if fs.weights is not None:
        out.weights = pd.DataFrame(np.asarray(fs.weights), index=names, columns=columns)
    out.scores = None
    if fs.scores is not None:
        out.scores = pd.DataFrame(np.asarray(fs.scores), index=data.index, columns=columns)
    out.R2_scores = np.nan if fs.weights is None else fs.R2

    phi_matrix = np.eye(nfactors) if phi is None else phi
    variance = np.diag(phi_matrix @ loadings.T @ loadings) if nfactors > 1 else np.array([np.sum(loadings ** 2)])
    total = np.sum(out.communality + out.uniquenesses)
    rows = {"SS loadings": variance, "Proportion Var": variance / total}
    if nfactors > 1:
        rows.update({"Cumulative Var": np.cumsum(variance / total), "Proportion Explained": variance / variance.sum(),
                     "Cumulative Proportion": np.cumsum(variance / variance.sum())})
    out.Vaccounted = pd.DataFrame(rows, index=columns).T
    return out


def _stats_promax(x, m=4):
    """stats::promax: varimax, then the power target; returns the loadings and the rotation matrix."""
    rotated, rotmat = r_varimax(x)
    q = rotated * np.abs(rotated) ** (m - 1)
    u = np.linalg.lstsq(rotated, q, rcond=None)[0]  # lm.fit(x, Q)$coefficients
    d = np.diag(np.linalg.inv(u.T @ u))
    u = u @ np.diag(np.sqrt(d))
    return rotated @ u, rotmat @ u


# psych::principal's first list (components RC1, ...; its "varimax" | "varimax" leaves "Varimax"
# out) and its second (TC1, ...); TargetQ is in neither, so psych does not rotate it
_PRINCIPAL_ORTHOGONAL = ("varimax", "quartimax", "bentlerT", "geominT", "equamax", "Promax",
                         "promax", "targetT", "TargetT", "bifactor", "varimin", "cluster",
                         "biquartimin")
_PRINCIPAL_OBLIQUE = ("oblimin", "quartimin", "simplimax", "geominQ", "bentlerQ", "targetQ")
# psych::principal passes its ... (the Target) to these, which take no Target
_PRINCIPAL_NO_TARGET = ("equamax", "promax", "bifactor", "varimin", "cluster", "biquartimin")
_R_TRUE_STRINGS = ("T", "True", "TRUE", "true")
_R_FALSE_STRINGS = ("F", "False", "FALSE", "false")


def _r_logical_parts(value):
    """
    The R vector a Python argument stands for, as R's tests of a condition see it: its type ("NULL",
    "logical", "numeric", "character" or "list"), its length and its first element as R's
    asLogical() reads it (True, False or None for NA). None is R's NULL, pd.NA a logical NA, a float
    NaN a numeric NA, a dict an R list; lists, tuples and arrays are vectors.

    Parameters:
    value: The argument.

    Returns:
    tuple: type, length and the first element as a logical.

    Examples:
    >>> _r_logical_parts("TRUE")
    ('character', 1, True)
    """
    if value is None:
        return "NULL", 0, None
    if isinstance(value, dict):
        return "list", len(value), None
    items = list(np.ravel(np.asarray(value, dtype=object))) if np.ndim(value) else [value]
    if not items:
        return "logical", 0, None
    first = items[0]
    if all(isinstance(item, str) for item in items):
        logical = True if first in _R_TRUE_STRINGS else False if first in _R_FALSE_STRINGS else None
        return "character", len(items), logical
    if first is pd.NA:
        return "logical", len(items), None
    if isinstance(first, (bool, np.bool_)):
        return "logical", len(items), bool(first)
    if isinstance(first, (int, float, np.integer, np.floating)):
        return "numeric", len(items), None if np.isnan(first) else bool(first != 0)
    return "list", len(items), None


def _r_if(value):
    """
    R's test of if (value) (asLogicalNoNA): True or False, or R's error for a vector of another
    length, a missing value or a value that is not logical.

    Parameters:
    value: The condition (see _r_logical_parts()).

    Returns:
    bool: The condition.

    Examples:
    >>> _r_if(1)
    True
    """
    kind, length, logical = _r_logical_parts(value)
    if length > 1:
        raise ValueError("the condition has length > 1")
    if length == 0:
        raise ValueError("argument is of length zero")
    if logical is None:
        raise ValueError("missing value where TRUE/FALSE needed" if kind == "logical"
                         else "argument is not interpretable as logical")
    return logical


def _r_test(value, test):
    """
    R's comparison of an argument with a value, element by element (as nfactors > 0 or rotate !=
    "none"), for _r_if(): an empty list for NULL or an empty vector, pd.NA for a missing element
    (pd.NA or a float NaN, R's NA).

    Parameters:
    value: The argument: None, a value or a list of values.
    test (callable): The comparison of one element that is not missing.

    Returns:
    bool, pd.NA or list: The result, a list for a vector of another length than one.

    Examples:
    >>> _r_test([2, 3], lambda v: v > 0)
    [True, True]
    """
    if value is None:
        return []
    items = list(np.ravel(np.asarray(value, dtype=object))) if np.ndim(value) else [value]
    results = [pd.NA if item is pd.NA or (isinstance(item, (float, np.floating)) and np.isnan(item))
               else bool(test(item)) for item in items]
    return results[0] if len(results) == 1 else results


def _r_and_operand(value, operand):
    """
    One operand of R's x && y (R 4.3 and later): True, False or None (NA), or R's error for a
    value that is not a logical or numeric vector or that is longer than one.

    Parameters:
    value: The operand (see _r_logical_parts()).
    operand (str): "x" or "y", for R's message.

    Returns:
    bool or None: The operand as a logical; None for NA and for a vector of length zero.

    Examples:
    >>> _r_and_operand(0, "x")
    False
    """
    kind, length, logical = _r_logical_parts(value)
    if kind in ("NULL", "character", "list"):
        raise ValueError(f"invalid '{operand}' type in 'x && y'")
    if length > 1:
        raise ValueError(f"'length = {length}' in coercion to 'logical(1)'")
    return logical


def _r_n_obs(n_obs):
    """
    psych::factor.stats' reading of the n.obs of a correlation matrix: a number, NaN for R's NA
    (None, pd.NA or a float NaN), or R's error for a value that is not a number or a logical (a
    text or an R list, a dict) or a vector of another length than one.

    Parameters:
    n_obs: The number of cases (see _r_logical_parts()).

    Returns:
    float: The number of cases; NaN when it is missing.

    Examples:
    >>> _r_n_obs(True)
    1.0
    """
    if n_obs is None:
        return np.nan
    kind, length, _ = _r_logical_parts(n_obs)
    if kind in ("character", "list"):
        raise ValueError("non-numeric argument to binary operator")
    if length == 0:
        raise ValueError("argument is of length zero")
    if length > 1:
        raise ValueError("the condition has length > 1")
    value = np.ravel(np.asarray(n_obs, dtype=object))[0] if np.ndim(n_obs) else n_obs
    return np.nan if value is pd.NA else float(value)


@_records_call("psych::principal", _PRINCIPAL_FORMALS)
def principal(data, nfactors=1, rotate="varimax", n_obs=None, scores=True, oblique_scores=True,
              n_rotations=1, target=None, hyper=0.15, missing=False, impute="median",
              residuals=False, method="regression"):
    """
    Principal components analysis, as psych::principal(data, nfactors, rotate, n.obs, scores,
    oblique.scores, n.rotations, hyper, missing, impute, residuals, method, Target):
    the eigen decomposition of the correlation matrix, the loadings of the first nfactors components
    (communalities from the unrotated ones), the rotation, and psych's fit statistics. rwf's EFA functions take its
    result as they take fa()'s. Like psych's, the result has no model, fm, method, e_values, RMSEA, TLI, CFI, BIC,
    SABIC, EBIC, ESABIC, crms, nh or np_obs (None).

    Parameters:
    data (pandas.DataFrame or numpy.ndarray): Raw data (correlations are computed pairwise), or a correlation or
        covariance matrix (see fa()).
    nfactors (int, optional): Number of components; 0 or less means all; more than the variables
        stops with R's "subscript out of bounds". As psych's loadings[, 1:nfactors], a number that
        is not whole keeps 1:nfactors components (2.5 gives 2), and a text such as "2" is that
        number (psych compares it with 0 and 1 as text). Defaults to 1.
    rotate (str, optional): "varimax" (psych's default and stats::varimax), "none", "quartimax",
        "bentlerT", "geominT", "equamax", "Promax", "promax" (stats::promax here, unlike fa()),
        "oblimin", "quartimin", "simplimax", "geominQ", "bentlerQ", "targetT", "TargetT" and
        "targetQ" (towards target; "targetQ" without one falls back on Promax, as psych),
        "bifactor" and "biquartimin" (3 or more components), "varimin" or "cluster". As psych,
        "Varimax", "TargetQ" and unknown names are not rotated (with its message, components PC1,
        PC2, ...); the components are RC1, ... after an orthogonal rotation and TC1, ... after an
        oblique one. psych's placeholders "specialT" and "specialQ" are not ported.
    n_obs (int, optional): Number of cases of a matrix; ignored for raw data. Without it n_obs is NaN (see fa()).
        As psych's factor.stats reads it, a text, a dict or a vector of another length than one
        stops with R's error, such as "non-numeric argument to binary operator" for n_obs="100".
    scores (bool, optional): Compute the component scores of raw data. Defaults to True.
    oblique_scores (bool, optional): Structure = loadings @ Phi for an oblique rotation. Defaults to True.
        As psych tests them (if (scores) for raw data, then scores && raw, and !is.null(Phi) &&
        oblique.scores), scores and oblique_scores must be one logical value or number: other values
        stop with R's errors, such as "argument is not interpretable as logical" for scores="foo".
    n_rotations (int, optional): psych's n.rotations: above 1 psych rotates from that many random
        starts (see fa_rotations()), without the Target, as psych: "targetT", "TargetT" and
        "TargetQ" then stop after drawing the starts, and unknown names after the rotations.
        Defaults to 1, as psych.
    target (numpy.ndarray, optional): psych's Target (passed on through ...) for "targetT",
        "TargetT" and "targetQ": a loadings-shaped matrix. As psych, "equamax", "promax",
        "bifactor", "varimin", "cluster" and "biquartimin" stop with "unused argument (Target =
        ...)" (TypeError); the other rotations ignore it.
    hyper (float, optional): psych's hyper: with n_rotations > 1, the bound of the hyperplane
        count that chooses among the random starts. Defaults to 0.15, as psych.
    missing (bool, optional): psych's missing: score the cases of raw data with missing values
        after imputing them (the median, or the mean with impute="mean"); the correlations stay
        those of the data. Defaults to False.
    impute (str, optional): "median" (default, as psych) or "mean", with missing=True.
    residuals (bool, optional): psych's residuals, which changes nothing in psych (the result
        always has the residuals). Defaults to False.
    method (str, optional): psych's method, which psych::principal does not use. Defaults to
        "regression".

    Returns:
    FAResult: values (the eigenvalues of the correlation matrix), loadings, Structure, Phi, communality (of the
    unrotated components), uniquenesses, complexity, residual, r, Vaccounted, weights, scores (raw data only), n_obs,
    rms, fit, fit_off, objective, dof, chi, EPVAL, STATISTIC, PVAL, R2, r_scores, rot_mat (psych's
    rot.mat, None without a rotation), rotation, factors, Call.

    Examples:
    >>> from pwf.datasets import load_dataset
    >>> df_ocean = load_dataset("ocean")
    >>> model = principal(df_ocean[["E1", "E2", "E3", "N1", "N2", "N3"]], nfactors=2,
    ...                   rotate="varimax")
    >>> model.loadings
    """
    matrix_input = is_matrix_input(data)
    if not matrix_input:
        _r_if(scores)  # psych: if (scores) first, for raw data only
    if matrix_input and not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(np.asarray(data), columns=[f"V{i + 1}" for i in range(np.asarray(data).shape[1])])
    data = pd.DataFrame(data).apply(pd.to_numeric, errors="coerce")
    names = list(data.columns)
    if matrix_input:
        r = _cov2cor(data.to_numpy(dtype=float))  # n_obs is read later, as psych's factor.stats
    else:
        r = data.corr().to_numpy()
        n_obs = len(data)
    if np.isnan(r).any():
        raise ValueError("I am sorry: missing values (NAs) in the correlation matrix do not allow me to continue.\n"
                         "Please drop those variables and try again.")
    n = r.shape[0]
    values, vectors = _r_eigen(r)
    eigenvalues = values.copy()
    values = np.where(values < np.finfo(float).eps, np.finfo(float).eps, values)
    loadings = vectors * np.sqrt(values)
    # psych: if (nfactors > 0), which compares a text as text (R's "2" > "0")
    if _r_if(_r_test(nfactors, lambda v: str(v) > "0" if isinstance(v, str) else v > 0)):
        if (isinstance(nfactors, (bool, np.bool_, float, np.floating))
                and float(nfactors).is_integer()):
            nfactors = int(nfactors)  # R's numbers: TRUE is 1, 2.0 is 2
        elif isinstance(nfactors, (str, float, np.floating)):
            # psych: loadings[, 1:nfactors] keeps 1:2.5 (1, 2) components; then nfactors > 1
            # with one component left (1 < nfactors < 2) is rowSums() of a vector
            try:
                number = float(nfactors)
            except ValueError:  # R: 1:"abc" is 1:NA, with a warning, and stops
                _warnings.warn("NAs introduced by coercion")
                raise ValueError("NA/NaN argument") from None
            more_than_one = nfactors > "1" if isinstance(nfactors, str) else nfactors > 1
            nfactors = int(np.floor(number)) if number >= 1 else 1
            if more_than_one and nfactors == 1:
                raise ValueError("'x' must be an array of at least two dimensions")
        if nfactors > n:  # psych: loadings[, 1:nfactors]
            raise ValueError("subscript out of bounds")
        loadings = loadings[:, :nfactors]
    else:
        nfactors = n
    communalities = np.sum(loadings ** 2, axis=1)
    uniquenesses = np.diag(r) - communalities
    if nfactors > 1:
        signs = np.sign(loadings.sum(axis=0))
        signs[signs == 0] = 1
        loadings = loadings * signs
    elif loadings.sum() < 0:
        loadings = -loadings
    columns = [f"PC{i + 1}" for i in range(nfactors)]
    phi = rot_mat = None
    # psych: if (rotate != "none"), whatever nfactors is
    if _r_if(_r_test(rotate, lambda v: not isinstance(v, str) or v != "none")) and nfactors > 1:
        if rotate in _NOT_PORTED:
            raise NotImplementedError(f'rotate = "{rotate}" is not ported')
        if n_rotations > 1:  # psych's faRotations, which gets no Target from principal
            oblique = rotate in _PRINCIPAL_OBLIQUE
            columns = [f"{'TC' if oblique else 'RC'}{i + 1}" for i in range(nfactors)]
            if rotate in ("TargetQ", "targetT", "TargetT"):  # psych draws the starts, then the
                _random_starts(nfactors, int(n_rotations))  # first start's rotation has no Target
                raise ValueError("argument Target must be specified." if rotate == "TargetQ"
                                 else "Argument 'Target' must be specified.")
            if rotate in _GP_ROTATIONS:
                rotation = rotate_psych(loadings, rotate, n_rotations=n_rotations, hyper=hyper)
                loadings, phi, rot_mat = rotation.loadings, rotation.phi, rotation.rot_mat
            else:
                loadings, phi, rot_mat = fa_rotations(loadings, rotate, n_rotations=n_rotations,
                                                      hyper=hyper)
        elif target is not None and rotate in _PRINCIPAL_NO_TARGET:
            raise TypeError(f'unused argument (Target = ...): psych::principal(rotate = '
                            f'"{rotate}") does not take a Target')
        elif rotate in _PRINCIPAL_ORTHOGONAL:
            columns = [f"RC{i + 1}" for i in range(nfactors)]
            if rotate == "varimax":
                loadings, rot_mat = r_varimax(loadings)
            elif rotate == "promax":  # stats::promax, then Phi from the rotation matrix
                loadings, rot_mat = _stats_promax(loadings)
                inverse = np.linalg.inv(rot_mat)
                phi = _cov2cor(inverse @ inverse.T)
            elif rotate in ("targetT", "TargetT") and target is None:
                raise ValueError("Argument 'Target' must be specified.")
            else:  # the Target only reaches the target rotations
                with_target = rotate in ("targetT", "TargetT")
                loadings, phi, rot_mat = _rotate(loadings, rotate, n_rotations=1,
                                                 target=target if with_target else None)
        elif rotate in _PRINCIPAL_OBLIQUE:
            columns = [f"TC{i + 1}" for i in range(nfactors)]
            # targetQ without a usable Target: rotate_psych() prints psych's try() error, then Promax
            loadings, phi, rot_mat = _rotate(loadings, rotate, n_rotations=1,
                                             target=target if rotate == "targetQ" else None)
        else:
            _r_message("Specified rotation not found, rotate='none' used")
    if nfactors > 1:  # psych orders by the sum of squares of the rotated loadings, whatever Phi is
        order = np.argsort(-np.diag(loadings.T @ loadings), kind="stable")
        loadings, columns = loadings[:, order], [columns[i] for i in order]
        if phi is not None:
            phi = phi[np.ix_(order, order)]
    signs = np.sign(loadings.sum(axis=0))
    signs[signs == 0] = 1
    loadings = loadings * signs
    if phi is not None:
        phi = np.diag(signs) @ phi @ np.diag(signs)
    phi_matrix = np.eye(nfactors) if phi is None else phi
    if phi is None:
        variance = np.sum(loadings ** 2, axis=0)
    else:
        variance = np.diag(phi_matrix @ loadings.T @ loadings)
    total = np.sum(communalities + uniquenesses)
    rows = {"SS loadings": variance, "Proportion Var": variance / total}
    if nfactors > 1:
        rows.update({"Cumulative Var": np.cumsum(variance / total), "Proportion Explained": variance / variance.sum(),
                     "Cumulative Proportion": np.cumsum(variance / variance.sum())})

    out = FAResult()
    out.loadings = pd.DataFrame(loadings, index=names, columns=columns)
    out.Phi = None if phi is None else pd.DataFrame(phi, index=columns, columns=columns)
    if matrix_input:  # psych: factor.stats(r, loadings, Phi, n.obs) comes before oblique.scores
        n_obs = _r_n_obs(n_obs)
    oblique = False
    if phi is not None:  # psych: if (!is.null(Phi) && oblique.scores)
        oblique = _r_and_operand(oblique_scores, "y")
        if oblique is None:
            raise ValueError("missing value where TRUE/FALSE needed")
    structure = loadings @ phi if oblique else loadings
    out.Structure = pd.DataFrame(structure, index=names, columns=columns)
    out.r = pd.DataFrame(r, index=names, columns=names)
    out.values = eigenvalues
    out.rotation = rotate
    out.n_obs = n_obs
    out.factors = nfactors
    out.communality = pd.Series(communalities, index=names)
    out.uniquenesses = pd.Series(uniquenesses, index=names)
    out.Vaccounted = pd.DataFrame(rows, index=columns).T
    out.rot_mat = rot_mat  # psych's rot.mat: before the ordering and the sign flip
    # psych: factor.stats(r, loadings, Phi, n.obs, fm = "pc") without counts of pairs, and none of its nh, crms,
    # EBIC, ESABIC, RMSEA, TLI, CFI, BIC and SABIC are copied into the result
    smoothed = _factor_stats(out, r, loadings @ phi_matrix @ loadings.T, nfactors, n_obs, None,
                             0.05)
    out.complexity = pd.Series((loadings ** 2).sum(axis=1) ** 2 / (loadings ** 4).sum(axis=1), index=names)
    out.R2 = score_adequacy(loadings, phi, principal_components=True)
    # psych's factor.stats r.scores: regression weights Pinv(r) F Phi on the smoothed correlations
    w_stats = _pinv(smoothed) @ loadings @ phi_matrix
    out.r_scores = pd.DataFrame(_cov2cor(w_stats.T @ smoothed @ w_stats), index=columns,
                                columns=columns)
    f = loadings if phi is None else loadings @ phi
    out.weights = pd.DataFrame(np.linalg.pinv(r) @ f, index=names, columns=columns)
    out.scores = None
    raw_scores = _r_and_operand(scores, "x")  # psych: if (scores && raw)
    if raw_scores is not False and matrix_input:
        raw_scores = False
    if raw_scores is None:
        raise ValueError("missing value where TRUE/FALSE needed")
    if raw_scores:
        try:  # psych: try(solve(r, Structure)), and the Structure when R's solve() stops
            weights = _r_solve(r, structure)
        except np.linalg.LinAlgError:
            _warnings.warn("The matrix is not positive semi-definite, scores found from Structure "
                           "loadings")
            weights = structure
        out.weights = pd.DataFrame(weights, index=names, columns=columns)
        x_matrix = data
        if _r_if(missing):  # psych: x.matrix with its missing values imputed
            values = data.to_numpy(dtype=float).copy()
            rows, cols = np.where(np.isnan(values))
            fill = np.nanmean(values, axis=0) if impute == "mean" else np.nanmedian(values, axis=0)
            values[rows, cols] = fill[cols]
            x_matrix = pd.DataFrame(values, index=data.index, columns=names)
        standardized = (x_matrix - x_matrix.mean()) / x_matrix.std(ddof=1)
        out.scores = pd.DataFrame(standardized.to_numpy() @ out.weights.to_numpy(), columns=columns,
                                  index=data.index)
    out.fm = out.method = out.e_values = out.model = out.np_obs = None
    out.RMSEA = out.TLI = out.CFI = out.BIC = out.SABIC = out.EBIC = out.ESABIC = out.crms = out.nh = None
    out.null_chisq = None
    return out


def score_adequacy(loadings, phi=None, principal_components=False):
    """
    psych's R2 of the factor scores with the factors (psych:::fsi, as factor.stats uses it): the diagonal of
    pinv(L) L with L = [f Phi, diag(sqrt(1 - rowSums(f^2)))] and f the pattern loadings. A value above 1 becomes
    .999; for a factor analysis (not principal components), when the product is negative, the values at or
    below 0 become NaN as psych's NA.

    Parameters:
    loadings (numpy.ndarray): The pattern loadings.
    phi (numpy.ndarray, optional): The factor correlations (None for uncorrelated factors).
    principal_components (bool, optional): psych's factor.stats(fm = "pc") of principal(), which skips the
        singular-weights rule. Defaults to False.

    Returns:
    numpy.ndarray: R2 of each factor.

    Examples:
    >>> score_adequacy(np.array([[.8, .1], [.7, .2], [.1, .9], [.2, .6]]))
    """
    f = np.asarray(loadings, dtype=float)
    h2 = np.minimum((f ** 2).sum(axis=1), 1)
    fr = f if phi is None else f @ np.asarray(phi, dtype=float)
    big = np.hstack([fr, np.diag(np.sqrt(1 - h2))])
    r2 = np.diag(np.linalg.pinv(big) @ big)[:f.shape[1]].copy()
    r2[np.abs(r2) > 1] = 0.999
    if not principal_components and np.prod(r2[~np.isnan(r2)]) < 0:
        r2[r2 <= 0] = np.nan
    return r2


def fa_values(r, fm="minres", nfactors=1, smc=True):
    """
    The eigenvalues psych::fa keeps in its "values" element, for a correlation matrix and an unrotated
    solution: those of the correlation matrix with the communalities of the fit in its diagonal.
    psych::fa.parallel takes them from fa(r, nfactors, rotate = "none", fm, SMC = smc).

    Parameters:
    r (numpy.ndarray): Correlation matrix.
    fm (str, optional): Extraction method of fa(). "minchi" is minres, as psych for a matrix without
        a number of cases. Defaults to "minres".
    nfactors (int, optional): Number of factors. Defaults to 1.
    smc (bool, optional): psych's SMC: False starts "pa" and "alpha" from ones, not from the squared
        multiple correlations; the other methods do not use it. Defaults to True.

    Returns:
    numpy.ndarray: The eigenvalues, largest first.

    Examples:
    >>> fa_values(r=np.corrcoef(np.random.normal(size=(100, 4)), rowvar=False), fm="minres")
    """
    r = np.array(r, dtype=float)
    fm = _FM_ALIASES.get(fm, fm)
    if fm == "minchi":
        fm = "minres"
    if fm not in _FM_METHODS or fm == "minrank":
        raise NotImplementedError(f'fm = "{fm}" is not ported')
    n = r.shape[0]
    if fm in ("pa", "alpha"):
        r_mat = r.copy()
        if smc and nfactors <= n:
            np.fill_diagonal(r_mat, _smc(r))
        elif not smc:
            np.fill_diagonal(r_mat, 1)
        iterate = _principal_axis if fm == "pa" else _alpha_factoring
        return iterate(r, r_mat, nfactors, 0.001, 50, False)[1]
    psi, loadings = _fit(r, nfactors, fm, np.ones((n, n)))
    reduced = r.copy()
    np.fill_diagonal(reduced, np.diag(loadings @ loadings.T))
    return np.linalg.eigvalsh(reduced)[::-1]


@np.errstate(divide="ignore", invalid="ignore")
def _factor_stats(out, r, model, nfactors, n_obs, np_obs, alpha, smooth=True):
    """
    psych:::fa.stats (factor.stats) of a solution of any method: model is the reproduced correlation matrix
    (the diagonal is ignored). With np_obs (the counts of pairs of raw data) the residual statistics weight each
    residual by its count and use the harmonic mean of the counts; without it (a matrix) they use n_obs. A
    missing n_obs (NaN) leaves STATISTIC, RMSEA, TLI, CFI, BIC, SABIC and null_chisq as None (psych's NULL),
    PVAL, chi, EPVAL, EBIC and ESABIC as NaN. As in R, a division by zero (n_obs of 1 or less)
    gives Inf or NaN, not an error. As psych, the objective and the null model come from the
    smoothed correlations (cor.smooth, unless smooth is False); when a determinant is 0 (more
    variables than cases, say) they are the sums of the squared residuals and correlations, with
    psych's messages. Returns the smoothed correlations, which psych smooths again (unchanged) for
    R2 and r.scores.
    """
    n = r.shape[0]
    n_obs = np.nan if n_obs is None else np.float64(n_obs)  # numpy's x / 0 is Inf or NaN, as R's
    known = not np.isnan(n_obs)
    residual = r - model
    out.residual = pd.DataFrame(residual, index=out.loadings.index, columns=out.loadings.index)
    dof = n * (n - 1) / 2 - n * nfactors + nfactors * (nfactors - 1) / 2
    out.dof = dof
    r2 = np.sum(r * r)
    rstar2 = np.sum(residual * residual)
    off = residual.copy()
    np.fill_diagonal(off, 0)
    if np_obs is None:
        rstar_off = np.sum(off ** 2) / 2
        r2_off = r2 - np.trace(r)
        harmonic = n_obs
        out.rms = np.sqrt(rstar_off / (n * (n - 1)))
        chi = rstar_off * n_obs
        crms_scale = 2 * dof
    else:
        rstar_off = np.sum(off ** 2 * np_obs)
        r2_weighted = r * r * np_obs
        r2_off = np.sum(r2_weighted) - np.trace(r2_weighted)
        harmonic = r_harmonic_mean(np_obs)
        out.rms = np.sqrt(rstar_off / (harmonic * n * (n - 1)))
        chi = rstar_off / 2
        crms_scale = 2 * harmonic * dof
    out.chi, out.nh = chi, harmonic
    if dof > 0:
        out.EPVAL = stats.chi2.sf(chi, dof) if not np.isnan(chi) else np.nan
        out.crms = np.sqrt(rstar_off / crms_scale)
        out.EBIC = chi - dof * np.log(harmonic)
        out.ESABIC = chi - dof * np.log((harmonic + 2) / 24)
    else:
        out.EPVAL = out.crms = out.EBIC = out.ESABIC = np.nan
    out.fit = 1 - rstar2 / r2
    out.fit_off = 1 - rstar_off / r2_off
    fitted = model.copy()
    np.fill_diagonal(fitted, np.diag(r))
    smoothed = _cor_smooth(r) if smooth else r  # psych: if (smooth) r <- cor.smooth(r)
    try:  # R's solve() also stops for a computationally singular model (rcond below eps)
        m_inv_r = _r_solve(fitted, smoothed)
    except np.linalg.LinAlgError:
        _warnings.warn("the model inverse times the r matrix is singular, replaced with Identity "
                       "matrix which means fits are wrong")
        m_inv_r = np.eye(n)
    determinant = np.linalg.det(m_inv_r)
    if determinant < 0:  # R's log() of a negative number: NaN, with a warning
        _warnings.warn("NaNs produced")
    with np.errstate(invalid="ignore", divide="ignore"):
        objective = np.trace(m_inv_r) - np.log(determinant) - n
    if np.isinf(objective):  # a determinant of 0 (or Inf), as for more variables than cases
        objective = rstar2
        _r_message("The determinant of the smoothed correlation was zero.\nThis means the "
                   "objective function is not defined.\nChi square is based upon observed "
                   "residuals.")
    out.objective = objective
    with np.errstate(divide="ignore"):
        f0 = np.trace(smoothed) - np.log(np.linalg.det(smoothed)) - n
    if np.isinf(f0):
        f0 = r2
        _r_message("The determinant of the smoothed correlation was zero.\nThis means the "
                   "objective function is not defined for the null model either.\nThe Chi square "
                   "is thus based upon observed correlations.")
    out.null_model = f0
    out.null_dof = n * (n - 1) / 2
    out.RMSEA = out.TLI = out.CFI = out.BIC = out.SABIC = out.STATISTIC = out.null_chisq = None
    out.PVAL = np.nan
    if not known:
        return smoothed
    nm = (n_obs - 1) - (2 * n + 5) / 6 - (2 * nfactors) / 3
    raw_chisq = objective * nm  # psych's chisq: only STATISTIC is set to 0 when it is negative
    chisq = max(raw_chisq, 0)
    out.STATISTIC = chisq
    out.PVAL = stats.chi2.sf(chisq, dof) if dof > 0 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):  # R's Fm / 0 is Inf or NaN
        mm = np.float64(objective) / np.float64(dof)
    m0 = f0 * 2 / (n * (n - 1))
    out.null_chisq = f0 * ((n_obs - 1) - (2 * n + 5) / 6)
    out.TLI = (m0 - mm) / (m0 - 1 / nm)
    out.CFI = (np.float64(max(out.null_chisq - out.null_dof, 0) - max(raw_chisq - dof, 0))
               / np.float64(max(out.null_chisq - out.null_dof, 0)))
    # psych reports no RMSEA, BIC and SABIC for a model without degrees of freedom or with a NaN
    # objective
    if dof > 0 and not np.isnan(objective):
        rmsea = np.sqrt(max(raw_chisq / (dof * n_obs) - 1 / (n_obs - 1), 0))
        tail = alpha / 2
        bound = max(n_obs, raw_chisq) + 2 * n_obs

        def ncp_root(probability):
            # uniroot(..., c(0, max)) with R's default tol; psych's try() turns a failure into NA
            try:
                return r_uniroot(lambda x: (stats.ncx2.cdf(chisq, dof, x) if x > 0 else stats.chi2.cdf(chisq, dof))
                                 - probability, 0, bound)
            except ValueError:
                return np.nan

        upper = np.sqrt(ncp_root(tail) / (n_obs - 1) / dof) if stats.chi2.cdf(chisq, dof) > tail else 0.0
        if np.isnan(upper) and rmsea <= 0:
            upper = 0.0
        lower = np.sqrt(ncp_root(1 - tail) / (n_obs - 1) / dof) if stats.chi2.cdf(chisq, dof) > 1 - tail else 0.0
        if not np.isnan(upper) and upper < rmsea:
            upper = np.nan
        if not np.isnan(lower) and lower > rmsea:
            lower = np.nan
        out.RMSEA = pd.Series({"RMSEA": rmsea, "lower": lower, "upper": upper, "confidence": 1 - alpha})
        out.BIC = raw_chisq - dof * np.log(n_obs)
        out.SABIC = raw_chisq - dof * np.log((n_obs + 2) / 24)
    return smoothed


def fa_sort(loadings):
    """psych::fa.sort: items grouped by their largest absolute loading, largest first within a factor."""
    values = np.asarray(loadings, dtype=float)
    cluster = np.argmax(np.abs(values), axis=1)
    order = np.argsort(cluster, kind="stable")
    sorted_clusters = cluster[order]
    result = []
    first = 0
    for block, factor in enumerate(sorted(set(cluster))):
        members = order[sorted_clusters == factor]
        column = block  # psych indexes the column by the block number
        within = np.argsort(-np.abs(values[members, column]), kind="stable")
        result.extend(members[within])
        first += len(members)
    return loadings.iloc[result] if isinstance(loadings, pd.DataFrame) else values[result]


_CRITICAL_SAMPLES = np.array([50, 60, 70, 85, 100, 120, 150, 200, 250, 350], dtype=float)
_CRITICAL_LOADINGS = np.array([.75, .70, .65, .60, .55, .50, .45, .40, .35, .30])


def critical_loading(n):
    """rwf::compute_critical_loading: the row of the largest tabled sample size that n reaches (at least the
    first); NaN stays NaN. The one copy of the rule, used by glm_efa.compute_critical_loading too."""
    n = np.atleast_1d(np.asarray(n, dtype=float))
    rows = np.maximum(1, np.searchsorted(_CRITICAL_SAMPLES, n, side="right"))
    return np.where(np.isnan(n), np.nan, _CRITICAL_LOADINGS[rows - 1])


def model_loadings(model, cut=None, matrix_type="pattern", sort=True):
    """
    Loadings rounded to 2 decimals, sorted like psych::fa.sort, with values below cut NA
    (port of rwf::model_loadings for fa() and principal() results).

    Parameters:
    model (FAResult): Result of fa() or principal().
    cut (float, optional): Smallest absolute loading shown. By default the critical loading for
        the sample size, as rwf (it stops when the model has no number of cases).
    matrix_type (str, optional): "pattern" (default), "structure" or "all".
    sort (bool, optional): Sort the items. Defaults to True.

    Returns:
    pandas.DataFrame: Columns Matrix, variable and one per factor (numbers; NA below cut, as rwf).
    """
    if cut is None:
        n_obs = getattr(model, "n_obs", None)
        if n_obs is None or pd.isna(n_obs):  # a matrix without n_obs: psych's NA
            raise ValueError("the model has no number of observations: give cut")
        cut = float(critical_loading(n_obs)[0])

    def table(matrix, label):
        rounded = matrix.apply(lambda column: column.map(lambda v: r_round(v, 2)))  # R's round()
        if sort:
            rounded = fa_sort(rounded)
        # rwf: loadings below the cut are NA, so the table stays numeric
        numbers = rounded.mask(rounded.abs() < cut)
        return pd.concat([pd.DataFrame({"Matrix": label, "variable": rounded.index}),
                          numbers.reset_index(drop=True)], axis=1)

    pattern, structure = table(model.loadings, "Pattern"), table(model.Structure, "Structure")
    if matrix_type == "pattern":
        return pattern
    if matrix_type == "structure":
        return structure
    return pd.concat([pattern, structure], ignore_index=True)


def _r_text(value):
    """as.character() of a number rounded to 2 decimals: 0.8 -> "0.8", -0.76 -> "-0.76"."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text
