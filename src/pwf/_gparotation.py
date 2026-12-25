"""
The rotations of psych::fa and psych::principal that _efa.py's own engine does not offer. fa() and
principal() use them, with one start or, with n_rotations > 1, from psych's random starts
(_efa.fa_rotations()).

psych rotates with GPArotation (Bernaards & Jennrich's gradient projection algorithm) and with a few functions
of its own. _efa.py ports the criteria of oblimin, quartimin, geomin, bentler, simplimax, varimax, quartimax and cf.
This module adds, with the same Barzilai-Borwein step rule as GPArotation::GPForth and GPFoblq (2026.8-2):

- the target rotations: GPArotation's targetT and targetQ (rotate = "targetT", "TargetT" and "targetQ"), psych's
  TargetQ (rotate = "TargetQ") and GPArotation's partially specified target pstT and pstQ (psych does not pass
  these two to GPArotation, they are here because the criterion is the same family);
- psych's bifactor (orthogonal) and biquartimin (oblique), whose criterion is psych's own vgQ.bimin, and
  GPArotation's bifactorT and bifactorQ, which are the same criterion;
- varimin (psych::varimin, GPArotation's vgQ.varimin);
- rotate = "cluster": stats::varimax followed by psych::target.rot (a least squares rotation to the cluster
  structure that factor2cluster finds).

The drivers gp_forth() and gp_foblq() take the criterion as a function and return what GPArotation returns: the
loadings, the rotation matrix Th, Phi, the criterion value, the iteration count and whether it converged.
rotate_psych() applies one psych rotation value to unrotated loadings the way psych::fa does, with one start
(n.rotations = 1) or the best of n_rotations random starts, and returns the loadings, Phi and rot.mat.

psych's rotate = "specialT" and "specialQ" are placeholders (psych says "A dummy function that can be replaced"):
they fail in psych whatever the data, so they fail here too.
"""
import warnings as _warnings
from dataclasses import dataclass, field

import numpy as np

try:
    from ._rcompat import r_number, r_round
except ImportError:  # the repo's modules are also run as plain scripts (see _efa.py)
    from _rcompat import r_number, r_round


def _efa():
    """_efa.py, imported when needed: _efa.py will import this module for fa(), so it cannot be imported at the top."""
    try:
        from . import _efa as module
    except ImportError:  # the repo's modules are also run as plain scripts (see _efa.py)
        import _efa as module
    return module


ROTATE_VALUES = ("targetT", "TargetT", "targetQ", "TargetQ", "bifactor", "biquartimin", "varimin", "cluster")
ORTHOGONAL_VALUES = ("targetT", "TargetT", "bifactor", "varimin")
OBLIQUE_VALUES = ("targetQ", "TargetQ", "biquartimin", "cluster")
PLACEHOLDER_VALUES = ("specialT", "specialQ")
# psych's own wrappers (bifactor, biquartimin, varimin, equamax, TargetQ) call GPForth/GPFoblq
# with maxit = 1000, the GPArotation functions (targetT, targetQ, bifactorT, ...) with 2000
PSYCH_MAXIT = 1000


def convergence_warning(function, maxit, s, eps, phi=None):
    """
    GPArotation's warning (2026.8.2, algorithm "bb") when GPForth or GPFoblq stops after maxit
    iterations without converging: the last s (signif(s, 4)) and, for GPFoblq, a diagnostic
    instead of the suggestion when a factor correlation is above .85 in absolute value.

    Args:
        function (str): "GPForth" or "GPFoblq".
        maxit (int): the maximum number of iterations.
        s (float): the norm of the projected gradient where the rotation stopped.
        eps (float): the convergence tolerance.
        phi (np.ndarray, optional): GPFoblq's factor correlations T'T.

    Examples:
        >>> import warnings
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     convergence_warning("GPForth", 1000, 0.000588123, 1e-5)
        >>> str(caught[0].message).splitlines()[1]
        'Algorithm stopped at s = 0.0005881 (target eps = 1e-05).'
    """
    gap = f"Algorithm stopped at s = {r_number(float(f'{s:.4g}'))} (target eps = {r_number(eps)})."
    head = f"Convergence not obtained in {function}. {r_number(maxit)} iterations used.\n{gap}\n"
    if function == "GPForth":
        _warnings.warn(head + "Consider: increase maxit, increase fwindow, or try algorithm = "
                       '"cayley".')
        return
    max_cor = np.max(np.abs(phi[np.tril_indices_from(phi, -1)]))
    if max_cor > 0.85:
        _warnings.warn(head + f"DIAGNOSTIC: Extreme factor correlations detected (Max = "
                       f"{r_number(r_round(max_cor, 3))}).\nThis almost always indicates factor "
                       "over-extraction. Try reducing the number of extracted factors.")
    else:
        _warnings.warn(head + "Consider: increase maxit or increase fwindow.")


@dataclass
class GPResult:
    """What GPArotation::GPForth and GPFoblq return, for the parts pwf needs.

    Attributes:
        loadings (np.ndarray): rotated loadings (times the normalizing weights again when normalize was used).
        th (np.ndarray): GPArotation's Th, the rotation matrix T of the algorithm (L = A T for orthogonal
            rotations, L = A (T')^-1 for oblique ones).
        phi (np.ndarray or None): factor correlations T'T; None for orthogonal rotations.
        f (float): the criterion at the last row of GPArotation's Table (res$Table[nrow(res$Table), 2]).
        iterations (int): GPArotation's iter: the number of steps taken (maxit when it did not converge).
        convergence (bool): whether the projected gradient norm s fell below eps.
        table (np.ndarray): GPArotation's Table: iter, f, log10(s), alpha for every iteration.
    """
    loadings: np.ndarray
    th: np.ndarray
    phi: np.ndarray = None
    f: float = np.nan
    iterations: int = 0
    convergence: bool = False
    table: np.ndarray = field(default=None, repr=False)

    @property
    def rot_mat(self):
        """psych's rot.mat: t(solve(Th))."""
        return np.linalg.inv(self.th).T


@dataclass
class PsychRotation:
    """One psych rotation: the loadings, Phi (None for orthogonal rotations) and rot.mat (None when psych has none)."""
    loadings: np.ndarray
    phi: np.ndarray
    rot_mat: np.ndarray
    result: GPResult = None


# criteria: each returns the value f and the gradient Gq, like GPArotation's vgQ.* functions
def vgq_target(loadings, target):
    """GPArotation::vgQ.target: sum of squared differences from a target; NA cells of the target are free."""
    difference = loadings - target
    gradient = 2 * difference
    gradient[np.isnan(gradient)] = 0
    return np.nansum(difference ** 2), gradient


def _r_elementwise(operation, x, y, names):
    """
    R's x * y or x - y (operation) as GPArotation's vgQ.pst computes them. Two matrices must have
    the same dimensions, else R stops with "non-conformable arrays" (pwf adds the dimensions, as
    _non_conformable() does). A vector runs down the columns of a matrix and may not be longer
    than it; two vectors run to the longer length. As R, a length that is not a multiple of the
    shorter one gives a warning, and a vector of length zero gives a vector of length zero.

    Parameters:
    operation (callable): np.multiply or np.subtract.
    x, y (array-like): A matrix (2-D) or a vector (a number or 1-D).
    names (tuple of str): The names of x and y in GPArotation's code, for the message.

    Returns:
    numpy.ndarray: The matrix, or the vector when both are vectors.

    Examples:
    >>> _r_elementwise(np.multiply, np.ones((2, 2)), [1, 2], ("W", "Target"))
    array([[1., 1.],
           [2., 2.]])
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim == 2 and y.ndim == 2:
        if x.shape != y.shape:
            expression = f"{names[0]} {_SYMBOLS[operation]} {names[1]}"
            sizes = (f"{names[0]} is {x.shape[0]} x {x.shape[1]}, "
                     f"{names[1]} {y.shape[0]} x {y.shape[1]}")
            raise ValueError(f"non-conformable arrays (GPArotation's {expression}: {sizes})")
        return operation(x, y)
    if (x.ndim < 2 and x.size == 0) or (y.ndim < 2 and y.size == 0):
        return np.zeros(0)  # R: matrix(1, 4, 2) * numeric(0) is numeric(0)
    if x.ndim == 2 or y.ndim == 2:
        matrix, vector = (x, y) if x.ndim == 2 else (y, x)
        if vector.size > matrix.size:
            raise ValueError(f"dims [product {matrix.size}] do not match the length of object "
                             f"[{vector.size}]")
        shape = matrix.shape
    else:
        shape = (max(x.size, y.size),) if x.size and y.size else (0,)
    n = int(np.prod(shape))
    if n and (n % max(x.size, 1) or n % max(y.size, 1)):
        _warnings.warn("longer object length is not a multiple of shorter object length")
    x, y = (np.resize(v.ravel(order="F"), n).reshape(shape, order="F") for v in (x, y))
    return operation(x, y)


_SYMBOLS = {np.multiply: "*", np.subtract: "-"}


def vgq_pst(loadings, w, target):
    """
    GPArotation::vgQ.pst: partially specified target, only the cells with weight W are fitted. As
    GPArotation's Btilde <- W * Target and W * L - Btilde, W and Target must be matrices of the
    loadings' shape, or vectors that R recycles down their columns. A W or Target of length zero
    stops with R's "non-conformable arguments". R computes W * L - Btilde twice, for Gq and for f,
    so a recycling warning of that expression comes twice, as here.
    """
    btilde = _r_elementwise(np.multiply, w, target, ("W", "Target"))
    for _ in range(2):  # R: Gq = 2 * (W * L - Btilde), then f = sum((W * L - Btilde)^2)
        fitted = _r_elementwise(np.multiply, w, loadings, ("W", "L"))
        weighted = _r_elementwise(np.subtract, fitted, btilde, ("W * L", "Btilde"))
    if weighted.size == 0:  # R: Gq is numeric(0); GPForth's crossprod(A, Gq) stops (GPFoblq's %*%)
        raise ValueError("non-conformable arguments")
    return np.sum(weighted ** 2), 2 * weighted


def vgq_bimin(loadings):
    """
    psych's vgQ.bimin (what psych::bifactor and psych::biquartimin rotate with): the quartimin criterion of
    every column except the first, which is the general factor. Equal in value to GPArotation's vgQ.bifactor.
    """
    k = loadings.shape[1] - 1
    squared = loadings[:, 1:] ** 2
    cross = squared @ (np.ones((k, k)) - np.eye(k))
    gradient = np.zeros_like(loadings)
    gradient[:, 1:] = 4 * loadings[:, 1:] * cross
    return np.sum(squared * cross), gradient


def vgq_varimin(loadings):
    """GPArotation::vgQ.varimin: the varimax criterion with the opposite sign (it minimizes the variance)."""
    centred = loadings ** 2 - (loadings ** 2).mean(axis=0)
    return np.sum(centred ** 2) / 4, loadings * centred


def _kaiser_weights(a, normalize):
    """GPArotation::NormalizingWeight for normalize = TRUE: the row norms (never below machine epsilon)."""
    if not normalize:
        return None
    return np.maximum(np.sqrt(np.sum(a ** 2, axis=1)), np.finfo(float).eps)[:, None]


def _inverse(t):
    """GPFoblq's safe_inverse: solve(), or a pseudo-inverse with sqrt(eps) tolerance when T is singular."""
    try:
        return np.linalg.inv(t)
    except np.linalg.LinAlgError:
        u, d, vt = np.linalg.svd(t)
        inverse_d = np.where(d > np.sqrt(np.finfo(float).eps), 1 / np.where(d > 0, d, 1), 0)
        return vt.T @ np.diag(inverse_d) @ u.T


def gp_forth(a, criterion, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10, **criterion_args):
    """
    GPArotation::GPForth(A, Tmat, normalize, eps, maxit, method, methodArgs, algorithm = "bb", fwindow):
    orthogonal gradient projection rotation with Barzilai-Borwein steps.

    Args:
        a (np.ndarray): unrotated loadings (p x k).
        criterion (callable): returns (f, Gq) for loadings L, called as criterion(L, **criterion_args).
        tmat (np.ndarray, optional): the starting rotation matrix (default: the identity).
        normalize (bool, optional): Kaiser normalization (rows divided by their norm, restored at the end).
        eps (float, optional): convergence tolerance for the norm of the projected gradient.
        maxit (int, optional): maximum number of iterations (GPArotation's default is 2000).
        fwindow (int, optional): how many past criterion values the line search compares with (10).

    Returns:
        GPResult: loadings, th, f, iterations, convergence and the iteration table (phi is None).

    Examples:
        >>> a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
        >>> result = gp_forth(a, vgq_varimin)
        >>> result.convergence
        True
    """
    a = np.asarray(a, dtype=float)
    if a.shape[1] < 2:
        raise ValueError("Rotation does not make sense for single-factor models.")
    weights = _kaiser_weights(a, normalize)
    if weights is not None:
        a = a / weights
    t = np.eye(a.shape[1]) if tmat is None else np.array(tmat, dtype=float)
    alpha = 1.0
    t_prev = gp_prev = None
    loadings = a @ t
    f, gq = criterion(loadings, **criterion_args)
    g = a.T @ gq
    # R: VgQt <- do.call(vgQfun, ...) at the same L, so the criterion's warnings come twice here too
    criterion(loadings, **criterion_args)
    rows = []
    s = np.inf
    iteration = 0
    for iteration in range(maxit + 1):
        m = t.T @ g
        gp = g - t @ ((m + m.T) / 2)
        s = np.sqrt(np.sum(gp ** 2))
        with np.errstate(divide="ignore"):  # R's log10(0) is -Inf without a warning
            rows.append((iteration, f, np.log10(s), alpha))
        if s < eps:
            break
        if t_prev is not None:
            dt, dgp = t - t_prev, gp - gp_prev
            if np.sum(dgp ** 2) > 0:
                alpha = np.sum(dt ** 2) / abs(np.sum(dt * dgp))
                alpha = max(1e-10, min(alpha, 20))
        else:
            alpha = 2 * alpha
        target = max(row[1] for row in rows[-fwindow:])
        for _ in range(11):
            u, _, vt = np.linalg.svd(t - alpha * gp)
            t_new = u @ vt
            loadings = a @ t_new
            f_new, gq = criterion(loadings, **criterion_args)
            if target - f_new > 0.5 * s ** 2 * alpha:
                break
            alpha /= 2
        t_prev, gp_prev = t, gp
        t, f = t_new, f_new
        g = a.T @ gq
    converged = bool(s < eps)
    if iteration == maxit and not converged:
        convergence_warning("GPForth", maxit, s, eps)
    if weights is not None:
        loadings = loadings * weights
    table = np.array(rows)
    return GPResult(loadings, t, None, float(table[-1, 1]), iteration, converged, table)


def gp_foblq(a, criterion, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10, **criterion_args):
    """
    GPArotation::GPFoblq(A, Tmat, normalize, eps, maxit, method, methodArgs, algorithm = "bb", fwindow):
    oblique gradient projection rotation with Barzilai-Borwein steps.

    Args:
        a (np.ndarray): unrotated loadings (p x k).
        criterion (callable): returns (f, Gq) for loadings L, called as criterion(L, **criterion_args).
        tmat (np.ndarray, optional): the starting matrix with unit-length columns (default: the identity).
        normalize (bool, optional): Kaiser normalization (rows divided by their norm, restored at the end).
        eps (float, optional): convergence tolerance for the norm of the projected gradient.
        maxit (int, optional): maximum number of iterations (GPArotation's default is 2000).
        fwindow (int, optional): how many past criterion values the line search compares with (10).

    Returns:
        GPResult: loadings, th, phi = T'T, f, iterations, convergence and the iteration table.

    Examples:
        >>> a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
        >>> result = gp_foblq(a, vgq_bimin)
        >>> result.phi.shape
        (2, 2)
    """
    a = np.asarray(a, dtype=float)
    if a.shape[1] < 2:
        raise ValueError("Rotation does not make sense for single-factor models.")
    weights = _kaiser_weights(a, normalize)
    if weights is not None:
        a = a / weights
    t = np.eye(a.shape[1]) if tmat is None else np.array(tmat, dtype=float)
    alpha = 1.0
    t_prev = gp_prev = None
    t_inv = _inverse(t)
    loadings = a @ t_inv.T
    f, gq = criterion(loadings, **criterion_args)
    g = -(loadings.T @ gq @ t_inv).T
    # R: VgQt <- do.call(vgQfun, ...) at the same L, so the criterion's warnings come twice here too
    criterion(loadings, **criterion_args)
    rows = []
    s = np.inf
    iteration = 0
    for iteration in range(maxit + 1):
        gp = g - t @ np.diag(np.sum(t * g, axis=0))
        s = np.sqrt(np.sum(gp ** 2))
        with np.errstate(divide="ignore"):  # R's log10(0) is -Inf without a warning
            rows.append((iteration, f, np.log10(s), alpha))
        if s < eps:
            break
        if t_prev is not None:
            dt, dgp = t - t_prev, gp - gp_prev
            if np.sum(dgp ** 2) > 0:
                alpha = np.sum(dt ** 2) / abs(np.sum(dt * dgp))
                alpha = max(1e-10, min(alpha, 20))
        else:
            alpha = 2 * alpha
        target = max(row[1] for row in rows[-fwindow:])
        for _ in range(11):
            x = t - alpha * gp
            t_new = x / np.sqrt(np.sum(x ** 2, axis=0))
            t_new_inv = _inverse(t_new)
            loadings = a @ t_new_inv.T
            f_new, gq = criterion(loadings, **criterion_args)
            if target - f_new > 0.5 * s ** 2 * alpha:
                break
            alpha /= 2
        t_prev, gp_prev = t, gp
        t, f = t_new, f_new
        g = -(loadings.T @ gq @ t_new_inv).T
    converged = bool(s < eps)
    if iteration == maxit and not converged:
        convergence_warning("GPFoblq", maxit, s, eps, t.T @ t)
    if weights is not None:
        loadings = loadings * weights
    table = np.array(rows)
    return GPResult(loadings, t, t.T @ t, float(table[-1, 1]), iteration, converged, table)


def _need(value, name):
    """GPArotation stops with this message when a target rotation gets no Target (or W)."""
    if value is None:
        raise ValueError(f"Argument '{name}' must be specified.")
    return np.asarray(value, dtype=float)


def target_t(a, target=None, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10):
    """
    GPArotation::targetT: orthogonal rotation towards a target matrix (NaN cells of target are not fitted).

    Args:
        a (np.ndarray): unrotated loadings.
        target (np.ndarray): target matrix, same shape as a; NaN marks a free cell.
        tmat, normalize, eps, maxit, fwindow: as gp_forth().

    Returns:
        GPResult: the rotation (phi is None).

    Examples:
        >>> a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
        >>> target = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
        >>> target_t(a, target).convergence
        True
    """
    target = _need(target, "Target")
    if not _conformable(np.asarray(a), target):
        raise _non_conformable(np.asarray(a), target)
    return gp_forth(a, vgq_target, tmat, normalize, eps, maxit, fwindow, target=target)


def target_q(a, target=None, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10):
    """
    GPArotation::targetQ (psych's rotate = "targetQ"): oblique rotation towards a target matrix.

    Args:
        a (np.ndarray): unrotated loadings.
        target (np.ndarray): target matrix, same shape as a; NaN marks a free cell.
        tmat, normalize, eps, maxit, fwindow: as gp_foblq().

    Returns:
        GPResult: the rotation, with Phi.

    Examples:
        >>> a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
        >>> target = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
        >>> target_q(a, target).phi.shape
        (2, 2)
    """
    target = _need(target, "Target")
    if not _conformable(np.asarray(a), target):
        raise _non_conformable(np.asarray(a), target)
    return gp_foblq(a, vgq_target, tmat, normalize, eps, maxit, fwindow, target=target)


def pst_t(a, w=None, target=None, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10):
    """
    GPArotation::pstT: orthogonal rotation towards a partially specified target (weights W, target Target).

    Args:
        a (np.ndarray): unrotated loadings.
        w (np.ndarray): weights, same shape as a (1 where the target is specified, 0 where it is free).
        target (np.ndarray): target values; must not hold NaN (GPArotation multiplies W * Target).
            As in GPArotation, a W or Target matrix of another shape stops with "non-conformable
            arrays" (see vgq_pst()).
        tmat, normalize, eps, maxit, fwindow: as gp_forth().

    Returns:
        GPResult: the rotation (phi is None).

    Examples:
        >>> a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
        >>> w = np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=float)
        >>> pst_t(a, w, np.zeros((4, 2))).convergence
        True
    """
    return gp_forth(a, vgq_pst, tmat, normalize, eps, maxit, fwindow, w=_need(w, "W"), target=_need(target, "Target"))


def pst_q(a, w=None, target=None, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10):
    """
    GPArotation::pstQ: oblique rotation towards a partially specified target (weights W, target Target).

    Args:
        a (np.ndarray): unrotated loadings.
        w (np.ndarray): weights, same shape as a (1 where the target is specified, 0 where it is free).
        target (np.ndarray): target values; must not hold NaN. As in GPArotation, a W or Target
            matrix of another shape stops with "non-conformable arrays" (see vgq_pst()).
        tmat, normalize, eps, maxit, fwindow: as gp_foblq().

    Returns:
        GPResult: the rotation, with Phi.

    Examples:
        >>> a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
        >>> w = np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=float)
        >>> pst_q(a, w, np.zeros((4, 2))).phi.shape
        (2, 2)
    """
    return gp_foblq(a, vgq_pst, tmat, normalize, eps, maxit, fwindow, w=_need(w, "W"), target=_need(target, "Target"))


def bifactor_t(a, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10):
    """
    GPArotation::bifactorT, and psych::bifactor when maxit = 1000 (the default here is GPArotation's 2000):
    orthogonal bifactor rotation. The first column of the result is the general factor.

    Args:
        a (np.ndarray): unrotated loadings.
        tmat, normalize, eps, maxit, fwindow: as gp_forth().

    Returns:
        GPResult: the rotation (phi is None).

    Examples:
        >>> a = np.array([[.8, .3, .1], [.7, .4, .2], [.6, -.5, .1], [.5, -.6, .3], [.6, .1, .5], [.5, .2, -.5]])
        >>> bifactor_t(a).loadings.shape
        (6, 3)
    """
    return gp_forth(a, vgq_bimin, tmat, normalize, eps, maxit, fwindow)


def bifactor_q(a, tmat=None, normalize=False, eps=1e-5, maxit=2000, fwindow=10):
    """
    GPArotation::bifactorQ: oblique bifactor rotation (psych's biquartimin is the same with maxit = 1000).

    Args:
        a (np.ndarray): unrotated loadings.
        tmat, normalize, eps, maxit, fwindow: as gp_foblq().

    Returns:
        GPResult: the rotation, with Phi.

    Examples:
        >>> a = np.array([[.8, .3, .1], [.7, .4, .2], [.6, -.5, .1], [.5, -.6, .3], [.6, .1, .5], [.5, .2, -.5]])
        >>> bifactor_q(a).phi.shape
        (3, 3)
    """
    return gp_foblq(a, vgq_bimin, tmat, normalize, eps, maxit, fwindow)


def psych_bifactor(a, tmat=None, normalize=False, eps=1e-5, maxit=PSYCH_MAXIT):
    """
    psych::bifactor(L, Tmat, normalize, eps, maxit = 1000): GPForth with psych's vgQ.bimin criterion.

    Args:
        a (np.ndarray): unrotated loadings.
        tmat (np.ndarray, optional): starting matrix (default identity).
        normalize (bool, optional): Kaiser normalization.
        eps (float, optional): convergence tolerance.
        maxit (int, optional): maximum number of iterations.

    Returns:
        GPResult: the rotation (phi is None).

    Raises:
        ValueError: with fewer than 3 factors, where psych fails.

    Examples:
        >>> a = np.array([[.8, .3, .1], [.7, .4, .2], [.6, -.5, .1], [.5, -.6, .3], [.6, .1, .5], [.5, .2, -.5]])
        >>> psych_bifactor(a).th.shape
        (3, 3)
    """
    _need_three_factors(np.asarray(a), "bifactor")
    return gp_forth(a, vgq_bimin, tmat, normalize, eps, maxit)


def biquartimin(a, tmat=None, normalize=False, eps=1e-5, maxit=PSYCH_MAXIT):
    """
    psych::biquartimin(L, Tmat, normalize, eps, maxit = 1000): GPFoblq with psych's vgQ.bimin criterion.

    Args:
        a (np.ndarray): unrotated loadings.
        tmat (np.ndarray, optional): starting matrix (default identity).
        normalize (bool, optional): Kaiser normalization.
        eps (float, optional): convergence tolerance.
        maxit (int, optional): maximum number of iterations.

    Returns:
        GPResult: the rotation, with Phi.

    Raises:
        ValueError: with fewer than 3 factors, where psych fails.

    Examples:
        >>> a = np.array([[.8, .3, .1], [.7, .4, .2], [.6, -.5, .1], [.5, -.6, .3], [.6, .1, .5], [.5, .2, -.5]])
        >>> biquartimin(a).phi.shape
        (3, 3)
    """
    _need_three_factors(np.asarray(a), "biquartimin")
    return gp_foblq(a, vgq_bimin, tmat, normalize, eps, maxit)


def varimin(a, normalize=False, eps=1e-5, maxit=PSYCH_MAXIT):
    """
    psych::varimin(L, Tmat, normalize, eps, maxit = 1000). psych ignores its Tmat argument (it always starts
    from the identity), so this has none.

    Args:
        a (np.ndarray): unrotated loadings.
        normalize (bool, optional): Kaiser normalization.
        eps (float, optional): convergence tolerance.
        maxit (int, optional): maximum number of iterations.

    Returns:
        GPResult: the rotation (phi is None).

    Examples:
        >>> a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
        >>> varimin(a).th.shape
        (2, 2)
    """
    return gp_forth(a, vgq_varimin, None, normalize, eps, maxit)


def factor2cluster(loadings, cut=0):
    """
    psych::factor2cluster(loads, cut = 0): +1/-1 key matrix with one entry per row, in the column of the largest
    absolute loading (entries not above cut stay 0); columns without any item are dropped.

    Args:
        loadings (np.ndarray): loadings (p x k).
        cut (float, optional): absolute loadings must exceed this to be keyed.

    Returns:
        np.ndarray: keys (p x clusters).

    Examples:
        >>> factor2cluster(np.array([[.8, .1], [.1, -.7], [.6, .2]])).tolist()
        [[1.0, 0.0], [0.0, -1.0], [1.0, 0.0]]
    """
    loadings = np.asarray(loadings, dtype=float)
    p, k = loadings.shape
    rows = np.arange(p)
    columns = np.argmax(np.abs(loadings), axis=1) if k > 1 else np.zeros(p, dtype=int)  # which.max: first maximum
    keys = np.zeros((p, k))
    keys[rows, columns] = np.sign(loadings[rows, columns]) * (np.abs(loadings[rows, columns]) > cut)
    if k > 1:
        keys = keys[:, np.abs(keys).sum(axis=0) >= 1]
    return keys


def target_rot(x, keys=None):
    """
    psych::target.rot(x, keys): least squares rotation to a cluster structure (the keys, or factor2cluster(x)).
    This is the second step of rotate = "cluster".

    Args:
        x (np.ndarray): loadings.
        keys (np.ndarray, optional): key matrix (default: factor2cluster(x)).

    Returns:
        tuple: (loadings, rotmat, Phi).

    Examples:
        >>> x = np.array([[.8, .1], [.7, .2], [.1, .7], [.2, .6], [.5, .4]])
        >>> rotated, rotmat, phi = target_rot(x)
        >>> phi.shape
        (2, 2)
    """
    x = np.asarray(x, dtype=float)
    q = factor2cluster(x) if keys is None else np.asarray(keys, dtype=float)
    if q.shape[1] < 2:
        raise ValueError("Cluster structure produces 1 cluster. Rotation is not meaningful with less than 2 factors")
    u = np.linalg.lstsq(x, q, rcond=None)[0]  # lm.fit(x, Q)$coefficients
    d = np.diag(np.linalg.inv(u.T @ u))
    u = u @ np.diag(np.sqrt(d))
    ui = np.linalg.inv(u)
    return x @ u, u, ui @ ui.T


def _need_three_factors(a, name):
    """psych's vgQ.bimin drops the first column with L[, -1], which is a vector (no dim) for 2 factors: psych fails."""
    if a.shape[1] < 3:
        raise ValueError(f"psych::{name} needs at least 3 factors (psych stops with \"non-numeric matrix extent\" "
                         "for 2)")


def _unusable_target(rotate):
    """R's error for a target rotation without a Target: GPArotation's for targetT and TargetT,
    psych::TargetQ's for TargetQ."""
    if rotate == "TargetQ":
        return ValueError("argument Target must be specified.")
    return ValueError("Argument 'Target' must be specified.")


def _conformable(loadings, target):
    """Whether GPArotation's L - Target works: a matrix Target must have the loadings' shape."""
    target = target[0] if isinstance(target, (list, tuple)) and len(target) == 1 else target
    return target is None or np.ndim(target) != 2 or np.shape(target) == loadings.shape


def _non_conformable(loadings, target):
    target = target[0] if isinstance(target, (list, tuple)) and len(target) == 1 else target
    rows, columns = np.shape(target)
    return ValueError(f"non-conformable arrays (GPArotation's L - Target: the Target is {rows} x "
                      f"{columns}, the loadings {loadings.shape[0]} x {loadings.shape[1]})")


def rotate_psych(loadings, rotate, target=None, n_rotations=1, maxit=None, hyper=0.15):
    """
    psych's rotation of unrotated loadings for the rotate values that _efa.py's engine does not have, as
    psych::fa(rotate = ...) and psych::principal(rotate = ...) do it: from the identity (n.rotations = 1) or
    from random starts (see below).
    No sign flip, sorting or renaming here: fa and principal do those themselves afterwards.

    rotate and what psych calls:
        "targetT", "TargetT": GPArotation::targetT(loadings, Tmat = diag, Target), rot.mat = t(solve(Th)).
        "targetQ": GPArotation::targetQ(loadings, Target); Phi; rot.mat = t(solve(Th)).
        "TargetQ": psych::TargetQ(loadings, Target). The package's GPArotation (2026.8-2) cannot take a matrix
            here (psych hands Target to GPFoblq as methodArgs and the matrix is spread over positional
            arguments): psych fails with "unused arguments (...)" unless Target is a list holding the matrix,
            list(target). Pass target as a list of one matrix to get psych's result; a bare matrix raises.
        "bifactor": psych::bifactor (maxit 1000, general factor first), orthogonal.
        "biquartimin": psych::biquartimin (maxit 1000), oblique.
        "varimin": psych::varimin (maxit 1000), orthogonal.
        "cluster": stats::varimax(loadings), then psych::target.rot(); rot.mat is target.rot's U alone (psych does
            not multiply in varimax's rotation matrix).
        "specialT", "specialQ": psych's placeholders; always an error.

    With n_rotations > 1 psych::fa (its default is 20) and principal go through faRotations, which rotates from
    random starts and keeps the one with the most near-zero loadings: this function does the same with
    _efa.py's fa_rotations(), from R's random numbers (pwf.set_seed(s) gives R's result after set.seed(s)).
    faRotations calls the target rotations again after the loop without the Target, which fails, so psych
    warns ("The requested transformaton failed, Promax was used instead as an oblique transformation") and
    returns the UNROTATED loadings for "targetT", "TargetT" and "targetQ", with rot_mat None and for "targetQ"
    the Phi of psych::Promax (with the sign flip faRotations applies to it), for the T versions Phi None.
    faRotations draws all its starts first, so with n_rotations > 1 the errors below (no Target, a Target of
    another shape, a Target the rotation does not take) come after the starts are drawn, as in psych.

    Args:
        loadings (np.ndarray): unrotated loadings (p x k, k >= 2).
        rotate (str): one of ROTATE_VALUES.
        target (np.ndarray or list, optional): the Target for the target rotations (NaN cells are free).
            Needed, except for "targetQ", which falls back on Promax without one (or with one of
            another shape); with n_rotations = 1 that is psych::Promax's result, as in psych's fac.
        n_rotations (int, optional): psych's n.rotations; 1 means one start from the identity.
        maxit (int, optional): override of the maximum number of iterations (psych's: 1000 for bifactor,
            biquartimin, varimin and TargetQ, GPArotation's 2000 for targetT/targetQ); one start
            only.
        hyper (float, optional): psych's hyper, the bound of the hyperplane count that chooses among
            the random starts (n_rotations > 1). Defaults to 0.15.

    Returns:
        PsychRotation: loadings, phi, rot_mat and the GPResult (None for cluster and n_rotations > 1).

    Examples:
        >>> a = np.array([[.8, .3, .1], [.7, .4, .2], [.6, -.5, .1], [.5, -.6, .3], [.6, .1, .5], [.5, .2, -.5]])
        >>> rotate_psych(a, "bifactor").phi is None
        True
        >>> rotate_psych(a, "biquartimin").phi.shape
        (3, 3)
    """
    loadings = np.asarray(loadings, dtype=float)
    if rotate in PLACEHOLDER_VALUES:
        raise ValueError(f'rotate = "{rotate}" is a dummy function in psych ("can be replaced with either an '
                         'orthogonal (specialT) or oblique (specialQ) call. You will need to supply it")')
    if rotate not in ROTATE_VALUES:
        raise ValueError(f"rotate = {rotate!r} is not one of {ROTATE_VALUES}")
    # psych's faRotations catches the failed targetQ (no Target) and falls back on Promax, as below
    falls_back = rotate == "targetQ" and n_rotations > 1
    usable = target is not None and _conformable(loadings, target)
    if rotate == "targetQ" and n_rotations <= 1 and not usable:
        # psych's fac: try(targetQ), which prints R's error, then Promax when it fails (no Target, or
        # one of another shape)
        _efa()._r_message(_efa()._TRY_ERRORS["targetQ"] if target is None
                          else "Error in L - Target : non-conformable arrays")
        _warnings.warn("The requested transformaton failed, Promax was used instead as an oblique "
                       "transformation")
        promax_loadings, phi = _efa()._promax(loadings)
        th = _efa().gpf_orthogonal(loadings, "varimax")[1]  # rot.mat: t(solve(ob$Th)), Varimax's
        return PsychRotation(promax_loadings, phi, np.linalg.inv(th).T)
    def fail(error):
        if n_rotations > 1:  # psych's faRotations draws all its starts before the first one fails
            _efa()._random_starts(loadings.shape[1], int(n_rotations))
        raise error

    if rotate in ("targetT", "TargetT", "targetQ", "TargetQ") and target is None and not falls_back:
        fail(_unusable_target(rotate))
    # psych calls these without try (n_rotations > 1 too); a bare matrix for TargetQ fails below
    listed = isinstance(target, (list, tuple))
    if (rotate in ("targetT", "TargetT") or rotate == "TargetQ" and listed) \
            and not _conformable(loadings, target):
        fail(_non_conformable(loadings, target))
    if target is not None and rotate not in ("targetT", "TargetT", "targetQ", "TargetQ"):
        # psych passes Target through ... and these four functions have no such argument.
        fail(TypeError(f'unused argument (Target = ...): psych::fa(rotate = "{rotate}") does not take a '
                       'Target'))
    if rotate == "TargetQ" and (not listed or len(target) != 1):
        fail(ValueError("psych::TargetQ fails with a matrix Target (unused arguments (...)): the installed "
                        "GPArotation takes methodArgs as a list. Pass target=[matrix]."))
    if n_rotations > 1:  # psych's faRotations: the best of n_rotations starts
        rotated, phi, rot_mat = _efa().fa_rotations(loadings, rotate, target=target,
                                                    n_rotations=n_rotations, hyper=hyper)
        return PsychRotation(rotated, phi, rot_mat)
    if rotate == "cluster":
        varimaxed = _efa().r_varimax(loadings)[0]
        rotated, rotmat, phi = target_rot(varimaxed)
        return PsychRotation(rotated, phi, rotmat)
    if rotate in ("targetT", "TargetT"):
        result = target_t(loadings, target, maxit=2000 if maxit is None else maxit)
    elif rotate == "targetQ":
        result = target_q(loadings, target, maxit=2000 if maxit is None else maxit)
    elif rotate == "TargetQ":  # psych::TargetQ: GPFoblq(maxit = 1000)
        result = target_q(loadings, target[0], maxit=PSYCH_MAXIT if maxit is None else maxit)
    elif rotate == "bifactor":
        result = psych_bifactor(loadings, maxit=PSYCH_MAXIT if maxit is None else maxit)
    elif rotate == "biquartimin":
        result = biquartimin(loadings, maxit=PSYCH_MAXIT if maxit is None else maxit)
    else:
        result = varimin(loadings, maxit=PSYCH_MAXIT if maxit is None else maxit)
    return PsychRotation(result.loadings, result.phi, result.rot_mat, result)
