"""
Cubic smoothing spline, a port of R's stats::smooth.spline.

Ported from R's src/library/stats/src/sbart.c (sbart: the spar/lambda search
by Brent's fmin and the spline fit), sgram.f (penalty matrix), stxwx.f
(X'WX and X'Wz), sslvrg.f (fit, leverages and the GCV / CV / df criteria) and
from the R function stats::smooth.spline and .nknots.smspl (R is GPL-2 or
later, as is this package). The banded Cholesky of the Fortran code is a dense
Cholesky here: same numbers, to rounding. Including R's own quirks:
sgram's 0.3330 weight (not 1/3), and the returned fit being the one from the
last evaluated spar of the search, not from the best one.
"""
import warnings

import numpy as np

_C_GOLD = 0.381966011250105151795413165634
_BIG_F = 1e100


def nknots_smspl(n):
    """R's .nknots.smspl: the default number of inner knots."""
    if n < 50:
        return n
    a1, a2, a3, a4 = np.log2(50), np.log2(100), np.log2(140), np.log2(200)
    if n < 200:
        v = 2 ** (a1 + (a2 - a1) * (n - 50) / 150)
    elif n < 800:
        v = 2 ** (a2 + (a3 - a2) * (n - 200) / 600)
    elif n < 3200:
        v = 2 ** (a3 + (a4 - a3) * (n - 800) / 2400)
    else:
        v = 200 + (n - 3200) ** 0.2
    return int(np.trunc(v))


def _basis(t, i, k, x, left, deriv):
    """Derivative of order deriv of B-spline N_{i,k} (0-based knots t), on the polynomial piece of interval `left`."""
    if k == 1:
        return 1.0 if i == left else 0.0
    if deriv == 0:
        a = 0.0
        d = t[i + k - 1] - t[i]
        if d > 0:
            a = (x - t[i]) / d * _basis(t, i, k - 1, x, left, 0)
        b = 0.0
        d = t[i + k] - t[i + 1]
        if d > 0:
            b = (t[i + k] - x) / d * _basis(t, i + 1, k - 1, x, left, 0)
        return a + b
    a = 0.0
    d = t[i + k - 1] - t[i]
    if d > 0:
        a = _basis(t, i, k - 1, x, left, deriv - 1) / d
    b = 0.0
    d = t[i + k] - t[i + 1]
    if d > 0:
        b = _basis(t, i + 1, k - 1, x, left, deriv - 1) / d
    return (k - 1) * (a - b)


def _nonzero(t, left, x, deriv):
    """The 4 cubic B-splines that are non zero on interval `left` (0-based), their deriv-th derivative at x."""
    return np.array([_basis(t, left - 3 + m, 4, x, left, deriv) for m in range(4)])


def _interval(t, nk, x):
    """0-based left knot index as interv() + the right-end fix used in stxwx / sslvrg."""
    left = int(np.searchsorted(t[:nk + 1], x, side="right")) - 1
    return max(3, min(left, nk - 1))


def _sgram(t, nk):
    """The penalty matrix SIGMA (dense), as sgram.f (second derivative approximated linearly per interval)."""
    sig = np.zeros((nk, nk))
    for i in range(nk):
        left = max(3, min(int(np.searchsorted(t[:nk + 1], t[i], side="right")) - 1, nk - 1))
        yw1 = _nonzero(t, left, t[i], 2)
        yw2 = _nonzero(t, left, t[i + 1], 2) - yw1
        wpt = t[i + 1] - t[i]
        for ii in range(4):
            for jj in range(ii, 4):
                v = wpt * (yw1[ii] * yw1[jj] + (yw2[ii] * yw1[jj] + yw2[jj] * yw1[ii]) * 0.5
                           + yw2[ii] * yw2[jj] * 0.3330)
                sig[left - 3 + ii, left - 3 + jj] += v
                if jj != ii:
                    sig[left - 3 + jj, left - 3 + ii] += v
    return sig


def _sbart(penalt, dofoff, xs, ys, ws, ssw, knot, nk, spar, ispar, maxit, lspar, uspar, tol, eps,
           icrit, spar_is_lambda):
    n = len(xs)
    ws = np.where(ws > 0, np.sqrt(ws), ws)
    sig = _sgram(knot, nk)
    bmat = np.zeros((n, nk))
    for i in range(n):
        left = _interval(knot, nk, xs[i])
        bmat[i, left - 3:left + 1] = _nonzero(knot, left, xs[i], 0)
    w2 = ws ** 2
    xwx = bmat.T @ (w2[:, None] * bmat)
    xwy = bmat.T @ (w2 * ys)
    ratio = 1.0
    if not spar_is_lambda:
        idx = np.arange(2, nk - 3)
        ratio = np.sum(np.diag(xwx)[idx]) / np.sum(np.diag(sig)[idx])
    state = {}

    def comp(sp):
        lam = sp if spar_is_lambda else ratio * 16.0 ** (sp * 6.0 - 2.0)
        a = xwx + lam * sig
        ier = 0
        try:
            chol = np.linalg.cholesky(a)
        except np.linalg.LinAlgError:
            ier = 1
        state["lspar"] = lam
        state["ier"] = ier
        if ier:
            state["crit"] = np.inf
            return
        coef = np.linalg.solve(a, xwy)
        sz = bmat @ coef
        crit = 0.0
        lev = np.zeros(n)
        if icrit >= 1:
            ainv_b = np.linalg.solve(a, bmat.T)
            lev = np.sum(bmat * ainv_b.T, axis=1) * w2
            df = 0.0
            if icrit == 1:
                rss = ssw + np.sum(((ys - sz) * ws) ** 2)
                df = np.sum(lev)
                sumw = np.sum(w2)
                crit = (rss / sumw) / ((1.0 - (dofoff + penalt * df) / sumw) ** 2)
            elif icrit == 2:
                crit = np.sum((((ys - sz) * ws) / (1 - lev)) ** 2) / n
            else:
                df = np.sum(lev)
                crit = 3 + (dofoff - df) ** 2 if icrit == 3 else df - dofoff
        state.update(coef=coef, sz=sz, lev=lev, crit=crit)

    out = {"ratio": ratio, "iter": 0}
    if ispar == 1:
        comp(spar)
        out.update(state, spar=spar)
        return out
    ax, bx = lspar, uspar
    a, b = ax, bx
    v = a + _C_GOLD * (b - a)
    w = x = v
    e = d = u = 0.0
    comp(x)
    fx = fv = fw = state["crit"]
    it = 0
    while state["ier"] == 0:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol / 3.0
        tol2 = tol1 * 2.0
        it += 1
        if abs(x - xm) <= tol2 - (b - a) * 0.5 or it > maxit:
            break
        golden = abs(e) <= tol1 or fx >= _BIG_F or fv >= _BIG_F or fw >= _BIG_F
        if not golden:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            q = abs(q)
            r = e
            e = d
            if abs(p) >= abs(0.5 * q * r) or q == 0.0 or p <= q * (a - x) or p >= q * (b - x):
                golden = True
            else:
                d = p / q
                u = x + d
                if u - a < tol2 or b - u < tol2:
                    d = abs(tol1) if xm - x >= 0 else -abs(tol1)
        if golden:
            e = a - x if x >= xm else b - x
            d = _C_GOLD * e
        u = x + (d if abs(d) >= tol1 else (abs(tol1) if d >= 0 else -abs(tol1)))
        comp(u)
        fu = state["crit"]
        if not np.isfinite(fu):
            fu = 2.0 * _BIG_F
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    out.update(state, spar=x, iter=it)
    out["crit"] = fx
    return out


def smooth_spline(x, y, w=None, df=None, spar=None, lam=None, cv=False, all_knots=False, nknots=None,
                  df_offset=0.0, penalty=1.0, control_spar=None, tol=None):
    """R's stats::smooth.spline (x, y vectors). Returns a dict with x, y (fit at the unique x), w, yin, lev,
    df, spar, lambda, crit, cv_crit, pen_crit, fit (knot, nk, min, range, coef)."""
    contr = {"low": -1.5, "high": 1.5, "tol": 1e-4, "eps": 2e-8, "maxit": 500}
    contr.update(control_spar or {})
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(np.concatenate([x, y]))):
        raise ValueError("missing or infinite values in inputs are not allowed")
    n = len(x)
    no_wgts = w is None
    if no_wgts:
        w = np.ones(n)
    else:
        w = np.asarray(w, dtype=float)
        if len(w) != n:
            raise ValueError("lengths of 'x' and 'w' must match")
        if np.any(w < 0):
            raise ValueError("all weights should be non-negative")
        if np.all(w == 0):
            raise ValueError("some weights should be positive")
        w = w * np.sum(w > 0) / np.sum(w)
    if tol is None:
        tol = 1e-6 * (np.percentile(x, 75) - np.percentile(x, 25))
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("'tol' must be strictly positive and finite")
    xx = np.round((x - x.mean()) / tol)  # R rounds half to even, as numpy does
    iox = np.argsort(x, kind="stable")
    xxs = xx[iox]
    nd = np.concatenate([[True], xxs[:-1] < xxs[1:]])
    ux = x[iox][nd]
    nx = len(ux)
    if nx <= 3:
        raise ValueError("need at least four unique 'x' values")
    grp = np.cumsum(nd) - 1  # group of each sorted obs
    ox = np.empty(n, dtype=int)
    ox[iox] = grp
    wbar = np.bincount(ox, weights=w, minlength=nx)
    sy = np.bincount(ox, weights=w * y, minlength=nx)
    syy = np.bincount(ox, weights=w * y ** 2, minlength=nx)
    ybar = sy / np.where(wbar > 0, wbar, 1)
    yssw = np.sum(syy - wbar * ybar ** 2)
    icrit = 1 if not cv else 2
    r_ux = ux[-1] - ux[0]
    xbar = (ux - ux[0]) / r_ux
    if all_knots is not False and not isinstance(all_knots, bool):
        ak = np.asarray(all_knots, dtype=float)
        nknots = len(ak)
        knot = np.concatenate([[ak[0]] * 3, ak, [ak[-1]] * 3])
    else:
        if all_knots:
            nknots = nx
        elif nknots is None:
            nknots = nknots_smspl(nx)
        elif callable(nknots):
            nknots = nknots(nx)
        if nknots < 1:
            raise ValueError("'nknots' must be at least 1")
        if nknots > nx:
            raise ValueError("cannot use more inner knots than unique 'x' values")
        inner = xbar if all_knots else xbar[(1 + np.arange(nknots) * ((nx - 1) / (nknots - 1 if nknots > 1 else 1))).astype(int) - 1]
        # R: xbar[seq.int(1, nx, length.out = nknots)] (indices truncated)
        knot = np.concatenate([[xbar[0]] * 3, inner, [xbar[-1]] * 3])
    nk = nknots + 2
    spar_is_lambda = lam is not None
    if spar_is_lambda and spar is not None:
        raise ValueError("must not specify both 'spar' and 'lambda'")
    ispar = 1 if (spar_is_lambda or spar is not None) else 0
    sp = float(lam) if spar_is_lambda else (float(spar) if ispar else 0.0)
    dofoff = df_offset
    if df is not None:
        if 1 < df <= nx:
            icrit = 3
            dofoff = df
        else:
            warnings.warn(f"not using invalid df; must have 1 < df <= n := #{{unique x}} = {nx}")
    fit = _sbart(penalty, dofoff, xbar, ybar, wbar, yssw, knot, nk, sp, ispar, int(contr["maxit"]),
                 contr["low"], contr["high"], contr["tol"], contr["eps"], icrit, spar_is_lambda)
    lev = fit["lev"]
    dfv = float(np.sum(lev))
    ty = fit["sz"] if fit["ier"] == 0 else None
    if fit["ier"] > 0:
        if spar_is_lambda or fit["spar"] < 0.5:
            raise ValueError("smoothing parameter value too " + ("extreme" if spar_is_lambda else "small"))
        ty = np.repeat(np.mean(y), nx)
        dfv = 1.0
        warnings.warn("smoothing parameter value too large\nsetting df = 1  __use with care!__")
    r = y - ty[ox]
    if cv:
        ww = np.where(wbar == 0, 1, wbar)
        r = r / (1 - (lev[ox] * w) / ww[ox])
        cv_crit = np.mean(r ** 2) if no_wgts else np.sum(w * r ** 2) / np.sum(w)
    else:
        base = np.mean(r ** 2) if no_wgts else np.sum(w * r ** 2) / np.sum(w)
        cv_crit = base / (1 - (df_offset + penalty * dfv) / n) ** 2
    return {"x": ux, "y": ty, "w": wbar, "yin": ybar, "lev": lev, "df": dfv, "n": n, "cv_crit": cv_crit,
            "pen_crit": float(np.sum(wbar * (ybar - ty) ** 2)), "crit": fit["crit"],
            "spar": np.nan if spar_is_lambda else fit["spar"],
            "ratio": np.nan if spar_is_lambda else fit["ratio"], "lambda": fit["lspar"],
            "fit": {"knot": knot, "nk": nk, "min": ux[0], "range": r_ux, "coef": fit["coef"]}}
