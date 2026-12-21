"""
Cubic smoothing spline, a port of R's stats::smooth.spline.

Ported from R's src/library/stats/src/sbart.c (sbart: the spar/lambda search
by Brent's fmin and the spline fit), sgram.f (penalty matrix), stxwx.f
(X'WX and X'Wz), sslvrg.f (fit, leverages and the GCV / CV / df criteria) and
from the R function stats::smooth.spline and .nknots.smspl (R is GPL-2 or
later, as is this package). The banded Cholesky (LINPACK dpbfa/dpbsl) and sinerp are
ported as they are, so the rounding follows R's. Including R's own quirks:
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


def _bsplvd(t1, left, x, nderiv):
    """bsplvd.f / bsplvb.f for k = 4: values and derivatives (columns 0..nderiv-1) of the 4 cubic B-splines
    that are non zero on interval `left` (1-based) at x. t1 is the knot vector with a dummy at index 0."""
    k = 4
    st = {"j": 1}
    deltal = [0.0] * 21
    deltar = [0.0] * 21
    biatx = [[0.0] * (nderiv + 1) for _ in range(k + 2)]  # biatx[row][col], rows 1..k, col 1 = dbiatx(,1)

    def bsplvb(jhigh, index):
        if index != 2:
            st["j"] = 1
            biatx[1][1] = 1.0
            if st["j"] >= jhigh:
                return
        while True:
            j = st["j"]
            jp1 = j + 1
            deltar[j] = t1[left + j] - x
            deltal[j] = x - t1[left + 1 - j]
            saved = 0.0
            for i in range(1, j + 1):
                term = biatx[i][1] / (deltar[i] + deltal[jp1 - i])
                biatx[i][1] = saved + deltar[i] * term
                saved = deltal[jp1 - i] * term
            biatx[jp1][1] = saved
            st["j"] = jp1
            if st["j"] >= jhigh:
                break

    mhigh = max(min(nderiv, k), 1)
    kp1 = k + 1
    bsplvb(kp1 - mhigh, 1)
    if mhigh > 1:
        ideriv = mhigh
        for m in range(2, mhigh + 1):
            jp1mid = 1
            for j in range(ideriv, k + 1):
                biatx[j][ideriv] = biatx[jp1mid][1]
                jp1mid += 1
            ideriv -= 1
            bsplvb(kp1 - ideriv, 2)
        a = [[0.0] * (k + 1) for _ in range(k + 1)]
        jlow = 1
        for i in range(1, k + 1):
            for j in range(jlow, k + 1):
                a[j][i] = 0.0
            jlow = i
            a[i][i] = 1.0
        for m in range(2, mhigh + 1):
            kp1mm = kp1 - m
            fkp1mm = float(kp1mm)
            il = left
            i = k
            for _ in range(kp1mm):
                factor = fkp1mm / (t1[il + kp1mm] - t1[il])
                for j in range(1, i + 1):
                    a[i][j] = (a[i][j] - a[i - 1][j]) * factor
                il -= 1
                i -= 1
            for i in range(1, k + 1):
                sm = 0.0
                jlow = max(i, m)
                for j in range(jlow, k + 1):
                    sm = a[j][i] * biatx[j][m] + sm
                biatx[i][m] = sm
    return biatx


def _nonzero(t, left, x, deriv):
    """The 4 cubic B-splines non zero on interval `left` (0-based), their deriv-th derivative at x (bsplvd)."""
    t1 = [0.0] + list(t)
    d = _bsplvd(t1, left + 1, x, deriv + 1)
    return np.array([d[r][deriv + 1] for r in range(1, 5)])


def _interval(t, nk, x):
    """0-based left knot index as interv() + the right-end fix used in stxwx / sslvrg."""
    left = int(np.searchsorted(t[:nk + 1], x, side="right")) - 1
    return max(3, min(left, nk - 1))


def _sgram(t, nk):
    """The penalty matrix SIGMA as sgram.f: sg[d][j] = SIGMA[j, j + d], d = 0..3 (second derivative of the
    B-splines approximated linearly per interval)."""
    sg = np.zeros((4, nk))
    for i in range(nk):
        left = max(3, min(int(np.searchsorted(t[:nk + 1], t[i], side="right")) - 1, nk - 1))
        wpt = t[i + 1] - t[i]
        if wpt == 0.0:
            continue
        yw1 = _nonzero(t, left, t[i], 2)
        yw2 = _nonzero(t, left, t[i + 1], 2) - yw1
        for ii in range(4):
            for jj in range(ii, 4):
                sg[jj - ii, left - 3 + ii] += wpt * (yw1[ii] * yw1[jj] + (yw2[ii] * yw1[jj] + yw2[jj] * yw1[ii]) * 0.5
                                                     + yw2[ii] * yw2[jj] * 0.3330)
    return sg


def _dpbfa(abd, n):
    """LINPACK dpbfa, m = 3: Cholesky of a banded matrix; abd[1..4][1..n] (1-based, row 4 = diagonal), in place."""
    m = 3
    for j in range(1, n + 1):
        s = 0.0
        ik = m + 1
        jk = max(j - m, 1)
        mu = max(m + 2 - j, 1)
        for k in range(mu, m + 1):
            dot = 0.0
            for l in range(k - mu):
                dot += abd[ik + l][jk] * abd[mu + l][j]
            t = abd[k][j] - dot
            t = t / abd[m + 1][jk]
            abd[k][j] = t
            s = s + t * t
            ik -= 1
            jk += 1
        s = abd[m + 1][j] - s
        if s <= 0.0:
            return j
        abd[m + 1][j] = np.sqrt(s)
    return 0


def _dpbsl(abd, n, b):
    """LINPACK dpbsl, m = 3: solve with the factor from _dpbfa; b[1..n] in place."""
    m = 3
    for k in range(1, n + 1):
        lm = min(k - 1, m)
        la = m + 1 - lm
        lb = k - lm
        dot = 0.0
        for l in range(lm):
            dot += abd[la + l][k] * b[lb + l]
        b[k] = (b[k] - dot) / abd[m + 1][k]
    for kb in range(1, n + 1):
        k = n + 1 - kb
        lm = min(k - 1, m)
        la = m + 1 - lm
        lb = k - lm
        b[k] = b[k] / abd[m + 1][k]
        t = -b[k]
        for l in range(lm):
            b[lb + l] += t * abd[la + l][k]


def _sinerp(abd, nk):
    """sinerp.f (flag = 0): p1ip[1..4][1..nk], inner products between columns of R^-1 (banded)."""
    p1 = [[0.0] * (nk + 1) for _ in range(5)]
    wjm3 = [0.0, 0.0, 0.0]
    wjm2 = [0.0, 0.0]
    wjm1 = [0.0]
    c1 = c2 = c3 = 0.0
    for i in range(1, nk + 1):
        j = nk - i + 1
        c0 = 1.0 / abd[4][j]
        if j <= nk - 3:
            c1 = abd[1][j + 3] * c0
            c2 = abd[2][j + 2] * c0
            c3 = abd[3][j + 1] * c0
        elif j == nk - 2:
            c1 = 0.0
            c2 = abd[2][j + 2] * c0
            c3 = abd[3][j + 1] * c0
        elif j == nk - 1:
            c1 = 0.0
            c2 = 0.0
            c3 = abd[3][j + 1] * c0
        else:
            c1 = c2 = c3 = 0.0
        p1[1][j] = 0.0 - (c1 * wjm3[0] + c2 * wjm3[1] + c3 * wjm3[2])
        p1[2][j] = 0.0 - (c1 * wjm3[1] + c2 * wjm2[0] + c3 * wjm2[1])
        p1[3][j] = 0.0 - (c1 * wjm3[2] + c2 * wjm2[1] + c3 * wjm1[0])
        p1[4][j] = (c0 ** 2 + c1 ** 2 * wjm3[0] + 2.0 * c1 * c2 * wjm3[1] + 2.0 * c1 * c3 * wjm3[2]
                    + c2 ** 2 * wjm2[0] + 2.0 * c2 * c3 * wjm2[1] + c3 ** 2 * wjm1[0])
        wjm3 = [wjm2[0], wjm2[1], p1[2][j]]
        wjm2 = [wjm1[0], p1[3][j]]
        wjm1 = [p1[4][j]]
    return p1


def _sbart(penalt, dofoff, xs, ys, ws, ssw, knot, nk, spar, ispar, maxit, lspar, uspar, tol, eps,
           icrit, spar_is_lambda, cache=None, need_lev=True):
    """sbart.c: sgram and X'WX are computed once; every spar evaluation is sslvrg (banded Cholesky).
    cache (a dict) keeps that set-up between calls on the same data (a sweep of spar values);
    need_lev=False skips the leverages and the criterion (only the fit is wanted)."""
    n = len(xs)
    ws = np.where(ws > 0, np.sqrt(ws), ws)
    w2 = ws ** 2
    key = (xs.tobytes(), ys.tobytes(), ws.tobytes(), knot.tobytes(), nk)
    if cache is not None and "setup" in cache and cache.get("key") == key:
        sg, xwy, hs, bmat, lefts, levb, ratio = cache["setup"]
        return _sbart_run(penalt, dofoff, xs, ys, ws, w2, ssw, knot, nk, spar, ispar, maxit, lspar, uspar, tol,
                          eps, icrit, spar_is_lambda, sg, xwy, hs, bmat, lefts, levb, ratio, need_lev)
    sg = _sgram(knot, nk)
    # stxwx.f: accumulation in observation order
    xwy = np.zeros(nk)
    hs = np.zeros((4, nk))
    bmat = np.zeros((n, 4))
    lefts = np.zeros(n, dtype=int)
    for i in range(n):
        left = _interval(knot, nk, xs[i])
        v = _nonzero(knot, left, xs[i], 0)
        lefts[i], bmat[i] = left, v
        j = left - 3
        for a in range(4):
            xwy[j + a] += w2[i] * ys[i] * v[a]
            for b in range(a, 4):
                hs[b - a, j + a] += w2[i] * v[a] * v[b]
    ratio = 1.0
    if not spar_is_lambda:
        t1 = t2 = 0.0  # sequential sums, as sbart.c
        for i in range(2, nk - 3):
            t1 += hs[0][i]
            t2 += sg[0][i]
        ratio = t1 / t2 if t2 != 0.0 else float("nan")  # R: 0/0 = NaN (e.g. nknots = 3: no inner coefficients)
    # basis rows for the leverages (sslvrg: the right end is evaluated at knot(nk+1) - 1e-11)
    levb = bmat.copy()
    for i in range(n):
        if xs[i] >= knot[nk]:
            levb[i] = _nonzero(knot, nk - 1, knot[nk] - 1e-11, 0)
    if cache is not None:
        cache["setup"] = (sg, xwy, hs, bmat, lefts, levb, ratio)
        cache["key"] = key  # a cache shared with other data is rebuilt, never reused
    return _sbart_run(penalt, dofoff, xs, ys, ws, w2, ssw, knot, nk, spar, ispar, maxit, lspar, uspar, tol, eps,
                      icrit, spar_is_lambda, sg, xwy, hs, bmat, lefts, levb, ratio, need_lev)


def _sbart_run(penalt, dofoff, xs, ys, ws, w2, ssw, knot, nk, spar, ispar, maxit, lspar, uspar, tol, eps,
               icrit, spar_is_lambda, sg, xwy, hs, bmat, lefts, levb, ratio, need_lev):
    n = len(xs)
    state = {"coef": np.zeros(nk), "sz": np.zeros(n), "lev": np.zeros(n), "crit": 0.0, "ier": 0, "lspar": 0.0}
    hsl, sgl = hs.tolist(), sg.tolist()

    def comp(sp):
        lam = sp if spar_is_lambda else ratio * float(np.power(np.longdouble(16.0), np.longdouble(sp * 6.0 - 2.0)))  # R_pow uses powl
        state["lspar"] = lam
        abd = [[0.0] * (nk + 1) for _ in range(5)]
        for d in range(4):  # abd(4 - d, j + d) = hs_d(j) + lambda * sg_d(j)
            for j in range(nk - d):
                abd[4 - d][j + d + 1] = hsl[d][j] + lam * sgl[d][j]
        b = [0.0] + xwy.tolist()
        info = _dpbfa(abd, nk)
        state["ier"] = info
        if info != 0:
            return
        _dpbsl(abd, nk, b)
        coef = np.array(b[1:])
        sz = np.sum(coef[(lefts - 3)[:, None] + np.arange(4)] * bmat, axis=1)
        state["coef"], state["sz"] = coef, sz
        if icrit >= 1 and need_lev:
            p1 = _sinerp(abd, nk)
            lev = np.empty(n)
            for i in range(n):
                j = int(lefts[i]) - 2  # 1-based first coefficient
                b0, b1, b2, b3 = levb[i]
                lev[i] = (p1[4][j] * b0 ** 2 + 2.0 * p1[3][j] * b0 * b1 + 2.0 * p1[2][j] * b0 * b2
                          + 2.0 * p1[1][j] * b0 * b3 + p1[4][j + 1] * b1 ** 2 + 2.0 * p1[3][j + 1] * b1 * b2
                          + 2.0 * p1[2][j + 1] * b1 * b3 + p1[4][j + 2] * b2 ** 2 + 2.0 * p1[3][j + 2] * b2 * b3
                          + p1[4][j + 3] * b3 ** 2) * w2[i]
            state["lev"] = lev
            df = 0.0
            if icrit == 1:
                rss = ssw
                sumw = 0.0
                for i in range(n):
                    rss = rss + ((ys[i] - sz[i]) * ws[i]) ** 2
                    df = df + lev[i]
                    sumw = sumw + w2[i]
                crit = (rss / sumw) / ((1.0 - (dofoff + penalt * df) / sumw) ** 2)
            elif icrit == 2:
                crit = 0.0
                for i in range(n):
                    crit = crit + (((ys[i] - sz[i]) * ws[i]) / (1 - lev[i])) ** 2
                crit = crit / n
            else:
                for i in range(n):
                    df = df + lev[i]
                crit = 3 + (dofoff - df) ** 2 if icrit == 3 else df - dofoff
            state["crit"] = crit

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
            warnings.warn(f"spar-finding: non-finite value {fu:g}; using BIG value")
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
                  df_offset=0.0, penalty=1.0, control_spar=None, tol=None, _cache=None, _fit_only=False):
    """R's stats::smooth.spline (x, y vectors). Returns a dict with x, y (fit at the unique x), w, yin, lev,
    df, spar, lambda, crit, cv_crit, pen_crit, fit (knot, nk, min, range, coef).

    Matches R to about 1e-11 (fit, leverages, criteria; df 3e-10) where R's own result is stable. It can
    differ by more where R itself moves by as much under a 1e-15 perturbation of its input: flat GCV surfaces
    (n <= 21; penalty or df.offset fits that end at the spar = -1.5 bound: up to about 1e-4 in lev and df), a few
    spar values above 1.5 where R jumps between two states (up to about 1e-3, e.g. spar 1.946), and lambda
    1e-12 to 1e-9. Reference cases cover spar from -1.5 to 3. After the "too large" fallback (df = 1, the
    mean) fit["coef"] is zeros, while R returns its failed fit's leftover coefficients (unused).
    _cache (a dict) keeps the set-up between calls on the same data; it is rebuilt when the data differ."""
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
        if np.any(np.isnan(w)):
            raise ValueError("missing value where TRUE/FALSE needed")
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
    if not np.isfinite(sp):
        raise ValueError("NA/NaN/Inf in foreign function call (arg 15)")
    dofoff = df_offset
    if df is not None:
        if 1 < df <= nx:
            icrit = 3
            dofoff = df
        else:
            warnings.warn(f"not using invalid df; must have 1 < df <= n := #{{unique x}} = {nx}")
    fit = _sbart(penalty, dofoff, xbar, ybar, wbar, yssw, knot, nk, sp, ispar, int(contr["maxit"]),
                 contr["low"], contr["high"], contr["tol"], contr["eps"], icrit, spar_is_lambda,
                 cache=_cache, need_lev=not _fit_only)
    lev = fit["lev"]
    dfv = float(np.sum(lev))
    if np.isnan(dfv):
        raise ValueError("NA lev[]; probably smoothing parameter 'spar' way too large!")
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
