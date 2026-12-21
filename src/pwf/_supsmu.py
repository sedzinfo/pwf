"""
Friedman's super smoother, an exact port of R's stats::supsmu.

Ported from R's src/library/stats/src/ppr.f (subroutines supsmu and smooth,
coded by Jerome H. Friedman, 1984, distributed with R under GPL-2 or later)
and from the R wrapper stats::supsmu.
"""
import numpy as np

_SPANS = (0.05, 0.2, 0.5)
_BIG, _SML, _EPS = 1.0e20, 1.0e-7, 1.0e-3


def _smooth(n, x, y, w, span, iper, vsmlsq, smo, acvr):
    """Running-lines smoother of ppr.f; arrays are 1-based (index 0 unused)."""
    xm = ym = var = cvar = fbw = 0.0
    jper = abs(iper)
    ibw = int(0.5 * span * n + 0.5)
    if ibw < 2:
        ibw = 2
    it = min(2 * ibw + 1, n)
    for i in range(1, it + 1):
        j = i
        if jper == 2:
            j = i - ibw - 1
        if j >= 1:
            xti = x[j]
        else:
            j = n + j
            xti = x[j] - 1.0
        wt = w[j]
        fbo = fbw
        fbw = fbw + wt
        if fbw > 0.0:
            xm = (fbo * xm + wt * xti) / fbw
            ym = (fbo * ym + wt * y[j]) / fbw
        tmp = 0.0
        if fbo > 0.0:
            tmp = fbw * wt * (xti - xm) / fbo
        var = var + tmp * (xti - xm)
        cvar = cvar + tmp * (y[j] - ym)
    for j in range(1, n + 1):
        out = j - ibw - 1
        inn = j + ibw
        if not ((jper != 2) and (out < 1 or inn > n)):
            if out < 1:
                out = n + out
                xto = x[out] - 1.0
                xti = x[inn]
            elif inn > n:
                inn = inn - n
                xti = x[inn] + 1.0
                xto = x[out]
            else:
                xto = x[out]
                xti = x[inn]
            wt = w[out]
            fbo = fbw
            fbw = fbw - wt
            tmp = 0.0
            if fbw > 0.0:
                tmp = fbo * wt * (xto - xm) / fbw
            var = var - tmp * (xto - xm)
            cvar = cvar - tmp * (y[out] - ym)
            if fbw > 0.0:
                xm = (fbo * xm - wt * xto) / fbw
                ym = (fbo * ym - wt * y[out]) / fbw
            wt = w[inn]
            fbo = fbw
            fbw = fbw + wt
            if fbw > 0.0:
                xm = (fbo * xm + wt * xti) / fbw
                ym = (fbo * ym + wt * y[inn]) / fbw
            tmp = 0.0
            if fbo > 0.0:
                tmp = fbw * wt * (xti - xm) / fbo
            var = var + tmp * (xti - xm)
            cvar = cvar + tmp * (y[inn] - ym)
        a = 0.0
        if var > vsmlsq:
            a = cvar / var
        smo[j] = a * (x[j] - xm) + ym
        if iper > 0:
            h = 0.0
            if fbw > 0.0:
                h = 1.0 / fbw
            if var > vsmlsq:
                h = h + (x[j] - xm) ** 2 / var
            a = 1.0 - w[j] * h
            if a > 0.0:
                acvr[j] = abs(y[j] - smo[j]) / a
            elif j > 1:
                acvr[j] = acvr[j - 1]
            else:
                acvr[j] = 0.0
    # fitted values for tied x are replaced by their weighted mean
    j = 1
    while True:
        j0 = j
        sy = smo[j] * w[j]
        fbw = w[j]
        while j < n and x[j + 1] <= x[j]:
            j += 1
            sy = sy + w[j] * smo[j]
            fbw = fbw + w[j]
        if j > j0:
            a = sy / fbw if fbw > 0.0 else 0.0
            for i in range(j0, j + 1):
                smo[i] = a
        j += 1
        if j > n:
            break


def _supsmu_fortran(n, x, y, w, iper, span, alpha):
    """Subroutine supsmu of ppr.f for sorted x; returns smo (0-based array)."""
    x1 = np.concatenate([[0.0], x])
    y1 = np.concatenate([[0.0], y])
    w1 = np.concatenate([[0.0], w])
    smo = np.zeros(n + 1)
    if not x1[n] > x1[1]:
        sw = float(np.sum(w))
        a = float(np.sum(w * y)) / sw if sw > 0.0 else 0.0
        smo[1:] = a
        return smo[1:]
    i = n // 4
    j = 3 * i
    scale = x1[j] - x1[i]
    while not scale > 0.0:
        if j < n:
            j += 1
        if i > 1:
            i -= 1
        scale = x1[j] - x1[i]
    vsmlsq = (_EPS * scale) ** 2
    jper = iper
    if iper == 2 and (x1[1] < 0.0 or x1[n] > 1.0):
        jper = 1
    if jper < 1 or jper > 2:
        jper = 1
    if span > 0.0:
        _smooth(n, x1, y1, w1, span, jper, vsmlsq, smo, np.zeros(n + 1))
        return smo[1:]
    sc = np.zeros((8, n + 1))  # sc[k] is column k (1..7)
    h = np.zeros(n + 1)
    for i in (1, 2, 3):
        _smooth(n, x1, y1, w1, _SPANS[i - 1], jper, vsmlsq, sc[2 * i - 1], sc[7])
        _smooth(n, x1, sc[7], w1, _SPANS[1], -jper, vsmlsq, sc[2 * i], h)
    for j in range(1, n + 1):
        resmin = _BIG
        for i in (1, 2, 3):
            if sc[2 * i][j] >= resmin:
                continue
            resmin = sc[2 * i][j]
            sc[7][j] = _SPANS[i - 1]
        if 0.0 < alpha <= 10.0 and resmin < sc[6][j] and resmin > 0.0:
            sc[7][j] = sc[7][j] + (_SPANS[2] - sc[7][j]) * max(_SML, resmin / sc[6][j]) ** (10.0 - alpha)
    _smooth(n, x1, sc[7], w1, _SPANS[1], -jper, vsmlsq, sc[2], h)
    for j in range(1, n + 1):
        if sc[2][j] <= _SPANS[0]:
            sc[2][j] = _SPANS[0]
        if sc[2][j] >= _SPANS[2]:
            sc[2][j] = _SPANS[2]
        f = sc[2][j] - _SPANS[1]
        if f >= 0.0:
            f = f / (_SPANS[2] - _SPANS[1])
            sc[4][j] = (1.0 - f) * sc[3][j] + f * sc[5][j]
        else:
            f = -f / (_SPANS[1] - _SPANS[0])
            sc[4][j] = (1.0 - f) * sc[3][j] + f * sc[1][j]
    _smooth(n, x1, sc[4], w1, _SPANS[0], -jper, vsmlsq, smo, h)
    return smo[1:]


def supsmu(x, y, wt=None, span="cv", periodic=False, bass=0.0):
    """R's stats::supsmu: returns (x, y) with duplicated x removed."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    wt = np.ones(n) if wt is None else np.asarray(wt, dtype=float)
    if isinstance(span, str):
        if span != "cv":
            raise ValueError("'span' must be 'cv' or a number")
        span = 0.0
    if n == 0:
        raise ValueError("number of observations must be positive")
    if len(x) != n or len(wt) != n:
        raise ValueError("'x', 'y' and 'wt' must have the same length")
    if span < 0 or span > 1:
        raise ValueError("'span' must be between 0 and 1.")
    iper = 1
    if periodic:
        iper = 2
        if x.min() < 0 or x.max() > 1:
            raise ValueError("'x' must be between 0 and 1 for periodic smooth")
    okay = np.isfinite(x + y + wt)
    xo, yo, wo = x[okay], y[okay], wt[okay]
    ord_ = np.lexsort((yo, xo))
    xo, yo, wo = xo[ord_], yo[ord_], wo[ord_]
    if len(xo) == 0:
        raise ValueError("no finite observations")
    smo = _supsmu_fortran(len(xo), xo, yo, wo, iper, float(span), float(bass))
    keep = np.concatenate([[True], xo[1:] != xo[:-1]])
    return xo[keep], smo[keep]
