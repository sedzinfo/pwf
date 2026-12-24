# -*- coding: utf-8 -*-
"""
Port of R's ptukey (src/nmath/ptukey.c, with its wprob helper) as a
numpy function, vectorized over q, nmeans, df and nranges (lower_tail and log_p are scalars, as in R).
The Tukey p-values of emmeans come from this function, and scipy's studentized_range differs from it by up to 1e-7 (relative) and is slow.

The constants, limits and branches are R's own: Gauss-Legendre quadrature, a
12 point rule for the range probability (wprob) and a 16 point rule over up to
50 intervals for the integral over the chi distribution of the standard
deviation. Every element of the input follows its own branches, as one call of
the C function would, so the results match R element by element.
"""
import numpy as np
from scipy.special import gammaln

# wprob: 12 point rule, half of the nodes and weights
_XLEG = np.array([0.981560634246719250690549090149, 0.904117256370474856678465866119,
                  0.769902674194304687036893833213, 0.587317954286617447296702418941,
                  0.367831498998180193752691536644, 0.125233408511468915472441369464])
_ALEG = np.array([0.047175336386511827194615961485, 0.106939325995318430960254718194,
                  0.160078328543346226334652529543, 0.203167426723065921749064455810,
                  0.233492536538354808760849898925, 0.249147045813402785000562436043])
# ptukey: 16 point rule
_XLEGQ = np.array([0.989400934991649932596154173450, 0.944575023073232576077988415535,
                   0.865631202387831743880467897712, 0.755404408355003033895101194847,
                   0.617876244402643748446671764049, 0.458016777657227386342419442984,
                   0.281603550779258913230460501460, 0.950125098376374401853193354250e-1])
_ALEGQ = np.array([0.271524594117540948517805724560e-1, 0.622535239386478928628438369944e-1,
                   0.951585116824927848099251076022e-1, 0.124628971255533872052476282192,
                   0.149595988816576732081501730547, 0.169156519395002538189312079030,
                   0.182603415044923588866763667969, 0.189450610455068496285396723208])
_M_1_SQRT_2PI = 0.398942280401432677939946059934
_M_LN2 = 0.693147180559945309417232121458


_PA = (2.2352520354606839287, 161.02823106855587881, 1067.6894854603709582, 18154.981253343561249,
       0.065682337918207449113)
_PB = (47.20258190468824187, 976.09855173777669322, 10260.932208618978205, 45507.789335026729956)
_PC = (0.39894151208813466764, 8.8831497943883759412, 93.506656132177855979, 597.27027639480026226,
       2494.5375852903726711, 6848.1904505362823326, 11602.651437647350124, 9842.7148383839780218,
       1.0765576773720192317e-8)
_PD = (22.266688044328115691, 235.38790178262499861, 1519.377599407554805, 6485.558298266760755,
       18615.571640885098091, 34900.952721145977266, 38912.003286093271411, 19685.429676859990727)
_PP = (0.21589853405795699, 0.1274011611602473639, 0.022235277870649807, 0.001421619193227893466,
       2.9112874951168792e-5, 0.02307344176494017303)
_PQ = (1.28426009614491121, 0.468238212480865118, 0.0659881378689285515, 0.00378239633202758244,
       7.29751555083966205e-5)


_ALGMCS = (0.1666389480451863247205729650822, -0.1384948176067563840732986059135e-4,
           0.9810825646924729426157171547487e-8, -0.1809129475572494194263306266719e-10,
           0.6221098041892605227126015543416e-13)
_M_LN_SQRT_2PI = 0.918938533204672741780329736406


def _lgammacor(x):
    """R's lgammacor(x) for x >= 10 (vectorized): the Chebyshev series of the remainder of Stirling's
    formula for lgamma, and 1 / (12 x) from 94906265.62425156 on."""
    x = np.asarray(x, dtype=float)
    t = (10.0 / x) * (10.0 / x) * 2.0 - 1.0  # chebyshev_eval's argument
    twox = t * 2.0
    b0 = b1 = b2 = 0.0
    for i in range(1, 6):
        b2 = b1
        b1 = b0
        b0 = twox * b1 - b2 + _ALGMCS[5 - i]
    return np.where(x < 94906265.62425156, ((b0 - b2) * 0.5) / x, 1.0 / (x * 12.0))


def _lgamma(x):
    """R's lgammafn(x) for x > 0 (vectorized). Above 10 it is R's own formula (Stirling plus lgammacor, a
    Chebyshev series), bit-identical to R; scipy's gammaln differs there by an ulp, which is up to 7e-12 relative
    in ptukey, where f2lf is large and cancels. Up to 10 R uses a Chebyshev series for gamma that is not ported
    (scipy's gammaln is within an ulp of it, about 2e-15 absolute). Above 4934720 R leaves lgammacor out,
    and above 1e17 it gives x (log x - 1)."""
    x = np.asarray(x, dtype=float)
    out = np.array(gammaln(x), dtype=float)  # an array also for a scalar x
    big = (x > 10.0) & (x <= 4934720.0)
    if big.any():
        xb = x[big]
        out[big] = _M_LN_SQRT_2PI + (xb - 0.5) * np.log(xb) - xb + _lgammacor(xb)
    huge = (x > 4934720.0) & np.isfinite(x)
    if huge.any():
        xh = x[huge]
        out[huge] = np.where(xh > 1e17, xh * (np.log(xh) - 1.0), _M_LN_SQRT_2PI + (xh - 0.5) * np.log(xh) - xh)
    return out


def _pnorm(x):
    """R's pnorm(x) (lower tail, standard normal): Cody's algorithm as in nmath/pnorm.c, so that the
    cancellations in 2 * pnorm(x) - 1 are R's own (scipy's ndtr differs by an ulp, which is ~1e-10 relative there)."""
    x = np.asarray(x, dtype=float)
    y = np.abs(x)
    cum = np.empty_like(x)
    small = y <= 0.67448975
    mid = ~small & (y <= np.sqrt(32.0))
    tail = ~small & ~mid
    if small.any():
        xs = x[small]
        xsq = np.where(y[small] > 1.1102230246251565e-16, xs * xs, 0.0)
        xnum = _PA[4] * xsq
        xden = xsq
        for i in range(3):
            xnum = (xnum + _PA[i]) * xsq
            xden = (xden + _PB[i]) * xsq
        cum[small] = 0.5 + xs * (xnum + _PA[3]) / (xden + _PB[3])
    for mask, is_mid in ((mid, True), (tail, False)):
        if not mask.any():
            continue
        xv, yv = x[mask], y[mask]
        if is_mid:
            xnum = _PC[8] * yv
            xden = yv.copy()
            for i in range(7):
                xnum = (xnum + _PC[i]) * yv
                xden = (xden + _PD[i]) * yv
            temp = (xnum + _PC[7]) / (xden + _PD[7])
        else:
            xsq = 1.0 / (xv * xv)
            xnum = _PP[5] * xsq
            xden = xsq
            for i in range(4):
                xnum = (xnum + _PP[i]) * xsq
                xden = (xden + _PQ[i]) * xsq
            temp = xsq * (xnum + _PP[4]) / (xden + _PQ[4])
            temp = (_M_1_SQRT_2PI - temp) / yv
        xsq = np.trunc(yv * 16) / 16
        delta = (yv - xsq) * (yv + xsq)
        low = np.exp(-xsq * xsq * 0.5) * np.exp(-delta * 0.5) * temp
        cum[mask] = np.where(xv > 0, 1.0 - low, low)
    return cum


# the nodes in R's order of visiting (jj = 1..n): the negative ones from the outside in, then the positive
# ones from the inside out; the weights follow the same order
_W_NODES = np.concatenate([-_XLEG, _XLEG[::-1]])
_W_WEIGHTS = np.concatenate([_ALEG, _ALEG[::-1]])
_Q_NODES = np.concatenate([-_XLEGQ, _XLEGQ])
_Q_WEIGHTS = np.concatenate([_ALEGQ, _ALEGQ])


def _sequential_sum(terms):
    """Sum along the last axis from left to right, as the C loop `x += term` does (np.sum adds pairwise)."""
    return np.cumsum(terms, axis=-1)[..., -1]


def _wprob(w, rr, cc):
    """R's wprob: the probability that the range of cc normals (rr ranges) is below w. Arrays of one shape."""
    c1, c2, c3, bb, wlar = -30.0, -50.0, 60.0, 8.0, 3.0
    qsqz = w * 0.5
    result = np.ones_like(w)
    live = qsqz < bb
    if not live.any():
        return result
    qsqz, rr, cc, w_all = qsqz[live], rr[live], cc[live], w[live]
    pr_w = 2 * _pnorm(qsqz) - 1
    pr_w = np.where(pr_w >= np.exp(c2 / cc), pr_w ** cc, 0.0)
    wincr = np.where(w_all > wlar, 2, 3)
    binc = (bb - qsqz) / wincr
    blb = qsqz.copy()
    bub = blb + binc
    einsum = np.zeros_like(w_all)
    cc1 = (cc - 1.0)[:, None]
    threshold = np.exp(c1 / cc1)
    wcol = w_all[:, None]
    for wi in range(1, 4):
        step = wi <= wincr  # 2 sub-intervals for w > 3, else 3
        a, b = 0.5 * (bub + blb), 0.5 * (bub - blb)
        ac = a[:, None] + b[:, None] * _W_NODES
        qexpo = ac * ac
        # R leaves the inner loop at the first node with ac^2 > 60 (ac only grows along the nodes)
        alive = ~np.maximum.accumulate(qexpo > c3, axis=1)
        rinsum = _pnorm(ac) - _pnorm(ac - wcol)  # (2 pnorm(ac)) / 2 - (2 pnorm(ac, w)) / 2
        ok = alive & (rinsum >= threshold)
        terms = np.where(ok, (_W_WEIGHTS * np.exp(-0.5 * qexpo)) * np.where(ok, rinsum, 1.0) ** cc1, 0.0)
        elsum = _sequential_sum(terms) * (((2.0 * b) * cc) * _M_1_SQRT_2PI)
        einsum += np.where(step, elsum, 0.0)
        blb = np.where(step, bub, blb)
        bub = np.where(step, bub + binc, bub)
    pr_w = pr_w + einsum
    zero = pr_w <= np.exp(c1 / rr)
    out = np.where(zero, 0.0, np.minimum(np.where(zero, 1.0, pr_w) ** rr, 1.0))
    result[live] = out
    return result


def _ptukey_lower(q, rr, cc, df):
    """Lower tail probability on 1-d float arrays of one length (q > 0, finite, df >= 2, cc >= 2, rr >= 1)."""
    eps1, eps2 = -30.0, 1e-14
    out = np.empty_like(q)
    big = df > 25000.0
    if big.any():
        out[big] = _wprob(q[big], rr[big], cc[big])
    idx = np.flatnonzero(~big)
    if idx.size == 0:
        return out
    q, rr, cc, df = q[idx], rr[idx], cc[idx], df[idx]
    f2 = df * 0.5
    f2lf = ((f2 * np.log(df)) - (df * _M_LN2)) - _lgamma(f2)
    f21 = f2 - 1.0
    ff4 = df * 0.25
    ulen = np.where(df <= 100, 1.0, np.where(df <= 800, 0.5, np.where(df <= 5000, 0.25, 0.125)))
    f2lf = f2lf + np.log(ulen)
    ans = np.zeros_like(q)
    active = np.arange(q.size)  # elements whose interval loop has not stopped
    for i in range(1, 51):
        if active.size == 0:
            break
        qa, rra, cca, ul = q[active], rr[active], cc[active], ulen[active]
        twa1 = (2 * i - 1) * ul
        u = twa1[:, None] + (_Q_NODES * ul[:, None])  # twa1 -/+ node, the argument of R's two branches
        t1 = (f2lf[active][:, None] + (f21[active][:, None] * np.log(u))) - u * ff4[active][:, None]
        ok = t1 >= eps1
        terms = np.zeros_like(t1)
        if ok.any():
            qsqz = (qa[:, None] * np.sqrt(u * 0.5))[ok]
            reps = np.broadcast_to(np.arange(active.size)[:, None], ok.shape)[ok]
            wprb = _wprob(qsqz, rra[reps], cca[reps])
            terms[ok] = (wprb * np.broadcast_to(_Q_WEIGHTS, ok.shape)[ok]) * np.exp(t1[ok])
        otsum = _sequential_sum(terms)
        stop = (i * ul >= 1.0) & (otsum <= eps2)
        ans[active[~stop]] += otsum[~stop]
        active = active[~stop]
    out[idx] = np.minimum(ans, 1.0)
    return out


def ptukey(q, nmeans, df, nranges=1, lower_tail=True, log_p=False):
    """
    Distribution function of the studentized range (R's ptukey).

    Parameters:
    q (array-like): Quantiles.
    nmeans (array-like): Number of group means (>= 2).
    df (array-like): Degrees of freedom of the standard deviation (>= 2); inf is allowed.
    nranges (array-like, optional): Number of ranges. Defaults to 1.
    lower_tail (bool, optional): P[Q <= q] when True, P[Q > q] otherwise. Defaults to True.
    log_p (bool, optional): Return the log of the probability. Defaults to False.

    Returns:
    float or numpy.ndarray: Probabilities with the broadcast shape of the arguments (NaN where R gives NaN);
    a float when every argument is a scalar.

    Examples:
    >>> round(float(ptukey(3.5, 3, 20)), 6)  # R: round(ptukey(3.5, 3, 20), 6)
    0.944108
    >>> round(float(ptukey(3.5, 3, 20, lower_tail=False)), 6)
    0.055892
    """
    if np.ndim(lower_tail) or np.ndim(log_p):
        raise ValueError("lower_tail and log_p must be single True/False values, as in R")
    q, nmeans, df, nranges = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (q, nmeans, df, nranges)))
    shape = q.shape
    q, cc, df, rr = (v.ravel() for v in (q, nmeans, df, nranges))
    result = np.full(q.shape, np.nan)
    valid = ~(np.isnan(q) | np.isnan(cc) | np.isnan(df) | np.isnan(rr)) & ~((df < 2) | (rr < 1) | (cc < 2))
    low = valid & (q <= 0)
    high = valid & (q > 0) & ~np.isfinite(q)
    calc = valid & (q > 0) & np.isfinite(q)
    result[low] = 0.0
    result[high] = 1.0
    if calc.any():
        result[calc] = _ptukey_lower(q[calc], rr[calc], cc[calc], df[calc])
    with np.errstate(divide="ignore"):
        if lower_tail:
            result = np.log(result) if log_p else result
        else:  # R_DT_val: log1p(-x) or 0.5 - x + 0.5
            result = np.log1p(-result) if log_p else 0.5 - result + 0.5
    result = result.reshape(shape)
    return float(result) if result.ndim == 0 else result  # a scalar in, a float out
