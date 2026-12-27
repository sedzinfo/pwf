# -*- coding: utf-8 -*-
"""
R's LDOUBLE on every platform: the 80-bit x87 long double that R uses for its sums, means and
pairwise correlations (summary.c, array.c, cov.c).

R for x86-64 is built with gcc on Linux and on Windows alike, so its long double is the x87 type
with a 64-bit significand on both. numpy's longdouble is that type only where the C compiler makes
it so (x86-64 Linux, macOS on Intel); numpy for Windows (MSVC) and for macOS on arm64 makes it a
64-bit double, and on Linux arm64 a 128-bit quad. Where R's long double result is exact and the
double one is not (a correlation of exactly 1 with two respondents, the zero standard deviation of
a constant 0.1, an eigenvalue of exactly 1 whose side of 1 follows from the last bit of a
correlation) the results then differed by platform.

This module computes in numpy's longdouble where it is the x87 type (NATIVE), and else emulates
it: a value is a pair of doubles (hi, lo) whose sum is the x87 value, and each operation computes
the exact result to about 106 bits and rounds it to 64 bits (to nearest, ties to even), as the
x87 unit does. The results equal numpy's x87 longdouble bit for bit (tests/test_ldouble.py
compares them). The exponent range is the double's, not the x87's, which matters only beyond
1e308.

Use array() to make a long double array, the operators + - * / between long double arrays and
numbers, sqrt(), seq_sum() for R's sums (added in order, not numpy's pairwise sum) and
to_double() for R's (double) cast.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import contextlib
import math
from fractions import Fraction

import numpy as np

NATIVE = np.finfo(np.longdouble).nmant == 63  # numpy's longdouble is the x87 type
_emulate = not NATIVE
_SPLIT = 134217729.0  # 2^27 + 1, Dekker's split of a double into two 26-bit halves
##########################################################################################
# DOUBLE-DOUBLE PIECES (exact transformations of doubles)
##########################################################################################
def _two_sum(a, b):
    """s + e == a + b exactly, s = fl(a + b) (Knuth)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _fast_two_sum(a, b):
    """s + e == a + b exactly for |a| >= |b| (or a == 0), s = fl(a + b) (Dekker)."""
    s = a + b
    return s, b - (s - a)


def _split(a):
    c = _SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a, b):
    """p + e == a * b exactly, p = fl(a * b) (Dekker, no fma needed)."""
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _round64(hi, lo, exact=None, lead=None):
    """
    The value hi + lo (|lo| <= half an ulp of hi, within about 2^-100 of the exact result) rounded
    to a 64-bit significand, ties to even. Where hi + lo lies within 2^-28 of an ulp from a rounding
    midpoint (a tie, or the products and quotients of decimals such as 0.9 * 6, whose exact result
    can lie 2^-55 of an ulp off a midpoint) exact(positions) gives the correctly rounded (hi, lo) at
    those flat positions instead. A zero result takes its sign from lead, the double operation on
    the leading parts (-0 * 2 is -0), when that is zero too, else it is +0.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        finite = np.isfinite(hi) & (hi != 0)
        safe = np.where(finite, hi, 1.0)
        tail = np.where(finite, lo, 0.0)
        mantissa, exponent = np.frexp(safe)  # |hi| in [2^(exponent - 1), 2^exponent)
        # a power of two with a tail of the other sign: the value lies in the binade below
        below = (np.abs(mantissa) == 0.5) & (tail * safe < 0)
        ulp = np.ldexp(1.0, exponent - 64 - below.astype(int))
        q = tail / ulp
        k = np.rint(q)  # the significand of hi is even at this ulp, so ties go to an even k
        new_hi, new_lo = _fast_two_sum(safe, k * ulp)
        out_hi, out_lo = np.where(finite, new_hi, hi), np.where(finite, new_lo, 0.0)
        near = finite & (np.abs(q - np.floor(q) - 0.5) < 2.0 ** -28)
        if lead is not None:
            out_hi = np.where(out_hi == 0, np.where(lead == 0, lead, 0.0), out_hi)
    if exact is not None and near.any():
        positions = np.flatnonzero(near)
        for position, (h, low) in zip(positions, exact(positions)):
            out_hi.flat[position], out_lo.flat[position] = h, low
    return out_hi, out_lo


def _fraction(hi, lo, position):
    """The exact value hi + lo at a flat position."""
    return Fraction(float(hi.flat[position])) + Fraction(float(lo.flat[position]))


def _round_fraction(value):
    """An exact (rational) value rounded to a 64-bit significand, ties to even, as (hi, lo)."""
    if value == 0:
        return 0.0, 0.0
    numerator, denominator = abs(value.numerator), value.denominator
    e = numerator.bit_length() - denominator.bit_length()
    if (numerator < denominator << e) if e >= 0 else (numerator << -e < denominator):
        e -= 1  # now 2^e <= |value| < 2^(e + 1)
    scale = Fraction(2) ** (e - 63)
    rounded = round(value / scale) * scale  # round() of a Fraction rounds half to even
    hi = float(rounded)
    return hi, float(rounded - Fraction(hi))


def _round_sqrt(value):
    """sqrt of an exact dyadic value >= 0 rounded to a 64-bit significand, as (hi, lo)."""
    if value == 0:
        return 0.0, 0.0
    numerator, s = value.numerator, value.denominator.bit_length() - 1  # value = numerator / 2^s
    if s % 2:
        numerator, s = numerator * 2, s + 1
    t = max(0, (140 - numerator.bit_length()) // 2 + 1)  # 4^t numerator has at least 140 bits
    scaled = numerator << (2 * t)
    root = math.isqrt(scaled)
    inexact = root * root != scaled
    shift = root.bit_length() - 64
    keep, dropped, half = root >> shift, root & ((1 << shift) - 1), 1 << (shift - 1)
    if dropped > half or (dropped == half and (inexact or keep % 2)):
        keep += 1
    rounded = Fraction(keep) * Fraction(2) ** (shift - s // 2 - t)
    hi = float(rounded)
    return hi, float(rounded - Fraction(hi))
##########################################################################################
# EMULATED LONG DOUBLE
##########################################################################################
class LongDouble:
    """An array of x87 long doubles as two double arrays, hi + lo (lo is 0 for NaN and Inf)."""

    __array_ufunc__ = None  # numpy arrays on the left of an operator defer to this class

    def __init__(self, hi, lo=None):
        self.hi = np.asarray(hi, dtype=float)
        self.lo = np.zeros_like(self.hi) if lo is None else np.asarray(lo, dtype=float)

    @property
    def shape(self):
        return self.hi.shape

    @property
    def size(self):
        return self.hi.size

    def __len__(self):
        return len(self.hi)

    def __getitem__(self, index):
        return LongDouble(self.hi[index], self.lo[index])

    def __neg__(self):
        return LongDouble(-self.hi, -self.lo)

    def __add__(self, other):
        other = _as_long_double(other)
        ah, al, bh, bl = np.broadcast_arrays(self.hi, self.lo, other.hi, other.lo)
        with np.errstate(invalid="ignore", over="ignore"):
            s, e = _two_sum(ah, bh)
            t, f = _two_sum(al, bl)
            s, e = _fast_two_sum(s, e + t)
            s, e = _fast_two_sum(s, e + f)
            # an Inf or NaN term (its lo is 0) or a sum beyond the double range gives the IEEE
            # sum, as the x87 unit (-Inf + 1 is -Inf), where the error terms above are NaN
            plain = ah + bh
            s = np.where(np.isfinite(plain), s, plain)
            finite = np.isfinite(s)
        def exact(positions):
            return [_round_fraction(_fraction(ah, al, i) + _fraction(bh, bl, i)) for i in positions]
        return LongDouble(*_round64(s, np.where(finite, e, 0.0), exact, plain))

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-_as_long_double(other))

    def __rsub__(self, other):
        return _as_long_double(other) + (-self)

    def __mul__(self, other):
        other = _as_long_double(other)
        ah, al, bh, bl = np.broadcast_arrays(self.hi, self.lo, other.hi, other.lo)
        with np.errstate(invalid="ignore", over="ignore"):
            p, e = _two_prod(ah, bh)
            # |al| and |bl| are at most 2^-53 of ah and bh, so ah * bl and al * bh rounded to
            # double are off by 2^-106 of p, and the tail by 2^-102 of p at most: 2^-38 of an
            # ulp, far inside _round64's 2^-28 (their exact errors, as two_prod gives them, would
            # change nothing)
            s, t = _fast_two_sum(p, e + (ah * bl + al * bh) + al * bl)
            finite = np.isfinite(p)
        def exact(positions):
            return [_round_fraction(_fraction(ah, al, i) * _fraction(bh, bl, i)) for i in positions]
        return LongDouble(*_round64(np.where(finite, s, p), np.where(finite, t, 0.0), exact, p))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _as_long_double(other)
        ah, al, bh, bl = np.broadcast_arrays(self.hi, self.lo, other.hi, other.lo)
        a, b = LongDouble(ah, al), LongDouble(bh, bl)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            q1 = ah / bh
            r = _dd_sub(a, _times_double(b, q1))
            q2 = r.hi / bh
            r = _dd_sub(r, _times_double(b, q2))
            q3 = r.hi / bh
            s, e = _fast_two_sum(q1, q2)
            s, e = _fast_two_sum(s, e + q3)
            regular = np.isfinite(q1) & (bh != 0) & np.isfinite(s)
        def exact(positions):
            return [_round_fraction(_fraction(ah, al, i) / _fraction(bh, bl, i)) for i in positions]
        return LongDouble(*_round64(np.where(regular, s, q1), np.where(regular, e, 0.0), exact, q1))

    def __rtruediv__(self, other):
        return _as_long_double(other) / self

    def __eq__(self, other):
        other = _as_long_double(other)
        return (self.hi == other.hi) & (self.lo == other.lo)

    def __lt__(self, other):
        other = _as_long_double(other)
        return (self.hi < other.hi) | ((self.hi == other.hi) & (self.lo < other.lo))

    def __gt__(self, other):
        return _as_long_double(other) < self

    def __le__(self, other):
        return ~(self > other)

    def __ge__(self, other):
        return ~(self < other)

    def __float__(self):
        return float(self.hi)


def _as_long_double(value):
    return value if isinstance(value, LongDouble) else LongDouble(value)


def _times_double(a, q):
    """a * q for a double q, to about 2^-106, not rounded (the division's remainders)."""
    p, e = _two_prod(a.hi, q)
    s, t = _fast_two_sum(p, e + a.lo * q)
    return LongDouble(np.where(np.isfinite(p), s, p), np.where(np.isfinite(p), t, 0.0))


def _dd_sub(a, b):
    """a - b to about 2^-106, not rounded."""
    s, e = _two_sum(a.hi, -b.hi)
    t, f = _two_sum(a.lo, -b.lo)
    s, e = _fast_two_sum(s, e + t)
    s, e = _fast_two_sum(s, e + f)
    finite = np.isfinite(s)
    return LongDouble(s, np.where(finite, e, 0.0))


def _sqrt(a):
    with np.errstate(invalid="ignore", divide="ignore"):
        s1 = np.sqrt(a.hi)
        p, e = _two_prod(s1, s1)
        s2 = (((a.hi - p) - e) + a.lo) / (2 * s1)
        s, t = _fast_two_sum(s1, s2)
        regular = np.isfinite(s1) & (s1 > 0)
    def exact(positions):
        return [_round_sqrt(_fraction(a.hi, a.lo, i)) for i in positions]
    return LongDouble(*_round64(np.where(regular, s, s1), np.where(regular, t, 0.0), exact, s1))


def _lowest_bit(parts):
    """The lowest e with a bit 2^e set in one of the nonzero finite doubles parts, or None."""
    nonzero = parts[parts != 0]
    if nonzero.size == 0:
        return None
    mantissa, exponent = np.frexp(nonzero)
    integer = np.abs(mantissa * 2.0 ** 53).astype(np.int64)
    return int((np.frexp((integer & -integer).astype(float))[1] - 1 + exponent - 53).min())


def _exact_sum(a, axis):
    """
    a's sum along axis when no partial sum can round (all parts multiples of 2^g with a total of
    absolute values below 2^(g + 62)), as integers; else None. Data of integers or halves added
    in order then cost one pass instead of one per row. g is at most the lowest bit of any part,
    so a look at the first parts rules out most other sums before the full pass.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        bound = np.max(np.sum(np.abs(a.hi) + np.abs(a.lo), axis=axis), initial=0.0) * (1 + 1e-9)
    if not np.isfinite(bound):  # a NaN or Inf, or a sum beyond the double range
        return None
    if bound == 0:
        return LongDouble(np.sum(a.hi, axis=axis))
    first = _lowest_bit(np.concatenate([a.hi.flat[:64], a.lo.flat[:64]]))
    with np.errstate(over="ignore"):  # 2^(g + 62) beyond the double range is Inf
        if first is not None and bound >= np.ldexp(1.0, first + 62):
            return None
        g = _lowest_bit(np.concatenate([a.hi.ravel(), a.lo.ravel()]))
        if bound >= np.ldexp(1.0, g + 62):
            return None
    total = (np.ldexp(a.hi, -g).astype(np.int64).sum(axis=axis)
             + np.ldexp(a.lo, -g).astype(np.int64).sum(axis=axis))
    hi = total.astype(float)
    lo = (total - hi.astype(np.int64)).astype(float)
    return LongDouble(np.ldexp(hi, g), np.ldexp(lo, g))
##########################################################################################
# R's LONG DOUBLE OPERATIONS (native or emulated)
##########################################################################################
def array(values):
    """values (doubles) as long doubles: numpy's where it is the x87 type, else emulated."""
    if _emulate:
        return LongDouble(np.asarray(values, dtype=float))
    return np.asarray(values, dtype=float).astype(np.longdouble)


def sqrt(value):
    """sqrtl()."""
    if isinstance(value, LongDouble):
        return _sqrt(value)
    return np.sqrt(value)


def seq_sum(values, axis=0):
    """
    R's long double sum += values[k] in order along axis (np.sum adds pairwise, np.cumsum in
    order); 0 for no values. R's sum starts at 0, so a zero sum is +0, also of -0 terms: adding 0
    at the end gives that sign and changes nothing else. Inf - Inf is NaN without a warning, as in
    R.
    """
    if not isinstance(values, LongDouble):
        values = np.asarray(values, dtype=np.longdouble)
        if values.shape[axis] == 0:
            return np.sum(values, axis=axis)
        with np.errstate(invalid="ignore"):
            total = np.cumsum(values, axis=axis)
        return np.take(total, -1, axis=axis) + 0.0
    if values.shape[axis] == 0:
        return LongDouble(np.sum(values.hi, axis=axis))
    total = _exact_sum(values, axis)
    if total is None:
        hi, lo = np.moveaxis(values.hi, axis, 0), np.moveaxis(values.lo, axis, 0)
        with np.errstate(over="ignore"):  # a total of absolute values beyond the double range
            in_range = np.all(np.isfinite(hi)) and np.sum(np.abs(hi)) < 1e300
        if in_range:
            pair = _scalar_seq_sum(hi.ravel(), lo.ravel()) if hi[0].size == 1 else None
            if pair is None:
                total = _finite_seq_sum(hi, lo)
            else:  # one column
                total = LongDouble(np.full(hi.shape[1:], pair[0]), np.full(hi.shape[1:], pair[1]))
        else:
            total = LongDouble(hi[0], lo[0])
            for k in range(1, hi.shape[0]):
                total = total + LongDouble(hi[k], lo[k])
    return LongDouble(total.hi + 0.0, total.lo + 0.0)


def _finite_seq_sum(hi, lo):
    """
    seq_sum's loop for finite terms whose sums can't overflow: LongDouble.__add__ and _round64
    without their checks for NaN, Inf and zero (frexp(0) is 0, so a zero rounds to itself). The
    sums are kept as arrays of at least one dimension: the exact rounding writes into them, which
    a numpy scalar (the sum of 1-D terms) would ignore.
    """
    shape = hi.shape[1:]
    hi, lo = hi.reshape(hi.shape[0], math.prod(shape)), lo.reshape(lo.shape[0], math.prod(shape))
    s_hi, s_lo = hi[0].copy(), lo[0].copy()
    for k in range(1, hi.shape[0]):
        bh, bl = hi[k], lo[k]
        s = s_hi + bh
        bb = s - s_hi
        e = (s_hi - (s - bb)) + (bh - bb)
        t = s_lo + bl
        bb = t - s_lo
        f = (s_lo - (t - bb)) + (bl - bb)
        e = e + t
        u = s + e
        e = e - (u - s)
        e = e + f
        s = u + e
        e = e - (s - u)
        mantissa, exponent = np.frexp(s)
        ulp = np.ldexp(1.0, exponent - 64 - ((np.abs(mantissa) == 0.5) & (e * s < 0)))
        q = e / ulp
        r = np.rint(q)
        near = np.abs(q - r) > 0.5 - 2.0 ** -28
        r = r * ulp
        new_hi = s + r
        new_lo = r - (new_hi - s)
        if near.any():  # within 2^-28 of an ulp from a midpoint: round the exact sum
            positions = np.flatnonzero(near)
            # where s + e is the exact sum, rint() above already rounded it correctly (ties to
            # even); only the others need the exact rational sum
            exact_dd = _dd_sum_is_exact(s_hi.flat[positions], s_lo.flat[positions],
                                        bh.flat[positions], bl.flat[positions])
            for position in positions[~exact_dd]:
                exact = _fraction(s_hi, s_lo, position) + _fraction(bh, bl, position)
                new_hi.flat[position], new_lo.flat[position] = _round_fraction(exact)
        s_hi, s_lo = new_hi, new_lo
    return LongDouble(s_hi.reshape(shape), s_lo.reshape(shape))


def _scalar_seq_sum(hi, lo):
    """
    _finite_seq_sum for one column, in Python floats: the same IEEE double operations, which for
    one value per step take a fraction of numpy's time. Returns (hi, lo) of the sum, or None when
    a step leaves the double range (an ulp below the smallest double), where the caller's numpy
    loop gives its own results.
    """
    s_hi, s_lo = float(hi[0]), float(lo[0])
    limit = 0.5 - 2.0 ** -28
    try:
        for bh, bl in zip(hi[1:].tolist(), lo[1:].tolist()):
            s = s_hi + bh
            bb = s - s_hi
            e = (s_hi - (s - bb)) + (bh - bb)
            t = s_lo + bl
            bb = t - s_lo
            f = (s_lo - (t - bb)) + (bl - bb)
            e = e + t
            u = s + e
            e = e - (u - s)
            e = e + f
            s = u + e
            e = e - (s - u)
            mantissa, exponent = math.frexp(s)
            ulp = math.ldexp(1.0, exponent - 64 - (abs(mantissa) == 0.5 and e * s < 0))
            q = e / ulp
            r = round(q)  # half to even, as np.rint
            near = abs(q - r) > limit
            r = r * ulp
            new_hi = s + r
            new_lo = r - (new_hi - s)
            if near and not _dd_sum_is_exact(s_hi, s_lo, bh, bl):
                exact = Fraction(s_hi) + Fraction(s_lo) + Fraction(bh) + Fraction(bl)
                new_hi, new_lo = _round_fraction(exact)
            s_hi, s_lo = new_hi, new_lo
    except (ZeroDivisionError, OverflowError, ValueError):
        return None
    return s_hi, s_lo


def _dd_sum_is_exact(ah, al, bh, bl):
    """
    Whether _finite_seq_sum's double-double sum of (ah, al) and (bh, bl) is exact: its two rounded
    additions (e + t and e + f) lose nothing and its two fast_two_sum steps meet their condition
    (the first term at least as large as the second, or zero). Then s + e is the exact sum. For
    arrays or Python floats alike.
    """
    s = ah + bh
    bb = s - ah
    e = (ah - (s - bb)) + (bh - bb)
    t = al + bl
    bb = t - al
    f = (al - (t - bb)) + (bl - bb)
    x = e + t
    bb = x - e
    exact = ((e - (x - bb)) + (t - bb)) == 0
    exact &= (abs(s) >= abs(x)) | (s == 0)
    u = s + x
    e = x - (u - s)
    y = e + f
    bb = y - e
    exact &= ((e - (y - bb)) + (f - bb)) == 0
    exact &= (abs(u) >= abs(y)) | (u == 0)
    return exact


def to_double(value):
    """R's (double) cast of a long double: rounded to the nearest double, as an array of float."""
    if isinstance(value, LongDouble):
        return value.hi.copy() if value.hi.ndim else float(value.hi)
    return np.asarray(value).astype(float) if np.ndim(value) else float(value)


def concatenate(arrays, axis=0):
    """np.concatenate for long doubles."""
    if any(isinstance(a, LongDouble) for a in arrays):
        arrays = [_as_long_double(a) for a in arrays]
        return LongDouble(np.concatenate([a.hi for a in arrays], axis=axis),
                          np.concatenate([a.lo for a in arrays], axis=axis))
    return np.concatenate(arrays, axis=axis)


def where(condition, a, b):
    """np.where for long doubles."""
    if isinstance(a, LongDouble) or isinstance(b, LongDouble):
        a, b = _as_long_double(a), _as_long_double(b)
        return LongDouble(np.where(condition, a.hi, b.hi), np.where(condition, a.lo, b.lo))
    return np.where(condition, a, b)


@contextlib.contextmanager
def emulated(on=True):
    """Within the block, emulate the long double (on) or use numpy's (off), as another platform."""
    global _emulate
    saved = _emulate
    _emulate = on
    try:
        yield
    finally:
        _emulate = saved
