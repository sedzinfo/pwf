"""Private module: R's random number generators, reproduced bit for bit.

pwf must give the same numbers as rwf. Everything random in R (``set.seed``,
``runif``, ``rnorm``, ``sample``, ``parallel::nextRNGStream``) is a fixed
algorithm, so it can be ported exactly. numpy's generators are different
algorithms, which is why pwf's random results differ from rwf's today.

Ported from the R sources (https://github.com/wch/r-source), which are GPL-2 or
GPL-3 like pwf:

* ``src/main/RNG.c``: ``RNG_Init`` (initial scrambling of the seed), the
  Mersenne-Twister (``MT_genrand``, Matsumoto and Nishimura) and L'Ecuyer-CMRG
  (``unif_rand``) generators, ``fixup``, ``RNGkind``, ``rbits`` and
  ``R_unif_index`` (sample.kind "Rejection").
* ``src/nmath/snorm.c``: ``norm_rand`` with normal.kind "Inversion".
* ``src/nmath/qnorm.c``: ``qnorm5`` (Wichura's algorithm AS 241).
* ``src/nmath/sexp.c``, ``rgamma.c``, ``rt.c`` and ``rbinom.c``: ``rexp``, ``rt`` (with the gamma deviates
  of ``rchisq``) and ``rbinom``, as in R 4.6. ``stats/src/random.c`` recycles their arguments.
* ``src/main/random.c``: ``do_sample`` and ``do_sample2`` (``sample.int``).
* ``src/library/parallel/R/RngStream.R`` and ``src/library/parallel/src/rngstream.c``:
  ``nextRNGStream`` and ``nextRNGSubStream`` (L'Ecuyer, Simard, Chen and
  Kelton, 2002).

Supported: the R defaults (Mersenne-Twister, "Inversion", "Rejection") and
"L'Ecuyer-CMRG". ``sample(prob=)`` is ported too (heapsort ``revsort``, Walker alias). Not ported: the other kinds and the other distributions.
The state is kept as R keeps it: ``.Random.seed`` (see ``RRandom.random_seed``).

Speed: nothing here changes a number, only how fast the numbers come. Mersenne-Twister words come
from numpy's ``MT19937`` bit generator loaded with R's state (it is the same algorithm, so
``random_raw()`` is R's 32-bit stream at C speed). L'Ecuyer-CMRG is a linear recurrence, so a long run is
cut into lanes whose start states come from matrix powers (jump ahead), and the lanes run side by side
in numpy. Sampling draws the uniforms in blocks and applies R's rejection rule in bulk, never drawing
more uniforms than R would (a block is never larger than what is still certainly needed), so the state
afterwards is R's state.
"""

from __future__ import annotations

import math
import os
import time
import warnings
from typing import Sequence

import numpy as np

__all__ = ["RRandom", "qnorm", "next_rng_stream", "next_rng_substream", "set_seed", "get_rng"]

_N = 624
_M = 397
_MATRIX_A = np.uint32(0x9908B0DF)
_UPPER = np.uint32(0x80000000)
_LOWER = np.uint32(0x7FFFFFFF)
_I2_32M1 = 2.328306437080797e-10  # 1 / (2^32 - 1)
_MT_NORM = 2.3283064365386963e-10  # 2^-32

_M1 = 4294967087
_M2 = 4294944443
_NORMC = 2.328306549295727688e-10
_A12 = 1403580
_A13N = 810728
_A21 = 527612
_A23N = 1370589

_BIG = 134217728  # 2^27, snorm.c
_BLOCK = 1 << 15  # draws per block in rnorm: keeps the arrays in cache
_SUPER = 1 << 20  # draws per block of uniforms in rnorm
_LEC_BULK = 600  # below this many draws the plain loop is faster than the jump-ahead lanes
_SMALL_CHUNK = 24  # sample() without replacement: fewer attempts than this are drawn one at a time

_A1P76 = ((82758667, 1871391091, 4127413238), (3672831523, 69195019, 1871391091),
          (3672091415, 3528743235, 69195019))
_A2P76 = ((1511326704, 3759209742, 1610795712), (4292754251, 1511326704, 3889917532),
          (3859662829, 4292754251, 3708466080))
_A1P127 = ((2427906178, 3580155704, 949770784), (226153695, 1230515664, 3580155704),
           (1988835001, 986791581, 1230515664))
_A2P127 = ((1464411153, 277697599, 1610723613), (32183930, 1464411153, 1022607788),
           (2824425944, 32183930, 2093834863))

# exp_rand (sexp.c): the sums of log(2)^k / k! for k = 1, 2, ...
_EXP_Q = (0.6931471805599453, 0.9333736875190459, 0.9888777961838675, 0.9984959252914960, 0.9998292811061389,
          0.9999833164100727, 0.9999985691438767, 0.9999998906925558, 0.9999999924734159, 0.9999999995283275,
          0.9999999999728814, 0.9999999999985598, 0.9999999999999289, 0.9999999999999968, 0.9999999999999999, 1.0)
# rgamma (rgamma.c): the coefficients of q0 and of the quotient q, highest power first, for Horner's rule
_GAMMA_Q = (2.424e-4, 2.4511e-4, -7.388e-5, 0.00144121, 0.00801191, 0.02083148, 0.04166669)
_GAMMA_A = (0.1233795, -0.1367177, 0.1423657, -0.1662921, 0.2000062, -0.250003, 0.3333333)
_INT_MAX = 2147483647

_MT = "Mersenne-Twister"
_LECUYER = "L'Ecuyer-CMRG"
# kind index of RNG.c (Mersenne-Twister 3, L'Ecuyer-CMRG 7); .Random.seed[1] = kind + 100 * 4 (Inversion) + 10000 * 1 (Rejection)
_KIND_CODE = {_MT: 3, _LECUYER: 7}
_SEED_CODE = {_MT: 10403, _LECUYER: 10407}  # as in .Random.seed[1]


# Coefficients of qnorm5 (AS 241), highest power first, for Horner's rule in R's order of operations.
_QC_NUM = (2509.0809287301226727, 33430.575583588128105, 67265.770927008700853, 45921.953931549871457,
           13731.693765509461125, 1971.5909503065514427, 133.14166789178437745, 3.387132872796366608)
_QC_DEN = (5226.495278852854561, 28729.085735721942674, 39307.89580009271061, 21213.794301586595867,
           5394.1960214247511077, 687.1870074920579083, 42.313330701600911252, 1.0)
_QT_NUM1 = (7.7454501427834140764e-4, .0227238449892691845833, .24178072517745061177, 1.27045825245236838258,
            3.64784832476320460504, 5.7694972214606914055, 4.6303378461565452959, 1.42343711074968357734)
_QT_DEN1 = (1.05075007164441684324e-9, 5.475938084995344946e-4, .0151986665636164571966, .14810397642748007459,
            .68976733498510000455, 1.6763848301838038494, 2.05319162663775882187, 1.0)
_QT_NUM2 = (2.01033439929228813265e-7, 2.71155556874348757815e-5, .0012426609473880784386, .026532189526576123093,
            .29656057182850489123, 1.7848265399172913358, 5.4637849111641143699, 6.6579046435011037772)
_QT_DEN2 = (2.04426310338993978564e-15, 1.4215117583164458887e-7, 1.8463183175100546818e-5, 7.868691311456132591e-4,
            .0148753612908506148525, .13692988092273580531, .59983220655588793769, 1.0)


def _horner(r: np.ndarray, coef: Sequence[float]) -> np.ndarray:
    """``(((r * c0 + c1) * r + c2) * r + ...)``, the operations in the order of R's C code, in place."""
    acc = r * coef[0]
    acc += coef[1]
    for c in coef[2:]:
        acc *= r
        acc += c
    return acc


def _qnorm_far_tail(lp: float, r: float) -> float:
    """R's qnorm branch for ``r = sqrt(-log(p)) > 27`` (nmath/qnorm.c, R >= 4.3), as the C code."""
    if r >= 6.4e8:
        return r * math.sqrt(2.0)
    m2pi = 2.0 * math.pi  # R's M_2PI
    s2 = -(lp * 2.0)
    x2 = s2 - math.log(m2pi * s2)
    if r < 36000.0:
        x2 = s2 - math.log(m2pi * x2) - 2.0 / (2.0 + x2)
        if r < 840.0:
            x2 = s2 - math.log(m2pi * x2) + 2 * math.log1p(-(1 - 1 / (4 + x2)) / (2.0 + x2))
            if r < 109.0:
                x2 = s2 - math.log(m2pi * x2) + 2 * math.log1p(-(1 - (1 - 5 / (6 + x2)) / (4.0 + x2)) / (2.0 + x2))
                if r < 55.0:
                    x2 = s2 - math.log(m2pi * x2) + 2 * math.log1p(
                        -(1 - (1 - (5 - 9 / (8.0 + x2)) / (6.0 + x2)) / (4.0 + x2)) / (2.0 + x2))
    return math.sqrt(x2)


def qnorm(p: np.ndarray | float) -> np.ndarray:
    """``qnorm(p)`` of R (``qnorm5`` with mu = 0, sigma = 1, lower tail, not log).

    Wichura's algorithm AS 241, with the operations in the order of R's C code,
    so the result is the same double, elementwise, in the shape of ``p`` (a scalar gives a
    1-element array). Values outside [0, 1] and NaN give NaN, as in R.

    Examples
    --------
    >>> qnorm(np.array([[0.5, 0.975], [1e-10, 0.0]])).round(6).tolist()
    [[0.0, 1.959964], [-6.361341, -inf]]
    """
    p = np.atleast_1d(np.asarray(p, dtype=float))
    shape = p.shape
    p = p.ravel()  # the tail branch indexes by flat position; 2-D input needs the shape put back at the end
    q = p - 0.5
    out = np.empty_like(p)
    central = np.abs(q) <= 0.425
    if central.all():
        r = 0.180625 - q * q
        out[:] = q * _horner(r, _QC_NUM) / _horner(r, _QC_DEN)
        return out.reshape(shape)
    if central.any():
        qc = q[central]
        r = 0.180625 - qc * qc
        out[central] = qc * _horner(r, _QC_NUM) / _horner(r, _QC_DEN)
    tail = np.flatnonzero(~central)
    pt = p[tail]
    qt = q[tail]
    res = np.full(len(tail), np.nan)  # NaN in, NaN out (R's branch for NaN ends in NaN)
    res[pt == 0.0] = -math.inf
    res[pt == 1.0] = math.inf
    ok = np.flatnonzero((pt > 0.0) & (pt < 1.0))
    if len(ok):
        arg = np.where(qt[ok] > 0, 1.0 - pt[ok], pt[ok])
        # math.log is libm's log, as in R's C code; numpy's SIMD log may differ in the last bit
        lp = np.fromiter(map(math.log, arg.tolist()), dtype=float, count=len(ok))
        r = np.sqrt(-lp)
        val = np.empty(len(ok))
        near = r <= 5.0
        rn = r[near] + -1.6
        val[near] = _horner(rn, _QT_NUM1) / _horner(rn, _QT_DEN1)
        rf = r[~near] + -5.0
        val[~near] = _horner(rf, _QT_NUM2) / _horner(rf, _QT_DEN2)
        for i in np.flatnonzero(r > 27.0):  # p < ~2.5e-317 (denormals): R >= 4.3 has its own asymptotic branch
            val[i] = _qnorm_far_tail(float(lp[i]), float(r[i]))
        res[ok] = np.where(qt[ok] < 0.0, -val, val)
    out[tail] = res
    return out.reshape(shape)


def _mat_vec(a: Sequence[Sequence[int]], s: Sequence[int], m: int) -> list[int]:
    """The accumulate-and-reduce product of rngstream.c (same result as (A s) mod m)."""
    res = []
    for row in a:
        tmp = 0
        for j in range(3):
            tmp += row[j] * s[j]
            tmp %= m
        res.append(tmp)
    return res


def _to_int32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def _advance(seed: Sequence[int], a1: Sequence[Sequence[int]], a2: Sequence[Sequence[int]]) -> list[int]:
    seed = [int(v) for v in seed]
    if len(seed) != 7 or seed[0] % 100 != 7:
        raise ValueError("invalid value of 'seed': an L'Ecuyer-CMRG .Random.seed of 7 integers is needed")
    s = [v & 0xFFFFFFFF for v in seed[1:]]
    n1 = _mat_vec(a1, s[:3], _M1)
    n2 = _mat_vec(a2, s[3:], _M2)
    return [seed[0]] + [_to_int32(v) for v in n1 + n2]


def next_rng_stream(seed: Sequence[int]) -> list[int]:
    """``parallel::nextRNGStream(seed)``: the seed of the next stream (2^127 steps on).

    ``seed`` is an L'Ecuyer-CMRG ``.Random.seed``: 7 integers, the first one the kind code.
    """
    return _advance(seed, _A1P127, _A2P127)


def next_rng_substream(seed: Sequence[int]) -> list[int]:
    """``parallel::nextRNGSubStream(seed)``: the seed of the next substream (2^76 steps on)."""
    return _advance(seed, _A1P76, _A2P76)


def _mat_mul(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]], m: int) -> list[list[int]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) % m for j in range(3)] for i in range(3)]


def _mat_pow(a: Sequence[Sequence[int]], e: int, m: int) -> list[list[int]]:
    res = [[int(i == j) for j in range(3)] for i in range(3)]
    base = [list(r) for r in a]
    while e:
        if e & 1:
            res = _mat_mul(res, base, m)
        base = _mat_mul(base, base, m)
        e >>= 1
    return res


def _lec_recurrence(state: Sequence[int], coef: Sequence[int], m: int, n: int) -> np.ndarray:
    """The next ``n`` terms of ``s[t] = (c0 * s[t-3] + c1 * s[t-2] + c2 * s[t-1]) mod m``.

    ``state`` is ``(s[-3], s[-2], s[-1])``. One component of L'Ecuyer-CMRG is such a recurrence, so the
    ``n`` steps are cut into ``lanes`` runs of ``length`` steps: lane k starts from the state after
    ``k * length`` steps (matrix power, exact Python integers), and the lanes advance together as numpy
    vectors. Every product stays below 2^63, so the int64 arithmetic is exact and the terms are those
    of the one-step-at-a-time loop of RNG.c.
    """
    lanes = int(math.sqrt(n)) + 1
    length = -(-n // lanes)
    step = [[0, 1, 0], [0, 0, 1], [c % m for c in coef]]
    jump = _mat_pow(step, length, m)
    starts = [[int(v) for v in state]]
    for _ in range(lanes - 1):
        v0, v1, v2 = starts[-1]
        starts.append([(r[0] * v0 + r[1] * v1 + r[2] * v2) % m for r in jump])
    buf = np.empty((length + 3, lanes), dtype=np.int64)
    buf[:3] = np.array(starts, dtype=np.int64).T
    terms = [(k, c) for k, c in enumerate(coef) if c != 0]  # two non-zero coefficients per component
    (k0, c0), (k1, c1) = terms
    tmp = np.empty(lanes, dtype=np.int64)
    for t in range(3, length + 3):
        row = buf[t]
        np.multiply(buf[t - 3 + k0], c0, out=row)
        np.multiply(buf[t - 3 + k1], c1, out=tmp)
        row += tmp
        np.remainder(row, m, out=row)  # non-negative for m > 0, as R's "if (p < 0) p += m"
    return buf[3:].T.reshape(-1)[:n]  # lane k holds terms k * length ...


def _revsort(a: list[float], ib: list[int]) -> None:
    """``revsort`` of sort.c: heapsort into descending order, ``ib`` permuted alongside (ties as in R)."""
    n = len(a)
    if n <= 1:
        return
    a.insert(0, 0.0)  # R decrements the pointers: 1-based
    ib.insert(0, 0)
    l = (n >> 1) + 1
    ir = n
    while True:
        if l > 1:
            l -= 1
            ra = a[l]
            ii = ib[l]
        else:
            ra = a[ir]
            ii = ib[ir]
            a[ir] = a[1]
            ib[ir] = ib[1]
            ir -= 1
            if ir == 1:
                a[1] = ra
                ib[1] = ii
                break
        i = l
        j = l << 1
        while j <= ir:
            if j < ir and a[j] > a[j + 1]:
                j += 1
            if ra > a[j]:
                a[i] = a[j]
                ib[i] = ib[j]
                i = j
                j += i
            else:
                j = ir + 1
        a[i] = ra
        ib[i] = ii
    del a[0]
    del ib[0]


def _fixup_prob(prob: Sequence[float], require_k: int, replace: bool) -> list[float]:
    """``FixupProb`` of random.c: check and rescale to sum 1 (sum over the positive entries, in order)."""
    p = [float(v) for v in prob]
    total = 0.0
    npos = 0
    for v in p:
        if not math.isfinite(v):
            raise ValueError("NA in probability vector")
        if v < 0.0:
            raise ValueError("negative probability")
        if v > 0.0:
            npos += 1
            total += v
    if npos == 0 or (not replace and require_k > npos):
        raise ValueError("too few positive probabilities")
    return [v / total for v in p]


def _r_and(*values: bool | None) -> bool | None:
    """R's ``a && b && ...`` of logicals, with None for NA: FALSE wins, then NA, then TRUE.

    Examples
    --------
    >>> _r_and(None, False), _r_and(None, True), _r_and(True, True)
    (False, None, True)
    """
    if any(v is False for v in values):
        return False
    return None if any(v is None for v in values) else True


def _r_as_integer(value: float) -> int | None:
    """R's ``asInteger()`` of a double (``IntegerFromReal``): truncated towards 0; None (NA) for NaN, and for a
    value outside the integer range with R's warning "NAs introduced by coercion to integer range".

    Examples
    --------
    >>> _r_as_integer(2.7), _r_as_integer(float("nan"))
    (2, None)
    """
    value = float(value)
    if math.isnan(value):
        return None
    if value >= 2147483648.0 or value <= -2147483648.0:
        warnings.warn("NAs introduced by coercion to integer range", RuntimeWarning, stacklevel=3)
        return None
    return int(value)


class RRandom:
    """A random number generator that gives the numbers R gives.

    Parameters
    ----------
    seed : int, optional
        If given, ``set_seed(seed)`` is called. Without it the generator seeds itself
        from the clock and the process id the first time it is used, as R does
        (``Randomize``), so its stream is a valid R stream that differs from run to run.
    kind : str
        ``"Mersenne-Twister"`` (R's default) or ``"L'Ecuyer-CMRG"``; normal.kind
        is always "Inversion" and sample.kind "Rejection", R's defaults since 3.6.

    Examples
    --------
    >>> r = RRandom(1)
    >>> r.runif(3).round(7).tolist()     # set.seed(1); runif(3)
    [0.2655087, 0.3721239, 0.5728534]
    >>> RRandom(1).sample(10, 3).tolist()       # set.seed(1); sample(10, 3)
    [9, 4, 7]
    """

    def __init__(self, seed: int | None = None, kind: str = _MT) -> None:
        if kind not in _KIND_CODE:
            raise ValueError(f"kind must be one of {list(_KIND_CODE)}")
        self.kind = kind
        # R's Mersenne-Twister state (mt, mti) lives in numpy's bit generator: same algorithm, C speed
        self._bg = np.random.MT19937()
        self._set_mt(np.zeros(_N, dtype=np.uint32), _N)
        self._lec = [0] * 6
        self._seeded = False
        if seed is not None:
            self.set_seed(seed)

    # ------------------------------------------------------------------ seeding
    def _set_mt(self, key: np.ndarray, pos: int) -> None:
        self._bg.state = {"bit_generator": "MT19937", "state": {"key": np.asarray(key, dtype=np.uint32), "pos": int(pos)}}

    @property
    def _mt(self) -> np.ndarray:
        """R's ``mt`` words (read only; the state lives in the bit generator)."""
        return self._bg.state["state"]["key"]

    @property
    def _mti(self) -> int:
        """R's ``mti`` (read only)."""
        return int(self._bg.state["state"]["pos"])

    def _init(self, seed: int) -> None:
        """``RNG_Init`` of RNG.c: scramble the seed, fill the state with a linear congruence."""
        seed = int(seed) & 0xFFFFFFFF
        for _ in range(50):
            seed = (69069 * seed + 1) & 0xFFFFFFFF
        if self.kind == _MT:
            seeds = []
            for _ in range(_N + 1):
                seed = (69069 * seed + 1) & 0xFFFFFFFF
                seeds.append(seed)
            # i_seed[0] (mti) is overwritten by FixupSeeds
            self._set_mt(np.array(seeds[1:], dtype=np.uint32), _N)
        else:
            lec = []
            for _ in range(6):
                seed = (69069 * seed + 1) & 0xFFFFFFFF
                while seed >= _M2:
                    seed = (69069 * seed + 1) & 0xFFFFFFFF
                lec.append(seed)
            self._lec = lec
        self._seeded = True

    def set_seed(self, seed: int) -> "RRandom":
        """``set.seed(seed)`` for the current kind (default kinds otherwise). Returns self."""
        self._init(int(seed))
        return self

    def rng_kind(self, kind: str) -> "RRandom":
        """``RNGkind(kind)``: switch generator; the new seed comes from one draw of the old one.

        After ``RNGkind("L'Ecuyer-CMRG")`` R's state depends on the old state, which is
        why R code calls ``set.seed()`` right after it; so do the same here.
        """
        if kind not in _KIND_CODE:
            raise ValueError(f"kind must be one of {list(_KIND_CODE)}")
        self._ensure_seed()
        u = float(self._unif(1)[0])
        self.kind = kind
        self._init(int(u * 4294967295.0))
        return self

    @property
    def random_seed(self) -> list[int]:
        """``.Random.seed``: the kind code followed by the generator state, as signed ints."""
        self._ensure_seed()
        if self.kind == _LECUYER:
            return [_SEED_CODE[_LECUYER]] + [_to_int32(v) for v in self._lec]
        st = self._bg.state["state"]
        return [_SEED_CODE[_MT], int(st["pos"])] + [_to_int32(int(v)) for v in st["key"]]

    @random_seed.setter
    def random_seed(self, value: Sequence[int]) -> None:
        """``assign(".Random.seed", value)``, e.g. a seed from ``next_rng_stream``."""
        value = [int(v) for v in value]
        if value[0] % 100 == 7:
            self.kind = _LECUYER
            self._lec = [v & 0xFFFFFFFF for v in value[1:7]]
        elif value[0] % 100 == 3 and len(value) == _N + 2:
            self.kind = _MT
            self._set_mt(np.array([v & 0xFFFFFFFF for v in value[2:]], dtype=np.uint32), value[1])
        else:
            raise ValueError("unsupported .Random.seed")
        self._seeded = True

    @staticmethod
    def _time_seed() -> int:
        """``TimeToSeed`` of RNG.c: nanoseconds shifted left 16 xor seconds, xor pid shifted left 16 (32 bits)."""
        ns = time.time_ns()
        seed = (((ns % 1_000_000_000) << 16) ^ (ns // 1_000_000_000)) & 0xFFFFFFFF
        return seed ^ ((os.getpid() << 16) & 0xFFFFFFFF)

    def _ensure_seed(self) -> None:
        """R's ``GetRNGstate`` without a ``.Random.seed``: ``Randomize(kind)`` = ``RNG_Init(kind, TimeToSeed())``."""
        if not self._seeded:
            self._init(self._time_seed())

    # ------------------------------------------------------------------ uniforms
    def _lec_stream(self, n: int) -> np.ndarray:
        """The next ``n`` L'Ecuyer-CMRG outputs ``(p1 - p2) mod m1`` as integers, advancing the state."""
        a, b, c, d, e, f = self._lec
        if n < _LEC_BULK:
            out = np.empty(n, dtype=np.int64)
            for i in range(n):
                p1 = _A12 * b - _A13N * a
                p1 -= int(p1 / _M1) * _M1  # C division truncates toward zero
                if p1 < 0:
                    p1 += _M1
                a, b, c = b, c, p1
                p2 = _A21 * f - _A23N * d
                p2 -= int(p2 / _M2) * _M2
                if p2 < 0:
                    p2 += _M2
                d, e, f = e, f, p2
                out[i] = p1 - p2 if p1 > p2 else p1 - p2 + _M1
            self._lec = [a, b, c, d, e, f]
            return out
        s1 = _lec_recurrence((a, b, c), (-_A13N, _A12, 0), _M1, n)
        s2 = _lec_recurrence((d, e, f), (-_A23N, 0, _A21), _M2, n)
        a, b, c = (int(v) for v in s1[-3:])
        d, e, f = (int(v) for v in s2[-3:])
        self._lec = [a, b, c, d, e, f]
        out = s1 - s2
        out[out <= 0] += _M1  # R: p1 > p2 ? p1 - p2 : p1 - p2 + m1
        return out

    def _unif(self, n: int) -> np.ndarray:
        """``unif_rand()`` n times, with R's ``fixup`` to the open interval (0, 1)."""
        n = int(n)
        if n <= 0:
            return np.empty(0)
        self._ensure_seed()  # R seeds from the clock when it first needs a number, not for a zero-length request
        if self.kind == _LECUYER:
            x = self._lec_stream(n) * _NORMC
        else:
            # random_raw() is the 32-bit output of MT_genrand before the scaling; R scales by 2^-32
            x = self._bg.random_raw(n) * _MT_NORM
        # fixup: a zero becomes 0.5 * i2_32m1 and a one 1 - 0.5 * i2_32m1 (the generators never give a one)
        if x.min() <= 0.0:
            x[x <= 0.0] = 0.5 * _I2_32M1
        if x.max() >= 1.0:
            x[1.0 - x <= 0.0] = 1.0 - 0.5 * _I2_32M1
        return x

    @staticmethod
    def _vec_size(n) -> int:
        """The count of a random function: ``length(n)`` if ``n`` has length other than 1, else
        ``asVecSize(n)`` as random.c; R's error ``invalid arguments`` for NaN, infinite, negative or non-numeric."""
        if n is None:
            raise ValueError("invalid arguments")
        arr = np.asarray(n)
        if arr.size != 1:
            return int(arr.size)
        try:
            d = float(arr.reshape(-1)[0])
        except (TypeError, ValueError):
            raise ValueError("invalid arguments") from None
        if not math.isfinite(d) or d < 0 or d > 4.5e15:
            raise ValueError("invalid arguments")
        return int(d)  # truncated, as R: rnorm(2.7) has 2 values, rnorm(0.5) none

    @staticmethod
    def _recycled(x, n: int) -> np.ndarray | None:
        """Parameter ``x`` as floats recycled to length ``n`` (R's ``x[i %% length(x)]``); None if it has length 0."""
        a = np.asarray(x, dtype=float).reshape(-1)
        if a.size == 0:
            return None
        return a if a.size == n else a[np.arange(n) % a.size]

    def runif(self, n, min=0.0, max=1.0) -> np.ndarray:
        """``runif(n, min, max)`` of R, element by element as runif.c.

        An element with a non-finite bound or ``max < min`` is NaN (one warning ``NAs produced``) and
        draws nothing; ``min == max`` gives ``min`` and draws nothing; every other element draws one
        uniform. ``n`` may be an array (then its length is used), ``min`` and ``max`` are recycled, and a
        zero-length bound gives NA for all, as in R.

        Examples
        --------
        >>> RRandom(1).runif(2, [0, 5], [1, 5]).round(7).tolist()   # set.seed(1); runif(2, c(0, 5), c(1, 5))
        [0.2655087, 5.0]
        """
        n = self._vec_size(n)
        if n == 0:
            return np.empty(0)
        lo, hi = self._recycled(min, n), self._recycled(max, n)
        if lo is None or hi is None:
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
            return np.full(n, np.nan)
        with np.errstate(invalid="ignore"):  # NaN comparisons
            bad = ~(np.isfinite(lo) & np.isfinite(hi)) | (hi < lo)
            same = ~bad & (lo == hi)
        draw = ~(bad | same)
        out = np.full(n, np.nan)
        out[same] = lo[same]
        k = int(draw.sum())
        self._ensure_seed()  # R's GetRNGstate runs for any n > 0, also when no element draws
        if k:
            with np.errstate(over="ignore"):  # hi - lo may overflow to Inf, as in C, which is silent
                out[draw] = lo[draw] + (hi[draw] - lo[draw]) * self._unif(k)
        if bad.any():
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
        return out

    def rnorm(self, n, mean=0.0, sd=1.0) -> np.ndarray:
        """``rnorm(n, mean, sd)``: normal.kind "Inversion" (``norm_rand`` of snorm.c), element by element as rnorm.c.

        An element with a NaN mean or a NaN, infinite or negative ``sd`` is NaN (one warning ``NAs
        produced``); ``sd == 0`` or an infinite mean gives the mean; neither draws. Every other element
        draws two uniforms: ``u = (int)(BIG * u1) + u2`` then ``qnorm(u / BIG)``. ``n`` may be an array
        (then its length is used), ``mean`` and ``sd`` are recycled, and a zero-length argument gives NA for
        all with no draw, as in R.

        Examples
        --------
        >>> RRandom(1).rnorm(3, [0, 5, 0], [1, 0, 1]).round(7).tolist()  # set.seed(1); rnorm(3, c(0, 5, 0), c(1, 0, 1))
        [-0.6264538, 5.0, 0.1836433]
        """
        n = self._vec_size(n)
        if n == 0:
            return np.empty(0)
        mu, sg = self._recycled(mean, n), self._recycled(sd, n)
        if mu is None or sg is None:
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
            return np.full(n, np.nan)
        with np.errstate(invalid="ignore"):
            bad = np.isnan(mu) | ~np.isfinite(sg) | (sg < 0.0)
            const = ~bad & ((sg == 0.0) | ~np.isfinite(mu))
        draw = ~(bad | const)
        out = np.full(n, np.nan)
        out[const] = mu[const]
        k = int(draw.sum())
        self._ensure_seed()  # R's GetRNGstate runs for any n > 0, also when no element draws
        if k:
            z = self._norm(k)
            with np.errstate(over="ignore"):  # mu + sd * z may overflow to Inf, as in C, which is silent
                z *= sg[draw]
                z += mu[draw]
            out[draw] = z
        if bad.any():
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=2)
        return out

    def _norm(self, n: int) -> np.ndarray:
        """``norm_rand()`` n times (two uniforms each)."""
        out = np.empty(n)
        for top in range(0, n, _SUPER):  # uniforms in big blocks (the L'Ecuyer lanes like long runs) ...
            mt = min(_SUPER, n - top)
            u = self._unif(2 * mt)
            for lo in range(0, mt, _BLOCK):  # ... and qnorm in small ones, so its arrays stay in cache
                m = min(_BLOCK, mt - lo)
                u1, u2 = u[2 * lo:2 * (lo + m):2], u[2 * lo + 1:2 * (lo + m):2]
                v = np.trunc(_BIG * u1)
                v += u2
                v /= _BIG
                out[top + lo:top + lo + m] = qnorm(v)
        return out

    # ------------------------------------------------------------------ other distributions
    def _one(self) -> float:
        """One ``unif_rand()``."""
        return float(self._unif(1)[0])

    def _exp(self) -> float:
        """``exp_rand()`` of sexp.c (Ahrens and Dieter's algorithm SA)."""
        a = 0.0
        u = self._one()
        while True:
            u += u
            if u > 1.0:
                break
            a += _EXP_Q[0]
        u -= 1.0
        if u <= _EXP_Q[0]:
            return a + u
        i = 0
        smallest = self._one()
        while True:
            smallest = min(smallest, self._one())
            i += 1
            if u <= _EXP_Q[i]:
                return a + smallest * _EXP_Q[0]

    def _gamma(self, a: float, scale: float) -> float:
        """``rgamma(a, scale)`` of rgamma.c for finite positive arguments: Ahrens and Dieter's algorithm GS
        for ``a < 1`` and GD for the others."""
        if a < 1.0:
            e = 1.0 + 0.36787944117144232159 * a  # exp(-1)
            while True:
                p = e * self._one()
                if p >= 1.0:
                    x = -math.log((e - p) / a)
                    if self._exp() >= (1.0 - a) * math.log(x):
                        return scale * x
                else:
                    x = math.exp(math.log(p) / a)
                    if self._exp() >= x:
                        return scale * x
        s2 = a - 0.5
        s = math.sqrt(s2)
        d = 5.656854 - s * 12.0  # sqrt(32)

        def quotient(t: float) -> float:
            v = t / (s + s)
            if abs(v) <= 0.25:
                total = 0.0
                for coefficient in _GAMMA_A:
                    total = total * v + coefficient
                return q0 + 0.5 * t * t * total * v
            return q0 - s * t + 0.25 * t * t + (s2 + s2) * math.log(1.0 + v)

        t = float(self._norm(1)[0])  # steps 2 and 3: a normal deviate, accepted at once in most draws
        x = s + 0.5 * t
        if t >= 0.0:
            return scale * (x * x)
        u = self._one()
        if d * u <= t * t * t:
            return scale * (x * x)
        r = 1.0 / a  # step 4
        q0 = 0.0
        for coefficient in _GAMMA_Q:
            q0 = q0 * r + coefficient
        q0 *= r
        if a <= 3.686:
            b, si, c = 0.463 + s + 0.178 * s2, 1.235, 0.195 / s - 0.079 + 0.16 * s
        elif a <= 13.022:
            b, si, c = 1.654 + 0.0076 * s2, 1.68 / s + 0.275, 0.062 / s + 0.024
        else:
            b, si, c = 1.77, 0.75, 0.1515 / s
        if x > 0.0 and math.log(1.0 - u) <= quotient(t):  # steps 5 to 7
            return scale * (x * x)
        while True:  # steps 8 to 11: double exponential deviates until one is accepted
            e = self._exp()
            u = self._one()
            u = u + u - 1.0
            t = b - si * e if u < 0.0 else b + si * e
            if t >= -0.71874483771719:
                q = quotient(t)
                if q > 0.0 and c * abs(u) <= math.expm1(q) * math.exp(e - 0.5 * t * t):
                    x = s + 0.5 * t
                    return scale * x * x

    def _binom(self, size: float, prob: float) -> float:
        """``rbinom(size, prob)`` of R 4.6's rbinom.c: the inverse distribution function when the smaller of the
        two expected counts is below 30, else Kachitvichyanukul and Schmeiser's algorithm BTPE.

        R 4.6 adds two of Stirling's terms of the last acceptance test where BTPE subtracts them, and so does
        this; later versions of R correct it.
        """
        if not (math.isfinite(size) and math.isfinite(prob)) or size != round(size) or size < 0 or not 0.0 <= prob <= 1.0:
            return math.nan
        if size == 0 or prob == 0.0:
            return 0.0
        if prob == 1.0:
            return size
        if size >= _INT_MAX:
            raise NotImplementedError("rbinom with a size of 2147483647 or more (R's qbinom) is not ported")
        n = int(size)
        p = min(prob, 1.0 - prob)
        q = 1.0 - p
        np_ = n * p
        r = p / q
        g = r * (n + 1)
        if np_ < 30.0:
            x = self._binom_small(n, q, g, r)
        else:
            x = self._binom_btpe(n, p, q, np_, g, r)
        return float(n - x if prob > 0.5 else x)

    def _binom_small(self, n: int, q: float, g: float, r: float) -> int:
        """The inverse distribution function of rbinom.c (a mean below 30)."""
        qn, power, k = 1.0, q, n  # R_pow_di(q, n)
        while True:
            if k & 1:
                qn *= power
            k >>= 1
            if not k:
                break
            power *= power
        while True:
            x = 0
            f = qn
            u = self._one()
            while True:
                if u < f:
                    return x
                if x > 110:
                    break
                u -= f
                x += 1
                f *= g / x - r

    def _binom_btpe(self, n: int, p: float, q: float, np_: float, g: float, r: float) -> int:
        """Algorithm BTPE of rbinom.c (a mean of 30 or more)."""
        ffm = np_ + p
        m = int(ffm)
        fm = float(m)
        npq = np_ * q
        p1 = int(2.195 * math.sqrt(npq) - 4.6 * q) + 0.5
        xm = fm + 0.5
        xl = xm - p1
        xr = xm + p1
        c = 0.134 + 20.5 / (15.3 + fm)
        al = (ffm - xl) / (ffm - xl * p)
        xll = al * (1.0 + 0.5 * al)
        al = (xr - ffm) / (xr * q)
        xlr = al * (1.0 + 0.5 * al)
        p2 = p1 * (1.0 + c + c)
        p3 = p2 + c / xll
        p4 = p3 + c / xlr

        def stirling(x: float) -> float:
            x2 = x * x
            return (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / x / 166320.0

        while True:
            u = self._one() * p4
            v = self._one()
            if u <= p1:  # triangular region
                return int(xm - p1 * v + u)
            if u <= p2:  # parallelograms
                x = xl + (u - p1) / c
                v = v * c + 1.0 - abs(xm - x) / p1
                if v > 1.0 or v <= 0.0:
                    continue
                ix = int(x)
            elif u > p3:  # right tail
                ix = int(xr - math.log(v) / xlr)
                if ix > n:
                    continue
                v = v * (u - p3) * xlr
            else:  # left tail
                ix = int(xl + math.log(v) / xll)
                if ix < 0:
                    continue
                v = v * (u - p2) * xll
            k = abs(ix - m)
            if k <= 20 or k >= npq / 2 - 1:  # the ratio of the two probabilities, factor by factor
                f = 1.0
                for i in range(m + 1, ix + 1):
                    f *= g / i - r
                for i in range(ix + 1, m + 1):
                    f /= g / i - r
                if v <= f:
                    return ix
                continue
            amaxp = (k / npq) * ((k * (k / 3.0 + 0.625) + 0.1666666666666) / npq + 0.5)
            ynorm = -k * k / (2.0 * npq)
            alv = math.log(v)
            if alv < ynorm - amaxp:
                return ix
            if alv <= ynorm + amaxp:
                x1, f1, z, w = ix + 1.0, fm + 1.0, n + 1.0 - fm, n - ix + 1.0
                if alv <= (xm * math.log(f1 / x1) + (n - m + 0.5) * math.log(z / w)
                           + (ix - m) * math.log(w * p / (x1 * q))
                           + stirling(f1) + stirling(z) + stirling(x1) + stirling(w)):
                    return ix

    def _draws(self, n, draw, *arguments) -> np.ndarray:
        """``random1()`` and ``random2()`` of random.c: ``n`` values of ``draw`` with its arguments recycled,
        and one warning ``NAs produced`` when any is NaN. A zero-length argument gives NaN for all."""
        n = self._vec_size(n)
        if n == 0:
            return np.empty(0)
        recycled = [self._recycled(x, n) for x in arguments]
        if any(x is None for x in recycled):
            out = np.full(n, np.nan)
        else:
            self._ensure_seed()  # R's GetRNGstate runs for any n > 0, also when no element draws
            out = np.array([draw(*values) for values in zip(*(x.tolist() for x in recycled))])
        if np.isnan(out).any():
            warnings.warn("NAs produced", RuntimeWarning, stacklevel=3)
        return out

    def rexp(self, n, rate=1.0) -> np.ndarray:
        """``rexp(n, rate)`` of R: exponential deviates with mean ``1 / rate``.

        A rate of Inf gives 0 and a rate of 0, a negative or a NaN rate gives NaN (one warning ``NAs
        produced``); neither draws. ``n`` may be an array (then its length is used) and ``rate`` is recycled.

        Examples
        --------
        >>> RRandom(1).rexp(3).round(7).tolist()  # set.seed(1); rexp(3)
        [0.7551818, 1.1816428, 0.1457067]
        """
        def draw(rate):
            scale = math.copysign(math.inf, rate) if rate == 0.0 else 1.0 / rate
            if scale == 0.0:
                return 0.0
            return scale * self._exp() if 0.0 < scale < math.inf else math.nan

        return self._draws(n, draw, rate)

    def rt(self, n, df) -> np.ndarray:
        """``rt(n, df)`` of R: deviates of Student's t distribution (R's noncentral ``ncp`` is not ported).

        Each is a normal deviate over the root of a chi-squared one divided by ``df``; an infinite ``df``
        gives the normal deviate, and a NaN ``df`` or one of 0 or less gives NaN (one warning ``NAs
        produced``) and draws nothing. ``n`` may be an array (then its length is used) and ``df`` is recycled.
        Below a ``df`` of 2 the deviates go through the C library's exp and log, so their last bit can differ.

        Examples
        --------
        >>> RRandom(1).rt(3, df=3).round(7).tolist()  # set.seed(1); rt(3, df = 3)
        [-0.7027211, -0.5693196, 0.6842766]
        """
        def draw(df):
            if not df > 0.0:
                return math.nan
            z = float(self._norm(1)[0])
            if df == math.inf:
                return z
            root = math.sqrt(self._gamma(df / 2.0, 2.0) / df)
            return z / root if root > 0.0 else math.copysign(math.inf, z)  # a tiny df: the gamma deviate is 0

        return self._draws(n, draw, df)

    def rbinom(self, n, size, prob) -> np.ndarray:
        """``rbinom(n, size, prob)`` of R 4.6: the numbers of successes in ``size`` trials, as integers.

        A ``size`` that is negative or not whole and a ``prob`` outside 0 to 1 give NaN (one warning ``NAs
        produced``), and the array is then float. A size or probability of 0 and a probability of 1 draw
        nothing. ``n`` may be an array (then its length is used); ``size`` and ``prob`` are recycled.

        Examples
        --------
        >>> RRandom(1).rbinom(5, size=1, prob=0.5).tolist()  # set.seed(1); rbinom(5, size = 1, prob = 0.5)
        [0, 0, 1, 1, 0]
        """
        out = self._draws(n, self._binom, size, prob)
        return out if np.isnan(out).any() else out.astype(np.int64)

    # ------------------------------------------------------------------ sample
    def _rbits(self, bits: int) -> float:
        v = 0
        for _ in range(0, bits + 1, 16):
            v1 = int(math.floor(float(self._unif(1)[0]) * 65536))
            v = 65536 * v + v1
        return float(v & ((1 << bits) - 1))

    def _fold_bits(self, u: np.ndarray, c: int, bits: int) -> np.ndarray:
        """``rbits`` for many attempts: ``u`` holds ``c`` uniforms per attempt (rows, in order)."""
        w = np.floor(u * 65536.0).astype(np.uint64).reshape(-1, c)
        v = w[:, 0].copy()
        for k in range(1, c):
            v *= np.uint64(65536)  # wraps modulo 2^64 like R's 64-bit integer; the mask below drops the overflow
            v += w[:, k]
        if bits < 64:
            v &= np.uint64((1 << bits) - 1)
        return v

    def _index_block(self, dn: float, size: int) -> np.ndarray:
        """``size`` calls of ``R_unif_index(dn)`` in a row (the same ``dn``), as int64.

        Each attempt takes ``bits // 16 + 1`` uniforms and is kept when below ``dn``. A block of exactly
        as many attempts as draws are still missing never takes a uniform R would not take (every
        draw needs at least one attempt), so the generator ends where R's does.
        """
        if dn <= 0 or size <= 0:
            return np.zeros(max(size, 0), dtype=np.int64)
        bits = int(math.ceil(math.log2(dn)))
        c = bits // 16 + 1
        out = np.empty(size, dtype=np.int64)
        filled = 0
        while filled < size:
            dv = self._fold_bits(self._unif((size - filled) * c), c, bits)
            keep = dv[dv < dn]
            out[filled:filled + len(keep)] = keep
            filled += len(keep)
        return out

    def unif_index(self, dn: float, size: int | None = None):
        """``R_unif_index(dn)`` with sample.kind "Rejection": an integer in [0, dn).

        With ``size`` it is ``size`` such draws in a row (an int64 array, the same numbers and the same
        generator state as ``size`` calls), much faster.
        """
        if size is not None:
            return self._index_block(dn, int(size))
        if dn <= 0:
            return 0.0
        return float(self._index_block(dn, 1)[0])

    def _swap_draws(self, n: int, k: int) -> np.ndarray:
        """The ``k`` indices ``R_unif_index(n - i)`` of R's sampling without replacement, i = 0 .. k - 1.

        The bound shrinks by one after each accepted draw, so a draw's bound depends on the draws before
        it. Within a run of attempts that all have the same number of bits (same uniforms per attempt) an
        attempt with ``dv < n_i - (attempts - 1)`` is surely kept and one with ``dv >= n_i`` surely
        rejected; the few attempts in between are settled in order. A run is never longer than the draws
        still missing, so no uniform R would not take is taken.
        """
        js = np.empty(k, dtype=np.int64)
        i = 0
        while i < k:
            dn0 = n - i
            bits = int(math.ceil(math.log2(dn0)))
            c = bits // 16 + 1
            same_bits = dn0 - ((1 << (bits - 1)) if bits >= 1 else 0)  # bounds dn0, dn0 - 1, ... with this many bits
            run = min(k - i, same_bits)
            if run < _SMALL_CHUNK:
                for t in range(run):
                    js[i] = self._index_block(n - i, 1)[0]
                    i += 1
                continue
            run = min(run, max(64, 2 * int(math.sqrt(dn0))))
            dv = self._fold_bits(self._unif(run * c), c, bits).astype(np.int64)
            sure_in = dv < dn0 - run + 1
            keep = sure_in.copy()
            unsure = np.flatnonzero(~sure_in & (dv < dn0))
            if len(unsure):
                before = np.cumsum(sure_in) - sure_in  # kept attempts before each one, among the sure ones
                late = 0
                for t in unsure.tolist():
                    if dv[t] < dn0 - (int(before[t]) + late):
                        keep[t] = True
                        late += 1
            got = dv[keep]
            js[i:i + len(got)] = got
            i += len(got)
        return js

    def sample_int(self, n: int, size: int | None = None, replace: bool = False,
                   prob: Sequence[float] | None = None) -> np.ndarray:
        """``sample.int(n, size, replace, prob)``: integers in 1..n.

        Uses R's hashed ``sample2`` when ``n > 1e7`` and ``size <= n / 2`` without replacement,
        like R's default ``useHash``.

        Examples
        --------
        >>> RRandom(1).sample_int(10, 3).tolist()       # set.seed(1); sample.int(10, 3)
        [9, 4, 7]
        """
        # sample.int(n, size = n, replace, prob, useHash = (n > 1e7 && !replace && is.null(prob) && size <= n/2)):
        # the R function picks .Internal(sample2()) (do_sample2, unique.c) or .Internal(sample()) (do_sample,
        # random.c), and each checks its arguments in its own order and with its own coercion.
        dn = float(n)
        logical_size = isinstance(size, (bool, np.bool_))
        ds = dn if size is None else float(size)
        use_hash = _r_and(None if math.isnan(dn) else dn > 1e7, not replace, prob is None,
                          None if math.isnan(ds) or math.isnan(dn) else ds <= dn / 2)
        if use_hash is None:  # if (NA): sample.int(NaN), for example
            raise ValueError("missing value where TRUE/FALSE needed")
        if prob is not None:  # do_sample with prob: asInteger() of n and size, which warns out of range
            n_int, k = _r_as_integer(dn), _r_as_integer(ds)
            if n_int is None or n_int < 0 or (k is not None and k > 0 and n_int == 0):
                raise ValueError("invalid first argument")
            if k is None or k < 0:
                raise ValueError("invalid 'size' argument")
            if not replace and k > n_int:
                raise ValueError("cannot take a sample larger than the population when 'replace = FALSE'")
            return self._prob_sample(n_int, k, bool(replace), prob)
        if use_hash:  # do_sample2: size through asInteger() (warns out of range: sample.int(Inf) does), n as is
            k = _r_as_integer(ds)
            if not math.isfinite(dn) or dn < 0 or dn > 4.5e15 or (k is not None and k > 0 and dn == 0):
                raise ValueError("invalid first argument")
            if k is None or k < 0:
                raise ValueError("invalid 'size' argument")
        else:  # do_sample: size through asVecSize(), whose errors come first
            if logical_size:  # asVecSize() of a logical is -999
                raise ValueError("invalid 'size' argument")
            if math.isnan(ds):
                raise ValueError("vector size cannot be NA/NaN")
            if math.isinf(ds):
                raise ValueError("vector size cannot be infinite")
            if ds > 4503599627370496.0:  # R_XLEN_T_MAX
                raise ValueError("vector size specified is too large")
            k = int(ds)  # (R_xlen_t) truncates towards 0
            if not math.isfinite(dn) or dn < 0 or dn > 4.5e15 or (k > 0 and dn == 0):
                raise ValueError("invalid first argument")
            if k < 0:
                raise ValueError("invalid 'size' argument")
            if not replace and k > dn:
                raise ValueError("cannot take a sample larger than the population when 'replace = FALSE'")
        n = int(dn)  # truncated, as R: sample.int(2.7) is sample.int(2)
        self._ensure_seed()  # R: GetRNGstate once the arguments are valid, also for size 0
        if use_hash:
            # hashed: draw with replacement and redraw the repeats; each round draws as many as are missing
            out = np.empty(0, dtype=np.int64)
            while len(out) < k:
                both = np.concatenate([out, self._index_block(n, k - len(out)) + 1])
                _, first = np.unique(both, return_index=True)
                out = both[np.sort(first)]
            return out
        if replace or k < 2:
            return self._index_block(n, k) + 1
        x = list(range(n))
        out = []
        take = out.append
        for j, m in zip(self._swap_draws(n, k).tolist(), range(n - 1, n - k - 1, -1)):  # y[i] = x[j]; x[j] = x[--n]
            take(x[j])
            x[j] = x[m]
        return np.array(out, dtype=np.int64) + 1

    def sample(self, x, size: int | None = None, replace: bool = False,
               prob: Sequence[float] | None = None):
        """``sample(x, size, replace, prob)``.

        A single number ``x >= 1`` means ``1:x``, as in R; otherwise the elements of
        the sequence ``x`` (list, array or pandas object) are returned in the sampled order.
        A single number below 1, or a single string, is a vector of one element, as in R.
        """
        if x is None:  # R: sample(NULL) is NULL (it still seeds, via sample.int(0))
            self.sample_int(0, size, replace, prob)
            return np.empty(0)
        if np.isscalar(x) and not isinstance(x, str) and float(x) >= 1:
            return self.sample_int(int(x), size, replace, prob)
        arr = np.atleast_1d(np.asarray(x))
        idx = self.sample_int(len(arr), size, replace, prob) - 1
        return arr[idx]


    def _prob_sample(self, n: int, size: int, replace: bool, prob: Sequence[float]) -> np.ndarray:
        """``do_sample`` with ``prob``: ProbSampleReplace, Walker alias (more than 200 probabilities
        with ``n * p > 0.1``) or ProbSampleNoReplace of random.c."""
        prob = np.atleast_1d(prob)  # a single number is a vector of one, as in R
        if len(prob) != n:
            raise ValueError("incorrect number of probabilities")
        p = _fixup_prob(prob, size, replace)
        self._ensure_seed()  # R seeds after FixupProb, so its errors leave the generator unseeded
        out = np.empty(size, dtype=np.int64)
        if replace:
            nc = sum(1 for v in p if n * v > 0.1)
            if nc > 200:
                q = [v * n for v in p]
                hl = [0] * n
                h, lo = 0, n
                for i in range(n):
                    if q[i] < 1.0:
                        hl[h] = i
                        h += 1
                    else:
                        lo -= 1
                        hl[lo] = i
                alias = [0] * n
                if h > 0 and lo < n:
                    for k in range(n - 1):
                        i = hl[k]
                        j = hl[lo]
                        alias[i] = j
                        q[j] += q[i] - 1.0
                        if q[j] < 1.0:
                            lo += 1
                        if lo >= n:
                            break
                q = np.array([q[i] + i for i in range(n)])
                return self._walker_draws(n, size, q, np.array(alias, dtype=np.int64))
            perm = list(range(1, n + 1))
            _revsort(p, perm)
            for i in range(1, n):
                p[i] += p[i - 1]
            u = self._unif(size)
            # first j < n - 1 with u <= p[j] (p is non-decreasing), else n - 1
            j = np.searchsorted(np.array(p[:n - 1]), u, side="left")
            return np.array(perm, dtype=np.int64)[j]
        perm = list(range(1, n + 1))
        _revsort(p, perm)
        u = self._unif(size)  # one uniform per draw, so they can all be taken first
        if n >= 100:
            return self._prob_noreplace_np(np.array(p), np.array(perm, dtype=np.int64), u)
        out = np.empty(size, dtype=np.int64)
        totalmass = 1.0
        n1 = n - 1
        ul = u.tolist()
        for i in range(size):
            rt = totalmass * ul[i]
            mass = 0.0
            j = 0
            while j < n1:
                mass += p[j]
                if rt <= mass:
                    break
                j += 1
            out[i] = perm[j]
            totalmass -= p[j]
            del p[j]
            del perm[j]
            n1 -= 1
        return out

    @staticmethod
    def _prob_noreplace_np(p: np.ndarray, perm: np.ndarray, u: np.ndarray) -> np.ndarray:
        """ProbSampleNoReplace with numpy per draw (cumsum adds in order, as the C loop does)."""
        out = np.empty(len(u), dtype=np.int64)
        totalmass = 1.0
        for i, ui in enumerate(u.tolist()):
            rt = totalmass * ui
            j = int(np.searchsorted(np.cumsum(p[:-1]), rt, side="left"))  # the last one when none reaches rt
            out[i] = perm[j]
            totalmass -= float(p[j])
            p = np.delete(p, j)
            perm = np.delete(perm, j)
        return out

    def _walker_draws(self, n: int, size: int, q: np.ndarray, alias: np.ndarray) -> np.ndarray:
        """The draws of ``walker_ProbSampleReplace``: per draw ``R_unif_index(n)`` (retried while
        rejected) and then one uniform ``ru``; the result is ``k + 1`` if ``k + ru < q[k]`` (q already
        holds ``+ i``) and ``alias[k] + 1`` otherwise.

        The uniforms of a draw are not at fixed places (rejected attempts shift the rest), so the
        stream is read in order in a Python loop over a block of uniforms; the block is the minimum that
        the draws still missing need, and the few uniforms left at its end are carried to the next one.
        """
        bits = int(math.ceil(math.log2(n)))
        c = bits // 16 + 1
        ks = np.empty(size, dtype=np.int64)
        us = np.empty(size)
        done = 0
        carry = np.empty(0)
        while done < size:
            rem = size - done
            u = np.concatenate([carry, self._unif(rem * (c + 1) - len(carry))])
            total = len(u)
            w = np.floor(u * 65536.0).astype(np.uint64)
            nwin = total - c + 1
            dv = w[:nwin].copy()
            for k in range(1, c):
                dv *= np.uint64(65536)
                dv += w[k:k + nwin]
            if bits < 64:
                dv &= np.uint64((1 << bits) - 1)
            ok = (dv < n).tolist()
            dvl = dv.tolist()
            ul = u.tolist()
            t = 0
            kk: list[int] = []
            uu: list[float] = []
            while len(kk) < rem and t + c <= total:
                if ok[t]:
                    if t + c >= total:  # the accepted attempt's own uniform is not in the block yet
                        break
                    kk.append(dvl[t])
                    uu.append(ul[t + c])
                    t += c + 1
                else:
                    t += c
            ks[done:done + len(kk)] = kk
            us[done:done + len(kk)] = uu
            done += len(kk)
            carry = u[t:]
        return np.where(ks + us < q[ks], ks + 1, alias[ks] + 1)

    # ------------------------------------------------------------------ streams
    def next_rng_stream(self) -> list[int]:
        """``parallel::nextRNGStream(.Random.seed)`` for the current L'Ecuyer-CMRG state."""
        if self.kind != _LECUYER:
            raise ValueError("next_rng_stream needs kind L'Ecuyer-CMRG")
        return next_rng_stream(self.random_seed)

    def next_rng_substream(self) -> list[int]:
        """``parallel::nextRNGSubStream(.Random.seed)`` for the current L'Ecuyer-CMRG state."""
        if self.kind != _LECUYER:
            raise ValueError("next_rng_substream needs kind L'Ecuyer-CMRG")
        return next_rng_substream(self.random_seed)


##########################################################################################
# THE SESSION'S GENERATOR (R'S .Random.seed)
##########################################################################################
_SESSION = RRandom()


def set_seed(seed: int, kind: str | None = None) -> None:
    """``set.seed(seed, kind)``: seed the session's generator, which pwf's random functions draw
    from, as R's functions draw from ``.Random.seed``. ``kind`` (``"Mersenne-Twister"`` or
    ``"L'Ecuyer-CMRG"``) switches the generator first, as ``set.seed(seed, kind)`` does in R.

    Examples
    --------
    >>> set_seed(1)
    >>> get_rng().runif(3).round(7).tolist()     # set.seed(1); runif(3)
    [0.2655087, 0.3721239, 0.5728534]
    """
    if kind is not None:
        if kind not in _KIND_CODE:
            raise ValueError(f"kind must be one of {list(_KIND_CODE)}")
        _SESSION.kind = kind
    _SESSION.set_seed(seed)


def get_rng() -> RRandom:
    """The session's generator: the R-style state that ``set_seed`` seeds and pwf's random
    functions use (R's ``.Random.seed``)."""
    return _SESSION
