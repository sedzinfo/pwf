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
* ``src/main/random.c``: ``do_sample`` and ``do_sample2`` (``sample.int``).
* ``src/library/parallel/R/RngStream.R`` and ``src/library/parallel/src/rngstream.c``:
  ``nextRNGStream`` and ``nextRNGSubStream`` (L'Ecuyer, Simard, Chen and
  Kelton, 2002).

Supported: the R defaults (Mersenne-Twister, "Inversion", "Rejection") and
"L'Ecuyer-CMRG". ``sample(prob=)`` is ported too (heapsort ``revsort``, Walker alias). Not ported: the other kinds, ``rbinom``.
The state is kept as R keeps it: ``.Random.seed`` (see ``RRandom.random_seed``).
"""

from __future__ import annotations

import math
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

_A1P76 = ((82758667, 1871391091, 4127413238), (3672831523, 69195019, 1871391091),
          (3672091415, 3528743235, 69195019))
_A2P76 = ((1511326704, 3759209742, 1610795712), (4292754251, 1511326704, 3889917532),
          (3859662829, 4292754251, 3708466080))
_A1P127 = ((2427906178, 3580155704, 949770784), (226153695, 1230515664, 3580155704),
           (1988835001, 986791581, 1230515664))
_A2P127 = ((1464411153, 277697599, 1610723613), (32183930, 1464411153, 1022607788),
           (2824425944, 32183930, 2093834863))

_MT = "Mersenne-Twister"
_LECUYER = "L'Ecuyer-CMRG"
# kind index of RNG.c (Mersenne-Twister 3, L'Ecuyer-CMRG 7); .Random.seed[1] = kind + 100 * 4 (Inversion) + 10000 * 1 (Rejection)
_KIND_CODE = {_MT: 3, _LECUYER: 7}
_SEED_CODE = {_MT: 10403, _LECUYER: 10407}  # as in .Random.seed[1]


def qnorm(p: np.ndarray | float) -> np.ndarray:
    """``qnorm(p)`` of R (``qnorm5`` with mu = 0, sigma = 1, lower tail, not log).

    Wichura's algorithm AS 241, with the operations in the order of R's C code,
    so the result is the same double. ``p`` must lie strictly in (0, 1) or be 0 or 1.
    """
    p = np.atleast_1d(np.asarray(p, dtype=float))
    q = p - 0.5
    out = np.empty_like(p)
    central = np.abs(q) <= 0.425
    if central.any():
        qc = q[central]
        r = 0.180625 - qc * qc
        num = qc * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r
                        + 45921.953931549871457) * r + 13731.693765509461125) * r
                      + 1971.5909503065514427) * r + 133.14166789178437745) * r + 3.387132872796366608)
        den = (((((((r * 5226.495278852854561 + 28729.085735721942674) * r + 39307.89580009271061) * r
                   + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r
                + 42.313330701600911252) * r + 1.0)
        out[central] = num / den
    for i in np.flatnonzero(~central):
        pi = float(p[i])
        qi = float(q[i])
        if pi <= 0.0:
            out[i] = -math.inf if pi == 0.0 else math.nan
            continue
        if pi >= 1.0:
            out[i] = math.inf if pi == 1.0 else math.nan
            continue
        lp = math.log(1.0 - pi if qi > 0 else pi)  # libm log, as R
        r = math.sqrt(-lp)
        if r <= 5.0:
            r += -1.6
            val = (((((((r * 7.7454501427834140764e-4 + .0227238449892691845833) * r + .24178072517745061177) * r
                       + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r
                    + 4.6303378461565452959) * r + 1.42343711074968357734) \
                / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r + .0151986665636164571966) * r
                       + .14810397642748007459) * r + .68976733498510000455) * r + 1.6763848301838038494) * r
                    + 2.05319162663775882187) * r + 1.0)
        else:
            r += -5.0
            val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + .0012426609473880784386) * r
                       + .026532189526576123093) * r + .29656057182850489123) * r + 1.7848265399172913358) * r
                    + 5.4637849111641143699) * r + 6.6579046435011037772) \
                / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r
                       + 7.868691311456132591e-4) * r + .0148753612908506148525) * r + .13692988092273580531) * r
                    + .59983220655588793769) * r + 1.0)
        out[i] = -val if qi < 0.0 else val
    return out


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


class RRandom:
    """A random number generator that gives the numbers R gives.

    Parameters
    ----------
    seed : int, optional
        If given, ``set_seed(seed)`` is called. Without it the generator must be
        seeded before use.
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
        self._mt = np.zeros(_N, dtype=np.uint32)
        self._mti = _N
        self._lec = [0] * 6
        self._seeded = False
        if seed is not None:
            self.set_seed(seed)

    # ------------------------------------------------------------------ seeding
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
            self._mt = np.array(seeds[1:], dtype=np.uint32)  # i_seed[0] (mti) is overwritten by FixupSeeds
            self._mti = _N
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
        self._require_seed()
        u = float(self._unif(1)[0])
        self.kind = kind
        self._init(int(u * 4294967295.0))
        return self

    @property
    def random_seed(self) -> list[int]:
        """``.Random.seed``: the kind code followed by the generator state, as signed ints."""
        self._require_seed()
        if self.kind == _LECUYER:
            return [_SEED_CODE[_LECUYER]] + [_to_int32(v) for v in self._lec]
        return [_SEED_CODE[_MT], self._mti] + [_to_int32(int(v)) for v in self._mt]

    @random_seed.setter
    def random_seed(self, value: Sequence[int]) -> None:
        """``assign(".Random.seed", value)``, e.g. a seed from ``next_rng_stream``."""
        value = [int(v) for v in value]
        if value[0] % 100 == 7:
            self.kind = _LECUYER
            self._lec = [v & 0xFFFFFFFF for v in value[1:7]]
        elif value[0] % 100 == 3 and len(value) == _N + 2:
            self.kind = _MT
            self._mti = value[1]
            self._mt = np.array([v & 0xFFFFFFFF for v in value[2:]], dtype=np.uint32)
        else:
            raise ValueError("unsupported .Random.seed")
        self._seeded = True

    def _require_seed(self) -> None:
        if not self._seeded:
            raise RuntimeError("call set_seed() first: an unseeded R generator is time-seeded, which is not reproducible")

    # ------------------------------------------------------------------ uniforms
    def _twist(self) -> None:
        """Generate the next N words, in R's order (vectorised in the segments that allow it)."""
        mt = self._mt
        y = (mt[:_N - _M] & _UPPER) | (mt[1:_N - _M + 1] & _LOWER)
        mt[:_N - _M] = mt[_M:] ^ (y >> np.uint32(1)) ^ ((y & np.uint32(1)) * _MATRIX_A)
        # kk = N - M .. N - 2 read the words written above and, from 2 * (N - M), words written in this loop
        for lo, hi in ((_N - _M, 2 * (_N - _M)), (2 * (_N - _M), _N - 1)):
            y = (mt[lo:hi] & _UPPER) | (mt[lo + 1:hi + 1] & _LOWER)
            mt[lo:hi] = mt[lo - (_N - _M):hi - (_N - _M)] ^ (y >> np.uint32(1)) ^ ((y & np.uint32(1)) * _MATRIX_A)
        y = (mt[_N - 1] & _UPPER) | (mt[0] & _LOWER)
        mt[_N - 1] = mt[_M - 1] ^ (y >> np.uint32(1)) ^ ((y & np.uint32(1)) * _MATRIX_A)
        self._mti = 0

    def _unif(self, n: int) -> np.ndarray:
        """``unif_rand()`` n times, with R's ``fixup`` to the open interval (0, 1)."""
        self._require_seed()
        if self.kind == _LECUYER:
            out = np.empty(n)
            a, b, c, d, e, f = self._lec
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
                out[i] = float(p1 - p2 if p1 > p2 else p1 - p2 + _M1) * _NORMC
            self._lec = [a, b, c, d, e, f]
            x = out
        else:
            parts = []
            left = n
            while left > 0:
                if self._mti >= _N:
                    self._twist()
                take = min(left, _N - self._mti)
                y = self._mt[self._mti:self._mti + take].copy()
                self._mti += take
                left -= take
                y ^= y >> np.uint32(11)
                y ^= (y << np.uint32(7)) & np.uint32(0x9D2C5680)
                y ^= (y << np.uint32(15)) & np.uint32(0xEFC60000)
                y ^= y >> np.uint32(18)
                parts.append(y.astype(np.float64) * _MT_NORM)
            x = np.concatenate(parts) if parts else np.empty(0)
        x = np.where(x <= 0.0, 0.5 * _I2_32M1, x)
        return np.where(1.0 - x <= 0.0, 1.0 - 0.5 * _I2_32M1, x)

    def runif(self, n: int, min: float = 0.0, max: float = 1.0) -> np.ndarray:
        """``runif(n, min, max)``: ``min + (max - min) * unif_rand()`` (R_FINITE bounds)."""
        u = self._unif(int(n))
        if min == max:
            return np.full(int(n), float(min))
        return min + (max - min) * u

    def rnorm(self, n: int, mean: float = 0.0, sd: float = 1.0) -> np.ndarray:
        """``rnorm(n, mean, sd)``: normal.kind "Inversion" (``norm_rand`` of snorm.c).

        Each draw uses two uniforms: ``u = (int)(BIG * u1) + u2`` then ``qnorm(u / BIG)``.
        """
        n = int(n)
        u = self._unif(2 * n)
        u1, u2 = u[0::2], u[1::2]
        v = (np.trunc(_BIG * u1) + u2) / _BIG
        return mean + sd * qnorm(v)

    # ------------------------------------------------------------------ sample
    def _rbits(self, bits: int) -> float:
        v = 0
        for _ in range(0, bits + 1, 16):
            v1 = int(math.floor(float(self._unif(1)[0]) * 65536))
            v = 65536 * v + v1
        return float(v & ((1 << bits) - 1))

    def unif_index(self, dn: float) -> float:
        """``R_unif_index(dn)`` with sample.kind "Rejection": an integer in [0, dn)."""
        if dn <= 0:
            return 0.0
        bits = int(math.ceil(math.log2(dn)))
        while True:
            dv = self._rbits(bits)
            if dn > dv:
                return dv

    def sample_int(self, n: int, size: int | None = None, replace: bool = False,
                   prob: Sequence[float] | None = None) -> np.ndarray:
        """``sample.int(n, size, replace, prob)``: integers in 1..n.

        Uses R's hashed ``sample2`` when ``n > 1e7`` and ``size <= n / 2`` without replacement,
        like R's default ``useHash``.
        """
        n = int(n)
        k = n if size is None else int(size)
        if k < 0:
            raise ValueError("invalid 'size' argument")
        if not replace and k > n:
            raise ValueError("cannot take a sample larger than the population when 'replace = FALSE'")
        if prob is not None:
            return self._prob_sample(n, k, bool(replace), prob)
        if not replace and n > 1e7 and k <= n / 2:
            seen: set[int] = set()
            out = np.empty(k, dtype=np.int64)
            for i in range(k):
                while True:
                    v = int(self.unif_index(n)) + 1
                    if v not in seen:
                        break
                seen.add(v)
                out[i] = v
            return out
        out = np.empty(k, dtype=np.int64)
        if replace or k < 2:
            for i in range(k):
                out[i] = int(self.unif_index(n)) + 1
            return out
        x = list(range(n))
        m = n
        for i in range(k):
            j = int(self.unif_index(m))
            out[i] = x[j] + 1
            m -= 1
            x[j] = x[m]
        return out

    def sample(self, x, size: int | None = None, replace: bool = False,
               prob: Sequence[float] | None = None):
        """``sample(x, size, replace, prob)``.

        A single number ``x >= 1`` means ``1:x``, as in R; otherwise the elements of
        the sequence ``x`` (list, array or pandas object) are returned in the sampled order.
        A single number below 1, or a single string, is a vector of one element, as in R.
        """
        if np.isscalar(x) and not isinstance(x, str) and float(x) >= 1:
            return self.sample_int(int(x), size, replace, prob)
        arr = np.atleast_1d(np.asarray(x))
        idx = self.sample_int(len(arr), size, replace, prob) - 1
        return arr[idx]


    def _prob_sample(self, n: int, size: int, replace: bool, prob: Sequence[float]) -> np.ndarray:
        """``do_sample`` with ``prob``: ProbSampleReplace, Walker alias (more than 200 probabilities
        with ``n * p > 0.1``) or ProbSampleNoReplace of random.c."""
        if len(prob) != n:
            raise ValueError("incorrect number of probabilities")
        p = _fixup_prob(prob, size, replace)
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
                q = [q[i] + i for i in range(n)]
                for i in range(size):
                    k = int(self.unif_index(n))
                    ru = k + float(self._unif(1)[0])
                    out[i] = k + 1 if ru < q[k] else alias[k] + 1
                return out
            perm = list(range(1, n + 1))
            _revsort(p, perm)
            for i in range(1, n):
                p[i] += p[i - 1]
            u = self._unif(size)
            for i in range(size):
                j = 0
                while j < n - 1 and not (u[i] <= p[j]):
                    j += 1
                out[i] = perm[j]
            return out
        perm = list(range(1, n + 1))
        _revsort(p, perm)
        totalmass = 1.0
        n1 = n - 1
        for i in range(size):
            rt = totalmass * float(self._unif(1)[0])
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
