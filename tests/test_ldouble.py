"""_ldouble: R's 80-bit long double (x87, a 64-bit significand) on every platform. Where numpy's
longdouble is that type (x86-64 Linux) the emulation must equal it bit for bit; the known values
below are x87 results and hold everywhere."""
import numpy as np
import pytest

from pwf import _ldouble

LD = _ldouble.LongDouble
H = float.fromhex


def _hex(value):
    return float(value.hi).hex(), float(value.lo).hex()


def test_emulation_gives_the_x87_results():
    """1/3, a product that lies 2^-55 of an ulp above a rounding midpoint (0.9 * 6 of 64-bit
    operands), a sum just above a midpoint, sqrt(2/3), and ten tenths added in order: as numpy's
    longdouble on x86-64 Linux gives them."""
    third = LD(np.array(1.0)) / LD(np.array(3.0))
    assert _hex(third) == ("0x1.5555555555555p-2", "0x1.5580000000000p-56")
    a = LD(np.array(H("0x1.ccccccccccccdp-1")), np.array(H("-0x1.9ap-56")))
    b = LD(np.array(H("0x1.7ffffffffffffp+2")), np.array(H("0x1.8p-52")))
    assert _hex(a * b) == ("0x1.5999999999999p+2", "0x1.3400000000000p-55")
    assert _hex(a / b) == ("0x1.3333333333334p-3", "-0x1.3380000000000p-57")
    tie = LD(np.array(1.0)) + LD(np.array(2.0 ** -64), np.array(2.0 ** -120))
    assert _hex(tie) == ("0x1.0000000000000p+0", "0x1.0000000000000p-63")
    root = _ldouble.sqrt(LD(np.array(2.0)) / LD(np.array(3.0)))
    assert _hex(root) == ("0x1.a20bd700c2c3ep-1", "-0x1.0000000000000p-59")
    tenths = _ldouble.seq_sum(LD(np.full(10, 0.1)))
    assert _hex(tenths) == ("0x1.0000000000000p+0", "0x1.0000000000000p-54")
    # R's (double) cast rounds to nearest: two respondents correlate exactly 1
    root_half, root_two = _ldouble.sqrt(LD(np.array(0.5))), _ldouble.sqrt(LD(np.array(2.0)))
    one = (LD(np.array(1.0)) / 1) / (root_half * root_two)
    assert _ldouble.to_double(one) == 1.0


def test_sums_of_one_column_round_near_ties_exactly():
    """(1 + 2^-60) + (2^-64 + 2^-127) lies just above a rounding midpoint, and the double-double
    sum loses the 2^-127, so the exact rounding gives 1 + 9 * 2^-63: for one column (1-D terms, as
    in R's sum()) as for several. The sum of 1-D terms was a numpy scalar, which ignored the exact
    result, so the tie went to even: 1 + 8 * 2^-63."""
    hi, lo = np.array([1.0, 2.0 ** -64]), np.array([2.0 ** -60, 2.0 ** -127])
    expected = ("0x1.0000000000000p+0", "0x1.2000000000000p-60")
    assert _hex(_ldouble.seq_sum(LD(hi, lo))) == expected
    assert _hex(_ldouble._finite_seq_sum(hi, lo)) == expected
    both = _ldouble.seq_sum(LD(np.column_stack([hi, hi]), np.column_stack([lo, lo])))
    assert [_hex(both[k]) for k in range(2)] == [expected] * 2


def test_emulation_keeps_nan_inf_and_signed_zeros():
    a = LD(np.array([np.nan, np.inf, 1.0, -0.0, 0.0]))
    b = LD(np.array([1.0, 1.0, 0.0, 3.0, -2.0]))
    with np.errstate(divide="ignore"):
        quotient = a / b
    assert np.isnan(quotient.hi[0]) and quotient.hi[1] == np.inf and quotient.hi[2] == np.inf
    assert np.signbit(quotient.hi[3]) and np.signbit((a * b).hi[4])
    assert np.isnan(_ldouble.seq_sum(LD(np.array([1.0, np.nan, 2.0]))).hi)


@pytest.mark.skipif(not _ldouble.NATIVE, reason="numpy's longdouble is not the x87 type here")
@pytest.mark.parametrize("kind", ["decimals", "fractions", "wide"])
def test_emulation_equals_numpy_x87_long_double(kind):
    rng = np.random.default_rng(3)
    n = 20000
    draw = {"decimals": lambda: np.round(rng.uniform(-5, 5, n), 1),
            "fractions": lambda: rng.integers(1, 10, n) / rng.integers(1, 13, n),
            "wide": lambda: rng.standard_normal(n) * 2.0 ** rng.integers(-80, 80, n)}[kind]
    a, b, c, d = draw(), draw(), draw(), draw()
    c, d = np.where(c == 0, 1.0, c), np.where(d == 0, 3.0, d)
    x, y = LD(a) / LD(c), LD(b) / LD(d)  # full 64-bit operands
    xn = a.astype(np.longdouble) / c.astype(np.longdouble)
    yn = b.astype(np.longdouble) / d.astype(np.longdouble)
    scale = np.ldexp(1.0, -rng.integers(40, 75, n))  # sums of operands 2^40 to 2^75 apart
    with np.errstate(all="ignore"):
        pairs = [(x + y, xn + yn),
                 (x - y * LD(scale), xn - yn * scale.astype(np.longdouble)),
                 (x * y, xn * yn), (x / y, xn / yn),
                 (_ldouble.sqrt(x * x + y), np.sqrt(xn * xn + yn))]
    for got, expected in pairs:
        got = got.hi.astype(np.longdouble) + got.lo.astype(np.longdouble)
        assert np.all((got == expected) | (np.isnan(got) & np.isnan(expected)))
    terms = (x * y)[:4000]
    total = _ldouble.seq_sum(LD(terms.hi.reshape(200, 20), terms.lo.reshape(200, 20)))
    expected = np.cumsum((xn * yn)[:4000].reshape(200, 20), axis=0)[-1]
    assert np.all(total.hi.astype(np.longdouble) + total.lo.astype(np.longdouble) == expected)


def test_sums_with_infinite_terms_are_ieee_sums_as_r():
    """R 4.6.2: sum(c(-Inf, 1)) is -Inf, sum(c(1, Inf, 2)) Inf and sum(c(Inf, -Inf)) NaN; the
    emulated addition gave NaN for all, from the NaN error terms of its exact sum."""
    with _ldouble.emulated():
        sums = [float(_ldouble.to_double(_ldouble.seq_sum(_ldouble.array(np.array(v)))))
                for v in ([-np.inf, 1.0], [1.0, np.inf, 2.0], [np.inf, -np.inf])]
        total = LD(np.array([np.inf, 1.0])) + LD(np.array([1.0, -np.inf]))
    assert sums[0] == -np.inf and sums[1] == np.inf and np.isnan(sums[2])
    assert list(total.hi) == [np.inf, -np.inf] and list(total.lo) == [0.0, 0.0]


def test_emulated_forces_either_path():
    with _ldouble.emulated():
        assert isinstance(_ldouble.array([1.0, 2.0]), LD)
    with _ldouble.emulated(False):
        assert not isinstance(_ldouble.array([1.0, 2.0]), LD)


@pytest.mark.parametrize("emulate", [False, True])
def test_sums_of_negative_zeros_are_positive_zero_as_r(emulate):
    """R starts its sums at 0: 1 / sum(c(-0, -0)), 1 / colSums, 1 / rowSums and 1 / colMeans of
    them are all Inf in R 4.6.2 (numpy's cumsum from the first term gave -0)."""
    from pwf import glm_reliability
    x = np.array([-0.0, -0.0])
    with _ldouble.emulated(emulate or not _ldouble.NATIVE):
        sums = [glm_reliability._r_sum(x), glm_reliability._r_col_sums(x[:, None])[0],
                glm_reliability._r_row_scores(x[None, :], True)[0],
                glm_reliability._r_col_means(x[:, None])[0]]
    assert [float(s) == 0 and not np.signbit(s) for s in sums] == [True] * 4
