import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf._ptukey import ptukey


@pytest.fixture(scope="module")
def grid():
    """R's ptukey on a grid (tests/reference/make_reference.R, "FACTORIAL ANOVA DIFF, ...")."""
    d = _load_reference("ptukey_grid")  # parsed as round_trip (conftest), else not exact
    d["df"] = d["df"].astype(float)  # "Inf" -> inf
    return d


def _tolerance(d):
    """
    Allowed |difference| per row. Every row matches R to about 1e-14 relative, with three honest limits
    that are R's own cancellation, not a different algorithm:
    - upper tail: R computes 0.5 - p + 0.5, so p is only known to about 1e-16 absolute;
    - tiny q (< 0.3), lower tail: 2 * pnorm(x) - 1 and pnorm(ac) - pnorm(ac - w) cancel to 1e-4..1e-13, and the
      last bit of those differences (R may use fused multiply-add) shows as up to 3e-10 relative;
    - nranges > 1: R's quadrature stops once an interval adds less than 1e-14, and the stop can land on the
      other side of the threshold: up to 1.5e-14 absolute.
    """
    tol = 1e-14 * d["p"] + 1.2e-15
    tol = np.where((d["lower_tail"]) & (d["q"] < 0.3), np.maximum(tol, 3e-10 * d["p"]), tol)
    return np.where(d["nranges"] > 1, np.maximum(tol, 1.5e-14), tol)


def test_ptukey_matches_r_on_a_grid(grid):
    grid = grid.copy()
    grid["p"] = grid["p"].astype(float)
    got = np.concatenate([
        ptukey(g["q"], g["nmeans"], g["df"], g["nranges"], lower_tail=lower)
        for lower, g in ((True, grid[grid["lower_tail"]]), (False, grid[~grid["lower_tail"]]))])
    expected = pd.concat([grid[grid["lower_tail"]], grid[~grid["lower_tail"]]])
    assert (np.abs(got - expected["p"].to_numpy()) <= _tolerance(expected)).all()


def test_ptukey_relative_accuracy_where_it_is_not_cancellation(grid):
    # lower tail and q >= 0.3, one range: relative 1e-14 as asked (R's value above 1e-300)
    d = grid[grid["lower_tail"] & (grid["q"] >= 0.3) & (grid["nranges"] == 1)].copy()
    d["p"] = d["p"].astype(float)
    d = d[d["p"] > 1e-300]
    got = ptukey(d["q"], d["nmeans"], d["df"])
    assert (np.abs(got - d["p"]) / d["p"]).max() < 1e-14


def test_ptukey_edges_as_in_r():
    assert ptukey(0, 3, 10) == 0 and ptukey(-1, 3, 10) == 0
    assert ptukey(np.inf, 3, 10) == 1 and ptukey(np.inf, 3, 10, lower_tail=False) == 0
    assert np.isnan(ptukey(1, 3, 1.5)) and np.isnan(ptukey(1, 1, 10)) and np.isnan(ptukey(1, 3, 10, nranges=0.5))
    assert np.isnan(ptukey(np.nan, 3, 10))
    # log.p, vectorized over every argument and the shape kept
    p = ptukey([[1.0, 2.0], [3.0, 4.0]], 3, [10, 20])
    assert p.shape == (2, 2)
    assert np.allclose(ptukey([[1.0, 2.0], [3.0, 4.0]], 3, [10, 20], log_p=True), np.log(p))
    assert np.allclose(ptukey(3.0, 4, 12, lower_tail=False, log_p=True), np.log1p(-ptukey(3.0, 4, 12)))


def test_ptukey_agrees_with_scipy_to_its_accuracy():
    from scipy import stats
    q = np.array([0.5, 1.5, 3.0, 4.5])
    assert np.allclose(ptukey(q, 5, 17), stats.studentized_range.cdf(q, 5, 17), rtol=0, atol=1e-6)


def test_ptukey_docstring_example_shows_r():
    """R 4.6.2: round(ptukey(3.5, 3, 20), 6) is 0.944108 and the upper tail 0.055892
    (ptukey(3.5, 3, 20) = 0.94410815091794065); the docstring printed 0.945346 and 0.054654
    before."""
    import doctest
    from pwf import _ptukey
    assert float(ptukey(3.5, 3, 20)) == pytest.approx(0.94410815091794065, rel=1e-13)
    test = doctest.DocTestParser().get_doctest(ptukey.__doc__, dict(vars(_ptukey)), "ptukey",
                                               None, 0)
    assert doctest.DocTestRunner().run(test).failed == 0


def test_ptukey_scalar_in_float_out_and_array_flags_rejected():
    # a scalar call gives a float (R has no 0-d arrays); lower_tail and log_p are single flags, as in R
    assert isinstance(ptukey(3, 3, 10), float)
    with pytest.raises(ValueError, match="single True/False"):
        ptukey(3, 3, 10, lower_tail=[True, False])
