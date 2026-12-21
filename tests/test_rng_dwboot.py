"""Durbin-Watson bootstrap draws equal R's under pwf.set_seed (references: rng_dwboot_* from rwf / car)."""
import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

import pwf  # noqa: E402
from conftest import _load_data, _load_reference  # noqa: E402
from pwf import glm_linear_regression  # noqa: E402

CASES = {"a": ("charges ~ age", 1), "b": ("charges ~ age + bmi", 2)}


def _fit(case):
    return smf.ols(CASES[case][0], data=_load_data("insurance")).fit()


@pytest.mark.parametrize("case", list(CASES))
def test_draws_equal_r(case):
    fit = _fit(case)
    resid = np.asarray(fit.resid)
    n = len(resid)
    pwf.set_seed(CASES[case][1])
    idx = pwf.get_rng().sample_int(n, n * 1000, replace=True) - 1
    expected = _load_reference(f"rng_dwboot_{case}_draw")["draw"].to_numpy(float)
    np.testing.assert_allclose(resid[idx][:20], expected, rtol=1e-8)


@pytest.mark.parametrize("case", list(CASES))
def test_durbin_watson_and_state_equal_r(case):
    fit = _fit(case)
    pwf.set_seed(CASES[case][1])
    got = glm_linear_regression._durbin_watson_test(fit)
    ref = _load_reference(f"rng_dwboot_{case}_dw")
    np.testing.assert_allclose(got[["dw.r", "dw.dw"]].to_numpy(float), ref[["r", "dw"]].to_numpy(float), rtol=1e-9)
    assert got["dw.p"][0] == ref["p"][0]  # a multiple of 1/1000 that depends on every draw
    after = pwf.get_rng().runif(3)
    np.testing.assert_allclose(after, _load_reference(f"rng_dwboot_{case}_after")["u"].to_numpy(float), rtol=1e-12)


@pytest.mark.parametrize("case", list(CASES))
def test_report_regression_equals_r(case):
    pwf.set_seed(CASES[case][1])
    result = glm_linear_regression.report_regression(_fit(case), plot_diagnostics=False)
    ref = _load_reference(f"rng_dwboot_{case}_report")
    assert result["durbin_watson"]["dw.p"][0] == ref["dw.p"][0]
    np.testing.assert_allclose(result["durbin_watson"][["dw.r", "dw.dw"]].to_numpy(float),
                               ref[["dw.r", "dw.dw"]].to_numpy(float), rtol=1e-9)
    np.testing.assert_allclose(pwf.get_rng().runif(3),
                               _load_reference(f"rng_dwboot_{case}_report_after")["u"].to_numpy(float), rtol=1e-12)


def test_degenerate_fits_give_nan_and_keep_r_state():
    # R (car 3.x): n = 2 saturated fit and n = 1 intercept-only give NaN / NA, and the draw is still made;
    # runif(1) after set.seed(7) + the call is 0.8937254 (n = 2) and 0.4183893 (n = 1)
    import pandas as pd
    import statsmodels.formula.api as smf
    from pwf.glm_linear_regression import _durbin_watson_test
    for data, formula, after in [(pd.DataFrame({"x": [1.0, 2.0], "y": [2.0, 1.0]}), "y ~ x", 0.8937254),
                                 (pd.DataFrame({"y": [2.5]}), "y ~ 1", 0.4183893)]:
        pwf.set_seed(7)
        out = _durbin_watson_test(smf.ols(formula, data=data).fit())
        assert out[["dw.r", "dw.dw", "dw.p"]].isna().all().all()
        assert abs(pwf.get_rng().runif(1)[0] - after) < 1e-7
