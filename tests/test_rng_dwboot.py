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


# ---------------------------------------------------------------------- degenerate and tiny fits
# references: rng_dw_degenerate (make_reference.R, "RNG DEGENERATE CASES AND DURBIN-WATSON EDGE CASES"). R's residuals,
# dw and p for a fit with an explanatory variable and few residual degrees of freedom change with the BLAS (R's own noise),
# so the *_refblas columns are from R with the reference BLAS, which pwf reproduces bit for bit; fits with an
# intercept only are the same under every BLAS (p_same_blas).
import pandas as pd  # noqa: E402
from pwf import glm_linear_regression as _g  # noqa: E402

_DEG = _load_reference("rng_dw_degenerate")


def _hex(cell, shape=None):
    v = np.array([np.nan if t in ("NaN", "NA") else float.fromhex(t) for t in str(cell).split(";")])
    return v if shape is None else v.reshape(shape, order="F")


def _degenerate_fit(row):
    n, k = int(row["n"]), int(row["k"])
    d = pd.DataFrame(_hex(row["X"], (n, k + 1))[:, 1:], columns=[f"x{i}" for i in range(1, k + 1)])
    d["y"] = _hex(row["y"])
    return smf.ols("y ~ " + (" + ".join(f"x{i}" for i in range(1, k + 1)) or "1"), data=d).fit()


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning")
@pytest.mark.parametrize("i", range(len(_DEG)), ids=[f"n{r.n}_k{r.k}_df{r.df}_{r.id}" for r in _DEG.itertuples()])
def test_tiny_and_saturated_fits_equal_r(i):
    row = _DEG.iloc[i]
    fit = _degenerate_fit(row)
    pwf.set_seed(int(row["seed"]))
    out = glm_linear_regression._durbin_watson_test(fit)
    ref_p = np.nan if str(row["p_refblas"]) in ("NaN", "NA") else float(row["p_refblas"])
    got_p = out["dw.p"][0]
    assert (np.isnan(got_p) and np.isnan(ref_p)) or abs(got_p - ref_p) < 1e-12
    for col, key in [("dw.r", "r_refblas"), ("dw.dw", "dw_refblas")]:
        ref = _hex(row[key])[0]
        got = out[col][0]
        assert (np.isnan(got) and np.isnan(ref)) or got == ref  # the same double
    assert pwf.get_rng().runif(1)[0] == float.fromhex(row["next_runif_refblas"])  # the draw is always made


def test_exact_residuals_are_r_lm_fit_residuals_bit_for_bit():
    checked = 0
    for _, row in _DEG.iterrows():
        n, k = int(row["n"]), int(row["k"])
        if n < 2:
            continue
        X, y = _hex(row["X"], (n, k + 1)), _hex(row["y"])
        got = glm_linear_regression._lm_residuals_exact(X, y[:, None])[:, 0]
        np.testing.assert_array_equal(got, _hex(row["resid_refblas"]))
        checked += 1
    assert checked > 50


def test_intercept_only_fits_do_not_depend_on_the_blas():
    # n = 2 with an intercept only (1 residual df): half of the bootstrap columns repeat one residual; R's p is a
    # number or NA by the last bit of its QR, the same under the default and the reference BLAS
    stable = _DEG[(_DEG["k"] == 0) & (_DEG["n"] >= 2)]
    assert len(stable) >= 6 and stable["p_same_blas"].astype(str).eq("True").all()
    assert stable["resid_same_blas"].astype(str).eq("True").all()


def test_na_p_in_r_is_na_here_n2_intercept_only():
    # car 3.1.5, set.seed(7); durbinWatsonTest(lm(y ~ 1, data.frame(y = c(2.5, 1.1)))): r -0.5, dw 2, p NA, runif(1) 0.8937254
    fit = smf.ols("y ~ 1", data=pd.DataFrame({"y": [2.5, 1.1]})).fit()
    pwf.set_seed(7)
    out = glm_linear_regression._durbin_watson_test(fit)
    assert abs(out["dw.r"][0] + 0.5) < 1e-12 and abs(out["dw.dw"][0] - 2.0) < 1e-12 and np.isnan(out["dw.p"][0])
    assert abs(pwf.get_rng().runif(1)[0] - 0.8937254) < 1e-7


def test_unseeded_session_generator_is_time_seeded_not_an_error():
    pwf.get_rng()._seeded = False  # a fresh session: R seeds from the time at the first draw
    fit = _fit("a")
    out = glm_linear_regression._durbin_watson_test(fit)
    assert 0.0 <= out["dw.p"][0] <= 1.0
    pwf.set_seed(1)
