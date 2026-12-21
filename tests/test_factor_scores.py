"""
pwf._factor_scores.factor_scores against psych::factor.scores (make_reference.R, "FACTOR SCORES"): every method,
orthogonal and oblique loadings, raw data with and without missing values (each impute option), a correlation
matrix, Grice's R2, a given rho and a singular correlation matrix; and psych::fa(scores = <method>), whose
weights, scores and R2.scores are what fa() will take from factor_scores().
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import REFERENCE_DIR, _load_reference
from pwf._factor_scores import factor_scores

METHODS = ["Thurstone", "regression", "tenBerge", "Anderson", "Bartlett", "Harman", "components"]
# the R options of each case: (data, loadings, phi, factor_scores arguments)
CASES = {
    "orth": ("data", "orth", False, {}),
    "obl": ("data", "obl", True, {}),
    "obl_nophi": ("data", "obl", False, {}),
    "one": ("data", "one", False, {}),
    "na_none": ("na", "obl", True, {}),
    "na_median": ("na", "obl", True, {"missing": True, "impute": "median"}),
    "na_mean": ("na", "obl", True, {"missing": True, "impute": "mean"}),
    "na_mean_nomissing": ("na", "obl", True, {"missing": False, "impute": "mean"}),
    "na_none_missing": ("na", "obl", True, {"missing": True, "impute": "none"}),
    "complete_median": ("data", "obl", True, {"missing": True, "impute": "median"}),
    "cor_orth": ("cor", "orth", False, {}),
    "cor_obl": ("cor", "obl", True, {}),
    "grice": ("data", "obl", True, {"grice": True}),
    "rho": ("data", "obl", True, {"rho": "rho"}),
    "singular": ("dup", "dup", True, {}),
}


def _loadings(name):
    if name == "dup":
        return _load_reference("factor_scores_dup_loadings").to_numpy()
    if name == "one":
        # psych's one-factor loadings are not stored: take the first column of the two-factor fit's data again
        pytest.skip("one-factor loadings are derived in test_one_factor")
    return _load_reference(f"factor_scores_loadings_{name}").drop(columns="item").to_numpy()


def _data(name):
    if name == "cor":
        return pd.DataFrame(_load_reference("factor_scores_data").corr().to_numpy())
    return _load_reference({"data": "factor_scores_data", "na": "factor_scores_data_na",
                            "dup": "factor_scores_dup_data"}[name])


def _parts(reference):
    return {part: rows.drop(columns=["part", "row"]).to_numpy() for part, rows in reference.groupby("part", sort=False)}


def _check(result, expected, rtol=1e-9, atol=1e-10):
    if "scores" in expected:
        np.testing.assert_allclose(np.asarray(result.scores, dtype=float), expected["scores"], rtol=rtol, atol=atol,
                                   err_msg="scores")
    else:
        assert result.scores is None
    np.testing.assert_allclose(np.asarray(result.weights, dtype=float), expected["weights"], rtol=rtol, atol=atol,
                               err_msg="weights")
    np.testing.assert_allclose(np.asarray(result.r_scores, dtype=float), expected["r_scores"], rtol=rtol, atol=atol,
                               err_msg="r_scores")
    np.testing.assert_allclose(result.R2, expected["R2"][0], rtol=rtol, atol=atol, err_msg="R2")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", [c for c in CASES if c != "one"])
def test_factor_scores_equal_psych(case, method):
    data_name, loadings_name, with_phi, arguments = CASES[case]
    path = REFERENCE_DIR / f"factor_scores_{case}_{method}.csv"
    if not path.exists():
        pytest.skip("psych stops on this case")
    if case == "singular" and method == "tenBerge":
        # the duplicated item leaves an eigenvalue of rounding noise (2.9e-16 in R, 6.8e-16 here) on either side of
        # eps, which decides whether cor.smooth smooths: psych itself gives no stable answer
        pytest.skip("tenBerge on an exactly singular matrix depends on eigenvalue rounding noise")
    arguments = dict(arguments)
    if arguments.get("rho") == "rho":
        arguments["rho"] = _load_reference("factor_scores_rho").to_numpy()
    phi = _load_reference("factor_scores_phi_obl").to_numpy() if with_phi else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = factor_scores(_data(data_name), _loadings(loadings_name), phi=phi, method=method, **arguments)
    _check(result, _parts(_load_reference(f"factor_scores_{case}_{method}")))


def _one_factor_loadings():
    """psych's one-factor minres loadings of the ten items, recovered from the stored weights: R W = f for Thurstone."""
    data = _load_reference("factor_scores_data")
    weights = _parts(_load_reference("factor_scores_one_Thurstone"))["weights"]
    return data.corr().to_numpy() @ weights


@pytest.mark.parametrize("method", METHODS)
def test_one_factor(method):
    path = REFERENCE_DIR / f"factor_scores_one_{method}.csv"
    if not path.exists():
        pytest.skip("psych stops on this case")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = factor_scores(_data("data"), _one_factor_loadings(), method=method)
    _check(result, _parts(_load_reference(f"factor_scores_one_{method}")), rtol=1e-8, atol=1e-9)


def test_default_method_is_tenberge():
    phi = _load_reference("factor_scores_phi_obl").to_numpy()
    result = factor_scores(_data("data"), _loadings("obl"), phi=phi)
    _check(result, _parts(_load_reference("factor_scores_default")))


def test_psych_cases_are_complete():
    # psych::factor.scores stops on none of the methods for the ordinary cases: a missing file is a gap
    for case in ["orth", "obl", "na_median", "cor_obl", "singular"]:
        for method in METHODS:
            assert (REFERENCE_DIR / f"factor_scores_{case}_{method}.csv").exists(), (case, method)


def test_none_returns_nothing():
    result = factor_scores(_data("data"), _loadings("orth"), method="none")
    assert result.scores is None and result.weights is None


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError):
        factor_scores(_data("data"), _loadings("orth"), method="nonsense")


def test_result_names_and_index():
    data = _data("data")
    loadings = pd.DataFrame(_loadings("orth"), index=data.columns, columns=["A", "B"])
    result = factor_scores(data, loadings, method="Thurstone")
    assert list(result.scores.columns) == ["A", "B"] and result.scores.index.equals(data.index)
    assert list(result.weights.index) == list(data.columns)


# psych::fa(scores = <method>): what fa() keeps in $weights, $scores and $R2.scores
FA_CASES = {
    "two_obl": ("data", {}), "two_obl_oblique": ("data", {"oblique": True}), "two_varimax": ("data", {}),
    "one_na": ("one", {"missing": True}), "one_na_mean": ("one", {"missing": True, "impute": "mean"}),
    "one_na_nomissing": ("one", {}),
}


@pytest.mark.parametrize("method", METHODS + ["none"])
@pytest.mark.parametrize("case", list(FA_CASES))
def test_fa_scores_argument(case, method):
    path = REFERENCE_DIR / f"factor_scores_fa_{case}_{method}.csv"
    if not path.exists():
        pytest.skip("psych stops on this case")
    data_name, options = FA_CASES[case]
    expected = _parts(_load_reference(f"factor_scores_fa_{case}_{method}"))
    nf = expected["loadings"].shape[1]
    data = _load_reference("factor_scores_data" if data_name == "data" else "factor_scores_fa_data_one")
    missing, impute = options.get("missing", False), options.get("impute", "none")
    if missing:
        # psych::fa imputes the median itself (the mean for impute = "mean") and then calls factor.scores with the
        # same missing and impute: the imputed data are what the scores come from, and impute = "mean" takes
        # factor.scores' mean-of-weighted-items path
        data = data.fillna(data.mean() if impute == "mean" else data.median())
    phi = expected.get("phi")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = factor_scores(data, expected["loadings"], phi=None if options.get("oblique") else phi,
                               method=method, missing=missing, impute=impute)
    if method == "none":
        assert result.weights is None
        return
    np.testing.assert_allclose(np.asarray(result.weights, dtype=float), expected["weights"], rtol=1e-9, atol=1e-10)
    if "scores" in expected:
        np.testing.assert_allclose(np.asarray(result.scores, dtype=float), expected["scores"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(result.R2, expected["R2"][0][:nf], rtol=1e-9, atol=1e-10)


def test_one_factor_anderson_stops_as_psych_does():
    # psych's invMatSqrt builds diag(1 / sqrt(v)) of a single value: an identity of that size, so R stops
    # ("non-conformable arguments") for this loading (no reference file exists, psych::factor.scores errors).
    # This also is what psych::fa(x, 1, scores = "Anderson") does (also with missing = TRUE), because fa() passes
    # a plain loadings matrix: the switch to Thurstone happens only for an fa object given to factor.scores
    assert not (REFERENCE_DIR / "factor_scores_one_Anderson.csv").exists()
    with pytest.raises(ValueError, match="non-conformable"):
        factor_scores(_data("data"), _one_factor_loadings(), method="Anderson")
