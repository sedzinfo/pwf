"""Categorical cfa against lavaan: factors of one or two indicators (its warnings: standard errors
that cannot be computed, negative residual variances; standard errors and fit measures with df
below 0), its warning for starting values that imply a correlation above 1, the call text of
arguments given at their default value, and the order of the categories of a text column."""
import warnings

import numpy as np
import pytest

from conftest import _load_reference
from pwf.glm_sem import cfa, sem

CASES = {
    "one": ("F =~ E1", {}),
    "two": ("F =~ E1 + E2", {}),
    "two_stdlv": ("F =~ E1 + E2", {"std_lv": True}),
    "two_theta": ("F =~ E1 + E2", {"parameterization": "theta"}),
    "two_two": ("F1 =~ E1 + E2; F2 =~ N1 + N2", {}),
    "two_three": ("F1 =~ E1 + E2; F2 =~ N1 + N2 + N3", {}),
    "notpd": ("F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F1 ~~ 2*F2", {"std_lv": True}),
    # lavaan's check of the starting values: a fixed covariance above them warns before the fit
    "start_cov": ("F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F1 ~~ 0.3*F2", {}),
    "start_cov_small": ("F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F1 ~~ 0.04*F2", {}),
    "start_resid": ("F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; E1 ~~ 1.5*E2",
                    {"parameterization": "theta"}),
}
NOT_IDENTIFIED = ["one", "two", "two_stdlv", "two_theta"]
IDENTIFIED = ["two_two", "two_three", "start_cov", "start_cov_small", "start_resid"]
COULD_NOT = ("Could not compute standard errors! The information matrix could not be inverted. "
             "This may be a symptom that the model is not identified.")
KEYS = ["lhs", "op", "rhs"]


@pytest.fixture(scope="module")
def fits():
    data = _load_reference("lavaan_data")
    out = {}
    for case, (model, kwargs) in CASES.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = cfa(model, data, ordered=True, **kwargs)
        out[case] = (fit, [str(w.message) for w in caught])
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_warnings_as_lavaans(fits, reference, case):
    table = reference("cfa_small_warnings", keep_default_na=False)
    # lavaan's texts without their "lavaan->function(): " head
    expected = [text.split(": ", 1)[1] for text in table.loc[table["case"] == case, "warning"]]
    given = fits[case][1]
    vcov_texts = ("Could not compute", "does not appear to be positive definite")
    if any(part in text for text in expected for part in vcov_texts):
        # lavaan's numerical inverse of the singular information goes through in two of the four
        # models, and it then warns that the vcov is not positive definite; here the four are
        # singular
        assert COULD_NOT in given
    else:
        assert given == expected


@pytest.mark.parametrize("case", ["one", "two_stdlv"] + IDENTIFIED)
def test_standard_errors_as_lavaans(fits, reference, case):
    expected = reference(f"cfa_small_{case}_parameters", keep_default_na=False, na_values=["NA"])
    mine = fits[case][0].parameter_estimates(standardized=False)
    assert mine[KEYS].values.tolist() == expected[KEYS].values.tolist()
    # NA where lavaan cannot compute them (every free parameter of a model that is not
    # identified), 0 for the fixed ones
    assert (np.isnan(mine["se"].to_numpy(float)) == np.isnan(expected["se"].to_numpy(float))).all()
    if case in IDENTIFIED:  # the estimates are lavaan's
        for column in ["est", "se"]:
            np.testing.assert_allclose(mine[column].to_numpy(float),
                                       expected[column].to_numpy(float),
                                       rtol=1e-4, atol=1e-5, equal_nan=True, err_msg=column)


@pytest.mark.parametrize("case", list(CASES))
def test_fit_measures_as_lavaans(fits, reference, case):
    expected = reference(f"cfa_small_{case}_fit")
    mine = fits[case][0].fit_measures()
    assert mine.index.tolist() == expected["measure"].tolist()
    mine, theirs = mine.to_numpy(float), expected["value"].to_numpy(float)
    assert (np.isnan(mine) == np.isnan(theirs)).all()
    ok = ~np.isnan(theirs)
    # the estimates of a model that is not identified are one point of a ridge: its residuals are
    # 0 (to 2e-8 in lavaan), whatever the point
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("estimator", ["WLSMV", "ULSMV", "DWLS", "ULS", "WLSM", "ULSM"])
def test_fit_measures_with_negative_df_for_each_estimator(reference, estimator):
    table = reference("cfa_small_two_estimators_fit")
    expected = table[table["estimator"] == estimator]
    data = _load_reference("lavaan_data")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # not identified: no standard errors
        mine = cfa("F =~ E1 + E2", data, ordered=True, estimator=estimator).fit_measures()
    assert mine.index.tolist() == expected["measure"].tolist()
    mine, theirs = mine.to_numpy(float), expected["value"].to_numpy(float)
    # rmsea.scaled is 0, but NA with the mean-adjusted test of WLSM and ULSM
    assert (np.isnan(mine) == np.isnan(theirs)).all()
    ok = ~np.isnan(theirs)
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("case", NOT_IDENTIFIED)
def test_modification_indices_stop_as_lavaan(fits, case):
    with pytest.raises(ValueError, match="information matrix is singular"):
        fits[case][0].modification_indices()


def test_call_shows_the_arguments_given_as_lavaans(reference):
    expected = reference("cfa_call_given")
    df = _load_reference("lavaan_data")[["E1", "E2", "E3"]]
    model = "F =~ E1 + E2 + E3"
    fits = {
        "defaults": cfa(model, data=df, ordered=True, std_lv=False, missing="listwise",
                        parameterization="delta"),
        "theta": cfa(model, data=df, ordered=True, estimator="WLSMV", std_lv=True,
                     missing="default", parameterization="theta"),
        "sem": sem(model, data=df, ordered=True, meanstructure=True, fixed_x=False),
        "as_given": cfa(model, data=df, ordered=["E1", "E2", "E3"], missing="Listwise",
                        parameterization="Delta", estimator="wlsmv"),
    }
    for case, fit in fits.items():
        assert fit.r_call == expected.loc[expected["case"] == case, "call"].tolist(), case


def test_call_without_readable_arguments_shows_the_ones_that_differ_from_their_defaults():
    df = _load_reference("lavaan_data")[["E1", "E2", "E3"]]
    model = "F =~ E1 + E2 + E3"
    options = {"std_lv": False, "parameterization": "theta"}  # **options: the call cannot be read
    fit = cfa(model, data=df, ordered=True, **options)
    first = 'lavaan::lavaan(model=model,data=df,ordered=TRUE,parameterization="theta",'
    assert fit.r_call[0] == first


def test_text_categories_are_in_rs_order(reference):
    data = reference("cfa_text_levels_data")
    expected = reference("cfa_text_levels_parameters", keep_default_na=False, na_values=["NA"])
    mine = cfa("F =~ E1 + E2 + E3", data, ordered=True).parameter_estimates(standardized=False)
    assert mine[KEYS].values.tolist() == expected[KEYS].values.tolist()
    # factor(c("a", "A", "b", "B", "c")) has the levels a, A, b, B, c (by code point: A, B, a, b, c)
    np.testing.assert_allclose(mine["est"].to_numpy(float), expected["est"].to_numpy(float),
                               rtol=1e-5, atol=1e-6)


# models that are not identified with df > 0 (the verifier's cases): a factor with one indicator,
# two orthogonal factors with two each
SINGULAR = {
    "single": ("F1 =~ E1 + E2 + E3; F2 =~ N1", "WLSMV"),
    "single_wlsm": ("F1 =~ E1 + E2 + E3; F2 =~ N1", "WLSM"),
    "single_dwls": ("F1 =~ E1 + E2 + E3; F2 =~ N1", "DWLS"),
    "orth_two": ("F1 =~ E1 + E2; F2 =~ N1 + N2; F1 ~~ 0*F2", "ULSMV"),
}


@pytest.mark.parametrize("case", list(SINGULAR))
def test_scaled_test_of_a_singular_information_as_lavaans(reference, case):
    model, estimator = SINGULAR[case]
    data = _load_reference("lavaan_data")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = cfa(model, data, ordered=True, estimator=estimator)
    given = [str(w.message) for w in caught]
    table = reference("cfa_verify_singular_warnings", keep_default_na=False)
    expected = [text.split(": ", 1)[1] for text in table.loc[table["case"] == case, "warning"]]
    # lavaan's scaled tests cannot invert the information either (not DWLS's standard test); its
    # other warnings depend on its point of the ridge of exact fits (test_warnings_as_lavaans)
    robust = "could not invert information matrix needed for robust test statistic"
    assert (robust in given) == (robust in expected)
    table = reference("cfa_verify_singular_fit")
    expected = table[table["case"] == case]
    mine = fit.fit_measures()
    assert mine.index.tolist() == expected["measure"].tolist()
    mine, theirs = mine.to_numpy(float), expected["value"].to_numpy(float)
    # the scaled statistic and the scaled and robust measures are NA, the baseline's are not
    assert (np.isnan(mine) == np.isnan(theirs)).all()
    ok = ~np.isnan(theirs)
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=1e-4, atol=1e-7)
