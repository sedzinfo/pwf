import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import assert_matches_reference
from pwf import glm_means

# wilcox.test finds its normal-approximation CI with uniroot(tol = 1e-4); the
# Python port uses brentq with the same tolerance, so bounds agree to ~1e-4.
# the interval comes from R's uniroot(tol = 1e-4) itself (_rcompat.r_uniroot), so it matches to ~1e-12
WTEST_TOL = {"CI_l": (1e-10, 1e-10), "CI_u": (1e-10, 1e-10)}


@pytest.fixture
def df_blood_pressure_na(df_blood_pressure):
    """Same NAs as df_blood_pressure_na in tests/reference/make_reference.R (1-based rows there)."""
    df = df_blood_pressure.copy()
    df.loc[[2, 49, 98], "bp_before"] = np.nan
    df.loc[[9, 69], "agegrp"] = np.nan
    return df


def test_compute_cohens_d(load_data, reference):
    expected = reference("compute_cohens_d")
    data = {"bp_before ~ sex": load_data("blood_pressure"), "bp_after ~ sex": load_data("blood_pressure"),
            "charges ~ smoker": load_data("insurance")}
    result = [glm_means.compute_cohens_d(f, data[f]) for f in expected["formula"]]
    np.testing.assert_allclose(result, expected["d"], rtol=1e-10)


def test_compute_cohens_d_needs_two_levels(df_blood_pressure):
    with pytest.raises(ValueError, match="exactly 2 levels"):
        glm_means.compute_cohens_d("bp_before ~ agegrp", df_blood_pressure)


def test_compute_wilcoxon_effect_size(load_data, reference):
    expected = reference("compute_wilcoxon_effect_size").set_index("case")["r"]
    bp = load_data("blood_pressure")
    bp = bp[bp["agegrp"].isin(["30-45", "46-59"])]
    insurance = load_data("insurance")
    children_4_5 = insurance[insurance["children"].isin([4, 5])]
    result = {
        "bp_before_agegrp": glm_means.compute_wilcoxon_effect_size("bp_before ~ agegrp", bp),
        "bp_before_agegrp_nocorrect": glm_means.compute_wilcoxon_effect_size("bp_before ~ agegrp", bp, correct=False),
        "charges_children_4_5": glm_means.compute_wilcoxon_effect_size("charges ~ children", children_4_5),
    }
    for case, r in result.items():
        np.testing.assert_allclose(r, expected[case], rtol=1e-10, err_msg=case)


@pytest.mark.parametrize("alternative", ["two.sided", "less", "greater"])
def test_report_ttests(df_blood_pressure, reference, alternative):
    result = glm_means.report_ttests(df=df_blood_pressure, dv=[4, 5], iv=[2, 3], alternative=alternative)
    assert_matches_reference(result, reference(f"report_ttests_{alternative}"))


def test_report_ttests_accepts_column_names(df_blood_pressure):
    by_position = glm_means.report_ttests(df=df_blood_pressure, dv=[4, 5], iv=[2, 3])
    by_name = glm_means.report_ttests(df=df_blood_pressure, dv=["bp_before", "bp_after"], iv=["sex", "agegrp"])
    assert by_position.equals(by_name)


def test_report_ttests_var_equal(df_blood_pressure, reference):
    result = glm_means.report_ttests(df=df_blood_pressure, dv=4, iv=[2, 3], var_equal=True)
    assert_matches_reference(result, reference("report_ttests_var_equal"))


def test_report_ttests_na(df_blood_pressure_na, reference):
    result = glm_means.report_ttests(df=df_blood_pressure_na, dv=4, iv=3)
    assert_matches_reference(result, reference("report_ttests_na"))


def test_report_ttests_insurance(load_data, reference):
    result = glm_means.report_ttests(df=load_data("insurance"), dv=7, iv=[2, 4])
    assert_matches_reference(result, reference("report_ttests_insurance"))


@pytest.mark.parametrize("alternative", ["two.sided", "less", "greater"])
def test_report_wtests(df_blood_pressure, reference, alternative):
    result = glm_means.report_wtests(df=df_blood_pressure, dv=[4, 5], iv=[2, 3], alternative=alternative)
    assert_matches_reference(result, reference(f"report_wtests_{alternative}"), column_tol=WTEST_TOL)


def test_report_wtests_na(df_blood_pressure_na, reference):
    result = glm_means.report_wtests(df=df_blood_pressure_na, dv=4, iv=3)
    assert_matches_reference(result, reference("report_wtests_na"), column_tol=WTEST_TOL)


def test_report_wtests_insurance(load_data, reference):
    """Includes children 4 vs 5 (both groups < 50, no ties), which uses the exact test."""
    result = glm_means.report_wtests(df=load_data("insurance"), dv=7, iv=[2, 4])
    assert_matches_reference(result, reference("report_wtests_insurance"), column_tol=WTEST_TOL)


def test_report_wtests_insurance_less(load_data, reference):
    result = glm_means.report_wtests(df=load_data("insurance"), dv=7, iv=4, alternative="less")
    assert_matches_reference(result, reference("report_wtests_insurance_less"), column_tol=WTEST_TOL)


def test_report_ttests_writes_excel(df_blood_pressure, tmp_path):
    file = tmp_path / "ttest"
    result = glm_means.report_ttests(df=df_blood_pressure, dv=4, iv=2, file=str(file))
    assert (tmp_path / "ttest.xlsx").exists()
    assert len(result) == 1


def test_report_ttests_mu_and_conf_level_match_rwf(df_blood_pressure, reference):
    result = glm_means.report_ttests(df=df_blood_pressure, dv=[4, 5], iv=[2, 3], mu=2, conf_level=0.9)
    assert_matches_reference(result, reference("report_ttests_mu_conf"))


def test_report_wtests_options_match_rwf(df_blood_pressure, reference):
    result = glm_means.report_wtests(df=df_blood_pressure, dv=[4, 5], iv=[2, 3], exact=False, correct=False,
                                     conf_level=0.9)
    assert_matches_reference(result, reference("report_wtests_asymptotic_uncorrected"), column_tol=WTEST_TOL)
    result = glm_means.report_wtests(df=df_blood_pressure, dv=4, iv=2, mu=3)
    assert_matches_reference(result, reference("report_wtests_mu"), column_tol=WTEST_TOL)
    small = df_blood_pressure.iloc[list(range(12)) + list(range(60, 72))]
    result = glm_means.report_wtests(df=small, dv=[4, 5], iv=2, exact=True)
    assert_matches_reference(result, reference("report_wtests_exact"), column_tol=WTEST_TOL)


# Greek group labels: R orders the levels in its ICU collation (Δύο before Ένας); expected values
# printed by rwf::report_ttests and rwf::report_wtests in R 4.6.2
GREEK = pd.DataFrame({"y": [.1, .5, -.3, .9, .2, -.4, .3, 0, -.1, 0],
                      "g": ["Ένας"] * 5 + ["Δύο"] * 5})


def test_report_ttests_orders_greek_levels_as_r():
    result = glm_means.report_ttests(df=GREEK, dv="y", iv="g")
    assert list(result[["level1", "level2"]].iloc[0]) == ["Δύο", "Ένας"]
    expected = {"t": -1.38999117684182, "CI_l": -0.877413983867735, "CI_u": 0.237413983867735,
                "mean1": -0.04, "mean2": 0.28}
    for column, value in expected.items():
        assert result[column].iloc[0] == pytest.approx(value, abs=1e-12)


def test_report_wtests_orders_greek_levels_as_r():
    result = glm_means.report_wtests(df=GREEK, dv="y", iv="g")
    assert list(result[["level1", "level2"]].iloc[0]) == ["Δύο", "Ένας"]
    assert result["W"].iloc[0] == 6
    assert result["p"].iloc[0] == pytest.approx(0.206349206349206, abs=1e-12)


def test_report_ttests_matches_alternative_as_r(df_blood_pressure):
    # R: report_ttests(df_blood_pressure, 4, 2, alternative = "g") runs the "greater" test
    result = glm_means.report_ttests(df=df_blood_pressure, dv="bp_before", iv="sex",
                                     alternative="g")
    assert result["alternative"].iloc[0] == "greater"
    assert result["p"].iloc[0] == pytest.approx(0.996877936562997, abs=1e-12)
    assert result["CI_l"].iloc[0] == pytest.approx(-8.98708430379036, abs=1e-10)
    for test in (glm_means.report_ttests, glm_means.report_wtests):
        for alternative in ("bogus", "Less", ""):
            with pytest.raises(ValueError, match="'arg' should be one of"):
                test(df=df_blood_pressure, dv="bp_before", iv="sex", alternative=alternative)


def test_cohens_d_comment_matches_rwf():
    assert glm_means._COHENS_D_COMMENT.endswith("Very large\t1.20\t\tSawilowsky (2009)\n"
                                                "Huge\t\t2.0\t\tSawilowsky (2009)")


@pytest.mark.parametrize("function, y, g, message", [
    (glm_means.report_ttests, [1, 2, 3, 4, 5], list("aaaab"), "not enough 'y' observations"),
    (glm_means.report_wtests, [1, 2, 3, 4, 5], list("aaaab"),
     "there must be at least 2 observations in each group"),
    (glm_means.report_ttests, [1, 1, 1, 2, 2, 2], list("aaabbb"), "data are essentially constant"),
    (glm_means.report_ttests, [1, 2, 3, 4], list("aaaa"), "n < m"),
    (glm_means.report_wtests, [1, 2, 3, 4], list("aaaa"), "n < m"),
])
def test_degenerate_groups_stop_as_r(function, y, g, message):
    # R's errors from t.test, bartlett.test and combn (rwf report_ttests / report_wtests)
    data = pd.DataFrame({"y": np.array(y, dtype=float), "g": g})
    with pytest.raises(ValueError, match=f"^{message}$"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        function(data, "y", "g")


def test_bartlett_as_r():
    """R 4.6.2: bartlett.test(list(c(1, 2, 4), c(2, 3, 3.5, 5, 9))) gives K-squared
    0.6445733396046549, to the bit with R's var() and long double sums, and p 0.42205956035194664;
    a constant group gives Inf and 0, two constant groups NaN, without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        k_squared, p = glm_means._r_bartlett(np.array([1.0, 2.0, 4.0]),
                                             np.array([2.0, 3.0, 3.5, 5.0, 9.0]))
        constant = glm_means._r_bartlett(np.array([1.0, 1.0, 1.0]), np.array([2.0, 3.0, 5.0]))
        both = glm_means._r_bartlett(np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0]))
    assert k_squared == 0.6445733396046549
    np.testing.assert_allclose(p, 0.42205956035194664, rtol=1e-15)
    assert constant == (np.inf, 0) and np.isnan(both).all()


def test_t_test_with_equal_variances_and_a_group_of_one_as_r():
    # R: t.test(5, c(2, 3, 4.5), var.equal = TRUE) skips the NA variance of the group of one;
    # the means and variances are R's (long double sums), so t and the interval agree to the bit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = glm_means._t_test_two_sample(np.array([5.0]), np.array([2.0, 3.0, 4.5]),
                                              var_equal=True)
    assert result["statistic"] == 1.26178653628809 and result["parameter"] == 2
    np.testing.assert_allclose(result["p_value"], 0.33424971406431725, rtol=1e-14)
    assert result["conf_int"] == (-4.41827614604244, 8.084942812709107)


@pytest.mark.parametrize("options, expected", [
    ({}, (-3.6974999774456005, 1.3674999774456005)),
    ({"alternative": "less", "var_equal": True, "conf_level": 0.9}, (-np.inf, 0.33401586411160683)),
    ({"alternative": "greater", "mu": 0.5}, (-3.1876591926253464, np.inf)),
])
def test_report_ttests_ci_uses_r_qt(options, expected):
    # R: t.test(y ~ g, data = d, ...)$conf.int; with 7 df, scipy's t.ppf is 5e-12 away
    data = pd.DataFrame({"y": [1.2, 3.4, 2.2, 5.1, 4.4, 2.5, 3.9, 6.1, 5.2],
                         "g": ["a"] * 5 + ["b"] * 4})
    result = glm_means.report_ttests(df=data, dv="y", iv="g", **options)
    np.testing.assert_allclose(result[["CI_l", "CI_u"]].iloc[0], expected, rtol=1e-13)
