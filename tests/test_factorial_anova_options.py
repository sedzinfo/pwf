import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import re
import warnings
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from conftest import _load_reference, assert_matches_reference  # noqa: E402
import pwf  # noqa: E402
from pwf import glm_one_way_anova as anova  # noqa: E402
from test_glm_one_way_anova import FACTORIAL_P_TOL  # noqa: E402  (one tolerance, explained there)
from test_glm_one_way_anova import EZ_WARNING_FILTERS  # noqa: E402

pytestmark = EZ_WARNING_FILTERS  # ez's warnings, which R gives too (see test_glm_one_way_anova.py)


CASES = {
    "type2_between": dict(between=["B1", "B2"], type=2),
    "type2_between_unadjusted": dict(between=["B1", "B2"], type=2, white_adjust=False),
    "type2_mixed": dict(within=["W1"], between=["B1"], type=2),
    "type2_mixed_2x2": dict(within=["W1", "W2"], between=["B1", "B2"], type=2, white_adjust=False),
    "type2_within": dict(within=["W1", "W2"], type=2),
    "type1_mixed": dict(within=["W1"], between=["B1"], type=1),
    "type1_mixed_2x2": dict(within=["W1", "W2"], between=["B1", "B2"], type=1, white_adjust=False),
    "type1_within": dict(within=["W1", "W2"], type=1),
    "between_covariate": dict(within=["W1"], between=["B1"], between_covariates=["B2"]),
    "within_covariate": dict(within=["W1"], between=["B1"], within_covariates=["W2"]),
    "both_covariates": dict(within=["W1"], between=["B1"], within_covariates=["W2"], between_covariates=["B2"],
                            type=2),
    # ez tests a within-only design with car's type 3 whatever type says (but 1)
    "type4_within": dict(within=["W1", "W2"], type=4),
    "type4_within_string": dict(within=["W1"], type="4", white_adjust=False),
}
# ids 1, 2 and 14 dropped as in tests/reference/make_reference.R ("FACTORIAL ANOVA OPTIONS")
UNBALANCED_CASES = {
    "unbalanced_type2_mixed": dict(within=["W1"], between=["B1"], type=2),
    "unbalanced_type1_mixed": dict(within=["W1"], between=["B1"], type=1),
    "unbalanced_type2_between": dict(between=["B1", "B2"], type=2),
    "unbalanced_type2_between_unadjusted": dict(between=["B1", "B2"], type=2, white_adjust=False),
    "unbalanced_type1_between": dict(between=["B1", "B2"], type=1, white_adjust=False),
}


@pytest.fixture(scope="module")
def df_factorial():
    return _load_reference("factorial_data")


def _check(result, reference, case, prefix="report_factorial_anova_options"):
    prefix = f"{prefix}_{case}"
    assert_matches_reference(result["omnibus"], reference(f"{prefix}_omnibus"), rtol=1e-8, atol=1e-10)
    # sjstats rounds to 3 decimals, so allow one unit in the last place
    assert_matches_reference(result["omnibus_effect_size"], reference(f"{prefix}_effect_size"),
                             rtol=0, atol=1.001e-3)
    assert_matches_reference(result["post_hoc"], reference(f"{prefix}_post_hoc"),
                             column_tol={"p.value": FACTORIAL_P_TOL})


@pytest.mark.parametrize("case", CASES)
def test_factorial_anova_options(df_factorial, reference, case):
    result = anova.report_factorial_anova(df=df_factorial, wid="id", dv=["DV1", "DV2"], **CASES[case])
    _check(result, reference, case)


@pytest.mark.parametrize("case", UNBALANCED_CASES)
def test_factorial_anova_options_unbalanced(df_factorial, reference, case):
    unbalanced = df_factorial[~df_factorial["id"].isin([1, 2, 14])]
    result = anova.report_factorial_anova(df=unbalanced, wid="id", dv="DV1", **UNBALANCED_CASES[case])
    _check(result, reference, case)


def test_type_one_between_only_fails_as_in_r(df_factorial):
    # car::Anova has no type 1: ez stops with match.arg(type) (R's message is checked in test_errors_as_in_r)
    with pytest.raises(ValueError, match="should be one of"):
        anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", between=["B1", "B2"], type=1)


def test_diff_with_a_between_factor_as_in_r(df_factorial, reference):
    # since rwf's report_factorial_anova() of 22/12 (make_reference.R, "FACTORIAL ANOVA WITH diff, ...")
    d2 = df_factorial[df_factorial["W2"] != "F"]
    result = anova.report_factorial_anova(df=d2, wid="id", dv="DV1", within=["W1"], within_full=["W2"],
                                          between=["B1"], diff="W2")
    _check(result, reference, "diff_mixed")


def test_unknown_type_rejected(df_factorial):
    # car's match.arg(type) (R's message is checked in test_type_four_stops_as_in_r)
    with pytest.raises(ValueError, match="should be one of"):
        anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", between=["B1"], type=4)


TYPE4_ERRORS = {
    "type4_between": (False, dict(between=["B1"], type=4)),
    "type4_mixed": (False, dict(within=["W1"], between=["B1"], type=4)),
    "type4_between_unbalanced": (True, dict(between=["B1"], type=4)),
    "type4_mixed_unbalanced": (True, dict(within=["W1"], between=["B1"], type=4)),
    "type_text_within": (False, dict(within=["W1"], type="III")),
}


@pytest.mark.parametrize("case", TYPE4_ERRORS)
def test_type_four_stops_as_in_r(df_factorial, reference, case):
    # R: make_reference.R's report_factorial_anova_options_type4_errors (car's match.arg, ez's
    # message after its try(), and the missing object of a type pasted into ez's call)
    unbalanced, kwargs = TYPE4_ERRORS[case]
    data = df_factorial[~df_factorial["id"].isin([1, 2, 14])] if unbalanced else df_factorial
    expected = reference("report_factorial_anova_options_type4_errors").set_index("case")["message"]
    with pytest.raises(ValueError) as error:
        anova.report_factorial_anova(df=data, wid="id", dv="DV1", **kwargs)
    assert str(error.value) == expected[case]


@pytest.mark.parametrize("kwargs, expected", [
    # R: report_factorial_anova(df, wid = "id", dv = "DV1", ...): "TRUE" and "T" are TRUE, which ez
    # takes as type 1 (aov); "Inf" gives car's type 3 (within only); "2L" is 2
    (dict(within=["W2"], type="TRUE"), [("W2", 2.72041170097358, 0.072812627753566)]),
    (dict(within=["W2"], type="T"), [("W2", 2.72041170097358, 0.072812627753566)]),
    (dict(within=["W2"], type="Inf"), [("W2", 2.72041170097351, 0.0728126277535704),
                                       ("(Intercept)", 8746.61061262989, 1.3685708562477e-43)]),
    (dict(within=["W2"], type=np.inf), [("W2", 2.72041170097351, 0.0728126277535704),
                                        ("(Intercept)", 8746.61061262989, 1.3685708562477e-43)]),
    (dict(between=["B2"], type="2L"), [("B2", 0.0136450743753854, 0.986453160215424)]),
])
def test_type_text_read_as_r(df_factorial, kwargs, expected):
    # rwf pastes type into the ezANOVA call it parses, so a string is read as R code
    omnibus = anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", **kwargs)["omnibus"]
    assert list(omnibus["Effect"]) == [effect for effect, _, _ in expected]
    np.testing.assert_allclose(omnibus["F"].astype(float), [f for _, f, _ in expected], rtol=1e-9)
    np.testing.assert_allclose(omnibus["p"].astype(float), [p for _, _, p in expected], rtol=1e-8)


def test_type_four_title_and_call_as_in_r(df_factorial, tmp_path):
    # R: report_factorial_anova(df = d, ..., within = c("W1", "W2"), type = 4, file = ...): the
    # title says type 4 and the call keeps type=4
    file = str(tmp_path / "t4")
    anova.report_factorial_anova(df=df_factorial, wid="id", dv=["DV1", "DV2"], within=["W1", "W2"],
                                 type=4, file=file)
    import openpyxl
    workbook = openpyxl.load_workbook(f"{file}.xlsx")
    assert workbook["ANOVA within"]["A1"].comment.text == "Sum of Squares type: 4"  # rwf's title
    call = workbook["call"]["B2"].value
    assert call.startswith("report_factorial_anova(df=df_factorial,dv=c(DV1,DV2),wid=id,"
                           "within=c(W1,W2),type=4,file=")


##########################################################################################
# diff, errors, covariates with missing levels and bootstraps (tests/reference/make_reference.R,
# "FACTORIAL ANOVA DIFF, ERRORS, BOOTSTRAPS AND PTUKEY")
##########################################################################################
DIFF_CASES = {
    "wcov": dict(within=["W"], within_covariates=["WC"], diff="WC"),
    "wcov_reverse": dict(within=["W"], within_covariates=["WC"], diff="WC", reverse_diff=True),
    "wcov_between": dict(within=["W"], between=["B"], within_covariates=["WC"], diff="WC"),
    "wcov_between_reverse": dict(within=["W"], between=["B"], within_covariates=["WC"], diff="WC", reverse_diff=True),
}
ZERO = 1e-20  # a sum of squares below this is rounding noise in R (the covariate removes the whole effect)


def _compare_with_zero_rows(result, expected):
    """
    Rows whose SSn is numerically zero in R (the covariate removes everything, SSn about 1e-31) only have their
    sums of squares compared with an absolute tolerance: F and p of 1e-31 / 1e-15 are noise in both programs.
    """
    assert list(result.columns) == list(expected.columns)
    zero = (expected["SSn"].abs() < ZERO).to_numpy()
    assert zero.any()
    result = result.reset_index(drop=True)
    assert result["Effect"].tolist() == expected["Effect"].tolist()
    assert (result["SSn"].abs()[zero] < ZERO).all()
    np.testing.assert_allclose(result[["DFn", "DFd", "SSn", "SSd"]][zero].to_numpy(dtype=float),
                               expected[["DFn", "DFd", "SSn", "SSd"]][zero].to_numpy(dtype=float), rtol=0, atol=1e-12)
    assert_matches_reference(result[~zero], expected[~zero].reset_index(drop=True), rtol=1e-8)


@pytest.fixture(scope="module")
def mixed():
    return _load_reference("anova_mixed_data")


@pytest.mark.parametrize("case", DIFF_CASES)
def test_diff_of_a_within_covariate_as_in_r(mixed, reference, case):
    result = anova.report_factorial_anova(df=mixed, wid="id", dv="DV", **DIFF_CASES[case])
    _compare_with_zero_rows(result["omnibus"], reference(f"anova_diff_{case}_omnibus"))
    # sjstats rounds to 3 decimals; the rows of the zero effects are 0 in both
    # the rows of the zero effects have sumsq 0.000 in both; their F and p are noise, so only the rest is compared
    effect = reference(f"anova_diff_{case}_effect_size")
    got = result["omnibus_effect_size"]
    zero = (effect["sumsq"].abs() < 1.001e-3).to_numpy()
    assert (got["sumsq"].abs().to_numpy()[zero] < 1.001e-3).all()
    assert_matches_reference(got[~zero].reset_index(drop=True), effect[~zero].reset_index(drop=True),
                             rtol=0, atol=1.001e-3)
    # contrasts of a zero effect (b1 - b2 of 1e-16) are noise in both programs: compare the others
    post_hoc = reference(f"anova_diff_{case}_post_hoc")
    keep = (post_hoc["estimate"].abs() > 1e-8).to_numpy()
    assert (result["post_hoc"]["estimate"].abs().to_numpy()[~keep] < 1e-8).all()
    assert_matches_reference(result["post_hoc"][keep].reset_index(drop=True), post_hoc[keep].reset_index(drop=True))


def test_diff_reverse_changes_only_the_sign_of_the_scores(mixed):
    # R's reverse_diff gives the same omnibus table: the sign of the difference does not matter to the F tests
    forward = anova.report_factorial_anova(df=mixed, wid="id", dv="DV", **DIFF_CASES["wcov_between"])
    backward = anova.report_factorial_anova(df=mixed, wid="id", dv="DV", **DIFF_CASES["wcov_between_reverse"])
    keep = forward["omnibus"]["SSn"] > ZERO
    pd.testing.assert_frame_equal(forward["omnibus"][keep], backward["omnibus"][keep])


def test_covariate_missing_a_level_in_one_cell_as_in_r(reference):
    data = _load_reference("anova_lacking_data")
    result = anova.report_factorial_anova(df=data, wid="id", dv="DV", within=["W"], within_covariates=["WC"])
    assert_matches_reference(result["omnibus"], reference("anova_lacking_omnibus"), rtol=1e-8, atol=1e-10)
    assert_matches_reference(result["omnibus_effect_size"], reference("anova_lacking_effect_size"),
                             rtol=0, atol=1.001e-3)
    assert_matches_reference(result["post_hoc"], reference("anova_lacking_post_hoc"))


ERROR_CASES = {
    "diff_in_within_full": ("mixed", dict(within=["WC"], within_full=["W"], between=["B"], diff="W")),
    "diff_in_within": ("mixed", dict(within=["W"], within_covariates=["WC"], diff="W")),
    "diff_in_between": ("mixed", dict(within=["W"], between=["B"], diff="B")),
    "diff_between_covariate": ("mixed", dict(within=["W"], between_covariates=["BC"], diff="BC")),
    "diff_not_a_column": ("mixed", dict(within=["W"], within_covariates=["WC"], diff="Q")),
    "covariate_not_a_column": ("mixed", dict(within=["W"], within_covariates=["Q"])),
    "within_full_only": ("within", dict(within_full=["W1", "W2"])),
    "covariate_only": ("mixed", dict(within_covariates=["WC"])),
    "type1_balanced_between": ("balanced", dict(between=["A", "B"], type=1)),
    "type1_balanced_between_one": ("balanced", dict(between=["A"], type=1)),
    "covariate_one_level": ("onelevel", dict(within=["W"], within_covariates=["WC"])),
    # car::Anova.lm stops on a residual sum of squares below sqrt(eps): the difference scores are rounding noise
    "diff_covariate_between_only": ("mixed", dict(between=["B"], within_covariates=["WC"], diff="WC")),
}
ERROR_DATA = {"mixed": "anova_mixed_data", "within": "anova_within_data", "balanced": "anova_balanced_data",
              "onelevel": "anova_onelevel_data"}


@pytest.mark.parametrize("case", ERROR_CASES)
def test_errors_as_in_r(reference, case):
    data_name, kwargs = ERROR_CASES[case]
    expected = reference("anova_error_messages").set_index("case")["message"][case]
    with pytest.raises(ValueError) as error:
        anova.report_factorial_anova(df=_load_reference(ERROR_DATA[data_name]), wid="id", dv="DV", **kwargs)
    assert str(error.value) == expected


def test_error_cases_cover_every_row_of_the_reference(reference):
    assert set(reference("anova_error_messages")["case"]) == set(ERROR_CASES)


# designs that stopped in R before rwf's report_factorial_anova() of 22/12 (tests/reference/make_reference.R,
# "FACTORIAL ANOVA WITH diff, within_full AND NUMERIC COVARIATES")
FINISH_CASES = {
    "diff_other_within_full": ("within", dict(within=["W1"], within_full=["W2"], diff="W2")),
    "diff_other_within_full_reverse": ("within", dict(within=["W1"], within_full=["W2"], diff="W2",
                                                      reverse_diff=True)),
    "diff_without_within_full": ("within", dict(within=["W1"], diff="W2")),
    "within_full_beyond_within": ("within", dict(within=["W1"], within_full=["W2"])),
    "within_full_beyond_within_mixed": ("mixed", dict(within=["W"], within_full=["WC"], between=["B"])),
}


@pytest.mark.parametrize("case", FINISH_CASES)
def test_diff_and_within_full_finish_as_in_r(reference, case):
    data_name, kwargs = FINISH_CASES[case]
    result = anova.report_factorial_anova(df=_load_reference(ERROR_DATA[data_name]), wid="id", dv="DV", **kwargs)
    _check(result, reference, case, prefix="anova_finish")


def test_diff_as_a_list_of_one_name():
    # a list of one name is the name, as c("W2") is "W2" in R
    data = _load_reference("anova_within_data")
    as_list = anova.report_factorial_anova(df=data, wid="id", dv="DV", within=["W1"], diff=["W2"])
    as_name = anova.report_factorial_anova(df=data, wid="id", dv="DV", within=["W1"], diff="W2")
    for table in ("omnibus", "omnibus_effect_size", "post_hoc"):
        pd.testing.assert_frame_equal(as_list[table], as_name[table])


# numeric covariates: X between, Z within (participant 3 has one value of Z, participant 5 the same Z in w1 and w2),
# BC a factor covariate, D a two-level within factor
COVARIATE_CASES = {
    "between": dict(within=["W"], between=["B"], between_covariates=["X"]),
    "within": dict(within=["W"], between=["B"], within_covariates=["Z"]),
    "both": dict(within=["W"], between=["B"], within_covariates=["Z"], between_covariates=["X"], type=2),
    "between_only": dict(between=["B"], between_covariates=["X"], white_adjust=False),
    "numeric_and_factor": dict(within=["W"], between=["B"], between_covariates=["X", "BC"]),
    "diff": dict(within=["W"], between=["B"], within_covariates=["Z"], diff="D"),
}


@pytest.mark.parametrize("case", COVARIATE_CASES)
def test_numeric_covariates_as_in_r(reference, case):
    data = _load_reference("anova_covariate_data")
    result = anova.report_factorial_anova(df=data, wid="id", dv="DV", **COVARIATE_CASES[case])
    _check(result, reference, case, prefix="anova_covariate")


def test_numeric_between_covariate_by_hand():
    # y - b (x - mean(x)), with b the slope of lm(y ~ x) over the participants, then the ANOVA of the groups
    data = _load_reference("anova_covariate_data")
    means = data.groupby("id").agg(B=("B", "first"), X=("X", "first"), DV=("DV", "mean")).reset_index()
    slope = np.polyfit(means["X"], means["DV"], 1)[0]
    means["adjusted"] = means["DV"] - slope * (means["X"] - means["X"].mean())
    groups = [g["adjusted"].to_numpy() for _, g in means.groupby("B")]
    expected = stats.f_oneway(*groups).statistic
    result = anova.report_factorial_anova(df=data, wid="id", dv="DV", between=["B"], between_covariates=["X"],
                                          white_adjust=False)
    omnibus = result["omnibus"]
    np.testing.assert_allclose(omnibus.loc[omnibus["Effect"] == "B", "F"].to_numpy(), [expected], rtol=1e-10)
    # the covariate takes no degree of freedom: 24 participants in 2 groups leave 22
    assert omnibus.loc[omnibus["Effect"] == "B", "DFd"].tolist() == [22]


def test_within_full_inside_within_finishes_as_in_r(df_factorial):
    # rwf finishes whenever within_full is a subset of within: nothing is collapsed beyond within
    a = anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", within=["W1", "W2"], within_full=["W1"])
    b = anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", within=["W1", "W2"])
    pd.testing.assert_frame_equal(a["omnibus"], b["omnibus"])


def test_type1_unbalanced_between_finishes_as_in_r(reference):
    data = _load_reference("anova_unbalanced_data")
    result = anova.report_factorial_anova(df=data, wid="id", dv="DV", between=["A", "B"], type=1, white_adjust=False)
    assert_matches_reference(result["omnibus"], reference("anova_type1_unbalanced_omnibus"), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("seed", [1, 123])
def test_bootstrap_intervals_equal_r_with_the_same_seed(reference, seed, load_data):
    # R: set.seed(seed); sample.int(n, replace = TRUE) per resample; pwf.set_seed(seed) draws the same rows
    pwf.set_seed(seed)
    kruskal = anova.compute_kruskal_wallis_test(formula="bp_before ~ agegrp", df=load_data("blood_pressure"),
                                                ci=True, nboot=300)
    assert_matches_reference(kruskal, reference(f"anova_boot_kruskal_seed{seed}"), rtol=1e-10)
    pwf.set_seed(seed)
    friedman = anova.compute_friedman_test("uptake ~ conc | Plant", load_data("co2"), ci=True, nboot=300)
    assert_matches_reference(friedman, reference(f"anova_boot_friedman_seed{seed}"), rtol=1e-10)


def _between_only_with_covariate_diff(n_drop=0):
    # DV does not vary over the within covariate WC, so its difference score is exactly zero (rounding noise in R)
    import pandas as pd
    rows = [{"id": i, "B": "b1" if i % 2 else "b2", "WC": wc, "DV": float(i % 7)} for i in range(1, 25) for wc in ("a", "b")]
    frame = pd.DataFrame(rows)
    return frame[~frame["id"].isin(range(1, 1 + n_drop))] if n_drop else frame


@pytest.mark.parametrize("n_drop, message", [
    (0, "residual sum of squares is 0 (within rounding error)"),  # balanced: car's check comes before match.arg
    (1, "incorrect number of dimensions"),  # unbalanced: aov's strata table fails in R (message as R gives on the verifier data)
])
def test_type1_between_only_covariate_diff_errors_as_in_r(n_drop, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        anova.report_factorial_anova(df=_between_only_with_covariate_diff(n_drop), dv="DV", wid="id", between=["B"],
                                     within_covariates=["WC"], diff="WC", type=1)


def test_type1_within_full_only_balanced_stops_on_match_arg_first():
    with pytest.raises(ValueError, match="should be one of"):
        anova.report_factorial_anova(df=_between_only_with_covariate_diff(), dv="DV", wid="id", between=["B"],
                                     within_full=["WC"], type=1)


def _numeric_within_data():
    # R: d <- expand.grid(time = c(1, 2, 10), id = 1:12); d$grp <- ifelse(d$id <= 6, "a", "b");
    # d$y <- ((d$id * 7 + d$time * 3) %% 11) / 3 + d$time / 5
    d = pd.DataFrame([(t, i) for i in range(1, 13) for t in (1, 2, 10)], columns=["time", "id"])
    d["grp"] = np.where(d["id"] <= 6, "a", "b")
    d["y"] = ((d["id"] * 7 + d["time"] * 3) % 11) / 3 + d["time"] / 5
    return d


def test_numeric_factor_sorted_and_labelled_as_in_r():
    # R: report_factorial_anova(d, dv = "y", wid = "id", within = "time", between = "grp",
    # detailed = FALSE)
    result = anova.report_factorial_anova(df=_numeric_within_data(), dv="y", wid="id",
                                          within=["time"], between=["grp"], detailed=False)
    post_hoc = result["post_hoc"].iloc[[0, 1, 2, 3, 4, 8, 13]]
    assert list(post_hoc["contrast"]) == [
        "time1 - time2", "time1 - time10", "time2 - time10", "a - b", "time1 a - time2 a",
        "time1 a - time10 b", "time10 a - time1 b"]
    np.testing.assert_allclose(post_hoc["estimate"], [0.02222222222, -1.63333333333, -1.65555555556,
                                                      0.05555555556, 0.02222222222, -1.57777777778,
                                                      1.68888888889], rtol=1e-9)
    omnibus = result["omnibus"]
    assert list(omnibus.columns) == ["dv", "Effect", "DFn", "DFd", "F", "p", "W[M]", "p[M]", "GGe",
                                     "p[GG]", "HFe", "p[HF]"]
    assert list(omnibus["Effect"]) == ["time", "grp:time", "grp"]
    np.testing.assert_allclose(omnibus["F"].iloc[[0, 2]], [6.583621337, 0.03784693019], rtol=1e-8)
    assert list(result["object"]["y"]) == ["ANOVA", "Mauchly's Test for Sphericity",
                                           "Sphericity Corrections", "aov", "effect_size"]


def test_negative_numeric_levels_in_parentheses_as_in_r():
    # R: the same data with time recoded to -1, 0, 10
    d = _numeric_within_data()
    d["time"] = d["time"].map({1: -1, 2: 0, 10: 10})
    result = anova.report_factorial_anova(df=d, dv="y", wid="id", within=["time"], between=["grp"])
    contrasts = list(result["post_hoc"]["contrast"].iloc[[0, 4]])
    assert contrasts == ["(time-1) - time0", "(time-1 a) - time0 a"]


def test_not_detailed_between_only_drops_sums_of_squares_and_intercept(df_factorial):
    # R: report_factorial_anova(factorial_data, dv = "DV1", wid = "id", between = c("B1", "B2"),
    # detailed = FALSE)
    result = anova.report_factorial_anova(df=df_factorial, dv="DV1", wid="id", between=["B1", "B2"],
                                          detailed=False)
    omnibus = result["omnibus"]
    assert list(omnibus.columns) == ["dv", "Effect", "DFn", "DFd", "F", "p", "DFn[L]", "DFd[L]",
                                     "SSn[L]", "SSd[L]", "F[L]", "p[L]"]
    np.testing.assert_allclose(omnibus["F"], [75.668193132, 0.093455238, 1.128854732], rtol=1e-8)


def test_numeric_factor_descriptives_in_r_order(tmp_path):
    # R: report_factorial_anova(d, dv = "y", wid = "id", within = "time", between = "grp",
    # file = f): the descriptives sheet lists time 1, 2, 10
    anova.report_factorial_anova(df=_numeric_within_data(), dv="y", wid="id", within=["time"],
                                 between=["grp"], file=str(tmp_path / "fa"))
    descriptives = pd.read_excel(tmp_path / "fa.xlsx", sheet_name="descriptives").iloc[:6]
    assert descriptives["time"].tolist() == [1, 1, 2, 2, 10, 10]
    assert descriptives["grp"].tolist() == ["a", "b", "a", "b", "a", "b"]
    np.testing.assert_allclose(descriptives["y"], [2.03333333333333, 1.97777777777778,
                                                   2.01111111111111, 1.95555555555555,
                                                   3.66666666666667, 3.61111111111111], rtol=1e-12)


def test_categorical_between_factor_keeps_its_order():
    # R: d$grp <- factor(d$grp, levels = c("b", "a")); report_factorial_anova(d, dv = "y",
    # wid = "id", within = "time", between = "grp")$post_hoc[c(4, 5, 9), ]
    d = _numeric_within_data()
    d["grp"] = pd.Categorical(d["grp"], categories=["b", "a"])
    post_hoc = anova.report_factorial_anova(df=d, dv="y", wid="id", within=["time"],
                                            between=["grp"])["post_hoc"].iloc[[3, 4, 8]]
    assert post_hoc["contrast"].tolist() == ["b - a", "time1 b - time2 b", "time1 b - time10 a"]
    np.testing.assert_allclose(post_hoc["estimate"], [-0.0555555555555554, 0.0222222222222227,
                                                      -1.6888888888888887], rtol=1e-9)


##########################################################################################
# ez's warnings, type given as NA, NULL or hexadecimal text, and the call text
# (tests/reference/make_reference.R, "FACTORIAL ANOVA WARNINGS, TYPE VALUES AND CALL TEXT")
##########################################################################################
EZW_CASES = {
    "between_balanced": ("fd", dict(dv="DV1", between=["B1", "B2"])),
    "between_unbalanced": ("fu", dict(dv="DV1", between=["B1", "B2"])),
    "between_unbalanced_two_dv": ("fu", dict(dv=["DV1", "DV2"], between="B1")),
    "within_on_unbalanced": ("fu", dict(dv="DV1", within="W1")),
    "mixed_unbalanced": ("fu", dict(dv="DV1", within="W1", between="B1")),
    "mixed_unbalanced_type2": ("fu", dict(dv="DV1", within="W1", between="B1", type=2)),
    "type1_unbalanced_two_between": ("fu", dict(dv="DV1", between=["B1", "B2"], type=1,
                                                white_adjust=False)),
    "type1_unbalanced_one_between": ("fu", dict(dv="DV1", between="B1", type=1)),
    "type1_unbalanced_mixed": ("fu", dict(dv="DV1", within="W1", between="B1", type=1)),
    "diff_within": ("fd2", dict(dv="DV1", within="W1", diff="W2")),
    "diff_within_reverse": ("fd2", dict(dv="DV1", within="W1", diff="W2", reverse_diff=True)),
    "diff_within_full": ("fd2", dict(dv="DV1", within="W1", within_full="W2", diff="W2")),
    # W2N is 10 for D and 2 for E: R sorts the levels as numbers, so the difference is 10 - 2
    "diff_numeric_levels": ("fd2", dict(dv="DV1", within="W1", diff="W2N")),
    "diff_mixed_unbalanced_two_dv": ("fu2", dict(dv=["DV1", "DV2"], within="W1", between="B1",
                                                 diff="W2")),
    "diff_between_only": ("fd2", dict(dv="DV1", between="B1", diff="W2")),
    "diff_between_only_unbalanced": ("fu2", dict(dv="DV1", between="B1", diff="W2")),
    "diff_in_within_unbalanced": ("fu2", dict(dv="DV1", within=["W1", "W2"], between="B1",
                                              diff="W2")),
    "within_full": ("fd", dict(dv="DV1", within="W1", within_full="W2")),
    "within_full_same": ("fd", dict(dv="DV1", within=["W1", "W2"], within_full=["W1", "W2"])),
    "cov_between_numeric": ("cov", dict(dv="DV", within="W", between="B", between_covariates="X")),
    "cov_both": ("cov", dict(dv="DV", within="W", between="B", within_covariates="Z",
                             between_covariates="X", type=2)),
    "cov_numeric_and_factor": ("cov", dict(dv="DV", within="W", between="B",
                                           between_covariates=["X", "BC"])),
    "cov_factor_within": ("mixed", dict(dv="DV", within="W", within_covariates="WC")),
    "cov_diff": ("cov", dict(dv="DV", within="W", between="B", within_covariates="Z", diff="D")),
    "factors_unbalanced": ("factors_unbalanced", dict(dv="DV1", between="B1")),
    "factors_dropped": ("factors_dropped", dict(dv="DV1", within="W1", between="B1")),
    "nonunique_between": ("nonunique", dict(dv="DV1", between="B1")),
    "nonunique_mixed": ("nonunique", dict(dv=["DV1", "DV2"], within="W1", between="B1")),
    "na_cell": ("na_cell", dict(dv="DV1", within="W1")),
    "missing_within_cell": ("missing_cell", dict(dv="DV1", within="W1")),
    "missing_within_cell_mixed": ("missing_cell", dict(dv="DV1", within="W1", between="B1")),
    "missing_between_cell": ("missing_between", dict(dv="DV1", between=["B1", "B2"])),
    "missing_between_cell_mixed": ("missing_between", dict(dv="DV1", within="W1",
                                                           between=["B1", "B2"])),
    "one_level_within": ("one_level_w", dict(dv="DV1", within="W1")),
    "one_level_between": ("one_level_b", dict(dv="DV1", between="B1")),
    "one_level_between_mixed": ("one_level_b", dict(dv="DV1", within="W1", between="B1")),
}
EZW_DESIGNS = {
    "within": ("fd", dict(dv="DV1", within="W1")),
    "between": ("fd", dict(dv="DV1", between="B1")),
    "between_unbalanced": ("fu", dict(dv="DV1", between="B1")),
    "mixed": ("fd", dict(dv="DV1", within="W1", between="B1")),
    "mixed_unbalanced": ("fu", dict(dv="DV1", within="W1", between="B1")),
}
# R's NaN, NA and NULL are NaN, pandas' NA and None; the texts are R code that rwf pastes into
# its ez call
EZW_TYPES = {"nan_text": "NaN", "na_text": "NA", "nan": np.nan, "na": pd.NA,
             "na_integer_text": "NA_integer_", "null_text": "NULL", "null": None, "hex3": "0x3",
             "hex1": "0x1", "hex2_upper_l": "0X2L", "hexfloat2": "0x1p1", "hex_a": "0xA",
             "hex_fraction": "0x1.8", "imaginary": "1i"}
for _design, (_data, _kwargs) in EZW_DESIGNS.items():
    for _name, _value in EZW_TYPES.items():
        EZW_CASES[f"type_{_name}_{_design}"] = (_data, {**_kwargs, "type": _value})


@pytest.fixture(scope="module")
def ezw_data():
    # as make_reference.R's ezw_data: R's factor columns with unused levels are pandas categoricals
    fd = _load_reference("factorial_data")
    fu = fd[~fd["id"].isin([1, 2, 14])]
    fd2 = fd[fd["W2"] != "F"].copy()
    fd2["W2N"] = np.where(fd2["W2"] == "D", 10, 2)
    factors = fd.copy()
    for column in ("id", "B1", "W1"):
        factors[column] = pd.Categorical(factors[column])
    # participants 2, 5 and 8 of B1 "H" get the ids 1, 4 and 7 of B1 "G"; participant 3 has no DV1
    # in W1 "A"
    nonunique = fd.copy()
    moved = (nonunique["B1"] == "H") & (nonunique["id"] <= 6)
    nonunique.loc[moved, "id"] -= 1
    na_cell = fd.copy()
    na_cell.loc[(na_cell["id"] == 3) & (na_cell["W1"] == "A"), "DV1"] = np.nan
    return {"fd": fd, "fu": fu, "fd2": fd2, "fu2": fu[fu["W2"] != "F"],
            "cov": _load_reference("anova_covariate_data"),
            "mixed": _load_reference("anova_mixed_data"),
            "factors_unbalanced": factors[~factors["id"].isin([1, 2, 14])],
            "factors_dropped": factors[(factors["B1"] != "I") & (factors["W1"] != "C")],
            "nonunique": nonunique, "na_cell": na_cell,
            "missing_cell": fd[~((fd["id"] == 3) & (fd["W1"] == "A"))],
            "missing_between": fd[~((fd["B1"] == "G") & (fd["B2"] == "J"))],
            "one_level_w": fd[fd["W1"] == "A"], "one_level_b": fd[fd["B1"] == "G"]}


def _conditions(data, kwargs):
    """
    The warnings in order, then the error, or the first Effect and F and the first contrast and
    estimate.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = anova.report_factorial_anova(df=data, wid="id", **kwargs)
        except ValueError as error:
            result = error
    rows = [("warning", str(w.message), np.nan) for w in caught]
    if isinstance(result, ValueError):
        return rows + [("error", str(result), np.nan)]
    omnibus, post_hoc = result["omnibus"], result["post_hoc"]
    return rows + [("omnibus", omnibus["Effect"][0], omnibus["F"][0]),
                   ("post_hoc", post_hoc["contrast"][0], post_hoc["estimate"][0])]


@pytest.mark.parametrize("case", EZW_CASES)
def test_ez_warnings_and_types_as_in_r(ezw_data, reference, case):
    expected = reference("report_factorial_anova_conditions")
    expected = expected[expected["case"] == case]
    data_name, kwargs = EZW_CASES[case]
    got = _conditions(ezw_data[data_name], kwargs)
    assert [(kind, text) for kind, text, _ in got] == list(zip(expected["kind"], expected["text"]))
    np.testing.assert_allclose([value for _, _, value in got],
                               expected["value"].to_numpy(dtype=float), rtol=1e-9)


def test_ez_cases_cover_every_case_of_the_reference(reference):
    assert set(reference("report_factorial_anova_conditions")["case"]) == set(EZW_CASES)


def test_call_text_shows_the_arguments_as_given(reference, tmp_path):
    # R's match.call(): the arguments as given, in the order of the signature, defaults that were
    # given included
    import openpyxl
    expected = reference("report_factorial_anova_call_texts").set_index("case")["call"]
    ezw_fd = _load_reference("factorial_data")  # the name R's call text gives the data
    file = str(tmp_path / "ezw_call")
    report = anova.report_factorial_anova

    def call_text():
        text = openpyxl.load_workbook(f"{file}.xlsx")["call"]["B2"].value
        return re.sub(r"file=[^,)]*", "file=FILE", text)

    got = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report(df=ezw_fd, dv="DV1", wid="id", within="W1", file=file)
        got["default"] = call_text()
        report(df=ezw_fd, dv="DV1", wid="id", within="W1", type=3, file=file)
        got["type3"] = call_text()
        report(df=ezw_fd, dv="DV1", wid="id", within="W1", type="3L", file=file)
        got["type3_integer"] = call_text()
        report(df=ezw_fd, dv="DV1", wid="id", within="W1", type="3", file=file)
        got["type3_text"] = call_text()
        report(df=ezw_fd, dv="DV1", wid="id", within="W1", type=2, file=file)
        got["type2"] = call_text()
        report(df=ezw_fd, dv="DV1", wid="id", within="W1", within_full=None, between=None,
               within_covariates=None, between_covariates=None, observed=None, diff=None,
               reverse_diff=False, type=3, white_adjust=True, detailed=True, return_aov=True,
               file=file, post_hoc_test=True)
        got["defaults"] = call_text()
        report(type=3, file=file, wid="id", within="W1", dv="DV1", df=ezw_fd)
        got["order"] = call_text()
        report(ezw_fd, "DV1", "id", "W1", file=file)
        got["positional"] = call_text()
        report(df=ezw_fd, dv="DV1", wid="id", between="B1", observed="B1", file=file)
        got["observed"] = call_text()
        report(df=ezw_fd, dv=["DV1", "DV2"], wid="id", within=["W1", "W2"], type=2, file=file)
        got["vectors"] = call_text()
    assert got == expected.to_dict()


##########################################################################################
# More ez cases: NA in within_full cells, factor levels, empty and integer-literal types and
# deparse()'s escapes in the call text (tests/reference/make_reference.R, "FACTORIAL ANOVA NA IN
# WITHIN_FULL CELLS, EMPTY AND INTEGER-LITERAL TYPES, ESCAPED CALL TEXT")
##########################################################################################
EZV_CASES = {
    # a within_full cell with no value: ez's mean() keeps the NA, and ez stops
    "wfna_within_full": ("wfna", dict(dv="DV1", within="W1", within_full="W2")),
    "wfna_within_full_mixed": ("wfna", dict(dv="DV1", within="W1", within_full="W2",
                                            between="B1")),
    "wfna_no_full": ("wfna", dict(dv="DV1", within="W1")),
    "wfna_both": ("wfna", dict(dv="DV1", within=["W1", "W2"])),
    "catdiff": ("catdiff", dict(dv="DV1", within="W1", diff="W2")),
    "catdiff_reverse": ("catdiff", dict(dv="DV1", within="W1", diff="W2", reverse_diff=True)),
    "catdiff_unused": ("catdiff_unused", dict(dv="DV1", within="W1", between="B2", diff="W2")),
    "three_factors_unused": ("three", dict(dv=["DV1", "DV2"], within="W1",
                                           between=["B1", "B2"])),
    "one_level_used": ("onelevel", dict(dv="DV1", within=["W2", "W1"])),
    "nonunique_two_between": ("nonunique2", dict(dv="DV1", within="W1", between=["B1", "B2"])),
    "nonunique_numeric_between": ("nonunique_num", dict(dv="DV2", within="W2", between="B1")),
    "type1_unbalanced_diff_mixed": ("fu2", dict(dv="DV1", within="W1", between="B1", diff="W2",
                                                type=1)),
    "type1_unbalanced_diff_between": ("fu2", dict(dv="DV1", between=["B1", "B2"], diff="W2",
                                                  type=1, white_adjust=False)),
    "type1_within_two": ("fd", dict(dv="DV1", within=["W1", "W2"], type=1)),
    # a missing W1 counts as a value in R's unique(), so ez refactors W1 (and then stops)
    "na_within": ("na_within", dict(dv="DV1", within="W1")),
    # one participant in every between cell: car stops on the residual df before it reads type
    "residual_df_0": ("one", dict(dv="DV1", between=["B1", "B2"])),
    "residual_df_0_type1": ("one", dict(dv="DV1", between=["B1", "B2"], type=1)),
    "residual_df_0_nan": ("one", dict(dv="DV1", between=["B1", "B2"], type=np.nan)),
    "residual_df_0_null": ("one", dict(dv="DV1", between=["B1", "B2"], type=None)),
    "residual_df_0_type4": ("one", dict(dv="DV1", between=["B1", "B2"], type=4)),
}
EZV_DESIGNS = {
    "between2": ("fd", dict(dv="DV1", between=["B1", "B2"])),
    "between2_unbalanced": ("fu", dict(dv="DV1", between=["B1", "B2"])),
    "within2": ("fd", dict(dv="DV1", within=["W1", "W2"])),
    "mixed2_unbalanced": ("fu", dict(dv="DV1", within="W1", between=["B1", "B2"])),
}
# "" is an empty argument in rwf's ez call (ezANOVA's default, type 2); R's parser warns on "3.0L"
# and "3.5L"
EZV_TYPES = {"empty": "", "space": " ", "na_complex": "NA_complex_", "integer_decimal": "3.0L",
             "integer_fraction": "3.5L", "hex_integer": "0x3L", "minus_hex": "-0x3", "plus": "+3",
             "exponent": ".3e1", "hex_dot": "0x.8p2", "false_text": "F", "zero_i": "0i",
             "lower_null": "null", "nan": np.nan, "null": None}
for _design, (_data, _kwargs) in EZV_DESIGNS.items():
    for _name, _value in EZV_TYPES.items():
        EZV_CASES[f"type_{_name}_{_design}"] = (_data, {**_kwargs, "type": _value})


@pytest.fixture(scope="module")
def ezv_data():
    # as make_reference.R's ezv_data: R's factors with levels in another order or unused are
    # pandas categoricals
    fd = _load_reference("factorial_data")
    fu = fd[~fd["id"].isin([1, 2, 14])]
    wfna = fd.copy()
    wfna.loc[(wfna["id"] == 3) & (wfna["W1"] == "A") & (wfna["W2"] == "D"), "DV1"] = np.nan
    catdiff = fd[fd["W2"] != "F"].copy()
    catdiff["W2"] = pd.Categorical(catdiff["W2"], categories=["E", "D"])
    catdiff_unused = fd.copy()
    catdiff_unused["W2"] = pd.Categorical(catdiff_unused["W2"], categories=["F", "E", "D"])
    three = fd.copy()
    three["id"] = pd.Categorical(three["id"], categories=sorted(three["id"].unique()) + [999])
    three["W1"] = pd.Categorical(three["W1"], categories=["A", "B", "C", "Z"])
    three["B1"] = pd.Categorical(three["B1"], categories=["G", "H", "I", "Q"])
    onelevel = fd[fd["W1"] == "A"].copy()
    onelevel["W1"] = pd.Categorical(onelevel["W1"], categories=["A", "B"])
    # ids 1 to 4 in every B1 x B2 cell; ids 1 to 12 in every B1 cell, B1 as the numbers 1, 2, 10
    nonunique2 = fd.copy()
    nonunique2["id"] = nonunique2.groupby(["B1", "B2"])["id"].transform(
        lambda x: pd.factorize(x)[0] + 1)
    nonunique_num = fd.copy()
    nonunique_num["id"] = nonunique_num.groupby("B1")["id"].transform(
        lambda x: pd.factorize(x)[0] + 1)
    nonunique_num["B1"] = nonunique_num["B1"].map({"G": 1, "H": 2, "I": 10})
    na_within = fd.copy()
    na_within["W1"] = na_within["W1"].astype(object)
    na_within.loc[(na_within["id"] == 5) & (na_within["W1"] == "A"), "W1"] = np.nan
    return {"fd": fd, "fu": fu, "fu2": fu[fu["W2"] != "F"], "wfna": wfna, "catdiff": catdiff,
            "catdiff_unused": catdiff_unused[catdiff_unused["W2"] != "F"], "three": three,
            "onelevel": onelevel, "nonunique2": nonunique2, "nonunique_num": nonunique_num,
            "na_within": na_within, "one": fd[fd["id"].isin([1, 5, 9, 13, 17, 21, 25, 29, 33])]}


def _conditions_more(data, kwargs):
    """
    The warnings in order, then the error, or the first and last Effect and F and the first
    contrast and estimate.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = anova.report_factorial_anova(df=data, wid="id", **kwargs)
        except ValueError as error:
            result = error
    rows = [("warning", str(w.message), np.nan) for w in caught]
    if isinstance(result, ValueError):
        return rows + [("error", str(result), np.nan)]
    omnibus, post_hoc = result["omnibus"], result["post_hoc"]
    return rows + [("omnibus", omnibus["Effect"].iloc[0], omnibus["F"].iloc[0]),
                   ("omnibus_last", omnibus["Effect"].iloc[-1], omnibus["F"].iloc[-1]),
                   ("post_hoc", post_hoc["contrast"].iloc[0], post_hoc["estimate"].iloc[0])]


@pytest.mark.parametrize("case", EZV_CASES)
def test_more_ez_cases_as_in_r(ezv_data, reference, case):
    expected = reference("report_factorial_anova_conditions_more")
    expected = expected[expected["case"] == case]
    data_name, kwargs = EZV_CASES[case]
    got = _conditions_more(ezv_data[data_name], kwargs)
    assert [(kind, text) for kind, text, _ in got] == list(zip(expected["kind"], expected["text"]))
    np.testing.assert_allclose([value for _, _, value in got],
                               expected["value"].to_numpy(dtype=float), rtol=1e-9)


def test_more_ez_cases_cover_every_case_of_the_reference(reference):
    assert set(reference("report_factorial_anova_conditions_more")["case"]) == set(EZV_CASES)


def test_call_text_escapes_texts_and_shows_more_arguments_as_in_r(reference, tmp_path):
    # R's deparse(match.call()): a backslash in a text is written twice, a single quote stays
    import openpyxl
    expected = reference("report_factorial_anova_call_texts_more").set_index("case")["call"]
    # the names R's call texts give the data
    ezv_fd = _load_reference("factorial_data")
    ezv_fu = ezv_fd[~ezv_fd["id"].isin([1, 2, 14])]
    ezv_catdiff = ezv_fd[ezv_fd["W2"] != "F"].copy()
    ezv_catdiff["W2"] = pd.Categorical(ezv_catdiff["W2"], categories=["E", "D"])
    file = str(tmp_path / "ezv_call")
    report = anova.report_factorial_anova

    def call_text(path=file):
        text = openpyxl.load_workbook(f"{path}.xlsx")["call"]["B2"].value
        return re.sub(r"file=[^,)]*", "file=FILE", text) if path == file else text

    got = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report(df=ezv_fd, dv="DV1", wid="id", within="W1", type=True, file=file)
        got["type_true"] = call_text()
        report(df=ezv_fd, dv="DV1", wid="id", between="B1", observed="B1", white_adjust=False,
               detailed=False, return_aov=True, file=file, post_hoc_test=False)
        got["flags"] = call_text()
        report(df=ezv_catdiff, dv="DV1", wid="id", within="W1", diff="W2", reverse_diff=True,
               file=file)
        got["diff_reverse"] = call_text()
        report(df=ezv_fd, dv="DV1", wid="id", within="W1", within_covariates=[], file=file)
        got["empty_vector"] = call_text()
        report(df=ezv_fd, dv="DV1", wid="id", within="W1", within_full="W2", file=file)
        got["within_full"] = call_text()
        report(df=ezv_fd, dv="DV1", wid="id", between="B1", type="0x2", file=file)
        got["type_hex"] = call_text()
        report(df=ezv_fu, dv="DV1", wid="id", between=["B1", "B2"], type="", file=file)
        got["type_empty"] = call_text()
        # "ezv\O'Brien": a file in the folder ezv on Windows, a file with a backslash elsewhere
        (tmp_path / "ezv").mkdir()
        path = f"{tmp_path}/ezv\\O'Brien"
        report(df=ezv_fd, dv="DV1", wid="id", within="W1", file=path)
        got["escaped_path"] = call_text(path).replace(str(tmp_path).replace("\\", "\\\\"), "TMP")
    assert got == expected.to_dict()


def test_type_texts_read_as_r_parses_them():
    # an empty argument is ezANOVA's default, 2; R's parser names the constant without its sign
    assert anova._ez_type("")[0] == 2 and anova._ez_type("\t")[0] == 2
    assert np.isnan(anova._ez_type("NA_complex_")[0])
    assert anova._r_literal_warning("-3.0L") == ("integer literal 3.0L contains unnecessary "
                                                 "decimal point")
    assert anova._r_literal_warning("3000000000L") == ("non-integer value 3000000000L qualified "
                                                       "with L; using numeric value")
    assert anova._r_literal_warning("0x3L") is None and anova._r_literal_warning("3L") is None


# factorial_missing_between of make_reference.R: plyr keeps a missing between value as a group of
# its own, so one row of B1 NA gives participant 1 a second label and a missing cell, and a
# participant whose B1 is all NA counts in ez's balance check; the mixed design then stops in aov(),
# while the lm of a between-only design leaves the participant out
@pytest.mark.parametrize("case", ["mixed_all", "mixed_one_row", "between_all", "between_extra"])
def test_missing_between_value_as_ez(case):
    expected = _load_reference("factorial_missing_between")
    expected = expected[expected["case"] == case]
    data = _load_reference("factorial_data")
    if case == "mixed_all":
        data.loc[data["id"] == 1, "B1"] = np.nan
    elif case == "mixed_one_row":
        data.loc[0, "B1"] = np.nan
    else:
        data = data[(data["W1"] == "A") & (data["W2"] == "D")]
        if case == "between_all":
            data.loc[data["id"] == 1, "B1"] = np.nan
        else:
            data = pd.concat([data, data.iloc[[0]].assign(id=99, B1=np.nan)])
    mixed = case.startswith("mixed")
    design = dict(within="W1", between="B1") if mixed else dict(between=["B1", "B2"])
    _assert_as_ez(expected, data, design)


def _assert_as_ez(expected, data, design):
    """
    R's warnings in order, then its error or omnibus table, for report_factorial_anova() on data.
    """
    errors = expected.loc[expected["kind"] == "error", "text"].tolist()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if errors:
            with pytest.raises(ValueError) as failure:
                anova.report_factorial_anova(df=data, dv="DV1", wid="id", **design)
            assert str(failure.value) == errors[0]
        else:
            result = anova.report_factorial_anova(df=data, dv="DV1", wid="id", **design)
    warned = expected.loc[expected["kind"] == "warning", "text"].tolist()
    assert [str(w.message) for w in caught] == warned
    if not errors:
        omnibus = expected[expected["kind"] == "omnibus"]
        got = result["omnibus"]
        assert got["Effect"].tolist() == omnibus["text"].tolist()
        np.testing.assert_allclose(got[["DFn", "DFd"]].to_numpy(float),
                                   omnibus[["DFn", "DFd"]].to_numpy(float))
        np.testing.assert_allclose(got["F"], omnibus["F"], rtol=1e-10)
        rtol, atol = FACTORIAL_P_TOL
        np.testing.assert_allclose(got["p"], omnibus["p"], rtol=rtol, atol=atol)


# factorial_missing_covariates of make_reference.R: rwf averages the numeric columns per participant
# and cell (na.rm = TRUE), and plyr keeps a missing factor value as a group of its own. ez's
# lm(dv ~ covariate) then leaves out a point with a missing value, and ez stops on its fitted values
# (a numeric covariate is centered first, so one missing value leaves no point); a within-subjects
# covariate is fit a participant at a time, in R's order of the ids (5 before 10). diff keeps a
# missing between value as a group too
# (the column made missing, where, and the design with between="B1")
MISSING_COVARIATE_CASES = {
    "diff_mixed": ("B1", "id 1", dict(within="W1", within_full="W2", diff="W2")),
    "diff_between": ("B1", "id 1", dict(within_full=["W1", "W2"], diff="W2")),
    "between_factor_all": ("B2", "id 1", dict(within="W1", between_covariates="B2")),
    "between_factor_row": ("B2", "row 1", dict(within="W1", between_covariates="B2")),
    "between_numeric_all": ("BC", "id 1", dict(within="W1", between_covariates="BC")),
    "between_numeric_row": ("BC", "row 1", dict(within="W1", between_covariates="BC")),
    "between_dv_row": ("DV1", "row 1", dict(within="W1", between_covariates="B2")),
    "within_factor_row": ("W2", "row 1", dict(within="W1", within_covariates="W2")),
    "within_numeric_row": ("WC", "row 1", dict(within="W1", within_covariates="WC")),
    "within_numeric_cell": ("WC", "id 1 at A", dict(within="W1", within_covariates="WC")),
    "within_dv_row": ("DV1", "row 1", dict(within="W1", within_covariates="W2")),
    "within_order": ("W2", "row 40", dict(within="W1", within_covariates="W2")),
}


@pytest.mark.parametrize("case", list(MISSING_COVARIATE_CASES))
def test_missing_covariate_value_as_ez(case):
    expected = _load_reference("factorial_missing_covariates")
    expected = expected[expected["case"] == case]
    column, where, design = MISSING_COVARIATE_CASES[case]
    data = _load_reference("factorial_data")
    data["BC"] = data["id"] % 5 + data["id"] / 10
    data["WC"] = np.arange(1, len(data) + 1) % 7 + 0.5
    rows = {"id 1": data["id"] == 1, "row 1": data.index == 0, "row 40": data.index == 39,
            "id 1 at A": (data["id"] == 1) & (data["W1"] == "A")}[where]
    data.loc[rows, column] = np.nan
    if case == "within_order":
        data.loc[(data["id"] == 10) & (data["W2"] == "D"), "DV1"] = np.nan
    if case.startswith("diff"):
        data = data[data["W2"] != "F"]
    assert set(expected["case"]) == {case}
    _assert_as_ez(expected, data, dict(between="B1", **design))


def test_missing_covariate_cases_cover_the_reference():
    assert list(dict.fromkeys(_load_reference("factorial_missing_covariates")["case"])) \
        == list(MISSING_COVARIATE_CASES)


# factorial_covariate_levels of make_reference.R: ez gives a factor covariate Helmert contrasts and
# does not refactor it, so lm() drops a category that is not in the data, with a warning in each fit.
# Ids that repeat across the groups of B1 are relabeled ("1 g", "1 H"), and ez fits a within-subjects
# covariate in R's order of the new labels (g < H < i): "1 g", with a missing covariate value, before
# "1 H", with missing values of the dependent variable
COVARIATE_LEVEL_CASES = {
    "unused_between": dict(between_covariates="B2"),
    "unused_within": dict(within_covariates="W2"),
    "relabel": dict(within_covariates="W2"),
    "relabel_order": dict(within_covariates="W2"),
}


@pytest.mark.parametrize("case", list(COVARIATE_LEVEL_CASES))
def test_covariate_levels_as_ez(case):
    expected = _load_reference("factorial_covariate_levels")
    expected = expected[expected["case"] == case]
    original = _load_reference("factorial_data")
    data = original.copy()
    if case == "unused_between":
        data["B2"] = pd.Categorical(data["B2"], categories=["J", "K", "L", "M"])
    if case == "unused_within":
        data["W2"] = pd.Categorical(data["W2"], categories=["D", "E", "F", "M"])
    if case.startswith("relabel"):
        data["id"] = (data["id"] - 1) // 3 + 1
        data["B1"] = data["B1"].map({"G": "g", "H": "H", "I": "i"})
    if case == "relabel_order":
        data.loc[0, "W2"] = np.nan
        data.loc[(original["id"] == 2) & (original["W2"] == "D"), "DV1"] = np.nan
    assert set(expected["case"]) == {case}
    _assert_as_ez(expected, data, dict(within="W1", between="B1", **COVARIATE_LEVEL_CASES[case]))


def test_covariate_level_cases_cover_the_reference():
    assert list(dict.fromkeys(_load_reference("factorial_covariate_levels")["case"])) \
        == list(COVARIATE_LEVEL_CASES)
