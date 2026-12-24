import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import re
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from conftest import _load_reference, assert_matches_reference  # noqa: E402
import pwf  # noqa: E402
from pwf import glm_one_way_anova as anova  # noqa: E402
from test_glm_one_way_anova import FACTORIAL_P_TOL  # noqa: E402  (one tolerance, explained there)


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
