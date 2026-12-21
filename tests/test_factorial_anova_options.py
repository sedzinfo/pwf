import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402

from conftest import _load_reference, assert_matches_reference  # noqa: E402
from pwf import glm_one_way_anova as anova  # noqa: E402

# rows 1-3 of ids dropped as in tests/reference/make_reference.R ("FACTORIAL ANOVA OPTIONS")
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
}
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


def _check(result, reference, case):
    prefix = f"report_factorial_anova_options_{case}"
    assert_matches_reference(result["omnibus"], reference(f"{prefix}_omnibus"), rtol=1e-8, atol=1e-10)
    # sjstats rounds to 3 decimals, so allow one unit in the last place
    assert_matches_reference(result["omnibus_effect_size"], reference(f"{prefix}_effect_size"),
                             rtol=0, atol=1.001e-3)
    assert_matches_reference(result["post_hoc"], reference(f"{prefix}_post_hoc"),
                             column_tol={"p.value": (1e-6, 1e-9)})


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
    # car::Anova has no type 1: ez stops with match.arg(type)
    with pytest.raises(ValueError, match="type"):
        anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", between=["B1", "B2"], type=1)


def test_diff_fails_as_in_r(df_factorial):
    # rwf's emmeans loop asks for the diff factor, which ez's aov no longer has: R stops
    d2 = df_factorial[df_factorial["W2"] != "F"]
    with pytest.raises(ValueError, match="reference grid"):
        anova.report_factorial_anova(df=d2, wid="id", dv="DV1", within=["W1"], within_full=["W2"], between=["B1"],
                                     diff="W2")


def test_unknown_type_rejected(df_factorial):
    with pytest.raises(ValueError):
        anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", between=["B1"], type=4)
