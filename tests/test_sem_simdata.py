"""
simulate_data against lavaan::simulateData: the population moments, the data drawn under set.seed(2026), and the
rest of the arguments. References: tests/reference/sem_simdata_*.csv (section "SEM MULTI-GROUP, HIGHER-ORDER
FACTORS AND SIMULATED DATA" of make_reference.R) and sem_simdata_extra_* (section "SIMULATE DATA DEFAULTS",
run with the reference BLAS/LAPACK: the df branch of simulate_cfa_fit draws with MASS::mvrnorm, whose numbers depend on
the eigenvector signs of the LAPACK in use), and sem_simdata_options_* (sections "SIMULATE DATA
OPTIONS": empirical, skewness and kurtosis, ov.var, standardized and thresholds, and "SIMULATE DATA
ORDERED MEANS, STANDARDIZED VARIANCES AND OV.VAR COVARIANCES"), and sem_simdata_groups_* (section
"SIMULATE DATA WITH GROUP-SPECIFIC VALUES").
"""
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import pwf
from pwf import _sem

# Same models as sem_simdata_cases in tests/reference/make_reference.R
CASES = {
    "regression": "y ~ 0.5*x1 + 0.3*x2",
    "regression_cov": "y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2; y ~~ 0.8*y",
    "mediation": "m ~ 0.4*x; y ~ 0.3*m + 0.2*x",
    "latent_observed": "F =~ 1*a1 + 0.8*a2 + 0.6*a3; G =~ 1*b1 + 0.7*b2 + 0.9*b3; G ~ 0.5*F + 0.3*x; y ~ 0.4*G + 0.2*x",
    "intercepts": "y ~ 0.5*x + 0.2*1; x ~ 0.1*1",
    "cfa_type": "y ~ 0.5*x1 + 0.3*x2",
    "cfa_latent": "F =~ 1*a1 + 0.8*a2 + 0.6*a3; F ~ 0.5*x",
}
MODEL_TYPE = {"cfa_type": "cfa", "cfa_latent": "cfa"}
ORTHOGONAL = {"cfa_type", "cfa_latent"}


def _quiet(model, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _sem.simulate_data(model, **kwargs)


@pytest.mark.parametrize("case", CASES)
def test_population_moments_match_lavaan(reference, case):
    observed, sigma, mu = _sem._simulate_population(CASES[case])
    expected = reference(f"sem_simdata_{case}_population", keep_default_na=False)
    index = {v: i for i, v in enumerate(observed)}
    cov = expected[expected["stat"] == "cov"]
    got = [sigma[index[r], index[c]] for r, c in zip(cov["row"], cov["col"])]
    np.testing.assert_allclose(got, cov["value"], rtol=0, atol=1e-12)
    means = expected[expected["stat"] == "mean"]
    np.testing.assert_allclose([mu[index[r]] for r in means["row"]], means["value"], rtol=0, atol=1e-12)
    if means.empty:
        assert not mu.any()


@pytest.mark.parametrize("case", CASES)
def test_data_match_lavaan_under_seed(reference, case):
    expected = reference(f"sem_simdata_{case}_data")
    result = _quiet(CASES[case], sample_nobs=200, seed=2026, model_type=MODEL_TYPE.get(case, "sem"),
                    orthogonal=case in ORTHOGONAL)
    assert list(result.columns) == list(expected.columns)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-10)


@pytest.mark.parametrize("case", CASES)
def test_large_sample_has_the_population_covariance(case):
    observed, sigma, mu = _sem._simulate_population(CASES[case])
    data = _quiet(CASES[case], sample_nobs=200000, seed=7)
    np.testing.assert_allclose(data.cov().to_numpy(), sigma, rtol=0, atol=0.03)
    np.testing.assert_allclose(data.mean().to_numpy(), mu, rtol=0, atol=0.01)


def test_session_generator_gives_set_seed_draws_and_seed_argument_seeds_it():
    pwf.set_seed(2026)
    first = _quiet(CASES["mediation"], sample_nobs=50)
    second = _quiet(CASES["mediation"], sample_nobs=50, seed=2026)
    pd.testing.assert_frame_equal(first, second)
    # the seed argument leaves the session generator where R's set.seed + simulateData leave it
    after_seed = pwf.get_rng().runif(1)
    pwf.set_seed(2026)
    _quiet(CASES["mediation"], sample_nobs=50)
    np.testing.assert_array_equal(pwf.get_rng().runif(1), after_seed)


def test_unspecified_parameters_take_lavaans_defaults(reference):
    # loadings 1 and variances 1: x_j = F + e_j, so the variance is 2 and the covariances 1
    observed, sigma, mu = _sem._simulate_population("F =~ x1 + x2 + x3")
    assert observed == ["x1", "x2", "x3"]
    np.testing.assert_allclose(sigma, np.ones((3, 3)) + np.eye(3), atol=1e-14)
    assert not mu.any()
    with pytest.warns(UserWarning, match="regression coefficients are unspecified"):
        observed, sigma, mu = _sem._simulate_population("y ~ x1 + x2")
    np.testing.assert_allclose(sigma, np.eye(3), atol=1e-14)


def test_defaults_and_arguments_match_lavaan(reference):
    expected = reference("sem_simdata_extra_defaults_data")
    result = _quiet("F =~ x1 + x2 + x3; G =~ y1 + y2 + y3; G ~ F", sample_nobs=100, seed=11)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-10)
    groups = reference("sem_simdata_extra_groups_data")
    result = _quiet("F =~ 1*x1 + 0.7*x2 + 0.5*x3", sample_nobs=[30, 20], seed=5)
    assert list(result.columns) == list(groups.columns)
    np.testing.assert_allclose(result.to_numpy(), groups.to_numpy(), rtol=0, atol=1e-10)
    cov = reference("sem_simdata_extra_cov_data")
    result = _quiet("F =~ 1*x1 + 0.7*x2 + 0.5*x3", sample_nobs=40, seed=5, return_type="cov")
    assert isinstance(result, np.ndarray)  # R's cov() of a matrix without column names
    np.testing.assert_allclose(result, cov.to_numpy(), rtol=0, atol=1e-10)


def test_matrix_of_several_groups_is_a_list_as_lavaans(reference):
    """lavaan's return.type = "matrix" gives one matrix per group (a list), not the stacked rows,
    and its matrices have no column names (numpy arrays), also with one group."""
    groups = reference("sem_simdata_extra_groups_data")
    result = _quiet("F =~ 1*x1 + 0.7*x2 + 0.5*x3", sample_nobs=[30, 20], seed=5,
                    return_type="matrix")
    assert isinstance(result, list) and len(result) == 2
    for g, part in enumerate(result, start=1):
        expected = groups[groups["group"] == g].drop(columns="group")
        assert isinstance(part, np.ndarray)
        np.testing.assert_allclose(part, expected.to_numpy(), rtol=0, atol=1e-10)
    single = _quiet("F =~ 1*x1 + 0.7*x2 + 0.5*x3", sample_nobs=30, seed=5, return_type="matrix")
    assert isinstance(single, np.ndarray) and single.shape == (30, 3)


def test_arguments_are_checked():
    with pytest.raises(ValueError):
        _sem.simulate_data("y ~ 0.5*x", return_type="list", seed=1)
    with pytest.raises(ValueError):
        _sem.simulate_data("y ~ 0.5*x", model_type="other", seed=1)


##########################################################################################
# simulate_cfa_fit AGAINST rwf UNDER A SEED
##########################################################################################
CFA_FIT_MODEL_SIM = "F =~ 1*X1 + 0.8*X2 + 0.6*X3 + 0.9*X4"
CFA_FIT_MODEL = "F =~ X1 + X2 + X3 + X4"


@pytest.mark.filterwarnings("ignore:More than 20 figures have been opened")
@pytest.mark.parametrize("branch", ["sim", "df"])
def test_simulate_cfa_fit_matches_rwf_under_a_seed(reference, branch):
    from pwf import glm_sem
    if branch == "sim":
        arguments = {"model_sim": CFA_FIT_MODEL_SIM}
    else:
        arguments = {"df": reference("sem_simdata_extra_cfafit_df_input")}
    pwf.set_seed(2026)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table, plots = glm_sem.simulate_cfa_fit(model=CFA_FIT_MODEL, minnobs=100, maxnobs=300, stepping=100,
                                                **arguments)
    expected = reference(f"sem_simdata_extra_cfafit_{branch}")
    assert list(table.columns) == list(expected.columns)
    for column in expected.columns:
        # a fit measure that is NaN in R is NaN here; the others agree to the optimizers' tolerance
        np.testing.assert_allclose(table[column].to_numpy(dtype=float), expected[column].to_numpy(dtype=float),
                                   rtol=1e-6, atol=1e-6, err_msg=column)
    # the plots: the same names, and the points of each are the table's columns as remove_nc keeps them
    names = reference(f"sem_simdata_extra_cfafit_{branch}_plot_names")["plot"].tolist()
    # baseline.pvalue is 1 - pchisq() = 0 in every row, as lavaan's, so remove_nc drops it in both
    assert list(plots) == names
    plot_data = reference(f"sem_simdata_extra_cfafit_{branch}_plot_data")
    for column in plot_data.columns[1:]:
        offsets = plots[f"observations_{column}"].ax_joint.collections[0].get_offsets()
        np.testing.assert_allclose(offsets[:, 0], plot_data["observations"], atol=1e-12)
        np.testing.assert_allclose(offsets[:, 1], plot_data[column], rtol=1e-6, atol=1e-6, err_msg=column)
    # the session generator is where R leaves it
    after = reference(f"sem_simdata_extra_cfafit_{branch}_after")["next_runif"][0]
    np.testing.assert_allclose(pwf.get_rng().runif(1)[0], after, rtol=0, atol=1e-15)


EDGE = {
    "edge_variance": "F =~ 1*x1 + 0.8*x2 + 0.6*x3; F ~~ 2*F",
    "edge_higher": "F1 =~ a1 + a2 + a3; F2 =~ b1 + b2 + b3; G =~ 0.7*F1 + 0.6*F2",
    "edge_orthogonal": "F =~ x1 + x2 + x3; G =~ y1 + y2 + y3; F ~~ 0.4*G",
    "edge_intercepts": "F =~ x1 + x2 + x3; x1 ~ 0.5*1; F ~ 0.2*1",
    "edge_indicator_cov": "F =~ x1 + x2 + x3; x1 ~~ 0.3*x2",
    "edge_latent_predictor": "F =~ x1 + x2 + x3; y ~ 0.5*F",
    # indicators in regressions and in covariances with other kinds of variables (dummies in LISREL)
    "edge_indicator_on_x": "F =~ x1 + x2 + x3; x1 ~ 0.3*z",
    "edge_indicator_cov_other": "F =~ x1 + x2 + x3; z ~~ 0.3*x1",
    "edge_indicator_on_indicator": "F =~ 1*x1 + 0.5*x2 + 0.5*x3; x2 ~ 0.4*x3",
    "edge_indicator_mixed": ("F =~ x1 + x2 + x3 + x4; G =~ x5 + x6; x1 ~ 0.2*w; G ~ 0.3*w; "
                             "x4 ~~ 0.25*x5"),
    "edge_indicator_intercept": "F =~ x1 + x2 + x3; x2 ~ 1.5*1; x2 ~ 0.3*z; z ~ 0.7*1",
}


@pytest.mark.parametrize("case", EDGE)
def test_edge_models_match_lavaan(reference, case):
    expected = reference(f"sem_simdata_extra_{case}_data")
    result = _quiet(EDGE[case], sample_nobs=60, seed=9, model_type="cfa", orthogonal=case == "edge_orthogonal")
    assert list(result.columns) == list(expected.columns)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-10)


##########################################################################################
# simulateData OPTIONS: empirical, skewness and kurtosis, ov.var, thresholds
##########################################################################################
# Same cases as sim_options_cases in tests/reference/make_reference.R (section "SIMULATE DATA
# OPTIONS")
OPTIONS_A = "F =~ 1*x1 + 0.8*x2 + 0.6*x3"
OPTIONS_B = "y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2; y ~~ 0.8*y"
OPTIONS_C = "F =~ 1*a1 + 0.7*a2 + 0.5*a3; G =~ 1*b1 + 0.6*b2; G ~ 0.4*F; a1 ~ 0.3*1; b2 ~ -0.2*1"
OPTIONS_D = "F =~ 1*x1 + 0.8*x2 + 0.6*x3; x1 ~~ 0.3*x2; F ~~ 1.5*F"
OPTIONS_T = ("F =~ 1*x1 + 0.8*x2 + 0.6*x3 + 0.7*x4; x1 | -0.5*t1 + 0.5*t2; x2 | t1; "
             "x3 | 1*t2 + -1*t1")
OPTIONS = {
    "empirical_a": (OPTIONS_A, {"sample_nobs": 50, "seed": 1, "empirical": True}),
    "empirical_b": (OPTIONS_B, {"sample_nobs": 200, "seed": 2026, "empirical": True}),
    "empirical_c": (OPTIONS_C, {"sample_nobs": 100, "seed": 7, "empirical": True}),
    "empirical_groups": (OPTIONS_A, {"sample_nobs": [30, 20], "seed": 5, "empirical": True}),
    "skew_kurt_a": (OPTIONS_A, {"sample_nobs": 50, "seed": 1, "skewness": 1, "kurtosis": 2}),
    "skew_kurt_c": (OPTIONS_C, {"sample_nobs": 100, "seed": 7, "skewness": [0, 1, 2, -1, 0.5],
                                "kurtosis": [1, 3, 8, 2, 0]}),
    "skew_only_b": (OPTIONS_B, {"sample_nobs": 80, "seed": 3, "skewness": 1.5}),
    "kurt_only_b": (OPTIONS_B, {"sample_nobs": 80, "seed": 3, "kurtosis": 4}),
    "skew_kurt_groups": (OPTIONS_D, {"sample_nobs": [40, 30], "seed": 8, "skewness": 0.5,
                                     "kurtosis": 1}),
    "ov_var_a": (OPTIONS_A, {"sample_nobs": 50, "seed": 1, "ov_var": [4, 9, 0.25]}),
    "ov_var_b": (OPTIONS_B, {"sample_nobs": 60, "seed": 2, "ov_var": [2, 3, 0.5]}),
    "ov_var_c": (OPTIONS_C, {"sample_nobs": 40, "seed": 7, "ov_var": [1, 2, 3, 4, 5]}),
    "ov_var_d": (OPTIONS_D, {"sample_nobs": 40, "seed": 6, "ov_var": [2, 3, 4]}),
    "thresholds": (OPTIONS_T, {"sample_nobs": 60, "seed": 4}),
    "thresholds_uncentered": (OPTIONS_T, {"sample_nobs": 60, "seed": 4, "ordered_center": False}),
    "thresholds_empirical": (OPTIONS_T, {"sample_nobs": 80, "seed": 12, "empirical": True}),
    "thresholds_skew_kurt": (OPTIONS_T, {"sample_nobs": 80, "seed": 13, "skewness": 1,
                                         "kurtosis": 3}),
    # sim_options_more
    "standardized_chain": ("y1 ~ 0.5*x; y2 ~ 0.4*y1",
                           {"sample_nobs": 50, "seed": 21, "standardized": True}),
    "standardized_latent": ("F =~ x1 + x2; G =~ y1 + 0.5*y2; G ~ 0.6*F; z ~ 0.3*G + 0.2*F",
                            {"sample_nobs": 50, "seed": 22, "standardized": True}),
    "standardized_user_variance": ("F =~ x1 + x2 + x3; x1 ~~ 0.2*x1",
                                   {"sample_nobs": 50, "seed": 23, "standardized": True}),
    "standardized_covariance": ("y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2",
                                {"sample_nobs": 50, "seed": 24, "standardized": True}),
    "standardized_large": ("F =~ 1.2*x1 + 0.8*x2 + x3; y ~ 1.1*F",
                           {"sample_nobs": 50, "seed": 25, "standardized": True}),
    "standardized_predictor_variance": ("y ~ 0.5*x + 0.3*w; x ~~ 2*x; w ~~ 0.5*x",
                                        {"sample_nobs": 50, "seed": 28, "standardized": True}),
    "standardized_latent_variance": ("F =~ x1 + x2; F ~~ 1.5*F",
                                     {"sample_nobs": 50, "seed": 29, "standardized": True}),
    "standardized_outcome_variance": ("F =~ x1 + x2; G =~ y1 + y2; G ~ 0.5*F; G ~~ 0.5*G",
                                      {"sample_nobs": 50, "seed": 30, "standardized": True}),
    "standardized_higher": ("F1 =~ a1 + a2; F2 =~ b1 + b2; H =~ 0.8*F1 + 0.6*F2; a1 ~ 0.5*1",
                            {"sample_nobs": 50, "seed": 31, "standardized": True}),
    "standardized_ov_var_sem": ("F =~ x1 + 0.5*x2 + 0.6*x3; G =~ y1 + y2; G ~ 0.4*F; "
                                "y3 ~ 0.3*G + 0.2*z",
                                {"sample_nobs": 50, "seed": 32, "standardized": True,
                                 "ov_var": [2, 3, 4, 5, 6, 7, 8]}),
    "standardized_ov_var_covariance": ("y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2",
                                       {"sample_nobs": 50, "seed": 33, "standardized": True,
                                        "ov_var": [2, 3, 0.5]}),
    "standardized_ov_var_indicators": ("F =~ x1 + x2 + 0.5*x3; x1 ~~ 0.3*x2; x2 ~ 0.2*1",
                                       {"sample_nobs": 50, "seed": 34, "standardized": True,
                                        "ov_var": [4, 2, 1]}),
    "standardized_thresholds": ("F =~ x1 + x2 + 0.5*x3; x1 | 0*t1 + 0.5*t2; y ~ 0.4*F; "
                                "x2 | 1.5*t1",
                                {"sample_nobs": 60, "seed": 35, "standardized": True}),
    "standardized_large_thresholds": ("F =~ 1.3*x1 + x2; x1 | 0*t1; y ~ 0.4*x1",
                                      {"sample_nobs": 60, "seed": 36, "standardized": True}),
    "ordered_outcome": ("y ~ 0.5*x; y | 0.2*t1", {"sample_nobs": 60, "seed": 26}),
    "ordered_regressed_indicator": ("F =~ x1 + x2 + x3; x1 ~ 0.4*z; x1 | 0*t1 + 0.8*t2",
                                    {"sample_nobs": 60, "seed": 27}),
    "ordered_ov_var": ("F =~ 1*x1 + 0.8*x2 + 0.6*x3; x1 | -0.5*t1 + 0.5*t2",
                       {"sample_nobs": 40, "seed": 3, "ov_var": [4, 9, 0.25]}),
}


@pytest.mark.parametrize("case", OPTIONS)
def test_options_match_lavaan_under_seed(reference, case):
    """
    The draws are R's. With skewness or kurtosis the Fleishman coefficients and intermediate
    correlations are lavaan's nlminb results, which stop within about 1e-9 of the roots pwf solves
    for, so those data agree to 1e-7; the others (an SVD and matrix products in another
    BLAS/LAPACK) to 1e-12.
    """
    model, arguments = OPTIONS[case]
    expected = reference(f"sem_simdata_options_{case}")
    result = _quiet(model, **arguments)
    assert list(result.columns) == list(expected.columns)
    nonnormal = "skewness" in arguments or "kurtosis" in arguments
    np.testing.assert_allclose(result.to_numpy(dtype=float), expected.to_numpy(dtype=float), rtol=0,
                               atol=1e-7 if nonnormal else 1e-12)


def test_empirical_cov_matches_lavaan_and_the_model(reference):
    expected = reference("sem_simdata_options_empirical_cov")
    result = _sem.simulate_data(OPTIONS_C, sample_nobs=100, seed=3, empirical=True,
                                return_type="cov")
    np.testing.assert_allclose(result, expected.to_numpy(), rtol=0, atol=1e-12)
    # the sample covariance matrix (divisor n) and the means are the model's
    observed, sigma, mu = _sem._simulate_population(OPTIONS_C)
    data = _sem.simulate_data(OPTIONS_C, sample_nobs=100, seed=3, empirical=True)
    np.testing.assert_allclose(data.cov().to_numpy() * 99 / 100, sigma, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data.mean().to_numpy(), mu, rtol=0, atol=1e-12)


def test_fleishman_coefficients_match_lavaan(reference):
    """lavaan's nlminb (from b = 1, c = d = 0) and pwf's root agree to 2e-7; both warn where there
    is no root."""
    expected = reference("sem_simdata_options_fleishman")
    for row in expected.itertuples():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            coefficients = _sem._fleishman(row.skewness, row.kurtosis)
        np.testing.assert_allclose(coefficients, [row.a, row.b, row.c, row.d], rtol=0, atol=2e-7)
        assert bool(caught) == row.warned, (row.skewness, row.kurtosis)


def test_intermediate_correlations_match_lavaan(reference):
    expected = reference("sem_simdata_options_icov")
    for row in expected.itertuples():
        first = _sem._fleishman(row.skewness_1, row.kurtosis_1)[1:]
        second = _sem._fleishman(row.skewness_2, row.kurtosis_2)[1:]
        rho = _sem._intermediate_correlation(first, second, row.r)
        np.testing.assert_allclose(rho, row.rho, rtol=0, atol=1e-7)


def test_ov_var_rescales_the_population_moments():
    """ov.var reads the values in the standardized metric: the variances become ov_var."""
    observed, sigma, mu = _sem._simulate_population(
        "F =~ 0.8*x1 + 0.6*x2; x1 ~~ 0.36*x1; x2 ~~ 0.64*x2", ov_var=[4, 9])
    np.testing.assert_allclose(np.diag(sigma), [4.0, 9.0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(sigma[0, 1], 0.48 * 2 * 3, rtol=0, atol=1e-14)


def test_zero_skewness_and_kurtosis_are_normal_data():
    normal = _sem.simulate_data(OPTIONS_A, sample_nobs=30, seed=2)
    zero = _sem.simulate_data(OPTIONS_A, sample_nobs=30, seed=2, skewness=0, kurtosis=[0, 0, 0])
    pd.testing.assert_frame_equal(normal, zero)


@pytest.mark.parametrize("case", [case for case in OPTIONS
                                  if case.startswith(("standardized", "ordered"))])
def test_option_warnings_are_lavaans(reference, case):
    """lavaan's warnings of standardized = TRUE, and lav_mvrnorm's for a matrix that is not
    positive semidefinite."""
    expected = reference("sem_simdata_options_warnings", keep_default_na=False)["warning"]
    expected = sorted(text.split(": ", 1)[1].split("(): ", 1)[1] for text in expected
                      if text.startswith(f"{case}: ") and text != f"{case}: ")
    model, arguments = OPTIONS[case]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _sem.simulate_data(model, **arguments)
    assert sorted(str(w.message) for w in caught) == expected


def test_unported_options_and_combinations_are_refused():
    with pytest.raises(ValueError, match="empirical"):
        _sem.simulate_data(OPTIONS_A, seed=1, empirical=True, skewness=1)
    with pytest.raises(ValueError, match="ov_var"):
        _sem.simulate_data(OPTIONS_A, seed=1, ov_var=[1, 2])
    with pytest.raises(ValueError, match="skewness has wrong length"):
        _sem.simulate_data(OPTIONS_A, seed=1, skewness=[1, 2])
    # lavaan's bug, copied: Vale-Maurelli with one observed variable stops ("subscript out of
    # bounds")
    with pytest.raises(IndexError, match="subscript out of bounds"):
        _sem.simulate_data("x ~ 0.5*1", seed=3, skewness=1, kurtosis=2)


# Same cases as sim_extra_cases in tests/reference/make_reference.R (section "SIMULATE DATA ORDERED
# MEANS, STANDARDIZED VARIANCES AND OV.VAR COVARIANCES")
OPTIONS_EXTRA = {
    "covariance_order": ("x1 ~~ 0.2*x2; x3 ~~ 0.5*x1; x4 ~ 1*1; x5 ~~ 0.3*x3",
                         {"sample_nobs": 20, "seed": 89}),
    "ov_var_covariance_order": ("x1 ~~ 0.2*x2; x3 ~~ 0.5*x1; x4 ~ 1*1; x5 ~~ 0.3*x3",
                                {"sample_nobs": 20, "seed": 90, "ov_var": [1, 2, 3, 4, 5]}),
    "ov_var_observed_latent": ("F =~ 1*x1 + 0.8*x2; x3 ~~ 0.3*F",
                               {"sample_nobs": 30, "seed": 82, "ov_var": [1, 2, 3]}),
    "ov_var_predictor_latent": ("y ~ 0.5*x; x ~~ 0.4*F; F =~ 1*a + 0.7*b",
                                {"sample_nobs": 30, "seed": 88, "ov_var": [2, 3, 4, 5]}),
    "standardized_ov_var_covariance_only": ("F =~ x1 + x2 + x3; z ~~ 2*z; z ~~ 0.3*x1",
                                            {"sample_nobs": 30, "seed": 77, "standardized": True,
                                             "ov_var": [1, 2, 3, 4]}),
    "ordered_latent_mean_uncentered": ("F =~ 1*x1 + 0.8*x2 + 0.6*x3; F ~ 0.5*1; x1 | 0*t1 + 1*t2",
                                       {"sample_nobs": 50, "seed": 44, "ordered_center": False}),
    "ordered_intercept_uncentered": ("F =~ 1*x1 + 0.8*x2; x1 ~ 0.5*1; x1 | 0*t1",
                                     {"sample_nobs": 40, "seed": 49, "ordered_center": False}),
    "ordered_mediator_uncentered": ("y ~ 0.5*x + 2*1; y | 0*t1; z ~ 0.4*y",
                                    {"sample_nobs": 40, "seed": 74, "ordered_center": False}),
    "ordered_exogenous": ("y ~ 0.5*x + 0.3*w; x | 0.2*t1; w | 0*t1",
                          {"sample_nobs": 60, "seed": 46}),
    "ordered_variances": ("y ~ 0.5*x + 0.3*w; x ~~ 2*x; w ~~ 0.5*w; x | 0*t1; w | 0*t1",
                          {"sample_nobs": 60, "seed": 45}),
    "standardized_covariance_only": ("F =~ x1 + x2 + x3; z ~~ 2*z; z ~~ 0.3*x1",
                                     {"sample_nobs": 30, "seed": 67, "standardized": True}),
    "standardized_latent_covariance": ("F =~ x1 + x2 + x3; F ~~ 0.3*z; z ~~ 2*z",
                                       {"sample_nobs": 30, "seed": 75, "standardized": True}),
    "standardized_intercept_only": ("F =~ x1 + x2 + x3; z ~ 0.5*1; z ~~ 2*z",
                                    {"sample_nobs": 30, "seed": 76, "standardized": True}),
}


@pytest.mark.parametrize("case", OPTIONS_EXTRA)
def test_ordered_means_standardized_variances_and_ov_var_covariances_match_lavaan(reference, case):
    """
    lav_model_mu gives an ordered variable mean 0 (seen with ordered_center=False), even when an
    outcome of it has the mean of its latent response; standardized sets the variance of an
    observed variable only in covariances or intercepts to 1; ov_var leaves a covariance of an
    observed and a latent variable as it is; variables only in covariances come in lavaan's order
    (after lav_pt_covariance_reorder). With lavaan's warnings.
    """
    model, arguments = OPTIONS_EXTRA[case]
    expected = reference(f"sem_simdata_options_{case}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _sem.simulate_data(model, **arguments)
    assert list(result.columns) == list(expected.columns)
    np.testing.assert_allclose(result.to_numpy(dtype=float), expected.to_numpy(dtype=float), rtol=0,
                               atol=1e-12)
    warned = reference("sem_simdata_options_extra_warnings", keep_default_na=False)["warning"]
    warned = [text.split(": ", 1)[1].split("(): ", 1)[1] for text in warned
              if text.startswith(f"{case}: ") and text != f"{case}: "]
    assert [str(w.message) for w in caught] == warned


def test_one_variable_vale_maurelli_checks_the_lengths_first():
    """lavaan checks the lengths of skewness and kurtosis, then finds the Fleishman coefficients
    (warning where there is no root), and only then stops ("subscript out of bounds")."""
    with pytest.raises(ValueError, match="skewness has wrong length"):
        _sem.simulate_data("x ~ 0.5*1", sample_nobs=5, seed=3, skewness=[1, 2])
    with pytest.warns(UserWarning, match="did not converge"):
        with pytest.raises(IndexError, match="subscript out of bounds"):
            _sem.simulate_data("x ~ 0.5*1", sample_nobs=5, seed=3, skewness=1.5)


def test_equal_thresholds_stop_as_cut(reference):
    expected = reference("sem_simdata_options_extra_errors")
    row = expected.iloc[0]
    assert row["case"] == "ordered_equal_thresholds"
    with pytest.raises(ValueError, match=row["error"]):
        _sem.simulate_data("F =~ 1*x1 + 0.8*x2; x1 | 0*t1 + 0*t2", sample_nobs=30, seed=48)


# Same cases as sim_groups_cases in tests/reference/make_reference.R (section "SIMULATE DATA WITH
# GROUP-SPECIFIC VALUES")
GROUP_CASES = {
    "loadings": ("F =~ x1 + c(0.8, 0.5)*x2 + x3", {"sample_nobs": [40, 30], "seed": 11}),
    "structure": ("F =~ x1 + x2; y ~ c(0.5, 0.2)*F; x1 ~ c(0, 1)*1; x2 ~~ c(0.3, 0.1)*y",
                  {"sample_nobs": [30, 30], "seed": 12}),
    "free": ("F =~ x1 + c(NA, 0.5)*x2 + x3", {"sample_nobs": [20, 20], "seed": 13}),
    "start": ("F =~ x1 + start(c(0.8, 0.5))*x2 + x3", {"sample_nobs": [20, 20], "seed": 14}),
    "start_one_group": ("F =~ x1 + 0.6*start(0.8)*x2; y ~ start(0.3)*F; x1 | start(0.5)*t1",
                        {"sample_nobs": 30, "seed": 42}),
    "labels": ("F =~ x1 + c(a, b)*x2 + x3", {"sample_nobs": [20, 20], "seed": 15}),
    "label_number": ("F =~ x1 + c(a, 0.5)*x2 + x3", {"sample_nobs": [20, 20], "seed": 15}),
    "thresholds": ("F =~ x1 + x2 + x3; x1 | c(-0.5, 0.5)*t1", {"sample_nobs": [30, 30], "seed": 16}),
    "three": ("F =~ x1 + c(0.8, 0.5, 0.2)*x2", {"sample_nobs": [10, 10, 10], "seed": 17}),
    "spaces": ("F =~ x1 + c( 0.8 , 0.5 ) * x2", {"sample_nobs": [10, 10], "seed": 18}),
    "one_value": ("F =~ x1 + c(0.8)*x2", {"sample_nobs": [10, 10], "seed": 24}),
    "one_value_one_group": ("F =~ x1 + c(0.8)*x2", {"sample_nobs": 10, "seed": 24}),
    "ov_var": ("F =~ x1 + c(0.8, 0.5)*x2", {"sample_nobs": [30, 30], "seed": 20, "ov_var": [4, 9]}),
    "empirical": ("F =~ x1 + c(0.8, 0.5)*x2", {"sample_nobs": [30, 30], "seed": 21, "empirical": True}),
    "skewness": ("F =~ x1 + c(0.8, 0.5)*x2", {"sample_nobs": [30, 30], "seed": 22, "skewness": 1, "kurtosis": 2}),
    "regressions": ("y ~ c(0.5, NA)*x + c(NA, 0.2)*w", {"sample_nobs": [10, 10], "seed": 39}),
    "ordered_variances": ("y ~ 0.5*x; x ~~ 2*x; x | 0*t1", {"sample_nobs": [10, 10, 10], "seed": 43}),
    "standardized": ("F =~ x1 + c(0.6, 0.4)*x2 + x3", {"sample_nobs": [30, 30], "seed": 19, "standardized": True}),
    "standardized_same": ("F =~ x1 + x2 + x3", {"sample_nobs": [20, 20], "seed": 33, "standardized": True}),
    "standardized_latent": ("F =~ x1 + c(0.6, 0.4)*x2; G =~ y1 + y2; G ~ c(0.5, 0.2)*F",
                            {"sample_nobs": [20, 20], "seed": 31, "standardized": True}),
    "standardized_predictor": ("y ~ c(0.5, 0.3)*x + 0.2*w; F =~ a + b",
                               {"sample_nobs": [20, 20], "seed": 32, "standardized": True}),
    "standardized_latent_variance": ("F =~ x1 + x2; G =~ y1 + y2; G ~ 0.5*F; G ~~ c(1, 2)*G",
                                     {"sample_nobs": [20, 20], "seed": 35, "standardized": True}),
    "standardized_second_group": ("F =~ x1 + c(0.5, 1.2)*x2 + x3",
                                  {"sample_nobs": [20, 20], "seed": 36, "standardized": True}),
    "standardized_ordered": ("F =~ x1 + c(0.6, 0.4)*x2 + x3; x1 | c(0, 0.5)*t1",
                             {"sample_nobs": [20, 20], "seed": 37, "standardized": True}),
    "standardized_ov_var": ("F =~ x1 + c(0.6, 0.4)*x2",
                            {"sample_nobs": [20, 20], "seed": 38, "standardized": True, "ov_var": [4, 9]}),
    "standardized_mixed": ("y ~ 0.5*x + 0.3*w; x ~~ 2*x; x | 0*t1; w | 0*t1; F =~ c(0.6, 0.4)*a + b",
                           {"sample_nobs": [20, 20], "seed": 2, "standardized": True}),
    "error_one_group": ("F =~ x1 + c(0.8, 0.5)*x2", {"sample_nobs": 10, "seed": 25}),
    "error_long": ("F =~ x1 + c(0.8, 0.5, 0.2)*x2", {"sample_nobs": [10, 10], "seed": 26}),
    "error_intercept": ("F =~ x1 + x2; x1 ~ c(0, 1, 2)*1", {"sample_nobs": [10, 10], "seed": 1}),
    "error_threshold": ("F =~ x1 + x2; x1 | c(-0.5, 0.5, 1)*t1", {"sample_nobs": [10, 10], "seed": 1}),
    "error_covariance": ("F =~ x1 + x2; x1 ~~ c(0.1, 0.2, 0.3)*x2", {"sample_nobs": [10, 10], "seed": 1}),
    "error_regression": ("y ~ c(0.1, 0.2, 0.3)*x", {"sample_nobs": [10, 10], "seed": 1}),
    "error_start": ("F =~ x1 + start(c(0.8, 0.5, 1))*x2", {"sample_nobs": [10, 10], "seed": 1}),
    "error_labels": ("F =~ x1 + c(a, b, d)*x2", {"sample_nobs": [10, 10], "seed": 1}),
    "error_label_number": ("F =~ x1 + c(a, 0.5, 1)*x2", {"sample_nobs": [10, 10], "seed": 1}),
}


@pytest.mark.parametrize("case", GROUP_CASES)
def test_group_specific_values_match_lavaan(reference, case):
    """
    c(...) modifiers give each group its own value (NA, a label or a number that is a label: the
    default; start values are values, as lavaan's ustart), lavaan's warnings come once, and
    standardized copies the first group's (residual) variances to every group with R's warning for
    each (a lavaan bug). Vale-Maurelli data agree to about 1e-8 (see _fleishman).
    """
    model, arguments = GROUP_CASES[case]
    conditions = reference("sem_simdata_groups_conditions")
    conditions = conditions[conditions["case"] == case]
    # pwf leaves out lavaan's "lavaan->function(): " in front of its messages
    expected = [(kind, re.sub(r"^lavaan->[^:]*: ", "", text))
                for kind, text in zip(conditions["kind"], conditions["text"])]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if case.startswith("error"):
            with pytest.raises(ValueError) as failure:
                _sem.simulate_data(model, **arguments)
        else:
            result = _sem.simulate_data(model, **arguments)
    got = [("warning", str(w.message)) for w in caught]
    if case.startswith("error"):
        got.append(("error", str(failure.value)))
        assert got == expected
        return
    assert got == expected
    data = reference("sem_simdata_groups_data")
    data = data[data["case"] == case]
    wide = data.pivot(index="row", columns="variable", values="value")[list(dict.fromkeys(data["variable"]))]
    assert list(result.columns) == list(wide.columns)
    np.testing.assert_allclose(result.to_numpy(dtype=float), wide.to_numpy(dtype=float), rtol=0,
                               atol=1e-8 if case == "skewness" else 1e-12)


def test_group_cases_cover_the_reference(reference):
    cases = list(dict.fromkeys(reference("sem_simdata_groups_data")["case"]))
    assert cases == [case for case in GROUP_CASES if not case.startswith("error")]


def test_group_specific_covariances_match_lavaan(reference):
    covariances = _sem.simulate_data("F =~ x1 + c(0.8, 0.5)*x2", sample_nobs=[30, 20], seed=27, return_type="cov")
    np.testing.assert_allclose(np.vstack(covariances),
                               reference("sem_simdata_groups_cov").to_numpy(dtype=float), rtol=0, atol=1e-12)


##########################################################################################
# MASS = TRUE AND OV.VAR LENGTH
##########################################################################################
# Same cases as sim_mass_cases in tests/reference/make_reference.R
# (section "SIMULATE DATA MASS AND OV.VAR LENGTH")
MASS_CASES = {
    "normal": ("F =~ 1*x1 + 0.8*x2 + 0.6*x3; x1 ~~ 0.5*x1",
               {"sample_nobs": 30, "seed": 31, "mass": True}),
    "empirical": ("F =~ 1*x1 + 0.8*x2 + 0.6*x3; x2 ~~ 0.6*x2",
                  {"sample_nobs": 25, "seed": 32, "mass": True, "empirical": True}),
    "nonnormal": ("F =~ 1*x1 + 0.8*x2 + 0.6*x3",
                  {"sample_nobs": 40, "seed": 33, "mass": True, "skewness": 1, "kurtosis": 2}),
    "groups": ("F =~ 1*x1 + c(0.8, 0.5)*x2 + 0.6*x3; x1 ~~ 0.5*x1; x2 ~~ 0.7*x2",
               {"sample_nobs": [20, 15], "seed": 34, "mass": True}),
}


@pytest.mark.parametrize("case", MASS_CASES)
def test_mass_draws_match_lavaan(reference, case):
    """mass = TRUE draws with MASS::mvrnorm, whose eigenvectors' signs are the LAPACK's: with R's
    LAPACK the data equal R's; with another the normal draws equal R's up to those signs,
    (x - mu) V the same in absolute value."""
    from pwf import functions_generate_data as fg
    model, arguments = MASS_CASES[case]
    expected = reference(f"sem_simdata_mass_{case}")
    result = _quiet(model, **arguments)
    assert list(result.columns) == list(expected.columns)
    if fg._reference_lapack() is not None:
        np.testing.assert_allclose(result.to_numpy(float), expected.to_numpy(float), rtol=0,
                                   atol=1e-6 if case == "nonnormal" else 1e-10)
        return
    if case == "nonnormal":  # the Fleishman transform is not odd: the signs change the data
        pytest.skip("Vale-Maurelli data equal R's only on R's LAPACK")
    groups = result["group"] if "group" in result else pd.Series(1, index=result.index)
    for g, (_, sigma, mu, _) in enumerate(_sem._simulate_groups(model, groups.nunique()), start=1):
        rows = (groups == g).to_numpy()
        n = int(rows.sum())
        cov_1 = sigma * n / (n - 1) if arguments.get("empirical") else sigma
        vectors = fg._r_eigen_symmetric(cov_1)[1]
        got = result.drop(columns="group", errors="ignore").to_numpy(float)[rows]
        want = expected.drop(columns="group", errors="ignore").to_numpy(float)[rows]
        np.testing.assert_allclose(np.abs((got - mu) @ vectors), np.abs((want - mu) @ vectors),
                                   rtol=0, atol=1e-10)


def test_mass_empirical_has_the_model_moments():
    """MASS::mvrnorm(empirical = TRUE): the sample covariance (divisor n) and the means are the
    model's, on any LAPACK."""
    model, arguments = MASS_CASES["empirical"]
    data = _quiet(model, **arguments)
    _, sigma, mu = _sem._simulate_population(model)
    np.testing.assert_allclose(data.cov().to_numpy() * 24 / 25, sigma, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data.mean().to_numpy(), mu, rtol=0, atol=1e-12)


def test_longer_ov_var_uses_its_first_values_as_lavaan(reference):
    """lav_unstandardize_ov matches the variances by position: of a longer ov.var the first p
    count; a shorter one (lavaan goes on with NA values) is refused."""
    model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3"
    expected = reference("sem_simdata_mass_ov_var_longer")
    result = _quiet(model, sample_nobs=20, seed=35, ov_var=[4, 9, 1, 16, 25])
    np.testing.assert_allclose(result.to_numpy(float), expected.to_numpy(float), rtol=0,
                               atol=1e-10)
    with pytest.raises(ValueError, match="ov_var"):
        _sem.simulate_data(model, sample_nobs=20, seed=35, ov_var=[4, 9])


@pytest.mark.parametrize(("case", "kwargs"), [
    ("mass_one", dict(model="x1 ~~ 2*x1", sample_nobs=10, seed=41)),
    ("mass_one_empirical", dict(model="x1 ~~ 2*x1", sample_nobs=10, seed=42, empirical=True)),
    ("mass_one_mean", dict(model="x1 ~~ 2*x1; x1 ~ 1.5*1", sample_nobs=10, seed=46)),
])
def test_mass_with_one_variable_matches_lavaan_on_any_lapack(reference, case, kwargs):
    """With one variable MASS::mvrnorm's eigenvector is 1 on every LAPACK, so the draws of
    mass = TRUE equal R's here too (make_reference.R, "SEM SYNTAX NUMBER SIGNS AND MORE
    SINGLE-GROUP EDGE CASES")."""
    expected = reference(f"sem_simdata_more_{case}")
    result = _quiet(mass=True, **kwargs)
    assert list(result.columns) == list(expected.columns)
    np.testing.assert_allclose(result.to_numpy(float), expected.to_numpy(float), rtol=0,
                               atol=1e-10)


@pytest.mark.parametrize(("case", "kwargs"), [
    ("ov_var_longer_groups", dict(model="F =~ 1*x1 + c(0.8, 0.5)*x2 + 0.6*x3",
                                  sample_nobs=[6, 5], seed=45)),
    ("ov_var_longer_standardized", dict(model="F =~ 1*x1 + 0.8*x2 + 0.6*x3", sample_nobs=7,
                                        seed=47, standardized=True)),
])
def test_longer_ov_var_with_groups_and_standardized_as_lavaan(reference, case, kwargs):
    """A longer ov.var gives its first p values to each group, and after standardized = TRUE."""
    expected = reference(f"sem_simdata_more_{case}")
    result = _quiet(ov_var=[4, 9, 1, 16], **kwargs)
    assert list(result.columns) == list(expected.columns)
    np.testing.assert_allclose(result.to_numpy(float), expected.to_numpy(float), rtol=0,
                               atol=1e-10)
