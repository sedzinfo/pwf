"""
simulate_data against lavaan::simulateData: the population moments, the data drawn under set.seed(2026), and the
rest of the arguments. References: tests/reference/sem_simdata_*.csv (section "SEM MULTI-GROUP, HIGHER-ORDER
FACTORS AND SIMULATED DATA" of make_reference.R) and sem_simdata_extra_* (section "SIMULATE DATA DEFAULTS",
run with the reference BLAS/LAPACK: the df branch of simulate_cfa_fit draws with MASS::mvrnorm, whose numbers depend on
the eigenvector signs of the LAPACK in use).
"""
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
    np.testing.assert_allclose(result.to_numpy(), cov.to_numpy(), rtol=0, atol=1e-10)


def test_matrix_of_several_groups_is_a_list_as_lavaans(reference):
    """lavaan's return.type = "matrix" gives one matrix per group (a list), not the stacked rows."""
    groups = reference("sem_simdata_extra_groups_data")
    result = _quiet("F =~ 1*x1 + 0.7*x2 + 0.5*x3", sample_nobs=[30, 20], seed=5,
                    return_type="matrix")
    assert isinstance(result, list) and len(result) == 2
    for g, part in enumerate(result, start=1):
        expected = groups[groups["group"] == g].drop(columns="group")
        assert list(part.columns) == list(expected.columns)
        np.testing.assert_allclose(part.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-10)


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
