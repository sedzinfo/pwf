"""Categorical sem/report_cfa with regressions among the latent variables against rwf's
report_cfa on lavaan's sem(ordered = TRUE): a chain (delta, std_lv, theta), two predictors, two
outcomes with their residual covariance, equal labels (ULSMV) and defined parameters (:=)."""
import re
import warnings

import numpy as np
import pytest

from conftest import _load_reference
from pwf.glm_sem import report_cfa, sem

THREE = "F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F3 =~ A1 + A2 + A3"
ENA = "E =~ E1 + E2 + E3; N =~ N1 + N2 + N3; A =~ A1 + A2 + A3"
CASES = {
    "chain": (THREE + "; F2 ~ F1; F3 ~ F2", {}),
    "chain_stdlv": (THREE + "; F2 ~ F1; F3 ~ F2", {"std_lv": True}),
    "chain_theta": (THREE + "; F2 ~ F1; F3 ~ F2", {"parameterization": "theta"}),
    "two_pred": (ENA + "; A ~ E + N", {}),
    "two_out": (THREE + "; F2 ~ F1; F3 ~ F1", {"std_lv": True, "parameterization": "theta"}),
    "equal": (ENA + "; A ~ b*E + b*N", {"estimator": "ULSMV"}),
    "defined": (THREE + "; F2 ~ a*F1; F3 ~ b*F2 + c*F1; ind := a*b; tot := c + a*b", {}),
}
# lavaan's nlminb stops earlier in the theta parameterization
THETA = {case: kwargs.get("parameterization") == "theta" for case, (model, kwargs) in CASES.items()}


@pytest.fixture(scope="module")
def fits():
    data = _load_reference("lavaan_data")
    return {case: sem(model, data, ordered=True, **kwargs)
            for case, (model, kwargs) in CASES.items()}


@pytest.fixture(scope="module")
def results(fits):
    return {case: report_cfa(fit) for case, fit in fits.items()}


@pytest.mark.parametrize("case", list(CASES))
def test_report_shapes_equal_rwfs(results, reference, case):
    row = reference("cfa_regression_shapes").set_index("case").loc[case]
    result = results[case]
    assert len(result["parameters"]) == row["parameters"]
    assert len(result["modification_indices"]) == row["mi"]
    assert len(result["fit_indices"]) == row["fit"]
    assert result["predict"].shape[1] == row["predict_cols"]
    assert " ".join(result["unstandardized_estimates"]) == row["est_names"]
    assert " ".join(result["standardized_estimates"]) == row["est_names"]


@pytest.mark.parametrize("case", list(CASES))
def test_parameters_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_regression_{case}_parameters", keep_default_na=False,
                         na_values=["NA"])
    mine = results[case]["parameters"]
    assert list(mine.columns) == list(expected.columns)
    keys = ["lhs", "op", "rhs"]
    assert mine[keys].astype(str).values.tolist() == expected[keys].astype(str).values.tolist()
    # lavaan's nlminb stops early: its chisq is 2e-5 above the optimum here (delta), and in theta
    # 3e-6 more, where the residual variance of F2 is flat (est 4.4e-4 and se 1.3e-3 relative;
    # lavaan reports "a solution has NOT been found" when its rel.tol is tightened to 1e-14); the
    # standard errors follow
    rtol = 2e-3 if THETA[case] else 2e-4
    for column in ["est", "se", "z", "ci.lower", "ci.upper", "std.lv", "std.all"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=rtol, atol=5e-5, equal_nan=True, err_msg=f"{case} {column}")
    np.testing.assert_allclose(mine["pvalue"].to_numpy(float), expected["pvalue"].to_numpy(float),
                               rtol=1e-3, atol=1e-5 if THETA[case] else 1e-6, equal_nan=True)


@pytest.mark.parametrize("case", list(CASES))
def test_fit_measures_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_regression_{case}_fit")
    mine = results[case]["fit_indices"]
    assert mine.index.tolist() == expected["name"].tolist()
    mine, theirs = mine["fit"].to_numpy(float), expected["value"].to_numpy(float)
    assert (np.isnan(mine) == np.isnan(theirs)).all()
    ok = ~np.isnan(theirs)
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=1e-4, atol=1e-10)


@pytest.mark.parametrize("case", list(CASES))
def test_rsquare_includes_the_predicted_factors(results, reference, case):
    expected = reference(f"cfa_regression_{case}_rsquare")
    mine = results[case]["r_squared"]
    assert mine.index.tolist() == expected["name"].tolist()
    np.testing.assert_allclose(mine["r_squared"].to_numpy(float), expected["value"], rtol=1e-4,
                               atol=2e-5)


@pytest.mark.parametrize("what", ["unstandardized_estimates", "standardized_estimates"])
@pytest.mark.parametrize("matrix", ["beta", "psi"])
@pytest.mark.parametrize("case", list(CASES))
def test_beta_and_psi_matrices(results, reference, case, what, matrix):
    expected = reference(f"cfa_regression_{case}_{what}_{matrix}")
    mine = results[case][what][matrix]
    assert mine.index.tolist() == expected["row"].tolist()
    rtol = 1e-3 if THETA[case] else 2e-4  # lavaan's early stop, see test_parameters_equal_lavaans
    np.testing.assert_allclose(mine.to_numpy(float), expected.iloc[:, 1:].to_numpy(float),
                               rtol=rtol, atol=5e-5)


@pytest.mark.parametrize("case", list(CASES))
def test_factor_scores_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_regression_{case}_predict")
    mine = results[case]["predict"]
    assert mine.columns.tolist() == expected.columns.tolist()
    # theta: 7.3e-4 at most, from lavaan's early stop (see test_parameters_equal_lavaans)
    atol = 1e-3 if THETA[case] else 1e-4
    np.testing.assert_allclose(mine.to_numpy(float), expected.to_numpy(float), atol=atol)


@pytest.mark.parametrize("case", list(CASES))
def test_modification_indices_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_regression_{case}_mi")
    mine = results[case]["modification_indices"]
    assert list(mine.columns) == list(expected.columns)
    keys = ["lhs", "op", "rhs"]
    assert sorted(map(tuple, mine[keys].values)) == sorted(map(tuple, expected[keys].values))
    joined = mine.merge(expected, on=keys, suffixes=("", "_r"))
    real = joined["mi_r"] > 1e-3
    # equivalent regressions and covariances among the factors have the same mi in theory;
    # lavaan's differ from each other by 2e-5 relative (its estimates stop early), these not at
    # all. Where the mi is near 0 (0.001) its gradient is too, and lavaan's early stop moves its
    # epc by 2.3e-5 (delta) and 1.3e-4 (theta, whose mi differ by 1.8e-3 relative at most)
    rtol, atol = (5e-3, 2e-4) if THETA[case] else (5e-4, 5e-5)
    tolerance = dict.fromkeys(["mi", "mi.scaled", "epc", "sepc.all", "ncp", "power"], (rtol, atol))
    for column, (rtol, atol) in tolerance.items():
        np.testing.assert_allclose(joined.loc[real, column], joined.loc[real, column + "_r"],
                                   rtol=rtol, atol=atol, equal_nan=True, err_msg=f"{case} {column}")
    assert (joined.loc[real, "decision"] == joined.loc[real, "decision_r"].fillna("")).all()
    noise = ~real
    assert joined.loc[noise, "mi"].abs().max() < 1e-6
    assert joined.loc[noise, "mi_r"].abs().max() < 1e-6


def test_regression_on_an_observed_covariate_is_not_ported():
    data = _load_reference("lavaan_data")
    data["age"] = np.arange(len(data)) % 50 + 20.0
    with pytest.raises(NotImplementedError, match="observed variables"):
        sem("F1 =~ E1 + E2 + E3; F1 ~ age", data, ordered=["E1", "E2", "E3"])


# a four-factor chain where F3 and F4 get negative residual variances (the verifier's case)
HEYWOOD = THREE + "; F4 =~ E4 + E5 + N4 + N5; F3 ~ F1 + F2; F4 ~ F3; E1 ~~ E2"


@pytest.fixture(scope="module")
def heywood():
    data = _load_reference("lavaan_data")
    with pytest.warns(UserWarning, match="some estimated lv variances are negative"):
        fit = sem(HEYWOOD, data, ordered=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the factor scores of the improper solution
        return report_cfa(fit)


def test_negative_factor_variances_give_lavaans_rsquare_and_standardized_values(heywood,
                                                                              reference):
    # lavaan's R squared is NA above 1 (F3, F4), and its cov.std divides a latent covariance by
    # the square roots of the absolute values of the (residual) variances, in the parameters,
    # inspect "std" (whose zeros stay 0) and the modification indices
    expected = reference("cfa_verify_heywood_rsquare")
    mine = heywood["r_squared"]
    assert mine.index.tolist() == expected["name"].tolist()
    np.testing.assert_allclose(mine["r_squared"].to_numpy(float), expected["value"], rtol=1e-4,
                               atol=2e-5, equal_nan=True)
    expected = reference("cfa_verify_heywood_parameters", keep_default_na=False,
                         na_values=["NA"])
    mine = heywood["parameters"]
    keys = ["lhs", "op", "rhs"]
    assert mine[keys].values.tolist() == expected[keys].values.tolist()
    for column in ["est", "std.lv", "std.all"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=1e-4, atol=5e-5, equal_nan=True, err_msg=column)
    expected = reference("cfa_verify_heywood_std_psi")
    mine = heywood["standardized_estimates"]["psi"]
    np.testing.assert_allclose(mine.to_numpy(float), expected.iloc[:, 1:].to_numpy(float),
                               rtol=1e-4, atol=5e-5)
    expected = reference("cfa_verify_heywood_mi")
    joined = heywood["modification_indices"].merge(expected, on=keys, suffixes=("", "_r"))
    assert len(joined) == len(expected)
    real = joined["mi_r"] > 1e-3
    np.testing.assert_allclose(joined.loc[real, "sepc.all"], joined.loc[real, "sepc.all_r"],
                               rtol=5e-3, atol=2e-4)


def test_definitions_as_lavaans_in_any_order_and_of_free_labels_only(reference):
    data = _load_reference("lavaan_data")
    # tot uses ind, given after it: lavaan computes the definitions in the order they need
    fit = sem(THREE + "; F2 ~ a*F1; F3 ~ b*F2 + c*F1; tot := c + ind; ind := a*b", data,
              ordered=True)
    expected = reference("cfa_verify_definitions_order", keep_default_na=False, na_values=["NA"])
    mine = fit.parameter_estimates()
    mine, expected = mine[mine["op"] == ":="], expected[expected["op"] == ":="]
    assert mine[["lhs", "op", "rhs"]].values.tolist() == \
        expected[["lhs", "op", "rhs"]].values.tolist()
    for column in ["est", "se", "std.lv", "std.all"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=2e-4, atol=5e-6, err_msg=column)
    # numbers such as .5 and 1e-1 are no labels (R's all.vars)
    fit = sem(THREE + "; F2 ~ a*F1; F3 ~ b*F2; half := .5*a + 1e-1*b - 0.1*b", data,
              ordered=True)
    table = fit.parameter_estimates(standardized=False).set_index("lhs")
    np.testing.assert_allclose(table.loc["half", "est"],
                               0.5 * table.loc[table["label"] == "a", "est"].iloc[0])
    # a definition that uses the label of a fixed parameter (the first loading) stops
    error = reference("cfa_verify_definitions_fixed")["error"][0]
    with pytest.raises(ValueError, match=re.escape(error)):
        sem("F1 =~ l1*E1 + E2 + E3; F2 =~ N1 + N2 + N3; F2 ~ a*F1; d := l1*a", data, ordered=True)


def test_rsquare_in_the_order_of_the_variance_rows_as_lavaans(reference):
    data = _load_reference("lavaan_data")
    # the variances the model gives (F3, E2) come first in lavaan's R squared
    fit = sem("F3 ~~ F3; " + THREE + "; F2 ~ F1; F3 ~ F2; E2 ~~ 1*E2", data, ordered=True,
              parameterization="theta")
    expected = reference("cfa_verify_rsquare_order")
    mine = fit.rsquare()
    assert list(mine) == expected["name"].tolist()
    # theta: lavaan's nlminb stops early (test_parameters_equal_lavaans)
    np.testing.assert_allclose(list(mine.values()), expected["value"], rtol=1e-3, atol=2e-4)
