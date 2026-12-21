"""Categorical cfa/report_cfa against rwf's report_cfa on lavaan (residual covariances, theta, std_lv, fixed values,
zero-based and binary items): shapes, parameters, standardized theta, factor scores, modification indices."""
import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf.glm_sem import cfa, report_cfa

TWO = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5"
CASES = {
    "rc": (TWO + "; E1 ~~ E2", {}), "rc_theta": (TWO + "; E1 ~~ E2", {"parameterization": "theta"}),
    "fixed": ("E =~ E1 + 0.5*E2 + E3 + E4; N =~ N1 + N2 + N3", {}),
    "theta": ("E =~ E1 + E2 + E3 + E4; N =~ N1 + N2 + N3", {"parameterization": "theta"}),
    "stdlv": ("E =~ E1 + E2 + E3 + E4; N =~ N1 + N2 + N3", {"std_lv": True}),
    "ulsmv": (TWO, {"estimator": "ULSMV"}),
    "zero_based": ("F =~ E1 + E2 + E3 + E4", {}), "binary": ("F =~ E1 + E2 + E3 + E4", {})}


@pytest.fixture(scope="module")
def reports():
    out = {}
    for case, (model, kwargs) in CASES.items():
        data = _load_reference(f"cfa_review_{case}_data")
        out[case] = (cfa(model, data, ordered=True, **kwargs), data)
    return out


@pytest.fixture(scope="module")
def results(reports):
    return {case: report_cfa(fit) for case, (fit, data) in reports.items()}


@pytest.mark.parametrize("case", list(CASES))
def test_report_shapes_equal_rwfs(results, reference, case):
    row = reference("cfa_review_shapes").set_index("case").loc[case]
    result = results[case]
    assert len(result["parameters"]) == row["parameters"]
    assert len(result["modification_indices"]) == row["mi"]
    assert len(result["fit_indices"]) == row["fit"]
    assert result["predict"].shape[1] == row["predict_cols"]


@pytest.mark.parametrize("case", list(CASES))
def test_fit_index_names_in_lavaans_order(results, reference, case):
    expected = reference(f"cfa_review_{case}_fit_names")
    assert results[case]["fit_indices"].index.tolist() == expected["name"].tolist()
    mine, theirs = results[case]["fit_indices"]["fit"].to_numpy(float), expected["value"].to_numpy(float)
    # a NaN on one side only is a failure; gfi, agfi_lisrel, pgfi, cn_05, cn_01 and mfi are compared too
    assert (np.isnan(mine) == np.isnan(theirs)).all(), [n for n, a, b in zip(expected["name"], mine, theirs)
                                                       if np.isnan(a) != np.isnan(b)]
    ok = ~np.isnan(theirs)
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("case", list(CASES))
def test_parameters_include_std_all(results, reference, case):
    expected = reference(f"cfa_review_{case}_parameters")
    mine = results[case]["parameters"]
    assert list(mine.columns) == list(expected.columns)
    for column in ["est", "std.lv", "std.all"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float), rtol=1e-3,
                                   atol=2e-4, equal_nan=True, err_msg=column)


@pytest.mark.parametrize("case", ["rc", "rc_theta"])
def test_residual_covariance_is_standardized_by_the_residual_sds(reports, reference, case):
    fit = reports[case][0]
    expected = reference(f"cfa_review_{case}_std_theta")
    np.testing.assert_allclose(fit.inspect("std")["theta"].to_numpy(), expected.iloc[:, 1:].to_numpy(float), atol=1e-4)
    row = fit.parameter_estimates()
    row = row[(row["lhs"] == "E1") & (row["rhs"] == "E2") & (row["op"] == "~~")].iloc[0]
    assert row["std.all"] == pytest.approx(expected.iloc[0, 2], abs=1e-4)


@pytest.mark.parametrize("case", list(CASES))
def test_factor_scores_and_recoded_data(results, reference, case):
    expected = reference(f"cfa_review_{case}_predict")
    mine = results[case]["predict"]
    assert mine.columns.tolist() == expected.columns.tolist()
    # the data part is lavaan's consecutive 1..k codes, also for 0-based items
    np.testing.assert_array_equal(mine.iloc[:, :-(CASES[case][0].count("=~"))].to_numpy(float),
                                  expected.iloc[:, :-(CASES[case][0].count("=~"))].to_numpy(float))
    # theta and std_lv fits agree with lavaan to about 1e-5 (their estimates do), the others to 1e-6
    np.testing.assert_allclose(mine.to_numpy(float), expected.to_numpy(float), atol=3e-5)  # measured: theta 1.6e-5, std_lv 1.6e-6, the others 5e-7


@pytest.mark.parametrize("case", list(CASES))
def test_modification_indices_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_review_{case}_mi")
    mine = results[case]["modification_indices"]
    assert list(mine.columns) == list(expected.columns)
    assert sorted(map(tuple, mine[["lhs", "op", "rhs"]].values)) == sorted(map(tuple, expected[["lhs", "op", "rhs"]].values))
    joined = mine.merge(expected, on=["lhs", "op", "rhs"], suffixes=("", "_r"))
    real = joined["mi_r"] > 1e-3
    # measured against lavaan: ULSMV mi 2.4e-5 absolute (1e-6 relative), theta 1.6e-4 absolute on mi of 26 (6e-6
    # relative), the rest below 1e-4. The estimates behind them stop where lavaan's nlminb stops (about 1e-5
    # relative), so that is the agreement possible; the derivatives here are central differences (1e-10).
    # Fixed-value rows reach mi of 1354: 2.6e-3 absolute there.
    tolerance = {"mi": 3e-3, "mi.scaled": 2e-3, "epc": 1e-4, "sepc.all": 1e-4, "ncp": 1e-4, "power": 1e-5}
    for column, tol in tolerance.items():
        np.testing.assert_allclose(joined.loc[real, column], joined.loc[real, column + "_r"], rtol=2e-5, atol=tol,
                                   equal_nan=True, err_msg=f"{case} {column}")
    assert (joined.loc[real, "decision"] == joined.loc[real, "decision_r"].fillna("")).all()
    # the rows of the model's own parameters are numerical zeros with mi.scaled NA
    noise = ~real
    assert joined.loc[noise, "mi"].abs().max() < 1e-6 and joined.loc[noise, "mi_r"].abs().max() < 1e-6


# Mathematically equal mi (E =~ N1 and N2 ~~ N3 in the theta and std_lv models, E1 ~*~ E1 and E =~ E1 in the fixed
# one) differ by 1e-5 to 1e-3 numerically on both sides, so their order is lavaan's noise: only a case without such
# ties is pinned.
@pytest.mark.parametrize("case", ["rc"])
def test_modification_indices_ties_are_in_lavaans_order(results, reference, case):
    expected = reference(f"cfa_review_{case}_mi")
    mine = results[case]["modification_indices"]
    top = expected[expected["mi"] > 1e-3]
    assert mine[["lhs", "op", "rhs"]].head(len(top)).values.tolist() == top[["lhs", "op", "rhs"]].values.tolist()
