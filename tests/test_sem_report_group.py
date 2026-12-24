"""
rwf's report_cfa and plot_cfa of a multi-group fit (the scalar model over the two schools), against
the references sem_group_report_* and sem_group_plot_* of make_reference.R.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference, assert_matches_reference
from pwf import _sem
from pwf.glm_sem import plot_cfa, report_cfa

MODEL = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9"
ESTIMATE_TOL = 5e-5


def _reference(name):
    return _load_reference(name, keep_default_na=False, na_values=["NA"])


@pytest.fixture(scope="module")
def scalar_report():
    data = _load_reference("sem_group_data")
    fit = _sem.cfa(MODEL, data, group="school", group_equal=["loadings", "intercepts"])
    return fit, report_cfa(fit)


def test_report_group_frame(scalar_report):
    _, result = scalar_report
    assert_matches_reference(result["group"], _reference("sem_group_report_group"))


def test_report_r_squared_and_fit_indices(scalar_report):
    _, result = scalar_report
    expected = _reference("sem_group_report_r_squared").set_index("row")
    assert list(result["r_squared"].columns) == list(expected.columns)  # r_squared.Grant.White
    assert result["r_squared"].index.tolist() == expected.index.tolist()
    np.testing.assert_allclose(result["r_squared"].to_numpy(), expected.to_numpy(),
                               rtol=ESTIMATE_TOL)
    fit = _reference("sem_group_report_fit_indices")
    assert result["fit_indices"].index.tolist() == fit["measure"].tolist()
    got = result["fit_indices"]["fit"].to_numpy(float)
    tolerance = np.where(fit["measure"] == "pvalue", 1e-3, ESTIMATE_TOL)
    for measure, g, e, t in zip(fit["measure"], got, fit["value"], tolerance):
        assert g == pytest.approx(e, rel=t, abs=1e-10), measure


def test_report_parameters(scalar_report):
    """parameterEstimates(rsquare = TRUE): both groups' rows, then the r2 rows of every group, with
    exo."""
    _, result = scalar_report
    expected = _reference("sem_group_report_parameters")
    tol = {c: (ESTIMATE_TOL, 5e-5)
           for c in ["est", "se", "ci.lower", "ci.upper", "std.lv", "std.all"]}
    tol["z"] = (ESTIMATE_TOL, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result["parameters"], expected, column_tol=tol)


def test_report_sample_covariance_and_predict(scalar_report):
    _, result = scalar_report
    expected = _reference("sem_group_report_sample_covariance").drop(columns="row")
    assert_matches_reference(result["sample_covariance"], expected, rtol=1e-12)
    expected = _reference("sem_group_report_predict")
    # V1, ..., V9 and the factor scores
    assert list(result["predict"].columns) == list(expected.columns)
    np.testing.assert_allclose(result["predict"].to_numpy(float), expected.to_numpy(float),
                               atol=5e-5)


def test_report_estimates_and_call(scalar_report):
    _, result = scalar_report
    groups = _reference("sem_group_report_estimate_groups")
    assert list(result["unstandardized_estimates"]) == groups["group"].tolist()
    names = [" ".join(m) for m in result["standardized_estimates"].values()]
    assert names == groups["matrices"].tolist()
    lam = _reference("sem_group_report_est_lambda_1").set_index("row")
    lambda_1 = result["unstandardized_estimates"]["Pasteur"]["lambda"]
    np.testing.assert_allclose(lambda_1.to_numpy(), lam.to_numpy(), rtol=ESTIMATE_TOL, atol=1e-10)
    nu = _reference("sem_group_report_std_nu_2").set_index("row")
    nu_2 = result["standardized_estimates"]["Grant-White"]["nu"]
    np.testing.assert_allclose(nu_2.to_numpy(), nu.to_numpy(), rtol=ESTIMATE_TOL)
    expected = "".join(_reference("sem_group_report_call")["call"])
    got = "".join(result["call"]["call"])
    assert got[got.index("group="):] == expected[expected.index("group="):]


def test_report_modification_indices(scalar_report):
    """rwf's power variant with block, group and level; the informative rows by parameter and
    group."""
    _, result = scalar_report
    expected = _reference("sem_group_report_modification_indices")
    got = result["modification_indices"]
    assert list(got.columns) == list(expected.columns)
    assert len(got) == len(expected)
    assert got["mi"].is_monotonic_decreasing
    keys = ["lhs", "op", "rhs", "group"]
    want = expected[expected["mi"] > 1e-4].sort_values(keys).reset_index(drop=True)
    got = got[got["mi"] > 1e-4].sort_values(keys).reset_index(drop=True)
    tol = {c: (3e-3, 1e-3) for c in ["mi", "epc", "sepc.all", "ncp", "power"]}
    assert_matches_reference(got, want, column_tol=tol)


def test_plot_cfa_of_a_multi_group_fit(scalar_report, capsys):
    """Every group's edges are drawn at the same places (rwf's stacked parameterEstimates); "eq"
    works."""
    fit, _ = scalar_report
    plots = plot_cfa(fit)
    capsys.readouterr()
    assert list(plots) == _reference("sem_group_plot_keys")["key"].tolist()
    expected = _reference("sem_group_plot_layers")
    for key, rows in expected.groupby("key", sort=False):
        layers = plots[key].layers
        got = [len(layer._data) for layer in layers]
        # pwf draws the covariance arcs as paths (layer 7): count the arcs, not the points
        got[6] = layers[6]._data["arc_id"].nunique()
        assert got == rows["rows"].tolist(), key


def test_plot_cfa_of_a_fit_without_labels_has_six_diagrams(capsys):
    data = _load_reference("sem_group_data")
    plots = plot_cfa(_sem.cfa(MODEL, data, group="school"))
    capsys.readouterr()
    assert len(plots) == 6 and not any("equality" in key for key in plots)
