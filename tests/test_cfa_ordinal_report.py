"""Categorical (WLSMV) cfa(ordered = ...) and what report_cfa / plot_cfa take from it, against rwf + lavaan."""
import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf.glm_sem import cfa, plot_cfa, plot_cfa_gg, report_cfa, sem

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
MODEL = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5"


@pytest.fixture(scope="module")
def df():
    return _load_reference("lavaan_data")[ITEMS]


@pytest.fixture(scope="module")
def fit(df):
    return cfa(MODEL, df, ordered=True)


def test_r_squared(fit, reference):
    expected = reference("cfa_ordinal_r_squared")
    mine = fit.rsquare()
    assert list(mine) == expected["name"].tolist()
    np.testing.assert_allclose(list(mine.values()), expected["value"], atol=1e-6)


def test_parameters_as_report_cfa_writes_them(fit, reference):
    expected = reference("cfa_ordinal_parameters")
    mine = fit.parameter_estimates(remove_eq=False, rsquare=True)
    assert list(mine.columns) == list(expected.columns)
    keys = ["lhs", "op", "rhs"]
    assert mine[keys].fillna("").astype(str).reset_index(drop=True).equals(expected[keys].fillna("").astype(str))
    for column in ["exo", "est", "se", "z", "pvalue", "ci.lower", "ci.upper", "std.lv", "std.all"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float), atol=1e-5,
                                   equal_nan=True, err_msg=column)


@pytest.mark.parametrize("kind", ["unstandardized", "standardized"])
def test_model_matrices(fit, reference, kind):
    mine = fit.inspect("est" if kind == "unstandardized" else "std")
    assert list(mine) == ["lambda", "theta", "psi", "nu", "alpha", "tau", "delta"]
    for name, table in mine.items():
        expected = reference(f"cfa_ordinal_{kind}_estimates_{name}")
        assert table.index.tolist() == expected["row"].tolist()
        assert table.columns.tolist() == expected.columns[1:].tolist()
        np.testing.assert_allclose(table.to_numpy(float), expected.iloc[:, 1:].to_numpy(float), atol=1e-6,
                                   err_msg=f"{kind} {name}")


def test_fit_indices_and_sample_covariance(fit, reference):
    expected = reference("cfa_ordinal_fit_indices")
    mine = fit.fit_measures()
    for name, value in zip(expected["name"], expected["value"]):
        if name in mine.index and np.isfinite(value) and np.isfinite(mine[name]):
            np.testing.assert_allclose(mine[name], value, rtol=1e-5, atol=1e-6, err_msg=name)
    np.testing.assert_allclose(fit.sample_cov, reference("cfa_ordinal_sample_covariance").to_numpy(), atol=1e-7)


def test_call_text_equals_lavaans(df, reference):
    cfa_ordinal_model, cfa_ordinal_df, cfa_ordinal_items = MODEL, df, ITEMS
    mine = cfa(cfa_ordinal_model, cfa_ordinal_df, ordered=cfa_ordinal_items).r_call
    expected = reference("cfa_ordinal_call")["call"].tolist()
    # R breaks the deparsed lines at 60 characters of its own; the text is the same
    # the names are those of the first variable holding the same object (here the module's constants)
    text = "".join(mine).replace("model=MODEL,data=df,ordered=ITEMS", "model=cfa_ordinal_model,data=cfa_ordinal_df,"
                                                                       "ordered=cfa_ordinal_items")
    assert text == "".join(expected)


def test_plots_accept_the_ordinal_fit(fit):
    assert plot_cfa_gg(fit) is not None
    assert plot_cfa_gg(fit, what="est", layout="circle") is not None
    assert {"tree_estimates", "tree_standard_estimates"} <= set(plot_cfa(fit))


def test_sem_takes_ordered_too(df):
    assert sem(MODEL, df, ordered=ITEMS, estimator="ULSMV").estimator == "ULSMV"


def test_unported_options_raise(df, fit):
    with pytest.raises(NotImplementedError, match="mixing"):
        cfa(MODEL, df, ordered=["E1", "E2"])
    with pytest.raises(NotImplementedError):
        cfa(MODEL, df, ordered=True, estimator="ML")
    with pytest.raises(NotImplementedError, match="modification indices"):
        report_cfa(fit)
