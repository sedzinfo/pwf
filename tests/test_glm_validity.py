import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf import glm_validity

# Same dimensions as efa_dimensions in tests/reference/make_reference.R
ITEMS = [f"E{i}" for i in range(1, 11)] + [f"N{i}" for i in range(1, 11)]
REVERSE = ["E2", "E4", "E6", "E8", "E10", "N2", "N4"]
TEXT_COLUMNS = ["dimension", "variable", "index", "index_cfa"]
MODEL_4_COLUMNS = ["unstandardized", "standardized", "index_cfa", "fit_CFA"]
MODEL_5_COLUMNS = ["unstandardized_RI", "RI_u", "standardized_RI", "RI_s", "fit_CFA_RI"]


def _compute(directory):
    dimensions = pd.DataFrame({"dimension": [i[0] for i in ITEMS], "subquestion_text": ITEMS,
                               "key": [1 if i in REVERSE else -1 for i in ITEMS]})
    file = directory / "efa_cfa.xlsx"
    out = glm_validity.compute_efa_cfa(dimensions, _load_reference("efa_cfa_data"), filename=str(file))
    out["file"] = file
    return out


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return _compute(tmp_path_factory.mktemp("efa_cfa"))


def test_efa_cfa_models(result, reference):
    expected = reference("compute_efa_cfa_models")
    got = result["efa_cfa_models"]
    assert list(got.columns) == list(expected.columns)
    for column in expected.columns:
        if column in TEXT_COLUMNS:
            assert got[column].astype(str).tolist() == expected[column].astype(str).tolist(), column
        else:
            # EFA loadings are rounded to 2 decimals as in rwf; CFA values agree to optimizer tolerance
            np.testing.assert_allclose(got[column].to_numpy(float), expected[column].to_numpy(float), atol=2e-4,
                                       err_msg=column)


def test_cfa_scores_and_coefficients(result, reference):
    np.testing.assert_allclose(result["cfa_scores"].to_numpy(), reference("compute_efa_cfa_scores").to_numpy(),
                               atol=5e-5)
    expected = reference("compute_efa_cfa_coefficients")
    got = result["cfa_coefficients"]
    assert got[["dimension", "q"]].values.tolist() == expected[["dimension", "q"]].values.tolist()
    np.testing.assert_allclose(got.iloc[:, 2:].to_numpy(float), expected.iloc[:, 2:].to_numpy(float), atol=5e-5)


def test_workbook(result):
    sheets = list(pd.read_excel(result["file"], sheet_name=None))
    assert sheets == ["critical", "CFA_Modification_Indexes", "EFA1F_Residuals", "CFA_Coefficients",
                      "CFA_RI_Coefficients", "used_items", "used_items_item_correlation", "used_items_mean_score",
                      "used_items_cfa_score"]


def test_input_checks():
    with pytest.raises(ValueError, match="missing the column"):
        glm_validity.compute_efa_cfa(pd.DataFrame({"dimension": ["A"]}), pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError, match="key must be"):
        glm_validity.compute_efa_cfa(pd.DataFrame({"dimension": ["A"], "subquestion_text": ["x"], "key": [2]}),
                                     pd.DataFrame({"x": [1, 2]}))


def test_workbook_rows_as_rwf(result):
    # each modification index row keeps its dimension (the index of fit.modification_indices() is lavaan's row
    # numbers, so the rows must be lined up by position), and the item correlations keep R's melt row numbers
    sheets = pd.read_excel(result["file"], sheet_name=None)
    modification = sheets["CFA_Modification_Indexes"]
    assert modification[["dimension", "lhs", "op", "rhs", "mi"]].notna().all().all()
    assert len(modification) == 13
    correlations = sheets["used_items_item_correlation"]
    assert correlations.iloc[:3, 0].tolist() == [338, 319, 213]


def _change_cfa_of_e(monkeypatch, change):
    """glm_validity.cfa, with the CFAs of dimension E passed through change(model, fit), as rwf's tests mock
    lavaan::cfa."""
    real = glm_validity.cfa

    def mocked(model, *args, **kwargs):
        fit = lambda: real(model, *args, **kwargs)  # noqa: E731
        return change(model, fit) if model.startswith("E =~") else fit()

    monkeypatch.setattr(glm_validity, "cfa", mocked)


def test_model_5_that_does_not_converge_keeps_model_4(result, tmp_path, monkeypatch, capsys):
    """rwf: when Model 5 (the model with the random intercept factor RI) of E does not converge, only its columns of
    E are NA; Model 4 of E is kept as it is when Model 5 converges."""
    reference = result["efa_cfa_models"]
    e = reference["dimension"] == "E"
    assert reference.loc[e & reference["variable"].notna(), "standardized_RI"].notna().all()

    def not_converged(model, fit):
        fitted = fit()
        if "RI =~" in model:
            fitted.converged = False  # rwf's test stops lavaan after one iteration
        return fitted

    _change_cfa_of_e(monkeypatch, not_converged)
    run = _compute(tmp_path)
    assert "Model 5 (random intercept) of E is left out: it did not converge" in capsys.readouterr().out
    got = run["efa_cfa_models"]
    pd.testing.assert_frame_equal(got.loc[e, MODEL_4_COLUMNS], reference.loc[e, MODEL_4_COLUMNS])
    assert got.loc[e, MODEL_5_COLUMNS].isna().all().all()
    pd.testing.assert_frame_equal(got.loc[~e], reference.loc[~e])
    pd.testing.assert_frame_equal(run["cfa_scores"], result["cfa_scores"])
    pd.testing.assert_frame_equal(run["cfa_coefficients"], result["cfa_coefficients"])
    assert pd.read_excel(run["file"], sheet_name="CFA_RI_Coefficients")["dimension"].unique().tolist() == ["N"]


def test_model_4_that_fails_leaves_out_the_whole_cfa(result, tmp_path, monkeypatch, capsys):
    def fail(model, fit):
        if "RI =~" not in model:
            raise RuntimeError("Model 4 failed")
        return fit()

    _change_cfa_of_e(monkeypatch, fail)
    run = _compute(tmp_path)
    assert "Skipping the CFA of E due to an error: Model 4 failed" in capsys.readouterr().out
    got, reference = run["efa_cfa_models"], result["efa_cfa_models"]
    e = reference["dimension"] == "E"
    assert got.loc[e, MODEL_4_COLUMNS + MODEL_5_COLUMNS].isna().all().all()
    assert list(run["cfa_scores"].columns) == ["N"]
    pd.testing.assert_frame_equal(got.loc[~e], reference.loc[~e])
