import re
import warnings
import zipfile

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


def test_example_matches_rwf(tmp_path, monkeypatch):
    """rwf's example (the 50 items of df_ocean, 0 as NA, the first 2000 rows; R 4.6.2): the first
    rows of efa_cfa_models and round(cor(cfa_scores, use = "pairwise.complete.obs"), 2)."""
    import doctest
    monkeypatch.chdir(tmp_path)
    from pwf.datasets import load_dataset
    namespace = {**vars(glm_validity), "df_ocean": load_dataset("ocean")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for example in doctest.DocTestParser().get_examples(glm_validity.compute_efa_cfa.__doc__):
            exec(compile(example.source, "compute_efa_cfa", "exec"), namespace)
    models = namespace["result"]["efa_cfa_models"]
    assert models["variable"].head(5).tolist() == ["A4", "A9", "A7", "A5", "A8"]
    np.testing.assert_array_equal(models["F1"].head(5), [0.79, 0.73, -0.66, -0.65, 0.60])
    np.testing.assert_array_equal(models["P3F2"].head(6), [-0.04, 0.02, 0.89, 0.52, -0.23, 0.05])
    corr = namespace["result"]["cfa_scores"].corr().round(2)
    np.testing.assert_array_equal(corr.to_numpy(), [[1.00, -0.13, -0.35, 0.06, -0.15],
                                                    [-0.13, 1.00, 0.15, -0.32, 0.10],
                                                    [-0.35, 0.15, 1.00, -0.27, 0.20],
                                                    [0.06, -0.32, -0.27, 1.00, -0.11],
                                                    [-0.15, 0.10, 0.20, -0.11, 1.00]])
    assert list(tmp_path.iterdir()) == []


def test_efa_cfa_models(result, reference):
    expected = reference("compute_efa_cfa_models")
    got = result["efa_cfa_models"]
    assert list(got.columns) == list(expected.columns)
    for column in expected.columns:
        if column in TEXT_COLUMNS:
            assert got[column].astype(str).tolist() == expected[column].astype(str).tolist(), column
        else:
            # EFA loadings are rounded to 2 decimals as in rwf; CFA values agree to optimizer tolerance.
            # psych's random starts take R's random numbers, which neither the R reference (made after
            # other sections) nor this test sets: a loading at a rounding boundary can move by 0.01
            rounded = re.fullmatch(r"[SP]?\d?F\d", column) is not None
            np.testing.assert_allclose(got[column].to_numpy(float), expected[column].to_numpy(float),
                                       atol=0.0100001 if rounded else 2e-4, err_msg=column)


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


def test_three_item_dimension_has_no_rmsea_as_rwf(tmp_path, capsys):
    # a one-factor EFA of 3 items has 0 degrees of freedom: psych gives no RMSEA, rwf writes NA
    # for it, its limits and confidence level, and still reports RMS and CFI (values from
    # rwf::compute_efa_cfa)
    dimensions = pd.DataFrame({"dimension": [i[0] for i in ITEMS], "subquestion_text": ITEMS,
                               "key": [1 if i in REVERSE else -1 for i in ITEMS]})
    dimensions.loc[dimensions["subquestion_text"].isin(["N1", "N2", "N3"]), "dimension"] = "A"
    data = _load_reference("efa_cfa_data").iloc[:150].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = glm_validity.compute_efa_cfa(dimensions, data, filename=str(tmp_path / "three.xlsx"))
    models = out["efa_cfa_models"]
    fit = models.loc[models["dimension"] == "A"].drop_duplicates("index", keep="last")
    fit = fit.set_index("index")["f1_v"]
    assert fit[["RMSEA", "RMSEA.CI.LOWER", "RMSEA.CI.UPPER", "RMSEA_CONF", "TLI"]].isna().all()
    np.testing.assert_allclose(fit[["RMS", "CFI"]].to_numpy(float), [2.248944e-10, 1], atol=1e-6)


def test_dimensions_in_r_collation_order(tmp_path, capsys):
    # R's order() collates text by the locale (A, b big, c, Zed), not by code point
    # (A, Zed, b big, c)
    dimensions = pd.DataFrame({"dimension": ["b big"] * 5 + ["A"] * 5 + ["c"] * 5 + ["Zed"] * 5,
                               "subquestion_text": ITEMS,
                               "key": [1 if i in REVERSE else -1 for i in ITEMS]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = glm_validity.compute_efa_cfa(dimensions, _load_reference("efa_cfa_data"),
                                           filename=str(tmp_path / "order.xlsx"))
    assert out["efa_cfa_models"]["dimension"].unique().tolist() == ["A", "b big", "c", "Zed"]
    assert list(out["cfa_scores"].columns) == ["A", "b big", "c", "Zed"]


def test_factor_dimensions_in_the_order_of_their_levels_as_rwf(tmp_path, capsys):
    # R's order() sorts a factor by its levels: factor(dimension, levels = c("N", "E")) gives N, E
    # (rwf::compute_efa_cfa on rows 1-200)
    dimensions = pd.DataFrame({"dimension": pd.Categorical([i[0] for i in ITEMS],
                                                           categories=["N", "E"]),
                               "subquestion_text": ITEMS,
                               "key": [1 if i in REVERSE else -1 for i in ITEMS]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = glm_validity.compute_efa_cfa(dimensions, _load_reference("efa_cfa_data").iloc[:200],
                                           filename=str(tmp_path / "levels.xlsx"))
    assert out["efa_cfa_models"]["dimension"].unique().tolist() == ["N", "E"]
    assert list(out["cfa_scores"].columns) == ["N", "E"]
    assert out["cfa_coefficients"]["dimension"].unique().tolist() == ["N", "E"]


def test_correlation_sheets_have_conditional_formatting_as_rwf(result):
    # rwf writes used_items, used_items_mean_score and used_items_cfa_score with
    # conditional_formatting = TRUE
    with zipfile.ZipFile(result["file"]) as archive:
        for n in [6, 8, 9]:
            sheet = archive.read(f"xl/worksheets/sheet{n}.xml")
            assert sheet.count(b"<conditionalFormatting") == 1, n


def test_warnings_of_a_cfa_are_shown_as_rwf(result, tmp_path, monkeypatch, capsys):
    """rwf shows each lavaan warning of a CFA as 'Warning in the CFA of <dimension>: ...', its
    spaces collapsed: with lavaan::cfa traced to warn for E, R prints it twice (Models 4 and 5)."""
    def warn(model, fit):
        warnings.warn("some estimated lv   variances\n are negative")
        return fit()

    _change_cfa_of_e(monkeypatch, warn)
    _compute(tmp_path)
    out = capsys.readouterr().out
    assert out.count("Warning in the CFA of E: some estimated lv variances are negative") == 2
    assert "Warning in the CFA of N" not in out
