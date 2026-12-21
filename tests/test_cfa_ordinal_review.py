"""Categorical cfa/report_cfa against rwf's report_cfa on lavaan (residual covariances, theta, std_lv, fixed values,
zero-based and binary items): shapes, parameters, standardized theta, factor scores, modification indices."""
import warnings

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
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=1e-4, atol=1e-6)  # measured: 3.1e-5 relative at most (ULSMV)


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
        np.testing.assert_allclose(joined.loc[real, column], joined.loc[real, column + "_r"], rtol=2e-6, atol=tol,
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


# ---------------------------------------------------------------------------------------------------------
# theta with a fixed or equal loading: lavaan lists the ~*~ rows (NA ones are dropped); category order of a factor
# ---------------------------------------------------------------------------------------------------------
SCALE_CASES = {
    "eq_t": ("F =~ x1 + a*x2 + a*x3 + x4 + x5 + x6", {}),
    "fix1_t": ("F =~ x1 + 1*x2 + x3 + x4 + x5 + x6", {}),
    "fixrc_t": ("F =~ x1 + 0.7*x2 + x3 + x4 + x5 + x6; x1 ~~ x3", {}),
    "slvfix_t": ("F =~ x1 + 0.7*x2 + x3 + x4 + x5 + x6", {"std_lv": True}),
    "eq2f_t": ("visual =~ x1 + a*x2 + b*x3; textual =~ x4 + a*x5 + b*x6", {}),
    "fixfirst_t": ("F =~ 0.8*x1 + x2 + x3 + x4 + x5 + x6", {})}


@pytest.mark.parametrize("case", list(SCALE_CASES))
def test_theta_scale_rows_of_modification_indices(reference, case):
    model, kwargs = SCALE_CASES[case]
    fit = cfa(model, reference("cfa_scale_data"), ordered=True, parameterization="theta", **kwargs)
    mine = fit.modification_indices()
    expected = reference(f"cfa_scale_{case}_mi")
    scale = lambda table: sorted(table.loc[table["op"] == "~*~", "lhs"])
    assert scale(mine) == scale(expected)  # eq_t: x2 and x3; a fixed marker alone (fixfirst_t): none
    assert len(mine) == len(expected)
    assert sorted(map(tuple, mine[["lhs", "op", "rhs"]].values)) == sorted(map(tuple, expected[["lhs", "op", "rhs"]].values))
    joined = mine.merge(expected, on=["lhs", "op", "rhs"], suffixes=("", "_r"))
    real = joined["mi_r"] > 1e-3
    # measured: mi 2.9e-4, mi.scaled 3.0e-4, epc 1.7e-5 absolute at most (the estimates stop with lavaan's nlminb)
    for column, tol in {"mi": 1e-3, "mi.scaled": 1e-3, "epc": 1e-4, "sepc.all": 1e-4}.items():
        np.testing.assert_allclose(joined.loc[real, column], joined.loc[real, column + "_r"], rtol=2e-5, atol=tol,
                                   equal_nan=True, err_msg=f"{case} {column}")


def _factor_frame(reference, levels):
    data = reference("cfa_scale_factor_data")
    return pd.DataFrame({c: pd.Categorical(data[c], categories=levels, ordered=True) for c in data.columns})


def _thresholds(fit):
    table = fit.parameter_estimates()
    rows = table[table["op"] == "|"]
    return pd.Series(rows["est"].to_numpy(float), index=(rows["lhs"] + "|" + rows["rhs"]).tolist())


MODEL_E = "E =~ E1 + E2 + E3 + E4 + E5"
LABELS = ["zz_low", "y", "x", "w", "v"]  # their alphabetical order is the reverse of their meaning


@pytest.mark.parametrize("levels, file", [(LABELS, "cfa_scale_factor_asc_thresholds"),
                                           (LABELS[::-1], "cfa_scale_factor_rev_thresholds")])
def test_category_order_of_a_factor_is_its_levels_not_the_sorted_labels(reference, levels, file):
    fit = cfa(MODEL_E, _factor_frame(reference, levels), ordered=True)
    expected = reference(file)
    expected = expected[expected["name"].str.contains(r"\|")].set_index("name")["value"]
    mine = _thresholds(fit)
    assert sorted(mine.index) == sorted(expected.index)
    np.testing.assert_allclose(mine[expected.index].to_numpy(), expected.to_numpy(), atol=1e-6)


def test_ordered_factor_columns_are_ordinal_without_ordered_as_in_lavaan(reference):
    frame = _factor_frame(reference, LABELS)
    auto = cfa(MODEL_E, frame)  # lavaan: ordered factors are ordered variables by themselves
    explicit = cfa(MODEL_E, frame, ordered=True)
    assert auto.estimator == "WLSMV"
    pd.testing.assert_frame_equal(auto.parameter_estimates(), explicit.parameter_estimates())
    assert not any(line.startswith("ordered") or ",ordered=" in line for line in auto.r_call)  # lavaan's call has no ordered
    asc = reference("cfa_scale_factor_asc_parameters")
    np.testing.assert_allclose(auto.parameter_estimates()["est"].to_numpy(float), asc["est"].to_numpy(float), atol=1e-6)
    unordered = frame.copy()
    unordered["E1"] = unordered["E1"].cat.as_unordered()
    with pytest.raises(ValueError, match="unordered factor.*E1"):  # lavaan: unordered factor(s) detected
        cfa(MODEL_E, unordered)
    mixed = frame.copy()
    mixed["E2"] = pd.to_numeric(mixed["E2"].cat.codes)
    with pytest.raises(NotImplementedError, match="mixed"):
        cfa(MODEL_E, mixed)


def test_heywood_case_gives_nan_scores_as_lavaan(reference):
    data = reference("cfa_scale_data")
    fit = cfa("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; x1 ~~ x2", data, ordered=True)
    with pytest.warns(UserWarning, match="negative residual variance"):
        scores = fit.predict()
    expected = reference("cfa_scale_heywood_predict")
    assert expected.isna().all().all() and scores.isna().all().all()
    assert scores.columns.tolist() == expected.columns.tolist() and len(scores) == len(expected)


# A chain of three correlated indicators is scored by lavaan's GHK integration, which is not ported: predict raises,
# report_cfa keeps the other nine components and warns.
def test_chain_of_residual_covariances_in_report_cfa(reference):
    data = reference("cfa_scale_data")
    fit = cfa("F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ x2; x2 ~~ x3", data, ordered=True)
    with pytest.raises(NotImplementedError, match="GHK"):
        fit.predict()
    with pytest.warns(UserWarning, match="factor scores are not computed"):
        result = report_cfa(fit)
    assert len(result) == 10 and len(result["parameters"]) > 0 and len(result["modification_indices"]) > 0
    assert result["predict"].shape == (len(data), 6)  # the data columns only
    # two separate pairs are not a chain: scores are computed
    pairs = cfa("F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ x2; x3 ~~ x4", data, ordered=True)
    assert pairs.predict().shape == (len(data), 1) and not pairs.predict().isna().any().any()


def test_report_cfa_excel_writes_the_op_column_as_text(reference, tmp_path):
    import openpyxl
    fit = cfa(MODEL_E, reference("cfa_scale_factor_data").replace(dict(zip(LABELS, range(1, 6)))), ordered=True)
    report_cfa(fit, file=str(tmp_path / "ops"))
    sheet = openpyxl.load_workbook(tmp_path / "ops.xlsx")["Parameters"]
    cells = [c for row in sheet.iter_rows() for c in row if c.value == "=~"]
    assert cells and all(c.data_type == "s" for c in cells)  # a formula cell shows Err:510 in a spreadsheet


@pytest.mark.parametrize("estimator, error, text", [
    ("foo", ValueError, 'invalid value in estimator option: "foo"'),
    ("WLSM", NotImplementedError, "not ported"), ("DWLS", NotImplementedError, "not ported"),
    ("WLS", NotImplementedError, "not ported"), ("ULS", NotImplementedError, "not ported"),
    ("ULSM", NotImplementedError, "not ported"), ("ML", ValueError, "not supported for ordered data"),
    ("MLR", ValueError, "not supported for ordered data"), ("GLS", ValueError, "not supported for ordered data")])
def test_estimator_validation_with_ordered(reference, estimator, error, text):
    data = reference("cfa_scale_data")
    with pytest.raises(error, match=text):
        cfa("F =~ x1 + x2 + x3", data, ordered=True, estimator=estimator)
    assert cfa("F =~ x1 + x2 + x3", data, ordered=True, estimator="default").estimator == "WLSMV"
    assert cfa("F =~ x1 + x2 + x3", data, ordered=True, estimator="ulsmv").estimator == "ULSMV"


def test_estimator_validation_on_continuous_data(reference):
    data = reference("cfa_scale_data").astype(float)
    with pytest.raises(ValueError, match='invalid value in estimator option: "foo"'):
        cfa("F =~ x1 + x2 + x3", data, estimator="foo")
    for name in ["WLSMV", "WLSM", "DWLS"]:  # lavaan stops: categorical data only
        with pytest.raises(ValueError, match="categorical data only"):
            cfa("F =~ x1 + x2 + x3", data, estimator=name)
    for name in ["WLS", "ULS", "ULSM", "ULSMV", "MLR", "GLS"]:  # lavaan fits these; not ported
        with pytest.raises(NotImplementedError, match="not ported"):
            cfa("F =~ x1 + x2 + x3", data, estimator=name)
    cfa("F =~ x1 + x2 + x3", data, estimator="default")  # lavaan: ML


def test_missing_validation_follows_lavaan(reference):
    data = reference("cfa_scale_data")
    model = "F =~ x1 + x2 + x3"
    for ordered in (True, None):
        for value in ["pairwise", "available.cases"]:
            with pytest.raises(NotImplementedError, match="not ported"):
                cfa(model, data.astype(float) if ordered is None else data, ordered=ordered, missing=value)
        with pytest.raises(ValueError, match='invalid value in missing option: "foo"'):
            cfa(model, data, ordered=ordered, missing="foo")
    for value in ["two.stage", "robust.two.stage", "ml.x"]:
        with pytest.raises(ValueError, match="not available in the categorical"):
            cfa(model, data, ordered=True, missing=value)
        with pytest.raises(NotImplementedError, match="not ported"):  # valid on continuous data in lavaan
            cfa(model, data.astype(float), missing=value)
    # continuous data: "default" is listwise, "fiml" and "direct" are "ml"
    plain = cfa(model, data.astype(float)).parameter_estimates()
    pd.testing.assert_frame_equal(cfa(model, data.astype(float), missing="default").parameter_estimates(), plain)
    assert cfa(model, data.astype(float), missing="FIML").missing == "ml"


def test_other_argument_validation_follows_lavaan(reference):
    data = reference("cfa_scale_data")
    model = "F =~ x1 + x2 + x3"
    base = cfa(model, data, ordered=True, parameterization="theta").parameter_estimates()
    pd.testing.assert_frame_equal(cfa(model, data, ordered=True, parameterization="Theta").parameter_estimates(), base)
    with pytest.raises(ValueError, match='invalid value in parameterization option: "foo"'):
        cfa(model, data, ordered=True, parameterization="foo")
    ref = cfa(model, data, ordered=["x1", "x2", "x3"]).parameter_estimates()
    for kinds in (pd.Series(["x1", "x2", "x3"]), (n for n in ["x1", "x2", "x3"]), {"x1": 0, "x2": 0, "x3": 0}.keys(),
                  np.array(["x1", "x2", "x3"]), np.True_):
        pd.testing.assert_frame_equal(cfa(model, data, ordered=kinds).parameter_estimates(), ref)
    with pytest.raises(ValueError, match="Model syntax is empty"):
        cfa("", data)
    flat = data.astype(float).assign(x1=1.0)
    with pytest.raises(ValueError, match="no values .* or no variance"):
        cfa(model, flat)
    with pytest.raises(TypeError, match="DataFrame"):
        cfa(model, data.to_numpy().astype(float))
