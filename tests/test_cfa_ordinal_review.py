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
    # measured: 3.1e-5 relative at most (ULSMV); the p values lavaan gives as 0 are about 1e-28 here
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=4e-5, atol=1e-12)


@pytest.mark.parametrize("case", list(CASES))
def test_parameters_include_std_all(results, reference, case):
    expected = reference(f"cfa_review_{case}_parameters")
    mine = results[case]["parameters"]
    assert list(mine.columns) == list(expected.columns)
    for column in ["est", "std.lv", "std.all"]:
        # measured: 4e-5 absolute at most (theta est), the others below 1.5e-5
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=1e-6, atol=5e-5, equal_nan=True, err_msg=column)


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
    # measured: theta 1.6e-5, rc_theta 6e-6, std_lv 1.6e-6, the others 1.4e-6 at most
    np.testing.assert_allclose(mine.to_numpy(float), expected.to_numpy(float), atol=2e-5)


@pytest.mark.parametrize("case", list(CASES))
def test_modification_indices_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_review_{case}_mi")
    mine = results[case]["modification_indices"]
    assert list(mine.columns) == list(expected.columns)
    assert sorted(map(tuple, mine[["lhs", "op", "rhs"]].values)) == sorted(map(tuple, expected[["lhs", "op", "rhs"]].values))
    joined = mine.merge(expected, on=["lhs", "op", "rhs"], suffixes=("", "_r"))
    real = joined["mi_r"] > 1e-3
    # measured against lavaan (relative, absolute): mi and mi.scaled 3.4e-4 and 2.6e-4 (theta),
    # 1.4e-4 and 2.6e-3 (the fixed-value rows, mi up to 1354); epc and sepc.all 1.7e-4 and 1.9e-5;
    # ncp 8.6e-6 and 1e-4; power 4.3e-6 and 2.3e-6. The estimates behind them stop where lavaan's
    # nlminb stops (about 1e-5 relative), so that is the agreement possible; the derivatives here
    # are central differences (1e-10).
    tolerance = {"mi": (4e-4, 1e-5), "mi.scaled": (4e-4, 1e-5), "epc": (2e-4, 1e-6),
                 "sepc.all": (2e-4, 1e-6), "ncp": (1e-5, 1e-6), "power": (5e-6, 1e-7)}
    for column, (rtol, atol) in tolerance.items():
        np.testing.assert_allclose(joined.loc[real, column], joined.loc[real, column + "_r"],
                                   rtol=rtol, atol=atol, equal_nan=True, err_msg=f"{case} {column}")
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
    # measured: mi and mi.scaled 2.6e-4 relative and 3.0e-4 absolute, epc and sepc.all 1.3e-4 and
    # 1.7e-5 at most (the estimates stop with lavaan's nlminb)
    for column in ["mi", "mi.scaled", "epc", "sepc.all"]:
        np.testing.assert_allclose(joined.loc[real, column], joined.loc[real, column + "_r"],
                                   rtol=3e-4, atol=1e-6, equal_nan=True, err_msg=f"{case} {column}")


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
    # an unused level stops lavaan when it finds the ordered factors itself; ordered = TRUE drops
    # the level (R: table(E1) is 138 117 117 78 50; lavaan lists the frequencies in level order)
    unused = _factor_frame(reference, ["none"] + LABELS)
    with pytest.raises(ValueError, match=r"categories of variable `E1' are empty in group 1; "
                                         r"frequencies are \[0, 138, 117, 117, 78, 50\]"):
        cfa(MODEL_E, unused)
    pd.testing.assert_frame_equal(cfa(MODEL_E, unused, ordered=True).parameter_estimates(),
                                  explicit.parameter_estimates())


def test_category_emptied_by_the_listwise_deletion_stops_as_lavaan(reference):
    # ordered = TRUE makes the factors before lavaan deletes the incomplete cases: E1 = 5 only
    # where E2 is missing leaves an empty category (R's message, with numbers or factors)
    data = reference("lavaan_data")[[f"E{i}" for i in range(1, 6)]].astype(float)
    data.loc[data["E1"] == 5, "E2"] = np.nan
    text = (r"some categories of variable `E1' are empty in group 1; frequencies are "
            r"\[138, 117, 117, 78, 0\]")
    factors = data.apply(lambda c: pd.Categorical(c, categories=[1, 2, 3, 4, 5], ordered=True))
    for frame, kwargs in [(data, {"ordered": True}), (factors, {"ordered": True}), (factors, {})]:
        with pytest.raises(ValueError, match=text):
            cfa(MODEL_E, frame, **kwargs)


def test_heywood_case_gives_nan_scores_as_lavaan(reference):
    data = reference("cfa_scale_data")
    # lavaan's post-fit check warns about the negative residual variance
    with pytest.warns(UserWarning, match="some estimated ov variances are negative"):
        fit = cfa("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; x1 ~~ x2", data, ordered=True)
    with pytest.warns(UserWarning, match="negative residual variance"):
        scores = fit.predict()
    expected = reference("cfa_scale_heywood_predict")
    assert expected.isna().all().all() and scores.isna().all().all()
    assert scores.columns.tolist() == expected.columns.tolist() and len(scores) == len(expected)


# Indicators joined by residual covariances are scored together, as lavaan's
# lav_predict_theta_blocks: three or more by lavaan's GHK integration on its fixed lattice (no
# random numbers), two by the bivariate normal probability.
CHAIN = "F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ x2; x2 ~~ x3"
CHAINS = {"chain": (CHAIN, {}), "chain_t": (CHAIN, {"parameterization": "theta"}),
          "chain4": (CHAIN + "; x3 ~~ x4", {}),
          "pairs": ("F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ x2; x3 ~~ x4", {})}


@pytest.mark.parametrize("case", list(CHAINS))
def test_chain_of_residual_covariances_is_scored_by_ghk_as_lavaan(reference, case):
    model, kwargs = CHAINS[case]
    data = reference("cfa_scale_data")
    fit = cfa(model, data, ordered=True, **kwargs)
    expected = reference(f"cfa_scale_{case}_predict")
    scores = fit.predict()
    assert scores.columns.tolist() == expected.columns.tolist()
    # measured: 2.4e-7 at most (the estimates and scores stop where lavaan's optimizers stop)
    np.testing.assert_allclose(scores.to_numpy(), expected.to_numpy(float), atol=1e-6)


def test_block_without_positive_definite_theta_is_scored_one_by_one_as_lavaan(reference):
    # x1 ~~ 0.9*x2 is more than the residual variances allow: lavaan warns, leaves the block out
    data = reference("cfa_scale_data")
    fit = cfa("F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ 0.9*x2; x2 ~~ x3", data, ordered=True)
    with pytest.warns(UserWarning, match="THETA is not positive definite"):
        scores = fit.predict()
    # measured: 1.5e-6 at most
    expected = reference("cfa_scale_npd_predict")
    np.testing.assert_allclose(scores.to_numpy(), expected.to_numpy(float), atol=3e-6)


def test_report_cfa_keeps_the_other_components_when_scores_are_not_ported(reference, monkeypatch):
    data = reference("cfa_scale_data")
    fit = cfa(CHAINS["chain"][0], data, ordered=True)
    result = report_cfa(fit)  # rwf returns all ten components, predict with the GHK scores
    assert len(result) == 10 and result["predict"].shape == (len(data), 7)
    expected = reference("cfa_scale_chain_predict")["F"]
    np.testing.assert_allclose(result["predict"]["F"], expected, atol=1e-6)

    def unported(self):
        raise NotImplementedError("not ported")
    monkeypatch.setattr(type(fit), "predict", unported)
    with pytest.warns(UserWarning, match="factor scores are not computed"):
        result = report_cfa(fit)
    assert len(result) == 10 and len(result["parameters"]) > 0 and len(result["modification_indices"]) > 0
    assert result["predict"].shape == (len(data), 6)  # the data columns only


def test_report_cfa_excel_writes_the_op_column_as_text(reference, tmp_path):
    import openpyxl
    fit = cfa(MODEL_E, reference("cfa_scale_factor_data").replace(dict(zip(LABELS, range(1, 6)))), ordered=True)
    report_cfa(fit, file=str(tmp_path / "ops"))
    sheet = openpyxl.load_workbook(tmp_path / "ops.xlsx")["Parameters"]
    cells = [c for row in sheet.iter_rows() for c in row if c.value == "=~"]
    assert cells and all(c.data_type == "s" for c in cells)  # a formula cell shows Err:510 in a spreadsheet


@pytest.mark.parametrize("estimator, error, text", [
    ("foo", ValueError, 'invalid value in estimator option: "foo"'),
    ("WLS", NotImplementedError, "not ported"),
    ("ML", ValueError, "not supported for ordered data"),
    ("MLR", ValueError, "not supported for ordered data"), ("GLS", ValueError, "not supported for ordered data")])
def test_estimator_validation_with_ordered(reference, estimator, error, text):
    data = reference("cfa_scale_data")
    with pytest.raises(error, match=text):
        cfa("F =~ x1 + x2 + x3", data, ordered=True, estimator=estimator)
    assert cfa("F =~ x1 + x2 + x3", data, ordered=True, estimator="default").estimator == "WLSMV"
    assert cfa("F =~ x1 + x2 + x3", data, ordered=True, estimator="ulsmv").estimator == "ULSMV"
    # WLSM, DWLS, ULS and ULSM fit (lavaan's numbers: test_variants_equal_lavaan); lavaan's call
    # keeps the text given
    for name in ["wlsm", "DWLS", "Uls", "ULSM"]:
        fit = cfa("F =~ x1 + x2 + x3 + x4", data, ordered=True, estimator=name)
        assert fit.estimator == name.upper() and f'estimator="{name}"' in "".join(fit.r_call)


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
    # lavaan's message names the option, not its alias (R: missing = "ml.x" not available ...)
    for value, name in [("fiml.x", "ml.x"), ("direct.x", "ml.x"), ("twostage", "two.stage"),
                        ("robust.twostage", "robust.two.stage")]:
        with pytest.raises(ValueError, match=f'missing = "{name}" is not available in the'):
            cfa(model, data, ordered=True, missing=value)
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


# the cases of cfa_syntax_cases in make_reference.R (section "CFA ORDINAL SYNTAX: ONE-GROUP MODIFIERS, RESTRICTED
# THRESHOLDS AND IGNORED VARIANCES")
SYNTAX_SIX = "F =~ x1 + x2 + x3 + x4 + x5 + x6"
SYNTAX_CASES = {
    "value": ("F =~ x1 + c(0.7)*x2 + x3 + x4 + x5 + x6", {}),
    "labels": ("F =~ x1 + c(a)*x2 + c(a)*x3 + x4 + x5 + x6", {}),
    "start": ("F =~ x1 + start(c(0.9))*x2 + x3 + x4 + x5 + x6", {}),
    "threshold": (SYNTAX_SIX + "; x1 | c(-0.6)*t1", {}),
    "equal_thresholds": (SYNTAX_SIX + "; x1 | a*t1; x2 | a*t1", {}),
    "constrained_thresholds": (SYNTAX_SIX + "; x1 | a*t1; x2 | b*t1; a == b", {}),
    "theta_threshold": (SYNTAX_SIX + "; x1 | -0.6*t1", {"parameterization": "theta"}),
    "dwls_threshold": (SYNTAX_SIX + "; x1 | -0.6*t1", {"estimator": "DWLS"}),
    "variances": (SYNTAX_SIX + "; x1 ~~ NA*x1; x2 ~~ x2", {}),
    "fixed_variance": (SYNTAX_SIX + "; x1 ~~ 0.5*x1", {}),
}


def _syntax_conditions(reference, case, stage):
    """lavaan's warnings (or error) of a case at the fit, at fitMeasures() or as an error, without "lavaan->f(): "."""
    conditions = reference("cfa_ordinal_syntax_conditions")
    rows = conditions[(conditions["case"] == case) & (conditions["stage"] == stage)]
    return rows["text"].str.replace(r"^lavaan->[^:]*: ", "", regex=True).tolist()


@pytest.mark.parametrize("case", list(SYNTAX_CASES))
def test_ordinal_syntax_matches_lavaan(reference, case):
    """c(...) modifiers of one group; thresholds that are fixed, equal or constrained give NA robust measures with
    lavaan's warning (also with DWLS, which has none); delta ignores the variances of ordered variables, warning."""
    model, options = SYNTAX_CASES[case]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = cfa(model, reference("cfa_scale_data"), ordered=True, **options)
    assert [str(w.message) for w in caught] == _syntax_conditions(reference, case, "fit")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        measures = fit.fit_measures()
    assert [str(w.message) for w in caught] == _syntax_conditions(reference, case, "measures")
    expected = reference("cfa_ordinal_syntax_parameters", keep_default_na=False, na_values=["NA"])
    expected = expected[expected["case"] == case].drop(columns="case").reset_index(drop=True)
    mine = fit.parameter_estimates()
    if "label" not in mine:  # lavaan's table has no label column when nothing is labeled (make_reference.R wrote "")
        mine = mine.assign(label="")
    keys = ["lhs", "op", "rhs", "label"]
    assert mine[keys].astype(str).values.tolist() == expected[keys].astype(str).values.tolist()
    for column in ["est", "se", "std.lv", "std.all"]:
        # measured: 1.3e-5 absolute at most (se), the standardized values 3.3e-6
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=1e-6, atol=5e-5, equal_nan=True, err_msg=column)
    expected_fit = reference("cfa_ordinal_syntax_fit")
    expected_fit = expected_fit[expected_fit["case"] == case]
    assert list(measures.index) == expected_fit["measure"].tolist()
    # measured: 1.5e-5 relative at most; the robust measures are NA on both sides when a threshold is restricted
    np.testing.assert_allclose(measures.to_numpy(float), expected_fit["value"].to_numpy(float), rtol=4e-5,
                               atol=1e-12, equal_nan=True)


def test_ordinal_syntax_cases_cover_the_reference(reference):
    assert list(dict.fromkeys(reference("cfa_ordinal_syntax_parameters")["case"])) == list(SYNTAX_CASES)


def test_ordinal_modifier_with_two_values_stops_as_lavaan(reference):
    with pytest.raises(ValueError) as failure:
        cfa("F =~ x1 + c(0.7, 0.5)*x2 + x3 + x4 + x5 + x6", reference("cfa_scale_data"), ordered=True)
    assert [str(failure.value)] == _syntax_conditions(reference, "two_values", "error")
