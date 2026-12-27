"""Categorical (WLSMV) cfa(ordered = ...) and what report_cfa / plot_cfa take from it, against rwf + lavaan."""
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf._ordinal import _given_arguments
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
    assert mine.index.tolist() == expected["name"].tolist()  # lavaan's order, all 77 names
    for name, value in zip(expected["name"], expected["value"]):
        assert np.isnan(mine[name]) == np.isnan(value), name  # a NaN on one side only is a failure
        if np.isfinite(value):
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


def test_the_call_shows_only_its_own_arguments():
    """The names come from the bytecode, which every Python version writes differently: 3.11 and 3.12 keep
    the keywords of a call in the last argument in the same place as those of the call around it."""
    def given(model, data, std_lv=False, ordered=None):
        return _given_arguments(inspect.currentframe().f_back)

    assert given("F =~ E1", None) == ["model", "data"]
    assert given("F =~ E1", None, ordered=True, std_lv=False) == ["model", "data", "ordered", "std_lv"]
    assert given(data=None, model="F =~ E1") == ["data", "model"]
    assert given("F =~ E1", dict(E1=1)) == ["model", "data"]
    assert given("F =~ E1", dict(E1=1), ordered=dict(E1=1)) == ["model", "data", "ordered"]
    assert given(*["F =~ E1", None]) is None  # cannot be read


def test_plots_accept_the_ordinal_fit(fit):
    assert plot_cfa_gg(fit) is not None
    assert plot_cfa_gg(fit, what="est", layout="circle") is not None
    assert {"tree_estimates", "tree_standard_estimates"} <= set(plot_cfa(fit))


def test_sem_takes_ordered_too(df):
    assert sem(MODEL, df, ordered=ITEMS, estimator="ULSMV").estimator == "ULSMV"


def test_unported_options_raise(df, fit):
    with pytest.raises(NotImplementedError, match="mixing"):
        cfa(MODEL, df, ordered=["E1", "E2"])
    with pytest.raises(ValueError, match="not supported for ordered data"):  # lavaan: "ML for ordered data is not supported yet"
        cfa(MODEL, df, ordered=True, estimator="ML")


def test_listwise_deletion_equals_lavaan(reference):
    data = reference("cfa_ordinal_na_data")
    fit = cfa(MODEL, data, ordered=True)
    assert fit.n == reference("cfa_ordinal_na_nobs")["n"][0]
    expected = reference("cfa_ordinal_na_parameters")
    mine = fit.parameter_estimates()
    np.testing.assert_allclose(mine["est"].to_numpy(float), expected["est"].to_numpy(float), atol=1e-5)
    np.testing.assert_allclose(mine["se"].to_numpy(float), expected["se"].to_numpy(float), atol=1e-5)


def test_missing_arguments_with_ordered(df):
    with pytest.raises(ValueError, match="not available in the categorical"):
        cfa(MODEL, df, ordered=True, missing="ml")
    with pytest.raises(NotImplementedError, match="listwise"):
        cfa(MODEL, df, ordered=True, missing="pairwise")


def test_meanstructure_and_fixed_x_change_nothing(df, fit):
    # lavaan 0.6: the same estimates and rows without regressions
    other = cfa(MODEL, df, ordered=True, meanstructure=True, fixed_x=False)
    pd.testing.assert_frame_equal(other.parameter_estimates(), fit.parameter_estimates())


def test_factor_scores_equal_lavaans_ebm_predict(fit, reference):
    expected = reference("cfa_ordinal_predict")[["E", "N"]]
    mine = fit.predict()
    assert mine.columns.tolist() == ["E", "N"]
    np.testing.assert_allclose(mine.to_numpy(), expected.to_numpy(), atol=1e-5)


def test_factor_scores_without_answers_are_nan(df):
    data = df.copy()
    data.iloc[5, :] = np.nan
    # a case with no answer is dropped by listwise deletion, as lavaan's
    assert len(cfa(MODEL, data, ordered=True).predict()) == len(df) - 1


# ---------------------------------------------------------------- just identified, estimators, variants
def _fit_vs_reference(fit, reference, case, rtol=1e-5, atol=1e-6):
    expected = reference(f"cfa_variant_{case}_fit")
    mine = fit.fit_measures()
    for name, value in zip(expected["measure"], expected["value"]):
        got = mine.get(name, np.nan)
        if np.isnan(value):
            assert np.isnan(got), name
        elif name not in {"cn_05", "cn_01"} or np.isfinite(got):
            assert abs(got - value) <= atol + rtol * abs(value), (name, got, value)


def test_just_identified_model_equals_lavaan(df, reference):
    fit = cfa("A =~ E1 + E2 + E3", df, ordered=True)
    # chisq, fmin, srmr and wrmr are numerical zeros (1e-12 to 1e-7)
    _fit_vs_reference(fit, reference, "identified", rtol=1e-5, atol=1e-6)
    mine = fit.fit_measures()
    assert mine["df"] == 0 and np.isnan(mine["pvalue.scaled"]) and mine["tli"] == 1 and mine["rmsea"] == 0


VARIANTS = {"theta": dict(parameterization="theta"), "ulsmv": dict(estimator="ULSMV"),
            "ulsmv_theta": dict(estimator="ULSMV", parameterization="theta"), "std_lv": dict(std_lv=True),
            "std_lv_theta": dict(std_lv=True, parameterization="theta"),
            # lavaan's DWLS and ULS (standard test only), WLSM and ULSM (satorra.bentler test)
            "dwls": dict(estimator="DWLS"), "uls": dict(estimator="ULS"),
            "wlsm": dict(estimator="WLSM"),
            "ulsm_theta": dict(estimator="ULSM", parameterization="theta")}


@pytest.mark.parametrize("case", list(VARIANTS))
def test_variants_equal_lavaan(df, reference, case):
    fit = cfa(MODEL, df, ordered=True, **VARIANTS[case])
    expected = reference(f"cfa_variant_{case}_parameters")
    mine = fit.parameter_estimates()
    for column in ["est", "se", "std.lv", "std.all"]:
        # measured: se 4.1e-5 relative (ULSMV, ULSM theta), est 1.1e-5 (std_lv), 0 for DWLS and
        # WLSM; the engine converges to 1e-12, so the gap is lavaan's own nlminb stopping early
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=5e-5, atol=1e-7, equal_nan=True, err_msg=column)
    _fit_vs_reference(fit, reference, case, rtol=1e-6, atol=1e-6)  # measured: 8e-8 beyond 1e-6
    # the measures lavaan lists (DWLS and ULS: no scaled or robust ones), in its order
    expected_names = reference(f"cfa_variant_{case}_fit")["measure"].tolist()
    assert fit.fit_measures().index.tolist() == expected_names
    delta = reference(f"cfa_variant_{case}_std_delta")
    np.testing.assert_allclose(fit.inspect("std")["delta"]["scales"].to_numpy(), delta["delta"], atol=1e-12)
    assert (delta["delta"] == 1).all()  # lavaan: the standardized scales are all 1, also under theta


def test_estimator_without_ordered(df):
    with pytest.raises(NotImplementedError, match="MLR"):
        cfa(MODEL, df, estimator="MLR")
    with pytest.raises(ValueError, match="categorical data only"):
        cfa(MODEL, df, estimator="WLSMV")
    with pytest.raises(NotImplementedError):
        cfa(MODEL, df, ordered=False, estimator="WLSMV")
    # lavaan stops without ordered only for WLSMV, WLSM and DWLS; it fits WLS, ULS, ULSM and ULSMV as WLS / ULS
    for name in ["WLSMV", "WLSM", "DWLS", "wlsmv"]:
        with pytest.raises(ValueError, match="categorical data only"):
            cfa(MODEL, df, estimator=name)
    for name in ["WLS", "ULS", "ULSM", "ULSMV", "MLR", "GLS"]:
        with pytest.raises(NotImplementedError, match="not ported"):
            cfa(MODEL, df, estimator=name)
    # lavaan ignores parameterization on continuous data (checked in R): an ML fit
    pd.testing.assert_frame_equal(cfa(MODEL, df, parameterization="theta").parameter_estimates(),
                                  cfa(MODEL, df).parameter_estimates())
    assert cfa(MODEL, df, estimator="ml").parameter_estimates().shape == cfa(MODEL, df).parameter_estimates().shape


def test_missing_fiml_is_ml_for_lavaan(df):
    with pytest.raises(ValueError, match="not available in the categorical"):
        cfa(MODEL, df, ordered=True, missing="fiml")


def test_ordered_names(df, fit):
    with pytest.warns(UserWarning, match="ZZ could not be found"):
        other = cfa("A =~ E1 + E2 + E3", df, ordered=ITEMS + ["ZZ"])  # extra names are ignored, as lavaan
    assert other.observed == ["E1", "E2", "E3"]
    with pytest.raises(TypeError, match="character vector"):
        cfa(MODEL, df, ordered=1)
    with pytest.raises(NotImplementedError, match="mixing"):
        cfa(MODEL, df, ordered=["E1", "E2", "E3"])


def test_more_than_12_levels_warns(df):
    data = df.copy()
    data["E1"] = np.random.default_rng(1).integers(0, 14, len(df))
    with pytest.warns(UserWarning, match='more than 12 levels: "E1"'):
        cfa("A =~ E1 + E2 + E3", data, ordered=True)


def test_modification_indices_equal_lavaans(fit, reference):
    expected = reference("cfa_ordinal_modification_indices")
    mine = fit.modification_indices()
    assert list(mine.columns) == list(expected.columns) and len(mine) == len(expected) == 106
    real = expected["mi"] > 1e-6
    top = expected[real].reset_index(drop=True)
    assert mine[["lhs", "op", "rhs"]].head(len(top)).equals(top[["lhs", "op", "rhs"]])
    for column in ["mi", "mi.scaled", "epc", "sepc.all", "delta", "ncp", "power"]:
        np.testing.assert_allclose(mine[column].head(len(top)), top[column], rtol=1e-5, atol=1e-4, err_msg=column)
    assert mine["decision"].head(len(top)).tolist() == top["decision"].tolist()
    # the model's own free parameters: lavaan's mi are numerical zeros (1e-11) with mi.scaled NA
    rest = mine.iloc[len(top):]
    assert rest["mi"].abs().max() < 1e-8 and rest["mi.scaled"].isna().all()
    assert sorted(map(tuple, rest[["lhs", "op", "rhs"]].values)) == sorted(
        map(tuple, expected[~real][["lhs", "op", "rhs"]].values))


def test_report_cfa_on_a_categorical_fit(fit, reference, tmp_path):
    result = report_cfa(fit, file=str(tmp_path / "ordinal"))
    assert set(result) == {"r_squared", "fit_indices", "parameters", "modification_indices", "sample_covariance",
                           "unstandardized_estimates", "standardized_estimates", "group", "predict", "call"}
    expected = reference("cfa_ordinal_predict")
    assert result["predict"].columns.tolist() == expected.columns.tolist()
    np.testing.assert_allclose(result["predict"].to_numpy(float), expected.to_numpy(float), atol=1e-5)
    assert len(result["parameters"]) == len(reference("cfa_ordinal_parameters"))
    assert result["fit_indices"].shape[0] == len(reference("cfa_ordinal_fit_indices"))
    assert (tmp_path / "ordinal.xlsx").exists()


def test_report_cfa_on_a_dwls_fit_without_scaled_measures(df, reference, tmp_path):
    result = report_cfa(cfa(MODEL, df, ordered=True, estimator="DWLS"), file=str(tmp_path / "dwls"))
    expected = reference("cfa_variant_dwls_fit")  # lavaan's fitMeasures of the DWLS fit: 44 rows
    assert result["fit_indices"].index.tolist() == expected["measure"].tolist()
    assert (tmp_path / "dwls.xlsx").exists() and (tmp_path / "dwls_diagram.pdf").exists()


def test_incremental_indices_follow_lavaans_edge_rules(df):
    from pwf._ordinal import _incremental
    # lavaan:::lav_fit_rfi, lav_fit_nfi and lav_fit_ifi of R on (x2, df, x2_null, df_null)
    cases = [((3074.19488775664, 35, 3911.68105858277, 45), (1.0, 0.21409878726911269,
                                                            0.21603174420861351)),
             ((50, 20, 15, 45), (1.0, -2.3333333333333335, 1.0)),
             ((30, 20, 20, 45), (1.0, -0.5, np.nan)),
             ((1e-9, 0, 95.5, 3), (1.0, 1.0, 0.99999999998952871)),
             ((40, 50, 300, 45), (np.nan, np.nan, 1.04))]
    for args, expected in cases:
        mine = _incremental(*args)
        np.testing.assert_allclose([mine["rfi"], mine["nfi"], mine["ifi"]], expected, rtol=1e-14,
                                   err_msg=str(args))
    # a ULSM fit whose scaled statistic per df is above the baseline's: lavaan's rfi.scaled is 1
    fit = cfa("E =~ E1 + 0.8*E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", df, ordered=True,
              estimator="ULSM", parameterization="theta", std_lv=True)
    measures = fit.fit_measures()
    assert measures["rfi.scaled"] == 1.0
    # R's fitMeasures (measured: 5.2e-6 relative at most, tli.scaled)
    np.testing.assert_allclose(measures[["chisq.scaled", "tli.scaled", "nfi.scaled", "ifi.scaled"]],
                               [3074.19488775664, -0.0105659673132557, 0.214098787269112,
                                0.216031744208613], rtol=1e-5)


def test_names_that_are_present_but_no_indicator_are_ignored(df):
    other = cfa("A =~ E1 + E2 + E3", df, ordered=["E1", "E2", "E3", "N1"])
    assert other.observed == ["E1", "E2", "E3"]


def test_missing_values_are_validated_as_lavaan_does(df):
    for value in ["ML", "FIML", "direct", "Ml"]:
        with pytest.raises(ValueError, match="not available in the categorical"):
            cfa(MODEL, df, ordered=True, missing=value)
    with pytest.raises(ValueError, match='invalid value in missing option: "foo"'):
        cfa(MODEL, df, ordered=True, missing="foo")
    base = cfa(MODEL, df, ordered=True).parameter_estimates()
    for value in ["default", "Listwise"]:
        pd.testing.assert_frame_equal(cfa(MODEL, df, ordered=True, missing=value).parameter_estimates(), base)


def test_ordered_edge_cases_as_lavaan(df):
    plain = cfa(MODEL, df).parameter_estimates()
    pd.testing.assert_frame_equal(cfa(MODEL, df, ordered=[]).parameter_estimates(), plain)  # no ordered variables
    with warnings.catch_warnings():  # lavaan 0.7.4 is silent for ordered = ""
        warnings.simplefilter("error")
        pd.testing.assert_frame_equal(cfa(MODEL, df, ordered="").parameter_estimates(), plain)
    with pytest.warns(UserWarning, match="could not be found"):  # a real name that is absent still warns
        cfa(MODEL, df, ordered=["ZZ"])
    constant = df.copy()
    constant["E3"] = 1
    with pytest.raises(ValueError, match="only 1 level"):
        cfa("A =~ E1 + E2 + E3", constant, ordered=True)
    with pytest.raises(ValueError, match="not found in the dataset: ZZ"):
        cfa("A =~ E1 + E2 + ZZ", df, ordered=True)
    with pytest.raises(TypeError, match="DataFrame"):
        cfa(MODEL, df.to_numpy(), ordered=True)
