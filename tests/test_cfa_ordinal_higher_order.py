"""Categorical cfa/report_cfa with a higher-order factor (a factor measured by factors, whose
loadings lavaan puts in BETA) against rwf's report_cfa on lavaan's cfa(ordered = TRUE): delta,
theta, std_lv, a second-order factor that predicts a factor and one with a residual covariance.
Then the == rows of report_cfa (lavaan's remove.eq = FALSE), lavaan's checks of the starting
values of covariances (lav_start_check_cov) and defined parameters (:=) read as R."""
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf.glm_sem import cfa, report_cfa

FIRST = "F1 =~ x1 + x2 + x3; F2 =~ x4 + x5 + x6; F3 =~ x7 + x8 + x9"
HIGHER = FIRST + "; H =~ F1 + F2 + F3"
CASES = {
    "delta": (HIGHER, {}),
    "theta": (HIGHER, {"parameterization": "theta"}),
    "stdlv": (HIGHER, {"std_lv": True}),
    "stdlv_theta": (HIGHER, {"std_lv": True, "parameterization": "theta"}),
    "regression": (FIRST + "; H =~ F1 + F2; F3 ~ H", {}),
    "residual": (HIGHER + "; x1 ~~ x4", {}),
}
# lavaan's nlminb stops earlier in the theta parameterization
THETA = {case: kwargs.get("parameterization") == "theta" for case, (model, kwargs) in CASES.items()}
# With std_lv, F1 is almost H (R squared 0.992) and its residual variance is fixed at 1, so the
# loading of H on F1 is 11.4 (se 131) and the information matrix is ill-conditioned (smallest
# eigenvalue 4e-10 of the largest). lavaan stops 1e-11 above pwf's minimum, 2.8e-4 relative
# away in that loading and F1's loadings; everything else follows at 1e-3. The curvature of that
# flat direction changes fast along it, so the standard errors of F1's loadings and of H's on F1
# at pwf's minimum are 1.5 times lavaan's at its stop (199 and 131); at lavaan's estimates pwf's
# standard errors are lavaan's (test_standard_errors_at_lavaans_estimates).
STDLV = {case: kwargs.get("std_lv", False) for case, (model, kwargs) in CASES.items()}


@pytest.fixture(scope="module")
def fitted():
    data = _load_reference("cfa_higher_data")
    result = {}
    for case, (model, kwargs) in CASES.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = cfa(model, data, ordered=True, **kwargs)
        result[case] = (fit, [" ".join(str(w.message).split()) for w in caught])
    return result


@pytest.fixture(scope="module")
def results(fitted):
    return {case: report_cfa(fit) for case, (fit, _) in fitted.items()}


@pytest.mark.parametrize("case", list(CASES))
def test_fits_warn_as_lavaans(fitted, reference, case):
    expected = reference("cfa_higher_conditions")
    assert fitted[case][1] == expected.loc[expected["case"] == case, "text"].tolist()


@pytest.mark.parametrize("case", list(CASES))
def test_report_shapes_equal_rwfs(results, reference, case):
    row = reference("cfa_higher_shapes").set_index("case").loc[case]
    result = results[case]
    assert len(result["parameters"]) == row["parameters"]
    assert len(result["modification_indices"]) == row["mi"]
    assert len(result["fit_indices"]) == row["fit"]
    assert result["predict"].shape[1] == row["predict_cols"]
    assert " ".join(result["unstandardized_estimates"]) == row["est_names"]
    assert " ".join(result["standardized_estimates"]) == row["est_names"]


@pytest.mark.parametrize("case", list(CASES))
def test_parameters_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_higher_{case}_parameters", keep_default_na=False,
                         na_values=["NA"])
    mine = results[case]["parameters"]
    assert list(mine.columns) == list(expected.columns)
    keys = ["lhs", "op", "rhs"]
    assert mine[keys].astype(str).values.tolist() == expected[keys].astype(str).values.tolist()
    rtol = 2e-3 if THETA[case] else 2e-4
    columns = ["est", "std.lv", "std.all"] if STDLV[case] else \
        ["est", "se", "z", "ci.lower", "ci.upper", "std.lv", "std.all"]
    for column in columns:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=1e-3 if STDLV[case] else rtol, atol=5e-5, equal_nan=True,
                                   err_msg=f"{case} {column}")
    if not STDLV[case]:
        np.testing.assert_allclose(mine["pvalue"].to_numpy(float),
                                   expected["pvalue"].to_numpy(float), rtol=1e-3,
                                   atol=1e-5 if THETA[case] else 1e-6, equal_nan=True)


@pytest.mark.parametrize("case", [case for case in CASES if STDLV[case]])
def test_standard_errors_at_lavaans_estimates(reference, case):
    # the std_lv fits evaluated at lavaan's estimates instead of pwf's minimum (see STDLV)
    model, kwargs = CASES[case]
    fit = cfa(model, _load_reference("cfa_higher_data"), ordered=True, **kwargs)
    expected = reference(f"cfa_higher_{case}_parameters", keep_default_na=False,
                         na_values=["NA"])
    estimates = {(row.lhs, row.op, row.rhs): row.est for row in expected.itertuples()}
    values = np.zeros(len(fit.slots))
    for row in fit.table:
        if row["slot"] is not None:
            values[row["slot"]] = estimates[(row["lhs"], row["op"], row["rhs"])]
    assert fit._objective(fit._k.T @ (values - fit._p0)) > fit._objective(fit.theta)
    fit._theta_start = fit._k.T @ (values - fit._p0)
    fit._estimate(max_iter=0)  # the standard errors at the start values
    mine = fit.parameter_estimates(rsquare=True)
    np.testing.assert_allclose(mine["se"].to_numpy(float), expected["se"].to_numpy(float),
                               rtol=2e-3, atol=5e-5)


@pytest.mark.parametrize("case", list(CASES))
def test_fit_measures_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_higher_{case}_fit")
    mine = results[case]["fit_indices"]
    assert mine.index.tolist() == expected["name"].tolist()
    mine, theirs = mine["fit"].to_numpy(float), expected["value"].to_numpy(float)
    assert (np.isnan(mine) == np.isnan(theirs)).all()
    ok = ~np.isnan(theirs)
    np.testing.assert_allclose(mine[ok], theirs[ok], rtol=1e-4, atol=1e-10)


@pytest.mark.parametrize("case", list(CASES))
def test_rsquare_includes_the_first_order_factors(results, reference, case):
    expected = reference(f"cfa_higher_{case}_rsquare")
    mine = results[case]["r_squared"]
    assert mine.index.tolist() == expected["name"].tolist()
    np.testing.assert_allclose(mine["r_squared"].to_numpy(float), expected["value"], rtol=1e-4,
                               atol=2e-5)


@pytest.mark.parametrize("what", ["unstandardized_estimates", "standardized_estimates"])
@pytest.mark.parametrize("matrix", ["lambda", "beta", "psi"])
@pytest.mark.parametrize("case", list(CASES))
def test_lambda_beta_and_psi_matrices(results, reference, case, what, matrix):
    expected = reference(f"cfa_higher_{case}_{what}_{matrix}")
    mine = results[case][what][matrix]
    assert mine.index.tolist() == expected["row"].tolist()
    assert mine.columns.tolist() == expected.columns[1:].tolist()
    rtol = 1e-3 if THETA[case] or STDLV[case] else 2e-4
    np.testing.assert_allclose(mine.to_numpy(float), expected.iloc[:, 1:].to_numpy(float),
                               rtol=rtol, atol=5e-5)


@pytest.mark.parametrize("case", list(CASES))
def test_factor_scores_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_higher_{case}_predict")
    mine = results[case]["predict"]
    assert mine.columns.tolist() == expected.columns.tolist()
    atol = 3e-3 if STDLV[case] else 1e-3 if THETA[case] else 1e-4
    # std_lv: F1's scores (about -10 to 10) follow F1's loadings, 2.6e-2 at most
    others = [column for column in expected.columns if not (STDLV[case] and column == "F1")]
    np.testing.assert_allclose(mine[others].to_numpy(float), expected[others].to_numpy(float),
                               atol=atol)
    np.testing.assert_allclose(mine["F1"].to_numpy(float), expected["F1"].to_numpy(float),
                               atol=3e-2 if STDLV[case] else atol)


@pytest.mark.parametrize("case", list(CASES))
def test_modification_indices_equal_lavaans(results, reference, case):
    expected = reference(f"cfa_higher_{case}_mi")
    mine = results[case]["modification_indices"]
    assert list(mine.columns) == list(expected.columns)
    keys = ["lhs", "op", "rhs"]
    assert sorted(map(tuple, mine[keys].values)) == sorted(map(tuple, expected[keys].values))
    joined = mine.merge(expected, on=keys, suffixes=("", "_r"))
    # H's loadings on F1's indicators are almost F1's own (F1 is almost H): their information left
    # after the model's parameters is near 0, so their mi (2.17 in "residual", 3.2 and 0.1 with
    # std_lv) move by 1e-3 (6e-2 with std_lv) with the noise of the numerical derivatives and
    # lavaan's early stop
    near = (joined["lhs"] == "H") & joined["rhs"].isin(["x1", "x2", "x3"])
    real = (joined["mi_r"] > 1e-3) & ~near
    rtol, atol = (5e-3, 2e-4) if THETA[case] else (2e-3, 5e-5) if STDLV[case] else (5e-4, 5e-5)
    np.testing.assert_allclose(joined.loc[near, "mi"], joined.loc[near, "mi_r"],
                               rtol=7e-2 if STDLV[case] else 5e-3 if THETA[case] else 2e-3,
                               atol=atol)
    # the mi below 1e-3: lavaan's numerical zeros (1e-9 at most) and a few small real ones
    np.testing.assert_allclose(joined.loc[~real & ~near, "mi"], joined.loc[~real & ~near, "mi_r"],
                               atol=atol)
    for column in ["mi", "mi.scaled", "epc", "sepc.all", "ncp", "power"]:
        np.testing.assert_allclose(joined.loc[real, column], joined.loc[real, column + "_r"],
                                   rtol=rtol, atol=atol, equal_nan=True, err_msg=f"{case} {column}")
    assert (joined.loc[real, "decision"] == joined.loc[real, "decision_r"].fillna("")).all()


EQUALITIES = {
    "equal": "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6; a == b",
    "labels": "F =~ x1 + a*x2 + a*x3 + x4 + x5 + x6",
    "sum": "F =~ x1 + a*x2 + b*x3 + c*x4 + x5 + x6; a == b + c; d := a * b",
    "constant": "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6; a == 2*b - 0.1",
    "difference": "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6; a - b == 0",
}


@pytest.mark.parametrize("case", list(EQUALITIES))
def test_report_lists_the_equality_constraints_as_lavaans(reference, case):
    # rwf's report_cfa: parameterEstimates(remove.eq = FALSE), so the == rows of the syntax come
    # after the parameters and before the definitions; equal labels give none
    data = _load_reference("cfa_higher_data")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the report's other parts
        mine = report_cfa(cfa(EQUALITIES[case], data, ordered=True))["parameters"]
    expected = reference(f"cfa_equality_{case}_parameters", keep_default_na=False,
                         na_values=["NA"])
    assert list(mine.columns) == list(expected.columns)
    keys = ["lhs", "op", "rhs", "label"]
    assert mine[keys].astype(str).values.tolist() == expected[keys].astype(str).values.tolist()
    for column in ["est", "se", "z", "pvalue", "ci.lower", "ci.upper", "std.lv", "std.all"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=2e-4, atol=5e-5, equal_nan=True, err_msg=f"{case} {column}")
    equality = mine[mine["op"] == "=="]
    assert len(equality) == (case != "labels")
    assert (equality["se"] == 0).all() and equality["z"].isna().all()


def test_equality_rows_only_with_remove_eq_false():
    data = _load_reference("cfa_higher_data")
    fit = cfa(EQUALITIES["constant"], data, ordered=True)
    assert "==" not in fit.parameter_estimates()["op"].tolist()
    rows = fit.parameter_estimates(remove_eq=False)
    assert rows.loc[rows["op"] == "==", ["lhs", "rhs"]].values.tolist() == [["a", "2*b-0.1"]]


def test_constraints_in_comments_count_for_nothing():
    # a lavaan comment runs from # or ! to the end of the line, ";" included, so the == and :=
    # there make no rows and the rows of the syntax keep lavaan's order
    data = _load_reference("cfa_higher_data")
    plain = "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6\nd := a*b\na == b"
    commented = ("F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6 ! a == b; e := a\n"
                 "d := a*b  # b == 1\na == b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = cfa(plain, data, ordered=True).parameter_estimates(remove_eq=False)
        mine = cfa(commented, data, ordered=True).parameter_estimates(remove_eq=False)
    pd.testing.assert_frame_equal(mine, expected)
    assert mine["op"].tolist()[-2:] == [":=", "=="]


SIX = "F1 =~ x1 + x2 + x3; F2 =~ x4 + x5 + x6"
START_CHECKS = {
    "zero_free": (SIX + "; x1 ~~ 0*x1; x1 ~~ start(0.2)*x2", {"parameterization": "theta"}),
    "zero_fixed": (SIX + "; x1 ~~ 0*x1; x1 ~~ 0.2*x2", {"parameterization": "theta"}),
    "zero_lv_free": (SIX + "; F1 ~~ 0*F1; F1 ~~ start(0.1)*F2", {}),
    "nan_lv": (SIX + "; F1 ~~ start(-0.2)*F1; F1 ~~ start(0.1)*F2", {}),
    "nan_ov": (SIX + "; x1 ~~ start(-0.5)*x1; x1 ~~ start(0.1)*x2", {"parameterization": "theta"}),
}


@pytest.mark.parametrize("case", list(START_CHECKS))
def test_start_check_warns_and_stops_as_lavaans(reference, case):
    # lavaan's lav_start_check_cov: next to a variance fixed at 0 a free covariance starts at 0
    # (a warning) and a fixed one stops; variances of opposite signs give R's "NaNs produced"
    # and lavaan's warning. zero_free and nan_ov are not identified: there lavaan's numerical
    # inverse goes through (its vcov warning), pwf's does not (its own warning), so only the
    # start check's warnings are compared
    table = reference("cfa_start_check_conditions", keep_default_na=False)
    expected = table[table["case"] == case]
    model, kwargs = START_CHECKS[case]
    data = _load_reference("cfa_higher_data")
    if (expected["type"] == "error").any():
        with pytest.raises(ValueError) as error:
            cfa(model, data, ordered=True, **kwargs)
        assert str(error.value) == expected["text"].iloc[0]
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = cfa(model, data, ordered=True, **kwargs)
    given = [" ".join(str(w.message).split()) for w in caught]
    if case in ("zero_free", "nan_ov"):
        start_texts = [text for text in expected["text"] if "starting values" in text
                       or "NaNs produced" in text or "non-zero covariance" in text]
        assert given[:len(start_texts)] == start_texts
        return
    assert given == expected["text"].tolist()
    expected = reference(f"cfa_start_check_{case}_parameters", keep_default_na=False,
                         na_values=["NA"])
    mine = fit.parameter_estimates(standardized=False)
    keys = ["lhs", "op", "rhs"]
    assert mine[keys].astype(str).values.tolist() == expected[keys].astype(str).values.tolist()
    for column in ["est", "se"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=2e-4, atol=5e-5, equal_nan=True, err_msg=f"{case} {column}")


BASE = "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6"
R_DEFINITIONS = {
    "dots": "F =~ x1 + a.1*x2 + b.2*x3 + x4 + x5 + x6; d.1 := a.1 * b.2; e := d.1 + 1; "
            "f := a.1 ^ 2 + exp(b.2) - sqrt(abs(a.1))",
    "functions": BASE + "; f1 := pnorm(a); f2 := log10(b) + log2(a); f3 := sin(a) * cos(b) + "
                        "tanh(a); f4 := log(a, 2); f5 := exp(-a^2); "
                        "f6 := log(a, base = 10) + pnorm(b, sd = 2)",
    "more": BASE + "; g1 := atan(a) + asin(b / 2) + acos(b / 2); g2 := qnorm(b / 2) + plogis(a) "
                   "+ dnorm(a); g3 := log1p(a) + expm1(b) + a**2",
    # lavaan's complex-step derivatives: abs() counts as constant next to another definition
    # (and in "dots"), alone it falls back to finite differences
    "abs_alone": BASE + "; f := abs(a)",
    "abs_next": BASE + "; f := abs(a); g := 2 * b",
}


@pytest.mark.parametrize("case", list(R_DEFINITIONS))
def test_definitions_read_as_r(reference, case):
    # lavaan evaluates := in R: names with dots, R's functions with their argument names, **
    data = _load_reference("cfa_higher_data")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the report's other parts
        mine = report_cfa(cfa(R_DEFINITIONS[case], data, ordered=True))["parameters"]
    expected = reference(f"cfa_definitions_r_{case}_parameters", keep_default_na=False,
                         na_values=["NA"])
    keys = ["lhs", "op", "rhs", "label"]
    assert mine[keys].astype(str).values.tolist() == expected[keys].astype(str).values.tolist()
    for column in ["est", "se", "z", "pvalue", "ci.lower", "ci.upper", "std.lv", "std.all"]:
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=2e-4, atol=5e-5, equal_nan=True, err_msg=f"{case} {column}")


def test_definition_of_a_name_that_is_no_label_stops_as_lavaans(reference):
    data = _load_reference("cfa_higher_data")
    with pytest.raises(ValueError) as error:
        cfa(BASE + "; p := pi * a", data, ordered=True)
    assert str(error.value) == reference("cfa_definitions_r_error")["text"].iloc[0]


def test_higher_order_with_ordered_categoricals_or_names(fitted):
    # the names on the right of H =~ are factors, not columns: ordered Categoricals and a list of
    # the observed indicators give the fit of ordered=True
    data = _load_reference("cfa_higher_data")
    categoricals = data.apply(lambda column: column.astype(
        pd.CategoricalDtype(sorted(column.unique()), ordered=True)))
    expected = fitted["delta"][0].fit_measures()
    for fit in (cfa(HIGHER, categoricals), cfa(HIGHER, data, ordered=list(data.columns))):
        np.testing.assert_allclose(fit.fit_measures()["chisq.scaled"], expected["chisq.scaled"],
                                   rtol=1e-10)


MORE = {
    # a factor measured by factors and by items, whose first indicator is a factor
    "mixed": SIX + "; H =~ F1 + F2 + x7 + x8 + x9",
    # lavaan keeps the == and := rows in the order of the syntax
    "order": BASE + "; d := a*b; a == b; e := a + b",
    # lavaan's def.function: a NaN definition is Inf, and so is one that uses it
    "nan_definition": BASE + "; f := sqrt(a - 2); g := f + b; h := 2 * b",
    # lav_start_check_cov changes its starting values in place: the covariance of F1 and F3
    # sees the variance of F1 at 1, so only F1 F2 warns
    "nan_twice": SIX + "; F3 =~ x7 + x8 + x9; F1 ~~ start(-0.2)*F1; F1 ~~ start(0.1)*F2; "
                       "F1 ~~ start(0.1)*F3",
    # and so a fixed variance takes the value 1 and a fixed covariance the value 0 (a lavaan bug)
    "nan_fixed_variance": SIX + "; F1 ~~ -0.2*F1; F1 ~~ start(0.1)*F2",
    "nan_fixed_covariance": SIX + "; F1 ~~ start(-0.2)*F1; F1 ~~ 0.1*F2",
}
# rwf's report_cfa (else lavaan's parameterEstimates: report_cfa stops in R on a residual
# variance of 0, from the fixed variance of 1)
MORE_REPORTS = ("mixed", "order", "nan_definition")


@pytest.mark.parametrize("case", list(MORE))
def test_more_cases_as_lavaans(reference, case):
    data = _load_reference("cfa_higher_data")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = cfa(MORE[case], data, ordered=True)
    conditions = reference("cfa_more_conditions", keep_default_na=False)
    expected = conditions.loc[conditions["case"] == case, "text"].tolist()
    if case != "nan_definition":  # R's "NaNs produced" of the definitions is not given
        assert [" ".join(str(w.message).split()) for w in caught] == expected
    if case in MORE_REPORTS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the report's other parts
            result = report_cfa(fit)
        mine = result["parameters"]
        columns = ["est", "se", "z", "pvalue", "ci.lower", "ci.upper", "std.lv", "std.all"]
        fit_measures = reference(f"cfa_more_{case}_fit")
        np.testing.assert_allclose(result["fit_indices"]["fit"].to_numpy(float),
                                   fit_measures["value"].to_numpy(float), rtol=1e-4, atol=1e-10,
                                   equal_nan=True)
    else:
        mine = fit.parameter_estimates(standardized=False)
        columns = ["est", "se"]
    expected = reference(f"cfa_more_{case}_parameters", keep_default_na=False, na_values=["NA"])
    keys = ["lhs", "op", "rhs"]
    assert mine[keys].astype(str).values.tolist() == expected[keys].astype(str).values.tolist()
    for column in columns:
        # the se of the NaN definitions (4e15) come from the complex step
        np.testing.assert_allclose(mine[column].to_numpy(float), expected[column].to_numpy(float),
                                   rtol=2e-4, atol=5e-5, equal_nan=True, err_msg=f"{case} {column}")
