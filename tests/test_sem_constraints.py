"""
SEM with inequality and non-linear equality constraints against lavaan 0.7.4 (make_reference.R, "SEM INEQUALITY AND
NON-LINEAR CONSTRAINTS"): Holzinger-Swineford, two factors of three indicators with labelled loadings.
lavaan's nlminb_constr (an augmented Lagrangian) is replaced by SLSQP; the standard errors use lavaan's
augmented-information inverse Z (Z' I Z)^-1 Z' over the equality constraints and the active inequalities.
"""
import numpy as np
import pytest

from _lavaan_checks import RESIDUAL_MEASURES
from conftest import _load_reference
from pwf import _sem

BASE = "visual =~ x1 + a*x2 + b*x3; textual =~ x4 + c*x5 + e*x6; "
CASES = {
    "ineq_inactive": "a > 0.1",
    "ineq_active": "a > 0.8",
    "ineq_active_def": "a > 0.8; ab := a*b",
    "ineq_two": "a > 0.8; e < 0.9",
    "nonlin_eq": "a == b*b",
    "nonlin_eq_def": "a == b*b; ab := a*b",
    "nonlin_eq_offset": "c == b*b + 0.2",
}


@pytest.fixture(scope="module")
def fits():
    data = _load_reference("sem_constraints_data")
    return {case: _sem.sem(BASE + constraint, data) for case, constraint in CASES.items()}


@pytest.mark.parametrize("case", CASES)
def test_parameters_match_lavaan(fits, case):
    expected = _load_reference(f"sem_constraints_{case}_parameters")
    result = fits[case].parameter_estimates()
    result = result[result["op"] != "r2"]
    assert result[["lhs", "op", "rhs"]].to_numpy().tolist() == expected[["lhs", "op", "rhs"]].to_numpy().tolist()
    for column in ["est", "se", "std.lv", "std.all"]:
        np.testing.assert_allclose(result[column].to_numpy(float), expected[column].to_numpy(float), rtol=1e-5,
                                   atol=1e-6, err_msg=column)


@pytest.mark.parametrize("case", CASES)
def test_fit_measures_match_lavaan(fits, case):
    expected = _load_reference(f"sem_constraints_{case}_fit").set_index("measure")["value"]
    got = fits[case].fit_measures()
    assert list(got) == list(expected.index)
    for measure, value in expected.items():
        if np.isnan(value):
            assert np.isnan(got[measure]), measure
        else:
            noise = 1e-5 if measure in RESIDUAL_MEASURES else 1e-10
            assert got[measure] == pytest.approx(value, rel=1e-5, abs=noise), measure


def test_degrees_of_freedom():
    """An equality constraint costs a parameter, an inequality none, active or not."""
    data = _load_reference("sem_constraints_data")
    free = _sem.sem(BASE, data).fit_measures()
    assert free["npar"] == 13 and free["df"] == 8
    assert _sem.sem(BASE + "a > 0.8", data).fit_measures()["npar"] == 13
    assert _sem.sem(BASE + "a == b*b", data).fit_measures()["npar"] == 12


def test_the_constraints_hold(fits):
    estimates = fits["nonlin_eq"].parameter_estimates().set_index("label")["est"]
    assert estimates["a"] == pytest.approx(estimates["b"] ** 2, abs=1e-6)
    assert fits["ineq_active"].parameter_estimates().set_index("label")["est"]["a"] == pytest.approx(0.8, abs=1e-6)
    with_eq = fits["nonlin_eq"].parameter_estimates(remove_eq=False)
    row = with_eq[with_eq["op"] == "=="].iloc[0]
    assert abs(row["est"]) < 1e-6 and row["se"] == 0


def test_unknown_label_in_constraint():
    data = _load_reference("sem_constraints_data")
    with pytest.raises(ValueError, match="not the label of a free parameter"):
        _sem.sem(BASE + "a > z", data)
    with pytest.raises(ValueError, match="not the label of a free parameter"):
        _sem.sem(BASE + "a == z*z", data)


# ---------------------------------------------------------------- a free latent mean with a fixed intercept
LATMEAN_BASE = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; "
LATMEAN = {"one": "x1 ~ 0*1; visual ~ 1", "two": "x1 ~ 0*1; x4 ~ 0*1; visual ~ 1; textual ~ 1"}


@pytest.mark.parametrize("case", LATMEAN)
def test_latent_mean_optimum_matches_lavaan(case):
    """Starting the latent mean at 0 ended in a Heywood optimum (chisq 135.78 instead of 85.31)."""
    fit = _sem.sem(LATMEAN_BASE + LATMEAN[case], _load_reference("sem_latmean_data"))
    expected = _load_reference(f"sem_latmean_{case}_fit").set_index("measure")["value"]
    got = fit.fit_measures()
    for measure in ["chisq", "df", "cfi", "rmsea", "logl", "aic"]:
        assert got[measure] == pytest.approx(expected[measure], rel=1e-5), measure
    parameters = fit.parameter_estimates()
    reference = _load_reference(f"sem_latmean_{case}_parameters")
    parameters = parameters[parameters["op"] != "r2"]
    np.testing.assert_allclose(parameters["est"].to_numpy(float), reference["est"].to_numpy(float), rtol=1e-4,
                               atol=1e-5)


LATMEAN_THREE = "x1 ~ 0*1; x4 ~ 0*1; x7 ~ 0*1; visual ~ 1; textual ~ 1; speed ~ 1"
LATMEAN_PD = ("ind60 =~ x1 + x2 + x3; dem60 =~ y1 + y2 + y3 + y4; dem65 =~ y5 + y6 + y7 + y8; "
              "dem60 ~ ind60; dem65 ~ ind60 + dem60; x1 ~ 0*1; y1 ~ 0*1; y5 ~ 0*1; ind60 ~ 1; dem60 ~ 1; dem65 ~ 1")


@pytest.mark.parametrize("case, model, data", [
    ("far", LATMEAN_BASE + LATMEAN_THREE, "sem_latmean_far_data"),
    ("sameint", LATMEAN_BASE + LATMEAN_THREE + "; x2 ~ a*1; x3 ~ a*1", "sem_latmean_data"),
    ("pd", LATMEAN_PD, "sem_latmean_pd_data"),
])
def test_latent_means_far_from_the_start_match_lavaan(case, model, data):
    """Three free latent means, data 20 away from 0, equal intercepts, and a model with regressions: every one
    ended in a Heywood optimum with the start values alone (the optimizer tries several paths and starts)."""
    fit = _sem.sem(model, _load_reference(data))
    expected = _load_reference(f"sem_latmean2_{case}_fit").set_index("measure")["value"]
    got = fit.fit_measures()
    for measure in ["chisq", "df", "logl"]:
        assert got[measure] == pytest.approx(expected[measure], rel=1e-5), measure
    parameters = fit.parameter_estimates()
    reference = _load_reference(f"sem_latmean2_{case}_parameters")
    parameters = parameters[parameters["op"] != "r2"]
    np.testing.assert_allclose(parameters["est"].to_numpy(float), reference["est"].to_numpy(float), rtol=1e-4,
                               atol=1e-5)


# ---------------------------------------------------------------- how simple bounds, inequalities and equalities mix
COMBOS = {
    "simple_active": "a < 0.5",
    "simple_inactive": "a < 5",
    "nonsimple_active": "a > b",
    "nonsimple_inactive": "a < b + 5",
    "lineq_simple_act": "a == b; a < 0.4",
    "lineq_simple_inact": "a == b; a < 5",
    "lineq_simple_act2": "c == e; c > 1.2",
    "nleq_simple_act": "a == b*c; e > 1.1",
    "nleq_simple_inact": "a == b*c; e > 0.1",
    "nleq_simple_act2": "a == b*c; b > 0.7",
    "nonsimple_simple": "b > a; e > 1.1",
    "nonsimple_lineq": "b > a; c == e",
    "nonsimple_nleq": "b > a; a == c*e",
    "nonsimple_simple_lineq": "b > a; e > 1.1; c == e",
    "two_simple": "a < 0.5; e > 1.1",
    "two_simple_nleq": "a < 0.5; e > 1.1; b == c*c",
}


@pytest.mark.parametrize("case", COMBOS)
def test_constraint_combinations_match_lavaan(case):
    """lavaan's simple bounds (one label against a constant) are box bounds of its optimizer when an equality or
    a non-simple inequality is present: then they stay out of the augmented information (their parameter keeps its
    se), and a non-linear equality next to nothing but simple bounds is not credited in df."""
    fit = _sem.sem(BASE + COMBOS[case], _load_reference("sem_constraints_data"))
    expected = _load_reference(f"sem_combo_{case}_fit").set_index("measure")["value"]
    got = fit.fit_measures()
    for measure in ["npar", "df", "chisq"]:
        assert got[measure] == pytest.approx(expected[measure], rel=1e-5), measure
    reference = _load_reference(f"sem_combo_{case}_parameters")
    parameters = fit.parameter_estimates()
    parameters = parameters[parameters["op"] != "r2"]
    for column in ["est", "se"]:
        # SLSQP against lavaan's nlminb.constr: estimates agree to about 5e-5, standard errors to 1e-5
        np.testing.assert_allclose(parameters[column].to_numpy(float), reference[column].to_numpy(float), rtol=1e-4,
                                   atol=2e-5, err_msg=column)


def test_equality_with_active_inequality_on_incomplete_data():
    fit = _sem.sem("E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; a == b; a < 0.1",
                   _load_reference("lavaan_fiml_data"), missing="ml")
    reference = _load_reference("sem_combo_fiml_eq_ineq_parameters")
    parameters = fit.parameter_estimates()
    parameters = parameters[parameters["op"] != "r2"]
    for column in ["est", "se"]:
        np.testing.assert_allclose(parameters[column].to_numpy(float), reference[column].to_numpy(float), rtol=1e-4,
                                   atol=1e-5, err_msg=column)
    assert fit.fit_measures()["rmsea.pvalue.robust"] == pytest.approx(
        _load_reference("sem_combo_fiml_eq_ineq_fit").set_index("measure")["value"]["rmsea.pvalue.robust"], rel=1e-4)


def test_row_names_with_inequalities():
    """A non-simple inequality has a row (removed: a gap in lavaan's row names); a simple bound has none."""
    data = _load_reference("sem_constraints_data")
    nonsimple = _sem.sem(BASE + "b > a; ec := e - c; c == e", data).parameter_estimates()
    assert nonsimple.index[nonsimple["op"] == ":="].tolist() == [17]  # lavaan: 15, 17 (16 is the removed b > a)
    simple = _sem.sem(BASE + "a > 0.1; ec := e - c; c == e", data).parameter_estimates()
    assert simple.index[simple["op"] == ":="].tolist() == [16]
    assert np.isnan(simple.set_index("op").loc[":=", "se"])  # c == e: no variance, lavaan's NA
    shown = _sem.sem(BASE + "b > a; ec := e - c", data).parameter_estimates(remove_ineq=False)
    row = shown[shown["op"] == ">"].iloc[0]
    assert row["est"] == pytest.approx(0.15, abs=0.01) and row["se"] == 0
