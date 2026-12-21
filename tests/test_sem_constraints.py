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
        np.testing.assert_allclose(result[column].to_numpy(float), expected[column].to_numpy(float), rtol=1e-4,
                                   atol=1e-5, err_msg=column)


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
            assert got[measure] == pytest.approx(value, rel=2e-4, abs=noise), measure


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
