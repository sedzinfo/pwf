"""
Constraints (==, <, >: linear, non-linear, simple bounds, on .pN. labels) and defined parameters
(:=) of multi-group fits, on the labels lavaan's c(...) modifiers give each group or a label written
alone, and standardizedSolution() of group fits and of definitions, against lavaan 0.7-4: the
references sem_group_constraints_* of the make_reference.R section "SEM MULTI-GROUP CONSTRAINTS,
DEFINITIONS AND STANDARDIZED SOLUTION" (HolzingerSwineford1939 with two schools and three age
groups, sem_group_data.csv).
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference, assert_matches_reference
from pwf import _sem
from pwf._rcompat import r_make_names
from pwf.glm_irt_t import check_heywood
from pwf.glm_sem import report_cfa

TWO = "textual =~ x4 + x5 + x6"
# the cases of mgc_cases in make_reference.R
CASES = {
    "equal": ("visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; a1 == a2", dict(group="school")),
    "scaled_defined": ("visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; a1 == 2*a2; d := a1 - a2",
                       dict(group="school")),
    "defined_partial": ("visual =~ x1 + c(a1, a2)*x2 + c(b1, b2)*x3; " + TWO
                        + " ; d := a1 - a2; r := b1 / b2",
                        dict(group="school", group_equal=["loadings", "intercepts"],
                             group_partial="x1 ~ 1")),
    "inequality": ("visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; a2 > a1 + 0.1",
                   dict(group="school")),
    "three": ("visual =~ x1 + c(a1, a2, a3)*x2 + x3; " + TWO
              + " ; d := (a1 + a2 + a3) / 3; a2 == a3", dict(group="age3")),
    "shared_label": ("visual =~ x1 + c(a, a)*x2 + x3; " + TWO + " ; d := 2*a",
                     dict(group="school")),
    "single_group": ("visual =~ x1 + a*x2 + b*x3; " + TWO + " ; d := a - b; e := a*b", dict()),
    "nonlinear": ("visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; a1 == a2^2",
                  dict(group="school")),
    "simple_bound": ("visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; a2 < 0.5",
                     dict(group="school")),
    "plabels": ("visual =~ x1 + x2 + x3; " + TWO + " ; .p2. == .p25.", dict(group="school")),
    "plain_bound": ("visual =~ x1 + a*x2 + x3; " + TWO + " ; a < 0.5", dict(group="school")),
    "single_shared": ("visual =~ x1 + a*x2 + a*x3; " + TWO + " ; d := 2*a", dict()),
}
# lavaan's constrained optimizer (nlminb.constr) stops earlier than pwf's SLSQP
LOOSE = {"nonlinear": 2e-4}
# lavaan stops its optimizer at a relative tolerance of about 1e-6 to 1e-5; pwf converges further
ESTIMATE_TOL = 5e-5


def _reference(name):
    return _load_reference(name, keep_default_na=False, na_values=["NA"])


@pytest.fixture(scope="module")
def group_data():
    return _load_reference("sem_group_data")


@pytest.fixture(scope="module")
def fits(group_data):
    """Each case's fit, its parameter estimates, standardized solution and warnings."""
    out = {}
    for case, (model, options) in CASES.items():
        caught = {}
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fit = _sem.cfa(model, group_data, **options)
            caught["fit"], start = [str(w.message) for w in record], len(record)
            parameters = fit.parameter_estimates(remove_eq=False, remove_ineq=False)
            caught["parameterEstimates"] = [str(w.message) for w in record[start:]]
            start = len(record)
            standardized = fit.standardized_solution()
            caught["standardizedSolution"] = [str(w.message) for w in record[start:]]
        out[case] = fit, parameters, standardized, caught
    return out


def _case(name, case):
    expected = _reference(name)
    return expected[expected["case"] == case].drop(columns="case").reset_index(drop=True)


@pytest.mark.parametrize("case", CASES)
def test_parameters_match_lavaan(fits, case):
    """The user's == and > rows and the definitions come after every group's rows, with block and
    group 0 and lavaan's row numbers (before the hidden rows of group.equal and the r2 rows)."""
    _, result, _, _ = fits[case]
    expected = _case("sem_group_constraints_parameters", case)
    result = result.reset_index().rename(columns={"index": "row"})
    if "group" not in result:  # lavaan's table has no block and group columns for one group
        result.insert(4, "block", 1)
        result.insert(5, "group", 1)
    if "label" not in result:  # nor a label column without labels (make_reference.R wrote "")
        result["label"] = ""
    if case == "plain_bound":
        # a = 0.5 in both groups is on its bound, so lavaan gives no p value; its optimizer stops
        # 1.6e-7 short of the bound in the first group, where it gives one
        assert np.isnan(result.loc[1, "pvalue"]) and expected.loc[1, "pvalue"] < 1e-6
        expected.loc[1, "pvalue"] = np.nan
    rel = LOOSE.get(case, ESTIMATE_TOL)
    tol = {c: (rel, 5e-5) for c in ["est", "se", "ci.lower", "ci.upper", "std.lv", "std.all"]}
    tol["z"] = (rel, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result[list(expected.columns)], expected, column_tol=tol)


@pytest.mark.parametrize("case", CASES)
def test_fit_measures_match_lavaan(fits, case):
    """npar counts the free parameters less the independent equality constraints (an inequality
    takes none); df and the rest follow."""
    fit = fits[case][0]
    expected = _case("sem_group_constraints_fit", case)
    got = fit.fit_measures()
    assert list(got) == expected["measure"].tolist()
    for measure, value in zip(expected["measure"], expected["value"]):
        tolerance = 1e-3 if measure == "pvalue" else LOOSE.get(case, ESTIMATE_TOL)
        if np.isnan(value):
            assert np.isnan(got[measure]), measure
        else:
            assert got[measure] == pytest.approx(value, rel=tolerance, abs=1e-10), measure


@pytest.mark.parametrize("case", CASES)
def test_standardized_solution_matches_lavaan(fits, case):
    """standardizedSolution(): each group's rows standardized with its own matrices (group column,
    0 for the definitions), the definitions from the standardized values of their labels, with
    delta-method standard errors; no == or > rows; lavaan's row numbers."""
    _, _, result, _ = fits[case]
    expected = _case("sem_group_constraints_standardized", case)
    result = result.reset_index().rename(columns={"index": "row"})
    if "group" not in result:
        result.insert(4, "group", 1)
    if "label" not in result:
        result["label"] = ""
    rel = LOOSE.get(case, ESTIMATE_TOL)
    tol = {c: (rel, 5e-5) for c in ["est.std", "se", "ci.lower", "ci.upper"]}
    tol["z"] = (rel, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result[list(expected.columns)], expected, column_tol=tol)


def test_case_list_covers_the_references():
    for name in ("parameters", "fit", "standardized"):
        cases = _reference(f"sem_group_constraints_{name}")["case"]
        assert list(dict.fromkeys(cases)) == list(CASES), name


@pytest.mark.parametrize("case", CASES)
def test_warnings_match_lavaan(fits, case):
    """A definition of a label the groups share (c(a, a)) has an ambiguous standardized value:
    lavaan warns in parameterEstimates() and standardizedSolution(); a label written alone (a*x2)
    in a fit without group.equal labels every group (lav_model_pt warns); no other warnings."""
    caught = fits[case][3]
    expected = _reference("sem_group_constraints_warnings")
    expected = expected[expected["case"] == case]
    for stage in ("fit", "parameterEstimates", "standardizedSolution"):
        texts = [text.split("(): ", 1)[1] if text.startswith("lavaan->") else text
                 for text in expected.loc[expected["stage"] == stage, "text"]]
        assert caught[stage] == texts, stage


def test_report_cfa_lists_constraints_and_definitions(fits):
    """rwf's report_cfa (remove.eq = FALSE): the == and := rows between the groups' rows and the
    r2 rows, and the fit indices of the constrained fit."""
    fit = fits["scaled_defined"][0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = report_cfa(fit)
    expected = _reference("sem_group_constraints_report_parameters")
    tol = {c: (ESTIMATE_TOL, 5e-5) for c in ["est", "se", "ci.lower", "ci.upper", "std.lv",
                                             "std.all"]}
    tol["z"] = (ESTIMATE_TOL, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result["parameters"].reset_index(drop=True), expected,
                             column_tol=tol)
    measures = _reference("sem_group_constraints_report_fit_indices")
    assert result["fit_indices"].index.tolist() == measures["measure"].tolist()
    got = result["fit_indices"]["fit"].to_numpy(float)
    for measure, g, e in zip(measures["measure"], got, measures["value"]):
        tolerance = 1e-3 if measure == "pvalue" else ESTIMATE_TOL
        assert g == pytest.approx(e, rel=tolerance, abs=1e-10), measure
    # the modification indices under the user's constraint, as test_sem_report_group's
    expected = _reference("sem_group_constraints_report_modification_indices")
    got = result["modification_indices"]
    assert list(got.columns) == list(expected.columns)
    assert len(got) == len(expected)
    keys = ["lhs", "op", "rhs", "group"]
    want = expected[expected["mi"] > 1e-4].sort_values(keys).reset_index(drop=True)
    got = got[got["mi"] > 1e-4].sort_values(keys).reset_index(drop=True)
    tol = {c: (3e-3, 1e-3) for c in ["mi", "epc", "sepc.all", "ncp", "power"]}
    assert_matches_reference(got, want, column_tol=tol)


def test_check_heywood_takes_group_fits(fits):
    """rwf's check_heywood reads standardizedSolution(), which a group fit now has. With a
    definition of a label the groups share, R's check_heywood warns once (its parameterEstimates()
    standardizes nothing; checked with rwf e95f6335)."""
    result = check_heywood(fits["defined_partial"][0], verbose=False)
    assert result == {"has_issues": False, "issues": {}, "converged": True}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = check_heywood(fits["shared_label"][0], verbose=False)
    assert result == {"has_issues": False, "issues": {}, "converged": True}
    assert [str(w.message)[:50] for w in record] == ["the standardized value of the defined "
                                                     "parameter(s)"]


def test_group_labels_and_r_squared_names_as_r(group_data):
    """Group values that are numbers are R's as.character() of them (1e+05, 1e-04); report_cfa's
    r_squared columns are R's data.frame() names, where make.names keeps an already valid name
    (group "a.b") and gives the changed one ("a b") the suffix."""
    expected = _reference("sem_group_constraints_labels")
    data = group_data.copy()
    data["number"] = np.where(data["school"] == "Pasteur", 1e5, 1e-4)
    data["text"] = np.where(data["school"] == "Pasteur", "a b", "a.b")
    model = "visual =~ x1 + x2 + x3; " + TWO
    fit = _sem.cfa(model, data, group="number")
    assert fit.groups == expected.loc[expected["case"] == "number", "value"].tolist()
    result = report_cfa(_sem.cfa(model, data, group="text"))
    assert list(result["r_squared"].columns) == expected.loc[expected["case"] == "text",
                                                             "value"].tolist()


def test_definition_names_a_label_stops(group_data):
    with pytest.raises(ValueError, match="already a label"):
        _sem.cfa("visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; a1 := 2*a2", group_data,
                 group="school")


def test_without_constraints_keeps_the_statements():
    syntax = "F =~ x1 + a1*x2 + x3; a1 == 0.5; d := 2*a1\n a1 > 0; G =~ x4 + x5"
    assert _sem._without_constraints(syntax) == "F =~ x1 + a1*x2 + x3; G =~ x4 + x5"


def test_standardized_solution_single_group_without_definitions_is_unchanged(group_data):
    """A fit without definitions has no := rows and no label column (lavaan's)."""
    fit = _sem.cfa("visual =~ x1 + x2 + x3; " + TWO, group_data)
    result = fit.standardized_solution()
    assert list(result.columns) == ["lhs", "op", "rhs", "est.std", "se", "z", "pvalue",
                                    "ci.lower", "ci.upper"]
    assert result.index.tolist() == list(range(1, len(fit.table) + 1))
    assert isinstance(result, pd.DataFrame)


# the cases of mgi_cases in make_reference.R, section "SEM MULTI-GROUP INEQUALITIES IN REPORT_CFA
# AND MORE STANDARDIZED DEFINITIONS"
MORE = {
    "regression": ("sem", "visual =~ x1 + x2 + x3; " + TWO + " ; textual ~ c(b1, b2)*visual; "
                   "b1 == b2; d := b1 * 2", dict(group="school")),
    "intercepts": ("cfa", "visual =~ x1 + x2 + x3; x1 ~ c(i1, i2)*1; i1 == i2 + 0.2",
                   dict(group="school")),
    "varbound": ("cfa", "visual =~ x1 + x2 + x3; x3 ~~ c(v1, v2)*x3; v1 < 0.5",
                 dict(group="school")),
    "mediation": ("sem", "x4 ~ c(a1, a2)*x1; x7 ~ c(b1, b2)*x4 + x1; ind1 := a1*b1; "
                  "ind2 := a2*b2; diff := ind1 - ind2", dict(group="school")),
    "stdlv3": ("cfa", "visual =~ c(l1, l2, l3)*x1 + x2 + x3; l1 == l2; d := l3 - l1",
               dict(group="age3", std_lv=True)),
    "equal_user": ("cfa", "visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; d := a1 - a2",
                   dict(group="school", group_equal="loadings")),
    "mediation_single": ("sem", "x4 ~ a*x1; x7 ~ b*x4 + c*x1; ab := a*b; total := c + a*b",
                         dict()),
    "order_single": ("cfa", "visual =~ x1 + a*x2 + b*x3; " + TWO
                     + " ; a == b; d := a + 1; a > 0.1; e := a*3", dict()),
    # statements that go on to the next line, and comments with "<" or ";", next to the constraints of
    # groups (lavaan's statements, _lavaan_statements, in _group_syntax, _without_constraints and
    # _plain_labels)
    "continued": ("cfa", "visual =~ x1 + c(a1, a2)*x2 + x3 # loadings < 1\ntextual =~ x4 +\n  x5 + x6\n"
                  "a1 == a2", dict(group="school")),
    "continued_definition": ("cfa", "visual =~ x1 + c(a1, a2)*x2 + x3 ! a comment; with a semicolon\n"
                             "textual =~ x4 + c(b1, b2)*x5 +\n  x6\nd := a1 -\n  a2; b1 == b2",
                             dict(group="school")),
}


@pytest.fixture(scope="module")
def more_fits(group_data):
    """Each MORE case's fit, parameter estimates and standardized solution, without warnings (lavaan
    gives none)."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for case, (fun, model, options) in MORE.items():
            fit = getattr(_sem, fun)(model, group_data, **options)
            out[case] = (fit, fit.parameter_estimates(remove_eq=False, remove_ineq=False),
                         fit.standardized_solution())
    return out


def _with_groups(result):
    """The row numbers as a column, and lavaan's block and group (1) and an empty label at a fit
    without them, as the references have them (the tests take the references' columns)."""
    result = result.reset_index().rename(columns={"index": "row"})
    for column in ("block", "group"):
        if column not in result:
            result[column] = 1
    if "label" not in result:
        result["label"] = ""
    return result


@pytest.mark.parametrize("case", MORE)
def test_more_parameters_match_lavaan(more_fits, case):
    """The rows of a latent regression, an intercept, a variance bound (a row, its label is of
    c(...)), observed paths with fixed.x, std.lv with three groups and group.equal with labels of
    c(...): est, se, z, p and the standardized columns, lavaan's row numbers, blocks and groups."""
    expected = _case("sem_group_constraints_more_parameters", case)
    result = _with_groups(more_fits[case][1])
    tol = {c: (ESTIMATE_TOL, 5e-5) for c in ["est", "se", "std.lv", "std.all"]}
    tol["z"] = (ESTIMATE_TOL, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result[list(expected.columns)], expected, column_tol=tol)


@pytest.mark.parametrize("case", MORE)
def test_more_standardized_solution_matches_lavaan(more_fits, case):
    """standardizedSolution(): definitions of the labels of the second group (ind2 := a2*b2), of
    other definitions (diff := ind1 - ind2), after == and a simple bound (order_single), with
    delta-method standard errors and lavaan's row numbers."""
    expected = _case("sem_group_constraints_more_standardized", case)
    result = _with_groups(more_fits[case][2])
    tol = {c: (ESTIMATE_TOL, 5e-5) for c in ["est.std", "se", "ci.lower", "ci.upper"]}
    tol["z"] = (ESTIMATE_TOL, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result[list(expected.columns)], expected, column_tol=tol)


@pytest.mark.parametrize("case", MORE)
def test_more_fit_measures_match_lavaan(more_fits, case):
    expected = _case("sem_group_constraints_more_fit", case)
    got = more_fits[case][0].fit_measures()
    for measure, value in zip(expected["measure"], expected["value"]):
        # the mediations are saturated: lavaan's chisq and srmr are 0, pwf's within 1e-8
        assert got[measure] == pytest.approx(value, rel=ESTIMATE_TOL, abs=1e-6), measure


def test_more_case_list_covers_the_references():
    for name in ("parameters", "standardized", "fit"):
        cases = _reference(f"sem_group_constraints_more_{name}")["case"]
        assert list(dict.fromkeys(cases)) == list(MORE), name


@pytest.mark.parametrize("case", ["group", "single"])
def test_report_cfa_lists_inequalities(group_data, case):
    """rwf's report_cfa takes parameterEstimates() with remove.ineq = FALSE: the user's < and >
    rows are in its parameters table, with groups and without (pwf dropped them)."""
    model = {"group": "visual =~ x1 + c(a1, a2)*x2 + x3; " + TWO + " ; a1 > 1.2; d := a1 / a2",
             "single": "visual =~ x1 + a*x2 + b*x3; " + TWO + " ; b < a - 0.3; d := a - b"}[case]
    fit = _sem.cfa(model, group_data, **({"group": "school"} if case == "group" else {}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = report_cfa(fit)["parameters"]
    expected = _case("sem_group_constraints_inequality_report", case)
    result = _with_groups(result)
    assert (result["op"].isin(["<", ">"])).sum() == 1
    tol = {c: (ESTIMATE_TOL, 5e-5) for c in ["est", "se", "ci.lower", "ci.upper", "std.lv",
                                             "std.all"]}
    tol["z"] = (ESTIMATE_TOL, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result[list(expected.columns)], expected, column_tol=tol)


def test_make_names_as_r():
    """R's make.names(unique = TRUE), which names report_cfa's r_squared columns: names that were
    valid keep theirs, reserved words and missing values end with "." and a missing value, last in
    R's order(), gets the last suffix."""
    expected = _load_reference("sem_group_constraints_make_names", keep_default_na=False)
    for _, case in expected.groupby("case", sort=False):
        names = [None if missing else name for missing, name in zip(case["missing"], case["name"])]
        assert r_make_names(names) == case["made"].tolist(), names
