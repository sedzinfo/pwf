"""
lavaan syntax that lavaan 0.7-4 reads and refuses, and single-group edge cases of the ML fit,
against make_reference.R, "SEM SYNTAX STATEMENTS AND SINGLE-GROUP EDGE CASES": the statement
splitter (_ordinal._lavaan_statements, used by _sem._parse, _ordinal.parse_lavaan,
_sem._group_syntax and simulate_data's thresholds) against lavaanify()'s user rows and errors;
fits on Holzinger-Swineford x1-x6 with a statement continued over lines, quoted labels, a
saturated model (chisq 0), an unidentified model (no standard errors), a singular information
with labels, and sample covariances that are not positive definite.
"""
import re
import warnings

import numpy as np
import pytest

from conftest import _load_reference
from pwf import _ordinal, _sem

SYNTAX = {
    "continued_plus": "F =~ 1*x1 + 0.8*x2 +\n 0.6*x3",
    "continued_operator": "F =~\n x1 + x2\n x3 ~~ x3",
    "next_plus": "F =~ x1 + x2\n + x3",
    "next_star": "F =~ x1 + 0.5\n*x2",
    "comment_semicolon": "F =~ x1 + x2 + x3 # a; b\nx1 ~~ x2",
    "comment_bang": "F =~ x1 + x2 + x3 ! a; b\nx1 ~~ x2",
    "several": "F =~ x1 + x2 + x3; x1 ~~ x2",
    "blank_lines": "\n\nF =~ x1 + x2 + x3\n\n\n  x1 ~~ x2\n\n",
    "quoted": 'F =~ x1 + "a#b"*x2 + x3',
    "quoted_semicolon": "F =~ x1 + 'a;b'*x2 + x3",
    "label_function": 'F =~ x1 + label("a"\n)*x2 + equal("a")*x3',
    "comment_end": "F =~ x1 + x2 + x3 # end",
    "comment_line": "# first\nF =~ x1 + x2 + x3",
    "defined": "F =~ x1 + a*x2 + b*x3\nab :=\n a*b",
    "constraint": "F =~ x1 + a*x2 + b*x3\na ==\n b",
    "start_parenthesis": "F =~ x1 + start(\n0.5)*x2 + x3",
    "double_semicolon": "F =~ x1 + x2 + x3;;\n;x1 ~~ x2;",
    "crlf": "F =~ x1 + x2 +\r\n x3\r\nx1 ~~ x2",
    "two_left": "F + G =~ x1 + x2",
    "next_plus_number": "F =~ x1 + x2\n+0.6*x3",
    "semicolon_after_plus": "F =~ x1 + x2 +; x3",
    "dangling_plus": "F =~ x1 + x2 +",
    "no_operator": "F =~ x1 + x2 + x3\nx4",
    "minus_next": "F =~ x1 + x2\n- x3",
    "spaced_operator": "F = ~ x1 + x2",
    "two_names": "F =~ x1 x2",
    "single_equal": "F = x1",
    "blank_first": "\nF =~ x1 + x2\nx4",
}


def _conditions(case, kind):
    table = _load_reference("sem_syntax_edge_conditions", keep_default_na=False)
    return table[(table["case"] == case) & (table["kind"] == kind)]["text"].tolist()


def _rows(model):
    """_parse's statements and extras as lavaanify()'s user rows (lhs, op, rhs, free, ustart,
    label)."""
    statements, extras = _sem._parse(model)
    rows = []
    for row in statements:
        fixed = row["fixed"] is not None and not row["free"]
        value = row["fixed"] if fixed else row["start"]
        rows.append((row["lhs"], row["op"], row["rhs"], int(not fixed), value, row["label"]))
    for row in extras:
        label = row["lhs"] if row["op"] == ":=" else ""
        rows.append((row["lhs"], row["op"], row["rhs"], 0, None, label))
    return rows


@pytest.mark.parametrize("case", SYNTAX)
def test_statements_as_lavaanify(case):
    """The statements lavaan reads give lavaanify()'s user rows; the others lavaan's error."""
    errors = _conditions(case, "error")
    if errors:  # lavaan's text, with the line and the "^" under the place (spaces collapsed)
        with pytest.raises(ValueError) as caught:
            _sem._parse(SYNTAX[case])
        assert re.sub(r"\s+", " ", str(caught.value)).strip() == errors[0]
        return
    table = _load_reference("sem_syntax_edge_rows", keep_default_na=False)
    table = table[table["case"] == case]
    columns = ["lhs", "op", "rhs", "free", "ustart", "label"]
    expected = [(lhs, op, rhs, int(free), None if ustart == "NA" else float(ustart), label)
                for lhs, op, rhs, free, ustart, label in table[columns].itertuples(index=False)]
    assert _rows(SYNTAX[case]) == expected


@pytest.mark.parametrize(("model", "place"), [
    # the ends of lavaan 0.7-4's conditionMessage(), after "lavaan->lav_parse_...():"
    ("F =~ x1 x2", "at line 1, pos 9\nF =~ x1 x2\n        ^"),
    ("F =~ x1\n\tx2", "at line 2, pos 2\n\tx2\n ^"),
    ("  F =~ x1 + x2 +  ", "at line 1, pos 16\n  F =~ x1 + x2 +  \n               ^"),
])
def test_errors_show_the_line_as_lavaan(model, place):
    """lav_parse_txtloc: the line of the syntax under the message, and a "^" under the place."""
    with pytest.raises(ValueError) as caught:
        _sem._parse(model)
    assert str(caught.value).endswith(place)


def test_the_other_readers_split_as_lavaan():
    """parse_lavaan, _group_syntax and simulate_data's threshold lines read the same
    statements."""
    model = "F =~ x1 + c(0.8)*x2 +\n x3 # a; b\nx1 | -0.5*t1 +\n 0.5*t2"
    statements, _ = _ordinal.parse_lavaan(model)
    assert [(s["lhs"], s["op"], s["rhs"], s["fixed"]) for s in statements] == [
        ("F", "=~", "x1", None), ("F", "=~", "x2", 0.8), ("F", "=~", "x3", None),
        ("x1", "|", "t1", -0.5), ("x1", "|", "t2", 0.5)]
    expected = "F =~ x1 + 0.8*x2 + x3; x1 | -0.5*t1 +  0.5*t2"
    assert _sem._group_syntax(model, 2) == [expected] * 2
    assert _sem._simulate_thresholds(model) == ("F =~ x1 + c(0.8)*x2 +  x3",
                                                {"x1": [-0.5, 0.5]})


FITS = {
    "continued": "visual =~ x1 + x2 +\n x3 # a; b\ntextual =~ x4 +\n x5 + x6 ! c; d\n"
                 " visual ~~ textual",
    "quoted": "visual =~ x1 + \"a#b\"*x2 + 'a#b'*x3; textual =~ x4 + x5 + x6",
    "saturated": "f1 =~ x1 + x2 + x3",
}


@pytest.fixture(scope="module")
def data():
    return _load_reference("sem_constraints_data")


def _parameters(case):
    expected = _load_reference("sem_syntax_edge_parameters", keep_default_na=False)
    return expected[expected["case"] == case]


def _measures(case):
    measures = _load_reference("sem_syntax_edge_fit")
    return measures[measures["case"] == case].set_index("measure")["value"]


@pytest.mark.parametrize("case", FITS)
def test_fits_match_lavaan(data, case):
    expected = _parameters(case)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = _sem.cfa(FITS[case], data)
    result = fit.parameter_estimates()
    result = result[result["op"] != "r2"]
    names = ["lhs", "op", "rhs"]
    assert result[names].to_numpy().tolist() == expected[names].to_numpy().tolist()
    for column in ["est", "se"]:
        np.testing.assert_allclose(result[column].to_numpy(float),
                                   expected[column].to_numpy(float), rtol=1e-5, atol=1e-6,
                                   err_msg=column)
    measures = _measures(case)
    got = fit.fit_measures()
    for measure in ["chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr", "logl", "aic", "bic"]:
        if np.isnan(measures[measure]):
            assert np.isnan(got[measure]), measure
        else:  # lavaan's nlminb leaves residuals of about 1e-8 in a saturated model
            assert got[measure] == pytest.approx(measures[measure], rel=1e-6, abs=1e-7), measure
    if case == "saturated":  # lavaan's objective has no negative values (lav_model_objective_ml)
        assert got["chisq"] == 0 and got["fmin"] == 0


def test_unidentified_model_has_no_standard_errors_as_lavaan(data):
    """cfa("f1 =~ x1 + x2"): lavaan fits it (a point on the ridge that depends on the
    optimizer's path), warns that it could not compute standard errors and reports converged
    TRUE; the fit itself is identified."""
    expected = _parameters("unidentified")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = _sem.cfa("f1 =~ x1 + x2", data)
    assert [str(w.message) for w in caught] == _conditions("unidentified", "warning")
    assert fit.converged and bool(expected["converged"].iloc[0])
    result = fit.parameter_estimates()
    result = result[result["op"] != "r2"]
    assert np.isnan(result["se"].to_numpy(float)[1:]).all() and result["se"].iloc[0] == 0
    measures = _measures("unidentified")
    got = fit.fit_measures()
    assert list(got) == list(measures.index)
    for measure, value in measures.items():  # df < 0: no test statistic, nor measures built on it
        if np.isnan(value):
            assert np.isnan(got[measure]), measure
        else:  # the residuals are nlminb's rounding, about 1e-8
            assert got[measure] == pytest.approx(value, rel=1e-6, abs=1e-6), measure
    # rwf's check_heywood: no issues, converged
    from pwf.glm_irt_t import check_heywood
    heywood = _load_reference("sem_syntax_edge_heywood").iloc[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = check_heywood(fit, verbose=False)
    assert (result["has_issues"], result["converged"], len(result["issues"])) == (
        bool(heywood["has_issues"]), bool(heywood["converged"]), int(heywood["issues"]))


def test_singular_information_with_labels_takes_lavaan_ginv(data):
    """With labels lavaan inverts the bordered information with MASS::ginv and warns that the
    vcov is not positive definite (its smallest eigenvalue is rounding noise, so only the text
    before it is compared). The point on the ridge is the optimizer's, as in the unidentified
    model."""
    expected = _parameters("labels_singular")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = _sem.cfa("f1 =~ x1 + a*x2; f2 =~ x3 + a*x4; f1 ~~ 0*f2", data)
    texts = [str(w.message) for w in caught]
    lavaan = _conditions("labels_singular", "warning")
    assert len(texts) == len(lavaan) == 1
    assert texts[0].split("(= ")[0] == lavaan[0].split("(= ")[0]
    result = fit.parameter_estimates()
    result = result[result["op"] != "r2"]
    assert np.isfinite(result["se"].to_numpy(float)).all()
    assert np.isfinite(expected["se"].to_numpy(float)).all()
    measures = _measures("labels_singular")
    got = fit.fit_measures()
    for measure in ["npar", "df", "chisq", "logl"]:
        assert got[measure] == pytest.approx(measures[measure], rel=1e-6), measure


def test_sample_covariance_not_positive_definite_as_lavaan(data):
    """lav_samp_icov: four complete rows stop; a fixed.x predictor twice another warns (1e-5
    added to the predictors' variances), and lavaan then does not fit (Sigma's predictor block
    is singular)."""
    (error,) = _conditions("few_rows", "error")
    with pytest.raises(ValueError, match=re.escape(error)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _sem.cfa("f1 =~ x1 + x2 + x3; f2 =~ x4 + x5 + x6", data.iloc[:4])
    twice = data.copy()
    twice["z1"] = twice["x1"]
    twice["z2"] = 2 * twice["x1"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = _sem.sem("f2 =~ x4 + x5 + x6; f2 ~ z1 + z2", twice)
    lavaan = [re.sub(r" \.$", ".", text) for text in _conditions("twice_x", "warning")]
    assert [str(w.message) for w in caught] == lavaan
    assert not fit.converged


@pytest.mark.parametrize("change, stops", [
    (lambda frame: frame.assign(x6=frame["x5"]), True),
    (lambda frame: frame.assign(x6=2 * frame["x5"]), True),
    (lambda frame: frame.assign(x6=frame["x4"] + frame["x5"]), False),
    (lambda frame: frame.assign(x6=frame["x4"] - frame["x5"]), False),
    (lambda frame: frame.iloc[:5], True),
    (lambda frame: frame.iloc[:6], False),
], ids=["x6 = x5", "x6 = 2 x5", "x6 = x4 + x5", "x6 = x4 - x5", "5 rows", "6 rows"])
def test_singular_sample_covariance_stops_where_lavaan_stops(data, change, stops):
    """lavaan 0.7-4 on R 4.6.2: the last bits decide whether R's chol() stops for a singular covariance
    (r_chol)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if stops:
            with pytest.raises(ValueError, match="sample covariance matrix is not positive-definite"):
                _sem.cfa("f1 =~ x1 + x2 + x3; f2 =~ x4 + x5 + x6", change(data))
        else:
            _sem.cfa("f1 =~ x1 + x2 + x3; f2 =~ x4 + x5 + x6", change(data))


@pytest.mark.parametrize("sigma, expected", [
    # R 4.6.2: chol2inv(chol(sigma)), where chol() finds a factor, and MASS::ginv(sigma), where not
    ([[2, 1], [1, 1 / 2]],
     [[2251799813685247.5, -4503599627370494.5], [-4503599627370494.5, 9007199254740990]]),
    ([[3, 1], [1, 1 / 3]], [[0.27, 0.09], [0.09, 0.03]]),
])
def test_inverse_of_a_singular_covariance_as_lavaan(sigma, expected):
    """A pivot of exactly 0, where numpy's inv() raises LinAlgError."""
    np.testing.assert_allclose(_sem._inverse(np.array(sigma)), expected, rtol=1e-12)


SIGNS = {
    "scientific": "F =~ x1 + 1e-1*x2 + 2.5E+0*x3",
    "plus_after_operator": "F =~ x1 + x2 + x3\nx1 ~~ +0.5*x1",
    "plus_first": "F =~ +0.5*x1 + x2",
    "plus_plus": "F =~ x1 + +0.5*x2 + x3",
    "exponent_start": "F =~ x1 + start(1E+0)*x2 + x3",
    "exponent_constraint": "F =~ x1 + a*x2 + b*x3\na == 1e+0*b",
    "next_operator": "F =~ x1 + x2\n=~ x3",
    "two_operators": "F =~ x1 ~ x2",
    "minus_end": "F =~ x1 + x2 -\n x3",
}


def _signs(case, kind):
    table = _load_reference("sem_syntax_signs_conditions", keep_default_na=False)
    return table[(table["case"] == case) & (table["kind"] == kind)]["text"].tolist()


@pytest.mark.parametrize("case", SIGNS)
def test_number_signs_and_terms_as_lavaanify(case):
    """The sign of a number after an operator or in its exponent is the number's, not a "+"
    between terms; a term of several elements without "*" is lavaan's "invalid formula right
    hand side" (make_reference.R, "SEM SYNTAX NUMBER SIGNS AND MORE SINGLE-GROUP EDGE
    CASES")."""
    errors = _signs(case, "error")
    if errors:
        with pytest.raises(ValueError) as caught:
            _sem._parse(SIGNS[case])
        assert re.sub(r"\s+", " ", str(caught.value)).strip() == errors[0]
        return
    table = _load_reference("sem_syntax_signs_rows", keep_default_na=False)
    table = table[table["case"] == case]
    columns = ["lhs", "op", "rhs", "free", "ustart", "label"]
    expected = [(lhs, op, rhs, int(free), None if ustart == "NA" else float(ustart), label)
                for lhs, op, rhs, free, ustart, label in table[columns].itertuples(index=False)]
    assert _rows(SIGNS[case]) == expected


@pytest.mark.parametrize(("case", "model"), [
    ("unidentified_df", "f1 =~ x1 + x2; f2 =~ x3 + x4; f1 ~~ 0*f2"),
    ("equal_singular", "f1 =~ x1 + a*x2; f2 =~ x3 + b*x4; f1 ~~ 0*f2; a == b"),
])
def test_singular_fits_with_degrees_of_freedom_as_lavaan(data, case, model):
    """An unidentified model with df > 0 keeps its test statistic; with "a == b" lavaan takes
    MASS::ginv of the bordered information. The warnings (up to the eigenvalue, which is rounding
    noise) and the fit measures are lavaan's; the point on the ridge is the optimizer's."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = _sem.cfa(model, data)
    assert [str(w.message).split("(= ")[0] for w in caught] == [
        text.split("(= ")[0] for text in _signs(case, "warning")]
    assert fit.converged and _signs(case, "converged") == ["TRUE"]
    result = fit.parameter_estimates()
    se = result[result["op"].isin(["=~", "~~"])]["se"].to_numpy(float)
    assert np.isnan(se).any() if case == "unidentified_df" else np.isfinite(se).all()
    measures = _load_reference("sem_syntax_signs_fit")
    measures = measures[measures["case"] == case].set_index("measure")["value"]
    got = fit.fit_measures()
    for measure in ["npar", "chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr", "logl", "aic",
                    "bic"]:
        assert got[measure] == pytest.approx(measures[measure], rel=1e-6, abs=1e-7), measure


def test_fiml_with_a_singular_covariance_warns(data):
    """x3 = x1 + x2 with missing values: pwf gives lavaan's warning that the EM covariance is singular.
    lavaan then does not converge. pwf's optimizer stops where rounding ends its path to a singular
    Sigma: its estimates and standard errors change with the processor (the log-likelihood by 150), so
    they are not compared."""
    frame = data.copy()
    frame.loc[[0, 4, 8], "x1"] = np.nan
    frame.loc[[1, 6], "x2"] = np.nan
    frame["x3"] = frame["x1"] + frame["x2"]
    lavaan = _signs("fiml_sum", "warning")
    assert len(lavaan) == 2 and _signs("fiml_sum", "converged") == ["FALSE"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _sem.cfa("f1 =~ x1 + x2 + x3", frame, missing="ml")
    assert str(caught[0].message) == lavaan[0]


@pytest.mark.parametrize("small, listed", [([0], '"V1"'), ([0, 2], '("V1", "V3")')])
def test_em_covariance_with_small_variances_names_them_as_lavaan(small, listed):
    """lavaan 0.7-4 of HolzingerSwineford1939's x1 to x3 with missing = "ml", x1 (and x3) divided by
    1000."""
    sigma = np.eye(3)
    sigma[small, small] = 1e-6
    with pytest.warns(UserWarning) as caught:
        _sem._warn_singular_em(sigma)
    assert [str(w.message) for w in caught] == [
        "The EM estimated variance-covariance matrix (Sigma) is (near) singular: the variances of some "
        f"variables are (near) zero: {listed}. This may cause numerical instabilities; interpret the "
        "results with caution."]
