import contextlib

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference, assert_matches_reference
from pwf import _sem

# Same models as lavaan_cases in tests/reference/make_reference.R
LAVAAN_CASES = {
    "cfa2": ("E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", False),
    "cfa2_stdlv": ("E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", True),
    "sem": ("E =~ E1 + E2 + 0.8*E3 + E4; N =~ N1 + N2 + N3 + N4; A =~ A1 + A2 + A3; A ~ E + N; E1 ~~ E2", False),
}
# lavaan stops its optimizer at a relative tolerance of about 1e-6 to 1e-5; pwf converges further
ESTIMATE_TOL = 5e-5


@pytest.fixture(scope="module")
def lavaan_data():
    from conftest import _load_reference
    return _load_reference("lavaan_data")


@pytest.mark.parametrize("case", LAVAAN_CASES)
def test_parameter_estimates_match_lavaan(lavaan_data, reference, case):
    model, std_lv = LAVAAN_CASES[case]
    result = _sem.sem(model, lavaan_data, std_lv=std_lv).parameter_estimates()
    expected = reference(f"lavaan_{case}_parameters")
    tol = {c: (ESTIMATE_TOL, 1e-5) for c in ["est", "se", "z", "ci.lower", "ci.upper", "std.lv", "std.all"]}
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result, expected, column_tol=tol)


@pytest.mark.parametrize("case", LAVAAN_CASES)
def test_fit_measures_match_lavaan(lavaan_data, reference, case):
    model, std_lv = LAVAAN_CASES[case]
    result = _sem.sem(model, lavaan_data, std_lv=std_lv).fit_measures()
    expected = reference(f"lavaan_{case}_fit")
    assert list(result) == expected["measure"].tolist()
    got = np.array([result[m] for m in expected["measure"]], dtype=float)
    # chi-square p values this small move with the last digits of the optimum
    tolerance = np.where(expected["measure"] == "pvalue", 1e-3, ESTIMATE_TOL)
    for measure, g, e, t in zip(expected["measure"], got, expected["value"], tolerance):
        assert g == pytest.approx(e, rel=t, abs=1e-10), measure


def test_parse_rejects_unsupported(lavaan_data):
    with pytest.raises(ValueError, match="not the label of a free parameter"):
        _sem.sem("E =~ E1 + a*E2 + E3; z == 1", lavaan_data)
    with pytest.raises(ValueError, match="already a label"):
        _sem.sem("E =~ E1 + a*E2 + E3; a := 2", lavaan_data)


def test_listwise_deletion(lavaan_data):
    data = lavaan_data.copy()
    data.loc[[0, 5, 9], "E2"] = np.nan
    fit = _sem.cfa("E =~ E1 + E2 + E3 + E4 + E5", data)
    assert fit.n == len(data) - 3


@pytest.mark.parametrize("case", ["cfa2", "sem"])
def test_modification_indices_match_lavaan(lavaan_data, reference, case):
    model, std_lv = LAVAAN_CASES[case]
    result = _sem.sem(model, lavaan_data, std_lv=std_lv).modification_indices()
    expected = reference(f"lavaan_{case}_modindices", keep_default_na=False, na_values=["NA"])
    assert len(result) == len(expected)
    # rows of free parameters have indices of about 0, whose order is numerical noise; compare the rest
    informative = expected["mi"] > 1e-4
    assert result["mi"].is_monotonic_decreasing
    # rows whose indices agree to 4 digits can swap places, so match rows by parameter
    keys = ["lhs", "op", "rhs"]
    want = expected[informative].sort_values(keys).reset_index(drop=True)
    got = result[result["mi"] > 1e-4].sort_values(keys).reset_index(drop=True)
    # indices are differences of the score at the optimum, so lavaan's looser convergence shows more here
    tol = {c: (1e-3, 1e-6) for c in ["mi", "epc", "sepc.all", "ncp", "power"]}
    assert_matches_reference(got, want, column_tol=tol)


@pytest.mark.parametrize("case", ["cfa2", "sem"])
def test_predict_matches_lavaan(lavaan_data, reference, case):
    model, std_lv = LAVAAN_CASES[case]
    scores = _sem.sem(model, lavaan_data, std_lv=std_lv).predict()
    np.testing.assert_allclose(scores.to_numpy(), reference(f"lavaan_{case}_predict").to_numpy(), atol=5e-5)


FIML_MODEL = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5"
# lavaan's warning (lav_data_full) on lavaan_fiml_data with missing = "ml": its row 7 is empty
EMPTY_CASE = r"^some cases are empty and will be ignored: 7\.$"


@pytest.fixture(scope="module")
def fiml_fit():
    from conftest import _load_reference
    with pytest.warns(UserWarning, match=EMPTY_CASE):
        return _sem.sem(FIML_MODEL, _load_reference("lavaan_fiml_data"), missing="ml")


def test_fiml_parameter_estimates(fiml_fit, reference):
    expected = reference("lavaan_fiml_parameters", keep_default_na=False, na_values=["NA"])
    assert fiml_fit.n == 299  # the respondent without any answer is dropped, as in lavaan
    tol = {c: (ESTIMATE_TOL, 1e-5) for c in ["est", "se", "z", "ci.lower", "ci.upper", "std.lv", "std.all"]}
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(fiml_fit.parameter_estimates(), expected, column_tol=tol)


def test_fiml_fit_measures(fiml_fit, reference):
    result = fiml_fit.fit_measures()
    expected = reference("lavaan_fiml_fit")
    assert list(result) == expected["measure"].tolist()
    for measure, value in zip(expected["measure"], expected["value"]):
        assert result[measure] == pytest.approx(value, rel=1e-6, abs=1e-10), measure  # measured: 5e-8


def test_fiml_modification_indices(fiml_fit, reference):
    result = fiml_fit.modification_indices()
    expected = reference("lavaan_fiml_modindices", keep_default_na=False, na_values=["NA"])
    assert len(result) == len(expected)
    keys = ["lhs", "op", "rhs"]
    want = expected[expected["mi"] > 1e-4].sort_values(keys).reset_index(drop=True)
    got = result[result["mi"] > 1e-4].sort_values(keys).reset_index(drop=True)
    assert_matches_reference(got, want, column_tol={c: (1e-3, 1e-6) for c in ["mi", "epc", "sepc.all", "ncp", "power"]})


def test_fiml_predict(fiml_fit, reference):
    expected = reference("lavaan_fiml_predict").drop(index=6)  # row 7 in R has no answers
    np.testing.assert_allclose(fiml_fit.predict().to_numpy(), expected.to_numpy(), atol=5e-5)


# Same models as labels_cases in tests/reference/make_reference.R: shared labels, == constraints, := definitions
LABEL_CASES = {
    "equal": ("E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + b*N2 + b*N3 + N4 + N5", {}),
    "constraint": ("E =~ E1 + l2*E2 + l3*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; l2 == l3 + 0.2", {}),
    "variances": ("E =~ E1 + E2 + E3; E1 ~~ v*E1; E2 ~~ v*E2; E3 ~~ v*E3", {}),
    "combined": ("E =~ E1 + a*E2 + a*E3 + l4*E4; N =~ N1 + N2 + l3*N3 + N4; A =~ A1 + A2 + A3; def1 := l4*2; "
                 "N ~ r*E; l4 == -l3 - 0.4; A ~ s*N; ind := r*s; N2 ~~ v*N2; N4 ~~ v*N4", {}),
    "stdlv": ("E =~ a*E1 + a*E2 + a*E3 + E4 + E5", {"std_lv": True}),
    "fixed_label": ("E =~ a*E1 + a*E3 + E2 + E4 + E5", {}),  # a label shared with the fixed marker fixes E3 too
    "fiml": ("E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", {"missing": "ml"}),
}
# lavaan's optimizer stops a little earlier on constrained models (its chi-square is a hair above pwf's)
LABEL_TOL = 1e-4


@pytest.fixture(scope="module")
def label_fits(lavaan_data):
    from conftest import _load_reference
    fiml_data = _load_reference("lavaan_fiml_data")
    fits = {}
    for case, (model, kwargs) in LABEL_CASES.items():
        if kwargs.get("missing") == "ml":
            with pytest.warns(UserWarning, match=EMPTY_CASE):
                fits[case] = _sem.sem(model, fiml_data, **kwargs)
        else:
            fits[case] = _sem.sem(model, lavaan_data, **kwargs)
    return fits


@pytest.mark.parametrize("case", LABEL_CASES)
def test_labelled_parameter_estimates_match_lavaan(label_fits, reference, case):
    """Equal values and standard errors under shared labels and constraints, := rows with delta-method standard
    errors and standardized values, the label column and lavaan's row numbers (its hidden == rows skipped)."""
    result = label_fits[case].parameter_estimates()
    expected = reference(f"labels_{case}_parameters", keep_default_na=False, na_values=["NA"])
    assert [str(i) for i in result.index] == expected["row"].astype(str).tolist()
    assert_matches_reference(result, expected.drop(columns="row"), rtol=LABEL_TOL, atol=LABEL_TOL / 10)


@pytest.mark.parametrize("case", LABEL_CASES)
def test_labelled_fit_measures_match_lavaan(label_fits, reference, case):
    """npar counts the free parameters less the constraints, so df gains one for each."""
    result = label_fits[case].fit_measures()
    expected = reference(f"labels_{case}_fit").set_index("measure")["value"]
    for name in ["npar", "chisq", "df", "pvalue", "cfi", "tli", "rmsea", "srmr", "aic", "bic", "logl"]:
        assert result[name] == pytest.approx(expected[name], rel=LABEL_TOL, abs=1e-8), name


@pytest.mark.parametrize("case", LABEL_CASES)
def test_labelled_modification_indices_match_lavaan(label_fits, reference, case):
    """Under the constraints, as lavaan's, for the same rows and with lavaan's row numbers, which count its
    rows of definitions and constraints."""
    result = label_fits[case].modification_indices()
    expected = reference(f"labels_{case}_modindices", keep_default_na=False, na_values=["NA"])
    assert sorted(str(i) for i in result.index) == sorted(expected["row"].astype(str))
    got = result.assign(row=[str(i) for i in result.index]).set_index("row")
    want = expected.assign(row=expected["row"].astype(str)).set_index("row").loc[got.index]
    assert (got[["lhs", "op", "rhs"]] == want[["lhs", "op", "rhs"]]).all().all()
    # indices are differences of the score at the optimum, so lavaan's earlier stop shows more here
    np.testing.assert_allclose(got["mi"], want["mi"], rtol=3e-3, atol=1e-3)


def test_definitions_and_constraints_hold(label_fits):
    """The fitted values keep the constraints exactly, and a := row is its expression of the estimates."""
    fit = label_fits["combined"]
    values = {p.label: p.value for p in fit.table if p.label}
    assert values["l4"] == pytest.approx(-values["l3"] - 0.4, abs=1e-12)
    loadings = {p.rhs: p.value for p in fit.table if p.op == "=~"}
    assert loadings["E2"] == loadings["E3"]
    estimates = fit.parameter_estimates().set_index("lhs")
    assert estimates.loc["ind", "est"] == pytest.approx(values["r"] * values["s"], rel=1e-12)
    assert fit.npar == len(fit.free) - 3  # two shared labels and one constraint


# ---------------------------------------------------------------- a Sigma that is not positive definite
# make_reference.R, "SEM NOT POSITIVE DEFINITE"
PD_DATA = {"listwise": "lavaan_data", "ml": "lavaan_fiml_data"}
PD_START_MODEL = "F =~ E1 + E2 + E3 + E4; E1 ~~ start(-5)*E1; E2 ~~ start(-5)*E2"


def _without_r2(table):
    return table[table["op"] != "r2"].reset_index(drop=True)


def _same_rows(result, expected):
    return (result[["lhs", "op", "rhs"]].to_numpy().tolist()
            == expected[["lhs", "op", "rhs"]].fillna("").to_numpy().tolist())


def test_vmmin_is_r_optim_bfgs():
    """_sem._vmmin wraps _rcompat.r_optim_bfgs (both are R's vmmin): ?optim's Rosenbrock example
    with optim's defaults gives R's par and its 43 gradient evaluations (iterations), bit for bit
    the same as the wrapped port, also with the SEM settings (reltol 1e-12)."""
    from pwf._rcompat import r_optim_bfgs

    def fr(x):
        return 100 * (x[1] - x[0] * x[0]) ** 2 + (1 - x[0]) ** 2

    def grr(x):
        return np.array([-400 * x[0] * (x[1] - x[0] * x[0]) - 2 * (1 - x[0]),
                         200 * (x[1] - x[0] * x[0])])

    par, value, iterations = _sem._vmmin(fr, grr, [-1.2, 1], maxit=100,
                                         reltol=1.490116119384765625e-08)
    np.testing.assert_allclose(par, [0.99999999690491403, 0.999999993797419], rtol=1e-12)
    assert iterations == 43
    for reltol, maxit in ((1.490116119384765625e-08, 100), (1e-12, 10000)):
        expected = r_optim_bfgs(fr, grr, [-1.2, 1], reltol=reltol, maxit=maxit)
        par, value, iterations = _sem._vmmin(fr, grr, [-1.2, 1], maxit=maxit, reltol=reltol)
        np.testing.assert_array_equal(par, expected["par"])
        assert value == expected["value"] and iterations == expected["counts"][1]


def test_positive_definite_is_a_cholesky_test():
    """A positive determinant is not enough (two negative eigenvalues), and numpy's Cholesky can return a NaN
    factor instead of an error, so a NaN or infinite Sigma must fail too."""
    two_negative = np.diag([-1.0, -2.0, 3.0])
    assert np.linalg.det(two_negative) > 0
    assert not _sem._positive_definite(two_negative)
    assert not _sem._positive_definite(np.full((2, 2), np.nan))
    assert not _sem._positive_definite(np.array([[np.inf, 0.0], [0.0, 1.0]]))
    assert _sem._positive_definite(np.array([[2.0, 0.5], [0.5, 1.0]]))


@pytest.mark.parametrize("missing", ["listwise", "ml"])
def test_objective_is_infinite_where_sigma_is_not_positive_definite(lavaan_data, missing):
    """lavaan's objective is Inf where Sigma is not positive definite (lav_model_objective), for ML and FIML. Two
    residual variances of -5 give two negative eigenvalues and so a positive determinant, which a determinant
    test lets through: on complete data FIML has one pattern, the whole Sigma."""
    fit = _sem.cfa("F =~ E1 + E2 + E3 + E4", lavaan_data, missing=missing)
    theta = np.array([prm.value for prm in fit.free])
    for i, prm in enumerate(fit.free):
        if prm.op == "~~" and prm.lhs == prm.rhs and prm.lhs in ("E1", "E2"):
            theta[i] = -5.0
    sigma = fit.implied(theta)
    assert np.sum(np.linalg.eigvalsh(sigma) < 0) == 2 and np.linalg.det(sigma) > 0
    objective = fit._fiml_objective if missing == "ml" else fit._discrepancy
    assert objective(theta) == np.inf


@pytest.mark.parametrize("missing", PD_DATA)
def test_starting_values_that_are_not_positive_definite_are_not_estimated(missing):
    """lav_model_est() warns, does not estimate, reports converged FALSE with missing standard
    errors, and fitMeasures() stops. Each of lavaan's default optim.attempts = 4 warns, and the
    estimates are the last attempt's starting values in the optimizer's metric: start = "simple"
    times the standardized parscale."""
    status = _load_reference("sem_pd_start_status").set_index(["missing", "attempts"])
    status = status.loc[(missing, 4)]
    empty = (pytest.warns(UserWarning, match=EMPTY_CASE) if missing == "ml"
             else contextlib.nullcontext())
    not_pd = r"initial model-implied matrix \(Sigma\) is not positive definite"
    with empty, pytest.warns(UserWarning, match=not_pd) as record:
        fit = _sem.cfa(PD_START_MODEL, _load_reference(PD_DATA[missing]), missing=missing)
    assert sum("not positive definite" in str(w.message) for w in record) == status["not_pd_warnings"]
    assert fit.converged == status["converged"]
    with pytest.raises(RuntimeError, match=status["fit_error"]):
        fit.fit_measures()
    expected = _load_reference(f"sem_pd_start_{missing}_parameters_default")
    result = _without_r2(fit.parameter_estimates())
    assert _same_rows(result, expected)
    np.testing.assert_allclose(result["est"].to_numpy(float), expected["est"].to_numpy(float), rtol=1e-10,
                               atol=1e-12)
    np.testing.assert_array_equal(result["se"].to_numpy(float), expected["se"].to_numpy(float))


PD_LATENT_MEANS = ("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; "
                   "x1 ~ 0*1; x4 ~ 0*1; x7 ~ 0*1; visual ~ 1; textual ~ 1; speed ~ 1")
PD_FIML_CASES = {
    "latmean": (PD_LATENT_MEANS, "sem_pd_fiml_hs_data", 0),
    "latmean_far": (PD_LATENT_MEANS, "sem_pd_fiml_hs_data", 20),
    "heywood": ("F =~ a1 + a2 + a3; G =~ b1 + b2 + b3; G ~ F", "sem_pd_fiml_heywood_data", 0),
}


@pytest.mark.parametrize("case", PD_FIML_CASES)
def test_fiml_optimum_next_to_a_singular_sigma_matches_lavaan(case):
    """Without the positive-definite test in the FIML objective these ended at chisq -1e15, -7e12 and -1e14: the
    optimizer reached a Sigma that is not positive definite, where every missing-data pattern's part still had a
    positive determinant."""
    model, data, shift = PD_FIML_CASES[case]
    fit = _sem.sem(model, _load_reference(data) + shift, missing="ml")
    expected = _load_reference(f"sem_pd_fiml_{case}_fit").set_index("measure")["value"]
    got = fit.fit_measures()
    for measure in ["chisq", "df", "logl", "cfi", "tli", "rmsea", "srmr", "aic", "bic"]:
        assert got[measure] == pytest.approx(expected[measure], rel=1e-6), measure
    reference = _load_reference(f"sem_pd_fiml_{case}_parameters")
    parameters = _without_r2(fit.parameter_estimates())
    assert _same_rows(parameters, reference)
    for column in ["est", "se", "std.all"]:
        np.testing.assert_allclose(parameters[column].to_numpy(float), reference[column].to_numpy(float),
                                   rtol=1e-4, atol=1e-5, err_msg=column)
