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


RUNAWAY_MODEL = "E =~ E1 + a*E2 + a*E3 + E4; N =~ N1 + b*N2 + b*N3 + N4"


@pytest.mark.parametrize("case", ["labels", "labels_ms", "three"])
def test_runaway_optimum_is_retried_as_lavaan(case):
    """BFGS from the starting values ran away (N1 ~~ N1 -1419, N ~~ N 1421, chisq 902.91);
    lavaan's optim.attempts retry such a fit (lav_model_est_runaway) and reach chisq 894.53, both
    latent variances negative. With meanstructure lavaan gets there only at its 4th attempt. With
    one label on three loadings (three) only lavaan's 4th attempt in lavaan's own metric gets
    out of the runaway (chisq 518.69 before) to chisq 504.81."""
    model = "E =~ E1 + a*E2 + a*E3 + a*E4" if case == "three" else RUNAWAY_MODEL
    fit = _sem.cfa(model, _load_reference("lavaan_data"), meanstructure=case == "labels_ms")
    expected = _load_reference(f"sem_runaway_{case}_fit").set_index("measure")["value"]
    got = fit.fit_measures()
    for measure in ["npar", "chisq", "df", "cfi", "rmsea", "logl", "aic", "srmr"]:
        assert got[measure] == pytest.approx(expected[measure], rel=1e-6), measure
    parameters = fit.parameter_estimates()
    reference = _load_reference(f"sem_runaway_{case}_parameters")
    parameters = parameters[parameters["op"] != "r2"]
    assert parameters[["lhs", "op", "rhs"]].to_numpy().tolist() == \
        reference[["lhs", "op", "rhs"]].fillna("").to_numpy().tolist()
    for column in ["est", "se", "std.all"]:
        np.testing.assert_allclose(parameters[column].to_numpy(float),
                                   reference[column].to_numpy(float), rtol=1e-4, atol=1e-5,
                                   err_msg=column)


# models whose optimum itself runs away (N1 ~~ N1 far below 0), so no attempt is usable: lavaan
# reports its last attempt, pwf its candidate search. Tolerances: 2-3 times the largest difference
# measured on 24/12 (fit measures, then parameters)
RUNAWAY_LAST = {
    # a ridge: the N loadings and N1 ~~ N1 end anywhere along it (N1 ~~ N1 -439 in lavaan, -1500
    # in pwf), so only the E rows are compared; chisq 902.9110 against 902.9100
    "stdlv": (RUNAWAY_MODEL, {"std_lv": True}, 1e-4, 3e-3),
    # fixed loadings and free latent means: the consistent mean start is a candidate
    "latmeans": ("E =~ -0.98*E1 + a*E2 + a*E3 + E4; N =~ 38*N1 + b*N2 + b*N3 + N4; "
                 "E ~~ 1*E; N ~~ 1*N; E ~ 1; N ~ 1; E1 ~ 0*1; N1 ~ 0*1", {}, 1e-6, 2e-5),
}


@pytest.mark.parametrize("case", RUNAWAY_LAST)
def test_unusable_attempts_end_in_the_candidate_search_as_lavaan(case, monkeypatch):
    """stdlv takes about 13 s (the candidate search's pure-Python BFGS), latmeans about 1 s."""
    model, kwargs, fit_rtol, rtol = RUNAWAY_LAST[case]
    calls = []
    for name in ["_candidate_search", "_consistent_mean_start"]:
        method = getattr(_sem.SEMFit, name)

        def spy(self, *args, _method=method, _name=name):
            result = _method(self, *args)
            calls.append((_name, result is not None))
            return result

        monkeypatch.setattr(_sem.SEMFit, name, spy)
    fit = _sem.cfa(model, _load_reference("lavaan_data"), **kwargs)
    assert ("_candidate_search", True) in calls
    assert ("_consistent_mean_start", case == "latmeans") in calls
    expected = _load_reference(f"sem_runaway_{case}_fit").set_index("measure")["value"]
    got = fit.fit_measures()
    assert list(got) == list(expected.index)
    np.testing.assert_allclose(np.array(list(got.values()), dtype=float), expected.to_numpy(float),
                               rtol=fit_rtol, atol=0, equal_nan=True)
    assert got["chisq"] == pytest.approx(expected["chisq"], rel=2e-6)
    parameters = fit.parameter_estimates()
    parameters = parameters[parameters["op"] != "r2"].reset_index(drop=True)
    reference = _load_reference(f"sem_runaway_{case}_parameters")
    assert parameters[["lhs", "op", "rhs"]].to_numpy().tolist() == \
        reference[["lhs", "op", "rhs"]].fillna("").to_numpy().tolist()
    keep = np.ones(len(reference), dtype=bool)
    if case == "stdlv":
        keep = ((reference["lhs"] == "E") & (reference["op"] == "=~")) | \
            reference["lhs"].isin(["E1", "E2", "E3", "E4"])
        keep = keep.to_numpy()
    for column in ["est", "se", "std.all"]:
        np.testing.assert_allclose(parameters[column].to_numpy(float)[keep],
                                   reference[column].to_numpy(float)[keep], rtol=rtol, atol=0,
                                   err_msg=column)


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


# --------------------------------------------------------- <= and >=, := and .pN. names, df, AIC, p
CON2_MODELS = {"hb": BASE, "sh": "visual =~ x1 + a*x2 + a*x3; textual =~ x4 + c*x5 + e*x6; ",
               "un": "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; ",
               "fiml": "E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + c*N2 + e*N3 + N4 + N5; "}
# lavaan's warning (lav_data_full) on lavaan_fiml_data with missing = "ml": its row 7 is empty
EMPTY_CASE = r"^some cases are empty and will be ignored: 7\.$"
CON2 = {
    "le": ("hb", "a <= 0.5"),
    "ge_ab": ("hb", "a >= b"),
    "le_ge": ("hb", "a <= b; e >= 1.1"),
    "def_ineq_inactive": ("hb", "ab := a*b; ab < 0.5"),
    "def_eq": ("hb", "ab := a*b; ab == 0.5"),
    "def_linear_eq": ("hb", "d := a - b; d == 0"),
    "nleq_bound": ("hb", "a == b*c; e > 0.1"),
    "two_nleq_bound": ("hb", "a == b*b; e == c*c; a < 0.5"),
    "lineq_nleq_bound": ("hb", "a == b; e == c*c; a < 0.5"),
    "shared_nleq_bound": ("sh", "e == c*c; a < 0.5"),
    "shared_bound": ("sh", "a < 0.5"),
    "pinned": ("hb", "a == b; e == c*c; e > c"),
    "box_lineq": ("hb", "a == b; a < 0.5"),
    "box_nonsimple": ("hb", "a == b; c > e; e > 1.1"),
    "plabel_eq": ("un", ".p2. == .p3."),
    "plabel_bound": ("un", ".p2. < 0.5"),
    "plabel_nonsimple": ("un", ".p2. > .p3."),
    "fiml_lineq_nleq": ("fiml", "e == c*c; a == b; a < 0.1"),
    "fiml_nleq_bound": ("fiml", "a == b*c; e > 0.1"),
    # a simple bound needs the label on the left and a number on the right (lavaan keeps 0.5 >= a)
    "bound_on_left": ("hb", "0.5 >= a"),
    "bound_sqrt": ("hb", "a < sqrt(0.25)"),
}


@pytest.fixture(scope="module")
def con2_fits():
    data = {"hs": _load_reference("sem_constraints_data"),
            "fiml": _load_reference("lavaan_fiml_data")}
    fits = {}
    for case, (group, constraint) in CON2.items():
        if group == "fiml":
            with pytest.warns(UserWarning, match=EMPTY_CASE):
                fits[case] = _sem.cfa(CON2_MODELS[group] + constraint, data["fiml"], missing="ml")
        else:
            fits[case] = _sem.cfa(CON2_MODELS[group] + constraint, data["hs"])
    return fits


@pytest.mark.parametrize("case", CON2)
def test_constraints2_parameters_match_lavaan(con2_fits, case):
    """<= and >= are < and >; a constraint may name a := parameter or lavaan's .pN. label (a .pN.
    bound is no simple bound: lavaan keeps its row); an se below sqrt(eps) is 0 with no z and p; a
    parameter on a simple bound has no p value; a box bound (next to an equality or a non-simple
    inequality, also a shared label) keeps its se."""
    reference = _load_reference("sem_constraints2_parameters")
    reference = reference[reference["case"] == case].fillna({"label": "", "rhs": ""})
    result = con2_fits[case].parameter_estimates(remove_eq=False, remove_ineq=False)
    result = result[result["op"] != "r2"]
    assert result.index.tolist() == reference["row"].tolist()
    assert result[["lhs", "op", "rhs"]].to_numpy().tolist() == \
        reference[["lhs", "op", "rhs"]].to_numpy().tolist()
    for column in ["est", "se", "ci.lower", "std.all"]:
        # SLSQP against nlminb.constr, whose constraints hold to about 1e-6: estimates agree to
        # about 5e-5, standard errors to 1e-5
        np.testing.assert_allclose(result[column].to_numpy(float),
                                   reference[column].to_numpy(float), rtol=1e-4, atol=2e-5,
                                   err_msg=column)
    z, expected_z = result["z"].to_numpy(float), reference["z"].to_numpy(float)
    assert np.array_equal(np.isnan(z), np.isnan(expected_z))
    np.testing.assert_allclose(z, expected_z, rtol=1e-3, atol=1e-4)
    p, expected_p = result["pvalue"].to_numpy(float), reference["pvalue"].to_numpy(float).copy()
    if case == "shared_bound":
        # lavaan's nlminb.constr moves the two loadings of the shared label apart by its slack: one
        # is 0.4999997 and keeps its p value, the other is on the bound (NA); pwf has both on it
        expected_p[result["label"].to_numpy() == "a"] = np.nan
    assert np.array_equal(np.isnan(p), np.isnan(expected_p))
    np.testing.assert_allclose(p, expected_p, rtol=1e-3, atol=1e-8)


@pytest.mark.parametrize("case", CON2)
def test_constraints2_fit_measures_match_lavaan(con2_fits, case):
    """df credits a non-linear equality unless cin.simple.only (every inequality a simple bound and
    no linear equality, shared labels included); AIC, BIC and BIC2 then use the npar that does not
    subtract it (lav_model_loglik), fitMeasures' npar does."""
    reference = _load_reference("sem_constraints2_fit")
    expected = reference[reference["case"] == case].set_index("measure")["value"]
    got = con2_fits[case].fit_measures()
    for measure in ["npar", "df", "chisq", "aic", "bic", "bic2", "ecvi", "cfi", "tli", "rmsea",
                    "rmsea.ci.upper", "pvalue"]:
        assert got[measure] == pytest.approx(expected[measure], rel=1e-5, abs=1e-8), measure


@pytest.mark.parametrize("case", CON2)
def test_constraints2_modification_indices_match_lavaan(con2_fits, case):
    """lavaan's modindices() of a model with bounds, inequalities, non-linear equalities or := next
    to a constraint: the candidates' score tests under the model's augmented inverse information."""
    reference = _load_reference("sem_constraints2_mi")
    reference = reference[(reference["case"] == case) & reference["mi"].notna()]
    result = con2_fits[case].modification_indices(power=False, free_remove=True)
    key = [tuple(r) for r in reference[["lhs", "op", "rhs"]].to_numpy()]
    result.index = [tuple(r) for r in result[["lhs", "op", "rhs"]].to_numpy()]
    assert sorted(result.index) == sorted(key)
    result = result.loc[key]
    for column in ["mi", "epc", "sepc.all"]:
        np.testing.assert_allclose(result[column].to_numpy(float),
                                   reference[column].to_numpy(float), rtol=5e-3, atol=1e-4,
                                   err_msg=column)


def test_equality_with_active_inequality_on_incomplete_data():
    with pytest.warns(UserWarning, match=EMPTY_CASE):
        fit = _sem.sem("E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; "
                       "a == b; a < 0.1", _load_reference("lavaan_fiml_data"), missing="ml")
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
