"""
Multi-group SEM (lavaan's cfa()/sem() with group =, group.equal and group.partial) against lavaan
0.7.4: references of the make_reference.R section "SEM MULTI-GROUP, HIGHER-ORDER FACTORS AND
SIMULATED DATA ...", on HolzingerSwineford1939 with two schools and three age groups
(sem_group_data.csv), and of the sections "SEM MULTI-GROUP CALL" and "SEM MULTI-GROUP MORE CASES"
(sem_group_more_*: structural models, covariates, NA groups, group.equal keywords), and "SEM
MULTI-GROUP WITH GROUP-SPECIFIC MODIFIERS" (sem_group_modifiers_*: lavaan's c(...) per group).
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference, assert_matches_reference
from pwf import _sem
from pwf.glm_sem import report_cfa

MODEL = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9"
# the cases of sem_group_cases in make_reference.R
CASES = {
    "configural": dict(group="school"),
    "metric": dict(group="school", group_equal="loadings"),
    "scalar": dict(group="school", group_equal=["loadings", "intercepts"]),
    "strict": dict(group="school", group_equal=["loadings", "intercepts", "residuals"]),
    "partial": dict(group="school", group_equal=["loadings", "intercepts"],
                    group_partial=["visual =~ x2", "x3 ~ 1"]),
    "full": dict(group="school", group_equal=["loadings", "intercepts", "means", "residuals",
                                              "residual.covariances", "lv.variances",
                                              "lv.covariances"]),
    "three_configural": dict(group="age3"),
    "three_metric": dict(group="age3", group_equal="loadings"),
    "three_scalar": dict(group="age3", group_equal=["loadings", "intercepts"]),
    "stdlv_metric": dict(group="school", group_equal="loadings", std_lv=True),
    "configural_ms": dict(group="school", meanstructure=True),
}
# lavaan stops its optimizer at a relative tolerance of about 1e-6 to 1e-5; pwf converges further
ESTIMATE_TOL = 5e-5


def _reference(name):
    return _load_reference(name, keep_default_na=False, na_values=["NA"])


@pytest.fixture(scope="module")
def group_data():
    return _load_reference("sem_group_data")


@pytest.fixture(scope="module")
def group_fits(group_data):
    return {case: _sem.cfa(MODEL, group_data, **options) for case, options in CASES.items()}


@pytest.mark.parametrize("case", CASES)
def test_parameters_match_lavaan(group_fits, case):
    result = group_fits[case].parameter_estimates()
    result = result[result["op"] != "r2"]  # lavaan's parameterEstimates() default has no r2 rows
    expected = _reference(f"sem_group_{case}_parameters")
    # lavaan's earlier stop shows most in parameters near 0 (a latent mean of -0.006 is off by
    # 1.3e-5, its z by 7e-5)
    tol = {c: (ESTIMATE_TOL, 5e-5)
           for c in ["est", "se", "ci.lower", "ci.upper", "std.lv", "std.all"]}
    tol["z"] = (ESTIMATE_TOL, 2e-4)
    tol["pvalue"] = (1e-3, 1e-12)
    assert_matches_reference(result, expected, column_tol=tol)


@pytest.mark.parametrize("case", CASES)
def test_parameter_table_matches_lavaan(group_fits, case):
    """lavaan's stacked table: rows, groups, free parameters, labels of the equal ones and the
    hidden == rows."""
    fit = group_fits[case]
    expected = _reference(f"sem_group_{case}_partable")
    rows = expected[expected["op"] != "=="]
    got = pd.DataFrame({"lhs": [p.lhs for p in fit.table], "op": [p.op for p in fit.table],
                        "rhs": [p.rhs for p in fit.table], "group": [p.group for p in fit.table],
                        "free": [p.free for p in fit.table], "label": [p.label for p in fit.table],
                        "plabel": [f".p{k}." for k in range(1, len(fit.table) + 1)]})
    for column in ["lhs", "op", "rhs", "group", "label", "plabel"]:
        assert got[column].astype(str).tolist() == rows[column].astype(str).tolist(), column
    assert got["free"].tolist() == (rows["free"] > 0).tolist()
    assert fit._system_eq == int((expected["op"] == "==").sum())
    assert fit.npar == len(fit.free) - fit._system_eq


@pytest.mark.parametrize("case", CASES)
def test_fit_measures_match_lavaan(group_fits, case):
    result = group_fits[case].fit_measures()
    expected = _reference(f"sem_group_{case}_fit")
    assert list(result) == expected["measure"].tolist()
    tolerance = np.where(expected["measure"] == "pvalue", 1e-3, ESTIMATE_TOL)
    for measure, e, t in zip(expected["measure"], expected["value"], tolerance):
        if np.isnan(e):  # rfi of the "full" model (df above the baseline's)
            assert np.isnan(result[measure]), measure
        else:
            assert result[measure] == pytest.approx(e, rel=t, abs=1e-10), measure


@pytest.mark.parametrize("case", CASES)
def test_group_statistics_match_lavaan(group_fits, case):
    """Each group's chi-square, baseline, log-likelihoods, F_g and SRMR (lavaan's *.group
    values)."""
    result = group_fits[case]._group_statistics()
    expected = _reference(f"sem_group_{case}_groups")
    assert_matches_reference(result, expected, rtol=ESTIMATE_TOL,
                             column_tol={"group": (0, 0), "nobs": (0, 0)})


@pytest.mark.parametrize("case", CASES)
def test_moments_and_rsquare_match_lavaan(group_fits, case):
    fit = group_fits[case]
    expected = _reference(f"sem_group_{case}_moments")
    for row in expected.itertuples(index=False):
        block = fit.blocks[row.group - 1]
        ov = block._index["ov"]
        if row.stat == "cov":
            matrix = block.sample_cov if row.kind == "sampstat" else block.sigma
            value = matrix[ov[row.row], ov[row.col]]
        else:
            mean = block.sample_mean if row.kind == "sampstat" else block.implied_mean()
            value = mean[ov[row.row]]
        tol = 1e-12 if row.kind == "sampstat" else ESTIMATE_TOL
        assert value == pytest.approx(row.value, rel=tol, abs=1e-10), row
    rsquare = fit.rsquare()
    expected = _reference(f"sem_group_{case}_rsquare")
    labels = list(rsquare)
    got = [rsquare[labels[g - 1]][v] for g, v in zip(expected["group"], expected["variable"])]
    np.testing.assert_allclose(got, expected["r2"], rtol=ESTIMATE_TOL)
    assert [len(v) for v in rsquare.values()] == expected.groupby("group").size().tolist()


@pytest.mark.parametrize("case", ["configural", "scalar", "partial"])
def test_modification_indices_match_lavaan(group_fits, case):
    """lavaan's score test on the stacked groups (rows of fixed parameters, then each group's
    candidates)."""
    result = group_fits[case].modification_indices(power=False, free_remove=True)
    expected = _reference(f"sem_group_{case}_modindices")
    assert list(result.columns) == list(expected.columns)
    keys = ["lhs", "op", "rhs", "group"]
    assert sorted(map(tuple, result[keys].astype(str).to_numpy())) == \
        sorted(map(tuple, expected[keys].astype(str).to_numpy()))
    want = expected.set_index(keys)
    got = result.set_index(keys).loc[want.index]
    for column in ["mi", "epc", "sepc.lv", "sepc.all", "sepc.nox"]:
        np.testing.assert_allclose(got[column], want[column], rtol=3e-3, atol=1e-3, err_msg=column)
    assert (result["block"] == result["group"]).all() and (result["level"] == 1).all()


@pytest.mark.parametrize("case", ["configural", "scalar", "partial"])
def test_factor_scores_match_lavaan(group_fits, case):
    """lavPredict's list: one frame per group, rows in the group's data order (case = row in the
    data)."""
    scores = group_fits[case].predict()
    expected = _reference(f"sem_group_{case}_predict")
    got = pd.concat([frame.assign(group=g, case=frame.index + 1) for g, frame in
                     enumerate(scores.values(), start=1)], ignore_index=True)
    assert got["group"].tolist() == expected["group"].tolist()
    assert got["case"].tolist() == expected["case"].tolist()
    factors = ["visual", "textual", "speed"]
    np.testing.assert_allclose(got[factors], expected[factors], atol=5e-5)


@pytest.mark.parametrize("name, models", [
    ("chain", ["configural", "metric", "scalar", "strict"]),
    ("partial", ["configural_ms", "partial", "scalar"]),
    ("three", ["three_configural", "three_metric", "three_scalar"]),
])
def test_likelihood_ratio_tests_match_lavaan(group_fits, name, models):
    labels = {"three_configural": "configural", "three_metric": "metric", "three_scalar": "scalar"}
    result = _sem._lav_test_lrt(*[group_fits[m] for m in models],
                                model_names=[labels.get(m, m) for m in models])
    expected = _reference(f"sem_group_lrt_{name}")
    assert result.index.tolist() == expected["model"].tolist()
    result = result.reset_index(drop=True)
    tol = {c: (ESTIMATE_TOL, 1e-8) for c in result.columns}
    tol["Pr(>Chisq)"] = (1e-3, 1e-12)
    assert_matches_reference(result, expected.drop(columns="model"), column_tol=tol)


def test_inspect_gives_matrices_per_group(group_fits):
    fit = group_fits["scalar"]
    est, std = fit.inspect("est"), fit.inspect("std")
    assert list(est) == ["Pasteur", "Grant-White"] and list(std) == list(est)
    expected = _reference("sem_group_report_estimate_groups")
    assert [" ".join(matrices) for matrices in est.values()] == expected["matrices"].tolist()
    lam = _reference("sem_group_report_est_lambda_1").set_index("row")
    np.testing.assert_allclose(est["Pasteur"]["lambda"].to_numpy(), lam.to_numpy(),
                               rtol=ESTIMATE_TOL, atol=1e-10)
    nu = _reference("sem_group_report_std_nu_2").set_index("row")
    np.testing.assert_allclose(std["Grant-White"]["nu"].to_numpy(), nu.to_numpy(),
                               rtol=ESTIMATE_TOL)


def test_call_text_has_the_group_arguments(group_fits):
    """lavaan's call: group after data, then group.equal (the R reference inlines its data, so
    compare from group)."""
    expected = "".join(_reference("sem_group_report_call")["call"])
    got = "".join(group_fits["scalar"].r_call)
    assert got[got.index("group="):] == expected[expected.index("group="):]
    partial = "".join(group_fits["partial"].r_call)
    assert 'group.partial=c("visual=~x2","x3~1"),model.type="cfa"' in partial
    stdlv = "".join(group_fits["stdlv_metric"].r_call)
    assert 'group.equal="loadings",std.lv=TRUE,model.type' in stdlv


@pytest.mark.parametrize("case", ["estimator", "partial", "stdlv"])
def test_call_lines_match_lavaan(group_data, case):
    """lavaan's call of direct calls (sem_group_call.csv): estimator = as given, the group
    arguments."""
    sem_call_data = group_data.copy()  # the names the R section gives them
    sem_call_model = bytes(MODEL, "utf-8").decode()
    if case == "estimator":
        fit = _sem.cfa(sem_call_model, sem_call_data, estimator="ML")
    elif case == "partial":
        fit = _sem.cfa(sem_call_model, sem_call_data, group="school",
                       group_equal=["loadings", "intercepts"],
                       group_partial=["visual =~ x2", "x3 ~ 1"])
    else:
        fit = _sem.sem(sem_call_model, sem_call_data, group="age3", group_equal="loadings",
                       std_lv=True, estimator="ml")
    expected = _reference("sem_group_call")
    assert fit.r_call == expected.loc[expected["case"] == case, "call"].tolist()
    assert "estimator" not in "".join(_sem.cfa(sem_call_model, sem_call_data).r_call)


def test_group_order_and_labels(group_data):
    """Groups come in the order of first appearance, also for numbers; rows without a group are
    dropped."""
    data = group_data.copy()
    data["number"] = np.where(data["school"] == "Pasteur", 10, 2)
    data = data.iloc[::-1].reset_index(drop=True)  # Grant-White (2) first
    data.loc[[0, 1, 2], "number"] = np.nan
    fit = _sem.cfa(MODEL, data, group="number")
    assert fit.groups == ["2", "10"]
    assert fit.n_g == [142, 156] and fit.n == 298


def test_swapping_the_groups_changes_no_total(group_data, group_fits):
    swapped = _sem.cfa(MODEL, group_data.iloc[::-1], **CASES["scalar"])
    original = group_fits["scalar"]
    assert swapped.groups == ["Grant-White", "Pasteur"]
    for name in ["chisq", "df", "npar", "logl", "cfi", "rmsea", "srmr"]:
        expected = original.fit_measures()[name]
        assert swapped.fit_measures()[name] == pytest.approx(expected, rel=1e-6), name


def test_partial_of_every_loading_is_the_configural_fit(group_data, group_fits):
    indicators = [("visual", "x2 x3"), ("textual", "x5 x6"), ("speed", "x8 x9")]
    loadings = [f"{f} =~ {x}" for f, xs in indicators for x in xs.split()]
    fit = _sem.cfa(MODEL, group_data, group="school", group_equal="loadings",
                   group_partial=loadings)
    configural = group_fits["configural"]
    assert fit.npar == configural.npar
    expected = configural.fit_measures()["chisq"]
    assert fit.fit_measures()["chisq"] == pytest.approx(expected, rel=1e-7)


def test_one_group_equals_the_single_group_fit(group_data):
    """A group column with one value: the single-group fit with a mean structure, as lavaan's
    (ngroups 1, flat inspect() and rsquare(), a predict() matrix, no block and group columns; chisq
    64.309 for Pasteur) and rwf's report_cfa (r_squared column r_squared, an empty group frame)."""
    data = group_data[group_data["school"] == "Pasteur"]
    grouped = _sem.cfa(MODEL, data, group="school")
    single = _sem.cfa(MODEL, data, meanstructure=True)
    assert grouped.fit_measures()["chisq"] == pytest.approx(single.fit_measures()["chisq"],
                                                            rel=1e-8)
    assert grouped.fit_measures()["chisq"] == pytest.approx(64.309, abs=5e-4)
    np.testing.assert_allclose(grouped.parameter_estimates()["est"],
                               single.parameter_estimates()["est"], rtol=1e-6, atol=1e-8)
    assert list(grouped.inspect("est")) == ["lambda", "theta", "psi", "nu", "alpha"]
    assert "group" not in grouped.parameter_estimates().columns
    assert "group" not in grouped.modification_indices().columns
    assert isinstance(grouped.predict(), pd.DataFrame)
    assert 'group="school"' in "".join(grouped.r_call)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = report_cfa(grouped)
    assert list(report["r_squared"].columns) == ["r_squared"] and report["group"].empty


def test_not_ported_with_groups(group_data):
    with pytest.raises(NotImplementedError, match="missing"):
        _sem.cfa(MODEL, group_data, group="school", missing="ml")
    with pytest.raises(NotImplementedError, match="ordered"):
        _sem.cfa(MODEL, group_data, group="school", ordered=True)
    with pytest.raises(NotImplementedError, match="constraints"):
        _sem.cfa("visual =~ x1 + a*x2 + b*x3; a == b", group_data, group="school")
    with pytest.raises(ValueError, match="grouping variable"):
        _sem.cfa(MODEL, group_data, group="nothing")
    with pytest.raises(ValueError, match="no values"):
        _sem.cfa(MODEL, group_data.assign(empty=np.nan), group="empty")


# more cases (make_reference.R "SEM MULTI-GROUP MORE CASES"): structural models, an observed
# covariate with fixed.x TRUE and FALSE, user labels, NA groups and indicators, std.lv rules
MORE_TWO = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6"
MORE_CASES = {
    "reg_fixedx": (MORE_TWO + " ; textual ~ visual + ageyr",
                   dict(group="school", group_equal=["loadings", "regressions"])),
    "reg_freex": (MORE_TWO + " ; textual ~ visual + ageyr",
                  dict(group="school", group_equal=["loadings", "intercepts", "residuals"],
                       fixed_x=False)),
    "means_lvcov": (MORE_TWO, dict(group="school",
                                   group_equal=["loadings", "means", "lv.covariances"])),
    "labels_rescov": ("visual =~ x1 + a*x2 + a*x3; textual =~ x4 + x5 + x6; x1 ~~ x4",
                      dict(group="school", group_equal=["loadings", "residual.covariances"])),
    "three_na": (MORE_TWO + " ; speed =~ x7 + x8 + x9",
                 dict(group="age3",
                      group_equal=["loadings", "intercepts", "residuals", "lv.variances"],
                      group_partial=["x5 ~~ x5", "x7 ~ 1"])),
    "stdlv_scalar": (MORE_TWO, dict(group="sexg", group_equal=["loadings", "intercepts"],
                                    std_lv=True)),
    "stdlv_lvvar": (MORE_TWO, dict(group="school", group_equal=["loadings", "lv.variances"],
                                   std_lv=True)),
    "regress_lv": (MORE_TWO + " ; speed =~ x7 + x8 + x9; speed ~ visual + textual",
                   dict(group="sexg",
                        group_equal=["loadings", "intercepts", "regressions", "lv.variances"])),
    "ov_reg": ("visual =~ x1 + x2 + x3; x9 ~ visual + x7",
               dict(group="school",
                    group_equal=["loadings", "regressions", "intercepts", "residuals"])),
    "partial_reversed": ("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; x1 ~~ x4",
                         dict(group="school",
                              group_equal=["loadings", "intercepts", "residual.covariances"],
                              group_partial=["x4 ~~ x1", "x3~1"])),
}


@pytest.fixture(scope="module")
def more_fits(group_data):
    data = group_data.copy()
    data.loc[data.index[[4, 16, 100]], "age3"] = np.nan
    data.loc[data.index[[2, 43, 199, 249]], "x5"] = np.nan
    data["sexg"] = np.where(data["sex"] == 1, "boy", "girl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {case: _sem.sem(model, data, **options)
                for case, (model, options) in MORE_CASES.items()}
    return data, fits


@pytest.mark.parametrize("case", MORE_CASES)
def test_more_cases_match_lavaan(more_fits, case):
    """Parameters, all fit measures and the groups (labels, nobs, norig) of the verifier's cases;
    a reversed covariance in group_partial frees nothing, as in lavaan (partial_reversed)."""
    _, fits = more_fits
    fit = fits[case]
    expected = _reference("sem_group_more_parameters")
    expected = expected[expected["case"] == case].drop(columns="case").reset_index(drop=True)
    result = fit.parameter_estimates()
    result = result[result["op"] != "r2"][list(expected.columns)]
    tol = {c: (ESTIMATE_TOL, 5e-5) for c in ["est", "se", "std.lv", "std.all"]}
    assert_matches_reference(result, expected, column_tol=tol)
    measures = _reference("sem_group_more_fit")
    measures = measures[measures["case"] == case]
    got = fit.fit_measures()
    assert list(got) == measures["measure"].tolist()
    for measure, value in zip(measures["measure"], measures["value"]):
        tolerance = 1e-3 if measure == "pvalue" else ESTIMATE_TOL
        if np.isnan(value):
            assert np.isnan(got[measure]), measure
        else:
            assert got[measure] == pytest.approx(value, rel=tolerance, abs=1e-10), measure
    groups = _reference("sem_group_more_groups")
    groups = groups[groups["case"] == case]
    assert fit.groups == groups["group"].tolist()
    assert fit.n_g == groups["nobs"].tolist() and fit.n_original == groups["norig"].tolist()


def test_group_equal_keywords_match_lavaan(group_data):
    """lavaan's other group.equal values: "none" first or "" mean none, "all" every kind,
    "thresholds" and the composite keywords change nothing here; an unknown value stops."""
    data = group_data.copy()
    data.loc[data.index[[2, 43, 199, 249]], "x5"] = np.nan
    expected = _reference("sem_group_more_keywords").set_index("case")
    keywords = {"none": "none", "empty": "", "all": "all", "all_loadings": ["all", "loadings"],
                "none_loadings": ["none", "loadings"], "thresholds": "thresholds",
                "composite": ["loadings", "composite.loadings"]}
    model = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; x1 ~~ x4"
    for case, group_equal in keywords.items():
        measures = _sem.cfa(model, data, group="school", group_equal=group_equal).fit_measures()
        row = expected.loc[case]
        assert (measures["npar"], measures["df"]) == (row["npar"], row["df"]), case
        assert measures["chisq"] == pytest.approx(row["chisq"], rel=1e-6), case
    assert "invalid value in group_equal option" in expected.loc["invalid", "error"]
    with pytest.raises(ValueError, match='invalid value in group_equal option: "loading"'):
        _sem.cfa(model, data, group="school", group_equal=["loadings", "loading"])
    with pytest.raises(ValueError, match="invalid value"):  # also when the column has one value
        _sem.cfa(model, data[data["school"] == "Pasteur"], group="school", group_equal="loading")


def test_singular_group_covariance_stops_as_lavaan(group_data):
    """A group with fewer complete rows than variables: lavaan's lav_samp_icov stops."""
    data = group_data.copy()
    data.loc[data.index[[2, 43, 199, 249]], "x5"] = np.nan
    data["tiny"] = ["few"] * 5 + data["school"].tolist()[5:]
    expected = _reference("sem_group_more_errors").set_index("case").loc["tiny_group", "error"]
    assert expected.endswith("sample covariance matrix is not positive-definite")
    with pytest.raises(ValueError, match="sample covariance matrix is not positive-definite"):
        _sem.cfa(MORE_TWO, data, group="tiny")


def test_higher_order_scalar_model_is_fitted_as_lavaan(more_fits):
    """lavaan frees all four latent means of groups 2..G in the scalar model of a higher-order
    factor, which are not identified together: lavaan fits it, inverts the information all the same
    and warns. pwf gives the same fit and the same identified parameters (the four latent means
    split their sum as the optimizer leaves them, in lavaan as in pwf)."""
    data, _ = more_fits
    model = MORE_TWO + " ; speed =~ x7 + x8 + x9; g =~ visual + textual + speed"
    with pytest.warns(UserWarning, match="may be a symptom that the model is not identified"):
        fit = _sem.cfa(model, data, group="age3", group_equal=["loadings", "intercepts"])
    expected = _reference("sem_group_more_higher_scalar_parameters")
    result = fit.parameter_estimates()
    result = result[result["op"] != "r2"][list(expected.columns)].reset_index(drop=True)
    identified = ~((expected["op"] == "~1")
                   & expected["lhs"].isin(["visual", "textual", "speed", "g"])).to_numpy()
    tol = {c: (ESTIMATE_TOL, 5e-5) for c in ["est", "se", "std.lv", "std.all"]}
    assert_matches_reference(result[identified], expected[identified].reset_index(drop=True),
                             column_tol=tol)
    measures = _reference("sem_group_more_higher_scalar_fit")
    got = fit.fit_measures()
    for measure, value in zip(measures["measure"], measures["value"]):
        tolerance = 1e-3 if measure == "pvalue" else ESTIMATE_TOL
        assert got[measure] == pytest.approx(value, rel=tolerance, abs=1e-10), measure
    assert len(fit.modification_indices()) > 0


# the cases of sem_modifier_cases in make_reference.R (section "SEM MULTI-GROUP WITH GROUP-SPECIFIC
# MODIFIERS"): lavaan's c(...) labels, values, NA and start values per group
MODIFIER_TWO = "textual =~ x4 + x5 + x6"
MODIFIER_CASES = {
    "labels_equal": ("visual =~ x1 + c(a, a)*x2 + c(b, b)*x3; " + MODIFIER_TWO, dict(group="school")),
    "labels_differ": ("visual =~ x1 + c(a, b)*x2 + x3; " + MODIFIER_TWO, dict(group="school")),
    "fixed_free": ("visual =~ x1 + c(0.6, NA)*x2 + x3; " + MODIFIER_TWO, dict(group="school")),
    "intercepts": ("visual =~ x1 + x2 + x3; " + MODIFIER_TWO + " ; x1 ~ c(i, i)*1; x4 ~ c(j, j)*1",
                   dict(group="school")),
    "start_values": ("visual =~ x1 + start(c(0.5, 0.6))*x2 + x3; " + MODIFIER_TWO, dict(group="school")),
    "labels_group_equal": ("visual =~ x1 + c(a, b)*x2 + x3; " + MODIFIER_TWO,
                           dict(group="school", group_equal="loadings")),
    "one_value": ("visual =~ x1 + c(0.6)*x2 + x3; " + MODIFIER_TWO, dict(group="school")),
    "three": ("visual =~ x1 + c(a, a, b)*x2 + x3; " + MODIFIER_TWO, dict(group="age3")),
    "single_group": ("visual =~ x1 + c(0.6)*x2 + x3; " + MODIFIER_TWO, dict()),
}


@pytest.mark.parametrize("case", MODIFIER_CASES)
def test_group_modifiers_match_lavaan(group_data, case):
    """Equal labels make parameters equal across the groups, different ones do not; NA frees a
    parameter in one group; start values change nothing; a user label keeps its loading out of
    group.equal; c(0.6) fixes every group, also without groups."""
    model, options = MODIFIER_CASES[case]
    fit = _sem.cfa(model, group_data, **options)
    expected = _reference("sem_group_modifiers_parameters")
    expected = expected[expected["case"] == case].drop(columns="case").reset_index(drop=True)
    result = fit.parameter_estimates()
    result = result[result["op"] != "r2"].reset_index(drop=True)
    # lavaan's table has no label column when nothing is labeled, and no group column for one group
    # (make_reference.R wrote "" and 1 there)
    if "label" not in result:
        assert (expected["label"] == "").all()
        expected = expected.drop(columns="label")
    if case == "single_group":
        expected = expected.drop(columns="group")
    tol = {c: (ESTIMATE_TOL, 5e-5) for c in ["est", "se", "std.lv", "std.all"]}
    assert_matches_reference(result[list(expected.columns)], expected, column_tol=tol)
    measures = _reference("sem_group_modifiers_fit")
    measures = measures[measures["case"] == case]
    got = fit.fit_measures()
    assert list(got) == measures["measure"].tolist()
    for measure, value in zip(measures["measure"], measures["value"]):
        tolerance = 1e-3 if measure == "pvalue" else ESTIMATE_TOL
        if np.isnan(value):
            assert np.isnan(got[measure]), measure
        else:
            assert got[measure] == pytest.approx(value, rel=tolerance, abs=1e-10), measure


def test_group_modifier_cases_cover_the_reference():
    assert list(dict.fromkeys(_reference("sem_group_modifiers_parameters")["case"])) == list(MODIFIER_CASES)


def test_group_modifier_of_another_length_stops_as_lavaan(group_data):
    errors = _reference("sem_group_modifiers_errors").set_index("case")["error"]
    # pwf leaves out lavaan's "lavaan->lav_model_pt(): " in front of the message
    with pytest.raises(ValueError) as failure:
        _sem.cfa("visual =~ x1 + c(a, b, d)*x2 + x3; " + MODIFIER_TWO, group_data, group="school")
    assert errors["long"].endswith(str(failure.value))
    with pytest.raises(ValueError) as failure:
        _sem.cfa("visual =~ x1 + c(0.6, 0.5)*x2 + x3; " + MODIFIER_TWO, group_data)
    assert errors["single_group"].endswith(str(failure.value))
