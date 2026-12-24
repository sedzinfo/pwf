"""
Higher-order factors (a latent variable on the right of =~) against lavaan, single group and over
the two schools (GROUP_CASES).

References: tests/reference/sem_higher_* (Holzinger-Swineford, g over visual, textual, speed) and
sem_higher_extra_* (simulated data: two second-order factors, a third-order chain, regressions on and of
higher-order factors, mean structure), written by make_reference.R.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference, assert_matches_reference
from pwf import _sem
from pwf.glm_sem import plot_cfa, plot_cfa_gg, report_cfa

HIGHER_MODEL = ("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; "
                "g =~ visual + textual + speed")
HIGHER_CASES = {"single": {}, "single_stdlv": {"std_lv": True}, "single_ms": {"meanstructure": True}}
# the multi-group cases of sem_higher_cases in make_reference.R
GROUP_CASES = {"groups_metric": {"group": "school", "group_equal": "loadings"},
               "groups_configural": {"group": "school"}}
# lavaan stops its optimizer at a relative tolerance of about 1e-6 to 1e-5; pwf converges further
ESTIMATE_TOL = 5e-5

FIRST_ORDER = "; ".join(f"f{k} =~ v{3 * k - 2} + v{3 * k - 1} + v{3 * k}" for k in range(1, 7))
TWO = FIRST_ORDER + "; g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6"
THIRD = FIRST_ORDER + "; g1 =~ f1 + f2; g2 =~ f3 + f4; g3 =~ f5 + f6; h =~ g1 + g2 + g3"
# the same models as sem_higher_extra_cases in make_reference.R
EXTRA_CASES = {
    "two": (TWO, {}),
    "two_stdlv": (TWO, {"std_lv": True}),
    "two_ms": (TWO, {"meanstructure": True}),
    "third": (THIRD, {}),  # lavaan finds a negative variance of a second-order factor here
    "third_ms": (THIRD, {"meanstructure": True}),
    "on_higher": (TWO + "; w =~ y1 + y2 + y3; w ~ g1", {}),
    "from_x": (TWO + "; g1 ~ x", {}),
    "first_on_x": (TWO + "; f2 ~ x", {"meanstructure": True}),
    "higher_regress": (TWO + "; g2 ~ g1", {}),
    # latent and observed indicators of one higher-order factor, and an indicator that is also regressed
    "mixed_latent_first": ("f1 =~ v1 + v2 + v3; f2 =~ v4 + v5 + v6; f3 =~ v7 + v8 + v9; g =~ f1 + f2 + f3 + y1", {}),
    "mixed_observed_first": ("f1 =~ v1 + v2 + v3; f2 =~ v4 + v5 + v6; g =~ y1 + f1 + f2", {}),
    "mixed_two_latent_observed": ("f1 =~ v1 + v2 + v3; f2 =~ v4 + v5 + v6; g =~ f1 + f2 + v7", {}),
    "indicator_on_x": ("w =~ y1 + y2 + y3; y1 ~ x", {}),
    "indicator_on_higher": (TWO + "; w =~ y1 + y2 + y3; y1 ~ g1", {}),
    # first-order factors of two second-order factors regressed on x: no residual covariance (they
    # are indicators, not lavaan's auto.cov.y outcomes), and f1 ~ f4 is a candidate in modindices
    "two_first_on_x": (TWO + "; f1 ~ x; f4 ~ x", {}),
}
# the absolute part covers parameters near 0, where lavaan's early stop shows more than a relative error
TOL = {c: (ESTIMATE_TOL, 2e-4) for c in ["est", "se", "z", "ci.lower", "ci.upper", "std.lv", "std.all", "std.nox"]}
TOL["pvalue"] = (1e-3, 1e-6)


@pytest.fixture(scope="module")
def holzinger():
    return _load_reference("sem_group_data")


@pytest.fixture(scope="module")
def extra_data():
    return _load_reference("sem_higher_extra_data")


@pytest.fixture(scope="module")
def higher_fits(holzinger):
    return {case: _sem.cfa(HIGHER_MODEL, holzinger, **kwargs) for case, kwargs in HIGHER_CASES.items()}


@pytest.fixture(scope="module")
def group_fits(holzinger):
    return {case: _sem.cfa(HIGHER_MODEL, holzinger, **kwargs)
            for case, kwargs in GROUP_CASES.items()}


@pytest.fixture(scope="module")
def extra_fits(extra_data):
    return {case: _sem.sem(model, extra_data, **kwargs) for case, (model, kwargs) in EXTRA_CASES.items()}


def _without_r2(parameters):
    return parameters[parameters["op"] != "r2"].reset_index(drop=True)


def _check_parameters(fit, expected):
    assert_matches_reference(_without_r2(fit.parameter_estimates()), expected, column_tol=TOL)


def _check_fit_measures(fit, expected):
    result = fit.fit_measures()
    assert list(result) == expected["measure"].tolist()
    for measure, value in zip(expected["measure"], expected["value"]):
        tolerance = 1e-3 if measure == "pvalue" else ESTIMATE_TOL
        assert result[measure] == pytest.approx(value, rel=tolerance, abs=1e-8), measure


def _check_rsquare(fit, expected):
    result = fit.rsquare()
    assert list(result) == expected["variable"].tolist()  # indicators first, then the first-order factors
    np.testing.assert_allclose(list(result.values()), expected["r2"], rtol=ESTIMATE_TOL, atol=1e-5)


def _check_predict(fit, expected):
    scores = fit.predict()
    assert list(scores.columns) == [c for c in expected.columns if c != "group"]
    np.testing.assert_allclose(scores.to_numpy(), expected.drop(columns="group", errors="ignore").to_numpy(),
                               atol=1e-4)


def _check_modification_indices(fit, expected):
    # lavaan's defaults: the model's own parameters left out, sepc.lv and sepc.nox kept
    result = fit.modification_indices(power=False, free_remove=True)
    assert len(result) == len(expected)
    keys = ["lhs", "op", "rhs"]
    got = result.sort_values(keys).reset_index(drop=True)
    want = expected.sort_values(keys).reset_index(drop=True)
    assert_matches_reference(got[expected.columns], want,
                             column_tol={c: (3e-3, 1e-3) for c in ["mi", "epc", "sepc.lv", "sepc.all", "sepc.nox"]})


# ---------------------------------------------------------------------------- Holzinger-Swineford
@pytest.mark.parametrize("case", HIGHER_CASES)
def test_higher_parameters_match_lavaan(higher_fits, reference, case):
    _check_parameters(higher_fits[case], reference(f"sem_higher_{case}_parameters", keep_default_na=False,
                                                   na_values=["NA"]))


@pytest.mark.parametrize("case", HIGHER_CASES)
def test_higher_fit_measures_match_lavaan(higher_fits, reference, case):
    _check_fit_measures(higher_fits[case], reference(f"sem_higher_{case}_fit"))


def test_higher_degrees_of_freedom(higher_fits):
    """The second order is just identified: 21 free parameters and 24 degrees of freedom (a mean structure adds 9 and 9)."""
    assert (higher_fits["single"].npar, higher_fits["single"].fit_measures()["df"]) == (21, 24)
    assert (higher_fits["single_ms"].npar, higher_fits["single_ms"].fit_measures()["df"]) == (30, 24)


@pytest.mark.parametrize("case", HIGHER_CASES)
def test_higher_rsquare_match_lavaan(higher_fits, reference, case):
    _check_rsquare(higher_fits[case], reference(f"sem_higher_{case}_rsquare"))


@pytest.mark.parametrize("case", HIGHER_CASES)
def test_higher_predict_matches_lavaan(higher_fits, reference, case):
    """All latent variables in lavaan's order, the second-order factor last."""
    _check_predict(higher_fits[case], reference(f"sem_higher_{case}_predict"))


@pytest.mark.parametrize("case", HIGHER_CASES)
def test_higher_modification_indices_match_lavaan(higher_fits, reference, case):
    _check_modification_indices(higher_fits[case], reference(f"sem_higher_{case}_modindices", keep_default_na=False,
                                                             na_values=["NA"]))


@pytest.mark.parametrize("case", HIGHER_CASES)
def test_higher_inspect_matches_lavaan(higher_fits, reference, case):
    est = higher_fits[case].inspect("est")
    names = reference(f"sem_higher_{case}_inspect_names")["matrices"][0].split()
    assert list(est) == names
    for matrix in ["lambda", "psi", "beta"]:
        expected = reference(f"sem_higher_{case}_inspect_{matrix}").set_index("row")
        assert est[matrix].index.tolist() == expected.index.tolist()
        assert est[matrix].columns.tolist() == expected.columns.tolist()
        np.testing.assert_allclose(est[matrix].to_numpy(), expected.to_numpy(), rtol=ESTIMATE_TOL, atol=1e-5)


@pytest.mark.parametrize("case", GROUP_CASES)
def test_higher_groups_match_lavaan(group_fits, reference, case):
    """Over the two schools: the second-order loadings are loadings of group.equal, g's marker stays
    fixed."""
    fit = group_fits[case]
    _check_parameters(fit, reference(f"sem_higher_{case}_parameters", keep_default_na=False,
                                     na_values=["NA"]))
    _check_fit_measures(fit, reference(f"sem_higher_{case}_fit"))
    expected = reference(f"sem_higher_{case}_rsquare")
    rsquare = list(fit.rsquare().values())
    got = [rsquare[g - 1][v] for g, v in zip(expected["group"], expected["variable"])]
    np.testing.assert_allclose(got, expected["r2"], rtol=ESTIMATE_TOL, atol=1e-5)
    expected = reference(f"sem_higher_{case}_predict")
    scores = pd.concat(list(fit.predict().values()), ignore_index=True)
    assert list(scores.columns) == [c for c in expected.columns if c != "group"]
    np.testing.assert_allclose(scores.to_numpy(), expected.drop(columns="group").to_numpy(),
                               atol=1e-4)
    est = fit.inspect("est")
    names = reference(f"sem_higher_{case}_inspect_names")["matrices"].tolist()
    assert [" ".join(matrices) for matrices in est.values()] == names
    for matrix in ["lambda", "psi", "beta"]:
        expected = reference(f"sem_higher_{case}_inspect_{matrix}").set_index("row")
        np.testing.assert_allclose(est["Pasteur"][matrix].to_numpy(), expected.to_numpy(),
                                   rtol=ESTIMATE_TOL, atol=1e-5)


@pytest.mark.parametrize("case", GROUP_CASES)
def test_higher_groups_modification_indices_match_lavaan(group_fits, reference, case):
    result = group_fits[case].modification_indices(power=False, free_remove=True)
    expected = reference(f"sem_higher_{case}_modindices", keep_default_na=False, na_values=["NA"])
    assert len(result) == len(expected)
    keys = ["lhs", "op", "rhs", "group"]
    got = result.sort_values(keys).reset_index(drop=True)
    want = expected.sort_values(keys).reset_index(drop=True)
    assert_matches_reference(got[expected.columns], want,
                             column_tol={c: (3e-3, 1e-3) for c in ["mi", "epc", "sepc.lv", "sepc.all", "sepc.nox"]})


def test_higher_groups_degrees_of_freedom(group_fits):
    """52 free parameters and 56 degrees of freedom with equal loadings, the first-order and g's
    included."""
    metric = group_fits["groups_metric"]
    assert (metric.npar, metric.fit_measures()["df"]) == (52, 56)


def test_higher_matrices_have_lavaans_shape(higher_fits):
    """Lambda holds the indicators of the first-order factors only (zero column for g), beta the loadings on g."""
    est = higher_fits["single"].inspect("est")
    assert est["lambda"].shape == (9, 4) and (est["lambda"]["g"] == 0).all()
    assert est["beta"].loc[["visual", "textual", "speed"], "g"].tolist() == pytest.approx(
        [1.0, 0.661627, 0.424989], abs=1e-4)
    assert (est["beta"].drop(columns="g") == 0).all().all()
    assert est["psi"].to_numpy()[~np.eye(4, dtype=bool)].tolist() == [0.0] * 12  # no covariances among the factors


def test_higher_std_lv_fixes_variances_to_one(higher_fits):
    """std_lv fixes g's variance and the first-order factors' residual variances, and frees all loadings."""
    rows = {(p.lhs, p.op, p.rhs): p for p in higher_fits["single_stdlv"].table}
    for name in ["visual", "textual", "speed", "g"]:
        assert not rows[(name, "~~", name)].free and rows[(name, "~~", name)].value == 1.0
    assert rows[("g", "=~", "visual")].free and rows[("visual", "=~", "x1")].free
    marker = {(p.lhs, p.op, p.rhs): p for p in higher_fits["single"].table}
    assert not marker[("g", "=~", "visual")].free and marker[("g", "=~", "visual")].value == 1.0
    assert marker[("g", "~~", "g")].free and marker[("visual", "~~", "visual")].free


def test_higher_std_all_of_a_first_order_factor(higher_fits):
    """std.all of g =~ visual is the loading times sd(g) / sd(visual); of visual ~~ visual the residual over its total variance."""
    parameters = higher_fits["single"].parameter_estimates().set_index(["lhs", "op", "rhs"])
    assert parameters.loc[("visual", "~~", "visual"), "std.all"] == pytest.approx(0.237609, abs=1e-5)
    assert parameters.loc[("g", "=~", "visual"), "std.all"] == pytest.approx(0.873150, abs=1e-5)
    r2 = higher_fits["single"].rsquare()
    assert r2["visual"] == pytest.approx(1 - 0.237609, abs=1e-5)  # a first-order factor is an outcome


# ---------------------------------------------------------------------------- the models the design does not cover
@pytest.mark.parametrize("case", EXTRA_CASES)
def test_extra_parameters_match_lavaan(extra_fits, reference, case):
    _check_parameters(extra_fits[case], reference(f"sem_higher_extra_{case}_parameters", keep_default_na=False,
                                                  na_values=["NA"]))


@pytest.mark.parametrize("case", EXTRA_CASES)
def test_extra_fit_measures_match_lavaan(extra_fits, reference, case):
    _check_fit_measures(extra_fits[case], reference(f"sem_higher_extra_{case}_fit"))


@pytest.mark.parametrize("case", EXTRA_CASES)
def test_extra_rsquare_match_lavaan(extra_fits, reference, case):
    _check_rsquare(extra_fits[case], reference(f"sem_higher_extra_{case}_rsquare"))


@pytest.mark.parametrize("case", EXTRA_CASES)
def test_extra_predict_matches_lavaan(extra_fits, reference, case):
    _check_predict(extra_fits[case], reference(f"sem_higher_extra_{case}_predict"))


@pytest.mark.parametrize("case", EXTRA_CASES)
def test_extra_modification_indices_match_lavaan(extra_fits, reference, case):
    _check_modification_indices(extra_fits[case], reference(f"sem_higher_extra_{case}_modindices",
                                                            keep_default_na=False, na_values=["NA"]))


@pytest.mark.parametrize("what", ["est", "std"])
@pytest.mark.parametrize("case", EXTRA_CASES)
def test_extra_inspect_matches_lavaan(extra_fits, reference, case, what):
    """Every matrix lavaan returns (lambda theta psi beta, nu alpha with a mean structure), element by element."""
    result = extra_fits[case].inspect(what)
    expected = reference(f"sem_higher_extra_{case}_inspect_{what}")
    assert list(result) == list(dict.fromkeys(expected["matrix"]))
    for matrix, rows in expected.groupby("matrix", sort=False):
        frame = result[matrix]
        got = np.array([frame.loc[r, c] for r, c in zip(rows["row"], rows["col"])], dtype=float) \
            if frame.shape[1] > 1 else frame.to_numpy(dtype=float).ravel()
        np.testing.assert_allclose(got, rows["value"].to_numpy(dtype=float), rtol=1e-4, atol=2e-4,
                                   err_msg=f"{case} {what} {matrix}")


def test_extra_second_order_factors_covary(extra_fits):
    """Two second-order factors are lv.x: a free covariance; their first-order factors keep residuals only."""
    rows = {(p.lhs, p.op, p.rhs): p for p in extra_fits["two"].table}
    assert rows[("g1", "~~", "g2")].free
    assert not any(key[1] == "~~" and key[0] != key[2] and key[0].startswith("f") for key in rows)


def test_extra_third_order_chain_has_three_levels(extra_fits):
    est = extra_fits["third"].inspect("est")
    assert est["beta"].loc["g1", "h"] != 0 and est["beta"].loc["f1", "g1"] != 0 and est["beta"].loc["f1", "h"] == 0
    assert (extra_fits["third"].npar, extra_fits["third"].fit_measures()["df"]) == (45, 126)


# ---------------------------------------------------------------------------- report_cfa and plot_cfa
def test_plot_cfa_keys_and_layers_match_rwf(higher_fits, reference, capsys):
    plots = plot_cfa(higher_fits["single"])
    capsys.readouterr()
    assert list(plots) == reference("sem_higher_plot_keys")["key"].tolist()  # no "eq" diagrams: no labels
    expected = reference("sem_higher_plot_layers")
    for key, rows in expected.groupby("key", sort=False):
        assert [len(layer._data) for layer in plots[key].layers] == rows["rows"].tolist(), key


@pytest.mark.parametrize("layout", ["tree", "circle"])
@pytest.mark.parametrize("what", ["std", "est"])
def test_plot_cfa_gg_coordinates_match_rwf(higher_fits, reference, layout, what):
    """Nodes (the three first-order factors appear once, as latent), edges and their labels, by layer."""
    p = plot_cfa_gg(higher_fits["single"], what=what, layout=layout)
    expected = reference("sem_higher_plot_coordinates", keep_default_na=False)
    expected = expected[(expected["layout"] == layout) & (expected["what"] == what)]
    columns = {1: {"x": "x_from", "y": "y_from", "xend": "x_to", "yend": "y_to"},
               2: {"x": "mx", "y": "my", "label": "display"},
               3: {c: c for c in ["xmin", "xmax", "ymin", "ymax"]}, 4: {c: c for c in ["xmin", "xmax", "ymin", "ymax"]},
               5: {"x": "x", "y": "y", "label": "name"}, 6: {"x": "x", "y": "y", "label": "name"}}
    assert expected["layer"].nunique() == len(p.layers) == 6
    for (layer, column), rows in expected.groupby(["layer", "column"]):
        values = p.layers[layer - 1]._data[columns[layer][column]]
        if column == "label":
            if layer == 2:
                np.testing.assert_allclose(values.astype(float), rows["value"].astype(float), atol=1e-12)
            else:
                assert values.tolist() == rows["value"].tolist()
        else:
            np.testing.assert_allclose(values.to_numpy(dtype=float), rows["value"].astype(float), atol=1e-9,
                                       err_msg=f"layer {layer} {column}")


def test_report_cfa_of_a_higher_order_fit(higher_fits, tmp_path, capsys):
    """The pieces of rwf's report_cfa: factor scores of all four latent variables, beta among the matrices."""
    fit = higher_fits["single"]
    result = report_cfa(fit, file=str(tmp_path / "higher"))
    capsys.readouterr()
    assert list(result["predict"].columns[-4:]) == ["visual", "textual", "speed", "g"]
    assert list(result["unstandardized_estimates"]) == ["lambda", "theta", "psi", "beta"]
    assert result["r_squared"].shape == (12, 1) and result["fit_indices"].shape == (50, 1)
    assert pd.Series(result["parameters"]["op"]).eq("r2").sum() == 12
