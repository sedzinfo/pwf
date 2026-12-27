import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning  # noqa: E402

from conftest import _load_reference, assert_autoplot_matches, assert_matches_reference  # noqa: E402
from pwf import datasets, glm_logistic_regression  # noqa: E402

# a cut search over few distinct predictions draws one-point lines; R's ggplot warns the same way
pytestmark = pytest.mark.filterwarnings("ignore:geom_path. Each group consist of only one observation")

FAMILIES = {"binomial": sm.families.Binomial(), "poisson": sm.families.Poisson(),
            "gaussian": sm.families.Gaussian()}
# Same cases as logistic_cases in tests/reference/make_reference.R
CASES = {
    "education": ("case ~ education", "binomial", False),
    "numeric": ("case ~ age + parity + spontaneous", "binomial", False),
    "mixed": ("case ~ education + age", "binomial", False),
    "validation": ("case ~ age + parity + spontaneous", "binomial", True),
    "poisson": ("spontaneous ~ age + parity", "poisson", False),
    "gaussian": ("age ~ parity + induced", "gaussian", False),
}


def assert_frame_matches(got, expected, label, rtol=1e-7, atol=1e-9):
    assert list(got.columns) == list(expected.columns), label
    assert len(got) == len(expected), label
    for column in expected.columns:
        values = expected[column]
        if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
            assert got[column].astype(str).tolist() == values.astype(str).tolist(), (label, column)
        else:
            np.testing.assert_allclose(pd.to_numeric(got[column]).to_numpy(float), values.to_numpy(float),
                                       rtol=rtol, atol=atol, err_msg=f"{label} {column}")


def _report_case(case):
    formula, family, validation = CASES[case]
    infert_data = _load_reference("infert")
    model = smf.glm(formula, data=infert_data, family=FAMILIES[family]).fit()
    return glm_logistic_regression.report_logistic(model, validation_data=infert_data if validation else None)


@pytest.fixture(scope="module")
def results():
    return {case: _report_case(case) for case in CASES}


@pytest.mark.parametrize("case", list(CASES))
def test_report_logistic_matches_rwf(results, reference, case):
    result = results[case]
    for part in ["result_R2_logistic", "result_X2_logistic", "logistic_output", "model_call"]:
        assert_frame_matches(result[part], reference(f"report_logistic_{case}_{part}", keep_default_na=False), part)
    coefficients = result["coefficients"].rename_axis("term").reset_index()
    assert_frame_matches(coefficients, reference(f"report_logistic_{case}_coefficients"), "coefficients")
    assert_frame_matches(result["scores"].reset_index(drop=True), reference(f"report_logistic_{case}_scores"),
                         "scores", rtol=1e-6, atol=1e-8)
    descriptives = reference(f"report_logistic_{case}_score_descriptives")
    assert_frame_matches(result["score_descriptives"], descriptives, "score_descriptives", rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("case", list(CASES))
def test_report_logistic_vif_matches_rwf(results, reference, case):
    expected = reference(f"report_logistic_{case}_VIF")
    vif = results[case]["VIF"]
    if expected.shape[1] <= 1:
        assert vif.empty
    else:
        assert_frame_matches(vif.rename_axis("term").reset_index(), expected, "VIF")


# In "case ~ education" the 0-5yrs and 6-11yrs groups both have a fitted probability of exactly 1/3 (4/12 and
# 40/120). The cut search starts at the smallest prediction, so which of the two groups is classed 0 depends on
# the last bit of their fitted values, which differs between platforms: rwf (R 4.6.2) classes the 6-11yrs group
# 0 on Windows (the reference, 80/40/120) and the 0-5yrs group 0 on Linux (8/4/12), as pwf does there. rwf's
# fitted values, saved with 15 digits, keep its order (...379 < ...380), so this case's confusion results are
# computed from them.
TIED_FITTED = {"education"}


@pytest.mark.parametrize("case", list(CASES))
def test_report_logistic_confusion_matches_rwf(results, reference, case, monkeypatch):
    result = results[case]
    if case in TIED_FITTED:
        r_fitted = reference(f"report_logistic_{case}_scores")["fitted"].to_numpy(float)
        r_glm = glm_logistic_regression._r_glm
        monkeypatch.setattr(glm_logistic_regression, "_r_glm",
                            lambda model, **kwargs: {**r_glm(model, **kwargs), "fitted": r_fitted})
        result = _report_case(case)
    cmatrix = reference(f"report_logistic_{case}_cmatrix", dtype=str, keep_default_na=False)
    assert result["cmatrix"].columns.tolist() == cmatrix.columns.tolist()
    assert result["cmatrix"].to_numpy().tolist() == cmatrix.to_numpy().tolist()
    assert_frame_matches(result["confusion_performance"]["cut_performance"],
                         reference(f"report_logistic_{case}_cut_performance"), "cut_performance", rtol=1e-9)


def test_report_logistic_writes_files(tmp_path):
    infert_data = _load_reference("infert")
    model = smf.glm("case ~ age + parity", data=infert_data, family=sm.families.Binomial()).fit()
    file = str(tmp_path / "logistic")
    glm_logistic_regression.report_logistic(model, file=file)
    sheets = list(pd.read_excel(f"{file}.xlsx", sheet_name=None))
    assert sheets == ["summary", "coefficients", "Confusion Matrix", "confusion matrix performance", "X^2",
                      "pseudo R^2", "scores residuals", "score residual descriptives", "VIF", "Call"]


def test_output_compare_model_logistic_matches_rwf(reference):
    infert = reference("infert")
    null = smf.glm("case ~ 1", data=infert, family=sm.families.Binomial()).fit()
    full = smf.glm("case ~ age + parity + spontaneous", data=infert, family=sm.families.Binomial()).fit()
    result = glm_logistic_regression.output_compare_model_logistic(null, full)
    # p is 1 - pchisq(), as in rwf, so it carries the cancellation error of a value near 1
    assert_matches_reference(result, reference("output_compare_model_logistic"), rtol=1e-6)


def test_compute_y_logistic_matches_rwf(reference):
    expected = reference("compute_y_logistic")
    result = glm_logistic_regression.compute_y_logistic(intercept=0.5, coefficient=-1.2, x=expected["x"])
    np.testing.assert_allclose(result, expected["y"], rtol=1e-14)


def test_plot_logistic_model_matches_rwf(reference):
    """rwf's title argument, melt()'s predictor order and the binomial smooth of a predictor without separation."""
    data = pd.DataFrame({"outcome": [1] * 10 + [0] * 10, "z2": [1] * 11 + [0] * 9, "b1": [1] * 9 + [0] * 11,
                         "a3": [5.2, 4.1, 6.3, 3.9, 5.5, 7.1, 4.8, 6.0, 5.9, 3.5, 8.2, 9.1, 7.7, 10.4, 8.8, 9.9, 7.2,
                                11.0, 8.5, 6.6]})
    p = glm_logistic_regression.plot_logistic_model(data, title="T")
    labels = reference("plot_logistic_model_labels")
    assert p.labels.get("title", None) == labels["title"].iloc[0]
    assert p.labels.get("caption", None) == labels["caption"].iloc[0]
    assert ",".join(p.data["Predictor"].cat.categories) == labels["predictors"].iloc[0]
    p.draw()
    smooth = p.layers[0].data
    smooth = smooth[smooth["group"] == 3].sort_values("x")
    expected = reference("plot_logistic_model_smooth_a3")
    np.testing.assert_allclose(smooth["x"], expected["x"], rtol=1e-12)
    np.testing.assert_allclose(smooth["y"], expected["y"], rtol=1e-6)  # statsmodels' IRLS stops near R's glm


def test_report_logistic_diagnostics_match_rwf(reference, monkeypatch, capsys):
    """autoplot() of the glm: panels 1, 2, 3 and 5 from the linear predictor, deviance and standardized Pearson
    residuals (R 4.6's rstandard) and the hat values of R's last IRLS iteration; labs(title = title) on each."""
    drawn = []
    monkeypatch.setattr(glm_logistic_regression, "report_pdf", lambda *plots, **kwargs: drawn.extend(plots))
    model = smf.glm("case ~ age + parity + spontaneous", data=_load_reference("infert"),
                    family=sm.families.Binomial()).fit()
    glm_logistic_regression.report_logistic(model, title="T")
    assert_autoplot_matches(drawn[0], reference("report_logistic_diagnostics_layers", dtype={"label": str}),
                            reference("report_logistic_diagnostics_labels"), rtol=1e-7, atol=1e-9)


# R: glm(..., data = infert) with weights = rep(c(1, 2, 3, 1), 62), quasibinomial, quasipoisson
# and function terms; coef(summary(m)), deviance, null.deviance, AIC and the first three
# rstandard, rstudent and dffits
GLM_MORE = {
    "freq_weights": ("case ~ age + parity", "binomial", "freq", "z", [
        [-0.034799214, -0.017335680, -0.048178212], [0.626036668, 0.019591974, 0.083658216],
        [553.0605, 554.3243, 559.0605], [[1.4955191, 1.4955191, 0.26253085],
                                         [2.1519969, 2.1519969, 0.36635438],
                                         [2.9718452, 2.9718452, 0.85651169]]]),
    "var_weights": ("case ~ education + spontaneous", "binomial", "var", "z", [
        [-1.07426674, -0.21985226, -0.33469010, 1.03209395],
        [0.49202686, 0.51485310, 0.51755488, 0.14716771],
        [500.2364, 554.3243, 508.2364], [[0.62829234, 0.62829234, 0.15680563],
                                         [2.53933943, 2.53933943, 0.80782178],
                                         [3.19183887, 3.19183887, 1.27630938]]]),
    "quasibinomial": ("case ~ age + parity", "binomial", "X2", "t", [
        [-0.7536827430, 0.0011373418, 0.0146617423], [0.840939125, 0.025932846, 0.108337853],
        [316.1495, 316.1711, np.nan], [[1.4022359, 1.4050207, 0.32514152],
                                       [1.4218768, 1.4248632, 0.22613502],
                                       [1.3910039, 1.3936764, 0.31837071]]]),
    "quasipoisson": ("spontaneous ~ age + parity", "poisson", "X2", "t", [
        [-0.240498547, -0.030135682, 0.271108634], [0.486703469, 0.015586657, 0.051641032],
        [234.6762, 257.2803, np.nan], [[0.14585720, 0.14556555, 0.048640743],
                                       [-0.58721783, -0.58643109, -0.074429894],
                                       [-1.24232573, -1.24371148, -0.331713891]]]),
    "functions": ("case ~ np.log(age) + parity + I(age**2)", "binomial", None, "z", [
        [-3.0768332e-01, -1.4652737e-01, 1.5375971e-02, 9.0030061e-05],
        [13.0066115802, 4.4347707053, 0.1093508551, 0.0021923044],
        [316.1482, 316.1711, 324.1482], [[1.4098932, 1.4098932, 0.33543750],
                                         [1.4356579, 1.4356579, 0.29763217],
                                         [1.3998242, 1.3998242, 0.34021255]]]),
}


@pytest.mark.parametrize("case", list(GLM_MORE))
def test_r_glm_weights_quasi_and_function_terms_match_r(case):
    formula, family, option, test, (estimate, se, deviances, residuals) = GLM_MORE[case]
    infert_data = datasets.load_dataset("infert")
    weights = np.tile([1, 2, 3, 1], 62)
    arguments = {"freq": {"freq_weights": weights}, "var": {"var_weights": weights}}.get(option, {})
    model = smf.glm(formula, data=infert_data, family=FAMILIES[family], **arguments)
    model = model.fit(scale="X2") if option == "X2" else model.fit()
    fit = glm_logistic_regression._r_glm(model)
    np.testing.assert_allclose(fit["coefficients"], estimate, rtol=1e-7)
    np.testing.assert_allclose(fit["se"], se, rtol=1e-7)
    np.testing.assert_allclose([fit["deviance"], fit["null_deviance"], fit["aic"]], deviances,
                               rtol=1e-6)
    influence = np.c_[fit["rstandard"], fit["rstudent"], fit["dffits"]][:3]
    np.testing.assert_allclose(influence, residuals, rtol=1e-6)
    assert fit["labels_test"][0] == f"{test} value"
    if option == "X2":
        assert fit["family"] == "quasi" + family
    if option in ("freq", "var"):
        np.testing.assert_array_equal(fit["prior_weights"], weights)


# Same cases as influence_cases in tests/reference/make_reference.R: R 4.6.2's rstandard, rstudent,
# dffits, hatvalues, cooks.distance and dfbeta (Pearson residuals; no leave-one-out dispersion for
# binomial and poisson)
INFLUENCE_TOY = pd.DataFrame({"x": list(range(1, 20)) + [30],
                              "y": [1] + [0] * 9 + [1, 1, 1, 0, 1, 1, 1, 1, 1, 0]})
INFLUENCE_CASES = {
    "toy": ("y ~ x", "binomial", False, None),
    "binomial_weighted": ("case ~ education + spontaneous", "binomial", True, None),
    "poisson_weighted": ("spontaneous ~ age + parity", "poisson", True, None),
    "quasibinomial_weighted": ("case ~ age + parity", "binomial", True, "X2"),
    "gaussian_weighted": ("age ~ parity + spontaneous", "gaussian", True, None),
}


@pytest.mark.parametrize("case", list(INFLUENCE_CASES))
def test_r_glm_influence_matches_r(reference, case):
    formula, family, weighted, scale = INFLUENCE_CASES[case]
    data = INFLUENCE_TOY if case == "toy" else _load_reference("infert")
    weights = {"var_weights": np.tile([1, 2, 3, 1], 62)} if weighted else {}
    model = smf.glm(formula, data=data, family=FAMILIES[family], **weights)
    fit = glm_logistic_regression._r_glm(model.fit(scale=scale) if scale else model.fit())
    expected = reference(f"glm_influence_{case}")
    got = pd.DataFrame(np.c_[fit["rstandard"], fit["rstudent"], fit["dffits"], fit["hat"],
                             fit["cooks"], fit["dfbeta"]], columns=expected.columns)
    # atol: the smallest residual, 0.001, is what is left of y - mu near 1, so its last bits (2.3e-15) change
    # with the processor
    assert_frame_matches(got, expected, case, rtol=1e-12, atol=1e-14)


def test_report_logistic_function_terms(capsys):
    # R: report_logistic(glm(case ~ factor(education) + log(age), family = binomial, data = infert))
    model = smf.glm("case ~ C(education) + np.log(age)", data=datasets.load_dataset("infert"),
                    family=sm.families.Binomial()).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert list(result["scores"].columns[:3]) == ["variable.case", "variable.C(education)",
                                                  "variable.log(age)"]
    np.testing.assert_allclose(result["coefficients"]["Estimate"],
                               [-0.911131, 0.004191, 0.023064, 0.061460], atol=1e-6)
    np.testing.assert_allclose(result["logistic_output"]["AIC"], [324.1636], rtol=1e-6)


def test_output_compare_model_logistic_equal_df_matches_rwf():
    # R: output_compare_model_logistic(glm(case ~ age, binomial, infert), glm(case ~ parity, ...)):
    # X^2 = 0.01654759, df = 0, p = 0 (pchisq(x, 0) is 1)
    infert_data = datasets.load_dataset("infert")
    models = [smf.glm(f"case ~ {x}", data=infert_data, family=sm.families.Binomial()).fit()
              for x in ("age", "parity")]
    result = glm_logistic_regression.output_compare_model_logistic(*models)
    np.testing.assert_allclose(result["X^2"], [0.01654759], rtol=1e-6)
    assert result["df"].tolist() == [0] and result["p"].tolist() == [0.0]


def test_report_logistic_call_keeps_the_link(capsys):
    # R: report_logistic(glm(case ~ age + parity, family = binomial(link = "probit"), data = d0))
    d0 = datasets.load_dataset("infert")
    model = smf.glm("case ~ age + parity", data=d0,
                    family=sm.families.Binomial(link=sm.families.links.Probit())).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert result["model_call"].iloc[0, 0] == (
        'glm(formula=case~age+parity,family=binomial(link="probit"),,data=d0)')


def test_report_logistic_call_shows_the_weights(capsys):
    # R: w <- rep(c(1, 2, 3, 1), 62); call_to_string(glm(case ~ age, family = binomial, data = d,
    # weights = w)), the same with five predictors (deparse breaks the line: ",,"), and
    # d$ww <- w; glm(case ~ age + parity + spontaneous + induced, ..., weights = ww)
    d = datasets.load_dataset("infert")
    w = np.tile([1.0, 2, 3, 1], 62)
    binomial = sm.families.Binomial()
    cases = [("case ~ age", {"var_weights": w},
              "glm(formula=case~age,family=binomial,data=d,weights=w)"),
             ("case ~ age", {"freq_weights": w},
              "glm(formula=case~age,family=binomial,data=d,weights=w)"),
             ("case ~ age + parity + spontaneous + induced + education", {"var_weights": w},
              "glm(formula=case~age+parity+spontaneous+induced+education,,family=binomial,data=d,"
              "weights=w)")]
    for formula, weights, expected in cases:
        model = smf.glm(formula, data=d, family=binomial, **weights).fit()
        result = glm_logistic_regression.report_logistic(model, fast=True)
        assert result["model_call"]["call"].iloc[0] == expected
    d["ww"] = w
    model = smf.glm("case ~ age + parity + spontaneous + induced", data=d, family=binomial,
                    var_weights=d["ww"]).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert result["model_call"]["call"].iloc[0] == (
        "glm(formula=case~age+parity+spontaneous+induced,family=binomial,,data=d,weights=ww)")


def test_report_logistic_weights_with_dropped_rows_match_rwf(capsys):
    # R: d <- infert; d$age[c(5, 9)] <- NA; w <- rep(c(1, 2, 3, 1), 62);
    # report_logistic(glm(case ~ age + parity, binomial, d, weights = w)): the call names w
    # (deparse breaks the line before weights: ",,"), model$model ends with "(weights)" (scores
    # rows 4, 6, 7: weights 1, 2, 3), and VIF of age and parity 1.013107
    d = datasets.load_dataset("infert")
    d.loc[[4, 8], "age"] = np.nan
    w = np.tile([1.0, 2, 3, 1], 62)
    model = smf.glm("case ~ age + parity", data=d, family=sm.families.Binomial(),
                    var_weights=w).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert result["model_call"]["call"].iloc[0] == (
        "glm(formula=case~age+parity,family=binomial,data=d,,weights=w)")
    scores = result["scores"]
    assert list(scores.columns[:5]) == ["variable.case", "variable.age", "variable.parity",
                                        "variable.(weights)", "weights"]
    assert scores["variable.(weights)"].iloc[3:6].tolist() == [1, 2, 3]
    np.testing.assert_allclose(result["VIF"]["VIF"], [1.013107] * 2, rtol=1e-6)
    descriptives = result["score_descriptives"]
    row = descriptives[descriptives["variable"] == "variable.(weights)"].iloc[0]
    np.testing.assert_allclose(row[["n", "mean", "sd"]].astype(float),
                               [246, 1.756098, 0.831438031], rtol=1e-6)
    # R: report_logistic(glm(case ~ age, binomial, infert, weights = w)): "(weights)" makes
    # model$model 3 columns, so car::vif runs and stops ("model contains fewer than 2 terms");
    # an intercept-only model's scores start with variable.case, variable.(weights)
    d0 = datasets.load_dataset("infert")
    model = smf.glm("case ~ age", data=d0, family=sm.families.Binomial(), var_weights=w).fit()
    capsys.readouterr()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert "model contains fewer than 2 terms" in capsys.readouterr().out
    assert result["VIF"].empty
    model = smf.glm("case ~ 1", data=d0, family=sm.families.Binomial(), var_weights=w).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert list(result["scores"].columns[:3]) == ["variable.case", "variable.(weights)", "weights"]
    assert result["model_call"]["call"].iloc[0] == (
        "glm(formula=case~1,family=binomial,data=d0,weights=w)")


def test_report_logistic_separation_matches_rwf(capsys):
    # R: set.seed(1); x <- 1:20; z <- rnorm(20); y <- as.numeric(x > 10);
    # report_logistic(glm(y ~ x + z, binomial)): the clamped logit link gives working weights of
    # 2.22e-16
    z = [-0.6264538107, 0.1836433242, -0.8356286124, 1.5952808021, 0.3295077718, -0.8204683841,
         0.4874290524, 0.7383247051, 0.5757813517, -0.3053883872, 1.5117811812, 0.3898432364,
         -0.6212405999, -2.2146998871, 1.1249309181, -0.0449336090, -0.0161902630, 0.9438362342,
         0.8212211700, 0.5939013212]
    sep = pd.DataFrame({"x": np.arange(1, 21), "z": z, "y": (np.arange(1, 21) > 10).astype(float)})
    # R's glm() warns too: "algorithm did not converge", "fitted probabilities numerically 0 or 1"
    with pytest.warns(PerfectSeparationWarning):
        model = smf.glm("y ~ x + z", data=sep, family=sm.families.Binomial()).fit()
    with np.errstate(all="ignore"):
        result = glm_logistic_regression.report_logistic(model, fast=True)
    scores = result["scores"].head(3)
    np.testing.assert_allclose(scores["weights"], 2.220446049250313e-16, rtol=1e-12)
    np.testing.assert_allclose(scores["hatvalues"],
                               [9.854462835e-06, 6.998899391e-06, 6.773336769e-06], rtol=1e-6)
    np.testing.assert_allclose(scores["dffits"],
                               [-4.677791608e-11, -3.942194318e-11, -3.878148090e-11], rtol=1e-6)


@pytest.mark.filterwarnings("ignore:The InversePower link function does not respect")
def test_r_glm_weighted_gaussian_and_gamma_aic_match_r():
    # R: glm(age ~ parity + induced, gaussian / Gamma, infert,
    #        weights = rep(c(1, 2, 3, 1), 62))$aic;
    # gaussian()$aic subtracts sum(log(wt)), Gamma()$aic takes n = sum(wt)
    infert_data = datasets.load_dataset("infert")
    weights = np.tile([1.0, 2.0, 3.0, 1.0], 62)
    for family, aic in ((sm.families.Gaussian(), 1550.34742737697),
                        (sm.families.Gamma(), 2652.03036033938)):
        model = smf.glm("age ~ parity + induced", data=infert_data, family=family,
                        var_weights=weights).fit()
        np.testing.assert_allclose(glm_logistic_regression._r_glm(model)["aic"], aic, rtol=1e-12)


def test_r_glm_fixed_scale_is_not_quasi():
    # R: summary(glm(case ~ age + parity, binomial, infert)): fit(scale = 1) is the binomial,
    # Std. Error 0.835836262293882, 0.0257754840268024, 0.10768045285892, AIC 322.14952601269
    model = smf.glm("case ~ age + parity", data=datasets.load_dataset("infert"),
                    family=sm.families.Binomial())
    fit = glm_logistic_regression._r_glm(model.fit(scale=1.0))
    assert fit["family"] == "binomial" and fit["labels_test"][0] == "z value"
    np.testing.assert_allclose(fit["se"], [0.835836262293882, 0.0257754840268024, 0.10768045285892],
                               rtol=1e-9)
    np.testing.assert_allclose(fit["aic"], 322.14952601269, rtol=1e-12)
    with pytest.raises(ValueError, match="fixed scale"):
        glm_logistic_regression._r_glm(model.fit(scale=2.0))


def test_output_compare_model_logistic_equal_df_not_better_matches_rwf():
    # R: output_compare_model_logistic(glm(case ~ parity, ...), glm(case ~ age, ...)) and a model
    # with itself: df = 0 and X^2 <= 0 give p = 1 (pchisq(x, 0) is 0 for x <= 0)
    infert_data = datasets.load_dataset("infert")
    age, parity = [smf.glm(f"case ~ {x}", data=infert_data, family=sm.families.Binomial()).fit()
                   for x in ("age", "parity")]
    result = glm_logistic_regression.output_compare_model_logistic(parity, age)
    np.testing.assert_allclose(result["X^2"], [-0.0165475925086298], rtol=1e-9)
    assert result["p"].tolist() == [1.0]
    assert glm_logistic_regression.output_compare_model_logistic(age, age)["p"].tolist() == [1.0]


# R: set.seed(1); x <- 1:20; z <- rnorm(20); y <- as.numeric(x > 10);
# report_logistic(glm(y ~ x + z, binomial(link = ...))): coefficients and the first three hatvalues
# and dffits; R's probit, cloglog and cauchit links clamp at the extremes as the logit does
SEPARATION = {
    "probit": ([-55.97419709318196, 5.10204098439526, 4.11390522140937],
               [3.14146631457854e-07, 2.21630459437685e-07, 2.15753255644224e-07],
               [-8.35192244318234e-12, -7.01511722060939e-12, -6.92147867748895e-12]),
    "cloglog": ([-118.99399704080244, 9.99906586543668, 8.04466614539301],
                [3.63923842884866e-06, 2.68486397665716e-06, 2.58916358237615e-06],
                [-2.84267328537121e-11, -2.44164445036913e-11, -2.39773389227748e-11]),
    "cauchit": ([-96398699.33700757, 8948862.01405528, 5540800.15236360],
                [0.0305544243596069, 0.0192147678176986, 0.0177437191548711],
                [-7.57834620461426e-06, -6.43474598400637e-06, -6.45619788450625e-06]),
}


@pytest.mark.parametrize("link", list(SEPARATION))
def test_report_logistic_separation_other_links_match_rwf(link, capsys):
    estimate, hat, dffits = SEPARATION[link]
    z = [-0.6264538107, 0.1836433242, -0.8356286124, 1.5952808021, 0.3295077718, -0.8204683841,
         0.4874290524, 0.7383247051, 0.5757813517, -0.3053883872, 1.5117811812, 0.3898432364,
         -0.6212405999, -2.2146998871, 1.1249309181, -0.0449336090, -0.0161902630, 0.9438362342,
         0.8212211700, 0.5939013212]
    sep = pd.DataFrame({"x": np.arange(1, 21), "z": z, "y": (np.arange(1, 21) > 10).astype(float)})
    links = {"probit": sm.families.links.Probit(), "cloglog": sm.families.links.CLogLog(),
             "cauchit": sm.families.links.Cauchy()}
    with pytest.warns(PerfectSeparationWarning):  # R's glm(): "algorithm did not converge"
        model = smf.glm("y ~ x + z", data=sep, family=sm.families.Binomial(link=links[link])).fit()
    with np.errstate(all="ignore"):
        result = glm_logistic_regression.report_logistic(model, fast=True)
    np.testing.assert_allclose(result["coefficients"]["Estimate"], estimate, rtol=1e-6)
    scores = result["scores"].head(3)
    np.testing.assert_allclose(scores["weights"], 2.220446049250313e-16 if link != "cauchit"
                               else [7.10606574544111e-24, 6.05582814982603e-24,
                                     6.06928928753540e-24], rtol=1e-6)
    np.testing.assert_allclose(scores["hatvalues"], hat, rtol=1e-6)
    np.testing.assert_allclose(scores["dffits"], dffits, rtol=1e-6)


def test_report_logistic_contrast_and_external_terms_match_rwf(capsys):
    # R: infert with age NA in rows 3 and 10;
    # report_logistic(glm(case ~ exp(age/10) + relevel(education, ref = "12+ yrs"), binomial)) and
    # ext <- infert$parity; report_logistic(glm(case ~ age + ext, binomial, infert))
    infert_data = datasets.load_dataset("infert")
    with_na = infert_data.assign(age=infert_data["age"].where(~infert_data.index.isin([2, 9])))
    model = smf.glm('case ~ np.exp(age / 10) + C(education, Treatment(reference="12+ yrs"))',
                    data=with_na, family=sm.families.Binomial()).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    np.testing.assert_allclose(result["coefficients"]["Estimate"],
                               [-0.701249261554851, 0.000974537518396927, -0.317692540706193,
                                -0.0472988380948894], rtol=1e-9)
    assert len(result["scores"]) == 246
    ext = infert_data["parity"].to_numpy(float)  # noqa: F841 (read by the formula)
    model = smf.glm("case ~ age + ext", data=infert_data, family=sm.families.Binomial()).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert list(result["scores"].columns[:3]) == ["variable.case", "variable.age", "variable.ext"]
    np.testing.assert_allclose(result["coefficients"]["Estimate"],
                               [-0.75368274303532345, 0.00113734178344451, 0.01466174225078348],
                               rtol=1e-9)


def test_report_logistic_external_term_with_dropped_rows_matches_rwf(capsys):
    # R: infert with age NA in rows 3, 11 and 31, z <- (0:247) %% 7 / 3 outside the data;
    # report_logistic(glm(case ~ age + z, binomial, infert)): model.frame takes z from the
    # formula's environment and drops the same 3 rows (245 left)
    infert_data = datasets.load_dataset("infert")
    with_na = infert_data.assign(age=infert_data["age"].where(~infert_data.index.isin([2, 10, 30])))
    z = np.arange(len(with_na)) % 7 / 3  # noqa: F841 (read by the formula)
    model = smf.glm("case ~ age + z", data=with_na, family=sm.families.Binomial()).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    scores = result["scores"]
    assert len(scores) == 245 and list(scores.columns[:3]) == ["variable.case", "variable.age",
                                                                "variable.z"]
    np.testing.assert_allclose(scores["variable.z"].iloc[:4], [0, 1 / 3, 1, 4 / 3], rtol=1e-15)
    np.testing.assert_allclose(scores["variable.z"].iloc[27:30], [1 / 3, 1, 4 / 3], rtol=1e-15)
    columns = ["weights", "effects", "dfbeta.z", "hatvalues"]
    np.testing.assert_allclose(scores[columns].iloc[[0, 1, 2]],
                               [[0.219989380016415, 5.3135874237953642, -0.026700235421120839,
                                 0.01658188442322822],
                                [0.218786105529082, 0.0397292859555263, -0.022195456941362511,
                                 0.02578822652661502],
                                [0.219701926544921, -0.0239819638338733, -0.000592726903652501,
                                 0.00502851863234554]], rtol=1e-9)
    np.testing.assert_allclose(result["coefficients"]["Estimate"],
                               [-0.69473956693609, -0.00108147299890, 0.00488692014304], rtol=1e-9)
    np.testing.assert_allclose(result["VIF"].iloc[:, 0], [1.00644234001159] * 2, rtol=1e-12)


def test_report_logistic_intercept_only_names_match_rwf(capsys):
    # R: names(report_logistic(glm(case ~ 1, binomial, infert))$scores): a one-column model$model
    # keeps its name in data.frame(variable = model$model), as dfbeta's one column does
    model = smf.glm("case ~ 1", data=datasets.load_dataset("infert"),
                    family=sm.families.Binomial()).fit()
    result = glm_logistic_regression.report_logistic(model, fast=True)
    assert list(result["scores"].columns) == [
        "case", "weights", "prior_weights", "linear_predictors", "effects", "fitted", "residuals",
        "standardized_residuals", "student_residuals", "(Intercept)", "dffits", "hatvalues"]


# small_quasi_* of make_reference.R: rwf::report_logistic(glm(case ~ education, quasi)) and
# glm(age ~ education + parity, quasi(link = "log")); a Gaussian fit with scale="X2" is R's quasi
SMALL_QUASI = {"identity": ("case ~ education", sm.families.Gaussian()),
               "log": ("age ~ education + parity",
                       sm.families.Gaussian(link=sm.families.links.Log()))}


@pytest.mark.parametrize("case", list(SMALL_QUASI))
def test_report_logistic_quasi_family_matches_rwf(reference, case, capsys):
    """R names the family quasi in the call (with its link when it is not identity), AIC NA."""
    formula, family = SMALL_QUASI[case]
    small_infert = _load_reference("infert")
    model = smf.glm(formula, data=small_infert, family=family).fit(scale="X2")
    result = glm_logistic_regression.report_logistic(model, fast=True)
    name = f"small_quasi_{case}"
    assert_frame_matches(result["logistic_output"], reference(f"{name}_logistic_output"),
                         "logistic_output")
    assert_frame_matches(result["model_call"],
                         reference(f"{name}_model_call", keep_default_na=False), "model_call")
    assert np.isnan(result["logistic_output"]["AIC"].iloc[0])
    coefficients = result["coefficients"].rename_axis("term").reset_index()
    assert_frame_matches(coefficients, reference(f"{name}_coefficients"), "coefficients")
    assert_frame_matches(result["scores"].reset_index(drop=True), reference(f"{name}_scores"),
                         "scores", rtol=1e-6, atol=1e-8)
    # the default scale is R's gaussian: its name in the call and an AIC
    gaussian = glm_logistic_regression.report_logistic(model.model.fit(), fast=True)
    assert "family=gaussian" in gaussian["model_call"]["call"].iloc[0]
    assert np.isfinite(gaussian["logistic_output"]["AIC"].iloc[0])


# small2_glm_start_errors of make_reference.R: glm()'s errors for responses that the starting values
# of gaussian() and quasi (a Gaussian fit with scale="X2") cannot use; "" where R fits the model
SMALL2_LINKS = {"log": sm.families.links.Log(), "inverse": sm.families.links.InversePower(),
                "identity": sm.families.links.Identity()}
SMALL2_GLM = {"gaussian_log_zero": ("case", "log", None),
              "gaussian_inverse_zero": ("case", "inverse", None),
              "gaussian_log_negative": ("negative", "log", None),
              "quasi_log_zero": ("case", "log", "X2"),
              "quasi_log_negative": ("negative", "log", "X2"),
              "quasi_log_zero_negative": ("zero_negative", "log", "X2"),
              "quasi_inverse_zero": ("case", "inverse", "X2"),
              "quasi_inverse_negative": ("negative", "inverse", "X2"),
              "quasi_identity_zero_negative": ("zero_negative", "identity", "X2")}


# glm_report_stops of make_reference.R: fits that R's glm() makes but whose scores or coefficients rwf's
# report_logistic cannot put in its data frames: an aliased coefficient (also in the runaway quasi fit
# of y in -1, 1 and 2 with the inverse link, which glm.fit's pivoting QR ends with rank 2) and prior
# weights of 0
GLM_STOPS = {
    "quasi_inverse_negative": ("negative ~ education",
                               sm.families.Gaussian(link=sm.families.links.InversePower()), "X2", None),
    "aliased_binomial": ("case ~ age + age2 + parity", sm.families.Binomial(), None, None),
    "aliased_quasipoisson": ("case ~ age + age2", sm.families.Poisson(), "X2", None),
    "zero_weights_binomial": ("case ~ age + parity", sm.families.Binomial(), None, "w"),
    "zero_weights_quasibinomial": ("case ~ age + parity", sm.families.Binomial(), "X2", "w"),
}
# statsmodels' own fit of the runaway model overflows on some processors (ValueError: NaN, inf or invalid
# value in weights). pwf refits the model as glm.fit does, so statsmodels only takes its first steps here
RUNAWAY_MAXITER = 3


@pytest.mark.parametrize("case", list(GLM_STOPS))
def test_report_logistic_stops_as_rwf_for_aliased_coefficients_and_zero_weights(case, capsys):
    expected = _load_reference("glm_report_stops", keep_default_na=False).set_index("case").loc[case]
    data = _load_reference("infert")
    data["negative"] = np.where(data["spontaneous"] == 0, -1, data["spontaneous"])
    data["age2"] = data["age"] * 2
    data["w"] = 1.0
    data.loc[[2, 6], "w"] = 0.0
    formula, family, scale, weights = GLM_STOPS[case]
    maxiter = RUNAWAY_MAXITER if case == "quasi_inverse_negative" else 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.glm(formula, data=data, family=family,
                        var_weights=None if weights is None else data[weights]).fit(scale=scale,
                                                                                    maxiter=maxiter)
        fit = glm_logistic_regression._r_glm(model)
        with pytest.raises(ValueError) as failure:
            glm_logistic_regression.report_logistic(model, fast=True)
    assert str(failure.value) == expected["error"]
    assert (fit["rank"], fit["df_residual"], fit["df_null"]) == (
        expected["rank"], expected["df_residual"], expected["df_null"])
    # car::vif's error, which R's try() prints as "Error in vif.default(model) : <message>"
    printed = capsys.readouterr().out
    if expected["printed"]:
        assert expected["printed"].split(" : ", 1)[1] in printed
    else:
        assert "aliased" not in printed


def test_r_glm_takes_rs_path_in_a_runaway_fit():
    # R 4.6.2 with its reference BLAS: glm(negative ~ education, quasi(link = "inverse"), infert). The
    # coefficients run away (3.7e19), so every bit of the least squares counts for where the fit ends
    # and for the aliased third coefficient
    data = _load_reference("infert")
    data["negative"] = np.where(data["spontaneous"] == 0, -1, data["spontaneous"])
    formula, family, scale, _ = GLM_STOPS["quasi_inverse_negative"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.glm(formula, data=data, family=family).fit(scale=scale, maxiter=RUNAWAY_MAXITER)
        fit = glm_logistic_regression._r_glm(model)
    np.testing.assert_array_equal(fit["coefficients"], [
        float.fromhex("0x1.5b29b2185038bp+65"), float.fromhex("-0x1.5b45d475faab6p+65"), np.nan])
    assert (fit["rank"], fit["iter"], fit["deviance"], fit["converged"], fit["boundary"]) == (
        2, 16, 356, True, False)


def test_r_glm_halves_its_step_as_glm_fit():
    # glm_halving_* of make_reference.R: a log-binomial fit whose mu leaves (0, 1) in an iteration, so
    # glm.fit halves the step back towards the last coefficients and stops at the boundary
    data = _load_reference("glm_halving_data")
    expected = _load_reference("glm_halving_fit")
    family = sm.families.Binomial(link=sm.families.links.Log())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = glm_logistic_regression._r_glm(smf.glm("y ~ x", data=data, family=family).fit())
    np.testing.assert_allclose(fit["coefficients"], expected["estimate"], rtol=1e-12)
    np.testing.assert_allclose(fit["fitted"], _load_reference("glm_halving_fitted")["fitted"], rtol=1e-12)
    np.testing.assert_allclose(fit["deviance"], expected["deviance"].iloc[0], rtol=1e-12)
    assert (fit["iter"], fit["boundary"], fit["converged"]) == (
        expected["iter"].iloc[0], expected["boundary"].iloc[0], expected["converged"].iloc[0])


# glm_invalid_start of make_reference.R: responses the family's initialize refuses, and first
# iterations that leave the family's bounds, where glm.fit has no earlier coefficients to halve back
# to; statsmodels fits all these models
GLM_INVALID_D3 = {"x": np.arange(1.0, 9.0), "y": [0, 1, 0.5, 1.5, 0, 1, 2, 1],
                  "z": [-1.0, 1, 2, 0, 3, 1, 2, 4]}
GLM_INVALID = {
    "binomial_log": ("d1", "y", sm.families.Binomial(link=sm.families.links.Log()), None),
    "binomial_identity": ("d1", "y", sm.families.Binomial(link=sm.families.links.Identity()), None),
    "poisson_identity": ("d2", "y", sm.families.Poisson(link=sm.families.links.Identity()), None),
    "binomial_y_above_1": ("d3", "y", sm.families.Binomial(), None),
    "quasibinomial_y_above_1": ("d3", "y", sm.families.Binomial(), "X2"),
    "poisson_negative": ("d3", "z", sm.families.Poisson(), None),
    "quasipoisson_negative": ("d3", "z", sm.families.Poisson(), "X2"),
    "gamma_zero": ("d3", "y", sm.families.Gamma(), None),
    "inverse_gaussian_zero": ("d3", "y", sm.families.InverseGaussian(), None),
}


@pytest.mark.parametrize("case", list(GLM_INVALID))
def test_report_logistic_stops_as_glm_for_invalid_responses_and_first_steps(case):
    expected = _load_reference("glm_invalid_start").set_index("case").loc[case, "error"]
    name, response, family, scale = GLM_INVALID[case]
    data = pd.DataFrame({
        "d1": {"x": np.arange(1, 11), "y": [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]},
        "d2": {"x": np.arange(1, 13), "y": [0, 1, 0, 2, 1, 3, 2, 5, 4, 6, 8, 7]},
        "d3": GLM_INVALID_D3}[name])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.glm(f"{response} ~ x", data=data, family=family).fit(scale=scale)
        with pytest.raises(ValueError) as failure:
            glm_logistic_regression.report_logistic(model, fast=True)
    assert str(failure.value) == expected


# glm() fits quasi_inverse_negative, but rwf's report_logistic cannot report it: see GLM_STOPS
@pytest.mark.parametrize("case", [case for case in SMALL2_GLM if case != "quasi_inverse_negative"])
def test_report_logistic_stops_as_glm_for_starting_values(case, capsys):
    expected = _load_reference("small2_glm_start_errors", keep_default_na=False)
    expected = expected.set_index("case").loc[case, "error"]
    data = _load_reference("infert")
    data["zero_negative"] = data["spontaneous"] - 1
    data["negative"] = np.where(data["spontaneous"] == 0, -1, data["spontaneous"])
    response, link, scale = SMALL2_GLM[case]
    family = sm.families.Gaussian(link=SMALL2_LINKS[link])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.glm(f"{response} ~ education", data=data, family=family)
        try:
            model = model.fit(scale=scale)
        except ValueError as failure:
            # statsmodels cannot fit a negative response with the log link either on most processors;
            # on others rounding leads it to a fit, which report_logistic then refuses as R
            assert (response, link) == ("negative", "log") and "estimation infeasible" in str(failure)
            assert expected
            return
        if expected:
            with pytest.raises(ValueError) as failure:
                glm_logistic_regression.report_logistic(model, fast=True)
            assert str(failure.value) == expected
        else:
            result = glm_logistic_regression.report_logistic(model, fast=True)
            assert np.isnan(result["logistic_output"]["AIC"].iloc[0])
