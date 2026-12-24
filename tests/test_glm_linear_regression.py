import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

from conftest import _load_data, _load_reference, assert_autoplot_matches  # noqa: E402
import pwf  # noqa: E402
from pwf import glm_linear_regression  # noqa: E402

CASES = {"simple": "charges ~ age", "mixed": "charges ~ age * bmi + smoker + region",
         "additive": "charges ~ age + bmi + children"}


def assert_frame_matches(got, expected, label, rtol=1e-8, atol=1e-10):
    assert list(got.columns) == list(expected.columns), label
    assert len(got) == len(expected), label
    for column in expected.columns:
        if pd.api.types.is_numeric_dtype(expected[column]) and not pd.api.types.is_bool_dtype(expected[column]):
            np.testing.assert_allclose(pd.to_numeric(got[column]).to_numpy(float), expected[column].to_numpy(float),
                                       rtol=rtol, atol=atol, err_msg=f"{label} {column}")
        else:
            assert got[column].astype(str).tolist() == expected[column].astype(str).tolist(), (label, column)


@pytest.fixture(scope="module")
def results():
    df_insurance = _load_data("insurance")
    np.random.seed(1)

    def run(formula):
        pwf.set_seed(1)  # make_reference.R calls set.seed(1) before each case
        return glm_linear_regression.report_regression(smf.ols(formula, data=df_insurance).fit(),
                                                       plot_diagnostics=False)
    return {case: run(formula) for case, formula in CASES.items()}


@pytest.mark.parametrize("case", list(CASES))
def test_report_regression_matches_rwf(results, reference, case):
    result = results[case]
    for part in ["r", "coefficients", "deviance", "call"]:
        assert_frame_matches(result[part], reference(f"report_regression_{case}_{part}"), part)
    anova = result["anova"].rename_axis("term").reset_index()
    assert_frame_matches(anova, reference(f"report_regression_{case}_anova"), "anova")
    assert_frame_matches(result["variance_covariance"].reset_index(drop=True),
                         reference(f"report_regression_{case}_variance_covariance"), "vcov")
    outliers = result["outlier_test"].rename_axis("observation").reset_index()
    outliers["observation"] = outliers["observation"] + 1  # R numbers rows from 1
    assert_frame_matches(outliers, reference(f"report_regression_{case}_outlier_test"), "outliers")
    assert_frame_matches(result["diagnostics"].reset_index(drop=True),
                         reference(f"report_regression_{case}_diagnostics"), "diagnostics", rtol=1e-7, atol=1e-8)
    dw = reference(f"report_regression_{case}_durbin_watson")
    assert list(result["durbin_watson"].columns) == list(dw.columns)
    np.testing.assert_allclose(result["durbin_watson"][["dw.r", "dw.dw"]].to_numpy(float),
                               dw[["dw.r", "dw.dw"]].to_numpy(float), rtol=1e-10)
    assert result["durbin_watson"]["dw.alternative"].tolist() == ["two.sided"]
    # the bootstrap p value is R's draws under pwf.set_seed, so it equals R's exactly
    assert result["durbin_watson"]["dw.p"][0] == dw["dw.p"][0]


@pytest.mark.parametrize("case", list(CASES))
def test_report_regression_vif_matches_rwf(results, reference, case):
    vif = results[case]["vif"]
    if case == "additive":
        assert_frame_matches(vif.reset_index(drop=True), reference(f"report_regression_{case}_vif"), "vif")
    else:
        assert vif.empty


def test_report_regression_writes_files(tmp_path):
    file = str(tmp_path / "regression")
    model = smf.ols(CASES["additive"], data=_load_data("insurance")).fit()
    glm_linear_regression.report_regression(model, file=file, plot_diagnostics=False)
    sheets = list(pd.read_excel(f"{file}.xlsx", sheet_name=None))
    assert sheets == ["r", "Coefficients", "ANOVA", "Variance Covariance", "Outliers", "Durbin Watson", "VIF",
                      "Diagnostics", "Call"]


MORE_CASES = {"poly": "charges ~ age + I(age**2) + sex", "log": "np.log(charges) ~ age + smoker * sex",
              "noint": "charges ~ 0 + age + bmi", "na": "charges ~ bmi + children + smoker"}


@pytest.mark.parametrize("case", list(MORE_CASES))
def test_report_regression_more_models_match_rwf(reference, case):
    # R's spelling of patsy terms (I(age^2), log(charges)); car::vif fails without an intercept or when a
    # predictor spans terms (age in age and I(age^2)), so rwf has no VIF table there
    data = _load_data("insurance")
    if case == "na":
        data.loc[[4, 49, 499], "bmi"] = np.nan
        data.loc[[6, 69], "children"] = np.nan
    result = glm_linear_regression.report_regression(smf.ols(MORE_CASES[case], data=data).fit(),
                                                     plot_diagnostics=False)
    for part in ["r", "coefficients", "deviance"]:
        assert_frame_matches(result[part], reference(f"report_regression_{case}_{part}"), part)
    anova = result["anova"].rename_axis("term").reset_index()
    assert_frame_matches(anova, reference(f"report_regression_{case}_anova"), "anova")
    vif = reference(f"report_regression_{case}_vif")
    if vif.shape[1] == 0 or (vif.shape == (0, 1)):
        assert result["vif"].empty
    else:
        assert_frame_matches(result["vif"].reset_index(drop=True), vif, "vif")


def test_report_regression_diagnostics_match_rwf(reference, monkeypatch, capsys):
    """autoplot(model, which = 1:6, ncol = 2) + labs(title = title, ...): rwf's default title "" blanks the six titles."""
    drawn = []
    monkeypatch.setattr(glm_linear_regression, "report_pdf", lambda *plots, **kwargs: drawn.extend(plots))
    model = smf.ols("age ~ parity + induced", data=_load_reference("infert")).fit()
    glm_linear_regression.report_regression(model)
    assert_autoplot_matches(drawn[0], reference("report_regression_diagnostics_layers", dtype={"label": str}),
                            reference("report_regression_diagnostics_labels", keep_default_na=False, na_values=[]))


def test_plot_scatterplot_matches_rwf(reference):
    """rwf's plot names, its captions (pairwise n, r, explained variance, line and angle for y ~ x; n alone for
    another formula) and no plot for a pair with fewer than 2 complete rows."""
    data = _load_data("insurance")
    data.loc[[1, 4], "bmi"] = np.nan  # make_reference.R's plots_insurance
    data.loc[6, "charges"] = np.nan
    plots = {"default": glm_linear_regression.plot_scatterplot(data[["age", "bmi", "children"]], title="T"),
             "poly": glm_linear_regression.plot_scatterplot(data[["age", "bmi"]], formula="y ~ poly(x, 2)",
                                                            str_aes=False),
             "too_few": glm_linear_regression.plot_scatterplot(pd.DataFrame({"a": [1, np.nan, 3],
                                                                             "b": [np.nan, 2, np.nan]}))}
    expected = reference("plot_scatterplot_captions")
    for case, result in plots.items():
        rows = expected[expected["case"] == case]
        assert list(result) == rows["name"].tolist(), case
        for (_, row), (name, g) in zip(rows.iterrows(), result.items()):
            assert (g is not None) == bool(row["drawn"]), name
            if g is not None:
                assert [t.get_text() for t in g.ax_joint.texts] == [row["caption"]], name
    labels = {name: (g.ax_joint.get_xlabel(), g.ax_joint.get_ylabel()) for name, g in plots["default"].items()}
    assert labels["age_bmi"] == ("Age", "Bmi") and plots["poly"]["age_bmi"].ax_joint.get_xlabel() == "age"


def test_report_regression_refuses_weighted_models():
    # rwf::report_regression stops on lm(weights = ); an OLS refit would be unweighted
    df_insurance = _load_data("insurance")
    weights = np.resize([1, 2], len(df_insurance))
    model = smf.wls("charges ~ age + bmi", data=df_insurance, weights=weights).fit()
    with pytest.raises(ValueError, match="weighted"):
        glm_linear_regression.report_regression(model, plot_diagnostics=False)
    sigma = smf.gls("charges ~ age + bmi", data=df_insurance, sigma=weights).fit()
    with pytest.raises(ValueError, match="weighted"):
        glm_linear_regression.report_regression(sigma, plot_diagnostics=False)
    unweighted = smf.wls("charges ~ age + bmi", data=df_insurance).fit()
    glm_linear_regression.report_regression(unweighted, plot_diagnostics=False)


def test_report_regression_texts_and_intercept_only_match_rwf(monkeypatch, capsys):
    # R: report_regression(lm(mpg ~ 1, mtcars)): dfbeta's single column is "(Intercept)"; the Durbin
    # Watson instruction says "below 1"
    monkeypatch.setattr(glm_linear_regression, "report_pdf", lambda *plots, **kwargs: None)
    data = pd.DataFrame({"mpg": [21.0, 22.8, 21.4, 18.7, 18.1, 14.3, 24.4, 22.8, 19.2, 17.8]})
    result = glm_linear_regression.report_regression(smf.ols("mpg ~ 1", data=data).fit())
    assert "(Intercept)" in result["diagnostics"].columns
    assert "Values above 3 and below 1 are problematic." in capsys.readouterr().out


def test_plot_scatterplot_glm_draws_the_lm_line():
    # R: plot_scatterplot(d, method = "glm") runs: geom_smooth's gaussian glm is the lm line
    data = _load_data("insurance")[["age", "bmi"]]
    assert list(glm_linear_regression.plot_scatterplot(data, method="glm")) == ["age_bmi"]
    with pytest.raises(ValueError, match="'gam' and functions are not supported"):
        glm_linear_regression.plot_scatterplot(data, method="gam")


def test_report_regression_confidence_intervals_use_r_qt():
    # R: confint(lm(y ~ x, d)), d = data.frame(x = c(1, 2, 4, 5), y = c(1.1, 1.9, 4.2, 4.6)); with
    # 2 df, statsmodels' conf_int() (scipy's t.ppf) is 1e-11 away
    data = pd.DataFrame({"x": [1, 2, 4, 5], "y": [1.1, 1.9, 4.2, 4.6]})
    result = glm_linear_regression.report_regression(smf.ols("y ~ x", data=data).fit(),
                                                     plot_diagnostics=False)
    coefficients = result["coefficients"].set_index("Row.names").loc[["(Intercept)", "x"]]
    np.testing.assert_allclose(coefficients["2.5 %"], [-1.1491311465908829, 0.5439582857666736],
                               rtol=1e-13)
    np.testing.assert_allclose(coefficients["97.5 %"], [1.4691311465908832, 1.3160417142333263],
                               rtol=1e-13)


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning")
def test_report_regression_diagnostics_of_an_aliased_model_match_r(reference, load_data):
    # bmi is NA in R's lm (age_bmi = age + bmi): stats' influence measures and dfbeta(model),
    # whose columns leave bmi out (tests/reference/make_reference.R), and car::outlierTest(model)
    # (case 35: rstudent 2.580582, p 0.0142164012722707, bonf.p 0.568656050890826); rwf stops on
    # an aliased coefficient, pwf runs (notes/TODO.md section 5)
    data = load_data("insurance").iloc[:40].copy()
    data["age_bmi"] = data["age"] + data["bmi"]
    fit = smf.ols("charges ~ age + age_bmi + bmi + children", data=data).fit()
    result = glm_linear_regression.report_regression(fit, plot_diagnostics=False)
    diagnostics = result["diagnostics"]
    expected = reference("lm_influence_aliased_collinear")
    for column, r_column in [("standard_residuals", "rstandard"), ("student_residuals", "rstudent"),
                             ("cooks_distance", "cooks_distance"), ("dffits", "dffits"),
                             ("hatvalues", "hatvalues"), ("covariance_ratio", "covratio")]:
        np.testing.assert_allclose(diagnostics[column], expected[r_column], rtol=1e-11,
                                   err_msg=column)
    names = ["dfbeta.(Intercept)", "dfbeta.age", "dfbeta.age_bmi", "dfbeta.children"]
    assert [c for c in diagnostics.columns if c.startswith("dfbeta")] == names
    np.testing.assert_allclose(diagnostics[names], expected[names], rtol=1e-11)
    outlier = result["outlier_test"]
    assert outlier.index.tolist() == [34]  # pwf's 0-based row label of R's case 35
    np.testing.assert_allclose(outlier[["p", "bonf.p"]].iloc[0],
                               [0.0142164012722707, 0.568656050890826], rtol=1e-11)


def test_data_frame_names_match_r():
    # R 4.6.2: names(data.frame(dfbeta = m, check.names = FALSE)) with m a matrix with columns
    # "(Intercept)" and "x", then only "(Intercept)"; the same with variable = a data frame
    names = glm_linear_regression._data_frame_names
    assert names(["(Intercept)", "x"], "dfbeta") == ["dfbeta.(Intercept)", "dfbeta.x"]
    assert names(["(Intercept)"], "dfbeta") == ["(Intercept)"]
    assert names(pd.Index(["y", "x"]), "variable") == ["variable.y", "variable.x"]
    assert names(pd.Index(["y"]), "variable") == ["y"]


def test_report_regression_diagnostics_of_a_hat_value_of_one_match_r():
    # R 4.6.2, d = data.frame(y = c(1.2, 3.4, 2.2, 5.1, 4.4, 2.5, 3.9),
    # g = c(rep("a", 3), rep("b", 3), "c")): rstandard, rstudent, dffits, cooks.distance and
    # covratio of lm(y ~ g, d); the case alone in its group has a hat value of 1, so NaN, and a
    # dfbeta of 0; car::outlierTest drops its NaN rstudent
    data = pd.DataFrame({"y": [1.2, 3.4, 2.2, 5.1, 4.4, 2.5, 3.9], "g": list("aaabbbc")})
    result = glm_linear_regression.report_regression(smf.ols("y ~ g", data=data).fit(),
                                                     plot_diagnostics=False)
    diagnostics = result["diagnostics"]
    expected = {
        "standard_residuals": [-1.0625425602734719, 1.1289514702905628, -0.0664089100170912,
                               1.0957470152820163, 0.3984534601025518, -1.4942004753845681],
        "student_residuals": [-1.0861507732834106, 1.1844461242957498, -0.0575435337648429,
                              1.1343399216711050, 0.3521298163710329, -1.9467329510701463],
        "dffits": [-0.7680245771797123, 0.8375298864396489, -0.0406894229385575, 0.8020994507842553,
                   0.2489933810139310, -1.3765480708609998],
        "cooks_distance": [0.188166115398750833, 0.212421903711870502, 0.000735023888276352,
                           0.200110253583241221, 0.026460859977949319, 0.372105843439911543],
        "covariance_ratio": [1.314705783408759, 1.124737131529957, 3.543808134820676,
                             1.218691371665185, 3.148763719105054, 0.306694650416269],
    }
    for column, values in expected.items():
        np.testing.assert_allclose(diagnostics[column].iloc[:6], values, rtol=1e-12, err_msg=column)
        assert np.isnan(diagnostics[column].iloc[6]), column
    np.testing.assert_allclose(diagnostics["hatvalues"], [1 / 3] * 6 + [1], rtol=1e-14)
    dfbeta = diagnostics[["dfbeta.(Intercept)", "dfbeta.gb", "dfbeta.gc"]]
    assert dfbeta.iloc[6].tolist() == [0, 0, 0]
    np.testing.assert_allclose(dfbeta["dfbeta.gb"].iloc[3:6], [0.55, 0.2, -0.75], rtol=1e-12)
    outlier = result["outlier_test"]
    np.testing.assert_allclose(outlier[["rstudent", "bonf.p"]].iloc[0],
                               [-1.9467329510701463, 0.88045], rtol=1e-5)
