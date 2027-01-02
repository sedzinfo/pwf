import matplotlib

matplotlib.use("Agg")

import re  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from conftest import assert_matches_reference  # noqa: E402
import pwf  # noqa: E402
from pwf import glm_one_way_anova as anova  # noqa: E402

# ez's warnings, which rwf gives too (their words and order are checked in
# test_factorial_anova_options.py, test_ez_warnings_and_types_as_in_r): ignored here, so that a run
# with -W error shows the warnings R does not give
EZ_WARNING_FILTERS = [
    pytest.mark.filterwarnings(f"ignore:{re.escape(start)}:UserWarning")
    for start in ("Data is unbalanced", "Collapsing", "Implementation of ANCOVA", 'Covariate"',
                  'Using "type==1"', "You have removed one or more",
                  "The column supplied as the wid", "contrasts dropped from factor ezCov")]
pytestmark = EZ_WARNING_FILTERS

# pwf._ptukey ports R's ptukey; Games-Howell p-values (non-integer df) agree to 2e-9 relative, 4e-13 absolute
PTUKEY_TOL = {"p": (1e-8, 1e-12)}

# Unchanged from before the ptukey port (the atol decides for the tiny p-values). The port itself agrees with R to
# ~1e-14 (tests/test_ptukey.py); the rest is the input of the p-value: t ratios and Satterthwaite df agree to ~1e-9,
# and at p ~ 1e-10 that moves p by about q^2 times as much (measured: 6e-5 relative on p ~ 4e-10, 5e-15 absolute).
FACTORIAL_P_TOL = (1e-6, 1e-9)


@pytest.fixture
def df_blood_pressure_na(df_blood_pressure):
    """Same NAs as df_blood_pressure_na in tests/reference/make_reference.R (1-based rows there)."""
    df = df_blood_pressure.copy()
    df.loc[[2, 49, 98], "bp_before"] = np.nan
    df.loc[[9, 69], "agegrp"] = np.nan
    return df


def test_compute_kruskal_wallis_test(df_blood_pressure, reference):
    result = anova.compute_kruskal_wallis_test(formula="bp_before ~ agegrp", df=df_blood_pressure)
    assert_matches_reference(result, reference("compute_kruskal_wallis_test"), rtol=1e-10)


def test_compute_kruskal_wallis_test_drops_missing(df_blood_pressure_na, reference):
    result = anova.compute_kruskal_wallis_test(formula="bp_before ~ agegrp", df=df_blood_pressure_na)
    assert_matches_reference(result, reference("compute_kruskal_wallis_test_na"), rtol=1e-10)


def test_compute_kruskal_wallis_test_ci(df_blood_pressure, reference):
    """Point estimates match R exactly; bootstrap bounds only within Monte Carlo error."""
    pwf.set_seed(1)
    result = anova.compute_kruskal_wallis_test(formula="bp_before ~ agegrp", df=df_blood_pressure,
                                               ci=True, nboot=5000)
    bounds = ["etasq_lower", "etasq_upper", "epsilonsq_lower", "epsilonsq_upper"]
    assert_matches_reference(result, reference("compute_kruskal_wallis_test_ci"), rtol=1e-10,
                             column_tol={b: (0, 0.02) for b in bounds})
    row = result.iloc[0]
    assert row["etasq_lower"] < row["etasq"] < row["etasq_upper"]
    assert row["epsilonsq_lower"] < row["epsilonsq"] < row["epsilonsq_upper"]


@pytest.mark.parametrize("var_equal", [True, False])
def test_compute_one_way_test(df_blood_pressure, df_blood_pressure_na, load_data, reference, var_equal):
    cases = {"": ("bp_before ~ agegrp", df_blood_pressure), "na_": ("bp_before ~ agegrp", df_blood_pressure_na),
             "region_": ("charges ~ region", load_data("insurance"))}
    for prefix, (formula, data) in cases.items():
        result = anova.compute_one_way_test(formula, data, var_equal=var_equal)
        # power is R's pnbeta series with R's lbeta (_rcompat.r_pnf), within 1e-15 of R: scipy's
        # ncf.sf was up to 1.5e-10 away
        assert_matches_reference(result, reference(f"compute_one_way_test_{prefix}{str(var_equal).upper()}"),
                                 column_tol={"power": (1e-14, 0)})


@pytest.mark.parametrize("case", ["bp", "region"])
def test_compute_posthoc(df_blood_pressure, load_data, reference, case):
    if case == "bp":
        y, x = df_blood_pressure["bp_before"], df_blood_pressure["agegrp"]
    else:
        insurance = load_data("insurance")
        y, x = insurance["charges"], insurance["region"]
    output = anova.compute_posthoc(y, x)["output"]
    for table, name in [("tukey", "tukey"), ("games.howell", "games_howell")]:
        result = output[table].rename_axis("pair").reset_index()
        assert_matches_reference(result, reference(f"compute_posthoc_{case}_{name}"), column_tol=PTUKEY_TOL)


def test_compute_friedman_test(load_data, reference):
    co2 = load_data("co2")
    assert_matches_reference(anova.compute_friedman_test("uptake ~ conc | Plant", co2),
                             reference("compute_friedman_test"))
    incomplete = co2.drop(index=[2, 39])  # rows 3 and 40 in R
    assert_matches_reference(anova.compute_friedman_test("uptake ~ conc | Plant", incomplete),
                             reference("compute_friedman_test_incomplete"))


def test_compute_friedman_test_ci(load_data, reference):
    pwf.set_seed(1)
    result = anova.compute_friedman_test("uptake ~ conc | Plant", load_data("co2"), ci=True, nboot=5000)
    assert_matches_reference(result, reference("compute_friedman_test_ci"),
                             column_tol={"kendall_w_lower": (0, 0.02), "kendall_w_upper": (0, 0.02)})


def test_compute_friedman_test_rejects_replicates():
    df = pd.DataFrame({"y": [1, 2, 3, 4], "g": ["a", "a", "b", "b"], "b": [1, 1, 1, 1]})
    with pytest.raises(ValueError, match="at most one observation"):
        anova.compute_friedman_test("y ~ g | b", df)


@pytest.mark.parametrize("table", ["fisher", "welch", "kruskal_wallis", "games_howell", "tukey", "homogeneity"])
def test_report_oneway(df_blood_pressure_na, reference, table):
    result = anova.report_oneway(df=df_blood_pressure_na, dv=[4, 5], iv=[2, 3])
    assert_matches_reference(result[table], reference(f"report_oneway_{table}"), column_tol=PTUKEY_TOL)


def test_report_oneway_writes_files(df_blood_pressure, tmp_path):
    file = str(tmp_path / "anova")
    anova.report_oneway(df=df_blood_pressure, dv=["bp_before"], iv=["agegrp"], file=file,
                        plot_means=True, plot_diagnostics=True)
    sheets = pd.read_excel(f"{file}.xlsx", sheet_name=None)
    assert list(sheets) == ["Fisher", "Welch", "Kruskal", "Homogeneity", "Tukey", "Games-Howell", "Descriptives"]
    assert (tmp_path / "anova_means.pdf").exists()
    assert (tmp_path / "anova_diagnostics.pdf").exists()


FACTORIAL_CASES = {
    "between": dict(between=["B1", "B2"]),
    "between_unadjusted": dict(between=["B1", "B2"], white_adjust=False),
    "within": dict(within=["W1", "W2"], within_full=["W1", "W2"]),
    "within_unadjusted": dict(within=["W1", "W2"], white_adjust=False),
    "mixed": dict(within=["W1"], between=["B1"]),
    "mixed_2x2": dict(within=["W1", "W2"], between=["B1", "B2"]),
    "mixed_observed": dict(within=["W1"], between=["B1"], white_adjust=False, observed=["B1"]),
}


@pytest.fixture(scope="module")
def df_factorial():
    from conftest import _load_reference
    return _load_reference("factorial_data")


@pytest.mark.parametrize("case", FACTORIAL_CASES)
def test_report_factorial_anova(df_factorial, reference, case):
    result = anova.report_factorial_anova(df=df_factorial, wid="id", dv=["DV1", "DV2"], **FACTORIAL_CASES[case])
    assert_matches_reference(result["omnibus"], reference(f"report_factorial_anova_{case}_omnibus"))
    # sjstats rounds to 3 decimals, so allow one unit in the last place
    assert_matches_reference(result["omnibus_effect_size"], reference(f"report_factorial_anova_{case}_effect_size"),
                             rtol=0, atol=1.001e-3)
    assert_matches_reference(result["post_hoc"], reference(f"report_factorial_anova_{case}_post_hoc"),
                             column_tol={"p.value": FACTORIAL_P_TOL})


def test_report_factorial_anova_unbalanced(df_factorial, reference):
    unbalanced = df_factorial[~df_factorial["id"].isin([1, 2, 14])]
    result = anova.report_factorial_anova(df=unbalanced, wid="id", dv="DV1", within=["W1"], between=["B1"])
    assert_matches_reference(result["omnibus"], reference("report_factorial_anova_unbalanced_omnibus"))
    assert_matches_reference(result["omnibus_effect_size"], reference("report_factorial_anova_unbalanced_effect_size"),
                             rtol=0, atol=1.001e-3)
    assert_matches_reference(result["post_hoc"], reference("report_factorial_anova_unbalanced_post_hoc"),
                             column_tol={"p.value": FACTORIAL_P_TOL})


def test_report_factorial_anova_writes_excel(df_factorial, tmp_path):
    file = str(tmp_path / "factorial")
    anova.report_factorial_anova(df=df_factorial, wid="id", dv="DV1", within=["W1"], between=["B1"], file=file)
    sheets = list(pd.read_excel(f"{file}.xlsx", sheet_name=None))
    assert sheets == ["ANOVA within", "effect size", "post hoc", "descriptives", "call"]


def test_report_factorial_anova_example_matches_rwf(tmp_path, monkeypatch):
    """rwf's example (set.seed(12345), R 4.6.2): its data and r5, the W2 difference across W1."""
    import doctest
    monkeypatch.chdir(tmp_path)
    namespace = dict(vars(anova))
    for example in doctest.DocTestParser().get_examples(anova.report_factorial_anova.__doc__):
        exec(compile(example.source, "report_factorial_anova", "exec"), namespace)
    np.testing.assert_allclose(namespace["df"]["DV1"].head(3),
                               [12.58552882, 13.60588746, 13.71584026], rtol=1e-9)
    np.testing.assert_allclose(namespace["df"]["DV4"].head(3),
                               [9.558377380, 9.718093549, 11.80396186], rtol=1e-9)
    omnibus = namespace["r5"]["omnibus"]
    assert omnibus["Effect"].tolist() == ["W1", "(Intercept)"]
    np.testing.assert_allclose(omnibus["F"], [1.3855494845, 0.1884015558], rtol=1e-9)
    np.testing.assert_allclose(omnibus["p"], [0.2569618946, 0.6669143748], rtol=1e-9)
    np.testing.assert_allclose(omnibus.loc[0, ["W[M]", "GGe", "HFe"]].to_numpy(dtype=float),
                               [0.9938687634, 0.9939061264, 1.053569088], rtol=1e-9)
    assert list(tmp_path.iterdir()) == []  # the files went into a temporary folder, removed after


def test_report_factorial_anova_diff_as_in_r(df_factorial, reference):
    # within_covariates, between_covariates and types 1/2 are in tests/test_factorial_anova_options.py; diff
    # finishes since rwf's report_factorial_anova() of 22/12: the second level of W2 minus the first
    result = anova.report_factorial_anova(df=df_factorial[df_factorial["W2"] != "F"], wid="id", dv="DV1",
                                          within=["W1"], within_full=["W2"], diff="W2")
    assert_matches_reference(result["omnibus"], reference("report_factorial_anova_diff_omnibus"))
    assert_matches_reference(result["omnibus_effect_size"], reference("report_factorial_anova_diff_effect_size"),
                             rtol=0, atol=1.001e-3)
    assert_matches_reference(result["post_hoc"], reference("report_factorial_anova_diff_post_hoc"),
                             column_tol={"p.value": FACTORIAL_P_TOL})


MANOVA_CASES = {
    "bp": ("bp_before + bp_after ~ C(sex, Sum) * C(agegrp, Sum)", "blood_pressure"),
    "insurance": ("age + bmi + charges ~ C(smoker, Sum) * C(region, Sum)", "insurance"),
}


@pytest.mark.parametrize("case", MANOVA_CASES)
def test_report_manova(load_data, reference, case, capsys):
    from statsmodels.multivariate.manova import MANOVA
    formula, data = MANOVA_CASES[case]
    result = anova.report_manova(MANOVA.from_formula(formula, data=load_data(data)))
    assert_matches_reference(result["multivariate"], reference(f"report_manova_{case}_multivariate"))
    type_three = result["type_three"].rename_axis("term").reset_index()
    assert_matches_reference(type_three, reference(f"report_manova_{case}_type_three"))
    assert "Pillai, Wilks, Hotelling-Lawley and Roy statistics, sequential (Type I)" in capsys.readouterr().out


def test_report_manova_writes_excel(load_data, tmp_path):
    from statsmodels.multivariate.manova import MANOVA
    model = MANOVA.from_formula(MANOVA_CASES["bp"][0], data=load_data("blood_pressure"))
    anova.report_manova(model, file=str(tmp_path / "manova"))
    assert list(pd.read_excel(tmp_path / "manova.xlsx", sheet_name=None)) == ["critical", "call"]


AOV_ES_MODELS = {
    "oneway": ("uptake ~ C(Treatment, Sum)", "co2"),
    "factorial": ("uptake ~ C(Treatment, Sum) * C(Type, Sum)", "co2"),
    "unbalanced": ("charges ~ C(smoker, Sum) * C(region, Sum)", "insurance"),
}


@pytest.mark.parametrize("ss", ["I", "II", "III"])
@pytest.mark.parametrize("case", AOV_ES_MODELS)
def test_compute_aov_es(load_data, reference, case, ss):
    import statsmodels.formula.api as smf
    formula, data = AOV_ES_MODELS[case]
    result = anova.compute_aov_es(smf.ols(formula, data=load_data(data)).fit(), ss=ss)
    assert_matches_reference(result, reference(f"compute_aov_es_{case}_{ss}"))


# Models with aliased coefficients, as aliased_models in make_reference.R
ALIASED_MODELS = {
    "empty_cell": "bp_before ~ C(sex, Sum) * C(agegrp, Sum)",
    "determined": "bp_before ~ C(agegrp, Sum) + C(group, Sum) + C(sex, Sum)",
    "determined_first": "bp_before ~ C(group, Sum) + C(agegrp, Sum) * C(sex, Sum)",
    "confounded": 'Q("yield") ~ C(block, Sum) + C(N, Sum) * C(P, Sum) * C(K, Sum)',
}


@pytest.mark.parametrize("case", ALIASED_MODELS)
@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning")
def test_compute_aov_es_with_aliased_coefficients(load_data, reference, capsys, case):
    """
    summary.aov has no row for a term that adds no degrees of freedom (Type I), car::Anova compares models and
    leaves such a term missing (Type II, with a note), and stops for Type III.
    """
    import statsmodels.formula.api as smf
    if case == "confounded":
        data = reference("npk")
    else:
        data = load_data("blood_pressure")
        data["group"] = np.where(data["agegrp"] == "30-45", "young", "old")
    if case == "empty_cell":
        data = data[~((data["sex"] == "Male") & (data["agegrp"] == "60+"))]
    model = smf.ols(ALIASED_MODELS[case], data=data).fit()
    assert_matches_reference(anova.compute_aov_es(model, ss="I"), reference(f"compute_aov_es_{case}_I"), atol=1e-10)
    assert capsys.readouterr().err == ""
    assert_matches_reference(anova.compute_aov_es(model, ss="II"), reference(f"compute_aov_es_{case}_II"), atol=1e-10)
    assert capsys.readouterr().err == ("Note: model has aliased coefficients\n"
                                       "      sums of squares computed by model comparison\n")
    with pytest.raises(ValueError, match="there are aliased coefficients in the model"):
        anova.compute_aov_es(model, ss="III")


def test_compute_aov_es_with_scales_far_apart_is_not_aliased(load_data):
    """R judges each column by its own size, so a covariate in very large units is no reason for a note."""
    import statsmodels.formula.api as smf
    data = load_data("insurance")
    data["cents"] = data["charges"] * 1e10
    small = anova.compute_aov_es(smf.ols("bmi ~ charges + C(smoker, Sum)", data=data).fit(), ss="II")
    large = anova.compute_aov_es(smf.ols("bmi ~ cents + C(smoker, Sum)", data=data).fit(), ss="I")
    assert small["Df"].tolist() == large["Df"].tolist() == [1, 1, 1335]


def test_compute_aov_es_keeps_the_order_of_the_formula(load_data):
    # R: compute_aov_es(aov(charges ~ age + smoker * region, insurance), ss = "I");
    # patsy puts age last
    import statsmodels.formula.api as smf
    formula = "charges ~ age + C(smoker, Sum) * C(region, Sum)"
    model = smf.ols(formula, data=load_data("insurance")).fit()
    result = anova.compute_aov_es(model, ss="I")
    assert list(result["comparisons"]) == ["age", "smoker", "region", "smoker:region", "Residuals"]
    np.testing.assert_allclose(result["Sum Sq"], [17530192183.15, 123917913224.89, 138426747.7,
                                                  1313057314.4, 53174632098.2], rtol=1e-9)
    # R, with options(contrasts = c("contr.sum", "contr.poly")): ss = "III"
    result = anova.compute_aov_es(model, ss="III")
    assert list(result["comparisons"]) == ["age", "smoker", "region", "smoker:region",
                                           "(Intercept)", "Residuals"]
    np.testing.assert_allclose(result["Sum Sq"][:3], [19855870932.52, 117890636793.35, 658632120.6],
                               rtol=1e-9)


def test_report_manova_keeps_the_order_of_the_formula(load_data, capsys):
    # R: report_manova(manova(cbind(bp_before, bp_after) ~ patient + sex * agegrp, blood_pressure))
    from statsmodels.multivariate.manova import MANOVA
    model = MANOVA.from_formula("bp_before + bp_after ~ patient + C(sex, Sum) * C(agegrp, Sum)",
                                data=load_data("blood_pressure"))
    result = anova.report_manova(model)
    pillai = result["multivariate"].query("type == 'Pillai'")
    terms = ["(Intercept)", "patient", "sex", "agegrp", "sex:agegrp"]
    assert list(pillai["Group"]) == terms + ["Residuals"]
    np.testing.assert_allclose(pillai["Statistic"][:5], [0.9978678413, 0.003729100485, 0.4238722289,
                                                         0.03208571079, 0.03341241425], rtol=1e-8)
    assert list(result["type_three"].index) == terms
    np.testing.assert_allclose(result["type_three"]["test stat"][1:3], [0.01084649, 0.03566871],
                               rtol=1e-6)


def test_report_factorial_anova_accepts_single_names(df_factorial, reference):
    # rwf's reference itself passes within = "W1", between = "B1": a string is one name, not its letters
    result = anova.report_factorial_anova(df=df_factorial, wid="id", dv=["DV1", "DV2"], within="W1", between="B1")
    assert_matches_reference(result["omnibus"], reference("report_factorial_anova_mixed_omnibus"))


def test_report_factorial_anova_call_text_as_rwf(df_factorial, tmp_path):
    # rwf's call sheet: the call as R deparses it, quotes and spaces removed; deparse() writes a
    # backslash of a Windows path twice
    file = str(tmp_path / "factorial")
    anova.report_factorial_anova(df=df_factorial, wid="id", dv=["DV1", "DV2"], within="W1", between="B1", file=file)
    call = pd.read_excel(f"{file}.xlsx", sheet_name="call")["call"].iloc[0]
    deparsed = file.replace("\\", "\\\\")
    assert call == ("report_factorial_anova(df=df_factorial,dv=c(DV1,DV2),wid=id,within=W1,"
                    f"between=B1,file={deparsed})").replace(" ", "")


def test_report_factorial_anova_observed_single_name(df_factorial, reference):
    # observed = "B1" as in rwf's reference: matched as one name (ez's grepl), not as the letters B and 1
    result = anova.report_factorial_anova(df=df_factorial, wid="id", dv=["DV1", "DV2"], within="W1", between="B1",
                                          white_adjust=False, observed="B1")
    assert_matches_reference(result["omnibus"], reference("report_factorial_anova_mixed_observed_omnibus"))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_compute_one_way_test_group_of_one_and_one_group(df_blood_pressure):
    # R: the NA variance of a group of one makes ss_error and all that follows NA; one group gives
    # df_effect 0 and NaN
    data = df_blood_pressure.copy()
    data["agegrp"] = data["agegrp"].astype(str)
    data.loc[0:2, "agegrp"], data.loc[3, "agegrp"] = "zz", "yy"
    fisher = anova.compute_one_way_test("bp_before ~ agegrp", data, var_equal=True).iloc[0]
    np.testing.assert_allclose([fisher["ss_effect"], fisher["ms_effect"]],
                               [2493.35277777777, 623.338194444444], rtol=1e-12)
    assert np.isnan(fisher[["ss_error", "ms_error", "etasq", "statistic", "p"]].astype(float)).all()
    assert (fisher["df_effect"], fisher["df_error"]) == (4, 115)
    welch = anova.compute_one_way_test("bp_before ~ agegrp", data, var_equal=False).iloc[0]
    assert welch["df_effect"] == 4
    assert np.isnan(welch.drop(["formula", "method", "df_effect"]).astype(float)).all()
    male = df_blood_pressure[df_blood_pressure["sex"] == "Male"]
    one = anova.compute_one_way_test("bp_before ~ sex", male, var_equal=True).iloc[0]
    assert (one["df_effect"], one["df_error"]) == (0, 59)
    np.testing.assert_allclose([one["ss_error"], one["ms_error"]],
                               [7685.733333333334, 130.266666666667], rtol=1e-12)
    missing = ["ms_effect", "partial.omegasq", "power", "statistic", "p"]
    assert np.isnan(one[missing].astype(float)).all()


@pytest.mark.parametrize("groups, var_equal, warned", [
    (["a"] * 4, True, ["NaNs produced"]), (["a"] * 4, False, []),
    (["a", "b", "c", "c"], True, []), (["a", "b", "c", None], True, ["NaNs produced"]),
    (["a", "b", "c", None], False, [])])
def test_compute_one_way_test_warnings_like_r(groups, var_equal, warned):
    """R warns "NaNs produced" only from qf() with df_effect 0 or df_error 0 (y = c(1, 2, 4, 7)):
    one group with var.equal = TRUE (ms_error 7, power NaN), three groups of one with TRUE; a NaN
    df_error (Welch) gives NA without a warning."""
    import warnings
    data = pd.DataFrame({"y": [1, 2, 4, 7], "g": groups})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        row = anova.compute_one_way_test("y ~ g", data, var_equal=var_equal).iloc[0]
    assert [str(w.message) for w in caught] == warned
    if groups == ["a"] * 4 and var_equal:
        values = row[["ss_effect", "ss_error", "ms_error", "df_error"]].tolist()
        assert values == [0, 21, 7, 3]
        assert np.isnan(row[["ms_effect", "power", "statistic", "p"]].astype(float)).all()


def test_compute_one_way_test_sums_as_r():
    """R: y = c(1, 2, 4, 7), g = c("a", "b", "c", NA) gives ss_effect 4.666666666666667 with
    var.equal = TRUE; R's mean() and sum() add in long double, numpy gave 4.666666666666666."""
    import warnings
    data = pd.DataFrame({"y": [1, 2, 4, 7], "g": ["a", "b", "c", None]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # qf's "NaNs produced", as in R
        row = anova.compute_one_way_test("y ~ g", data, var_equal=True).iloc[0]
    assert row["ss_effect"] == 4.666666666666667


def test_report_oneway_significant_is_missing_where_p_is_nan():
    # R: Games-Howell a:b has p NaN (ptukey warns "NaNs produced") and significant NA
    data = pd.DataFrame({"y": [1, 2, 3, 4, 3, 10, 12, 11], "g": list("aabbbccc")})
    with pytest.warns(RuntimeWarning, match="NaNs produced"):
        result = anova.report_oneway(data, dv=["y"], iv=["g"])
    significant = result["games_howell"]["significant"]
    assert pd.isna(significant.iloc[0]) and significant.iloc[1:].tolist() == ["TRUE", "TRUE"]


def test_compute_aov_es_call_spacing(df_blood_pressure):
    # R deparses the formula with spaces: "bp_before ~ sex * agegrp"
    import statsmodels.formula.api as smf
    model = smf.ols("bp_before~sex*C(agegrp, Sum)", data=df_blood_pressure).fit()
    assert anova.compute_aov_es(model)["call"].iloc[0] == "bp_before ~ sex * agegrp"


@pytest.mark.parametrize("formula, expected", [
    ("bp_before ~ sex*agegrp-1", "bp_before ~ sex * agegrp - 1"),
    ("bp_before ~ I(bp_after-1) + sex", "bp_before ~ I(bp_after - 1) + sex"),
    ("bp_before ~ sex / agegrp", "bp_before ~ sex/agegrp"),
    ("bp_before ~ I(bp_after**2) + sex : agegrp", "bp_before ~ I(bp_after^2) + sex:agegrp"),
    ("bp_before ~ - 1 + sex", "bp_before ~ -1 + sex"),
    ("bp_before ~ sex + agegrp + sex:agegrp + I(bp_after/10) + I(bp_after-100) + I(bp_after*2)",
     "bp_before ~ sex + agegrp + sex:agegrp + I(bp_after/10) + I(bp_after -     100) + "
     "I(bp_after * 2)"),
    # comparisons are spaced binary operators too, and deparse may break after one
    ("bp_before ~ I(bp_after>150) + sex", "bp_before ~ I(bp_after > 150) + sex"),
    ("bp_before ~ I((bp_after-100)*2) + I(-bp_after)",
     "bp_before ~ I((bp_after - 100) * 2) + I(-bp_after)"),
    ("bp_before ~ I(bp_after == 150) + I(bp_after>=140) + I(bp_after != 1) + sex",
     "bp_before ~ I(bp_after == 150) + I(bp_after >= 140) + I(bp_after !=     1) + sex"),
    # patsy's Q() for names Python can't read, which R writes plain or in backticks
    ("Q('bp_before') ~ C(Q(\"sex\"), Sum) + agegrp", "bp_before ~ sex + agegrp")])
@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning")
def test_compute_aov_es_call_is_r_deparse(df_blood_pressure, formula, expected):
    # R: compute_aov_es(aov(<formula>, blood_pressure))$call,
    # paste(deparse(formula), collapse = ""): spaces around binary + - *, none around / ^ :,
    # and deparse's line break after 60 characters
    import statsmodels.formula.api as smf
    model = smf.ols(formula, data=df_blood_pressure).fit()
    assert anova.compute_aov_es(model)["call"].iloc[0] == expected


def test_compute_aov_es_puts_main_effects_before_interactions(load_data):
    # R: compute_aov_es(aov(bp_before ~ sex:agegrp + agegrp + sex, blood_pressure)): terms by degree
    import statsmodels.formula.api as smf
    model = smf.ols("bp_before ~ sex:agegrp + agegrp + sex", data=load_data("blood_pressure")).fit()
    result = anova.compute_aov_es(model, ss="I")
    assert list(result["comparisons"]) == ["agegrp", "sex", "sex:agegrp", "Residuals"]
    np.testing.assert_allclose(result["Sum Sq"], [2485.55000000001, 952.03333333333,
                                                  95.116666666668, 11905.0000000000], rtol=1e-9)


def test_compute_aov_es_power_term_as_r_writes_it(load_data):
    # R: compute_aov_es(aov(uptake ~ conc * Treatment + I(conc^2), CO2))
    import statsmodels.formula.api as smf
    model = smf.ols("uptake ~ conc * Treatment + I(conc**2)", data=load_data("co2")).fit()
    result = anova.compute_aov_es(model, ss="I")
    assert result["call"].iloc[0] == "uptake ~ conc * Treatment + I(conc^2)"
    assert list(result["comparisons"]) == ["conc", "Treatment", "I(conc^2)", "conc:Treatment",
                                           "Residuals"]
    np.testing.assert_allclose(result["Sum Sq"][:4], [2284.99396414617, 988.114404761905,
                                                      1067.91466401718, 31.8706180177205],
                               rtol=1e-9)


def test_report_manova_puts_main_effects_before_interactions(load_data, capsys):
    # R, with options(contrasts = c("contr.sum", "contr.poly")):
    # report_manova(manova(cbind(bp_before, bp_after) ~ sex:agegrp + patient + sex, blood_pressure))
    from statsmodels.multivariate.manova import MANOVA
    formula = "bp_before + bp_after ~ C(sex, Sum):C(agegrp, Sum) + patient + C(sex, Sum)"
    model = MANOVA.from_formula(formula, data=load_data("blood_pressure"))
    result = anova.report_manova(model)
    pillai = result["multivariate"].query("type == 'Pillai'")
    assert list(pillai["Group"]) == ["(Intercept)", "patient", "sex", "sex:agegrp", "Residuals"]
    assert list(pillai["Df"]) == [1, 1, 1, 4, 113]
    np.testing.assert_allclose(pillai["Statistic"][:4], [0.997867841296732, 0.00372910048513269,
                                                         0.423872228867454, 0.0638183801149963],
                               rtol=1e-9)
    np.testing.assert_allclose(result["type_three"]["test stat"], [0.7930834997968, 0.0108464859421,
                                                                   0.0356687065705, 0.063818380115],
                               rtol=1e-9)


@pytest.mark.parametrize("formula, call", [
    # R: toString(deparse(manova(cbind(yield, foo) ~ N * P * K, data = npk)$call)) and the same with `my y`
    ('Q("yield") + foo ~ C(N, Sum) * C(P, Sum) * C(K, Sum)', "manova(cbind(yield, foo) ~ N * P * K, data = npk)"),
    ("foo + Q('my y') ~ C(N, Sum)", "manova(cbind(foo, `my y`) ~ N, data = npk)"),
])
def test_report_manova_writes_the_call_as_r(reference, capsys, formula, call):
    from statsmodels.multivariate.manova import MANOVA
    npk = reference("npk")
    npk["foo"] = npk["yield"].to_numpy()[::-1]
    npk["my y"] = npk["yield"] ** 2
    result = anova.report_manova(MANOVA.from_formula(formula, data=npk))
    assert result["call"].iloc[0, 0] == call


def test_report_manova_stops_on_residuals_of_low_rank(load_data):
    # R: summary.manova stops with "residuals have rank 2 < 3" when an outcome is the sum of others
    from statsmodels.multivariate.manova import MANOVA
    data = load_data("blood_pressure")
    data["bp_sum"] = data["bp_before"] + data["bp_after"]
    model = MANOVA.from_formula("bp_before + bp_after + bp_sum ~ C(sex, Sum)", data=data)
    with pytest.raises(ValueError, match="residuals have rank 2 < 3"):
        anova.report_manova(model)
