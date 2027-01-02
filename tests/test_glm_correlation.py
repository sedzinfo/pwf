import matplotlib

matplotlib.use("Agg")

import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import scipy.stats  # noqa: E402

from conftest import _load_reference, assert_matches_reference  # noqa: E402
from pwf import glm_correlation  # noqa: E402
from pwf.datasets import load_dataset  # noqa: E402

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
# psych finds rho with R's optimize(), which pwf runs itself (_rcompat.r_optimize): rho agrees to ~2e-11
ATOL = 1e-9


@pytest.fixture(scope="module")
def datasets():
    complete = _load_reference("lavaan_data")[ITEMS]
    unequal = complete.copy()
    unequal["N5"] = unequal["N5"].clip(upper=3)
    return {"complete": complete, "missing": _load_reference("lavaan_fiml_data"), "small": complete.iloc[:40],
            "unequal": unequal}


def dichotomize(items):
    """1 above 3, 0 otherwise, keeping missing values missing (as R's (items > 3) * 1)."""
    return items.gt(3).astype(float).where(items.notna())


def run_quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def test_bivariate_normal_is_exact():
    rng = np.random.default_rng(1)
    for _ in range(50):
        h, k = rng.normal(size=2) * 2
        r = rng.uniform(-0.999, 0.999)
        # abseps goes to cdf(): scipy >= 1.15 no longer takes it in multivariate_normal()
        expected = scipy.stats.multivariate_normal.cdf([-h, -k], [0, 0], [[1, r], [r, 1]],
                                                       abseps=1e-13, releps=1e-13)
        assert glm_correlation._bvn_upper(h, k, r) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("case", ["complete", "missing", "small", "unequal"])
def test_tetrachoric_matches_psych(datasets, reference, case):
    result = run_quietly(glm_correlation.report_choric_serial, dichotomize(datasets[case]), type="tetrachoric")
    expected = reference(f"tetrachoric_{case}_rho")
    assert list(result["rho"].columns) == list(expected.columns)
    np.testing.assert_allclose(result["rho"].to_numpy(), expected.to_numpy(), atol=ATOL)
    tau = reference(f"tetrachoric_{case}_tau")
    assert result["tau"].index.tolist() == tau["item"].tolist()
    np.testing.assert_allclose(result["tau"].to_numpy(), tau["tau"].to_numpy(), atol=1e-12)
    assert result["n_obs"] == len(datasets[case])


def test_tetrachoric_deletes_constant_items(datasets):
    with pytest.warns(UserWarning, match="N5 had no variance"):
        result = glm_correlation.tetrachoric(dichotomize(datasets["unequal"]))
    assert "N5" not in result["rho"].columns


@pytest.mark.parametrize("case", ["complete", "missing", "small", "unequal"])
def test_polychoric_matches_psych(datasets, reference, case):
    result = run_quietly(glm_correlation.report_choric_serial, datasets[case], type="polychoric")
    expected = reference(f"polychoric_{case}_rho")
    assert list(result["rho"].columns) == list(expected.columns)
    np.testing.assert_allclose(result["rho"].to_numpy(), expected.to_numpy(), atol=ATOL)
    tau = reference(f"polychoric_{case}_tau")
    np.testing.assert_allclose(result["tau"].to_numpy(), tau.to_numpy(), atol=1e-12)


def test_polychoric_unequal_categories_sets_global_false(datasets):
    # R warns twice: global set to FALSE, then psych's count of the 0 cells it corrected
    with pytest.warns(UserWarning) as record:
        glm_correlation.polychoric(datasets["unequal"])
    assert [str(w.message) for w in record] == [
        "The items do not have an equal number of response alternatives, global set to FALSE.",
        "5 cells were adjusted for 0 values using the correction for continuity. Examine your "
        "data carefully."]


@pytest.mark.parametrize("type", ["polyserial", "biserial"])
def test_serial_matches_psych(reference, type):
    data = reference("polyserial_data")
    y = data[["N1", "N2", "N3"]]
    if type == "biserial":
        y = y.gt(3).astype(int)
    result = run_quietly(glm_correlation.report_choric_serial, data[["E", "A"]], y, type=type)
    expected = reference(type)
    assert result.columns.tolist() == expected.columns.tolist()
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_report_choric_serial_writes_files(datasets, tmp_path):
    file = str(tmp_path / "polychoric")
    result = run_quietly(glm_correlation.report_choric_serial, datasets["complete"][ITEMS[:4]], file=file,
                         type="polychoric")
    sheets = pd.read_excel(f"{file}.xlsx", sheet_name=None)
    assert list(sheets) == ["R", "R Squared", "Tau", "Observations", "Call"]
    assert sheets["Observations"]["Observations"].tolist() == [result["n_obs"]]
    assert (tmp_path / "polychoric_polychoric.pdf").exists()


@pytest.mark.parametrize("type", ["polyserial", "biserial"])
def test_report_choric_serial_serial_writes_files(reference, tmp_path, type):
    data = reference("polyserial_data")
    y = data[["N1", "N2", "N3"]]
    if type == "biserial":
        y = y.gt(3).astype(int)
    file = str(tmp_path / type)
    run_quietly(glm_correlation.report_choric_serial, data[["E", "A"]], y, file=file, type=type)
    assert list(pd.read_excel(f"{file}.xlsx", sheet_name=None)) == [type]
    assert (tmp_path / f"{type}_{type}.pdf").exists()


CORRELATION_CASES = {
    "complete": dict(columns=["age", "bmi", "children", "charges"], y=None, use="pairwise", method="pearson",
                     adjust="holm"),
    "missing": dict(columns=ITEMS[:5], y=None, use="pairwise", method="pearson", adjust="holm"),
    "spearman": dict(columns=ITEMS[:5], y=None, use="pairwise", method="spearman", adjust="BH"),
    "kendall": dict(columns=ITEMS[:5], y=None, use="complete", method="kendall", adjust="none"),
    "xy": dict(columns=ITEMS[:3], y=ITEMS[5:8], use="pairwise", method="pearson", adjust="hommel"),
}


@pytest.mark.parametrize("case", list(CORRELATION_CASES))
def test_report_correlation_matches_rwf(load_data, reference, case):
    k = CORRELATION_CASES[case]
    data = load_data("insurance") if case == "complete" else _load_reference("lavaan_fiml_data")
    y = data[k["y"]] if k["y"] else None
    result = glm_correlation.report_correlation(data[k["columns"]], y, use=k["use"], method=k["method"],
                                                adjust=k["adjust"], scatterplot=False)
    for part in ["r_lower", "r_squared_lower", "p_lower", "p_lower_adjusted", "t_lower", "n_lower", "se_lower"]:
        expected = reference(f"report_correlation_{case}_{part}")
        assert list(result[part].columns) == list(expected.columns), part
        np.testing.assert_allclose(result[part].to_numpy(float), expected.to_numpy(float), rtol=1e-9, atol=1e-12,
                                   err_msg=part)
    expected = reference(f"report_correlation_{case}_ci")
    ci = result["ci"]
    assert ci.index.tolist() == expected["pair"].tolist()
    assert list(ci.columns) == list(expected.columns[1:])
    np.testing.assert_allclose(ci.to_numpy(float), expected.iloc[:, 1:].to_numpy(float), rtol=1e-9, atol=1e-12)
    call = reference(f"report_correlation_{case}_call")
    assert result["call"].astype(str).values.tolist() == call.astype(str).values.tolist()


def test_report_correlation_writes_files(load_data, tmp_path):
    file = str(tmp_path / "correlation")
    glm_correlation.report_correlation(load_data("insurance")[["age", "bmi", "charges"]], file=file, scatterplot=False)
    sheets = list(pd.read_excel(f"{file}.xlsx", sheet_name=None))
    assert sheets == ["r", "r_squared", "p", "p_adjusted", "t", "N", "SE", "CI", "Call"]
    assert (tmp_path / "correlation_corrplot.pdf").exists()


def test_the_reports_show_their_plots(load_data, reference, shown):
    """Without file, rwf print()s the plots: the correlation plot first, then the scatterplots."""
    data = load_data("insurance")[["age", "bmi", "charges"]]
    glm_correlation.report_correlation(data, scatterplot=False)
    assert [plot.labels.title for plot in shown] == [""]
    glm_correlation.report_correlation(data)
    assert len(shown) == 5 and shown[2:] == ["figures"] * 3
    data = reference("polyserial_data")
    shown.clear()
    run_quietly(glm_correlation.report_choric_serial, data[["E", "A"]], data[["N1", "N2"]], type="polyserial")
    run_quietly(glm_correlation.report_choric_serial, data[["N1", "N2"]], type="polychoric")
    assert [plot.labels.title for plot in shown] == ["polyserial", "polychoric"]


def test_r_p_adjust_and_abbreviate():
    from pwf._rcompat import r_abbreviate, r_p_adjust
    words = ["children", "charges", "Extraversion", "Sepal.Length", "Petal Length", "petal width", "Agreeableness1",
             "Agreeableness2", "response_time_ms", "age2"]
    assert r_abbreviate(words, 5) == ["chldr", "chrgs", "Extrv", "Spl.L", "PtlLn", "ptlwd", "Agrb1", "Agrb2", "rsp__",
                                      "age2"]
    p = [0.01, 0.04, 0.03, 0.2, 0.04, np.nan, 0.5, 0.001]
    expected = {"holm": [0.06, 0.16, 0.15, 0.4, 0.16, np.nan, 0.5, 0.007],
                "hommel": [0.06, 0.12, 0.09, 0.4, 0.12, np.nan, 0.5, 0.007],
                "BY": [0.09075, 0.1452, 0.1452, 0.605, 0.1452, np.nan, 1, 0.01815]}
    for method, values in expected.items():
        np.testing.assert_allclose(r_p_adjust(p, method), values, rtol=1e-12)


POWER_CASES = {"two_sided": dict(n=30, r=0.3, sig_level=0.05, alternative="two.sided"),
               "less": dict(n=20, r=-0.25, sig_level=0.01, alternative="less"),
               "greater": dict(n=25, r=0.2, sig_level=0.05, alternative="greater")}


@pytest.mark.parametrize("case", list(POWER_CASES))
def test_compute_power_r_matches_rwf(reference, case):
    # pwr::pwr.r.test: the t test's critical r and a bias-corrected Fisher z; r is reported as |r| or -r
    result = glm_correlation.compute_power_r(**POWER_CASES[case])["power_table"]
    assert_matches_reference(result, reference(f"compute_power_r_{case}"), rtol=1e-12)


def test_compute_power_r_matrix_matches_rwf(reference):
    m = np.array([[1, 0.3, -0.5], [0.3, 1, 0.1], [-0.5, 0.1, 1]])
    result = glm_correlation.compute_power_r_matrix(m, n=15)["power_table"]
    assert_matches_reference(result, reference("compute_power_r_matrix"), rtol=1e-12)


def test_compute_power_r_matrix_one_by_one_like_rwf():
    """R: compute_power_r_matrix(matrix(1), n = 12): r is Inf (min), Inf (|max| of -Inf), NaN (mean)
    and NA (median), power NaN, NaN, NaN, NA; min and max warn, and atanh(Inf) warns "NaNs produced"
    once per n."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = glm_correlation.compute_power_r_matrix(np.array([[1.0]]), n=12)["power_table"]
    nans = ["NaNs produced"] * 3
    assert [str(w.message) for w in caught if w.category is RuntimeWarning] == [
        "no non-missing arguments to min; returning Inf", *nans,
        "no non-missing arguments to max; returning -Inf", *nans]
    assert table["n"].tolist() == [10, 11, 12] * 4
    np.testing.assert_array_equal(table["r"], [np.inf] * 6 + [np.nan] * 6)
    assert table["power"].isna().all()


def test_compute_power_r_of_one_does_not_warn_like_rwf():
    """R: compute_power_r(n = 11, r = 1): atanh(1) is Inf without a warning, power 1, 1."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = glm_correlation.compute_power_r(n=11, r=1)["power_table"]
    assert [str(w.message) for w in caught if w.category is RuntimeWarning] == []
    assert table["power"].tolist() == [1, 1] and table["r"].tolist() == [1, 1]


def test_compute_power_r_accepts_scipy_spelling():
    two_sided = glm_correlation.compute_power_r(n=12, r=0.4, alternative="two-sided")["power_table"]
    assert two_sided["alternative"].unique().tolist() == ["two.sided"]
    with pytest.raises(ValueError):
        glm_correlation.compute_power_r(n=12, r=0.4, alternative="both")


def test_plot_corrplot_labels_match_rwf(load_data):
    """ggplot2 writes the rounded correlations with as.character() (1, 0.3), at rwf's base_size / 4 mm."""
    data = load_data("insurance")[["age", "bmi", "children", "charges"]]
    p = glm_correlation.plot_corrplot(data.corr(), title="T")
    p.draw()
    # rwf: ggplot_build(plot_corrplot(cor(...)))$data[[2]]$label
    assert p.layers[1].data["label"].tolist() == ["1", "0.11", "1", "0.04", "0.01", "1", "0.3", "0.2", "0.07", "1"]
    assert p.layers[1].geom.aes_params["size"] == pytest.approx(10 / 4 * 72.27 / 25.4)


def test_plot_corrplot_keeps_every_cell_of_a_table_that_is_not_symmetric():
    """As rwf's isSymmetric() check: an x-by-y table keeps all its cells, a correlation matrix one triangle."""
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.normal(size=(50, 5)), columns=["a", "b", "c", "d", "e"])
    table = data.corr().loc[["a", "b", "c"], ["d", "e"]]
    assert len(glm_correlation.plot_corrplot(table).data) == 6
    assert len(glm_correlation.plot_corrplot(table.T).data) == 6
    # square, but its rows and columns are different variables
    square = data.corr().loc[["a", "b", "c"], ["c", "d", "e"]]
    assert len(glm_correlation.plot_corrplot(square).data) == 9
    assert len(glm_correlation.plot_corrplot(data.corr()).data) == 15


def test_plot_corrplot_fills_match_rwf(load_data, reference):
    """ggplot2's scale_fill_gradient2 colors, interpolated in Lab (plotnine's would be in RGB)."""
    data = load_data("insurance")[["age", "bmi", "children", "charges"]]
    p = glm_correlation.plot_corrplot(data.corr(), title="T")
    p.draw()
    tiles = p.layers[0].data
    expected = reference("plot_corrplot_fills")
    assert sorted(zip(tiles["x"].astype(int), tiles["y"].astype(int), tiles["fill"].str.upper())) == \
        sorted(zip(expected["x"], expected["y"], expected["fill"]))


@pytest.mark.parametrize("x, expected", [  # psych::tetrachoric(x) in R: rho, tau and objective
    (np.array([[40, 12], [10, 38]]),
     [0.7714815290344327, 0.0501535834647337, 0, 1.2188883563754094]),
    (pd.Series([40, 10, 12, 38]), [0.7714815290344327, 0.0501535834647337, 0, 1.2188883563754094]),
    ([30, 5, 20, 45], [0.763402356755125, 0, -0.385320466407568, 1.192194500914773]),
    ([20, 0, 7, 13], [0.919385541912136, 0.430727299295457, 0.015473631502459, 1.070838157542447]),
    ([.5, .4, .3], [0.607092103631048, -0.2533471031358, 0, 1.279854225974138]),
])
def test_tetrachoric_table_input_matches_psych(x, expected):
    # only the table with a 0 cell gives psych's message (R: message(), a warning in pwf as the
    # module's other psych messages); the other tables give nothing in R either
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = glm_correlation.report_choric_serial(x, type="tetrachoric")
    zero = np.asarray(x, dtype=float).min() == 0
    assert [str(w.message) for w in record] == (
        ["For i = 1 j = 1  A cell entry of 0 was replaced with correct =  0.5.  Check your data!"]
        if zero else [])
    found = [result["rho"], *result["tau"], result["objective"]]
    assert found == pytest.approx(expected, abs=1e-9)


def test_compute_power_r_matches_alternative_as_r():
    # pwr's match.arg: "l" is "less" (R: compute_power_r(n = 50, r = .3, alternative = "l"))
    table = glm_correlation.compute_power_r(n=50, r=.3, alternative="l")["power_table"]
    assert table["alternative"].iloc[0] == "less"
    assert table["r"].iloc[0] == pytest.approx(-0.3)
    with pytest.raises(ValueError, match="'arg' should be one of"):
        glm_correlation.compute_power_r(n=50, r=.3, alternative="bogus")


def test_compute_power_r_counts_down_below_10_as_r():
    # R: compute_power_r(n = 8, r = .3)$power_table (10:8 counts down)
    result = glm_correlation.compute_power_r(n=8, r=0.3)["power_table"]
    assert result["n"].tolist() == [10, 9, 8]
    np.testing.assert_allclose(result["power"], [0.1364675, 0.1246142, 0.1128852], atol=5e-8)


def test_compute_power_r_matrix_passes_positional_arguments_on():
    # R: compute_power_r_matrix(m, 12) sets n = 12
    m = np.array([[1, 0.3], [0.3, 1]])
    result = glm_correlation.compute_power_r_matrix(m, 12)["power_table"]
    assert_matches_reference(result, glm_correlation.compute_power_r_matrix(m, n=12)["power_table"])
    assert result["n"].max() == 12


def test_report_correlation_with_y_names_adjusted_p_rows_after_y():
    # rwf: symmetric_matrix() names the rows of p_lower_adjusted after the columns (y)
    data = load_dataset("ocean")
    result = run_quietly(glm_correlation.report_correlation, data[["E1", "E2", "E3"]],
                         data[["E2", "E3", "E4"]], scatterplot=False)
    assert list(result["p_lower_adjusted"].index) == ["E2", "E3", "E4"]
    assert list(result["p_lower"].index) == ["E1", "E2", "E3"]


def test_plot_corrplot_numbers_unnamed_rows_and_columns_from_1():
    # R: plot_corrplot(matrix(c(.1, .2, .3, .4, .5, .6), 2))$data
    data = glm_correlation.plot_corrplot(np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])).data
    assert data["var1"].astype(int).tolist() == [1, 2, 1, 2, 1, 2]
    assert data["var2"].astype(int).tolist() == [1, 1, 2, 2, 3, 3]


def test_polychoric_error_text_is_psych_s():
    data = pd.DataFrame({"a": range(1, 11), "b": range(10, 0, -1)})
    with pytest.raises(ValueError, match="^You have more than8 categories"):
        glm_correlation.polychoric(data)


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
@pytest.mark.parametrize("use", ["complete", "pairwise"])
@pytest.mark.parametrize("with_y", [False, True])
def test_corr_test_r_matches_cor_to_the_last_bit(reference, method, use, with_y):
    """
    corr_test's r is R's cor(x, y, use, method) to the last bit (tests/reference/r_cov_results.csv,
    from make_reference.R): NAs, ties and a constant column; spearman and kendall rank each
    pair's complete cases with use = "pairwise", as stats::cor does.
    """
    x = reference("r_cov_input")
    case = {"pearson": "cor"}.get(method, method) + ("_xy_" if with_y else "_") + use
    rows = reference("r_cov_results", keep_default_na=False)
    rows = rows[rows["case"] == case]
    expected = np.array([np.nan if value == "NA" else float.fromhex(value)
                         for value in rows["value"]])
    expected = expected.reshape((int(rows["nrow"].iloc[0]), -1), order="F")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the constant column
        if with_y:
            result = glm_correlation.corr_test(x.iloc[:, :2], x.iloc[:, 2:], use=use, method=method)
        else:
            result = glm_correlation.corr_test(x, use=use, method=method)
    np.testing.assert_array_equal(result["r"].to_numpy(), expected)


def test_tetrachoric_square_input_as_psych(tmp_path):
    # psych::tetrachoric reads any square x as a table: R gives NA with a warning for a 2 x 2
    # data frame (length(tab) < 4) and stops for a 3 x 3 matrix
    table = pd.DataFrame({"a": [40, 10], "b": [12, 38]})
    with pytest.warns(UserWarning, match="No variance for either i or j"):
        result = glm_correlation.tetrachoric(table)
    assert np.isnan(result["rho"]) and np.isnan(result["tau"]).all()
    with pytest.raises(ValueError, match="^non-conformable arrays$"):
        glm_correlation.tetrachoric(np.array([[0, 1, 1], [1, 1, 0], [1, 0, 0]]))
    # R: psych::tetrachoric(c(3, 9, 25, 1)) and c(0, 9, 25, 1), correct = 0
    found = glm_correlation.tetrachoric([3, 9, 25, 1])
    assert [found["rho"], *found["tau"], found["objective"]] == pytest.approx(
        [-0.938061544331763, 0.633640000779701, -0.479505653330950, 0.912776852619845], abs=1e-12)
    found = glm_correlation.tetrachoric([0, 9, 25, 1], correct=0)
    assert [found["rho"], *found["tau"], found["objective"]] == pytest.approx(
        [-0.999956900735904, 0.565948821932863, -0.652178986342786, 0.691150438125671], abs=1e-12)
    # rwf's sheets for a table: data.frame(result$rho) of one number, and no n.obs
    file = str(tmp_path / "tetrachoric")
    run_quietly(glm_correlation.report_choric_serial, np.array([[40, 12], [10, 38]]), file=file,
                type="tetrachoric")
    sheets = pd.read_excel(f"{file}.xlsx", sheet_name=None, header=None)
    assert sheets["R"].iloc[0, 1] == "result.rho"
    assert sheets["R Squared"].iloc[0, 1] == "result.rho...result.rho"
    assert sheets["R Squared"].iloc[1, 1] == pytest.approx(0.595183749641306, abs=1e-12)
    assert sheets["Observations"].empty


def _choric_cases():
    """make_reference.R's choric_options cases: function, x and psych's options in pwf's names."""
    complete = _load_reference("lavaan_data")[ITEMS]
    missing = _load_reference("lavaan_fiml_data")
    weight = np.resize([0, 1, 2, 0.5], len(missing))
    e2_na = complete.iloc[:120].copy()
    e2_na.loc[e2_na.index[[2, 49]], "E2"] = np.nan
    unequal = complete.iloc[:200].copy()
    unequal["N5"] = unequal["N5"].clip(upper=3)
    return {
        "tet_weight": ("tetrachoric", dichotomize(missing), dict(weight=weight)),
        "tet_weight_local": ("tetrachoric", dichotomize(missing),
                             dict(weight=weight, global_=False)),
        "tet_local": ("tetrachoric", dichotomize(complete.iloc[:100]), dict(global_=False)),
        "tet_xy": ("tetrachoric", dichotomize(complete.iloc[:, :5]),
                   dict(y=dichotomize(complete.iloc[:, 5:8]))),
        "tet_na_rm": ("tetrachoric", dichotomize(e2_na), dict(na_rm=False)),
        "tet_keep": ("tetrachoric", dichotomize(e2_na), dict(na_rm=False, delete=False)),
        "tet_constant": ("tetrachoric", dichotomize(complete.iloc[:60, :3]).assign(K=1.0),
                         dict(delete=False)),
        "pol_weight": ("polychoric", missing, dict(weight=weight)),
        "pol_weight_local": ("polychoric", missing.iloc[:150],
                             dict(weight=weight[:150], global_=False)),
        "pol_unequal_weight": ("polychoric", unequal, dict(weight=weight[:200])),
        "pol_xy": ("polychoric", missing.iloc[:80, :3], dict(y=missing.iloc[:80, 5:7])),
        "pol_xy_shifted": ("polychoric", complete.iloc[:80, :3],
                           dict(y=complete.iloc[:80, 5:7] + 1)),
        "pol_na_rm": ("polychoric", e2_na, dict(na_rm=False)),
        "pol_keep": ("polychoric", e2_na, dict(na_rm=False, delete=False, polycor=True)),
        "pol_table": ("polychoric", np.array([[40, 12], [0, 38]]), dict()),
        "tet_table_weight": ("tetrachoric", [10, 0, 5, 7], dict(weight=[1, 2])),
    }


@pytest.mark.parametrize("case", ["tet_weight", "tet_weight_local", "tet_local", "tet_xy",
                                  "tet_na_rm", "tet_keep", "tet_constant", "pol_weight",
                                  "pol_weight_local", "pol_unequal_weight", "pol_xy",
                                  "pol_xy_shifted", "pol_na_rm", "pol_keep", "pol_table",
                                  "tet_table_weight"])
def test_choric_options_match_psych(reference, case, capsys):
    # psych's options (R: make_reference.R's choric_options, through rwf::report_choric_serial; the
    # x/y form calls psych itself, as rwf's y does not reach it): values, and psych's warnings and
    # messages in order
    function, x, options = _choric_cases()[case]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if "y" in options:
            result = getattr(glm_correlation, function)(x, **options)
        else:
            result = glm_correlation.report_choric_serial(x, type=function, **options)
    rows = reference("choric_options", keep_default_na=False, na_values=["NA"])
    rows = rows[rows["case"] == case]
    expected = [text.split(": ", 1)[1] for text in rows.loc[rows["part"] == "condition", "column"]]
    # R's optimize() also warns "Inf replaced by maximum positive value"; r_optimize does not
    expected = [text for text in expected if text != "Inf replaced by maximum positive value"]
    assert [str(w.message) for w in caught] == expected
    if case == "pol_table":
        assert capsys.readouterr().out == ('[1] "You seem to have a table, I will return just one '
                                           'correlation."\n')
    names = {"n.obs": "n_obs", "tau.row": "tau_row", "tau.col": "tau_col"}
    for part, cells in rows[rows["part"] != "condition"].groupby("part"):
        if case == "pol_xy_shifted" and part == "rho":
            continue  # psych's rounding residues decide this rho (see _poly_f)
        found = result[names.get(part, part)]
        if isinstance(found, pd.DataFrame):
            found = [found.loc[r, c]
                     for r, c in zip(cells["row"].astype(str), cells["column"].astype(str))]
        elif isinstance(found, pd.Series):
            found = found.loc[cells["row"].astype(str)]
        np.testing.assert_allclose(np.ravel(np.asarray(found, dtype=float)),
                                   cells["value"].astype(float), atol=ATOL, rtol=0)


def test_tetrachoric_pair_with_one_value_as_psych(reference):
    # psych's tableVeryFast always gives a 2 x 2 table: the complete cases of a and b show a = 0
    # only, psych replaces the empty cells and finds rho (R: make_reference.R's choric_options_toy)
    toy = pd.DataFrame({"a": [0, 0, 0, 0, 1, 1, np.nan, np.nan, 1, 0],
                        "b": [1, 0, 1, 0, np.nan, np.nan, 1, 0, np.nan, 1],
                        "c": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0]})
    with pytest.warns(UserWarning) as caught:
        result = glm_correlation.tetrachoric(toy)
    assert [str(w.message) for w in caught] == [
        "For i = 2 j = 1  A cell entry of 0 was replaced with correct =  0.5.  Check your data!"]
    np.testing.assert_allclose(result["rho"].to_numpy(), reference("choric_options_toy").to_numpy(),
                               atol=ATOL)
    # R: weight = rep(1, 10) gives the same rho (wtd.table keeps the values of the whole column);
    # a constant d kept (delete = FALSE) gets NA with psych's warnings
    with pytest.warns(UserWarning) as caught:
        result = glm_correlation.tetrachoric(toy.assign(d=1.0), weight=np.ones(10), delete=False)
    assert [str(w.message) for w in caught][1:] == [
        "For i = 4 j = 1  No variance for either i or j   rho set to NA",
        "For i = 4 j = 2  No variance for either i or j   rho set to NA",
        "For i = 4 j = 3  No variance for either i or j   rho set to NA",
        "some correlations are missing, smoothing turned off"]
    np.testing.assert_allclose(result["rho"].iloc[:3, :3].to_numpy(),
                               reference("choric_options_toy").to_numpy(), atol=ATOL)
    assert result["rho"]["d"].iloc[:3].isna().all()


def test_tetrachoric_options_stop_as_psych():
    items = dichotomize(_load_reference("lavaan_data")[ITEMS]).iloc[:12]
    # R: psych::tetrachoric(items[, 1:3], y = items[, 9:10]) on 12 rows: an empty cell, and psych's
    # message without its i; a vector y; weights of the wrong length (also for a table)
    with pytest.raises(ValueError, match='^argument "i" is missing, with no default$'):
        glm_correlation.tetrachoric(items.iloc[:, :3], y=items.iloc[:, 8:10])
    with pytest.raises(ValueError, match="^dim\\(X\\) must have a positive length$"):
        glm_correlation.tetrachoric(items.iloc[:, :3], y=items.iloc[:, 8])
    wrong = "^The number of weights must match the number of observations$"
    with pytest.raises(ValueError, match=wrong):
        glm_correlation.tetrachoric(items, weight=[1, 2, 3])
    with pytest.raises(ValueError, match=wrong):
        glm_correlation.tetrachoric([10, 0, 5, 7], weight=[1, 2, 3])
    with pytest.raises(ValueError, match="^length of the weight vector must match the number"):
        glm_correlation.polychoric(items, weight=[1, 2, 3])
    # R: a missing weight makes the weighted thresholds missing, and mnormt::sadmvn stops
    # (lavaan_data rows 1-60, E1 to E3, weights 0, 1, 2, 0.5 with the 7th missing); with
    # global = FALSE the thresholds are not used and psych finds rho
    first = dichotomize(_load_reference("lavaan_data")[["E1", "E2", "E3"]].iloc[:60])
    weight = np.resize([0, 1, 2, 0.5], 60)
    weight[6] = np.nan
    with pytest.raises(ValueError, match="^missing value where TRUE/FALSE needed$"):
        glm_correlation.tetrachoric(first, weight=weight)
    rho = glm_correlation.tetrachoric(first, weight=weight, global_=False)["rho"].to_numpy()
    np.testing.assert_allclose(rho[np.tril_indices(3, -1)],
                               [-0.420750502829455, 0.476762238837056, -0.399604345799447],
                               atol=ATOL, rtol=0)


def test_choric_fewer_than_two_items_stop_as_psych():
    # R: psych::tetrachoric and psych::polychoric when deleting the items without variance leaves
    # one item (a vector) or none (on lavaan_data rows 1-50, E1 to E3)
    items = _load_reference("lavaan_data")[["E1", "E2", "E3"]].iloc[:50]
    one = items.gt(3).astype(int).assign(E2=1, E3=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="^dim\\(X\\) must have a positive length$"):
            glm_correlation.tetrachoric(one)
        with pytest.raises(ValueError, match="^subscript out of bounds$"):
            glm_correlation.tetrachoric(one * 0 + 1)
        with pytest.raises(ValueError, match="^dim\\(X\\) must have a positive length$"):
            glm_correlation.polychoric(items.assign(E2=3, E3=3))
        with pytest.raises(ValueError, match="^'x' must be an array of at least two dimensions$"):
            glm_correlation.polychoric(items * 0 + 3)
    # one item given: psych's pair loop runs over 2:1
    with pytest.raises(ValueError, match="^subscript out of bounds$"):
        glm_correlation.tetrachoric(items[["E1"]].gt(3).astype(int))
    with pytest.raises(ValueError, match="^subscript out of bounds$"):
        glm_correlation.polychoric(items[["E1"]])


def test_report_choric_serial_call_as_rwf(tmp_path):
    # R: toString(report_choric_serial(..., weight = wts, global = FALSE)$Call) and others:
    # match.call orders the arguments as psych's formals; a vector given through ... shows as ..N
    items = dichotomize(_load_reference("lavaan_data")[ITEMS[:4]].iloc[:60])
    wts = np.resize([0, 1, 2, 0.5], 60)
    file = str(tmp_path / "tw")
    report = glm_correlation.report_choric_serial
    result = run_quietly(report, items, type="tetrachoric", weight=wts, global_=False, file=file)
    assert result["call"] == "psych::tetrachoric, x, FALSE, ..1"
    sheets = pd.read_excel(f"{file}.xlsx", sheet_name=None, header=None)
    assert sheets["Call"].iloc[1, 1] == "psych::tetrachoric, x, FALSE, ..1"
    assert sheets["R"].iloc[2, 1] == pytest.approx(-0.468905777017573, abs=1e-9)
    assert sheets["Tau"].iloc[4, 1] == pytest.approx(-0.155800246663884, abs=1e-12)
    result = run_quietly(report, items, type="tetrachoric", delete=True, correct=0.1, weight=wts)
    assert result["call"] == "psych::tetrachoric, x, 0.1, ..3, TRUE"
    # R: correct = -1 (a call of - in R), smooth = FALSE: "psych::tetrachoric, x, ..1, FALSE"
    result = run_quietly(report, items, type="tetrachoric", correct=-1, smooth=False)
    assert result["call"] == "psych::tetrachoric, x, ..1, FALSE"
    ordinal = _load_reference("lavaan_data")[ITEMS[:4]].iloc[:60]
    result = run_quietly(report, ordinal, type="polychoric", na_rm=True, max_cat=6)
    assert result["call"] == "psych::polychoric, x, TRUE, 6"
    # psych's polytab() result has no tau, n.obs or Call: empty sheets and toString(NULL)
    file = str(tmp_path / "pt")
    result = report(np.array([[40, 12], [0, 38]]), type="polychoric", file=file)
    assert "call" not in result
    sheets = pd.read_excel(f"{file}.xlsx", sheet_name=None, header=None)
    assert sheets["R"].iloc[0, 1] == "result.rho"
    assert sheets["R"].iloc[1, 1] == pytest.approx(0.965931965496113, abs=1e-12)
    assert sheets["Tau"].empty and sheets["Observations"].empty
    assert sheets["Call"].iloc[0, 1] == "call" and pd.isna(sheets["Call"].iloc[1, 1])


def test_compute_power_r_sizes_follow_r_colon_operator():
    # R: compute_power_r(n = 12.5, r = .3) has n 10:12.5 = 10, 11, 12; n = 8.5 gives 10, 9;
    # n = 3 stops in pwr::pwr.r.test, n = 3.5 does not (10:3.5 ends at 4)
    result = glm_correlation.compute_power_r(n=12.5, r=0.3)["power_table"]
    assert result["n"].tolist() == [10, 11, 12]
    np.testing.assert_allclose(result["power"], [0.136467506265213, 0.148387619602041,
                                                 0.160345625285246], rtol=1e-12)
    assert glm_correlation.compute_power_r(n=8.5, r=0.3)["power_table"]["n"].tolist() == [10, 9]
    result = glm_correlation.compute_power_r(n=3.5, r=0.3)["power_table"]
    assert result["n"].iloc[-1] == 4
    assert result["power"].iloc[-1] == pytest.approx(0.0846902053187086, rel=1e-12)
    with pytest.raises(ValueError, match="^number of observations must be at least 4$"):
        glm_correlation.compute_power_r(n=3, r=0.3)


# small_d and small_p of make_reference.R's section of small differences
SMALL_D = pd.DataFrame({
    "a": [0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1],
    "b": [0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0],
    "c": [1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1]})
SMALL_P = pd.DataFrame({
    "p1": [1, 2, 3, 4, 2, 3, 1, 4, 3, 2, 1, 2, 3, 4, 4, 3, 2, 1, 2, 3],
    "p2": [2, 2, 3, 4, 1, 3, 1, 3, 4, 2, 1, 1, 3, 4, 3, 3, 2, 2, 2, 4],
    "p3": [1, 3, 2, 4, 2, 4, 1, 4, 3, 1, 2, 2, 4, 3, 4, 2, 1, 1, 3, 3]})
SMALL_STDOUT = {
    "tetrachoric_items": lambda: glm_correlation.tetrachoric(SMALL_D),
    "tetrachoric_weight": lambda: glm_correlation.tetrachoric(SMALL_D, weight=np.tile([1, 2], 10)),
    "tetrachoric_y": lambda: glm_correlation.tetrachoric(SMALL_D[["a", "b"]], y=SMALL_D[["c"]]),
    "tetrachoric_table": lambda: glm_correlation.tetrachoric(np.array([[10, 30], [20, 40]])),
    "tetrachoric_cells": lambda: glm_correlation.tetrachoric([10, 20, 30, 40]),
    "tetrachoric_not_dichotomous": lambda: glm_correlation.tetrachoric(SMALL_P),
    "polychoric_items": lambda: glm_correlation.polychoric(SMALL_P),
    "polychoric_dichotomous": lambda: glm_correlation.polychoric(SMALL_D),
    "polychoric_y": lambda: glm_correlation.polychoric(SMALL_P[["p1", "p2"]], y=SMALL_P[["p3"]]),
    "polychoric_table": lambda: glm_correlation.polychoric(np.array([[10, 30], [20, 40]])),
}


@pytest.mark.parametrize("case", list(SMALL_STDOUT))
def test_choric_stdout_as_psych(reference, case, capsys):
    """small_choric_stdout of make_reference.R: psych's tetrachoric prints a blank line after the
    correlations of items (psych:::tetra.mat's cat("\\n")), not for a table or an error; polychoric
    prints none (only its message for a table)."""
    expected = reference("small_choric_stdout", keep_default_na=False).set_index("case").loc[case]
    error = ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            SMALL_STDOUT[case]()
        except ValueError as failure:
            error = str(failure)
    out = capsys.readouterr().out
    lines = out.split("\n")[:-1] if out else []
    assert len(lines) == int(expected["lines"])
    assert "\n".join(lines) == expected["text"]
    assert error == expected["error"]
