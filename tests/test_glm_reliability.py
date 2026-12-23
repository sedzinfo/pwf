import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import pwf  # noqa: E402
from conftest import REFERENCE_DIR, assert_matches_reference, assert_workbook_matches  # noqa: E402
from pwf import glm_reliability  # noqa: E402

FORMULA = "response ~ r(time) * r(person) + r(item) * r(person)"


@pytest.fixture(scope="module")
def model():
    from conftest import _load_reference
    return glm_reliability.random_anova(FORMULA, _load_reference("vc_design"))


def test_random_anova_matches_mixlm(model, reference):
    expected = reference("extract_components_anova").set_index("term")
    assert list(model.anova.index) == list(expected.index)
    np.testing.assert_allclose(model.anova.to_numpy(), expected.to_numpy(), rtol=1e-6)


def test_extract_components_matches_rwf(model, reference):
    result = glm_reliability.extract_components(model, title="components")
    assert_matches_reference(result["components"], reference("extract_components"))
    assert result["plot"].labels.title == "components"


def test_extract_components_rejects_other_models():
    with pytest.raises(TypeError):
        glm_reliability.extract_components(object())


ALPHA_KEY = {"E": [f"E{i}" for i in range(1, 6)], "N": [f"N{i}" for i in range(1, 6)], "single": ["E1"]}
ALPHA_PARTS = ["total", "item_statistics", "dropped"]


def _report_alpha(*args, **kwargs):
    import contextlib
    import io
    import warnings
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return glm_reliability.report_alpha(*args, **kwargs)


@pytest.mark.parametrize("case,data", [("complete", "lavaan_data"), ("missing", "lavaan_fiml_data")])
def test_report_alpha_matches_rwf(reference, case, data):
    # psych::alpha; a scale of one item is skipped; with missing values the frequency columns are "1".."5"
    result = _report_alpha(reference(data), key=ALPHA_KEY)
    for part in ALPHA_PARTS:
        expected = reference(f"report_alpha_{case}_{part}", keep_default_na=False, na_values=["NA"])
        assert_matches_reference(result[f"result_{part}"], expected, rtol=1e-10)


def test_report_alpha_reverse_cumulative_matches_rwf(reference):
    # psych::reverse.code renames a reversed item "E2-", which rwf's data.frame() makes "E2."
    result = _report_alpha(reference("lavaan_data"), key={k: ALPHA_KEY[k] for k in "EN"},
                           reverse={"E": [1, -1, 1, -1, 1], "N": [1, 1, 1, 1, -1]}, mini=1, maxi=5, cumulative=True)
    for part in ALPHA_PARTS:
        expected = reference(f"report_alpha_reverse_{part}", keep_default_na=False, na_values=["NA"])
        assert_matches_reference(result[f"result_{part}"], expected, rtol=1e-10)


def test_alpha_helpers_match_rwf(reference):
    items = reference("lavaan_fiml_data")[[f"E{i}" for i in range(1, 6)]]
    assert glm_reliability.compute_raw_alpha(items) == pytest.approx(reference("compute_raw_alpha")["alpha"][0],
                                                                     rel=1e-12)
    assert_matches_reference(glm_reliability.compute_alpha_diagnostics(items).reset_index(drop=True),
                             reference("compute_alpha_diagnostics"), rtol=1e-12)
    assert_matches_reference(glm_reliability.compute_mean_sd_alpha(items), reference("compute_mean_sd_alpha"),
                             rtol=1e-12)
    assert_matches_reference(glm_reliability.compute_mean_sd_alpha(items, divisor=5),
                             reference("compute_mean_sd_alpha_divisor"), rtol=1e-12)


def test_compute_alpha_diagnostics_two_items(reference):
    # one item left has no alpha (NA in rwf); r drop is then the correlation of the two items
    items = reference("lavaan_data")[["E1", "E2"]]
    result = glm_reliability.compute_alpha_diagnostics(df=items)
    assert result["alpha.if.item.removed"].isna().all()
    r = items["E1"].corr(items["E2"])
    np.testing.assert_allclose(result["item.total.correlation.r.drop"], [r, r], rtol=1e-12)


def test_key_to_cfa_model_matches_rwf(reference):
    model = glm_reliability.key_to_cfa_model({k: ALPHA_KEY[k] for k in "EN"})
    assert model == reference("key_to_cfa_model")["model"][0]


def test_compute_shrout_matches_rwf(reference):
    result = glm_reliability.compute_shrout(sperson=0.5, spersonitem=0.2, stime=0.1, spersontime=0.15, serror=0.3,
                                            m=4, k=3)
    assert_matches_reference(result, reference("compute_shrout"), rtol=1e-12)


# every pair of time, person and item crossed: the six effects compute_shrout needs
SHROUT_FORMULA = "response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item)"


def test_compute_shrout_on_a_model_with_all_six_effects_matches_rwf(reference):
    # rwf takes the components of mixlm::lm(); with them its rkf, r1r, rkr and rc equal psych::multilevel.reliability()
    model = glm_reliability.random_anova(SHROUT_FORMULA, reference("shrout_design"))
    components = glm_reliability.extract_components(model)["components"]
    assert_matches_reference(components, reference("compute_shrout_components"))
    v = components.set_index("component")["VC"]
    result = glm_reliability.compute_shrout(sperson=v["person"], spersonitem=v["person:item"], stime=v["time"],
                                            spersontime=v["time:person"], serror=v["Residuals"], m=3, k=4)
    assert_matches_reference(result, reference("compute_shrout_design"))


def _shrout_value(result, measure):
    return result.loc[result["measure"] == measure, "result"].item()


def test_compute_shrout_r1f_is_rkf_at_one_time_point():
    arguments = {"sperson": 2, "spersonitem": 0.4, "stime": 0.3, "spersontime": 0.6, "serror": 1.2, "m": 4}
    result = glm_reliability.compute_shrout(**arguments, k=5)
    one_time_point = glm_reliability.compute_shrout(**arguments, k=1)
    assert _shrout_value(one_time_point, "rkf") == pytest.approx(_shrout_value(result, "r1f"), rel=1e-15)


SHROUT_NOT_ONE_NUMBER = "^these arguments are not one finite number: {}$"


def test_compute_shrout_stops_when_an_argument_is_not_one_finite_number():
    v = pd.Series({"person": 2, "person:item": 0.4, "time": 0.3, "time:person": 0.6, "Residuals": 1.2})
    # a component name that is not in the table: an empty selection is rwf's numeric(0), a reindex the NA of R's
    # single brackets
    with pytest.raises(ValueError, match=SHROUT_NOT_ONE_NUMBER.format("spersonitem")):
        glm_reliability.compute_shrout(sperson=2, spersonitem=v[v.index == "item:person"], stime=0.3, spersontime=0.6,
                                       serror=1.2, m=4, k=5)
    with pytest.raises(ValueError, match=SHROUT_NOT_ONE_NUMBER.format("spersonitem")):
        glm_reliability.compute_shrout(sperson=v["person"], spersonitem=v.reindex(["item:person"]), stime=v["time"],
                                       spersontime=v["time:person"], serror=v["Residuals"], m=4, k=5)
    with pytest.raises(ValueError, match=SHROUT_NOT_ONE_NUMBER.format("sperson, serror")):
        glm_reliability.compute_shrout(sperson=[2, 3], spersonitem=0.4, stime=0.3, spersontime=0.6, serror="1.2",
                                       m=4, k=5)
    with pytest.raises(ValueError, match=SHROUT_NOT_ONE_NUMBER.format("sperson, stime, m, k")):
        glm_reliability.compute_shrout(sperson=np.inf, spersonitem=0.4, stime=np.nan, spersontime=0.6, serror=1.2,
                                       m=True, k=None)
    # as R refuses TRUE, a data frame and a number beyond the largest double
    with pytest.raises(ValueError, match=SHROUT_NOT_ONE_NUMBER.format("sperson, spersonitem, m")):
        glm_reliability.compute_shrout(sperson=np.bool_(True), spersonitem=pd.DataFrame({"x": [0.4]}), stime=0.3,
                                       spersontime=0.6, serror=1.2, m=2 ** 1100, k=5)
    # one number in a Series, as rwf takes a vector of length 1, and a Python int beyond 64 bits, as R's double
    result = glm_reliability.compute_shrout(sperson=pd.Series([2.0]), spersonitem=0.4, stime=0.3, spersontime=0.6,
                                            serror=1.2, m=4, k=2 ** 64)
    assert _shrout_value(result, "r1f") == pytest.approx(2.1 / (2.1 + 0.3), rel=1e-15)


@pytest.mark.parametrize("m,k", [(0, 5), (4, 0), (4, -1), (0.5, 5), (4, 0.5)])
def test_compute_shrout_stops_when_m_or_k_is_below_1(m, k):
    with pytest.raises(ValueError, match="^m and k must be at least 1$"):
        glm_reliability.compute_shrout(sperson=2, spersonitem=0.4, stime=0.3, spersontime=0.6, serror=1.2, m=m, k=k)


def test_compute_shrout_warns_about_negative_variance_components():
    with pytest.warns(RuntimeWarning, match="^negative variance components: spersontime; the coefficients that use "
                                            "them can be below 0 or above 1$"):
        result = glm_reliability.compute_shrout(sperson=2, spersonitem=0.4, stime=0.3, spersontime=-0.1, serror=1.2,
                                                m=4, k=5)
    # used as it is, as in psych and rwf
    assert _shrout_value(result, "rc") == pytest.approx(-0.1 / (-0.1 + 1.2 / 4), rel=1e-15)


def test_compute_shrout_gives_nan_and_inf_without_a_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # without person by time and error variance, rc is 0 / 0: R's NaN
        result = glm_reliability.compute_shrout(sperson=2, spersonitem=0.4, stime=0.3, spersontime=0, serror=0,
                                                m=4, k=5)
        # k * m overflows to R's Inf, so the error drops out of rkf
        huge = glm_reliability.compute_shrout(sperson=2, spersonitem=0.4, stime=0.3, spersontime=0.6, serror=1.2,
                                              m=1e200, k=1e200)
    assert np.isnan(_shrout_value(result, "rc"))
    assert (result.loc[result["measure"] != "rc", "result"] > 0).all()
    np.testing.assert_allclose(huge["result"], [1, 2 / 2.9, 1, 1, 1], rtol=1e-15)


def test_report_alpha_workbook_matches_rwf(reference, tmp_path):
    """rwf's workbook (report_alpha_workbook.xlsx): the same sheets, comments, conditional formats and cells. The
    call sheet names the R script's own variables, so only its presence is compared."""
    file = str(tmp_path / "alpha")
    _report_alpha(reference("lavaan_data"), key={k: ALPHA_KEY[k] for k in "EN"}, file=file)
    assert_workbook_matches(f"{file}.xlsx", REFERENCE_DIR / "report_alpha_workbook.xlsx", skip=("call",))


def test_report_alpha_comments_the_bootstrap_percentiles(reference, tmp_path):
    """The bootstrap workbook after set.seed(1) equals rwf's (report_alpha_workbook_boot.xlsx), draws included. Its
    comments call the 2.5th, 50th and 97.5th percentiles of the bootstrap alphas the bounds of a 95% interval and
    its median."""
    import openpyxl
    file = str(tmp_path / "boot")
    pwf.set_seed(1)
    _report_alpha(reference("lavaan_data"), key={"E": ALPHA_KEY["E"]}, n_iter=6, file=file)
    assert_workbook_matches(f"{file}.xlsx", REFERENCE_DIR / "report_alpha_workbook_boot.xlsx", skip=("call",))
    workbook = openpyxl.load_workbook(f"{file}.xlsx")
    total = {cell.value: cell.comment.text for cell in workbook["total statistics"][1] if cell.comment is not None}
    assert "lower bound" in total["boot_ci_2_5%"]
    assert "median" in total["boot_ci_50%"]
    assert "upper bound" in total["boot_ci_97_5%"]
    # psych calls the standard error "ase" in the total statistics and "alpha se" when an item is dropped
    dropped = {cell.value: cell.comment.text for cell in workbook["if dropped"][1] if cell.comment is not None}
    assert total["ase"] == "alpha standard error"
    assert dropped["alpha se"] == "standard error of alpha of the scale without this item"


def test_report_alpha_fills_low_and_rising_alphas_red(reference, tmp_path):
    # as rwf: red below .70 (George & Mallery, 2003), on the scale's alpha (raw_alpha in the total statistics,
    # scale_alpha on the item sheets); on "if dropped" raw_alpha is the alpha without the item, red when it is
    # higher than scale_alpha in its row
    import re
    import openpyxl
    from openpyxl.utils import get_column_letter
    file = str(tmp_path / "alpha")
    result = _report_alpha(reference("lavaan_data"), key={k: ALPHA_KEY[k] for k in "EN"}, file=file)
    workbook = openpyxl.load_workbook(f"{file}.xlsx")

    def letter_of(sheet, column):  # the first column of a sheet holds the row names
        return get_column_letter([cell.value for cell in workbook[sheet][1]].index(column) + 1)

    def rules_of(sheet, column):  # the formulas of the conditional formats on a column, by cell
        letter = letter_of(sheet, column)
        return {str(cf.sqref): cf.rules[0].formula[0] for cf in workbook[sheet].conditional_formatting
                if re.fullmatch(f"{letter}[0-9]+", str(cf.sqref))}

    for sheet, column, rows in [("total statistics", "raw_alpha", len(result["result_total"])),
                                ("item statistics", "scale_alpha", len(result["result_item_statistics"])),
                                ("if dropped", "scale_alpha", len(result["result_dropped"]))]:
        rules = rules_of(sheet, column)
        assert len(rules) == rows
        assert all(formula == f"{cell}<0.70" for cell, formula in rules.items())
    dropped = rules_of("if dropped", "raw_alpha")
    assert len(dropped) == len(result["result_dropped"])
    scale = letter_of("if dropped", "scale_alpha")
    assert all(formula == f"{cell}>{scale}{re.sub('^[A-Z]+', '', cell)}" for cell, formula in dropped.items())
    # the header comments say what the colors and the classes mean
    total = {cell.value: cell.comment.text for cell in workbook["total statistics"][1] if cell.comment is not None}
    assert "George & Mallery, 2003" in total["alpha_criterion"]
    assert "red when below .70" in total["raw_alpha"]
    comments = {cell.value: cell.comment.text for cell in workbook["if dropped"][1] if cell.comment is not None}
    assert "without this item" in comments["raw_alpha"]


def test_plot_mtmm_matches_rwf(reference):
    """R's collation for traits and methods (A, b, c; m1, m2, M3), rwf's lower-case names and cell labels."""
    data = reference("plot_mtmm_data")
    key = {"b": ["x1", "x2", "x3"], "A": ["x4", "x5", "x6"], "c": ["x7", "x8", "x9"]}
    p = glm_reliability.plot_mtmm(data, key=key, method="method", subject="id", title="T")
    levels = reference("plot_mtmm_levels")
    assert ",".join(p.data["trait_x"].cat.categories) == levels["trait_x"].iloc[0]
    assert ",".join(p.data["trait_y"].cat.categories) == levels["trait_y"].iloc[0]
    assert ",".join(p.data["method_x"].cat.categories) == levels["method_x"].iloc[0]
    expected = reference("plot_mtmm_plot_data", keep_default_na=False)
    result = p.data.astype({c: str for c in ("trait_x", "method_x", "trait_y", "method_y")})
    assert_matches_reference(result, expected, rtol=1e-12)
