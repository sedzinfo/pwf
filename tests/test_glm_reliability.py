import warnings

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


# The examples of random_anova and extract_components: compute_shrout's data (set.seed(1) in R)
# with all six effects; mixlm::Anova(type = "III") and rwf::extract_components() of the same model
# in R 4.6.2
EXAMPLE_TERMS = ["time", "person", "item", "time:person", "person:item", "time:item", "Residuals"]
EXAMPLE_ANOVA = {
    "Mean Sq": [3.0413000381595223, 1.8970686413137112, 0.19455805015291805, 0.53136623981364906,
                0.39089349969844384, 0.038040883349084398, 0.20126914671642931],
    "Df": [2, 9, 1, 18, 9, 2, 18],
    "F value": [8.2613048170625785, 2.6311974944884766, 0.85457952776754942, 2.640077967649447,
                1.9421431753232337, 0.18900504110886249, np.nan],
    "Pr(>F)": [0.013460982779382791, 0.047562637800428686, 0.43287193869472929,
               0.023095205674102393, 0.11028183913846867, 0.82940409816300475, np.nan],
}
EXAMPLE_VC = [0.13365810308566090, 0.19601300808634128, -0.00110357287260603, 0.16504854654860987,
              0.06320811766067151, -0.01632282633673449, 0.20126914671642931]
EXAMPLE_VC_PERCENT = [17.210158312103601, 25.239134945941661, 0.142098858266157, 21.252071888703259,
                      8.138838472464689, 2.101768758278242, 25.915928764242402]


def _run_docstring_example(function):
    """Runs the function's docstring example in its module's namespace; returns the namespace."""
    import doctest
    namespace = {**vars(glm_reliability), "pwf": pwf, "pd": pd, "np": np}
    for example in doctest.DocTestParser().get_examples(function.__doc__):
        exec(compile(example.source, function.__name__, "exec"), namespace)
    return namespace


@pytest.mark.parametrize("name", ["random_anova", "extract_components"])
def test_random_anova_and_extract_components_examples_match_rwf(name):
    namespace = _run_docstring_example(getattr(glm_reliability, name))
    model = namespace["model"]
    assert list(model.anova.index) == EXAMPLE_TERMS
    for column, expected in EXAMPLE_ANOVA.items():
        np.testing.assert_allclose(model.anova[column].to_numpy(), expected, rtol=1e-10,
                                   err_msg=column)
    components = glm_reliability.extract_components(model=model)["components"]
    assert components["component"].tolist() == EXAMPLE_TERMS
    np.testing.assert_allclose(components["VC"].to_numpy(), EXAMPLE_VC, rtol=1e-10)
    np.testing.assert_allclose(components["vc_percent"].to_numpy(), EXAMPLE_VC_PERCENT, rtol=1e-10)


def test_extract_components_rejects_other_models():
    with pytest.raises(TypeError):
        glm_reliability.extract_components(object())


def test_alpha_diagnostics_and_mean_sd_alpha_examples_match_rwf():
    """rwf's examples (set.seed(12345), R 4.6.2, reference BLAS)."""
    namespace = _run_docstring_example(glm_reliability.compute_alpha_diagnostics)
    result = glm_reliability.compute_alpha_diagnostics(df=namespace["df"])
    np.testing.assert_allclose(result["alpha.if.item.removed"], [
        0.817277456305, 0.807469121061, 0.805018780154, 0.813332715512, 0.812938903055,
        0.810691090676], rtol=1e-11)
    np.testing.assert_allclose(result["item.total.correlation.r.drop"], [
        0.581327096040, 0.630566239393, 0.642339088013, 0.601423635136, 0.603434542976,
        0.614835098626], rtol=1e-11)
    namespace = _run_docstring_example(glm_reliability.compute_mean_sd_alpha)
    np.testing.assert_allclose(glm_reliability.compute_mean_sd_alpha(namespace["df"]).iloc[0],
                               [5.00683333333, 0.768341857718], rtol=1e-11)
    np.testing.assert_allclose(glm_reliability.compute_mean_sd_alpha(namespace["df"], divisor=100)
                               .iloc[0], [0.30041, 0.0461005114631], rtol=1e-11)


def test_plot_mtmm_example_data_match_rwf():
    """rwf's example (set.seed(12345), lavaan::simulateData, sample(); R 4.6.2): the rows drawn
    and the means of x1-x9."""
    namespace = _run_docstring_example(glm_reliability.plot_mtmm)
    assert namespace["rows"][:3].tolist() == [203, 705, 611]
    model_data = namespace["model_data"]
    assert model_data.shape == (3000, 11)
    np.testing.assert_allclose(model_data.iloc[:, :9].mean(), [
        0.0211121645455, -0.0880646495580, -0.0602645107751, -0.0234223271047, -0.0522747707588,
        -0.0871733854419, 0.0229077359218, 0.0317032441377, 0.0566166052916], rtol=1e-9)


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


def test_report_alpha_closes_its_workbook_once(reference, tmp_path):
    """report_alpha saved its workbook and then closed it, so xlsxwriter warned "Calling close() on
    already closed file."; now it closes it once, with no warning about the file, and the workbook
    keeps rwf's sheets."""
    import contextlib
    import io
    import openpyxl
    file = str(tmp_path / "alpha")
    pwf.set_seed(1)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        glm_reliability.report_alpha(reference("lavaan_data"), key={"E": ALPHA_KEY["E"]}, n_iter=2,
                                     file=file)
    assert [str(w.message) for w in caught if "close" in str(w.message)] == []
    assert openpyxl.load_workbook(f"{file}.xlsx").sheetnames == [
        "total statistics", "bootstrap", "item statistics", "if dropped", "call"]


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


def test_plot_mtmm_text_has_the_theme_size(reference):
    """R (ggplot2 4.0.5): ggplot_build(plot_mtmm(...)) gives the geom_text size 3.514598 mm."""
    data = reference("plot_mtmm_data")
    key = {"b": ["x1", "x2", "x3"], "A": ["x4", "x5", "x6"], "c": ["x7", "x8", "x9"]}
    p = glm_reliability.plot_mtmm(data, key=key, method="method", subject="id", title="T")
    text = [layer for layer in p.layers if type(layer.geom).__name__ == "geom_text"][0]
    assert text.geom.aes_params["size"] == pytest.approx(3.514598 * 72.27 / 25.4, abs=1e-5)


# The designs of make_reference.R's "MIXLM ANOVA WITH FIXED FACTORS ..." section: mixlm_design.csv
# and mixlm_replicates.csv, the rows R drops (1-based there) and the empty person 3 x item 2 cell;
# the formula and mixlm::lm's unrestricted
MIXLM_SIX = "response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item)"
MIXLM_MIXED = "response ~ time * r(person) + item * r(person) + time * item"
MIXLM_CASES = {
    "all_random": (MIXLM_SIX, "all", True),
    "fixed": (MIXLM_MIXED, "all", True),
    "fixed_restricted": (MIXLM_MIXED, "all", False),
    "fixed_written_first": ("response ~ r(person) * time + r(person) * item", "all", True),
    "unbalanced_random": (MIXLM_SIX, "unbalanced", True),
    "unbalanced_fixed": (MIXLM_MIXED, "unbalanced", True),
    "unbalanced_fixed_restricted": (MIXLM_MIXED, "unbalanced", False),
    "empty_random": (MIXLM_SIX, "empty", True),
    "empty_fixed": ("response ~ time * r(person) + item * r(person)", "empty", True),
    "empty_ordered": (MIXLM_SIX, "empty_ordered", True),
    "nested_own_labels": ("response ~ group + r(person):group", "all", True),
    "nested_repeated_labels": ("response ~ group / r(member) + time", "all", True),
    "nested_repeated_restricted": ("response ~ group / r(member) + time", "unbalanced", False),
    "nested_random": ("response ~ r(group) / r(member)", "unbalanced", True),
    "interaction_without_r": ("response ~ r(person) + time + person:time", "all", True),
    "interactions_without_r": ("response ~ r(person) + r(item) + time + person:time + item:time"
                               " + person:item", "all", True),
    "old_refused_fixed": ("response ~ r(person) + item", "all", True),
    "old_refused_unbalanced": ("response ~ r(time) * r(person)", "first_three", True),
    "three_random": ("response ~ r(person) * r(time) * r(item)", "replicates", True),
    "three_fixed": ("response ~ r(person) * time * item", "replicates", True),
    "three_fixed_restricted": ("response ~ r(person) * time * item", "replicates", False),
    "three_one_fixed": ("response ~ r(person) * time * r(item)", "replicates", True),
    "three_one_fixed_restricted": ("response ~ r(person) * time * r(item)", "replicates", False),
    "three_unbalanced_fixed": ("response ~ r(person) * time * item", "replicates_unbalanced", True),
    "three_unbalanced_one_fixed": ("response ~ r(person) * time * r(item)", "replicates_unbalanced",
                                   False),
}


def _mixlm_data(reference, rows):
    if rows.startswith("replicates"):  # two observations in each person x item x time cell
        replicates = reference("mixlm_replicates")
        if rows == "replicates_unbalanced":
            return replicates.drop(index=[0, 3, 12, 29, 49, 50])
        return replicates
    design = reference("mixlm_design")
    if rows == "unbalanced":
        return design.drop(index=[1, 6, 14, 39, 40, 76, 99, 130])
    if rows.startswith("empty"):
        empty = design[~((design["person"] == 3) & (design["item"] == 2))]
        if rows == "empty_ordered":  # R's ordered(time)
            empty = empty.assign(time=pd.Categorical(empty["time"], ordered=True))
        return empty
    if rows == "first_three":
        return design.drop(index=[0, 6, 19])
    return design


@pytest.mark.parametrize("case", list(MIXLM_CASES))
def test_random_anova_matches_mixlm_designs(case, reference, capsys):
    """R (mixlm 1.4.3, car 3.1.5, rwf e95f6335): mixlm::Anova(mixlm::lm(...), type = "III") and
    rwf::extract_components() of fixed, unbalanced, empty-cell and nested designs."""
    formula, rows, unrestricted = MIXLM_CASES[case]
    expected = reference("mixlm_anova")
    expected = expected[expected["case"] == case].reset_index(drop=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = glm_reliability.random_anova(formula, _mixlm_data(reference, rows),
                                             unrestricted=unrestricted)
    warned = expected["warning"].fillna("")[0]
    assert [str(w.message) for w in caught] == (warned.split("|") if warned else [])
    message = capsys.readouterr().err.strip()
    assert message == expected["message"].fillna("")[0]
    anova = model.anova
    assert list(anova.index) == expected["term"].tolist()
    assert "|".join(anova.columns) == expected["columns"][0]
    columns = {"mean_sq": "Mean Sq", "sum_sq": "Sum Sq", "df": "Df", "f_value": "F value",
               "p_value": "Pr(>F)", "f_values": "F values"}
    for column, name in columns.items():
        if name not in anova:
            assert expected[column].isna().all()
            continue
        # p values are R's 1 - pf(), whose absolute error is about 1e-16
        atol = 1e-15 if column == "p_value" else 1e-13
        np.testing.assert_allclose(anova[name].to_numpy(), expected[column].to_numpy(),
                                   rtol=1e-10, atol=atol, err_msg=column)
    np.testing.assert_allclose(model.var_comps.to_numpy(), expected["var_comps"].to_numpy(),
                               rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(model.denom_df.to_numpy(), expected["denom_df"].to_numpy(),
                               rtol=1e-10)
    components = glm_reliability.extract_components(model=model)["components"]
    assert components["component"].tolist() == expected["component"].tolist()
    np.testing.assert_allclose(components["VC"].to_numpy(), expected["vc"].to_numpy(),
                               rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(components["vc_percent"].to_numpy(),
                               expected["vc_percent"].to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("case", ["all_random", "fixed", "unbalanced_random", "empty_random",
                                  "empty_fixed"])
def test_compute_shrout_on_mixlm_components(case, reference):
    """R: rwf::compute_shrout(m = 3, k = 4) of rwf::extract_components()' components; with time
    fixed its component is NA and compute_shrout stops."""
    formula, rows, unrestricted = MIXLM_CASES[case]
    expected = reference("mixlm_shrout")
    expected = expected[expected["case"] == case].reset_index(drop=True)
    model = glm_reliability.random_anova(formula, _mixlm_data(reference, rows),
                                         unrestricted=unrestricted)
    v = glm_reliability.extract_components(model=model)["components"].set_index("component")["VC"]
    arguments = {"sperson": v["person"], "spersonitem": v["person:item"], "stime": v["time"],
                 "spersontime": v["time:person"], "serror": v["Residuals"], "m": 3, "k": 4}
    error = expected["error"].fillna("")[0]
    if error:
        with pytest.raises(ValueError, match=f"^{error}$"):
            glm_reliability.compute_shrout(**arguments)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # negative components, as in R
        result = glm_reliability.compute_shrout(**arguments)
    assert result["measure"].tolist() == expected["measure"].tolist()
    np.testing.assert_allclose(result["result"].to_numpy(), expected["result"].to_numpy(),
                               rtol=1e-10)


def test_random_anova_formula_syntax_and_errors(reference):
    """R: attr(terms(mixlm:::rparse(f)), "term.labels") and mixlm:::random.worker(f, NULL) of
    f = response ~ r(a) / b + c:d * e (a / b is a + a:b, : binds before *, and the factors of a
    term follow the formula without r()) and of b:r(a) + a + c; mixlm::lm stops on a factor with
    one level (contr.sum(1)) and car::Anova on a model without residual degrees of freedom."""
    _, _, terms, random, only = glm_reliability._random_terms("y ~ r(a) / b + c:d * e")
    assert terms == [("a",), ("e",), ("a", "b"), ("c", "d"), ("e", "c", "d")]
    assert random == [True, False, True, False, False] and only == ["b"]
    _, _, terms, random, only = glm_reliability._random_terms("y ~ b:r(a) + a + c")
    assert terms == [("a",), ("c",), ("a", "b")] and random == [False, False, True]
    assert only == ["b"]
    design = reference("mixlm_design")
    with pytest.raises(ValueError, match="random factor"):
        glm_reliability.random_anova("response ~ time + item", design)
    with pytest.raises(NotImplementedError, match="not supported"):
        glm_reliability.random_anova("response ~ r(person) - 1", design)
    with pytest.raises(ValueError, match="^not enough degrees of freedom to define contrasts$"):
        glm_reliability.random_anova("response ~ r(person) + item", design[design["item"] == 1])
    saturated = "response ~ r(time) * r(item) * r(person)"
    with pytest.raises(ValueError, match="^residual df = 0$"):
        glm_reliability.random_anova(saturated, design)
    with pytest.raises(ValueError, match="^residual df = 0$"):
        glm_reliability.random_anova(saturated, design.drop(index=[0]))


def test_extract_components_plot_draws_with_fixed_effects(reference):
    """R draws the bars of the random effects and leaves out the NA of the fixed ones."""
    model = glm_reliability.random_anova(MIXLM_MIXED, reference("mixlm_design"))
    plot = glm_reliability.extract_components(model=model, title="mixed")["plot"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # plotnine's "removed rows" warning, as ggplot2's
        plot.draw()


# make_reference.R's "MIXLM ANOVA WITH EQUAL MARGINS ..." section: the design (mixlm_margins_two or
# mixlm_margins_three), the formula and mixlm::lm's unrestricted
MIXLM_MARGINS_CASES = {
    "two_random": ("response ~ r(person) + r(item)", "two", True),
    "two_fixed": ("response ~ r(person) + item", "two", True),
    "three_random": (MIXLM_SIX, "three", True),
    "three_fixed_restricted": ("response ~ time * r(person) + item * r(person)", "three", False),
    "with_and_without_r": ("response ~ time * r(person) + item * person", "three", True),
    "with_and_without_r_error": ("response ~ item * person + r(person) * time", "three", True),
    "unused_level": ("response ~ r(person) * time", "unused", False),
}


@pytest.mark.parametrize("case", list(MIXLM_MARGINS_CASES))
def test_random_anova_matches_mixlm_with_equal_margins(case, reference):
    """R (mixlm 1.4.3, car 3.1.5, rwf e95f6335): designs whose margins are balanced while their
    cells are not (person x item counts 2 1 1 / 1 2 1 / 1 1 2; equal two-way cells of 3 or 1
    observations), whose terms are not orthogonal; a factor written with and without r(), where
    random.worker's warning names another term or R stops; and a person level that no row has."""
    formula, rows, unrestricted = MIXLM_MARGINS_CASES[case]
    expected = reference("mixlm_margins_anova")
    expected = expected[expected["case"] == case].reset_index(drop=True)
    data = reference("mixlm_margins_two" if rows == "two" else "mixlm_margins_three")
    if rows == "unused":  # R's factor(person, levels = c(1:4, 99))
        data = data.assign(person=pd.Categorical(data["person"], categories=[1, 2, 3, 4, 99]))
    error = expected["error"].fillna("")[0]
    if error:
        with pytest.raises(ValueError, match=f"^{error}$"):
            glm_reliability.random_anova(formula, data, unrestricted=unrestricted)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = glm_reliability.random_anova(formula, data, unrestricted=unrestricted)
    warned = expected["warning"].fillna("")[0]
    assert [str(w.message) for w in caught] == (warned.split("|") if warned else [])
    anova = model.anova
    assert list(anova.index) == expected["term"].tolist()
    assert "|".join(anova.columns) == expected["columns"][0]
    columns = {"mean_sq": "Mean Sq", "sum_sq": "Sum Sq", "df": "Df", "f_value": "F value",
               "p_value": "Pr(>F)"}
    for column, name in columns.items():
        atol = 1e-15 if column == "p_value" else 1e-13
        np.testing.assert_allclose(anova[name].to_numpy(), expected[column].to_numpy(),
                                   rtol=1e-10, atol=atol, err_msg=column)
    np.testing.assert_allclose(model.var_comps.to_numpy(), expected["var_comps"].to_numpy(),
                               rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(model.denom_df.to_numpy(), expected["denom_df"].to_numpy(),
                               rtol=1e-10)
    components = glm_reliability.extract_components(model=model)["components"]
    assert components["component"].tolist() == expected["component"].tolist()
    np.testing.assert_allclose(components["VC"].to_numpy(), expected["vc"].to_numpy(),
                               rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(components["vc_percent"].to_numpy(),
                               expected["vc_percent"].to_numpy(), rtol=1e-10)


def test_raw_alpha_of_one_item_is_nan_and_cfa_model_drops_commas():
    # R: compute_raw_alpha(x[, 1, drop = FALSE]) is NaN; key_to_cfa_model removes every comma
    assert np.isnan(glm_reliability.compute_raw_alpha(pd.DataFrame({"a": [1.0, 2, 4]})))
    model = glm_reliability.key_to_cfa_model({"f1": ["a", "b"], "f2": ["c,d", "e"]})
    assert model == "f1 =~ a+b \n f2 =~ cd+e \n"


def test_mtmm_label_of_a_rounded_negative_zero_is_0():
    # R: stringr::str_replace(round(c(-0.001, 0.004, -0.5), 2), "0\\.", ".")
    labels = [glm_reliability._format_corr_label(v) for v in [-0.001, 0.004, -0.5]]
    assert labels == ["0", "0", "-.5"]


def test_mtmm_label_as_rwf_str_replace():
    """R (rwf e95f6335, its own str_replace): str_replace(string = round(v, 2), pattern = "0\\.",
    replacement = ".")."""
    v = [1, .5, -.35, .05, .999, -.996, .285, .1049, -0.004, 0, 0.705, -1, 0.0049]
    labels = [glm_reliability._format_corr_label(x) for x in v]
    assert labels == ["1", ".5", "-.35", ".05", "1", "-1", ".28", ".1", "0", "0", ".7", "-1", "0"]


def test_cov2cor_scales_by_the_root_of_the_inverse_variance_as_r():
    """stats::cov2cor (R 4.6.2): Is = sqrt(1 / diag(V)), (Is * V) * Is, NaN for a zero variance
    with R's warning; 1 / sqrt(3) is not sqrt(1 / 3) in the last bit (R's values, 17 digits)."""
    r = glm_reliability._r_cov2cor(np.array([[3, 1.3], [1.3, 6]]))
    assert r.ravel(order="F").tolist() == [1, 0.30641293851417056, 0.30641293851417062, 1]
    assert glm_reliability._r_cov2cor(np.array([[3.0, 2], [2, 6]]))[0, 1] == 0.47140452079103168
    with pytest.warns(RuntimeWarning, match="diag\\(V\\) had non-positive or NA entries"):
        r = glm_reliability._r_cov2cor(np.array([[3.0, 0], [0, 0]]))
    assert np.isnan(r[0, 1]) and np.isnan(r[1, 0]) and r[0, 0] == r[1, 1] == 1


def test_cov2cor_warns_as_r_when_the_inverse_root_is_inf():
    """R 4.6.2: cov2cor(matrix(c(1e-310, 1e-310, 1e-310, 1), 2)) warns (sqrt(1 / 1e-310) is Inf)
    and gives 1, Inf, Inf, 1; no numpy overflow warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = glm_reliability._r_cov2cor(np.array([[1e-310, 1e-310], [1e-310, 1]]))
    assert [str(w.message) for w in caught] == [
        "diag(V) had non-positive or NA entries; the non-finite result may be dubious"]
    assert r.ravel(order="F").tolist() == [1, np.inf, np.inf, 1]


def test_response_frequency_merges_values_equal_to_15_digits_as_psych():
    """psych::responseFrequency counts table() of each item plus one row of every value, minus 1;
    table's levels are as.character()'s 15 digits, so 1 and 1 + 2^-50 share the level "1", which
    keeps an extra count: psych 2.6.9 gives 3/7, 2/7, 2/7 and a miss of -1/6 for every item."""
    x = pd.DataFrame({"X1": [1, 2, 3, 1 + 2 ** -50, 2, 3], "X2": [1.0, 3, 2, 2, 3, 1],
                      "X3": [2.0, 2, 3, 1, 1, 3]})
    frequency = glm_reliability._response_frequency(x)
    assert list(frequency.columns) == ["1", "2", "3", "miss"]
    np.testing.assert_allclose(frequency.to_numpy(), np.tile([3 / 7, 2 / 7, 2 / 7, -1 / 6], (3, 1)),
                               rtol=1e-12)


def test_matrix_product_with_nan_adds_in_double_as_r():
    """R 4.6.2's %*% with a NaN (simple_matprod) adds the products in double:
    rbind(c(.1, .2, .3, .4), c(NaN, 1, 1, 1)) %*% c(.7, .6, .3, .9) is 0.64000000000000012, NaN
    (a long double sum gives 0.64)."""
    a = np.array([[0.1, 0.2, 0.3, 0.4], [np.nan, 1, 1, 1]])
    product = glm_reliability._r_matmul(a, np.array([[0.7], [0.6], [0.3], [0.9]]))
    assert product[0, 0] == 0.64000000000000012 and np.isnan(product[1, 0])


def test_report_alpha_example_matches_rwf(tmp_path, monkeypatch):
    """rwf's report_alpha example (set.seed(12345), options(mc.cores = 1), R 4.6.2): the bootstrap
    alphas of its second and third calls, which go on drawing from the same generator."""
    import doctest
    monkeypatch.chdir(tmp_path)  # the example writes alpha.xlsx
    namespace = dict(vars(glm_reliability))
    results = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for example in doctest.DocTestParser().get_examples(glm_reliability.report_alpha.__doc__):
            if example.source.startswith("report_alpha("):
                results.append(eval(example.source, namespace))
            else:
                exec(example.source, namespace)
    assert (tmp_path / "alpha.xlsx").exists()
    np.testing.assert_allclose(results[1]["result_boot"]["raw_alpha"].to_numpy(), [
        0.750589519254606, 0.725097941978676, 0.724722364274246, 0.704106640452016], rtol=1e-12)
    np.testing.assert_allclose(results[2]["result_boot"]["raw_alpha"].to_numpy(), [
        0.748731431530643, 0.723963902134863, 0.681119132043565, 0.731308090522446], rtol=1e-12)
