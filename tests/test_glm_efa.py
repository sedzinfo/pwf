import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from conftest import _load_reference, assert_matches_reference  # noqa: E402
from pwf import glm_efa  # noqa: E402
from pwf import _fa_parallel  # noqa: E402
from pwf._r_random import get_rng, set_seed  # noqa: E402

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
# The oblimin rotation stops at a tolerance of 1e-5 (psych/GPArotation), so values agree to about 1e-4;
# psych labels its factors (MR1, MR2, ...) by the order of a rotation from random starts, so factor
# columns are compared by position.
ATOL = 3e-4


@pytest.fixture(scope="module")
def datasets():
    return {"complete": _load_reference("lavaan_data")[ITEMS], "missing": _load_reference("lavaan_fiml_data")}


def by_position(frame):
    return frame.to_numpy(dtype=float)


@pytest.mark.parametrize("nfactors", [1, 2, 3])
@pytest.mark.parametrize("fm", ["minres", "ml"])
@pytest.mark.parametrize("case", ["complete", "missing"])
def test_fa_matches_psych(datasets, reference, case, fm, nfactors):
    model = glm_efa.fa(datasets[case], nfactors=nfactors, fm=fm)
    prefix = f"psych_fa_full_{case}_{fm}_{nfactors}"
    np.testing.assert_allclose(by_position(model.loadings), by_position(reference(f"{prefix}_loadings")), atol=ATOL)
    items = reference(f"{prefix}_items")
    mine = pd.DataFrame({"communality": model.communality.to_numpy(), "communalities": model.communalities.to_numpy(),
                         "uniquenesses": model.uniquenesses.to_numpy(), "complexity": model.complexity.to_numpy(),
                         "values": model.values, "e.values": model.e_values})
    np.testing.assert_allclose(mine.to_numpy(), items.to_numpy(), atol=2e-3 if nfactors == 3 else ATOL)
    np.testing.assert_allclose(by_position(model.weights), by_position(reference(f"{prefix}_weights")), atol=1e-3)
    np.testing.assert_allclose(by_position(model.scores), by_position(reference(f"{prefix}_scores")), atol=2e-3)
    np.testing.assert_allclose(by_position(model.Vaccounted), by_position(reference(f"{prefix}_vaccounted")),
                               atol=ATOL)
    stats = reference(f"{prefix}_stats").set_index("stat")["value"]
    got = {"crms": model.crms, "BIC": model.BIC, "SABIC": model.SABIC, "EBIC": model.EBIC, "ESABIC": model.ESABIC,
           "fit": model.fit, "fit.off": model.fit_off, "rms": model.rms, "TLI": model.TLI, "CFI": model.CFI,
           "RMSEA": model.RMSEA["RMSEA"], "STATISTIC": model.STATISTIC}
    for name, value in got.items():
        if np.isnan(stats[name]):
            assert np.isnan(value), name
        else:
            assert value == pytest.approx(stats[name], rel=1e-3, abs=1e-6), name


@pytest.mark.parametrize("case", ["complete", "missing"])
def test_report_efa_matches_rwf(datasets, reference, case):
    report = glm_efa.report_efa(glm_efa.fa(datasets[case], nfactors=2, fm="minres"), datasets[case])
    for part in ["residual_stats", "determinant_test", "bartlett_test", "kmo_test", "correlations"]:
        expected = reference(f"report_efa_{case}_{part}", keep_default_na=False, na_values=["NA"])
        got = report[part].reset_index(drop=True)
        assert list(got.columns) == list(expected.columns), part
        for column in expected.columns:
            if pd.api.types.is_bool_dtype(expected[column]):
                assert got[column].tolist() == expected[column].tolist(), (part, column)
            elif pd.api.types.is_numeric_dtype(expected[column]):
                np.testing.assert_allclose(pd.to_numeric(got[column]).to_numpy(float),
                                           expected[column].to_numpy(float), atol=1e-4, rtol=1e-6,
                                           err_msg=f"{part} {column}")
            else:
                assert got[column].astype(str).tolist() == expected[column].astype(str).tolist(), (part, column)
    loadings = report["loadings"]
    expected = reference(f"report_efa_{case}_loadings", keep_default_na=False, na_values=["NA"])
    assert loadings.shape == expected.shape
    assert loadings.columns[[0, 1, -2, -1]].tolist() == expected.columns[[0, 1, -2, -1]].tolist()
    for column in [0, 1, -2, -1]:
        assert loadings.iloc[:, column].astype(str).tolist() == expected.iloc[:, column].astype(str).tolist()
    np.testing.assert_allclose(loadings.iloc[:, 2:4].to_numpy(float), expected.iloc[:, 2:4].to_numpy(float),
                               atol=1e-4)


def test_report_efa_writes_files(datasets, tmp_path):
    file = str(tmp_path / "efa")
    glm_efa.report_efa(glm_efa.fa(datasets["complete"], nfactors=2), datasets["complete"], file=file, scores=True)
    sheets = list(pd.read_excel(f"{file}.xlsx", sheet_name=None))
    assert sheets[:6] == ["r", "n", "sample size", "residual stats", "residual pairs", "fit_index"]
    for sheet in ["parallel analysis", "loadings", "factor correlations", "item checks", "reliability",
                  "score adequacy", "loading critical values", "weights", "determinant", "bartlett test", "msa",
                  "communalities", "eigenvalues", "scores", "call"]:
        assert sheet in sheets, sheet
    assert (tmp_path / "efa.pdf").exists()
    import openpyxl
    book = openpyxl.load_workbook(f"{file}.xlsx")
    assert book["msa"]["D1"].comment is not None and "Kaiser" in book["msa"]["D1"].comment.text  # help comments
    assert book["r"].conditional_formatting  # green-white-purple scale


def test_model_loadings_default_cut_is_rwfs_and_blanks_are_nan(datasets, reference):
    model = glm_efa.fa(datasets["complete"].iloc[:340], nfactors=2, fm="minres")
    got = glm_efa.model_loadings(model, matrix_type="all")
    expected = reference("model_loadings_340", na_values=["NA"])
    assert got.shape == expected.shape and got.isna().to_numpy().sum() == expected.isna().to_numpy().sum()
    assert got.isna().to_numpy().sum() > 0 and got.iloc[:, 2:].dtypes.map(pd.api.types.is_float_dtype).all()
    np.testing.assert_allclose(got.iloc[:, 2:].to_numpy(float), expected.iloc[:, 2:].to_numpy(float), atol=1e-5,
                               equal_nan=True)
    assert glm_efa.compute_critical_loading(340)[0] == .35  # nearest tabled would give .30
    model.n_obs = np.nan
    with pytest.raises(ValueError, match="no number of observations"):
        glm_efa.model_loadings(model)


def test_plot_scree_correlation_and_print_plot(datasets):
    model = glm_efa.fa(datasets["complete"], nfactors=2)
    a = glm_efa.plot_scree(correlation=model.r, title="x").data
    b = glm_efa.plot_scree(datasets["complete"], title="x").data
    np.testing.assert_allclose(a["eigenvalues"], b["eigenvalues"], atol=1e-10)
    plots = glm_efa.plot_loadings(model, matrix_type="pattern", print_plot=False)
    assert set(plots) == {"correlation_loadings", "plot_barplot"}


@pytest.mark.parametrize("case", ["complete", "missing"])
def test_report_efa_new_parts_match_rwf(datasets, reference, case):
    # make_reference.R: set.seed(2026), then fa (psych's 20 random starts) and report_efa (its parallel
    # analysis) of the complete data and then of the missing data, from the same random numbers
    set_seed(2026)
    for data_case in ("complete", "missing"):
        report = glm_efa.report_efa(glm_efa.fa(datasets[data_case], nfactors=2, fm="minres"), datasets[data_case])
        if data_case == case:
            break
    if case == "complete":  # psych's labels after the same random starts (the missing data's files are older)
        labels = reference("report_efa_complete_reliability", keep_default_na=False)["factor"]
        assert list(report["reliability"]["factor"]) == list(labels)
    for part in ["fit_index", "residual_pairs", "item_checks", "communalities", "eigenvalues", "sample_size",
                 "reliability", "score_adequacy", "call"]:
        expected = reference(f"report_efa_{case}_{part}", keep_default_na=False, na_values=["NA"])
        got = report[part].reset_index(drop=True)
        if part == "communalities":
            got = got[list(expected.columns)] if set(expected.columns) <= set(got.columns) else got
        if part == "call":
            got = got[list(expected.columns)]
        if part in ("item_checks", "reliability", "score_adequacy", "eigenvalues", "communalities"):
            # the labels of these files are the order of the reliability file (one model, one seed); the
            # missing data's files name the factors MR1, MR2 where R with rwf e95f6335 and pwf (after the
            # same random numbers) name them MR2, MR1 (same loadings by position): they came from an older rwf
            names = list(reference(f"report_efa_{case}_reliability", keep_default_na=False)["factor"])
            expected = expected.replace(dict(zip(names, report["reliability"]["factor"])))
        assert list(got.columns) == list(expected.columns), part
        for column in expected.columns:
            if pd.api.types.is_numeric_dtype(expected[column]) and not pd.api.types.is_bool_dtype(expected[column]):
                np.testing.assert_allclose(pd.to_numeric(got[column]).to_numpy(float),
                                           expected[column].to_numpy(float), atol=1e-5, rtol=1e-5,
                                           err_msg=f"{part} {column}")
            else:
                assert got[column].astype(str).tolist() == expected[column].astype(str).tolist(), (part, column)
    assert {"plot_scree", "plot_loadings_pattern", "plot_residual_histogram"} <= set(report["plots"])
    assert report["kmo_test"]["Kaiser_1974"].notna().all()


def test_compute_residual_stats_of_two_matrices_matches_rwf(reference):
    # rwf counts every element of model - data and divides by its number of rows
    a = np.array([[1, 0.5, 0.3], [0.5, 1, 0.2], [0.3, 0.2, 1]])
    b = np.array([[1, 0.42, 0.36], [0.42, 1, 0.27], [0.36, 0.27, 1.1]])
    result = glm_efa.compute_residual_stats(a, b)
    assert_matches_reference(result, reference("compute_residual_stats_matrices", keep_default_na=False,
                                               na_values=["NA"]), rtol=1e-12)


@pytest.mark.parametrize("sort", [True, False])
def test_plot_loadings_matches_rwf(reference, sort):
    """rwf's variables are text, in alphabetical order on every axis; without sort its rows and factors are sorted."""
    from conftest import DATA_DIR
    ocean = pd.read_csv(DATA_DIR / "ocean.csv", sep="	").iloc[:500][ITEMS]
    set_seed(3)  # make_reference.R: set.seed(3), then psych's 20 random starts
    model = glm_efa.fa(ocean, nfactors=2, fm="minres")
    p = glm_efa.plot_loadings(model, matrix_type="structure", sort=sort, title="T")["plot_barplot"]
    name = str(sort).lower()
    assert list(p.data["variable"].cat.categories) == reference(f"plot_loadings_axis_{name}")["variable"].tolist()
    expected = reference(f"plot_loadings_barplot_{name}")
    result = p.data[["variable", "Factor", "Loading"]].astype({"variable": str, "Factor": str})
    # loadings are rounded to 2 decimals (rwf::model_loadings); pwf's rotation agrees to about 1e-4
    assert_matches_reference(result, expected, rtol=0, atol=0.0100001)


def test_plot_loadings_fills_match_rwf(reference, monkeypatch):
    """ggplot2's scale_fill_gradient2 colors (Lab) on the correlation tiles and the loading bars; the tiles
    are taken on their way to plot_multiplot, as rwf's are read from ggarrange's grob, with their labels."""
    from collections import Counter

    from conftest import DATA_DIR
    ocean = pd.read_csv(DATA_DIR / "ocean.csv", sep="	").iloc[:500][ITEMS]
    set_seed(3)  # make_reference.R: set.seed(3), then psych's 20 random starts
    model = glm_efa.fa(ocean, nfactors=2, fm="minres")
    arranged = []
    monkeypatch.setattr(glm_efa, "plot_multiplot", lambda *plots, **kwargs: arranged.extend(plots) or list(plots))
    plots = glm_efa.plot_loadings(model, matrix_type="structure", title="T")
    tiles = arranged[0]
    tiles.draw()
    expected = reference("plot_loadings_correlation_fills", dtype={"label": str})
    assert Counter(zip(tiles.layers[1].data["label"].astype(str), tiles.layers[0].data["fill"].str.upper())) == \
        Counter(zip(expected["label"], expected["fill"]))
    bars = plots["plot_barplot"]
    bars.draw()
    variables = list(bars.data["variable"].cat.categories)
    factors = sorted(bars.data["Factor"].astype(str).unique())
    drawn = {(variables[int(round(row.x)) - 1], factors[int(row.PANEL) - 1]): row.fill.upper()
             for row in bars.layers[0].data.itertuples()}
    expected = reference("plot_loadings_barplot_fills")
    loadings = bars.data.assign(variable=bars.data["variable"].astype(str), Factor=bars.data["Factor"].astype(str))
    same = expected.merge(loadings, on=["variable", "Factor"], suffixes=("", "_pwf"))
    same = same[np.isclose(same["Loading"], same["Loading_pwf"])]  # pwf's rounded loadings may differ by 0.01
    assert len(same) == len(expected)  # here every one agrees
    assert [drawn[(v, f)] for v, f in zip(same["variable"], same["Factor"])] == same["fill"].tolist()


def _plots_insurance(load_data):
    """make_reference.R's plots_insurance: insurance with bmi missing in rows 2 and 5 and charges in row 7."""
    data = load_data("insurance")
    data.loc[[1, 4], "bmi"] = np.nan
    data.loc[6, "charges"] = np.nan
    return data


def test_plot_scree_matches_rwf(reference, load_data):
    """The eigenvalues of the pairwise correlations, the Kaiser and Jolliffe counts in the note, rwf's labels."""
    data = _plots_insurance(load_data)[["age", "bmi", "children", "charges"]]
    p = glm_efa.plot_scree(data, base_size=12, title="T")
    labels = reference("plot_scree_labels").iloc[0]
    assert [p.labels.get(k, None) for k in ("title", "x", "y")] == [labels["title"], labels["x"], labels["y"]]
    p.draw()
    line = reference("plot_scree_line")
    np.testing.assert_allclose(p.layers[2].data[["x", "y"]].to_numpy(), line[["x", "y"]].to_numpy(), rtol=1e-12)
    note = p.layers[4].data.iloc[0]
    assert note["label"] == labels["note"]
    np.testing.assert_allclose([note["x"], note["y"]], [labels["note_x"], labels["note_y"]], rtol=1e-12)
    with pytest.raises(ValueError, match="'x' must be numeric"):  # R's cor() on text
        glm_efa.plot_scree(load_data("insurance"))


# ----------------------------------------------------------------------------------------------------
# critical loading, parallel analysis, item checks and factor reliability (GLM_EFA.R, 2026-12-20)
# ----------------------------------------------------------------------------------------------------
CHECK_MODELS = {
    "complete": {"data": "complete", "nfactors": 2, "fm": "minres"},
    "missing": {"data": "missing", "nfactors": 2, "fm": "ml"},
    "five": {"data": "five", "nfactors": 5, "fm": "minres"},
    "small": {"data": "small", "nfactors": 2, "fm": "pa"},
    "one": {"data": "one", "nfactors": 1, "fm": "ml"},
}
NA_VALUES = dict(keep_default_na=False, na_values=["NA"])


@pytest.fixture(scope="module")
def check_data():
    from conftest import DATA_DIR
    ocean = pd.read_csv(DATA_DIR / "ocean.csv", sep="\t")
    return {
        "complete": ocean.iloc[:500][ITEMS],
        "missing": _load_reference("lavaan_fiml_data"),
        "five": ocean.iloc[:1000][[f"{trait}{i}" for trait in "ENACO" for i in range(1, 6)]],
        "small": ocean.iloc[:40][ITEMS],
        "one": ocean.iloc[:500][[f"E{i}" for i in range(1, 6)]],
    }


@pytest.fixture(scope="module")
def check_models(check_data):
    return {case: glm_efa.fa(check_data[k["data"]], nfactors=k["nfactors"], fm=k["fm"], warnings=False)
            for case, k in CHECK_MODELS.items()}


def factor_index(reference, case, labels):
    """psych's factor labels (MR3, MR4, ...) follow the order of its random rotation starts; the reference's
    reliability table lists the factors in column order, so a label is compared by its position."""
    order = reference(f"efa_reliability_{case}", **NA_VALUES)["factor"].tolist()
    return [None if label is None else order.index(label) for label in labels]


def test_compute_critical_loading_matches_rwf(reference):
    expected = reference("critical_loading")
    result = glm_efa.compute_critical_loading(n=expected["n"].to_numpy(dtype=float))
    np.testing.assert_allclose(result, expected["critical_loading"].to_numpy(dtype=float), rtol=1e-12)
    assert glm_efa.compute_critical_loading(n=100).tolist() == [.55]


@pytest.mark.parametrize("case", list(CHECK_MODELS))
@pytest.mark.parametrize("custom", [False, True])
def test_compute_item_checks_matches_rwf(reference, check_models, case, custom):
    model = check_models[case]
    suffix = "_custom" if custom else ""
    result = glm_efa.compute_item_checks(model=model, cut=0.4, residual_cut=0.1) if custom else \
        glm_efa.compute_item_checks(model=model)
    assert list(result) == ["items", "residual_pairs", "cut"]
    assert result["cut"] == pytest.approx(0.4 if custom else reference(f"efa_checks_{case}_cut")["cut"][0])
    expected = reference(f"efa_checks_{case}_items{suffix}", **NA_VALUES)
    items = result["items"]
    assert list(items.columns) == list(expected.columns[1:])
    assert items.index.tolist() == expected["item"].tolist()
    for column in expected.columns[1:]:
        got, want = items[column], expected[column]
        if column.endswith("_factor"):
            columns = list(model.loadings.columns)
            mine = [None if pd.isna(v) else columns.index(v) for v in got]
            theirs = [None if pd.isna(v) else v for v in want]
            assert mine == factor_index(reference, case, theirs), column
        elif pd.api.types.is_bool_dtype(want):
            assert got.tolist() == want.tolist(), column
        elif pd.api.types.is_numeric_dtype(want):
            np.testing.assert_allclose(got.to_numpy(dtype=float), want.to_numpy(dtype=float), atol=ATOL,
                                       err_msg=column)
        else:
            assert got.astype(str).tolist() == want.astype(str).tolist(), column
    expected = reference(f"efa_checks_{case}_pairs{suffix}", **NA_VALUES)
    pairs = result["residual_pairs"]
    assert list(pairs.columns) == list(expected.columns)
    assert len(pairs) == len(expected)
    assert pairs[["item_1", "item_2"]].values.tolist() == expected[["item_1", "item_2"]].values.tolist()
    if len(expected):  # no pair above the cut: the reference columns are empty text
        np.testing.assert_allclose(pairs[["observed", "reproduced", "residual"]].to_numpy(),
                                   expected[["observed", "reproduced", "residual"]].to_numpy(), atol=ATOL)
    assert (pairs["residual"].abs() > (0.1 if custom else 0.05)).all()
    assert pairs["residual"].abs().is_monotonic_decreasing


@pytest.mark.parametrize("case", list(CHECK_MODELS))
@pytest.mark.parametrize("custom", [False, True])
def test_compute_factor_reliability_matches_rwf(reference, check_models, case, custom):
    model = check_models[case]
    suffix = "_custom" if custom else ""
    result = glm_efa.compute_factor_reliability(model=model, cut=0.4) if custom else \
        glm_efa.compute_factor_reliability(model=model)
    expected = reference(f"efa_reliability_{case}{suffix}", **NA_VALUES)
    assert list(result.columns) == list(expected.columns) == ["factor", "items", "alpha", "omega", "item_names"]
    assert len(result) == len(expected) == CHECK_MODELS[case]["nfactors"]
    assert result["items"].tolist() == expected["items"].tolist()
    assert result["item_names"].tolist() == expected["item_names"].fillna("").tolist()
    np.testing.assert_allclose(result[["alpha", "omega"]].to_numpy(dtype=float),
                               expected[["alpha", "omega"]].to_numpy(dtype=float), atol=ATOL)
    assert result["factor"].tolist() == model.loadings.columns.tolist()


def test_compute_factor_reliability_leaves_a_factor_without_items_empty(check_models):
    result = glm_efa.compute_factor_reliability(model=check_models["complete"], cut=0.99)
    assert result["items"].tolist() == [0, 0]
    assert result["alpha"].isna().all() and result["omega"].isna().all()
    assert result["item_names"].tolist() == ["", ""]


def test_item_checks_need_the_number_of_cases_or_a_cut(check_models):
    model = check_models["complete"]
    model.n_obs = np.nan
    try:
        with pytest.raises(ValueError, match="the model has no number of observations: give cut"):
            glm_efa.compute_item_checks(model=model)
        assert glm_efa.compute_item_checks(model=model, cut=0.4)["cut"] == 0.4
        with pytest.raises(ValueError, match="give n_obs"):
            glm_efa.compute_parallel_analysis(model=model)
    finally:
        model.n_obs = 500


# psych's fa(): optim's L-BFGS-B stops where R's own BLAS noise moves it (R on OpenBLAS against the
# reference BLAS: uls 4e-11, ml 7e-10, ols 3e-8; pwf on a Linux CI runner: ols 1.5e-6; pwf on
# Windows: minres 7.5e-10 in complete_lecuyer_4's fa_random, the same with R's cor() in place of
# np.corrcoef, so the fit moves, not the correlations); the other methods agree to 1e-11 or better
PARALLEL_ATOL = {"uls": 1e-9, "ml": 1e-8, "ols": 1e-5, "minres": 1e-9}


@pytest.fixture
def session_rng(monkeypatch):
    """Lets the test change R's mc.cores (_fa_parallel.MC_CORES), and puts the session generator
    back afterwards (kind and state), so that set_seed(s) in other tests is Mersenne-Twister."""
    monkeypatch.setattr(_fa_parallel, "MC_CORES", 1)
    saved = get_rng().random_seed
    yield get_rng()
    get_rng().random_seed = saved


def assert_parallel_matches(result, expected, fm):
    eigenvalues = result["eigenvalues"]
    assert list(eigenvalues.columns) == list(expected.columns)
    assert eigenvalues["number"].tolist() == expected["number"].tolist()
    fa_atol = PARALLEL_ATOL.get(fm, 1e-10)
    for column, atol in [("fa_observed", fa_atol), ("pc_observed", 1e-12), ("pc_random", 1e-12),
                         ("fa_random", fa_atol)]:
        np.testing.assert_allclose(eigenvalues[column].to_numpy(),
                                   expected[column].to_numpy(dtype=float), rtol=0, atol=atol,
                                   err_msg=column)


@pytest.mark.parametrize("case", list(CHECK_MODELS))
def test_compute_parallel_analysis_matches_rwf(reference, check_models, session_rng, case):
    """rwf's references: set.seed(1) under L'Ecuyer-CMRG, 2000 data sets on R's default
    mc.cores = 2, so psych's mclapply spreads them over two nextRNGStream streams; pwf repeats
    them to the digit."""
    model = check_models[case]
    _fa_parallel.MC_CORES = 2
    set_seed(1, kind="L'Ecuyer-CMRG")
    before = get_rng().random_seed
    result = glm_efa.compute_parallel_analysis(model=model, n_iter=2000)
    assert get_rng().random_seed == before  # the workers draw, the caller's state stays
    assert list(result) == ["eigenvalues", "factors", "components", "fm"]
    expected = reference(f"efa_parallel_{case}", **NA_VALUES)
    summary = reference(f"efa_parallel_{case}_summary", **NA_VALUES).iloc[0]
    assert_parallel_matches(result, expected, CHECK_MODELS[case]["fm"])
    assert result["fm"] == summary["fm"] == CHECK_MODELS[case]["fm"]
    assert result["factors"] == summary["factors"]
    assert result["components"] == summary["components"]


EXACT_SUMMARY = _load_reference("efa_parallel_exact_summary")


@pytest.mark.parametrize("case", EXACT_SUMMARY["case"].tolist())
def test_compute_parallel_analysis_equals_rwf_after_the_same_seed(reference, check_data,
                                                                  session_rng, case):
    """rwf after RNGkind(kind), options(mc.cores = cores) and set.seed(seed): serial runs
    (mc.cores = 1), three and four L'Ecuyer-CMRG streams (four cores and three data sets use
    three), one data set (serial on two cores), and the models of each extraction method (alpha
    uses minres); runif(3) afterwards is R's next draw."""
    k = EXACT_SUMMARY.set_index("case").loc[case]
    model = glm_efa.fa(check_data[k["data"]], nfactors=int(k["nfactors"]), fm=k["model_fm"],
                       warnings=False)
    _fa_parallel.MC_CORES = int(k["cores"])
    set_seed(int(k["seed"]), kind=k["kind"])
    result = glm_efa.compute_parallel_analysis(model=model, n_iter=int(k["n_iter"]))
    expected = reference("efa_parallel_exact", **NA_VALUES)
    expected = expected[expected["case"] == case].drop(columns="case").reset_index(drop=True)
    assert_parallel_matches(result, expected, k["fm"])
    assert result["fm"] == k["fm"]
    assert (result["factors"], result["components"]) == (k["factors"], k["components"])
    after = k[["after_1", "after_2", "after_3"]].to_numpy(dtype=float)
    np.testing.assert_allclose(get_rng().runif(3), after, rtol=0, atol=1e-15)


def test_parallel_values_follow_the_streams_of_mclapply(reference, session_rng):
    """psych::fa.parallel's values as rwf calls it, under L'Ecuyer-CMRG, set.seed(6) and
    mc.cores = 3: worker c draws data sets c, c + 3, ... from nextRNGStream applied c times to
    the seed."""
    expected = reference("efa_parallel_exact_values").to_numpy(dtype=float)
    set_seed(6, kind="L'Ecuyer-CMRG")
    values = _fa_parallel.parallel_values(n_obs=500, n_variables=10, fm="minres", n_iter=7,
                                          mc_cores=3)
    assert values.shape == expected.shape == (7, 20)
    np.testing.assert_allclose(values[:, :10], expected[:, :10], rtol=0, atol=1e-12)
    np.testing.assert_allclose(values[:, 10:], expected[:, 10:], rtol=0, atol=1e-10)


def test_parallel_values_with_mersenne_twister_on_several_cores_leave_the_state(session_rng):
    """With Mersenne-Twister and mc.cores = 2, R's forked workers seed themselves (not
    reproducible) and the caller's state does not move: runif(2) after set.seed(1) and
    fa.parallel is R's 0.2655087 0.3721239."""
    set_seed(1, kind="Mersenne-Twister")
    values = _fa_parallel.parallel_values(n_obs=50, n_variables=4, n_iter=4, mc_cores=2)
    assert values.shape == (4, 8) and np.isfinite(values).all()
    np.testing.assert_allclose(get_rng().runif(2), [0.2655086631421, 0.37212389963679], rtol=0,
                               atol=1e-13)
    with pytest.raises(ValueError, match="'mc.cores' must be >= 1"):
        _fa_parallel.parallel_values(n_obs=50, n_variables=4, n_iter=4, mc_cores=0)


def test_compute_parallel_analysis_n_iter_as_r(check_models, session_rng):
    """R runs 1:n_iter data sets: n_iter = 2.7 is two (rwf after set.seed(1), mc.cores = 1, on the
    E items' one-factor model), 0, 0.5 and -0.5 stop in matrix(), -1 in vector()."""
    model = check_models["one"]
    set_seed(1)
    result = glm_efa.compute_parallel_analysis(model=model, n_iter=2.7)
    np.testing.assert_allclose(result["eigenvalues"]["pc_random"],
                               [1.189588132529895, 1.113118621138537, 0.986147248593188,
                                0.968512761663914, 0.872140253525979], rtol=0, atol=1e-13)
    np.testing.assert_allclose(get_rng().runif(1), [0.0647124934475869], rtol=0, atol=1e-15)
    for n_iter in [0, 0.5, -0.5]:  # R's messages (rwf 24/12)
        with pytest.raises(ValueError, match="data is too long"):
            glm_efa.compute_parallel_analysis(model=model, n_iter=n_iter)
    with pytest.raises(ValueError, match="invalid 'length' argument"):
        glm_efa.compute_parallel_analysis(model=model, n_iter=-1)


def test_compute_parallel_analysis_n_iter_0_draws_first_as_r(session_rng):
    """rwf::compute_parallel_analysis(psych::fa(mtcars, 2), n_iter) after set.seed(1) and
    options(mc.cores = 1): 1:n_iter makes psych draw two data sets (n_iter 0 and -0.5) or one (0.5)
    before matrix() stops; runif(3) afterwards is R's (R 4.6.2)."""
    model = glm_efa.fa(_load_reference("efa_hook_data_mtcars"), nfactors=2, warnings=False)
    after_two = [0.130621740594506264, 0.161438316106796265, 0.089453159831464291]
    after_one = [0.648013445781543851, 0.073246869724243879, 0.423558418406173587]
    for n_iter, after in [(0, after_two), (-0.5, after_two), (0.5, after_one)]:
        set_seed(1)
        with pytest.raises(ValueError, match="^data is too long$"):
            glm_efa.compute_parallel_analysis(model=model, n_iter=n_iter)
        np.testing.assert_allclose(get_rng().runif(3), after, rtol=0, atol=1e-15)
    set_seed(1)
    with pytest.raises(ValueError, match="invalid 'length' argument"):
        glm_efa.compute_parallel_analysis(model=model, n_iter=-1)
    np.testing.assert_allclose(get_rng().runif(1), [0.26550866314209998], rtol=0, atol=1e-15)


def test_compute_parallel_analysis_refuses_minrank(check_models):
    """fm = "minrank" works in psych but is not ported: compute_parallel_analysis stops."""
    model = check_models["complete"]
    model.fm = "minrank"
    try:
        with pytest.raises(NotImplementedError, match="minrank"):
            glm_efa.compute_parallel_analysis(model=model, n_iter=2)
    finally:
        model.fm = "minres"


def test_alpha_factoring_of_one_factor_stops_before_the_parallel_analysis(check_data):
    """psych::fa(fm = "alpha", nfactors = 1) stops with "non-conformable arguments" on these data
    (first eigenvalues 3.1 and 3.6), so rwf never reaches compute_parallel_analysis; two factors:
    see the fm_alpha case."""
    for data in ["one", "complete"]:
        with pytest.raises(ValueError, match="non-conformable arguments"):
            glm_efa.fa(check_data[data], nfactors=1, fm="alpha", warnings=False)


def test_compute_parallel_analysis_is_repeatable_with_a_seed(check_models, session_rng):
    model = check_models["complete"]
    set_seed(7)
    first = glm_efa.compute_parallel_analysis(model=model, n_iter=5)
    set_seed(7)
    second = glm_efa.compute_parallel_analysis(model=model, n_iter=5, n_obs=model.n_obs)
    pd.testing.assert_frame_equal(first["eigenvalues"], second["eigenvalues"])
    # random eigenvalues sum to the number of items, and the 95th percentile is above their mean
    assert (first["eigenvalues"]["pc_random"].iloc[0] > 1) and first["eigenvalues"]["fa_random"].iloc[0] > 0.5


def test_plot_parallel_analysis_draws_both_solutions(check_models, session_rng):
    set_seed(1)
    parallel = glm_efa.compute_parallel_analysis(model=check_models["complete"], n_iter=5)
    p = glm_efa.plot_parallel_analysis(parallel_analysis=parallel, base_size=12, title="T")
    assert p.labels.get("title", None) == "Parallel analysis T"
    assert p.labels.get("subtitle", None) == f"suggests {parallel['factors']} factors and {parallel['components']} components"
    assert (p.labels.get("x", None), p.labels.get("y", None)) == ("factor or component", "eigenvalue")
    long = p.data
    assert len(long) == 4 * len(parallel["eigenvalues"])
    assert sorted(long["solution"].unique()) == ["components", "factors"]
    assert sorted(long["series"].unique()) == ["data", "random data (95th percentile)"]
    mine = long[(long["solution"] == "factors") & (long["series"] == "data")]["eigenvalue"].to_numpy()
    np.testing.assert_allclose(mine, parallel["eigenvalues"]["fa_observed"].to_numpy())
    p.draw()


# ------------------------------------------------------------------------------------------------
# report_efa on models with the rotations and score methods hooked into fa() on 24/12
# (make_reference.R, "EFA FA HOOK 2026-12-24"): the call sheet's scores column and the weights title
# are psych's model$method, the score adequacy is model$R2 (Grice's with grice=True), and
# scores = "none" leaves no weights key, as in rwf
# ------------------------------------------------------------------------------------------------
def _hook_report_model(case):
    import contextlib
    import io
    import warnings
    from pwf import _efa
    df = _load_reference("lavaan_data")[ITEMS]
    tg = _load_reference("efa_hook_long").query("case == 'target_test_3'").sort_values("row")
    tg = tg[["V1", "V2", "V3"]].to_numpy(dtype=float)
    harman = _load_reference("efa_hook_data_harman")
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        if case == "bifactor_tenberge":
            return _efa.fa(df, 3, rotate="bifactor", n_rotations=1, scores="tenBerge"), df
        if case == "targetq_bartlett_grice":
            return _efa.fa(df, 3, rotate="targetQ", target=tg, n_rotations=1, scores="Bartlett",
                           grice=True), df
        if case == "cluster_anderson":
            return _efa.fa(harman, 3, rotate="cluster", n_obs=145, scores="Anderson"), harman
        return _efa.fa(df, 2, scores="none", n_rotations=1), df


def _quiet_report(model, df, **kwargs):
    import contextlib
    import io
    import warnings
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        return glm_efa.report_efa(model, df, **kwargs)


HOOK_REPORTS = ["bifactor_tenberge", "targetq_bartlett_grice", "cluster_anderson", "none"]


@pytest.mark.parametrize("case", HOOK_REPORTS)
def test_report_efa_hook_models_match_rwf(case):
    na = {"keep_default_na": False, "na_values": ["NA"]}
    model, df = _hook_report_model(case)
    report = _quiet_report(model, df)
    keys = _load_reference(f"efa_hook_report_{case}_keys", **na)
    assert list(report) == keys["key"].tolist()
    assert [report[k] is None for k in report] == keys["is_null"].tolist()
    call = _load_reference(f"efa_hook_report_{case}_call", **na)
    if case == "cluster_anderson":  # R's data is hk_data$harman
        call, got_call = call.drop(columns="call"), report["call"].drop(columns="call")
    else:
        got_call = report["call"]
    assert_matches_reference(got_call, call)
    adequacy = _load_reference(f"efa_hook_report_{case}_score_adequacy", **na)
    assert_matches_reference(report["score_adequacy"], adequacy, atol=1e-8)
    for part in ("loadings", "item_checks", "reliability", "residual_stats"):
        assert_matches_reference(report[part].reset_index(drop=True),
                                 _load_reference(f"efa_hook_report_{case}_{part}", **na), atol=1e-8)
    if case == "none":
        assert "weights" not in report and model.weights is None
    else:
        np.testing.assert_allclose(by_position(report["weights"]),
                                   by_position(_load_reference(f"efa_hook_report_{case}_weights")),
                                   atol=1e-8)


@pytest.mark.parametrize("case", ["targetq_bartlett_grice", "none"])
def test_report_efa_hook_workbooks_match_rwf(case, tmp_path):
    """The weights sheet's title names psych's score method (an empty weights sheet for
    scores = "none"); the parallel analysis sheet holds random numbers and is left out."""
    from conftest import REFERENCE_DIR, xlsx_summary
    model, df = _hook_report_model(case)
    file = tmp_path / case
    _quiet_report(model, df, file=str(file))
    mine = xlsx_summary(f"{file}.xlsx")
    expected = xlsx_summary(REFERENCE_DIR / f"efa_hook_report_{case}.xlsx")
    assert list(mine) == list(expected)
    for name in expected:
        if name == "parallel analysis":
            continue
        got, want = mine[name], expected[name]
        assert got["comments"] == want["comments"], name
        for ref in set(got["cells"]) | set(want["cells"]):
            a = got["cells"].get(ref, {"value": None})
            b = want["cells"].get(ref, {"value": None})
            if a["value"] in (None, "") and b["value"] in (None, ""):
                continue
            if isinstance(a["value"], float) and isinstance(b["value"], float):
                assert np.isclose(a["value"], b["value"], rtol=1e-7, atol=1e-9), \
                    (name, ref, a["value"], b["value"])
            else:
                assert a["value"] == b["value"], (name, ref, a["value"], b["value"])
