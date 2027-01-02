"""
psych::principal and psych::fa on correlation and covariance matrices against psych itself (make_reference.R,
"EFA PRINCIPAL AND MATRIX INPUT 2026-12-21"), and rwf's EFA functions on such models: model_loadings,
compute_item_checks, compute_factor_reliability, compute_residual_stats, compute_parallel_analysis and report_efa
(its tables, its result keys, its call text and its Excel files).

psych rotates from one start here (n.rotations = 1), and so do the tests; principal() has no random starts by
default. The numbers agree to about 1e-13, so the tolerance is 1e-8.
"""
import contextlib
import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from conftest import REFERENCE_DIR, _load_reference, xlsx_summary
from pwf import _efa, glm_efa

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
ATOL = 1e-8
COLUMNS_FILE = REFERENCE_DIR / "principal_columns.csv"
KEYS = pd.read_csv(COLUMNS_FILE)["model"].tolist() if COLUMNS_FILE.exists() else []
NA = {"keep_default_na": False, "na_values": ["NA"]}


@pytest.fixture(scope="module")
def inputs():
    complete = _load_reference("lavaan_data")[ITEMS]
    missing = _load_reference("lavaan_fiml_data")
    return {"complete": complete, "missing": missing, "cor": complete.corr(), "corN": complete.corr(),
            "cov": complete.cov(), "covN": complete.cov(), "corN_missing": missing.corr()}


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _build(key, inputs):
    """The pwf model of a key of make_reference.R: kind|input|nfactors|rotate (principal) or |fm|rotate (fa)."""
    parts = key.split("|")
    n_obs = {"corN": 500, "covN": 500, "corN_missing": 300}.get(parts[1])
    if parts[0] == "principal":
        kwargs = {"n_obs": n_obs} if n_obs else {}
        rotate = parts[3] if len(parts) > 3 else "varimax"
        if len(parts) > 4 and parts[4] == "noscores":
            kwargs["scores"] = False
        if len(parts) > 4 and parts[4] == "structure":
            kwargs["oblique_scores"] = False
        return _quiet(_efa.principal, inputs[parts[1]], nfactors=int(parts[2]), rotate=rotate, **kwargs)
    kwargs = {"n_obs": n_obs} if n_obs else {}
    if len(parts) <= 4:  # the references with the default rotation were fitted with oblique.scores = TRUE
        kwargs["oblique_scores"] = parts[1] != "corN_missing"
    rotate = parts[4] if len(parts) > 4 else "oblimin"
    # make_reference.R fits these with n.rotations = 1
    return _quiet(_efa.fa, inputs[parts[1]], nfactors=int(parts[2]), fm=parts[3], rotate=rotate, n_rotations=1,
                  **kwargs)


def _parts(model):
    return {"loadings": model.loadings, "Structure": model.Structure, "Phi": model.Phi, "weights": model.weights,
            "Vaccounted": model.Vaccounted, "communality": model.communality, "uniquenesses": model.uniquenesses,
            "complexity": model.complexity, "values": model.values, "e.values": model.e_values,
            "residual": model.residual, "scores": model.scores, "model": model.model,
            "R2": _efa.score_adequacy(model.loadings.to_numpy(), None if model.Phi is None else model.Phi.to_numpy(),
                                      principal_components=model.fm is None),
            "r": model.r}


STATS = {"rms": "rms", "crms": "crms", "TLI": "TLI", "CFI": "CFI", "STATISTIC": "STATISTIC", "dof": "dof",
         "objective": "objective", "BIC": "BIC", "SABIC": "SABIC", "EBIC": "EBIC", "ESABIC": "ESABIC", "fit": "fit",
         "fit.off": "fit_off", "null.chisq": "null_chisq", "null.dof": "null_dof", "null.model": "null_model",
         "n.obs": "n_obs", "nh": "nh", "chi": "chi", "EPVAL": "EPVAL", "PVAL": "PVAL"}
STAT_NAMES = ["rms", "crms", "lower", "upper", "TLI", "CFI", "STATISTIC", "dof", "objective", "BIC", "SABIC", "EBIC",
              "ESABIC", "fit", "fit.off", "null.chisq", "null.dof", "null.model", "n.obs", "nh", "chi", "EPVAL", "PVAL",
              "RMSEA"]


@pytest.fixture(scope="module")
def long_reference():
    return _load_reference("principal_long")


@pytest.mark.parametrize("key", KEYS)
def test_models_match_psych(key, inputs, long_reference, reference):
    model = _build(key, inputs)
    block = long_reference[long_reference["model"] == key]
    mine = _parts(model)
    for part, rows in block.groupby("part", sort=False):
        if part in ("stats", "present"):
            continue
        assert mine[part] is not None, f"{key}: psych has {part}, pwf has none"
        expected = np.full((rows["row"].max(), rows["column"].max()), np.nan)
        expected[rows["row"] - 1, rows["column"] - 1] = rows["value"]
        got = np.asarray(mine[part], dtype=float)
        got = got.reshape(got.shape[0], -1) if got.ndim > 1 else got.reshape(-1, 1)
        assert got.shape == expected.shape, (key, part)
        np.testing.assert_allclose(got, expected, atol=ATOL, equal_nan=True, err_msg=f"{key} {part}")
    # what psych leaves NULL pwf leaves None (and the reverse)
    for part in ["Phi", "model", "e.values"]:
        assert (mine[part] is not None) == (part in set(block["part"])), (key, part)
    # scores only for raw data (and not with scores = FALSE); the file keeps the scores of a few models and r of the
    # covariance inputs
    parts = key.split("|")
    assert (model.scores is None) == (parts[1] not in ("complete", "missing") or parts[-1] == "noscores"), key
    statistics = block[block["part"] == "stats"].set_index("row")["value"]
    present = block[block["part"] == "present"].set_index("row")["value"]
    for i, name in enumerate(STAT_NAMES, start=1):
        if name in ("lower", "upper", "RMSEA"):
            value = None if model.RMSEA is None else model.RMSEA[name]
        else:
            value = getattr(model, STATS[name])
        assert (value is not None) == bool(present[i]), (key, name)
        if value is not None:
            np.testing.assert_allclose(float(value), statistics[i], atol=ATOL, rtol=1e-8, equal_nan=True,
                                       err_msg=f"{key} {name}")
    names = reference("principal_columns", **NA).set_index("model").loc[key]
    assert ",".join(model.loadings.columns) == names["columns"]
    assert model.rotation == names["rotation"] and model.factors == names["factors"]
    assert (model.fm is None) == pd.isna(names["fm"]) and (model.fm is None or model.fm == names["fm"])


# ------------------------------------------------------------------------------------------------------
# rwf's EFA functions on the models
# ------------------------------------------------------------------------------------------------------
CASES = {
    "fa_cor": ("fa|cor|2|minres", "cor"), "fa_corN": ("fa|corN|2|minres", "cor"), "fa_covN": ("fa|covN|2|ml", "cov"),
    "fa_cov_pa": ("fa|cov|2|pa", "cov"), "fa_corN_one": ("fa|corN|1|minres", "cor"),
    "fa_corN_varimax": ("fa|corN|2|minres|varimax", "cor"), "fa_corN_none": ("fa|corN|2|minres|none", "cor"),
    "fa_corN_missing": ("fa|corN_missing|2|ml", "corN_missing"),
    "principal_raw": ("principal|complete|2|varimax", "complete"),
    "principal_raw_oblimin": ("principal|complete|2|oblimin", "complete"),
    "principal_raw_one": ("principal|complete|1|varimax", "complete"),
    "principal_missing": ("principal|missing|2|promax", "missing"),
    "principal_cor": ("principal|cor|2|varimax", "cor"), "principal_corN": ("principal|corN|2|oblimin", "cor"),
    "principal_cov": ("principal|cov|2|varimax", "cov")}

FUNCTIONS = {
    "model_loadings_default": lambda m: glm_efa.model_loadings(m),
    "model_loadings_cut": lambda m: glm_efa.model_loadings(m, cut=0.3, matrix_type="all", sort=False),
    "item_checks_items": lambda m: glm_efa.compute_item_checks(m)["items"].rename_axis("item").reset_index(),
    "item_checks_pairs": lambda m: glm_efa.compute_item_checks(m, cut=0.4)["residual_pairs"],
    "item_checks_cut": lambda m: pd.DataFrame({"cut": [glm_efa.compute_item_checks(m, cut=None)["cut"]]}),
    "reliability": lambda m: glm_efa.compute_factor_reliability(m, cut=0.4),
    "reliability_default": lambda m: glm_efa.compute_factor_reliability(m),
    "residual_stats": lambda m: glm_efa.compute_residual_stats(m),
    "parallel_default": lambda m: _parallel(m),
}


def _parallel(model):
    # no seed: only the observed eigenvalues are compared, which use no random numbers
    return glm_efa.compute_parallel_analysis(model, n_iter=5)["eigenvalues"][["number", "fa_observed", "pc_observed"]]


def assert_frame_close(got, expected, atol=ATOL, label=""):
    assert list(got.columns) == list(expected.columns), label
    assert len(got) == len(expected), label
    for column in expected.columns:
        want, have = expected[column], got[column].reset_index(drop=True)
        if pd.api.types.is_bool_dtype(want) and not have.isna().any():
            assert have.astype(bool).tolist() == want.tolist(), (label, column)
        elif pd.api.types.is_numeric_dtype(want) and not pd.api.types.is_bool_dtype(want):
            np.testing.assert_allclose(pd.to_numeric(have).to_numpy(float), want.to_numpy(float), atol=atol,
                                       rtol=1e-8, equal_nan=True, err_msg=f"{label} {column}")
        else:
            assert have.astype(str).replace({"nan": "NA", "<NA>": "NA", "True": "TRUE", "False": "FALSE"}).tolist() == \
                want.astype(str).replace({"nan": "NA", "True": "TRUE", "False": "FALSE"}).tolist(), (label, column)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("function", list(FUNCTIONS))
def test_functions_match_rwf(case, function, inputs, reference):
    key, source = CASES[case]
    model = _build(key, inputs)
    errors = reference("efa_matrix_errors", **NA)
    expected_error = errors[(errors["case"] == case) & (errors["what"] == function)]
    if len(expected_error):
        # a model without a number of cases stops with rwf's message
        with pytest.raises(ValueError) as caught:
            _quiet(FUNCTIONS[function], model)
        assert str(caught.value) == expected_error["message"].iloc[0]
        return
    got = _quiet(FUNCTIONS[function], model)
    expected = reference(f"efa_matrix_{case}_{function}", **NA)
    if function.startswith("parallel"):  # the random eigenvalues are not compared; the data's are
        got, expected = got.copy(), expected.copy()
    assert_frame_close(got, expected, label=f"{case} {function}")


REPORT_PARTS = ["residual_stats", "determinant_test", "bartlett_test", "kmo_test", "loadings", "correlations",
                "fit_index", "residual_pairs", "item_checks", "communalities", "eigenvalues", "sample_size",
                "reliability", "score_adequacy", "weights", "call"]


@pytest.mark.parametrize("case", list(CASES))
def test_report_efa_matches_rwf(case, inputs, reference):
    key, source = CASES[case]
    model = _build(key, inputs)
    errors = reference("efa_matrix_errors", **NA)
    warned = errors[(errors["case"] == case) & (errors["what"] == "report_efa warning")]
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("always")
        report = glm_efa.report_efa(model, inputs[source])
    messages = [str(w.message) for w in caught if "parallel" in str(w.message)]
    # rwf warns that a matrix of unknown size gets no parallel analysis
    assert messages == warned["message"].tolist()
    keys = reference("efa_matrix_report_keys", **NA)
    keys = keys[keys["case"] == case]
    assert list(report) == keys["key"].tolist()
    assert [report[k] is None for k in report] == keys["is_null"].tolist()
    for part in REPORT_PARTS:
        expected = reference(f"efa_matrix_{case}_report_{part}", **NA) if (REFERENCE_DIR / f"efa_matrix_{case}_report_{part}.csv").exists() else None
        if expected is None:
            assert part not in report or report[part] is None
            continue
        got = report[part]
        got = got.reset_index(drop=True) if part not in ("correlations",) else got.reset_index(drop=True)
        if part == "call":
            got, expected = got.drop(columns="call"), expected.drop(columns="call")
        if part == "weights":
            got = got.reset_index(drop=True)
        assert_frame_close(got, expected, label=f"{case} {part}")
    assert list(report["plots"]) == reference(f"efa_matrix_{case}_report_plots")["plot"].tolist()




def _call_texts(inputs):
    df = inputs["complete"]
    cor_matrix = inputs["cor"]
    return [
        _efa.fa(df, nfactors=2),
        _efa.fa(df, nfactors=2, rotate="varimax", fm="ml", oblique_scores=True),
        _efa.fa(df, 3, fm="pa", rotate="promax", oblique_scores=True, min_err=1e-04, max_iter=100),
        _efa.fa(cor_matrix, nfactors=2, n_obs=500, fm="ols"),
        _efa.fa(df, 1),
        _efa.principal(df, nfactors=2, rotate="promax"),
        _efa.principal(cor_matrix, 2, n_obs=500, scores=False, oblique_scores=False)]


def test_call_text_is_psychs_deparsed_call(inputs, reference):
    """The call sheet shows what call_to_string(model$Call) shows in rwf: match.call() deparsed (its line breaks
    included), spaces removed; the data is named as in the calling code."""
    from pwf.functions_strings import call_to_string
    expected = reference("efa_call_text")["call"].tolist()
    models = _quiet(_call_texts, inputs)
    assert [call_to_string(m) for m in models] == expected


# ------------------------------------------------------------------------------------------------------
# the Excel files
# ------------------------------------------------------------------------------------------------------
XLSX_CASES = {
    "fa_2": lambda i: (_quiet(_efa.fa, i["complete"], nfactors=2, oblique_scores=False, n_rotations=1), i["complete"],
                       True),
    "fa_3_promax": lambda i: (_quiet(_efa.fa, i["complete"], nfactors=3, rotate="promax", fm="ml"), i["complete"], False),
    "fa_1": lambda i: (_quiet(_efa.fa, i["complete"], nfactors=1), i["complete"], False),
    "fa_2_varimax": lambda i: (_quiet(_efa.fa, i["missing"], nfactors=2, rotate="varimax"), i["missing"], False),
    "fa_corN": lambda i: (_build("fa|corN|2|minres", i), i["cor"], False),
    "fa_cor": lambda i: (_build("fa|cor|2|minres", i), i["cor"], False),
    "principal_raw": lambda i: (_build("principal|complete|2|varimax", i), i["complete"], True),
    "principal_oblimin": lambda i: (_build("principal|complete|2|oblimin", i), i["complete"], False)}


@pytest.mark.parametrize("case", list(XLSX_CASES))
def test_report_efa_workbook_matches_rwf(case, inputs, tmp_path):
    """Sheets, comments, number formats, fills and every conditional format (the green-white-purple colour scales
    of the correlations and the loadings among them) as in the xlsx file of rwf's report_efa. The parallel
    analysis sheet holds random numbers and its comment the numbers of factors they suggest: its cells and comments
    are left out."""
    model, data, scores = XLSX_CASES[case](inputs)
    file = tmp_path / case
    _quiet(glm_efa.report_efa, model, data, file=str(file), scores=scores)
    mine = xlsx_summary(f"{file}.xlsx")
    expected = xlsx_summary(REFERENCE_DIR / f"efa_report_{case}.xlsx")
    assert list(mine) == list(expected)
    for name in expected:
        got, want = mine[name], expected[name]
        assert got["pane"] == want["pane"], name
        assert got["conditional"] == want["conditional"], name
        if name == "parallel analysis":
            continue
        if name == "call":
            # the R script named its data pm_data$complete and used other arguments; the call text itself is
            # pinned by test_call_text_is_psychs_deparsed_call
            continue
        assert got["comments"] == want["comments"], name
        for ref in set(got["cells"]) | set(want["cells"]):
            a = got["cells"].get(ref, {"value": None})
            b = want["cells"].get(ref, {"value": None})
            if a["value"] in (None, "") and b["value"] in (None, ""):
                continue
            if isinstance(a["value"], float) and isinstance(b["value"], float):
                assert np.isclose(a["value"], b["value"], rtol=1e-7, atol=1e-9), (name, ref, a["value"], b["value"])
            else:
                assert a["value"] == b["value"], (name, ref, a["value"], b["value"])
            assert {k: a.get(k) for k in ("format", "fill", "border", "font")} == \
                {k: b.get(k) for k in ("format", "fill", "border", "font")}, (name, ref)


# ------------------------------------------------------------------------------------------------------
# plot_loadings: a loading above 1
# ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("matrix_type", ["pattern", "structure"])
def test_plot_loadings_axis_stretches_to_a_loading_above_one(matrix_type, inputs, reference):
    """rwf: lims(y = c(0, max(1, abs(loading)))), the value axis of the flipped bars runs to the largest loading."""
    model = _quiet(_efa.fa, inputs["complete"], nfactors=2, oblique_scores=False, n_rotations=1)
    model.loadings.iloc[0, 0] = 1.23
    model.Structure.iloc[0, 0] = 1.23
    plot = glm_efa.plot_loadings(model, matrix_type=matrix_type, print_plot=False)["plot_barplot"]
    plot.draw()
    expected = reference(f"efa_heywood_axis_{matrix_type}").iloc[0]
    np.testing.assert_allclose(plot.layout.panel_params[0].x.range, [expected["min"], expected["max"]], atol=1e-9)
    assert float(plot.data["AbsLoading"].max()) == expected["largest"] == 1.23
    # an ordinary model keeps the axis from 0 to 1
    ordinary = glm_efa.plot_loadings(_quiet(_efa.fa, inputs["complete"], nfactors=2), matrix_type="pattern",
                                     print_plot=False)["plot_barplot"]
    ordinary.draw()
    np.testing.assert_allclose(ordinary.layout.panel_params[0].x.range, [-0.05, 1.05], atol=1e-12)
    heywood = reference("efa_heywood_loadings", **NA)
    assert_frame_close(glm_efa.model_loadings(model, cut=0, matrix_type="all"), heywood, atol=1e-8, label="heywood")


def test_plot_loadings_print_plot_shows_the_plots(inputs, shown, capsys):
    """print_plot = TRUE (rwf's default) shows the correlations beside the loadings, then the bars; with FALSE
    no figure stays open either, which a notebook would show at the end of the cell."""
    model = _quiet(_efa.fa, inputs["complete"], nfactors=2)
    plots = glm_efa.plot_loadings(model, matrix_type="structure", print_plot=True)
    assert set(plots) == {"correlation_loadings", "plot_barplot"}
    assert shown == ["figures", plots["plot_barplot"]]
    open_figures = plt.get_fignums()
    glm_efa.plot_loadings(model, matrix_type="structure", print_plot=False)
    assert len(shown) == 2 and plt.get_fignums() == open_figures
    assert capsys.readouterr().out == ""


# ------------------------------------------------------------------------------------------------------
# the rest of the behaviour: matrices, n_obs, harmonic n, and what is not ported
# ------------------------------------------------------------------------------------------------------
def test_a_matrix_without_n_obs_has_no_number_of_cases(inputs):
    model = _quiet(_efa.fa, inputs["cor"], nfactors=2)
    assert np.isnan(model.n_obs) and model.np_obs is None and model.scores is None
    assert model.RMSEA is None and model.STATISTIC is None and model.TLI is None and model.CFI is None
    assert model.BIC is None and model.SABIC is None and np.isnan(model.PVAL) and np.isnan(model.EBIC)
    # 10 variables would have given the cut .75 (the table's row for 10 cases) before
    with pytest.raises(ValueError, match="the model has no number of observations: give cut"):
        glm_efa.model_loadings(model)
    with pytest.raises(ValueError, match="the model has no number of observations: give cut"):
        glm_efa.compute_item_checks(model)
    with pytest.raises(ValueError, match="the model has no number of observations: give cut"):
        glm_efa.compute_factor_reliability(model)
    with pytest.raises(ValueError, match="give n_obs"):
        glm_efa.compute_parallel_analysis(model)
    assert glm_efa.model_loadings(model, cut=.3).shape[0] == 10
    assert _quiet(_efa.fa, inputs["cor"], nfactors=2, n_obs=500).n_obs == 500
    # raw data count their rows, whatever n_obs says (psych overwrites it)
    assert _quiet(_efa.fa, inputs["complete"], nfactors=2, n_obs=7).n_obs == len(inputs["complete"])


def test_psychs_test_for_a_matrix(inputs):
    assert _efa.is_matrix_input(inputs["cor"]) and _efa.is_matrix_input(inputs["cov"].to_numpy())
    assert not _efa.is_matrix_input(inputs["complete"])
    assert not _efa.is_matrix_input(inputs["complete"].iloc[:, :5].iloc[:6])
    assert _efa.is_correlation(inputs["cor"]) and not _efa.is_correlation(inputs["cov"])
    assert not _efa.is_correlation(np.array([[1.0, 1.5], [1.5, 1.0]]))
    # an array has no variable names: V1, V2, ...
    assert list(_quiet(_efa.fa, inputs["cor"].to_numpy(), nfactors=1).loadings.index)[:2] == ["V1", "V2"]


def test_harmonic_n_is_n_for_complete_data(inputs):
    """psych's harmonic.mean (R's mean of the inverses) gives 30 for thirty cases, scipy's hmean 29.99999999999999."""
    np.testing.assert_array_equal([_efa.r_harmonic_mean(np.full(25, n)) for n in (30, 49, 350, 2800)],
                                  [30, 49.000000000000007, 350, 2800])
    for n in (30, 350):
        data = inputs["complete"].iloc[:n]
        model = _quiet(_efa.fa, data, nfactors=1)
        assert model.nh == n
        sample_size = glm_efa.report_efa(model, data)["sample_size"]
        assert sample_size["harmonic_n"].iloc[0] == sample_size["n"].iloc[0] == n


def test_harmonic_n_cell_is_formatted_as_the_n_cell(inputs, tmp_path):
    data = inputs["complete"].iloc[:30]
    _quiet(glm_efa.report_efa, _quiet(_efa.fa, data, nfactors=1), data, file=str(tmp_path / "r"))
    cells = xlsx_summary(tmp_path / "r.xlsx")["sample size"]["cells"]
    assert cells["B2"]["value"] == cells["D2"]["value"] == 30 and cells["B2"]["format"] == cells["D2"]["format"]


def test_report_efa_drops_the_keys_r_drops(inputs):
    """rwf's result[[name]] <- NULL removes the key: no factor_correlations for uncorrelated factors (an orthogonal
    rotation, rotate = none, one factor) and no parallel_analysis when it could not be run."""
    data = inputs["complete"]
    keys = {}
    for name, kwargs in {"oblique": {}, "varimax": {"rotate": "varimax"}, "none": {"rotate": "none"},
                         "one": {"nfactors": 1}}.items():
        model = _quiet(_efa.fa, data, **{"nfactors": 2, **kwargs})
        keys[name] = list(_quiet(glm_efa.report_efa, model, data))
    assert "factor_correlations" in keys["oblique"] and "parallel_analysis" in keys["oblique"]
    for name in ("varimax", "none", "one"):
        assert "factor_correlations" not in keys[name] and "parallel_analysis" in keys[name]
    assert keys["oblique"].index("loadings") + 1 == keys["oblique"].index("factor_correlations")
    # the parallel analysis title says how to repeat the random data in pwf
    import inspect
    assert "call pwf.set_seed() before report_efa()" in inspect.getsource(glm_efa.report_efa)


def test_principal_messages_and_limits(inputs):
    with contextlib.redirect_stderr(io.StringIO()) as stderr:
        unrotated = _efa.principal(inputs["complete"], nfactors=2, rotate="Varimax")  # psych: not rotated
    assert "Specified rotation not found, rotate='none' used" in stderr.getvalue()
    assert list(unrotated.loadings.columns) == ["PC1", "PC2"] and unrotated.rotation == "Varimax"
    # bifactor is ported; with 2 components psych stops ("non-numeric matrix extent")
    with pytest.raises(ValueError, match="at least 3 factors"):
        _efa.principal(inputs["complete"], nfactors=2, rotate="bifactor")
    with pytest.raises(ValueError, match="missing values"):
        _efa.principal(inputs["complete"].assign(E1=np.nan), nfactors=1)
    with pytest.raises(ValueError, match="missing values"):
        _efa.fa(inputs["complete"].assign(E1=np.nan), nfactors=1)
    # nfactors = 0 means every component
    assert _efa.principal(inputs["complete"], nfactors=0).factors == 10


def test_principal_rotations_the_module_docstring_lists(inputs):
    """_efa's module docstring: psych::principal (2.6.9) does not know rotate = "target" or
    "TargetQ" (R: the message, PC1 and PC2 as with "none"); its placeholders raise. The other
    rotations of _gparotation.py are compared with psych in test_efa_random_starts.py."""
    data = inputs["complete"]
    unrotated = _efa.principal(data, nfactors=2, rotate="none")
    for rotate in ("target", "TargetQ"):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            model = _efa.principal(data, nfactors=2, rotate=rotate)
        assert "Specified rotation not found, rotate='none' used" in stderr.getvalue()
        assert model.rotation == rotate and list(model.loadings.columns) == ["PC1", "PC2"]
        np.testing.assert_array_equal(model.loadings.to_numpy(), unrotated.loadings.to_numpy())
    for rotate in ("specialT", "specialQ"):
        with pytest.raises(NotImplementedError, match=rotate):
            _efa.principal(data, nfactors=2, rotate=rotate)


PRINCIPAL_HOOK = {"test_varimax": ("test", 2, "varimax"), "test_promax": ("test", 3, "promax"),
                  "test_oblimin": ("test", 2, "oblimin"), "test_none": ("test", 2, "none"),
                  "test_one": ("test", 1, "varimax"),
                  "mtcars_quartimax": ("mtcars", 3, "quartimax"),
                  "harman_geominQ": ("harman", 3, "geominQ"), "bfi_Promax": ("bfi", 4, "Promax"),
                  "harman_Varimax": ("harman", 2, "Varimax")}


@pytest.mark.parametrize("case", list(PRINCIPAL_HOOK))
def test_principal_rot_mat_and_r_scores_match_psych(case, inputs):
    """psych::principal keeps rot.mat (before its ordering and sign flip; NULL without a
    rotation) and factor.stats' r.scores (make_reference.R, "EFA FA HOOK 2026-12-24")."""
    name, nfactors, rotate = PRINCIPAL_HOOK[case]
    data = inputs["complete"] if name == "test" else _load_reference(f"efa_hook_data_{name}")
    kwargs = {"n_obs": 145} if name == "harman" else {}
    model = _quiet(_efa.principal, data, nfactors=nfactors, rotate=rotate, **kwargs)
    expected = _load_reference("efa_hook_principal").query("case == @case")
    columns = ["V1", "V2", "V3", "V4"][:nfactors]
    blocks = {b: part.sort_values("row")[columns].to_numpy(dtype=float)
              for b, part in expected.groupby("block")}
    if "rot_mat" in blocks:
        np.testing.assert_allclose(model.rot_mat, blocks["rot_mat"], atol=ATOL)
    else:
        assert model.rot_mat is None
    np.testing.assert_allclose(model.r_scores.to_numpy(), blocks["r_scores"], atol=ATOL)


# small_principal_errors of make_reference.R: R's errors ("" for none) of psych::principal(x, 2,
# scores = value) for raw data and for its correlation matrix, and of principal(x, 2, rotate,
# oblique.scores = value)
SMALL_VALUES = {"foo": "foo", "TRUE": "TRUE", "yes": "yes", "NA": pd.NA, "NaN": np.nan,
                "c(TRUE, FALSE)": [True, False], "1": 1, "0": 0, "2.5": 2.5, "logical(0)": [],
                "NULL": None}


def _principal_error(*args, **kwargs):
    try:
        _quiet(_efa.principal, *args, **kwargs)
    except ValueError as error:
        return str(error)
    return ""


@pytest.mark.parametrize("label", list(SMALL_VALUES))
def test_principal_checks_scores_and_oblique_scores_as_psych(label):
    """psych tests scores with if (scores) for raw data and then scores && raw, and oblique.scores
    with !is.null(Phi) && oblique.scores: R's errors for values these do not take."""
    expected = _load_reference("small_principal_errors", keep_default_na=False)
    expected = expected.set_index("value").loc[label]
    x = _load_reference("infert")[["age", "parity", "induced", "case", "spontaneous"]]
    value = SMALL_VALUES[label]
    assert _principal_error(x, nfactors=2, scores=value) == expected["scores_raw"]
    assert _principal_error(x.corr(), nfactors=2, scores=value) == expected["scores_matrix"]
    for rotate in ("oblimin", "varimax"):
        error = _principal_error(x, nfactors=2, rotate=rotate, oblique_scores=value)
        assert error == expected[f"oblique_{rotate}"], rotate


# small_principal_arguments of make_reference.R: R's errors ("" for none) of psych::principal(x,
# nfactors = 1 or 2, ...) for values of rotate and nfactors that its if () tests do not take
SMALL_ARGUMENTS = {"rotate_NULL": {"rotate": None}, "rotate_NA": {"rotate": pd.NA},
                   "rotate_two": {"rotate": ["varimax", "none"]}, "rotate_foo": {"rotate": "foo"},
                   "rotate_empty": {"rotate": []}, "nfactors_NULL": {"nfactors": None},
                   "nfactors_NA": {"nfactors": pd.NA}, "nfactors_two": {"nfactors": [2, 3]},
                   "nfactors_6": {"nfactors": 6}, "nfactors_0": {"nfactors": 0},
                   "nfactors_TRUE": {"nfactors": True}}


@pytest.mark.parametrize("case", list(SMALL_ARGUMENTS))
def test_principal_checks_rotate_and_nfactors_as_psych(case):
    expected = _load_reference("small_principal_arguments", keep_default_na=False)
    expected = expected.set_index("case").loc[case]
    x = _load_reference("infert")[["age", "parity", "induced", "case", "spontaneous"]]
    for nfactors in (1, 2):
        arguments = {"nfactors": nfactors, **SMALL_ARGUMENTS[case]}
        assert _principal_error(x, **arguments) == expected[f"nfactors_{nfactors}"], nfactors


def test_principal_takes_r_numbers_for_nfactors():
    """R's numbers are doubles and TRUE is 1: principal(x, 2.0) is principal(x, 2)."""
    x = _load_reference("infert")[["age", "parity", "induced", "case", "spontaneous"]]
    for value, same in ((2.0, 2), (True, 1), (np.float64(3), 3)):
        got, expected = (_quiet(_efa.principal, x, nfactors=v) for v in (value, same))
        pd.testing.assert_frame_equal(got.loadings, expected.loadings)


# small2_principal_n_obs of make_reference.R: R's errors ("" for none) of psych::principal(r, 2,
# n.obs = value) for a correlation matrix (psych's factor.stats reads n.obs), the n.obs it keeps,
# and the errors for raw data (n.obs is replaced by the number of rows) and with
# oblique.scores = "foo" (n.obs is read first)
SMALL2_N_OBS = {"100_text": "100", "foo": "foo", "c(NA, 100)": [pd.NA, 100],
                "c(100, NA)": [100, pd.NA], "TRUE": True, "NA": pd.NA, "NaN": np.nan, "-3": -3,
                "list(100)": {"a": 100}, "100L": 100, "numeric(0)": [], "c(a, b)": ["a", "b"],
                "list(100, 200)": {"a": 100, "b": 200}, "c(100)": [100]}


@pytest.mark.parametrize("label", list(SMALL2_N_OBS))
def test_principal_checks_n_obs_as_psych(label):
    expected = _load_reference("small2_principal_n_obs", keep_default_na=False)
    expected = expected.set_index("value").loc[label]
    x = _load_reference("infert")[["age", "parity", "induced", "case", "spontaneous"]]
    value = SMALL2_N_OBS[label]
    assert _principal_error(x.corr(), nfactors=2, n_obs=value) == expected["matrix"]
    if not expected["matrix"]:
        model = _quiet(_efa.principal, x.corr(), nfactors=2, n_obs=value)
        if expected["matrix_n_obs"] == "NA":
            assert np.isnan(model.n_obs)
        else:
            assert model.n_obs == float(expected["matrix_n_obs"])
    assert _principal_error(x, nfactors=2, n_obs=value) == expected["raw"]
    error = _principal_error(x.corr(), nfactors=2, rotate="oblimin", oblique_scores="foo",
                             n_obs=value)
    assert error == expected["oblimin_foo"]


def test_factor_stats_for_small_n_obs_as_psych():
    """small2_factor_stats of make_reference.R: psych's factor.stats with n.obs of 1 or less runs
    (R's division by zero is Inf or NaN), and its chisq stays negative in RMSEA, BIC and SABIC (only
    STATISTIC is 0). principal() drops RMSEA, TLI, CFI, BIC and SABIC, as psych's, so
    _factor_stats() is called on its loadings."""
    expected = _load_reference("small2_factor_stats")
    x = _load_reference("infert")[["age", "parity", "induced", "case", "spontaneous"]]
    loadings = _quiet(_efa.principal, x.corr(), nfactors=2).loadings
    for _, row in expected.iterrows():
        model = _efa.FAResult()
        model.loadings = loadings
        values = loadings.to_numpy()
        _efa._factor_stats(model, x.corr().to_numpy(), values @ values.T, 2, row["n_obs"], None,
                           0.05)
        got = {"STATISTIC": model.STATISTIC, "PVAL": model.PVAL, "CFI": model.CFI, "TLI": model.TLI,
               "RMSEA": model.RMSEA["RMSEA"], "lower": model.RMSEA["lower"],
               "upper": model.RMSEA["upper"], "BIC": model.BIC, "SABIC": model.SABIC}
        for name, value in got.items():
            np.testing.assert_allclose(float(value), row[name], rtol=1e-6, atol=1e-12,
                                       err_msg=f"n_obs {row['n_obs']}: {name}")
