import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from conftest import _load_reference, assert_matches_reference  # noqa: E402
import pwf  # noqa: E402
from pwf import glm_sem  # noqa: E402

SEM_MODEL = "E =~ E1 + E2 + 0.8*E3 + E4; N =~ N1 + N2 + N3 + N4; A =~ A1 + A2 + A3; A ~ E + N; E1 ~~ E2"


@pytest.fixture(scope="module")
def fit():
    return glm_sem.sem(SEM_MODEL, _load_reference("lavaan_data"))


@pytest.mark.parametrize("what", ["est", "std"])
def test_inspect_matches_lavaan(fit, reference, what):
    matrices = fit.inspect(what)
    for name in ["lambda", "theta", "psi", "beta"]:
        expected = reference(f"lavaan_sem_inspect_{what}_{name}")
        np.testing.assert_allclose(matrices[name].to_numpy(), expected.to_numpy(), atol=5e-5, err_msg=name)
        assert list(matrices[name].columns) == list(expected.columns)


def test_report_cfa(fit, reference, tmp_path):
    file = str(tmp_path / "cfa")
    result = glm_sem.report_cfa(fit, file=file)
    assert set(result) == {"r_squared", "fit_indices", "parameters", "modification_indices", "sample_covariance",
                           "unstandardized_estimates", "standardized_estimates", "group", "predict", "call"}
    fit_expected = reference("lavaan_sem_fit")
    # lavaan's chi-square p values are 1 - pchisq(): exactly 0 below about 1e-16, as pwf's
    np.testing.assert_allclose(result["fit_indices"].loc[fit_expected["measure"], "fit"], fit_expected["value"],
                               rtol=1e-3, atol=1e-20)
    parameters = reference("lavaan_sem_parameters")
    r2 = parameters[parameters["op"] == "r2"].set_index("lhs")["est"]
    np.testing.assert_allclose(result["r_squared"].loc[r2.index, "r_squared"], r2, rtol=1e-4)
    assert list(result["predict"].columns[-3:]) == ["E", "N", "A"]
    assert result["predict"].shape[0] == fit.n
    for suffix in ["_diagram.pdf", ".log", ".xlsx"]:
        assert (tmp_path / f"cfa{suffix}").exists()
    sheets = list(pd.read_excel(f"{file}.xlsx", sheet_name=None))
    assert sheets == ["R_Squared", "Fit_Indices", "Parameters", "Modification_Indices", "Groups", "Sample_Covariance",
                      "Scores", "Call"]


def test_fit_measures_p_values_are_one_minus_pchisq():
    """
    lavaan's p values are 1 - pchisq(), so a tail below about 1e-16 is exactly 0; the upper tail
    (chi2.sf) gives 2.9e-83, 2.7e-226 and 1.6e-50 on this model.
    """
    data = _load_reference("lavaan_data")
    fit = glm_sem.sem("F =~ E1 + E2 + E3 + E4 + N1 + N2 + N3 + N4 + A1", data)
    measures = fit.fit_measures()
    # R: lavaan::fitMeasures(lavaan::sem("F =~ E1 + E2 + E3 + E4 + N1 + N2 + N3 + N4 + A1",
    #   data = read.csv("lavaan_data.csv")), c("pvalue", "baseline.pvalue", "rmsea.pvalue"))
    #   0 0 0 (lavaan 0.7.4)
    assert measures["pvalue"] == 0
    assert measures["baseline.pvalue"] == 0
    assert measures["rmsea.pvalue"] == 0
    # R: the same for "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4":
    #   pvalue 3.1952218648712005e-13, baseline.pvalue 0, rmsea.pvalue 0.00025613527710266482
    fit = glm_sem.sem("E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4", data)
    measures = fit.fit_measures()
    np.testing.assert_allclose(measures["pvalue"], 3.1952218648712005e-13, rtol=0, atol=3e-16)
    assert measures["baseline.pvalue"] == 0
    np.testing.assert_allclose(measures["rmsea.pvalue"], 0.00025613527710266482, rtol=1e-6)


def test_plot_cfa_keys_match_rwf(fit, reference, capsys):
    """rwf's plot_cfa skips the "eq" diagrams of a model without labels (plot_cfa_gg fails on them)."""
    plots = glm_sem.plot_cfa(fit)
    assert list(plots) == reference("plot_cfa_keys")["key"].tolist()
    assert capsys.readouterr().out.count("Skipping") == 3


def test_plot_cfa_gg_eq_needs_labels(fit):
    with pytest.raises(ValueError, match="labels"):
        glm_sem.plot_cfa_gg(fit, what="eq")


_CFA_GEOMS = {"geom_segment": "GeomSegment", "geom_label": "GeomLabel", "geom_rect": "GeomRect",
              "geom_text": "GeomText", "geom_path": "GeomCurve"}


def _assert_cfa_layers_match(p, expected):
    """plot_cfa_gg's layers as make_reference.R's plots_layer_rows(): rectangles by their centers, arcs by their ends."""
    p.draw()
    assert [_CFA_GEOMS[type(layer.geom).__name__] for layer in p.layers] == \
        expected.drop_duplicates("layer")["geom"].tolist()
    for i, layer in enumerate(p.layers, start=1):
        data, rows = layer.data, expected[expected["layer"] == i]
        if isinstance(layer.geom, glm_sem.geom_rect):
            data = pd.DataFrame({"x": (data["xmin"] + data["xmax"]) / 2, "y": (data["ymin"] + data["ymax"]) / 2})
        elif isinstance(layer.geom, glm_sem.geom_path):  # grid's curve, drawn as a path from (x, y) to (xend, yend)
            ends = data.groupby("group", sort=True)
            data = pd.DataFrame({"x": ends["x"].first(), "y": ends["y"].first(), "xend": ends["x"].last(),
                                 "yend": ends["y"].last()})
        data = data.reset_index(drop=True)
        assert len(data) == len(rows), i
        for column in ["x", "y", "xend", "yend"]:
            if rows[column].notna().any():
                np.testing.assert_allclose(data[column], rows[column], rtol=0, atol=1e-12, err_msg=f"{i} {column}")
        if rows["label"].notna().any():
            assert data["label"].astype(str).tolist() == rows["label"].astype(str).tolist(), i


@pytest.mark.parametrize("layout,what", [("tree", "std"), ("tree", "est"), ("circle", "std"), ("circle", "est")])
def test_plot_cfa_gg_matches_rwf(fit, reference, layout, what):
    """igraph's tree and circle layouts, R's merge() order of the edges, formatC labels and grid's covariance arc."""
    expected = reference(f"plot_cfa_gg_{layout}_{what}", keep_default_na=False, na_values=["NA"])
    p = glm_sem.plot_cfa_gg(fit, what=what, layout=layout)
    assert p.labels.get("title", None) == expected["title"].iloc[0]
    _assert_cfa_layers_match(p, expected)


def test_plot_cfa_gg_cross_loadings_match_rwf(reference):
    """A cross-loading indicator: R's merge() orders tied rows by lhs, factors a, b, C in R's collation."""
    model = glm_sem.cfa("b =~ E1 + E2 + E3 + N1; a =~ N1 + N2 + N3 + E3; C =~ A1 + A2 + A3",
                        _load_reference("lavaan_data"))
    expected = reference("plot_cfa_gg_cross_tree_std", keep_default_na=False, na_values=["NA"])
    _assert_cfa_layers_match(glm_sem.plot_cfa_gg(model, what="std", layout="tree"), expected)


@pytest.mark.filterwarnings("ignore:More than 20 figures have been opened")  # one plot per fit index, as in rwf
def test_simulate_cfa_fit():
    pwf.set_seed(1)  # the draws are R's, from the session generator
    sim_results, plots = glm_sem.simulate_cfa_fit(model_sim="F =~ 1*X1 + 0.8*X2 + 0.6*X3 + 0.9*X4",
                                                  model="F =~ X1 + X2 + X3 + X4", minnobs=100, maxnobs=300,
                                                  stepping=100)
    assert sim_results["observations"].tolist() == [100, 200, 300]
    assert {"chisq", "cfi", "rmsea", "srmr"} <= set(sim_results.columns)
    assert len(plots) > 0


def test_simulate_data_recovers_model():
    data = glm_sem.simulate_data("F =~ 1*X1 + 0.8*X2 + 0.6*X3 + 0.9*X4", sample_nobs=20000, seed=1)
    loadings = glm_sem.cfa("F =~ X1 + X2 + X3 + X4", data).parameter_estimates()
    loadings = loadings[loadings["op"] == "=~"].set_index("rhs")["est"]
    np.testing.assert_allclose(loadings, [1, 0.8, 0.6, 0.9], atol=0.05)


def test_report_cfa_rejects_other_models():
    with pytest.raises(TypeError):
        glm_sem.report_cfa(object())


@pytest.mark.parametrize("kind,std_lv,case", [("sem", False, "sem"), ("cfa", False, "cfa"),
                                              ("cfa", True, "cfa_std_lv")])
def test_report_cfa_call_matches_rwf(reference, capsys, kind, std_lv, case):
    # rwf's Call sheet: lavaan's fit@call deparsed (with the arguments lavaan::sem/cfa add), spaces removed;
    # the model and the data appear under the names they have here (SEM_MODEL, data)
    data = _load_reference("lavaan_data")
    fit = getattr(glm_sem, kind)(SEM_MODEL, data, std_lv=std_lv)
    result = glm_sem.report_cfa(fit)
    assert result["call"]["call"].tolist() == reference(f"report_cfa_call_{case}")["call"].tolist()


def test_report_cfa_modification_rows_match_rwf(reference, capsys):
    # lavaan numbers modification indices by their place in its parameter table, then its added candidates
    data = _load_reference("lavaan_data")
    result = glm_sem.report_cfa(glm_sem.cfa(SEM_MODEL, data, std_lv=True))["modification_indices"]
    expected = reference("report_cfa_modification_rows")
    rows = dict(zip(zip(expected["lhs"], expected["op"], expected["rhs"]), expected["row"]))
    ours = dict(zip(zip(result["lhs"], result["op"], result["rhs"]), result.index))
    assert ours == rows


def test_std_lv_fixes_endogenous_latent_variance(reference):
    # lavaan's std.lv fixes every latent (residual) variance to 1: with A ~ E + N, pwf left A ~~ A free
    # (an under-identified model: 40 df instead of 41, missing standard errors)
    fit = glm_sem.sem(SEM_MODEL, _load_reference("lavaan_data"), std_lv=True)
    mine = fit.parameter_estimates()
    expected = reference("lavaan_sem_std_lv_parameters")
    merged = expected.merge(mine[["lhs", "op", "rhs", "est", "se"]], on=["lhs", "op", "rhs"], suffixes=("", "_pwf"))
    assert len(merged) == len(expected)
    np.testing.assert_allclose(merged["est_pwf"], merged["est"], atol=5e-5)
    np.testing.assert_allclose(merged["se_pwf"], merged["se"], atol=5e-5)
    fit_expected = reference("lavaan_sem_std_lv_fit").set_index("measure")["value"]
    assert fit.fit_measures()["df"] == fit_expected["df"]
    assert fit.fit_measures()["chisq"] == pytest.approx(fit_expected["chisq"], rel=1e-6)


LABELLED_MODEL = ("E =~ E1 + a*E2 + a*E3 + l4*E4; N =~ N1 + N2 + l3*N3 + N4; A =~ A1 + A2 + A3; def1 := l4*2; "
                  "N ~ r*E; l4 == -l3 - 0.4; A ~ s*N; ind := r*s; N2 ~~ v*N2; N4 ~~ v*N4")
DIAGRAM_MODEL = "E =~ E1 + a*E3 + a*E5 + E2; N =~ N1 + b*N3 + l5*N5 + N2; E ~~ c*N; l5 == b - 0.2"


def test_report_cfa_parameters_of_a_labelled_model_match_rwf(reference, capsys):
    """rwf's parameterEstimates(remove.eq = FALSE, remove.system.eq = TRUE): the label and exo columns, the :=
    rows and the user's == row (its est the constraint's value), with lavaan's row numbers."""
    model = glm_sem.sem(LABELLED_MODEL, _load_reference("lavaan_data"))
    result = glm_sem.report_cfa(model)["parameters"]
    capsys.readouterr()
    expected = reference("labels_combined_report_parameters", keep_default_na=False, na_values=["NA"])
    assert [str(i) for i in result.index] == expected["row"].astype(str).tolist()
    assert_matches_reference(result, expected.drop(columns="row"), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("layout", ["tree", "circle"])
def test_plot_cfa_gg_eq_matches_rwf(reference, layout):
    """The "eq" diagram of a labeled model: the labels (a, b, l5; c on the covariance arc) and the estimates
    of the other parameters, formatC'd."""
    model = glm_sem.sem(DIAGRAM_MODEL, _load_reference("lavaan_data"))
    expected = reference(f"labels_plot_cfa_gg_{layout}_eq", keep_default_na=False, na_values=["NA"])
    p = glm_sem.plot_cfa_gg(model, what="eq", layout=layout)
    assert p.labels.get("title", None) == expected["title"].iloc[0]
    _assert_cfa_layers_match(p, expected)


def test_plot_cfa_keys_of_a_labelled_model_match_rwf(reference, capsys):
    """With labels rwf's plot_cfa draws all nine diagrams, the "eq" ones included."""
    model = glm_sem.sem(DIAGRAM_MODEL, _load_reference("lavaan_data"))
    assert list(glm_sem.plot_cfa(model)) == reference("labels_plot_cfa_keys")["key"].tolist()
    assert "Skipping" not in capsys.readouterr().out


# ---------------------------------------------------------------- the spring layout: igraph's layout_with_fr
# make_reference.R, "PLOT_CFA_GG SPRING LAYOUT"
SPRING_MODELS = {
    "one": "f1 =~ E1 + E2 + E3",
    "sem": SEM_MODEL,
    "labels": "E =~ E1 + E2 + a*E3 + a*E4; N =~ N1 + N2 + b*N3 + b*N4",
    "residuals": "E =~ E1 + E2 + E3 + E4; N =~ N1 + N2 + N3 + N4; E1 ~~ N1; E2 ~~ E3",
}


@pytest.fixture(scope="module")
def spring_fits():
    data = _load_reference("lavaan_data")
    return {name: (glm_sem.sem if name == "sem" else glm_sem.cfa)(model, data)
            for name, model in SPRING_MODELS.items()}


def _spring_next(reference, model, seed, call):
    """R's runif(1) after the call, read as text: float() rounds the 17 digits exactly."""
    rows = reference("plot_cfa_spring_next_runif", dtype={"u": str})
    return rows[(rows["model"] == model) & (rows["seed"] == seed) & (rows["call"] == call)].iloc[0]


@pytest.mark.parametrize("what", ["std", "est", "eq"])
@pytest.mark.parametrize("seed", [1, 99])
@pytest.mark.parametrize("model", SPRING_MODELS)
def test_plot_cfa_gg_spring_matches_rwf(spring_fits, reference, model, seed, what):
    """igraph's layout_with_fr drawn from R's numbers: after the same seed rwf's nodes, edges and labels, and the
    same next runif(). "eq" on a model without labels fails after the layout, as rwf's does."""
    expected_next = _spring_next(reference, model, seed, what)
    pwf.set_seed(seed)
    if expected_next["failed"]:
        with pytest.raises(ValueError, match="labels"):
            glm_sem.plot_cfa_gg(spring_fits[model], what=what, layout="spring")
        assert pwf.get_rng().runif(1)[0] == float(expected_next["u"])
        return
    p = glm_sem.plot_cfa_gg(spring_fits[model], what=what, layout="spring")
    assert pwf.get_rng().runif(1)[0] == float(expected_next["u"])
    expected = reference("plot_cfa_spring_coordinates", keep_default_na=False, na_values=["NA"])
    expected = expected[(expected["model"] == model) & (expected["seed"] == seed) & (expected["what"] == what)]
    assert p.labels.get("title", None) == expected["title"].iloc[0]
    _assert_cfa_layers_match(p, expected.reset_index(drop=True))


@pytest.mark.parametrize("seed", [1, 99])
@pytest.mark.parametrize("model", SPRING_MODELS)
def test_plot_cfa_leaves_the_generator_where_rwf_does(spring_fits, reference, capsys, model, seed):
    """plot_cfa draws the spring diagrams of est, std and eq in turn, the failing "eq" of a model without labels
    included."""
    pwf.set_seed(seed)
    glm_sem.plot_cfa(spring_fits[model])
    capsys.readouterr()
    assert pwf.get_rng().runif(1)[0] == float(_spring_next(reference, model, seed, "plot_cfa")["u"])


def test_report_cfa_sample_covariance_under_fiml_matches_rwf(capsys):
    # with missing = "ml", lavaan's SampleStats@cov is the pairwise covariance times (N - 1) / N,
    # not the EM estimate (values from rwf::report_cfa(cfa(..., missing = "ml"))$sample_covariance)
    data = _load_reference("lavaan_data")
    data.loc[[2, 7, 19, 39, 54, 69, 89, 119, 149, 199], "E3"] = np.nan
    data.loc[[4, 59, 98], "E5"] = np.nan
    fit = glm_sem.cfa("E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4", data, missing="ml")
    result = glm_sem.report_cfa(fit)
    expected = [[1.709100, -0.792880, 0.846332, -0.876300, 0.939507],
                [-0.792880, 1.793344, -0.831929, 0.951040, -1.057144],
                [0.846332, -0.831929, 1.631903, -0.800499, 1.050345],
                [-0.876300, 0.951040, -0.800499, 1.637900, -0.880165],
                [0.939507, -1.057144, 1.050345, -0.880165, 1.787309]]
    np.testing.assert_allclose(result["sample_covariance"].iloc[:5, :5].to_numpy(), expected,
                               atol=1e-6)


def test_plot_cfa_gg_takes_a_unique_prefix_as_match_arg(fit):
    """R: what = 'st', layout = 'tr' and what = NULL work; what = 'e' is ambiguous (R's
    messages)."""
    p = glm_sem.plot_cfa_gg(fit, what="st", layout="tr")
    expected = glm_sem.plot_cfa_gg(fit, what="std", layout="tree")
    assert p.labels.get("title", None) == expected.labels.get("title", None)
    p = glm_sem.plot_cfa_gg(fit, what=None, layout=None)
    assert p.labels.get("title", None) == expected.labels.get("title", None)
    with pytest.raises(ValueError, match="^'arg' should be one of “std”, “est”, “eq”$"):
        glm_sem.plot_cfa_gg(fit, what="e")
    with pytest.raises(ValueError, match="^'arg' should be one of “tree”, “circle”, “spring”$"):
        glm_sem.plot_cfa_gg(fit, layout="")
