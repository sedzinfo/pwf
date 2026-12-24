import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from conftest import assert_autoplot_matches, assert_matches_reference, autoplot_panels  # noqa: E402
from pwf import glm_anova_plot  # noqa: E402


def test_plot_oneway_data_matches_rwf(load_data, reference):
    result = glm_anova_plot.plot_oneway(df=load_data("insurance"), dv=[3, 7], iv=[2, 5, 6])
    assert list(result["plot_data"]) == reference("plot_oneway_keys")["key"].tolist()
    assert_matches_reference(result["plot_data_df"], reference("plot_oneway_plot_data_df"), rtol=1e-10)


def test_plot_interaction_data_matches_rwf(load_data, reference):
    result = glm_anova_plot.plot_interaction(df=load_data("insurance"), dv=7, iv=[2, 5, 6])
    assert list(result["plot_data"]) == reference("plot_interaction_keys")["key"].tolist()
    assert_matches_reference(result["plot_data_df"], reference("plot_interaction_plot_data_df"), rtol=1e-10)
    for plot in result["plots"].values():
        plot.draw()


def test_plot_interaction_legend_and_n_text_match_rwf():
    # R: plot_interaction(mtcars, dv = cyl, iv = c(am, gear)): legend title "am"
    # (scale_color_discrete(name = factors[2])) and "N: 15", "N: 5", "N: 12" (paste() with a space)
    mtcars = pd.DataFrame({
        "cyl": [6, 6, 4, 6, 8, 6, 8, 4, 4, 6, 6, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 8, 8, 8, 8, 4, 4, 4,
                8, 6, 8, 4],
        "am": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1,
               1, 1, 1, 1],
        "gear": [4, 4, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 5,
                 5, 5, 5, 4]})
    plots = glm_anova_plot.plot_interaction(df=mtcars, dv=["cyl"], iv=["am", "gear"])["plots"]
    plot = plots["gear_am_cyl"]
    assert plot.labels.color == "am"
    texts = [layer._data["label"].tolist() for layer in plot.layers
             if isinstance(layer._data, pd.DataFrame) and "label" in layer._data]
    assert texts == [["N: 15", "N: 5", "N: 12"]]


def test_plot_oneway_diagnostics_by_position(load_data):
    by_position = glm_anova_plot.plot_oneway_diagnostics(df=load_data("insurance"), dv=[7], iv=[5])
    by_name = glm_anova_plot.plot_oneway_diagnostics(df=load_data("insurance"), dv=["charges"], iv=["smoker"])
    assert list(by_position) == list(by_name)


def test_plot_oneway_diagnostics_matches_rwf(load_data, reference):
    """ggfortify's six panels: R's lowess, qqnorm and its quartile line, Cook's contours, the 3 extreme row names."""
    plots = glm_anova_plot.plot_oneway_diagnostics(df=load_data("insurance"), dv=[3, 7], iv=[5, 6, 4])
    assert list(plots) == reference("plot_oneway_diagnostics_keys")["key"].tolist()
    assert_autoplot_matches(plots["smoker_charges"], reference("plot_oneway_diagnostics_smoker_charges_layers", dtype={"label": str}),
                            reference("plot_oneway_diagnostics_smoker_charges_labels"))


def test_plot_oneway_diagnostics_constant_leverage_matches_rwf(load_data, reference):
    """Equal group sizes: panel 5 plots the residuals against the factor levels, with the x axis widened to 0."""
    plots = glm_anova_plot.plot_oneway_diagnostics(df=load_data("blood_pressure"), dv=[4], iv=[3])
    assert_autoplot_matches(plots["agegrp_bp_before"], reference("plot_oneway_diagnostics_balanced_layers", dtype={"label": str}),
                            reference("plot_oneway_diagnostics_balanced_labels"))
    assert len(autoplot_panels(plots["agegrp_bp_before"])) == 6


def test_plot_oneway_ci_uses_r_qt():
    # R: Rmisc::summarySE(d, "y", "g")$ci; groups of 3, 2 and 7, where scipy's t.ppf is 2e-11 away
    data = pd.DataFrame({"y": [1.2, 3.4, 2.2, 5.1, 4.4, 2.5, 3.9, 6.1, 5.2, 4.7, 3.3, 2.8],
                         "g": ["a"] * 3 + ["b"] * 2 + ["c"] * 7})
    result = glm_anova_plot.plot_oneway(df=data, dv="y", iv="g")["plot_data_df"]
    assert result["ci"].to_numpy() == pytest.approx(
        [2.7363127393277624, 4.447171657661138, 1.2231229670888188], rel=1e-14, abs=0)
