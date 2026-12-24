import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from conftest import DATA_DIR, assert_matches_reference  # noqa: E402
from pwf import explore_descriptives as ed  # noqa: E402


@pytest.fixture
def df_insurance(load_data):
    return load_data("insurance")


@pytest.fixture
def df_blood_pressure_na(df_blood_pressure):
    """Same NAs as df_blood_pressure_na in tests/reference/make_reference.R (1-based rows there)."""
    df = df_blood_pressure.copy()
    df.loc[[2, 49, 98], "bp_before"] = np.nan
    df.loc[[9, 69], "agegrp"] = np.nan
    return df


@pytest.fixture
def df_ocean_N():
    ocean = pd.read_csv(DATA_DIR / "ocean.csv", sep="\t")
    return ocean[[c for c in ocean.columns if c.startswith("N")]]


def text_reference(reference, name, text_columns):
    """Reference with the given columns read as text (R's "" kept, NA as NaN)."""
    return reference(name, keep_default_na=False, na_values=["NA"], dtype={c: str for c in text_columns})


def test_compute_descriptives(df_insurance, reference):
    result = ed.compute_descriptives(df=df_insurance, dv=[1, 3, 7])
    assert_matches_reference(result, reference("compute_descriptives"))


def test_compute_descriptives_iv(df_insurance, reference):
    result = ed.compute_descriptives(df=df_insurance, dv=[1, 7], iv=[2, 4])
    assert_matches_reference(result, text_reference(reference, "compute_descriptives_iv", ["levels"]))


def test_compute_descriptives_na(df_blood_pressure_na, reference):
    result = ed.compute_descriptives(df=df_blood_pressure_na, dv=[4, 5], iv=3)
    assert_matches_reference(result, reference("compute_descriptives_na"))


def test_compute_aggregate(df_insurance, reference):
    assert_matches_reference(ed.compute_aggregate(df=df_insurance, iv=[2, 5]), reference("compute_aggregate"))


def test_compute_aggregate_na_group(df_blood_pressure_na, reference):
    result = ed.compute_aggregate(df=df_blood_pressure_na.iloc[:, 1:], iv=2)
    assert_matches_reference(result, reference("compute_aggregate_na"))


def test_compute_aggregate_numeric_iv(df_insurance, reference):
    result = ed.compute_aggregate(df=df_insurance[["age", "children", "charges"]], iv=2)
    assert_matches_reference(result, reference("compute_aggregate_numeric_iv"))


def test_compute_frequencies(df_insurance, reference):
    result = ed.compute_frequencies(df=df_insurance[["sex", "children", "smoker", "region"]])
    assert_matches_reference(result, text_reference(reference, "compute_frequencies", ["Observation"]))


def test_compute_frequencies_of_numbers_beyond_r_integers():
    # rwf: compute_frequencies(data.frame(x = c(123456789012345678, 123456789012345678, 3e9,
    # 2147483648))) (R 4.6.2)
    df = pd.DataFrame({"x": [123456789012345678, 123456789012345678, 3000000000, 2147483648]})
    result = ed.compute_frequencies(df=df)
    assert result["Observation"].tolist() == ["123456789012345680", "2147483648", "3e+09"]
    assert result["Frequency"].tolist() == [2, 1, 1]


def test_compute_frequencies_na(df_blood_pressure_na, reference):
    result = ed.compute_frequencies(df=df_blood_pressure_na[["sex", "agegrp"]])
    assert_matches_reference(result, reference("compute_frequencies_na"))


def test_response_frequency_default_items(df_ocean_N, reference):
    assert_matches_reference(ed.response_frequency(df_ocean_N), reference("response_frequency"))


@pytest.mark.parametrize("type", ["frequency", "proportion", "percent", "all"])
def test_response_frequency_types(df_ocean_N, reference, type):
    result = ed.response_frequency(df_ocean_N, uniqueitems=range(1, 6), type=type)
    assert_matches_reference(result, reference(f"response_frequency_{type}"))


def test_response_frequency_missing_and_names(load_data, reference):
    responses = load_data("responses")
    result = ed.response_frequency(responses.iloc[:, 1:12], uniqueitems=range(1, 6), type="all")
    assert_matches_reference(result, reference("response_frequency_responses_na"))


def test_response_frequency_rejects_continuous(df_insurance):
    assert ed.response_frequency(df_insurance[["charges"]]) is None


def test_compute_crosstable(df_insurance, reference):
    result = ed.compute_crosstable(df=df_insurance, factor_index=[2, 5, 6])
    assert_matches_reference(result, reference("compute_crosstable"))


def test_compute_crosstable_combinations(df_insurance, reference):
    combinations = pd.DataFrame({"index1": ["sex", "smoker"], "index2": ["region", "children"]})
    result = ed.compute_crosstable(df=df_insurance, combinations=combinations)
    assert_matches_reference(result, text_reference(reference, "compute_crosstable_combinations", ["l1", "l2"]))


def test_compute_crosstable_na(df_blood_pressure_na, reference):
    result = ed.compute_crosstable(df=df_blood_pressure_na, factor_index=[2, 3])
    assert_matches_reference(result, reference("compute_crosstable_na"))


def test_plot_crosstable(df_insurance, reference):
    plots = ed.plot_crosstable(df=df_insurance, factor_index=[2, 5, 6])
    assert list(plots) == reference("plot_crosstable_names")["name"].tolist()
    assert_matches_reference(plots["region_sex"].data, reference("plot_crosstable_region_sex"))


def test_plot_mosaic(df_insurance, df_blood_pressure_na, reference):
    plots = ed.plot_mosaic(df=df_insurance, factor_index=[2, 5, 6])
    assert list(plots) == reference("plot_mosaic_names")["name"].tolist()
    assert_matches_reference(plots["region smoker"].data, reference("plot_mosaic_region_smoker"))
    with_na = ed.plot_mosaic(df=df_blood_pressure_na, factor_index=[2, 3])
    assert_matches_reference(with_na["agegrp sex"].data, reference("plot_mosaic_na_agegrp_sex"))


def test_plot_response_frequencies(df_ocean_N, reference):
    plots = ed.plot_response_frequencies(df=df_ocean_N, factor_index=[1, 2])
    assert_matches_reference(plots["N1"].data, text_reference(reference, "plot_response_frequencies_N1", ["tempdata"]))
    titles = reference("plot_response_frequencies_titles", keep_default_na=False)
    assert list(plots) == titles["name"].tolist()
    assert [p.labels.title for p in plots.values()] == titles["title"].tolist()
    assert [p.labels.caption for p in plots.values()] == titles["caption"].tolist()


def test_plots_draw(df_insurance, df_ocean_N, tmp_path):
    plots = [
        ed.plot_crosstable(df=df_insurance, factor_index=["sex", "region"])["region_sex"],
        ed.plot_mosaic(df=df_insurance, factor_index=["sex", "region"])["region sex"],
        ed.plot_response_frequencies(df=df_ocean_N, factor_index=["N1"], reorder=True)["N1"],
    ]
    for i, p in enumerate(plots):
        p.save(tmp_path / f"plot{i}.png", width=5, height=5, verbose=False)


def test_compute_aggregate_empty_group():
    # rwf: compute_aggregate(data.frame(g = c("a", "a", "b", "b"), x = c(1, 2, NA, NA)), iv = 1)
    df = pd.DataFrame({"g": list("aabb"), "x": [1, 2, np.nan, np.nan]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = ed.compute_aggregate(df=df, iv="g").set_index(["statistic", "g"])["x"]
    assert result["N", "b"] == 0 and result["min", "b"] == np.inf and result["max", "b"] == -np.inf
    assert np.isnan(result["skewness", "b"]) and np.isnan(result["kurtosis", "b"])
    assert result["kurtosis", "a"] == pytest.approx(-2.75)


def test_compute_aggregate_group_order():
    # rwf: d <- data.frame(
    #   f = factor(c("q", "q", "p", NA, "p", "q", NA), levels = c("q", "p", "z")),
    #   h = c("b", "B", "a", "b", NA, "b", NA), x = c(1, 5, 2, 4, NA, 8, 3),
    #   y = c(NA, NA, 1, 2, 3, 4, 5)); compute_aggregate(d, iv = 1:2)
    # groups as R's locale sorts text (b before B), factor levels in their order, NA last; unused
    # level z dropped
    df = pd.DataFrame({"f": pd.Categorical(["q", "q", "p", None, "p", "q", None],
                                           categories=["q", "p", "z"]),
                       "h": ["b", "B", "a", "b", None, "b", None], "x": [1, 5, 2, 4, np.nan, 8, 3],
                       "y": [np.nan, np.nan, 1, 2, 3, 4, 5]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = ed.compute_aggregate(df=df, iv=[1, 2])
        single = ed.compute_aggregate(df=df[["h", "x"]], iv=1)
    mean = result[result["statistic"] == "mean"]
    assert mean["f"].astype(object).fillna("NA").tolist() == ["q", "q", "p", "p", "NA", "NA"]
    assert mean["h"].fillna("NA").tolist() == ["b", "B", "a", "NA", "b", "NA"]
    np.testing.assert_array_equal(mean["x"], [4.5, 5, 2, np.nan, 4, 3])
    np.testing.assert_array_equal(result.loc[result["statistic"] == "N", "y"], [1, 0, 1, 1, 1, 1])
    # rwf: compute_aggregate(d[, c("h", "x")], iv = 1): a b B NA
    mean = single[single["statistic"] == "mean"]
    assert mean["h"].fillna("NA").tolist() == ["a", "b", "B", "NA"]
    np.testing.assert_allclose(mean["x"], [2, 4.33333333333333, 5, 3], rtol=1e-14)


def test_compute_descriptives_all_missing():
    # rwf: compute_descriptives(data.frame(a = 1:3, b = NA, c = 4:6), dv = 2):
    # n 0, min Inf, max -Inf
    df = pd.DataFrame({"a": [1, 2, 3], "b": [np.nan] * 3, "c": [4, 5, 6]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row = ed.compute_descriptives(df=df, dv=2).iloc[0]
    assert row["n"] == 0 and row["min"] == np.inf and row["max"] == -np.inf
    assert np.isnan(row["skew"]) and np.isnan(row["kurtosis"])


@pytest.fixture
def df_unused_level():
    """d <- data.frame(f = factor(c("a", "b", "a"), levels = c("a", "b", "z")),
    h = factor(c("x", "x", "y")))."""
    return pd.DataFrame({"f": pd.Categorical(list("aba"), categories=list("abz")),
                         "h": pd.Categorical(list("xxy"))})


def test_unused_factor_levels_are_kept(df_unused_level):
    # R's table() keeps unused factor levels with frequency 0
    frequencies = ed.compute_frequencies(df=df_unused_level)
    assert frequencies["Observation"].tolist() == ["a", "b", "z", "x", "y"]
    assert frequencies["Frequency"].tolist() == [2, 1, 0, 2, 1]
    crosstable = ed.compute_crosstable(df=df_unused_level, factor_index=[1, 2])
    assert crosstable["l2"].tolist() == ["a", "a", "b", "b", "z", "z"]
    assert crosstable["Frequency"].tolist() == [1, 1, 1, 0, 0, 0]
    bars = ed.plot_response_frequencies(df=df_unused_level, factor_index=[1, 2])["f"].data
    assert bars["tempdata"].astype(str).tolist() == ["a", "b", "z"]
    assert bars["Freq"].tolist() == [2, 1, 0]
    bubbles = next(iter(ed.plot_crosstable(df=df_unused_level, factor_index=[1, 2]).values())).data
    assert bubbles["variable2"].astype(str).tolist() == ["a", "a", "b", "b", "z", "z"]
    assert bubbles["Frequency"].tolist() == [1, 1, 1, 0, 0, 0]


def test_compute_descriptives_percentile_comments_say_below():
    """rwf's Excel comments of Q0.1 ... Q0.9: "10% of observations fall below this value"."""
    expected = "percentile\n\n10% of observations fall below this value"
    assert ed._DESCRIPTIVES_COMMENT["Q0.1"] == expected
    assert not any("bellow" in text for text in ed._DESCRIPTIVES_COMMENT.values())


def test_plot_crosstable_right_aligns_labels_at_angle_0():
    """rwf: element_text(angle = angle, hjust = 1) for every angle, the default 0 too."""
    df = pd.DataFrame({"a": ["x", "y", "x"], "b": ["u", "u", "v"]})
    for angle in (0, 45):
        plot = next(iter(ed.plot_crosstable(df, ["a", "b"], angle=angle).values()))
        properties = plot.theme.themeables["axis_text_x"].theme_element.properties
        assert (properties["ha"], properties["rotation"]) == ("right", angle)


def test_response_frequency_unknown_type_errors():
    """rwf stops ("object 'result' not found") when type is none of the four."""
    df = pd.DataFrame({"a": [1, 2, 3, np.nan], "b": [1, 1, 2, 3]})
    with pytest.raises(ValueError, match="type must be"):
        ed.response_frequency(df, type="foo")
