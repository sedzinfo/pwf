import numpy as np
import pandas as pd
import pytest

from conftest import assert_matches_reference
from pwf import functions_recode as fr


@pytest.mark.parametrize("name, vector", [
    ("text", ["Agree,Hi", "All", "Hi,All,Agree", "Hi"]),
    ("numeric", [1, 3, 2, 4, 1]),
    ("case", ["b", "B", "a", "A"]),
    ("spaces", ["A, B", "B", ""]),
    ("na", ["A,B", None, "C"]),
    ("sort", ["2,10", "1", "10,3"]),
])
def test_dummy_arrange_matches_rwf(reference, name, vector):
    expected = reference(f"recode_dummy_arrange_{name}", dtype=str, keep_default_na=False)
    result = fr.dummy_arrange(vector)
    assert_matches_reference(result, expected)
    assert all(result[c].map(type).eq(str).all() for c in result.columns)  # rwf's cells are "1"/"0" text


def test_dummy_arrange_single_value_is_a_vector(reference):
    expected = reference("recode_dummy_arrange_single", dtype=str)
    result = fr.dummy_arrange(["x", "x"])
    assert isinstance(result, np.ndarray)
    assert result.tolist() == expected["value"].tolist()


# the cases of make_reference.R's recode_dummy_arrange_grid
DUMMY_CASES = {
    "commas": [",A,B", "A,,B", "A,B,", ",", "A , B", " A,B ", "A"], "one": "A", "ones": ["A", "A"],
    "decimal": [1.5, 2], "na_first": [None, "A,B"], "empty": ["", "A,B"],
    "factor": pd.Categorical(["A,B", "B"]), "inf": ["Inf,A", "-Inf,B"], "tabs": ["A\tB,C", "A\n,B"],
    "na_text": ["NA,A", "B"], "all_na": [None, None], "x1": ["X1,B", "B"], "x2": ["X2,B", "B,C"],
    "wide": ["A,B,C,D", "E"], "logical": [True, False], "greek": ["α,β", "Ω"],
    "blank": [" ", "A,B"], "semicolon": ["A;B", "C"], "trailing": ["A,,", ",,B"],
    "only_commas": [",,", "A,B"], "big": [1e6, 25], "negative": [-1, 2], "overlap": ["1,2", "2,3"],
    "space_after": ["A, B", "B,A"],
    "space_before": [" A", "A"], "twice": ["A,A", "B"], "numbers_text": ["10", "9", "1,100"],
    "empties": ["", ""], "dot": ["A.B", "C"], "mixed": ["x,y", None, "", "y"], "v1": ["V1,B", "C"]}


def test_dummy_arrange_edge_cases_match_rwf(reference):
    """rwf's dummy_arrange(), which splits with its own str_split_fixed(n = Inf): commas at the
    start, end or doubled, spaces, tabs, numbers, NA, "", a single response."""
    expected = reference("recode_dummy_arrange_grid", dtype=str, keep_default_na=False)
    assert list(expected["case"].unique()) == list(DUMMY_CASES)
    for case, vector in DUMMY_CASES.items():
        want = expected[expected["case"] == case]
        result = fr.dummy_arrange(vector)
        if want["column"].iloc[0] == "(vector)":
            assert isinstance(result, np.ndarray), case
            assert "".join(result) == want["cells"].iloc[0], case
        elif want["column"].iloc[0] == "(none)":
            assert result.shape == (len(want["cells"].iloc[0]), 0), case
        else:
            assert list(result.columns) == want["column"].tolist(), case
            assert ["".join(result[c]) for c in result.columns] == want["cells"].tolist(), case


def test_dummy_arrange_empty_vector_fails_as_rwf():
    """R: dummy_arrange(character(0)) fails in its loop over 1:nrow(result)."""
    with pytest.raises(ValueError, match="argument is of length zero"):
        fr.dummy_arrange([])


def test_dummy_arrange_nan_and_tab_pieces_as_rwf():
    """Values from rwf: remove_nc() takes "NaN" as it takes "Inf" (also after the trim of tabs);
    a piece of only tabs or newlines is trimmed to "" after remove_nc(), and mydata[r, ""] fails."""
    result = fr.dummy_arrange(["NaN,A", "B"])
    assert list(result.columns) == ["A", "B"] and result["A"].tolist() == ["1", "0"]
    assert fr.dummy_arrange(["NaN", "A"]).tolist() == ["0", "1"]
    assert list(fr.dummy_arrange(["\tNaN,A", "B"]).columns) == ["A", "B"]
    assert list(fr.dummy_arrange(["\tInf,A", "B"]).columns) == ["A", "B"]
    assert fr.dummy_arrange(["NaN,NaN", "NaN"]).shape == (2, 0)
    assert list(fr.dummy_arrange(["-NaN,A", "B"]).columns) == ["-NaN", "A", "B"]
    assert list(fr.dummy_arrange(["A, \t", "B"]).columns) == [" ", "A", "B"]
    assert list(fr.dummy_arrange(["A\t\tB", "A\t"]).columns) == ["A", "A\t\tB"]
    for vector in (["\t", "A"], ["A,\t", "B"], ["\r\n,A", "B"]):
        with pytest.raises(ValueError, match='column name "" cannot match any column'):
            fr.dummy_arrange(vector)

def test_dummy_arrange_numeric_float_input():
    assert list(fr.dummy_arrange(np.array([1.0, 2.0, 1.0])).columns) == ["1", "2"]


@pytest.mark.parametrize("name, mydata", [
    ("named", {"a": {"x": [1, 2], "y": ["p", "q"]}, "b": {"x": [3, 4]}}),
    ("unnamed", [{"x": [1, 2]}, {"x": [3, 4], "z": 5}]),
    ("vectors", {"a": [1, 2], "b": [3, 4]}),
    ("frames", {"a": {"m": 1, "n": "z"}, "b": pd.DataFrame({"m": [2]})}),
])
def test_flatten_list_matches_rwf(reference, name, mydata):
    assert_matches_reference(fr.flatten_list(mydata), reference(f"recode_flatten_list_{name}"))


@pytest.mark.parametrize("name", ["numeric", "na", "text", "decimal"])
def test_swap_matches_rwf(reference, name):
    expected = reference(f"recode_swap_{name}", keep_default_na=name != "text")
    result = fr.swap(expected["input"].tolist() if name != "na" else [1, 3, 3, np.nan, 2])
    if name == "text":
        assert list(result) == expected["output"].tolist()
    else:
        np.testing.assert_array_equal(np.asarray(result, dtype=float), expected["output"].to_numpy(dtype=float))


def test_swap_keeps_integer_dtype():
    assert fr.swap(np.array([1, 2, 5])).dtype.kind == "i"
    assert fr.swap(np.array([1, 2, 5])).tolist() == [5, 2, 1]


def _drop_levels_frame(df):
    """drop_levels_df() of make_reference_utilities.R: categories as text plus their levels joined by |."""
    out = {}
    for c in df.columns:
        series = df[c]
        out[c] = series.astype(object).where(series.notna(), np.nan)
        if isinstance(series.dtype, pd.CategoricalDtype):
            out[f"{c}_levels"] = ["|".join(map(str, series.cat.categories))] * len(df)
    return pd.DataFrame(out)


def _df_levels():
    return pd.DataFrame({
        "numeric1": range(1, 21),
        "factor1": pd.Categorical(["A"] * 10 + ["B"] * 10, categories=["A", "B", "C", "D"]),
        "factor2": pd.Categorical(["A"] * 3 + ["B"] * 17),
    })


@pytest.mark.parametrize("name, kwargs", [
    ("9", dict(minimum_frequency=9)),
    ("10", dict(minimum_frequency=10)),
    ("index", dict(factor_index=3, minimum_frequency=3)),
])
def test_drop_levels_matches_rwf(reference, name, kwargs):
    expected = reference(f"recode_drop_levels_{name}", keep_default_na=False)
    assert_matches_reference(_drop_levels_frame(fr.drop_levels(_df_levels(), **kwargs)), expected)


def test_drop_levels_existing_other_and_character_column(reference):
    df = pd.DataFrame({"g": pd.Categorical(["Other", "x", "x", "y"]), "h": ["a", "a", "b", "c"]})
    assert_matches_reference(_drop_levels_frame(fr.drop_levels(df, minimum_frequency=1)),
                             reference("recode_drop_levels_other", keep_default_na=False))
    result = _drop_levels_frame(fr.drop_levels(df, factor_index=2, minimum_frequency=1))
    expected = reference("recode_drop_levels_character")
    assert result["h"].isna().all() and expected["h"].isna().all()
    assert result["h_levels"].tolist() == [""] * 4 and expected["h_levels"].isna().all()


def test_drop_levels_accepts_column_names():
    by_name = fr.drop_levels(_df_levels(), factor_index=["factor2"], minimum_frequency=3)
    by_index = fr.drop_levels(_df_levels(), factor_index=3, minimum_frequency=3)
    pd.testing.assert_frame_equal(by_name, by_index)


def test_flatten_list_nested_matches_rwf(reference):
    # R's data.frame(): a nested list of one column keeps its name (e), of several is prefixed (d.e, d.f)
    result = fr.flatten_list({"a": {"c": 2, "d": {"e": 3}}, "b": {"c": 4, "d": {"e": 5, "f": 6}}})
    assert_matches_reference(result, reference("flatten_list_nested", keep_default_na=False, na_values=["NA"]))


def test_flatten_list_drops_null_and_empty():
    """R: flatten_list(list(a = list(x = 1), b = NULL)) has one row; list() gives a 0x0 frame."""
    result = fr.flatten_list({"a": {"x": 1}, "b": None})
    assert result.to_dict("list") == {".id": ["a"], "x": [1]}
    assert fr.flatten_list({}).shape == (0, 0)
    # R: flatten_list(list(a = NULL, b = NULL)) has no rows but keeps the .id column
    assert list(fr.flatten_list({"a": None, "b": None}).columns) == [".id"]
    assert fr.flatten_list([None, None]).shape == (0, 0)


def test_dummy_arrange_no_responses_keeps_rows():
    """R: dummy_arrange(c(NA, NA)) -> data frame with 0 columns and 2 rows."""
    assert fr.dummy_arrange([np.nan, np.nan]).shape == (2, 0)


def test_dummy_arrange_sorts_accented_columns_as_r():
    # R: names(dummy_arrange(c("é,b", "a,z", "ä", "ø,e,_x"))) in R 4.6.2 (ICU collation)
    result = fr.dummy_arrange(["é,b", "a,z", "ä", "ø,e,_x"])
    assert list(result.columns) == ["_x", "a", "ä", "b", "e", "é", "ø", "z"]
