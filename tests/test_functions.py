import numpy as np
import pandas as pd
import pytest

from conftest import assert_matches_reference
from pwf import functions
from pwf import _rcompat as pwf_rcompat

TEXT = {"dtype": str, "keep_default_na": False, "na_values": ["NA"]}


def _types_data():
    return pd.DataFrame({"f": [1, 0.1 + 0.2, np.nan, 1e-20, 123456789.123],
                         "i": pd.array([1, None, 3, 4, 5], dtype="Int64"),
                         "s": ["\t a \n", "b", None, " c", "1.5"],
                         "l": pd.array([True, False, None, True, True], dtype="boolean")})


@pytest.mark.parametrize("type", ["round", "ceiling", "floor", "tenth"])
def test_round_dataframe_matches_rwf(reference, type):
    # R rounds 0.15 to 0.1, 2.675 to 2.67 and -0.05 to 0 (numpy: 0.2, 2.68 and -0.1)
    df = pd.DataFrame({"x": [0.15, 2.675, 1.005, -0.5, 2.5, np.nan, 0.285, -0.05], "y": range(1, 9),
                       "label": list("abcdefgh")})
    expected = reference(f"round_dataframe_{type}")
    assert_matches_reference(functions.round_dataframe(df, digits=1, type=type), expected, rtol=0)


def test_change_data_type_character_matches_rwf(reference):
    # R's as.character(): 1 -> "1", 0.1 + 0.2 -> "0.3", TRUE -> "TRUE"; only tabs and newlines are trimmed
    result = functions.change_data_type(_types_data(), "character")
    assert_matches_reference(result, reference("change_data_type_character", **TEXT))
    assert result["f"].isna().tolist() == [False, False, True, False, False]


def test_change_data_type_numeric_matches_rwf(reference):
    result = functions.change_data_type(_types_data(), "numeric")
    assert_matches_reference(result, reference("change_data_type_numeric"), rtol=0)


def test_change_data_type_factor_levels_match_rwf(reference):
    data = _types_data()[["f", "i", "l"]].assign(s=["b", "B", "a", None, "A10"])
    result = functions.change_data_type(data, "factor")
    levels = pd.DataFrame({"column": result.columns,
                           "levels": ["|".join(result[c].cat.categories) for c in result.columns]})
    assert_matches_reference(levels, reference("change_data_type_factor_levels", **TEXT))


def test_change_data_type_character_factor_converts_text_columns():
    # pandas 3 stores text as "str", not object
    result = functions.change_data_type(pd.DataFrame({"s": ["b", "a"], "n": [1.5, 2.5]}), "character_factor")
    assert isinstance(result["s"].dtype, pd.CategoricalDtype) and list(result["s"].cat.categories) == ["a", "b"]
    assert result["n"].dtype == float
    back = functions.change_data_type(result, "factor_character")
    assert back["s"].tolist() == ["b", "a"] and not isinstance(back["s"].dtype, pd.CategoricalDtype)


def test_comparison_combinations_matches_rwf(reference):
    # R's order() sorts text by the locale (a < b < C), and the rows keep their positions as names
    result = functions.comparison_combinations(pd.DataFrame(columns=["b", "a", "C", "d e"]))
    expected = reference("comparison_combinations", **TEXT)
    assert_matches_reference(result.reset_index(drop=True), expected[["X1", "X2"]])
    assert [str(i + 1) for i in result.index] == expected["row"].tolist()


def test_rbind_all_matches_rwf(reference):
    df1 = pd.DataFrame({"A": [1, 2], "B": ["x", "y"]}, index=["1", "2"])
    df2 = pd.DataFrame({"B": ["z", "w"], "C": [7.5, 8.5]}, index=["r3", "r4"])
    result = functions.rbind_all(df1, df2)
    expected = reference("rbind_all", keep_default_na=False, na_values=["NA"])
    assert_matches_reference(result.reset_index(drop=True), expected.drop(columns="row"))
    assert [str(i) for i in result.index] == expected["row"].tolist()


def _nc_data():
    return pd.DataFrame({"a": [1, np.nan, np.inf, 4], "b": [np.nan] * 4, "c": [5.0] * 4, "d": [-np.inf, np.nan, 2, 3]})


def test_remove_nc_matches_rwf(reference):
    assert_matches_reference(functions.remove_nc(_nc_data(), value=0), reference("remove_nc_value"))
    assert_matches_reference(functions.remove_nc(_nc_data(), remove_cols=True, remove_zero_variance=True),
                             reference("remove_nc_cols"))
    for aggressive in [False, True]:
        result = functions.remove_nc(_nc_data()[["a", "d"]], remove_rows=True, aggressive=aggressive)
        expected = reference(f"remove_nc_rows_{str(aggressive).lower()}")
        assert_matches_reference(result.reset_index(drop=True), expected.drop(columns="row"))
        assert [i + 1 for i in result.index] == expected["row"].tolist()


def test_replace_na_with_previous_matches_rwf(reference):
    result = functions.replace_na_with_previous([np.nan, np.nan, 3, np.nan, 5, np.nan])
    np.testing.assert_array_equal(np.asarray(result, dtype=float), reference("replace_na_with_previous")["value"])


def test_padNA_and_c_bind_match_rwf(reference):
    padded = functions.padNA(pd.DataFrame({"A": [1, 2], "B": ["x", "y"]}), 4, first=False)
    assert_matches_reference(padded.reset_index(drop=True), reference("padNA", keep_default_na=False, na_values=["NA"]))
    bound = functions.c_bind(v1=[1, 2, 3], v2=[10.5, 20.5], m=pd.DataFrame({"p": [1, 2, 3, 4], "q": list("abcd")}))
    assert_matches_reference(bound.reset_index(drop=True), reference("c_bind", keep_default_na=False, na_values=["NA"]))


def test_min_max_index_matches_rwf(reference):
    expected = reference("min_max_index")
    result = functions.min_max_index([3, 1, 3, 2, 1])
    for which in ["max", "min"]:
        assert list(result[f"{which}_index"]) == expected.loc[expected["which"] == which, "index"].tolist()


def test_sort_labels_sorts_labels_that_are_all_numbers_by_their_value():
    assert functions.sort_labels(["10", "2", "1", "9"]) == ["1", "2", "9", "10"]
    assert functions.sort_labels(["1", "-1", "-2", "0"]) == ["-2", "-1", "0", "1"]
    assert functions.sort_labels(["1.5", "1.25", "10", "2"]) == ["1.25", "1.5", "2", "10"]
    assert functions.sort_labels([10, 2]) == ["2", "10"]


def test_sort_labels_sorts_other_labels_as_text_with_runs_of_digits_as_numbers():
    assert functions.sort_labels(["yes", "no", "maybe"]) == ["maybe", "no", "yes"]
    assert functions.sort_labels(["10", "2", "none", "1"]) == ["1", "2", "10", "none"]
    assert functions.sort_labels(["item10", "item2", "item1"]) == ["item1", "item2", "item10"]
    assert functions.sort_labels(["10:30", "9:15", "23:00"]) == ["9:15", "10:30", "23:00"]
    assert functions.sort_labels(["2026-12-22", "2026-01-05", "2025-06-30"]) == ["2025-06-30", "2026-01-05",
                                                                                "2026-12-22"]


def test_sort_labels_drops_missing_values():
    assert functions.sort_labels(["10", None, "2"]) == ["2", "10"]
    assert functions.sort_labels(pd.Categorical(["b", None, "a"])) == ["a", "b"]
    assert functions.sort_labels([]) == []


def test_sort_labels_reads_numbers_as_r_does():
    # what rwf's sort_labels() gives in R 4.6.2: as.numeric() reads hexadecimal, Inf in any case and spaces around
    # a number, not 1_000 or NaN; text ties in case put lower case first
    assert functions.sort_labels(["0x10", "9", "Inf", "-inf"]) == ["-inf", "9", "0x10", "Inf"]
    assert functions.sort_labels([" 3 ", "10", "2.5"]) == ["2.5", " 3 ", "10"]
    assert functions.sort_labels(["1_000", "2"]) == ["1_000", "2"]
    assert functions.sort_labels(["NaN", "2", "1"]) == ["1", "2", "NaN"]
    assert functions.sort_labels(["b", "A", "a", "B"]) == ["a", "A", "b", "B"]
    assert functions.sort_labels(["1e+05", "99999"]) == ["99999", "1e+05"]
    assert functions.sort_labels([True, False, None]) == ["FALSE", "TRUE"]


def test_factor_levels_follow_r_collation():
    # levels(factor(x)) and sort(x) in R 4.6.2 (ICU): accents after the plain letter, Greek too
    x = ["Åsa", "Ñandú", "nube", "straße", "Αλέξης", "Άννα", "έλενα", "ένα", "ενα", "ωραία",
         "Ωραία"]
    expected = ["Åsa", "Ñandú", "nube", "straße", "Αλέξης", "Άννα", "έλενα", "ενα", "ένα", "ωραία",
                "Ωραία"]
    assert pwf_rcompat.r_levels(x) == expected
    df = pd.DataFrame({"g": ["Ένας", "Δύο", "Ένας"]})
    assert list(functions.change_data_type(df, "factor")["g"].cat.categories) == ["Δύο", "Ένας"]
    columns = ["b", "A", "a", "é", "Z", "_x"]
    result = functions.comparison_combinations(pd.DataFrame([[1] * 6], columns=columns))
    assert list(pd.unique(result["X1"])) == ["_x", "a", "A", "b", "é", "Z"]


def test_matrices_and_named_vectors_as_rwf():
    # R: rbind_all(matrix(1:4, 2), data.frame(V2 = 5)) has columns V1 V2
    bound = functions.rbind_all(np.array([[1, 3], [2, 4]]), pd.DataFrame({"V2": [5]}))
    assert list(bound.columns) == ["V1", "V2"]
    assert bound["V2"].tolist() == [3, 4, 5]
    # R: c_bind(a = matrix(0:3, 2), b = 0:2) has columns a_1 a_2 b
    bound = functions.c_bind(a=np.array([[0, 2], [1, 3]]), b=[0, 1, 2])
    assert list(bound.columns) == ["a_1", "a_2", "b"]
    # R: min_max_index(c(a = 1, b = 3, c = 3)) keeps the names
    result = functions.min_max_index(pd.Series([1, 3, 3], index=list("abc")))
    assert result["max_index"].to_dict() == {"b": 2, "c": 3}
    assert result["min_index"].to_dict() == {"a": 1}
    with pytest.raises(ValueError, match="n < m"):  # R's combn on one name
        functions.comparison_combinations(pd.DataFrame(columns=["a"]))


def test_collation_of_letters_unicode_does_not_decompose_as_r():
    # R 4.6.2 (ICU 74): sort(x) with Danish, French, German, Polish, Turkish and polytonic Greek
    # letters, the cedilla before the ogonek, and the final sigma after the capital
    x = ["oz", "øre", "ore", "oe", "œuf", "Œ", "ae", "æble", "Æ", "áe", "strasse", "straße",
         "STRASSE", "dz", "đak", "ðe", "lz", "łza", "iz", "ıra", "j", "zz", "þorn", "σ", "ς", "Σ",
         "façade", "facąde", "fącade", "α", "ἀ", "ά", "ᾳ", "ᾶ", "αι"]
    expected = ["ae", "áe", "Æ", "æble", "đak", "ðe", "dz", "facąde", "façade", "fącade", "iz",
                "ıra", "j", "lz", "łza", "oe", "Œ", "œuf", "ore", "øre", "oz", "strasse",
                "STRASSE", "straße", "zz", "þorn", "α", "ἀ", "ά", "ᾶ", "ᾳ", "αι", "σ", "Σ", "ς"]
    assert pwf_rcompat.r_levels(x) == expected
    assert sorted(x, key=pwf_rcompat.r_collate_key) == expected
