import re

import numpy as np
import pandas as pd
import pytest

from conftest import _load_data, assert_matches_reference
from pwf import functions_strings as fs

WORDS = ["_hello world_", "TES.T", "a  b\tc", "mixed-Case_text", "x", "Long sentence that needs wrapping at twelve"]


def test_vectorised_string_helpers_match_rwf(reference):
    result = pd.DataFrame({
        "input": WORDS, "proper": fs.str_proper(WORDS), "aes": fs.str_aes(WORDS),
        "aes_plain": fs.str_aes(WORDS, proper=False), "right": fs.str_sub(WORDS, 3, "right"),
        "left": fs.str_sub(WORDS, 3, "left"), "squish": fs.str_squish(WORDS), "wrap": fs.str_wrap(WORDS, 12),
        "pad_left": fs.str_pad(WORDS, 8, "left", "*"), "pad_both": fs.str_pad(WORDS, 9, "both", "-"),
        "count_e": fs.str_count(WORDS, "e"), "count_fixed": fs.str_count(WORDS, fs.fixed(".")),
        "replace": fs.str_replace(WORDS, "[aeiou]", "#"), "replace_all": fs.str_replace_all(WORDS, "[aeiou]", "#"),
        "replace_fixed": fs.str_replace_all(WORDS, fs.fixed("."), "!"),
        "mgsub": fs.str_mgsub(WORDS, ["[.]", "_", "-"], "+"),
    })
    assert_matches_reference(result, reference("strings_vectorised", keep_default_na=False))


def test_str_split_matches_rwf(reference):
    assert_matches_reference(fs.str_split(["a/b/c", "d/e/f"], include_original=True), reference("str_split"))
    split = pd.DataFrame(fs.str_split_fixed(["a-b-c-d", "e-f", "g"], "-", 3), columns=["X1", "X2", "X3"])
    assert_matches_reference(split, reference("str_split_fixed", keep_default_na=False))


def test_str_split_edge_cases_match_rwf(reference):
    """R's strsplit() drops a trailing empty piece; matrix() refills the rows of ragged splits, with a warning;
    data.frame() names a one-column matrix after rwf's expression."""
    assert_matches_reference(fs.str_split(["a/b/", "c/d/"]), reference("str_split_trailing"))
    warning = reference("string_conditions").set_index("call")["message"]["str_split(ragged)"]
    with pytest.warns(UserWarning, match=re.escape(warning)):
        ragged = fs.str_split(["a/b", "c/d/e"])
    assert_matches_reference(ragged, reference("str_split_ragged"))
    assert_matches_reference(fs.str_split(["a", "b"], include_original=True), reference("str_split_one_piece"))


def test_str_split_df_matches_rwf(reference):
    df = pd.DataFrame({"X1": [10, 20], "b": ["u", "v"]}, index=["1/aa", "2/bb"])
    result = fs.str_split_df(df)  # data.frame() makes the names unique: the data's X1 becomes X1.1
    expected = reference("str_split_df_row")
    assert list(result.index) == expected["row"].tolist()
    assert_matches_reference(result, expected.drop(columns="row"))
    ids = pd.DataFrame({"id": ["x-1-p", "y-2-q"], "v": [1, 2]})
    assert_matches_reference(fs.str_split_df(ids, split="-", type="column", index=1, include_original=True),
                             reference("str_split_df_column"))
    assert_matches_reference(fs.str_split_df(ids, split="-", type="column", index="id", include_original=True),
                             reference("str_split_df_column"))
    # pandas' default index 0, 1, 2 is R's automatic row names 1, 2, 3
    assert_matches_reference(fs.str_split_df(pd.DataFrame({"v": [1, 2, 3]})), reference("str_split_df_automatic"))
    message = reference("string_conditions").set_index("call")["message"]["str_split_df(type = cell)"]
    with pytest.raises(ValueError, match=re.escape(message)):
        fs.str_split_df(ids, type="cell", index=1)


def test_str_trim_df_matches_rwf(reference):
    """strwrap() collapses whitespace but keeps two spaces after a sentence end."""
    df = pd.DataFrame({"s": ["  a   b  ", " c", "x.  y", "p\tq", "end?  Yes"], "t": ["u", " v ", "w  ", "z", ""]})
    assert_matches_reference(fs.str_trim_df(df), reference("str_trim_df", keep_default_na=False))
    # not copied: rwf turns numbers into text, missing values into "NA", and drops an all-numeric frame's columns
    kept = fs.str_trim_df(pd.DataFrame({"s": [" a ", None], "n": [1.5, 10.0]}))
    assert kept["s"].iloc[0] == "a" and pd.isna(kept["s"].iloc[1]) and kept["n"].tolist() == [1.5, 10.0]


def test_call_to_string_matches_rwf(reference):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    string_insurance = _load_data("insurance")  # the call names the data by its variable, as R's
    string_infert = _load_data("infert")
    calls = {
        "lm": smf.ols("charges ~ age + bmi", data=string_insurance).fit(),
        "glm_long": smf.glm("case ~ education + age + parity + induced + spontaneous + age:parity + age:induced",
                            data=string_infert, family=sm.families.Binomial()).fit(),
        "poisson": smf.glm("spontaneous ~ age + parity", data=string_infert, family=sm.families.Poisson()).fit(),
        "Call": {"Call": 'f(x = 1, y = "a b")'},
        "none": {"a": 1},
    }
    expected = reference("call_to_string", keep_default_na=False).set_index("case")["call"]
    for case, model in calls.items():
        assert fs.call_to_string(model) == expected[case], case


def test_output_separator_matches_rwf(reference, capsys):
    """The same lines as rwf, which print()s each text as [1] "..."."""
    fs.output_separator("TITLE", output="OUT", instruction="Read me", length=25)
    fs.output_separator("TITLE2", length=22.5)  # rep() cuts 22.5 and 11.25 to whole characters
    expected = [re.fullmatch(r'\[1\] "(.*)"', line).group(1) for line in reference("output_separator")["line"]]
    assert capsys.readouterr().out.splitlines() == expected


def test_replacement_follows_r_rules():
    """Values from rwf: gsub's options and R's replacement escapes (\\1 to \\9, a backslash before
    another character gives that character, \\U \\L \\E with perl), (?<name>...) groups."""
    assert fs.str_mgsub("aBc", ["b"], "X", ignore_case=True) == "aXc"
    assert fs.str_mgsub("abc", ["b"], "[\\0]") == "a[0]c"
    assert fs.str_mgsub("abc", ["b"], "\\$") == "a$c"
    assert fs.str_mgsub("abc", ["(a)", "b"], "<\\1>") == "<a><>c"
    assert fs.str_mgsub("a.b", ["."], "\\\\", fixed=True) == "a\\\\b"
    assert fs.str_mgsub("Hello", ["l"], "[\\0\\U\\0]", perl=True) == "He[00][00]o"
    assert fs.str_replace_all("a$b", "$", "\\$") == "a$b$"
    assert fs.str_replace_all("a1", "\\d", "\\d") == "ad"
    assert fs.str_replace_all("abc", "(?<x>b)", "\\U\\1") == "aBc"
    assert fs.str_replace_all("aabbcc", {"(a)": "\\1\\1", "b": "Y"}) == "aaaaYYcc"
    assert fs.str_replace("hello world", "(o)( w)?", "\\U\\1\\E\\2|\\L\\2") == "hellO w| world"
    assert fs.str_replace("x1y2", "(\\d)", "n\\1\\") == "xn1y2"


def test_split_count_sub_follow_r():
    """Values from rwf: strsplit's and gregexpr's handling of empty matches, substr's arithmetic."""
    assert fs.str_split_fixed("abc", "", 3).tolist() == [["a", "b", "c"]]
    assert fs.str_split_fixed("abc", "", 2).tolist() == [["a", "bc"]]
    assert fs.str_split_fixed("a b", "(?= )", 2).tolist() == [["a", " b"]]
    assert fs.str_split_fixed("a b c", "(?= )", 3).tolist() == [["a", " ", "b c"]]
    assert fs.str_split_fixed("xay", "a*", 4).tolist() == [["x", "", "y", ""]]
    assert fs.str_split_fixed("xay", "a*", 2).tolist() == [["x", "ay"]]
    assert fs.str_split_fixed([None], "b", 2).tolist() == [["", ""]]
    assert [fs.str_count("abc", ""), fs.str_count("abc", "x*"), fs.str_count("", "x*")] == [3, 3, 1]
    assert fs.str_sub("abc", -1, "left") == ""
    assert fs.str_sub("abc", 2.5, "left") == "ab"
    assert fs.str_sub("abc", 2.5, "right") == "abc"
    assert fs.str_sub(["ab", None, "cde"], 2, "right") == ["ab", None, "de"]
    assert fs.str_sub(123456, 2, "left") == "12"
    assert fs.str_sub(1e5, 2, "right") == "05"  # as.character(1e5) is "1e+05"
    assert fs.str_sub(pd.Categorical(["abc"]), 2, "left") == ["ab"]
    with pytest.raises(TypeError, match="'nchar\\(\\)' requires a character vector"):
        fs.str_sub(pd.Series(["abc"], dtype="category"), 2, "right")


def test_numbers_and_missing_values_as_in_rwf():
    """Values from rwf: numbers are read as text; NA stays NA, becomes "NA" or fails."""
    assert fs.str_squish(["  a   b ", None]) == ["a b", None]
    assert fs.str_squish([1, 2]) == ["1", "2"]
    assert fs.str_pad(5, 3) == "5  "
    assert fs.str_pad([1.5, 2], 5) == ["1.5  ", "2    "]
    assert fs.str_wrap([12.5, None]) == ["12.5", "NA"]
    assert fs.str_proper([1, 2, 3]) == ["1", "2", "3"]
    assert fs.str_proper(None) == "NANA"
    assert fs.str_aes(["a.b", None]) == ["A b", "NANA"]
    assert fs.str_aes(12.5) == "12 5"
    assert fs.str_replace_all(["ab", None], "a", "x") == ["xb", None]
    assert fs.str_replace(["ab", None], "a", "x") == ["xb", None]
    assert fs.str_replace_all([1, 2], "1", "x") == ["x", "2"]
    assert fs.str_count(["aa", None], "a") == [2, None]
    assert fs.str_count([1101, 22], "1") == [3, 0]
    assert fs.str_count(pd.Categorical(["a;b", "c"]), fs.fixed(";")) == [1, 0]
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        fs.str_pad(None, 3)


def test_str_proper_maps_one_character_to_one():
    """rwf: toupper() and tolower() keep characters whose case takes two characters."""
    result = fs.str_proper(["ßeta", "ﬁsh", "ŉx", "İSTANBUL", "ABΣ"])
    assert result == ["ßeta", "ﬁsh", "ŉx", "İstanbul", "Abσ"]


def test_str_split_fails_as_rwf_without_parts():
    with pytest.raises(IndexError, match="subscript out of bounds"):
        fs.str_split([])
    with pytest.raises(ValueError, match="data is too long"):
        fs.str_split(["", "a/b"])


def test_replacement_case_and_named_references_as_rwf():
    """Values from rwf: \\U and \\L map one character to one, as toupper() and tolower();
    \\k<name>, \\k{name} and \\k'name' refer to a named group."""
    assert fs.str_replace_all("straße", "(.+)", "\\U\\1") == "STRAßE"
    assert fs.str_replace_all("ǅx ﬁ", "(.+)", "\\U\\1") == "ǄX ﬁ"
    assert fs.str_replace_all("ᾳ", "(.)", "\\U\\1") == "ᾼ"
    assert fs.str_replace_all("İX", "(.+)", "\\L\\1") == "ix"
    assert fs.str_replace_all("ΑΣ", "(.+)", "\\L\\1") == "ασ"
    assert fs.str_replace_all("aa-bb", "(?<p>[ab])\\k{p}", "X") == "X-X"
    assert fs.str_replace_all("aa-bb", "(?<p>[ab])\\k'p'", "X") == "X-X"
    assert fs.str_replace_all("a\\k<p>", "(?<p>a)\\\\k<p>", "X") == "X"
    assert fs.str_count("abab", "(?<p>a)b\\k<p>") == 1


def test_str_mgsub_input_as_rwf():
    """Values from rwf: one pattern is one string, numbers and factors are read as text, NA stays
    NA, and ignore.case with fixed is ignored with gsub's warning."""
    assert fs.str_mgsub("abcab", "ab", "X") == "XcX"
    assert fs.str_mgsub([123, 45.5], "5", "x") == ["123", "4x.x"]
    assert fs.str_mgsub(None, "a", "x") is None
    assert fs.str_mgsub(pd.Categorical(["ab", "b"]), "b", "x") == ["ax", "x"]
    assert fs.str_mgsub(["ab", None], "a", "x", fixed=True) == ["xb", None]
    with pytest.warns(UserWarning, match="argument 'ignore.case = TRUE' will be ignored"):
        assert fs.str_mgsub("aBc", ["b"], "X", ignore_case=True, fixed=True) == "aBc"


def test_str_squish_uses_r_white_space():
    """rwf's gsub("\\s+", " ") and trimws(): NBSP, U+2007, U+202F and U+0085 are not white space
    in R (they are in Python), U+2003 and tab are."""
    assert fs.str_squish(" \u00a0a\u00a0 ") == "\u00a0a\u00a0"
    assert fs.str_squish("\u00a0 \u2007x\u202f\u0085") == "\u00a0 \u2007x\u202f\u0085"
    assert fs.str_squish(" a\u2003\u2003b\t") == "a b"
    assert fs.str_squish(pd.Series(["Ab ", None], dtype="string")) == ["Ab", pd.NA]


def test_str_split_fixed_reads_numbers_as_text():
    """Values from rwf: str_split_fixed() splits as.character() of numbers and factors."""
    assert fs.str_split_fixed(1234, "", 2).tolist() == [["1", "234"]]
    assert fs.str_split_fixed([1.5, 22], fs.fixed("."), 2).tolist() == [["1", "5"], ["22", ""]]
    assert fs.str_split_fixed(pd.Categorical(["t1.m1", "t2.self.report"]), "\\.", 2).tolist() == [
        ["t1", "m1"], ["t2", "self.report"]]


def test_str_split_fixed_keeps_the_rest_as_rwf():
    """Values from rwf, as stringr::str_split_fixed(): the last column keeps the rest of a string
    with more pieces, separators at its end included; n=inf gives as many columns as the longest
    split, and a separator at the end of a string adds none."""
    assert fs.str_split_fixed(["b,c,", ",,"], ",", 2).tolist() == [["b", "c,"], ["", ","]]
    assert fs.str_split_fixed("Αθήνα.Πάτρα.Χανιά", fs.fixed("."), 2).tolist() == [["Αθήνα", "Πάτρα.Χανιά"]]
    assert fs.str_split_fixed(["a.b", "x.y", "z"], fs.fixed("."), 1).tolist() == [["a.b"], ["x.y"], ["z"]]
    assert fs.str_split_fixed(["A,B,C", "B", "A,C"], ",", np.inf).tolist() == [
        ["A", "B", "C"], ["B", "", ""], ["A", "C", ""]]
    assert fs.str_split_fixed(["a,b,", "c"], ",", np.inf).tolist() == [["a", "b"], ["c", ""]]
    assert fs.str_split_fixed([None, ""], ",", np.inf).tolist() == [[""], [""]]


# the strings and patterns of make_reference.R's str_split_fixed_grid and str_count_grid
GRID_STRINGS = [".a.b.", "..", "a..b", "a.b.c.d", None, "", "α.β.γ", "a+b|c", "a(b)c\\d",
                "a$b^c", "a b  c", " a b ", "aXbxc"]


def _grid_pattern(pattern, is_fixed):
    return fs.fixed(pattern) if is_fixed else pattern


def test_str_split_fixed_edge_cases_match_rwf(reference):
    """rwf's str_split_fixed() on starts, ends, doubled separators, NA, "", Greek, regex
    specials and zero-length matches, with n = 1, 2, 3 and Inf."""
    expected = reference("str_split_fixed_grid", keep_default_na=False)
    for (pattern, is_fixed, n), cells in expected.groupby(["pattern", "fixed", "n"], sort=False):
        result = fs.str_split_fixed(GRID_STRINGS, _grid_pattern(pattern, is_fixed), float(n))
        want = np.full((cells["row"].max(), cells["col"].max()), "", dtype=object)
        want[cells["row"] - 1, cells["col"] - 1] = cells["value"]
        assert result.tolist() == want.tolist(), (pattern, is_fixed, n)


def test_str_count_edge_cases_match_rwf(reference):
    """rwf's str_count() on the same strings: NA stays NA; gregexpr() moves on one byte after an
    empty match, so "" and "β?" count a Greek letter twice."""
    expected = reference("str_count_grid", keep_default_na=False)
    for (pattern, is_fixed), rows in expected.groupby(["pattern", "fixed"], sort=False):
        result = fs.str_count(GRID_STRINGS, _grid_pattern(pattern, is_fixed))
        want = [None if v == "NA" else int(v) for v in rows["count"]]
        assert result == want, (pattern, is_fixed)


def test_str_count_counts_empty_matches_per_byte_as_rwf():
    """Values from rwf (gregexpr(perl = TRUE) and fixed = TRUE): after an empty match the search
    moves on one byte; inside a character an anchor or a lookaround sees its bytes."""
    assert fs.str_count(["abc", "αβ", ""], fs.fixed("")) == [3, 4, 1]
    assert fs.str_count("Αθήνα.Πάτρα.Χανιά", "") == 32
    assert fs.str_count("\U0001F600a", "") == 5
    cases = {"(?=β)": 1, "(?<=α)": 1, "$": 1, "^": 1, "α*": 4, "β?": 4, "(?=.)": 5}
    assert {p: fs.str_count("α.β", p) for p in cases} == cases
    assert [fs.str_count("ααa", "a*"), fs.str_count("αβ", "(?!x)"),
            fs.str_count("αβγ", "x*")] == [5, 4, 6]
    assert [fs.str_count("aαb", "(?=b)"), fs.str_count("αa.β", "(?<=a)"),
            fs.str_count("α", "[^a]*")] == [1, 1, 1]


def test_str_count_lookbehind_inside_a_character_as_rwf():
    """Values from rwf: a search that starts inside a character tries that byte only, where a
    lookbehind sees the whole character, then goes on from the next character."""
    x = ["αα", "😀😀", "αβα", "aαa", "ααα", "αa", "αβ", "😀a😀"]
    cases = {"(?<=α)": [2, 0, 2, 1, 4, 1, 1, 0], "(?<!α)": [1, 8, 2, 3, 1, 2, 2, 9],
             "(?<=αβ)": [0, 0, 1, 0, 0, 0, 1, 0], "(?<=😀)": [0, 4, 0, 0, 0, 0, 0, 2],
             "(?<!😀)": [4, 1, 6, 4, 6, 3, 4, 2], "(?<=[α😀])": [2, 4, 2, 1, 4, 1, 1, 2],
             "(?<=.)": [2, 4, 4, 3, 4, 1, 2, 5], "(?<!a)": [4, 8, 6, 2, 6, 3, 4, 6],
             "(?<=α)β?": [2, 0, 2, 1, 4, 1, 1, 0], "(?<![^α])": [4, 1, 4, 2, 6, 3, 3, 1],
             "(?=α)": [2, 0, 2, 1, 3, 1, 1, 0], "(?!α)": [1, 8, 3, 2, 1, 1, 2, 9]}
    assert {p: fs.str_count(x, p) for p in cases} == cases

def test_str_split_fixed_names_and_n_as_rwf():
    """Values from rwf: names become row names; a fractional n is truncated, the rest kept only
    after more than n pieces; n below 1 fails; a missing n acts as Inf."""
    named = fs.str_split_fixed(pd.Series(["a.b", "c", "d.e.f"], index=["p", "q", "r"]),
                               fs.fixed("."), 2)
    assert list(named.index) == ["p", "q", "r"]
    assert named.values.tolist() == [["a", "b"], ["c", ""], ["d", "e.f"]]
    unnamed = fs.str_split_fixed(pd.Series(["a.b", None], index=["p", ""]), "\\.", 3)
    assert list(unnamed.index) == ["p", ""]
    x = ["a.b.", "a.b.c", "a", None]
    assert fs.str_split_fixed(x, fs.fixed("."), 2.5).tolist() == [
        ["a", "b"], ["a", "b.c"], ["a", ""], ["", ""]]
    assert fs.str_split_fixed(x, fs.fixed("."), 1.5).tolist() == [["a.b."], ["a.b.c"], ["a"], [""]]
    assert fs.str_split_fixed(x, fs.fixed("."), None).tolist() == [
        ["a", "b", ""], ["a", "b", "c"], ["a", "", ""], ["", "", ""]]
    with pytest.raises(ValueError, match="argument must be coercible to non-negative integer"):
        fs.str_split_fixed(x, fs.fixed("."), 0.5)
    with pytest.raises(ValueError, match="argument must be coercible to non-negative integer"):
        fs.str_split_fixed([], ",", 0)
    with pytest.raises(ValueError, match="invalid 'length' argument"):
        fs.str_split_fixed(x, fs.fixed("."), -1)
    with pytest.raises(ValueError, match="argument must be coercible to non-negative integer"):
        fs.str_split_fixed(x, fs.fixed("."), -0.5)
    assert fs.str_split_fixed(x, fs.fixed("."), -np.inf).tolist() == [
        ["a", "b", ""], ["a", "b", "c"], ["a", "", ""], ["", "", ""]]
    assert fs.str_split_fixed([], ",", 2).shape == (0, 2)
    assert fs.str_split_fixed([], ",", np.inf).shape == (0, 1)
    assert fs.str_split_fixed([True, None], "R", 2).tolist() == [["T", "UE"], ["", ""]]
    assert fs.str_split_fixed(["abc", "αβ"], fs.fixed(""), np.inf).tolist() == [
        ["a", "b", "c"], ["α", "β", ""]]
    assert fs.str_split_fixed("a1b22c", "[0-9]+", np.inf).tolist() == [["a", "b", "c"]]
    assert fs.str_split_fixed("aXbxc", "(?i)x", 2).tolist() == [["a", "bxc"]]
    counts = fs.str_count(pd.Categorical(["a;b", None]), fs.fixed(";"))
    assert counts[0] == 1 and pd.isna(counts[1])
    assert fs.str_count([True, False], "T") == [1, 0]
    assert fs.str_count([], "1") == []
