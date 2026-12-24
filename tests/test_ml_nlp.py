import numpy as np
import pandas as pd
import pytest

from conftest import assert_matches_reference
from pwf import ml_nlp

# Penn Treebank tags, the tag set of Apache OpenNLP
PENN_TAGS = {"CC", "CD", "DT", "EX", "FW", "IN", "JJ", "JJR", "JJS", "LS", "MD", "NN", "NNS", "NNP", "NNPS", "PDT",
             "POS", "PRP", "PRP$", "RB", "RBR", "RBS", "RP", "SYM", "TO", "UH", "VB", "VBD", "VBG", "VBN", "VBP",
             "VBZ", "WDT", "WP", "WP$", "WRB", ".", ",", ":", "(", ")", "``", "''", "$", "#", "-LRB-", "-RRB-"}


@pytest.fixture(scope="module")
def nlp_texts():
    from conftest import _load_reference
    return _load_reference("nlp_texts")["text"].tolist()


def test_clear_text(nlp_texts, reference):
    assert ml_nlp.clear_text(nlp_texts) == reference("clear_text", keep_default_na=False)["text"].tolist()


def test_clear_stopwords(nlp_texts, reference):
    assert ml_nlp.clear_stopwords(nlp_texts) == reference("clear_stopwords", keep_default_na=False)["text"].tolist()


def test_clear_text_accepts_one_string():
    assert ml_nlp.clear_text("Hello, World 42!") == ["hello world"]


def test_clear_text_keeps_missing_values():
    """rwf: gsub() and tolower() keep NA: clear_text(c("A b", NA)) is c("a b", NA), clear_stopwords(c("The cat", NA))
    c("the cat", NA) (stopwords are matched case-sensitively)."""
    assert ml_nlp.clear_text(["A b", None]) == ["a b", None]
    result = ml_nlp.clear_stopwords(["The cat", float("nan")])
    assert result[0] == "the cat" and np.isnan(result[1])


def test_clear_text_uses_r_punctuation_class():
    """rwf on Linux (glibc's [[:punct:]] and R's \\s): combining marks and vowel signs are letters,
    superscripts, fractions, circled digits, NBSP and U+2007 punctuation, U+0085 neither."""
    texts = ["हिन्दी भाषा", "สวัสดี", "مَرْحَبًا", "x²", "① ⅕ x³", "Γειά σου, κόσμε! 42",
             "a\u00a0b\u2007c\u3000d\u0085e"]
    expected = ["हिन दी भाषा", "สวัสดี", "مَرْحَبًا", "x", "x", "γειά σου κόσμε", "a b c d\u0085e"]
    assert ml_nlp.clear_text(texts) == expected


def test_compute_text_similarity(nlp_texts, reference):
    expected = reference("compute_text_similarity")
    words = [t.split(" ") for t in nlp_texts]
    for _, row in expected.iterrows():
        result = ml_nlp.compute_text_similarity(words[int(row["i"]) - 1], words[int(row["j"]) - 1])
        assert_matches_reference(result, expected.loc[[row.name]].drop(columns=["i", "j"]).reset_index(drop=True))


def test_compute_tversky_index(reference):
    cases = [(["a", "b", "c", "d"], ["b", "c", "d", "e"], 0.5, 0.5), (["a", "b", "c", "d"], ["b", "c", "d", "e"], 1, 1),
             (["a", "b", "c", "d"], ["b", "c", "d", "e"], 0.9, 0.1), (["a", "a", "b"], ["b", "b", "c"], 0.5, 0.5),
             ([1, 2, 3], ["2", "3", "4"], 0.5, 0.5), (["a", "b"], ["c", "d"], 0.5, 0.5)]
    result = [ml_nlp.compute_tversky_index(x, y, alpha=a, beta=b) for x, y, a, b in cases]
    np.testing.assert_allclose(result, reference("compute_tversky_index")["value"], rtol=1e-12)


def test_stat_word_char(nlp_texts, reference):
    try:
        result = ml_nlp.stat_word_char(nlp_texts)
    except FileNotFoundError:
        pytest.skip("no hunspell en_US dictionary on this machine")
    assert_matches_reference(result, reference("stat_word_char"))


def test_tag_pos(nlp_texts, reference):
    """The OpenNLP port gives rwf's tags exactly (many more texts in test_opennlp.py)."""
    result = ml_nlp.tag_pos(nlp_texts[2:5])
    expected = reference("tag_pos")["tag"].tolist()
    assert result["POStags"] == expected
    assert set(result["POStags"]) <= PENN_TAGS
    assert result["POStagged"].split(" ")[0] == "All/" + result["POStags"][0]


def test_compute_tversky_index_of_empty_sets_is_nan():
    """rwf: compute_tversky_index(character(0), character(0)) is 0 / 0 = NaN (clear_text("123") splits into nothing)."""
    assert np.isnan(ml_nlp.compute_tversky_index([], []))
    assert ml_nlp.compute_tversky_index([], ["a", "b"]) == 0


def test_clear_text_case_and_input_as_rwf():
    """Values from rwf: tolower() maps one character to one; numbers are text, NA stays NA."""
    assert ml_nlp.clear_text("ßA ΣΑΣ") == ["ßa σασ"]
    assert ml_nlp.clear_text("İ") == ["i"]
    assert ml_nlp.clear_text(123.5) == [""]
    assert ml_nlp.clear_text(["a", None]) == ["a", None]
    assert ml_nlp.clear_stopwords("a.b cat", stopwords="c.t") == [""]
    assert ml_nlp.clear_stopwords(["the cat", None]) == ["cat", None]


def test_compute_text_similarity_with_na_as_rwf():
    """rwf: intersect() keeps NA as a value, table() drops it from the weights."""
    result = ml_nlp.compute_text_similarity(["a", None], [None, "a"]).iloc[0].tolist()
    assert result == [1, 2, 1, 0, 0, 2, 2]


def test_stat_word_char_missing_and_number_as_rwf():
    try:
        result = ml_nlp.stat_word_char([None, 1234])
    except FileNotFoundError:
        pytest.skip("no hunspell en_US dictionary on this machine")
    assert result.iloc[0].tolist()[0] == 1 and result.iloc[0, 1:5].isna().all()
    assert result.iloc[1].tolist() == pytest.approx([0, np.nan, np.nan, -np.inf, np.inf, 0],
                                                    nan_ok=True)
    assert result["spell_error"].tolist() == [0, 0]


def _doctest_failures(function):
    """Failures of the function's docstring examples run as doctests in its module's namespace."""
    import doctest
    test = doctest.DocTestParser().get_doctest(function.__doc__, dict(vars(ml_nlp)),
                                               function.__name__, None, 0)
    return doctest.DocTestRunner().run(test).failed


def test_compute_text_similarity_example_shows_rwf():
    """rwf's example; R 4.6.2: tversky, intersect, intersect_weight, setdiff1, setdiff2, lengtht1,
    lengtht2 of text1 with text1 to text4 (the docstring prints these)."""
    assert _doctest_failures(ml_nlp.compute_text_similarity) == 0
    words = "word_one word_two word_three".split(" ")
    text3 = ("All the Lorem Ipsum generators on the Internet tend to repeat predefined \n"
             "chunks as necessary, making this the first true generator on the Internet.")
    text3 = text3.split(" ")
    np.testing.assert_allclose(ml_nlp.compute_text_similarity(words, words).iloc[0],
                               [1, 3, 3, 0, 0, 3, 3])
    np.testing.assert_allclose(ml_nlp.compute_text_similarity(words, text3).iloc[0],
                               [0, 0, 0, 3, 20, 3, 24])


def test_stat_word_char_example_shows_rwf():
    """rwf's example; R 4.6.2: words 32, mean_char 5.21875, sd_char 2.80246866979121, max_char 10,
    min_char 1, spell_error 4."""
    text = ("There are many variations of passages of Lorem Ipsum available,\n"
            "but the majority have suffered alteration in some form, by injected humour,\n"
            "or randomised words which don't look even slightly believable.")
    try:
        result = ml_nlp.stat_word_char(text)
    except FileNotFoundError:
        pytest.skip("no hunspell en_US dictionary on this machine")
    np.testing.assert_allclose(result.iloc[0], [32, 5.21875, 2.80246866979121, 10, 1, 4],
                               rtol=1e-13)
    assert _doctest_failures(ml_nlp.stat_word_char) == 0


def test_clear_text_keeps_pandas_missing_values():
    """rwf: clear_text(c("Ab", NA)) is c("ab", NA); pandas' NA is R's NA, not the text "<NA>"."""
    texts = pd.Series(["Ab", None], dtype="string")
    assert ml_nlp.clear_text(texts) == ["ab", pd.NA]
    assert ml_nlp.clear_stopwords(texts) == ["ab", pd.NA]
    assert ml_nlp.clear_text(pd.NA) == [pd.NA]


def test_stat_word_char_column_types_as_rwf(reference):
    """small_stat_word_char_classes of make_reference.R: R's integer columns are integers here, its
    numeric columns floats; an integer column with NA is a float column (pandas has no integer
    NA)."""
    text = ("There are many variations of passages of Lorem Ipsum available,\n"
            "but the majority have suffered alteration in some form, by injected humour,\n"
            "or randomised words which don't look even slightly believable.")
    texts = {"example": text, "missing_and_number": [None, "1234"], "with_missing": [text, None],
             "with_empty": [text, ""], "all_missing": [None, None], "empty": ""}
    expected = reference("small_stat_word_char_classes")
    for case, value in texts.items():
        try:
            result = ml_nlp.stat_word_char(value)
        except FileNotFoundError:
            pytest.skip("no hunspell en_US dictionary on this machine")
        rows = expected[expected["case"] == case]
        assert list(result.columns) == rows["column"].tolist()
        for _, row in rows.iterrows():
            kind = result[row["column"]].dtype.kind
            if row["class"] == "integer" and not row["has_na"]:
                assert kind == "i", (case, row["column"])
            else:
                assert kind == "f", (case, row["column"])
