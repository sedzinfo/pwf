"""
OpenNLP 1.5.3 port (pwf/_opennlp.py) against rwf's openNLP output: tag_pos on
varied texts must give the same string, and the tokenizer the same offsets.
References: tests/reference/tag_pos_*.csv, written by the TAG_POS section of make_reference.R.
"""
import pytest

from conftest import _load_reference
from pwf import _opennlp, ml_nlp


@pytest.fixture(scope="module")
def tag_pos_cases():
    texts = _load_reference("tag_pos_texts", keep_default_na=False)["text"].tolist()
    expected = _load_reference("tag_pos_expected", keep_default_na=False)
    return list(zip(texts, expected["POStagged"].tolist(), expected["POStags"].tolist()))


def _run(text):
    try:
        result = ml_nlp.tag_pos(text)
    except ValueError as error:  # rwf stops with an error; the reference keeps its message
        return "ERROR: " + str(error), ""
    return result["POStagged"], " ".join(result["POStags"])


def test_reference_has_many_varied_texts(tag_pos_cases):
    assert len(tag_pos_cases) >= 300
    assert any(t == "" for t, _, _ in tag_pos_cases) and any(len(t.split()) == 1 for t, _, _ in tag_pos_cases)
    assert sum(r.startswith("ERROR") for _, r, _ in tag_pos_cases) == 4  # "", " ", "\n \t" and a lone no-break space: no words


def test_tag_pos_equals_rwf_for_every_text(tag_pos_cases):
    wrong = [(text, expected, got) for text, expected, tags in tag_pos_cases
             for got in [_run(text)] if got != (expected, tags)]
    assert not wrong, f"{len(wrong)} of {len(tag_pos_cases)} differ, first: {wrong[0]}"


def test_token_offsets_equal_rwf(tag_pos_cases):
    spans = _load_reference("tag_pos_spans")
    tokenizer = _opennlp.get_tokenizer()
    assert spans["text_id"].nunique() >= 30
    for text_id, rows in spans.groupby("text_id"):
        text = tag_pos_cases[text_id - 1][0]
        # R: 1-based start, end included; Java: 0-based start, end excluded
        assert tokenizer.tokenize_pos(text) == [(s - 1, e) for s, e in zip(rows["start"], rows["end"])], text


def test_tokenizer_splits_punctuation_and_keeps_abbreviations():
    tokenizer = _opennlp.get_tokenizer()
    assert tokenizer.tokenize("Hello, world.") == ["Hello", ",", "world", "."]
    assert tokenizer.tokenize("It's 3.5% of U.S.A.") == ["It", "'s", "3.5", "%", "of", "U.S.A."]
    assert tokenizer.tokenize(" \n ") == []


def test_tag_pos_joins_several_texts_with_new_lines():
    assert ml_nlp.tag_pos(["One two.", "Three"]) == ml_nlp.tag_pos("One two.\nThree")


def test_tag_pos_without_words_fails_as_rwf_does():
    with pytest.raises(ValueError, match="no word token annotations found"):
        ml_nlp.tag_pos("  ")


def test_tag_pos_refuses_characters_above_u_ffff():
    # rwf: "arguments cannot be recycled to the same length" or shifted words, because Java counts an emoji as two
    with pytest.raises(ValueError, match="U\\+FFFF"):
        ml_nlp.tag_pos("I like \U0001F600 emoji.")


def test_model_probabilities_sum_to_one():
    model = _opennlp.get_pos_tagger().model
    probs = model.eval(["default", "w=cat", "suf=t", "p=the"])
    assert len(probs) == 45 and abs(sum(probs) - 1) < 1e-12
    assert model.outcomes[probs.index(max(probs))] == "NN"


def test_java_string_round_trip():
    text = "a\U0001F600b"
    assert len(_opennlp.to_java(text)) == 4 and _opennlp.from_java(_opennlp.to_java(text)) == text


def test_find_model_uses_the_environment_folder_and_explains_a_failure(tmp_path, monkeypatch):
    real = _opennlp.find_model(_opennlp.TOKEN_MODEL)
    (tmp_path / "en-token.bin").write_bytes(open(real, "rb").read())
    monkeypatch.setenv("PWF_OPENNLP_MODELS", str(tmp_path))
    _opennlp.find_model.cache_clear()
    try:
        assert _opennlp.find_model(_opennlp.TOKEN_MODEL) == str(tmp_path / "en-token.bin")
        # with no folder, no R and no cache the download is tried: make it fail without the network
        monkeypatch.setenv("PWF_OPENNLP_MODELS", str(tmp_path / "none"))
        monkeypatch.setattr(_opennlp, "_r_models_dir", lambda: None)
        monkeypatch.setattr(_opennlp, "_cache_dir", lambda: str(tmp_path / "cache"))
        monkeypatch.setattr(_opennlp, "MODEL_URLS", ["http://127.0.0.1:9/{name}"])
        _opennlp.find_model.cache_clear()
        with pytest.raises(RuntimeError, match="PWF_OPENNLP_MODELS"):
            _opennlp.find_model("en-pos-maxent.bin")
    finally:
        _opennlp.find_model.cache_clear()


@pytest.mark.parametrize("value, expected", [(123.5, "123.5/CD"), (5, "5/CD"), (float("nan"), "NA/NNP"), (None, "NA/NNP")])
def test_tag_pos_scalar_number_or_na(value, expected):
    # rwf (verified): tag_pos(123.5) is "123.5/CD", tag_pos(NA_character_) is "NA/NNP"
    assert ml_nlp.tag_pos(value)["POStagged"] == expected


def test_damaged_model_file_gives_clear_error(tmp_path):
    (tmp_path / "en-token.bin").write_bytes(b"junk")
    with pytest.raises(RuntimeError, match="not a valid zip"):
        _opennlp._read_zip(str(tmp_path / "en-token.bin"))
