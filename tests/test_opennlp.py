"""
OpenNLP 1.5.3 port (pwf/_opennlp.py) against rwf's openNLP output: tag_pos on
varied texts must give the same string, and the tokenizer the same offsets.
References: tests/reference/tag_pos_*.csv, written by the TAG_POS sections of make_reference.R.
"""
import os
import shutil
import subprocess
import zipfile

import pandas as pd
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


def test_tag_pos_copies_rwf_above_u_ffff():
    # rwf: Java counts an emoji as two units and R as one, so words shift, words past the end get no
    # tag, and sprintf() recycles the tags or stops (values from rwf::tag_pos)
    assert ml_nlp.tag_pos("\U0001F600") == {"POStagged": "\U0001F600/NN /NN", "POStags": ["NN"]}
    assert ml_nlp.tag_pos("Wow\U0001F389")["POStagged"] == "Wow\U0001F389/UH /UH"
    # Java's four words are R's "\U0001F600", " ", "" and "": two end inside the text, tags recycled
    assert ml_nlp.tag_pos("\U0001F600 \U0001F600") == {"POStagged": "\U0001F600/NN  /NN /NN /NN",
                                                     "POStags": ["NN", "NN"]}
    with pytest.raises(ValueError, match="^arguments cannot be recycled to the same length$"):
        ml_nlp.tag_pos("I like \U0001F600 emoji.")


def test_tag_pos_equals_rwf_on_emoji_and_more_texts():
    # 39 texts with emoji, 90 sentences with 1-3 characters above U+FFFF, 104 more new texts
    cases = _load_reference("tag_pos_more", keep_default_na=False)
    assert len(cases) == 233 and cases["POStagged"].str.startswith("ERROR").sum() == 113
    wrong = [(text, expected, got) for text, expected, tags in cases.itertuples(index=False)
             for got in [_run(text)] if got != (expected, tags)]
    assert not wrong, f"{len(wrong)} of {len(cases)} differ, first: {wrong[0]}"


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
    shutil.copyfile(real, tmp_path / "en-token.bin")  # copyfile closes both files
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


@pytest.mark.parametrize("value, expected", [
    (5.0, "5/CD"), (True, "TRUE/NN"), (False, "FALSE/NN"), (1e6, "1e+06/CD"), (0.1 + 0.2, "0.3/CD"),
    (1 / 3, "0.333333333333333/CD"), (-0.0, "0/CD"), (1e5, "1e+05/CD"), (1e5 + 0.1, "100000.1/CD"),
    (2.0 ** 31, "2147483648/CD"), (float("inf"), "Inf/NN"), (-float("inf"), "-Inf/."),
    ([1.5, None], "1.5/CD NA/NNP"), ([True, None], "TRUE/JJ NA/NNP"),
    (pd.Categorical(["level one"]), "level/NN one/CD"), (pd.NA, "NA/NNP")])
def test_tag_pos_writes_numbers_as_r(value, expected):
    # rwf: as.String() pastes as.character(): tag_pos(5) gives "5/CD", tag_pos(1e6) "1e+06/CD"
    assert ml_nlp.tag_pos(value)["POStagged"] == expected


@pytest.mark.parametrize("value", [[], ""])
def test_tag_pos_of_nothing_fails_as_rwf(value):
    # rwf: tag_pos(character(0)) and tag_pos(NULL) paste to "" and stop
    with pytest.raises(ValueError, match="no word token annotations found"):
        ml_nlp.tag_pos(value)


def test_damaged_model_file_gives_clear_error(tmp_path):
    (tmp_path / "en-token.bin").write_bytes(b"junk")
    with pytest.raises(RuntimeError, match="not a valid zip"):
        _opennlp._read_zip(str(tmp_path / "en-token.bin"))


def test_damaged_model_zip_names_the_file(tmp_path):
    # a zip with a bad checksum, or without the model entry, also gets the path and the advice
    real = _opennlp.find_model(_opennlp.TOKEN_MODEL)
    with open(real, "rb") as handle:
        data = bytearray(handle.read())
    data[len(data) // 2] ^= 0xFF
    flipped = tmp_path / "flipped.bin"
    flipped.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="flipped.bin is damaged .*delete it"):
        _opennlp.TokenizerME(str(flipped))
    other = tmp_path / "other.bin"
    with zipfile.ZipFile(other, "w") as archive:
        archive.writestr("x.txt", "hello")
    with pytest.raises(RuntimeError, match="other.bin has no readable pos.model"):
        _opennlp.POSTaggerME(str(other))


def test_r_models_dir_reads_its_marked_line_and_falls_back_to_r_home(monkeypatch):
    # text an .Rprofile prints must not be taken as the folder; without Rscript on PATH, R_HOME/bin
    found = []

    def which(name, path=None):
        found.append(path)
        return None if path is None else str(path) + "/Rscript"

    def run(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="Welcome to R\npwf_models:/r/models\n")

    monkeypatch.setenv("R_HOME", "/opt/R")
    monkeypatch.setattr(_opennlp.shutil, "which", which)
    monkeypatch.setattr(_opennlp.subprocess, "run", run)
    _opennlp._r_models_dir.cache_clear()
    try:
        assert _opennlp._r_models_dir() == "/r/models"
        assert found == [None, os.path.join("/opt/R", "bin")]
    finally:
        _opennlp._r_models_dir.cache_clear()


def test_r_models_dir_reads_a_folder_with_non_ascii_letters(tmp_path, monkeypatch):
    # R itself names the folder: openNLPdata in a library whose path has Greek letters
    _opennlp._r_models_dir.cache_clear()
    real = _opennlp._r_models_dir()
    if real is None:
        pytest.skip("needs Rscript and R's openNLPdata")
    lib = tmp_path / "\u0392\u03b9\u03b2\u03bb\u03b9\u03bf\u03b8\u03ae\u03ba\u03b7"
    lib.mkdir()
    try:
        os.symlink(os.path.dirname(real), lib / "openNLPdata", target_is_directory=True)
    except OSError:
        pytest.skip("cannot make a symbolic link here")
    monkeypatch.setenv("R_LIBS", str(lib))
    _opennlp._r_models_dir.cache_clear()
    try:
        assert _opennlp._r_models_dir() == os.path.join(str(lib), "openNLPdata", "models")
    finally:
        _opennlp._r_models_dir.cache_clear()
