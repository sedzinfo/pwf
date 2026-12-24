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
        # the manifest of the POS model: without one, the manifest check fails first
        with zipfile.ZipFile(_opennlp.find_model(_opennlp.POS_MODEL)) as model:
            archive.writestr("manifest.properties", model.read("manifest.properties"))
    with pytest.raises(RuntimeError, match="other.bin has no readable pos.model"):
        _opennlp.POSTaggerME(str(other))


def _crafted_model(tmp_path, model, manifest_extra=b"", tagdict=None, replace=None):
    with zipfile.ZipFile(_opennlp.find_model(model)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries["manifest.properties"] += manifest_extra
    if replace is not None:  # (old, new) in the manifest; (None, None) drops the manifest
        if replace[0] is None:
            del entries["manifest.properties"]
        else:
            entries["manifest.properties"] = entries["manifest.properties"].replace(*replace)
    if tagdict is not None:
        entries["tags.tagdict"] = tagdict
    path = tmp_path / f"crafted{len(list(tmp_path.iterdir()))}.bin"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return str(path)


_SPLIT = ["Hello", ",", "world", ".", "café", ",", "a\\b", "x.y"]
_WHOLE = ["Hello,", "world.", "café,", "a\\b", "x.y"]


@pytest.mark.parametrize("extra, expected", [
    # openNLP 0.2-8 (OpenNLP 1.5.3) in R on the same crafted manifests, 24/12/2026:
    # Java reads manifest.properties as java.util.Properties (ISO-8859-1)
    (b"Comment=caf\xe9\n", _SPLIT),
    (b"alphaNumericPattern=^.+$\n", _WHOLE),
    (b"alphaNumericPattern=^.+$ \n", _SPLIT),  # the trailing space is kept
    (b"alphaNumericPattern=^\\\\S+$\n", _WHOLE),
    (b"alphaNumericPattern:^.+$\n", _WHOLE),
    (b"  alphaNumericPattern  ^.+$\n", _WHOLE),
    (b"alphaNumericPattern=^.\\\n   +$\n", _WHOLE),
    (b"alphaNumericPattern=^\\u002E+$\n", _WHOLE),
    (b"alphaNumeric\\Pattern = ^.+$\n", _WHOLE),
    (b"!alphaNumericPattern=^.+$\n", _SPLIT),
    (b"#comment \\\nalphaNumericPattern=^.+$\n", _WHOLE),
    (b"\ralphaNumericPattern=^.+$\r", _WHOLE),
    (b"useAlphaNumericOptimization=TRUE \nalphaNumericPattern=^.+$\n", _SPLIT),
    (b"useAlphaNumericOptimization=TrUe\nalphaNumericPattern=^.+$\n", _WHOLE),
])
def test_tokenizer_reads_the_manifest_as_java_does(tmp_path, extra, expected):
    path = _crafted_model(tmp_path, _opennlp.TOKEN_MODEL, extra)
    assert _opennlp.TokenizerME(path).tokenize("Hello, world. café, a\\b x.y") == expected


@pytest.mark.parametrize("extra, message", [
    # R: PatternSyntaxException and "Malformed \uxxxx encoding."
    (b"alphaNumericPattern=[a-z\n", "has an alphaNumericPattern that Python cannot compile"),
    (b"alphaNumericPattern=^\\u00G+$\n", r"has no readable manifest.properties \(Malformed"),
])
def test_tokenizer_with_a_bad_manifest_names_the_file(tmp_path, extra, message):
    path = _crafted_model(tmp_path, _opennlp.TOKEN_MODEL, extra)
    with pytest.raises(RuntimeError, match=r"crafted0.bin " + message + ".*delete it"):
        _opennlp.TokenizerME(path)


_HEAD = b'<?xml version="1.0" encoding="UTF-8"?>\n<dictionary>\n'


def test_pos_tagger_reads_crafted_files_as_java_does(tmp_path):
    words = ["The", "brave", "café", "sleeps", "."]
    # R: DT JJ NN NNS . with a Latin-1 manifest, VB for café from a Latin-1 tag dictionary
    path = _crafted_model(tmp_path, _opennlp.POS_MODEL, b"Comment=caf\xe9\n")
    assert _opennlp.POSTaggerME(path).tag(words) == ["DT", "JJ", "NN", "NNS", "."]
    latin = (b'<?xml version="1.0" encoding="ISO-8859-1"?>\n<dictionary>\n'
             b'<entry tags="VB">\n<token>caf\xe9</token>\n</entry>\n</dictionary>\n')
    path = _crafted_model(tmp_path, _opennlp.POS_MODEL, tagdict=latin)
    assert _opennlp.POSTaggerME(path).tag(words) == ["DT", "JJ", "VB", "NNS", "."]


@pytest.mark.parametrize("tagdict", [
    # R fails on each: InvalidFormatException (not XML, bad UTF-8, two tokens),
    # NullPointerException (no tags) and IllegalArgumentException (no token)
    b"this is not xml",
    _HEAD + b'<entry tags="VB">\n<token>caf\xe9</token>\n</entry>\n</dictionary>\n',
    _HEAD + b'<entry tags="JJ">\n<token>brave</token><token>cat</token>\n</entry>\n</dictionary>\n',
    _HEAD + b"<entry>\n<token>brave</token>\n</entry>\n</dictionary>\n",
    _HEAD + b'<entry tags="JJ">\n</entry>\n</dictionary>\n',
])
def test_pos_tagger_with_a_bad_tag_dictionary_names_the_file(tmp_path, tagdict):
    path = _crafted_model(tmp_path, _opennlp.POS_MODEL, tagdict=tagdict)
    with pytest.raises(RuntimeError, match="crafted0.bin has no readable tags.tagdict .*delete it"):
        _opennlp.POSTaggerME(path)


_VERSION = b"OpenNLP-Version=1.5.0"


@pytest.mark.parametrize("replace, refused", [
    # openNLP 0.2-8 (OpenNLP 1.5.3) in R, 24/12/2026: BaseModel and TokenizerFactory refuse
    # these manifests (InvalidFormatException, or NullPointerException without a manifest)
    ((None, None), "has no manifest.properties"),
    ((_VERSION + b"\n", b""), "has no OpenNLP-Version"),
    *[((_VERSION, b"OpenNLP-Version=" + version), "OpenNLP-Version that OpenNLP cannot read")
      for version in (b"abc", b"1.5", b"1.5.x", b"1.5.0 ", b"1.5.3.1", b"1.5.-1", b"1..0", b"1.5.",
                      b"1.5.0x-SNAPSHOT", b"-1.5.0", b"1.-5.0", b"1.5.2147483648", b"1.5.1_0")],
    *[((_VERSION, b"OpenNLP-Version=" + version), "which OpenNLP 1.5.3 does not load")
      for version in (b"1.6.0", b"1.4.0", b"2.5.0", b"1.5.0-SNAPSHOT", b"1.5.0--SNAPSHOT")],
    ((b"Language=en\n", b""), "has no Language"),
    ((b"Component-Name=TokenizerME\n", b""), "has no Component-Name"),
    ((b"Component-Name=TokenizerME", b"Component-Name=POSTaggerME"), "is not a TokenizerME model"),
    ((b"Component-Name=TokenizerME", b"Component-Name=TokenizerME "), "is not a TokenizerME model"),
    ((b"Language=en", b"Language=en\nfactory=foo.Bar"), "needs the factory class foo.Bar"),
    ((b"useAlphaNumericOptimization=true\n", b""), "has no useAlphaNumericOptimization"),
    # and load these
    *[((_VERSION, b"OpenNLP-Version=" + version), None)
      for version in (b"01.05.0", b"+1.5.0", b"1.5.0-beta", b"1.5.99", b"1.5.0-SNAPSHOTx",
                      b"\\u0031.5.0", b"1.5.\\u0663")],
    ((b"Language=en", b"Language="), None),
    ((b"Manifest-Version=1.0\n", b""), None),
    ((b"useAlphaNumericOptimization=true", b"useAlphaNumericOptimization="), None),
    ((b"Language=en", b"Language=en\nfactory=opennlp.tools.tokenize.TokenizerFactory"), None),
])
def test_tokenizer_checks_the_manifest_as_java_does(tmp_path, replace, refused):
    path = _crafted_model(tmp_path, _opennlp.TOKEN_MODEL, replace=replace)
    if refused is None:
        assert _opennlp.TokenizerME(path).tokenize("Hello, world. café, a\\b x.y") == _SPLIT
    else:
        with pytest.raises(RuntimeError, match=r"crafted0.bin .*" + refused + ".*delete it"):
            _opennlp.TokenizerME(path)


@pytest.mark.parametrize("replace, refused", [
    # R, as above, with the POS model
    ((None, None), "has no manifest.properties"),
    ((_VERSION, b"OpenNLP-Version=1.4.0"), "which OpenNLP 1.5.3 does not load"),
    ((b"Language=en\n", b""), "has no Language"),
    ((b"Component-Name=POSTaggerME\n", b""), "has no Component-Name"),
    ((b"Component-Name=POSTaggerME", b"Component-Name=TokenizerME"), "is not a POSTaggerME model"),
    ((b"Language=en", b"Language=en\nfactory=foo.Bar"), "needs the factory class foo.Bar"),
    ((b"Language=en", b"Language=en\nfactory=opennlp.tools.postag.POSTaggerFactory"), None),
])
def test_pos_tagger_checks_the_manifest_as_java_does(tmp_path, replace, refused):
    path = _crafted_model(tmp_path, _opennlp.POS_MODEL, replace=replace)
    words = ["The", "brave", "café", "sleeps", "."]
    if refused is None:
        assert _opennlp.POSTaggerME(path).tag(words) == ["DT", "JJ", "NN", "NNS", "."]
    else:
        with pytest.raises(RuntimeError, match=r"crafted0.bin .*" + refused + ".*delete it"):
            _opennlp.POSTaggerME(path)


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
