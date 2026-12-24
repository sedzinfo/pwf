# -*- coding: utf-8 -*-
"""
Apache OpenNLP 1.5.3 in Python: the maxent tokenizer and the maxent
part-of-speech tagger, reading the same model files as R's openNLP package
(en-token.bin and en-pos-maxent.bin from openNLPdata). It exists so that
pwf's tag_pos gives exactly the output of rwf::tag_pos.

What is ported (OpenNLP 1.5.3 and opennlp-maxent 3.0.3):
  - the model zip, with its GIS binary model (outcomes, outcome patterns,
    predicates, parameters, correction constant) and the tag dictionary;
  - GISModel.eval, in the order of the Java floating-point operations;
  - TokenizerME.tokenizePos with DefaultTokenContextGenerator and the
    alphanumeric optimisation (the model's manifest says it is on);
  - POSTaggerME.tag with DefaultPOSContextGenerator, the tag-dictionary
    sequence validator and BeamSearch (beam size 3, with ListHeap).

Strings: Java works on UTF-16 code units, so offsets and character tests are
done on strings where every character above U+FFFF is two surrogate
characters (`to_java`). Offsets returned here are Java offsets.

Models are looked up in this order: the folder in the environment variable
PWF_OPENNLP_MODELS, the folder models/ of R's openNLPdata package (asked of
Rscript, the one on PATH or else in R_HOME/bin, once per process), the cache
folder ~/.cache/pwf/opennlp (a file there that is not a zip is downloaded
again), and last a download into that cache folder. Nothing is copied into
the package.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import functools
import math
import os
import re
import shutil
import struct
import subprocess
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np

TOKEN_MODEL = "en-token.bin"
POS_MODEL = "en-pos-maxent.bin"
# The official OpenNLP 1.5 models. The old opennlp.sourceforge.net address no
# longer answers; the SourceForge file area serves the same files (their
# checksums equal those of openNLPdata 1.5.3-5).
MODEL_URLS = [
    "http://opennlp.sourceforge.net/models-1.5/{name}",
    "https://sourceforge.net/projects/opennlp/files/models-1.5/{name}/download",
]
DEFAULT_BEAM_SIZE = 3
##########################################################################################
# JAVA STRINGS
##########################################################################################
_ASTRAL = re.compile("[\U00010000-\U0010ffff]")


def _split_surrogates(match):
    code = ord(match.group()) - 0x10000
    return chr(0xD800 + (code >> 10)) + chr(0xDC00 + (code & 0x3FF))


def to_java(text):
    """A Python string as Java sees it: characters above U+FFFF become two UTF-16 surrogate characters."""
    return _ASTRAL.sub(_split_surrogates, text)


def from_java(text):
    """The reverse of to_java; an unpaired surrogate becomes U+FFFD."""
    if not any("\ud800" <= c <= "\udfff" for c in text):
        return text
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def _is_whitespace(char):
    """StringUtil.isWhitespace: Character.isWhitespace or any Unicode space separator (no-break spaces too)."""
    if char in "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f":
        return True
    return unicodedata.category(char) in ("Zs", "Zl", "Zp")
##########################################################################################
# MODEL FILES
##########################################################################################
def _cache_dir():
    return os.path.join(os.path.expanduser("~"), ".cache", "pwf", "opennlp")


@functools.lru_cache(maxsize=None)
def _r_models_dir():
    """
    Folder models/ of R's openNLPdata package, or None when R or the package is missing. Rscript
    is the one on PATH, else the one in R_HOME/bin; it runs once per process.
    """
    rscript = shutil.which("Rscript")
    if rscript is None and os.environ.get("R_HOME"):
        rscript = shutil.which("Rscript", path=os.path.join(os.environ["R_HOME"], "bin"))
    if rscript is None:
        return None
    # a marked line of its own, so that text printed by an .Rprofile is not taken as the folder;
    # UTF-8 bytes read as UTF-8, so a folder with non-ASCII letters (e.g. a Windows user name) works
    code = ('writeLines(c("", paste0("pwf_models:", enc2utf8(system.file("models", '
            'package = "openNLPdata")))), useBytes = TRUE)')
    try:
        out = subprocess.run([rscript, "-e", code], capture_output=True, encoding="utf-8",
                             errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    paths = [line[len("pwf_models:"):].strip() for line in out.stdout.splitlines()
             if line.startswith("pwf_models:")]
    return paths[-1] if paths and paths[-1] else None


def _download(name, folder):
    os.makedirs(folder, exist_ok=True)
    errors = []
    for url in MODEL_URLS:
        try:
            # Downloaded to a temporary name first, so a broken download never looks like a model.
            with urllib.request.urlopen(url.format(name=name), timeout=120) as response:
                data = response.read()
            if data[:2] != b"PK":
                raise ValueError("not a zip file")
            target = os.path.join(folder, name)
            with open(target + ".part", "wb") as handle:
                handle.write(data)
            os.replace(target + ".part", target)
            return target
        except Exception as error:  # noqa: BLE001 - any network or file problem moves to the next address
            errors.append(f"{url.format(name=name)}: {error}")
    raise RuntimeError(f"Could not download the OpenNLP model {name}:\n  " + "\n  ".join(errors))


@functools.lru_cache(maxsize=None)
def find_model(name):
    """
    Path of an OpenNLP model file (en-token.bin or en-pos-maxent.bin).

    Looks in PWF_OPENNLP_MODELS, R's openNLPdata package and the cache
    folder ~/.cache/pwf/opennlp, then downloads the file into the cache.
    """
    tried = []
    env = os.environ.get("PWF_OPENNLP_MODELS")
    if env:
        tried.append(env)
        if os.path.isfile(os.path.join(env, name)):
            return os.path.join(env, name)
    r_dir = _r_models_dir()
    if r_dir:
        tried.append(r_dir)
        if os.path.isfile(os.path.join(r_dir, name)):
            return os.path.join(r_dir, name)
    cache = _cache_dir()
    tried.append(cache)
    # a damaged cached file (not a zip) is replaced by a fresh download
    if zipfile.is_zipfile(os.path.join(cache, name)):
        return os.path.join(cache, name)
    try:
        return _download(name, cache)
    except RuntimeError as error:
        raise RuntimeError(
            f"OpenNLP model {name} not found in: {', '.join(tried)}. Install R's openNLPdata package, "
            f"put the file in a folder named in PWF_OPENNLP_MODELS, or allow the download.\n{error}") from None
##########################################################################################
# GIS MODEL (opennlp-maxent 3.0.3)
##########################################################################################
class _Reader:
    """DataInputStream over bytes: big-endian ints and doubles, and readUTF (modified UTF-8)."""

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read_int(self):
        value = struct.unpack_from(">i", self.data, self.pos)[0]
        self.pos += 4
        return value

    def read_utf(self):
        length = struct.unpack_from(">H", self.data, self.pos)[0]
        raw = self.data[self.pos + 2:self.pos + 2 + length]
        self.pos += 2 + length
        # Modified UTF-8: NUL is C0 80 and a surrogate is three bytes, which "surrogatepass" reads.
        return raw.replace(b"\xc0\x80", b"\x00").decode("utf-8", "surrogatepass")

    def read_doubles(self, count):
        values = np.frombuffer(self.data, dtype=">f8", count=count, offset=self.pos)
        self.pos += 8 * count
        return values.astype(np.float64)


class GISModel:
    """A binary GIS (maximum entropy) model, as read by GenericModelReader and GISModelReader."""

    def __init__(self, data):
        reader = _Reader(data)
        model_type = reader.read_utf()
        if model_type != "GIS":
            raise ValueError(f"Only GIS models are supported, found: {model_type}")
        self.correction_constant = reader.read_int()
        # readDouble is the next 8 bytes; read as a Python float.
        self.correction_param = float(reader.read_doubles(1)[0])
        self.outcomes = [reader.read_utf() for _ in range(reader.read_int())]
        patterns = []
        for _ in range(reader.read_int()):
            patterns.append([int(part) for part in reader.read_utf().split(" ") if part != ""])
        self.pmap = {}
        pred_labels = [reader.read_utf() for _ in range(reader.read_int())]
        self._params = []
        pid = 0
        for pattern in patterns:
            count, outcome_ids = pattern[0], np.array(pattern[1:], dtype=np.intp)
            width = len(outcome_ids)
            block = reader.read_doubles(count * width).reshape(count, width) if width else np.zeros((count, 0))
            for row in range(count):
                self._params.append((outcome_ids, block[row]))
                # IndexHashTable keeps the first label if one repeats (labels are unique in real models).
                self.pmap.setdefault(pred_labels[pid], pid)
                pid += 1
        self.num_outcomes = len(self.outcomes)
        # UniformPrior: log(1.0 / numOutcomes); EvalParameters: 1.0 / correctionConstant.
        self._prior = math.log(1.0 / self.num_outcomes)
        self._constant_inverse = 1.0 / self.correction_constant if self.correction_constant else math.inf

    def eval(self, context):
        """GISModel.eval(String[]): the probability of every outcome, as a list of floats."""
        n = self.num_outcomes
        prior = np.full(n, self._prior, dtype=np.float64)
        numfeats = np.zeros(n, dtype=np.int64)
        params = self._params
        for label in context:
            pid = self.pmap.get(label)
            if pid is None:
                continue
            outcome_ids, values = params[pid]
            # One addition per outcome and context, in the order of the contexts, as in Java (value = 1).
            prior[outcome_ids] += values
            numfeats[outcome_ids] += 1
        result = prior.tolist()
        counts = numfeats.tolist()
        normal = 0.0
        param = self.correction_param
        for oid in range(n):
            if param != 0:
                result[oid] = _exp(result[oid] + ((1.0 - (counts[oid] / self.correction_constant)) * param))
            else:
                result[oid] = _exp(result[oid] * self._constant_inverse)
            normal += result[oid]
        for oid in range(n):
            result[oid] /= normal
        return result


def _exp(value):
    """Math.exp, with Java's overflow to infinity instead of an exception."""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def _log(value):
    """Math.log: -infinity for 0 and NaN for negatives, instead of an exception."""
    if value > 0:
        return math.log(value)
    return -math.inf if value == 0 else math.nan


def _damaged(path, what="is not a valid zip file"):
    return RuntimeError(f"OpenNLP model file {path} {what}; delete it (if it is in "
                        "~/.cache/pwf/opennlp, pwf downloads a fresh copy) or fix "
                        "PWF_OPENNLP_MODELS.")


def _read_zip(path, component=None):
    if not zipfile.is_zipfile(path):
        raise _damaged(path)
    try:
        with zipfile.ZipFile(path) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
    except (zipfile.BadZipFile, zlib.error, EOFError) as error:  # a bad checksum or a cut-off entry
        raise _damaged(path, f"is damaged ({error})") from None
    try:
        manifest = _read_properties(entries.get("manifest.properties", b""))
    except ValueError as error:
        raise _damaged(path, f"has no readable manifest.properties ({error})") from None
    # Java checks the manifest when it loads the model (component: "TokenizerME" or "POSTaggerME")
    problem = None if component is None else _manifest_problem(entries, manifest, component)
    if problem is not None:
        raise _damaged(path, problem)
    return entries, manifest


_PROPERTY_ESCAPES = {"t": "\t", "r": "\r", "n": "\n", "f": "\f"}
_HEX = set("0123456789abcdefABCDEF")


def _unescape_property(text):
    """Properties.loadConvert: \\uXXXX, \\t, \\r, \\n, \\f, and \\x for any other x."""
    out, i = [], 0
    while i < len(text):
        char = text[i]
        i += 1
        if char == "\\" and i < len(text):
            char = text[i]
            i += 1
            if char == "u":
                digits = text[i:i + 4]
                if len(digits) < 4 or not set(digits) <= _HEX:
                    raise ValueError("Malformed \\uxxxx encoding.")
                char = chr(int(digits, 16))
                i += 4
            else:
                char = _PROPERTY_ESCAPES.get(char, char)
        out.append(char)
    return "".join(out)


def _read_properties(data):
    """
    java.util.Properties.load, as OpenNLP reads manifest.properties: ISO-8859-1
    bytes, # and ! comments, lines continued by an odd number of backslashes,
    keys ended by =, : or white space, and the escapes of _unescape_property.
    """
    lines = re.split("\r\n|\r|\n", data.decode("iso-8859-1"))
    properties, i = {}, 0
    while i < len(lines):
        line = lines[i].lstrip(" \t\f")
        i += 1
        if not line or line[0] in "#!":  # a comment never continues
            continue
        while (len(line) - len(line.rstrip("\\"))) % 2 == 1:
            line = line[:-1]
            if i < len(lines):
                line += lines[i].lstrip(" \t\f")
                i += 1
        key_end, value_start, separator, backslash = len(line), len(line), False, False
        for j, char in enumerate(line):
            if char in "=:" and not backslash:
                key_end, value_start, separator = j, j + 1, True
                break
            if char in " \t\f" and not backslash:
                key_end, value_start = j, j + 1
                break
            backslash = not backslash if char == "\\" else False
        while value_start < len(line):
            char = line[value_start]
            if char not in " \t\f":
                if separator or char not in "=:":
                    break
                separator = True
            value_start += 1
        properties[_unescape_property(line[:key_end])] = _unescape_property(line[value_start:])
    return properties


_FACTORIES = {"TokenizerME": "opennlp.tools.tokenize.TokenizerFactory",
              "POSTaggerME": "opennlp.tools.postag.POSTaggerFactory"}


def _java_int(text):
    """Integer.parseInt: a sign, then decimal digits, within Java's int range."""
    if not re.fullmatch(r"[+-]?\d+", text) or not -2 ** 31 <= int(text) < 2 ** 31:
        raise ValueError(text)
    return int(text)


def _manifest_problem(entries, manifest, component):
    """
    What BaseModel (and TokenizerFactory) of OpenNLP 1.5.3 refuse in the manifest, as text,
    or None: no manifest, a factory class pwf does not have, an OpenNLP-Version that
    Version.parse cannot read or that is not 1.5.x (or is a snapshot), a missing or other
    Component-Name, a missing Language, and (tokenizer) a missing useAlphaNumericOptimization.
    """
    if "manifest.properties" not in entries:
        return "has no manifest.properties"
    if manifest.get("factory", _FACTORIES[component]) != _FACTORIES[component]:
        return f"needs the factory class {manifest['factory']}, which pwf does not have"
    version = manifest.get("OpenNLP-Version")
    if version is None:
        return "has no OpenNLP-Version in manifest.properties"
    first = version.find(".")
    second = version.find(".", first + 1)
    dash = version.find("-")
    try:
        if first == -1 or second == -1:
            raise ValueError(version)
        major, minor = _java_int(version[:first]), _java_int(version[first + 1:second])
        _java_int(version[second + 1:len(version) if dash == -1 else dash])
    except ValueError:
        return f"has an OpenNLP-Version that OpenNLP cannot read ({version!r})"
    if (major, minor) != (1, 5) or version.endswith("-SNAPSHOT"):
        return f"was made by OpenNLP {version}, which OpenNLP 1.5.3 does not load"
    if manifest.get("Component-Name") is None:
        return "has no Component-Name in manifest.properties"
    if manifest.get("Component-Name") != component:
        return f"is not a {component} model (Component-Name: {manifest.get('Component-Name')})"
    if manifest.get("Language") is None:
        return "has no Language in manifest.properties"
    if component == "TokenizerME" and "useAlphaNumericOptimization" not in manifest:
        return "has no useAlphaNumericOptimization in manifest.properties"
    return None


def _gis_model(entries, name, path):
    """The GIS model in entry name of the model zip; a clear error if it is missing or damaged."""
    try:
        return GISModel(entries[name])
    except (KeyError, ValueError, IndexError, struct.error, UnicodeDecodeError) as error:
        raise _damaged(path, f"has no readable {name} ({type(error).__name__}: {error})") from None
##########################################################################################
# TOKENIZER (TokenizerME)
##########################################################################################
class TokenizerME:
    """
    opennlp.tools.tokenize.TokenizerME with DefaultTokenContextGenerator
    (no abbreviation dictionary: the English model has none).

    Examples:
    >>> TokenizerME().tokenize("Hello, world.")
    ['Hello', ',', 'world', '.']
    """

    def __init__(self, path=None):
        path = path or find_model(TOKEN_MODEL)
        entries, manifest = _read_zip(path, "TokenizerME")
        self.model = _gis_model(entries, "token.model", path)
        self.use_alphanumeric = manifest.get("useAlphaNumericOptimization", "false").lower() == "true"
        # TokenizerFactory: the pattern of the manifest, else the language's default.
        try:
            self.alphanumeric = re.compile(manifest.get("alphaNumericPattern", "^[A-Za-z0-9]+$"))
        except re.error as error:  # Java fails too, unless the pattern is Java-only syntax
            raise _damaged(path, "has an alphaNumericPattern that Python cannot compile "
                                 f"({error})") from None
        self._best = {}

    @staticmethod
    def _char_preds(key, char, preds):
        preds.append(key + "=" + char)
        if char.isalpha():
            preds.append(key + "_alpha")
            if char.isupper():
                preds.append(key + "_caps")
        elif char.isdecimal():
            preds.append(key + "_num")
        elif _is_whitespace(char):
            preds.append(key + "_ws")
        elif char in ".?!":
            preds.append(key + "_eos")
        elif char in "`\"'":
            preds.append(key + "_quote")
        elif char in "[{(":
            preds.append(key + "_lp")
        elif char in "]})":
            preds.append(key + "_rp")

    def context(self, sentence, index):
        """DefaultTokenContextGenerator.getContext: the features of the possible split before sentence[index]."""
        preds = ["p=" + sentence[:index], "s=" + sentence[index:]]
        if index > 0:
            self._char_preds("p1", sentence[index - 1], preds)
            if index > 1:
                self._char_preds("p2", sentence[index - 2], preds)
                preds.append("p21=" + sentence[index - 2] + sentence[index - 1])
            else:
                preds.append("p2=bok")
            preds.append("p1f1=" + sentence[index - 1] + sentence[index])
        else:
            preds.append("p1=bok")
        self._char_preds("f1", sentence[index], preds)
        if index + 1 < len(sentence):
            self._char_preds("f2", sentence[index + 1], preds)
            preds.append("f12=" + sentence[index] + sentence[index + 1])
        else:
            preds.append("f2=bok")
        if sentence[0] == "&" and sentence[-1] == ";":
            preds.append("cc")
        return preds

    def tokenize_pos(self, text):
        """
        TokenizerME.tokenizePos: (start, end) offsets of the tokens, in Java
        (UTF-16) units of the text.
        """
        java = to_java(text)
        spans = []
        start = None
        for i, char in enumerate(java):
            if _is_whitespace(char):
                if start is not None:
                    spans.append((start, i))
                    start = None
            elif start is None:
                start = i
        if start is not None:
            spans.append((start, len(java)))
        tokens = []
        outcomes = self.model.outcomes
        for begin, end in spans:
            token = java[begin:end]
            # A single character cannot be split; the alphanumeric optimisation skips the model.
            if len(token) < 2 or (self.use_alphanumeric and self.alphanumeric.fullmatch(token)):
                tokens.append((begin, end))
                continue
            current = begin
            for j in range(begin + 1, end):
                probs = self.model.eval(self.context(token, j - begin))
                # getBestOutcome: the first of the highest probabilities
                best = 0
                for k in range(1, len(probs)):
                    if probs[k] > probs[best]:
                        best = k
                if outcomes[best] == "T":
                    tokens.append((current, j))
                    current = j
            tokens.append((current, end))
        return tokens

    def tokenize(self, text):
        """TokenizerME.tokenize: the tokens as strings."""
        java = to_java(text)
        return [from_java(java[a:b]) for a, b in self.tokenize_pos(text)]
##########################################################################################
# POS TAGGER (POSTaggerME)
##########################################################################################
class _Sequence:
    """opennlp.tools.util.Sequence, kept as a chain of outcomes (only the last two are ever read)."""
    __slots__ = ("parent", "outcome", "score", "length")

    def __init__(self, parent=None, outcome=None, p=1.0):
        self.parent = parent
        self.outcome = outcome
        self.length = 0 if parent is None else parent.length + 1
        # new Sequence(): score 0; new Sequence(s, outcome, p): s.score + Math.log(p)
        self.score = 0.0 if parent is None else parent.score + _log(p)

    def outcomes(self):
        result = []
        node = self
        while node.parent is not None:
            result.append(node.outcome)
            node = node.parent
        result.reverse()
        return result


def _compare(a, b):
    """Sequence.compareTo: higher scores first; 0 for equal scores and for NaN."""
    if a.score < b.score:
        return 1
    if a.score > b.score:
        return -1
    return 0


class _ListHeap:
    """opennlp.tools.util.ListHeap, with Sequence.compareTo as the order."""

    def __init__(self, size):
        self.size = size
        self.list = []
        self.max = None

    def __len__(self):
        return len(self.list)

    def _heapify(self, i):
        items = self.list
        while True:
            left, right = (i + 1) * 2 - 1, (i + 1) * 2
            smallest = left if left < len(items) and _compare(items[left], items[i]) < 0 else i
            if right < len(items) and _compare(items[right], items[smallest]) < 0:
                smallest = right
            if smallest != i:
                items[smallest], items[i] = items[i], items[smallest]
                i = smallest
            else:
                break

    def extract(self):
        items = self.list
        top = items[0]
        last = len(items) - 1
        if last != 0:
            items[0] = items.pop(last)
            self._heapify(0)
        else:
            items.pop(last)
        return top

    def add(self, item):
        items = self.list
        if self.max is None:
            self.max = item
        elif _compare(item, self.max) > 0:
            if len(items) < self.size:
                self.max = item
            else:
                return
        items.append(item)
        i = len(items) - 1
        while i > 0 and _compare(items[(i - 1) // 2], item) > 0:
            items[i] = items[(i - 1) // 2]
            i = (i - 1) // 2
        items[i] = item

    def clear(self):
        self.list.clear()


_HAS_CAP = re.compile("[A-Z]")
_HAS_NUM = re.compile("[0-9]")
_SE, _SB = "*SE*", "*SB*"


def _java_trim(text):
    """String.trim: removes characters up to U+0020 at both ends."""
    return text.strip("".join(chr(i) for i in range(33)))


class POSTaggerME:
    """
    opennlp.tools.postag.POSTaggerME with DefaultPOSContextGenerator, the
    model's tag dictionary as sequence validator, and BeamSearch.

    Examples:
    >>> POSTaggerME().tag(["The", "cat", "sleeps", "."])
    ['DT', 'NN', 'NNS', '.']
    """

    def __init__(self, path=None, beam_size=DEFAULT_BEAM_SIZE):
        path = path or find_model(POS_MODEL)
        entries, manifest = _read_zip(path, "POSTaggerME")
        self.model = _gis_model(entries, "pos.model", path)
        self.beam_size = beam_size
        self.tag_dictionary = None
        if "tags.tagdict" in entries:
            try:
                self.tag_dictionary = self._read_tag_dictionary(entries["tags.tagdict"])
            except (ET.ParseError, ValueError) as error:  # Java fails on these too
                raise _damaged(path, f"has no readable tags.tagdict ({error})") from None
        self._tag_index = {tag: i for i, tag in enumerate(self.model.outcomes)}

    @staticmethod
    def _read_tag_dictionary(data):
        """POSDictionary.create: word -> tags, case sensitive unless the file says case_sensitive="false"."""
        root = ET.fromstring(data)
        case_sensitive = True
        if root.get("case_sensitive") is not None:
            case_sensitive = root.get("case_sensitive").lower() == "true"
        words = {}
        for entry in root.iter("entry"):
            tokens = [_java_trim(token.text or "") for token in entry.findall("token")]
            if entry.get("tags") is None:
                raise ValueError("an entry without tags")
            if not tokens:
                raise ValueError("tokens must not be empty")
            if len(tokens) > 1:
                raise ValueError("Each entry must have exactly one token!")
            word = tokens[0]
            words[word if case_sensitive else word.lower()] = entry.get("tags").split(" ")
        return words, case_sensitive

    def _valid(self, word, outcome):
        """DefaultPOSSequenceValidator: a word in the dictionary may only get its tags."""
        if self.tag_dictionary is None:
            return True
        words, case_sensitive = self.tag_dictionary
        tags = words.get(word if case_sensitive else word.lower())
        return True if tags is None else outcome in tags

    @staticmethod
    def context(index, tokens, tagprev, tagprevprev):
        """DefaultPOSContextGenerator.getContext (no n-gram dictionary: the English model has none)."""
        lex = tokens[index]
        nxt = tokens[index + 1] if index + 1 < len(tokens) else _SE
        nextnext = None
        if index + 1 < len(tokens):
            nextnext = tokens[index + 2] if index + 2 < len(tokens) else _SE
        prev = prevprev = None
        if index - 1 >= 0:
            prev = tokens[index - 1]
            prevprev = tokens[index - 2] if index - 2 >= 0 else _SB
        else:
            prev = _SB
        e = ["default", "w=" + lex]
        for i in range(4):
            e.append("suf=" + lex[max(len(lex) - i - 1, 0):])
        for i in range(4):
            e.append("pre=" + lex[:min(i + 1, len(lex))])
        if "-" in lex:
            e.append("h")
        if _HAS_CAP.search(lex):
            e.append("c")
        if _HAS_NUM.search(lex):
            e.append("d")
        e.append("p=" + prev)
        if tagprev is not None:
            e.append("t=" + tagprev)
        if prevprev is not None:
            e.append("pp=" + prevprev)
            if tagprevprev is not None:
                e.append("t2=" + tagprevprev + "," + tagprev)
        e.append("n=" + nxt)
        if nextnext is not None:
            e.append("nn=" + nextnext)
        return e

    def tag(self, words):
        """POSTaggerME.tag(String[]): the best tag sequence (beam search) of the words, as a list of tags."""
        java_words = [to_java(w) for w in words]
        size = self.beam_size
        model = self.model
        prev = _ListHeap(size)
        nxt = _ListHeap(size)
        prev.add(_Sequence())
        for i in range(len(java_words)):
            sz = min(size, len(prev))
            sc = 0
            while len(prev) > 0 and sc < sz:
                top = prev.extract()
                tagprev = top.outcome if top.length >= 1 else None
                tagprevprev = top.parent.outcome if top.length >= 2 else None
                scores = model.eval(self.context(i, java_words, tagprev, tagprevprev))
                ordered = sorted(scores)
                low = ordered[max(0, len(scores) - size)]
                for p, score in enumerate(scores):
                    if score < low:
                        continue  # only advance the first "size" outcomes
                    out = model.outcomes[p]
                    if self._valid(java_words[i], out):
                        ns = _Sequence(top, out, score)
                        if ns.score > -100000:
                            nxt.add(ns)
                if len(nxt) == 0:  # no advanced sequences: advance all valid
                    for p, score in enumerate(scores):
                        out = model.outcomes[p]
                        if self._valid(java_words[i], out):
                            ns = _Sequence(top, out, score)
                            if ns.score > -100000:
                                nxt.add(ns)
                sc += 1
            prev.clear()
            prev, nxt = nxt, prev
        if len(prev) == 0:
            # Java returns no sequence here and POSTaggerME.tag fails with a NullPointerException
            raise RuntimeError("OpenNLP found no valid tag sequence for these words")
        return prev.extract().outcomes()


@functools.lru_cache(maxsize=None)
def get_tokenizer():
    """The English tokenizer, loaded once per process."""
    return TokenizerME()


@functools.lru_cache(maxsize=None)
def get_pos_tagger():
    """The English POS tagger, loaded once per process."""
    return POSTaggerME()
