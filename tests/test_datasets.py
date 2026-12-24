import re

import numpy as np
import pandas as pd
import pytest

from pwf import datasets


@pytest.mark.parametrize("name", datasets.DATASETS)
def test_load_dataset_reads_like_r(reference, name):
    summary = reference("datasets_summary")
    expected = summary[summary["dataset"] == name]
    df = datasets.load_dataset(f"df_{name}")
    assert list(df.columns) == expected["column"].tolist()
    numeric = [pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) for c in df.columns]
    assert numeric == expected["numeric"].tolist()
    assert df.isna().sum().tolist() == expected["missing"].astype(int).tolist()
    totals = [df[c].sum() if is_number else np.nan for c, is_number in zip(df.columns, numeric)]
    np.testing.assert_allclose(totals, expected["total"].to_numpy(float), rtol=1e-12)


def test_extra_datasets_and_errors():
    assert datasets.load_dataset("iris").shape == (150, 5)
    assert "tirt_triplets" in datasets.list_datasets()
    with pytest.raises(ValueError):
        datasets.load_dataset("nothing")


def test_infert_has_r_columns_and_levels():
    # R: names(infert), levels(infert$education)
    df = datasets.load_dataset("infert")
    assert list(df.columns) == ["education", "age", "parity", "induced", "case", "spontaneous",
                                "stratum", "pooled.stratum"]
    assert list(df["education"].cat.categories) == ["0-5yrs", "6-11yrs", "12+ yrs"]
    assert df.shape == (248, 8)


@pytest.mark.parametrize("name", datasets.list_datasets())
def test_every_dataset_is_documented_column_by_column(name):
    # rwf's DATA.R lists every column of its datasets (R's help pages those of infert and triplets)
    doc = datasets.DATASET_DOCS[name]
    assert doc["title"] and doc["description"] and doc["format"]
    columns = [column for column, _ in doc["columns"]]
    if name != "iris":  # ?iris names its columns in the format text
        assert columns == list(datasets.load_dataset(name).columns)
    text = datasets.describe_dataset(f"df_{name}" if name in datasets.DATASETS else name)
    assert text.startswith(f"# {doc['title']}\n")
    assert all(f"| `{column}` |" in text for column in columns)


def test_describe_dataset_keeps_rwf_text():
    # rwf's DATA.R: the age notes of df_sexual_comp, the missing-data code of df_ocean, the
    # source of df_admission
    assert ("| `age` | Age in years (999, 123 and 100 are not plausible) |"
            in datasets.describe_dataset("sexual_comp"))
    assert "A missing answer is coded as 0" in datasets.describe_dataset("df_ocean")
    assert "## Source\n\nUCLA Statistical Consulting Group" in datasets.describe_dataset("admission")
    with pytest.raises(ValueError, match="unknown dataset"):
        datasets.describe_dataset("nothing")


def _rd_braced(text, start):
    """The text inside the braces that open at text[start], and the index after them."""
    depth, i = 0, start
    while True:
        if text[i] == "\\":
            i += 2
            continue
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start + 1:i], i + 1
        i += 1


def _rd_to_markdown(text):
    """Rd markup as DATASET_DOCS writes it: \\url as <...>, \\href as [...](...), \\emph as
    *...*, \\code as `...`, \\strong as **...**, \\eqn{\\mu} as µ, \\itemize as a list."""
    out, i = [], 0
    while i < len(text):
        tag = re.match(r"\\(url|href|emph|code|strong|eqn|cr|itemize)\b", text[i:])
        if text.startswith("\\%", i):
            out.append("%")
            i += 2
        elif tag is None:
            out.append(text[i])
            i += 1
        elif tag.group(1) == "cr":
            i += 3
        else:
            inner, i = _rd_braced(text, i + len(tag.group(0)))
            name = tag.group(1)
            if name == "href":
                label, i = _rd_braced(text, i)
                out.append(f"[{_rd_to_markdown(label)}]({inner})")
            elif name == "itemize":
                items = re.split(r"\\item\s+", inner)[1:]
                out.append(" ".join("- " + _rd_to_markdown(item.strip()) for item in items))
            else:
                body = inner if name == "url" else _rd_to_markdown(inner)
                out.append({"url": "<{}>", "emph": "*{}*", "code": "`{}`", "strong": "**{}**",
                            "eqn": "{}"}[name].format("µ" if body == "\\mu" else body))
    return "".join(out)


def _rd_sections(rd):
    """The help page of rwf's Rd as DATASET_DOCS: title, description, format, columns, source,
    details and references."""
    sections = {}
    for match in re.finditer(r"\\(title|description|format|source|details|references)\{", rd):
        sections[match.group(1)], _ = _rd_braced(rd, match.end() - 1)
    columns = []
    listing = re.search(r"\\(describe|itemize)\s*\{", sections["format"])
    if listing:
        inner, _ = _rd_braced(sections["format"], listing.end() - 1)
        sections["format"] = sections["format"][:listing.start()]
        if listing.group(1) == "describe":
            start = inner.find("\\item")
            while start >= 0:
                column, end = _rd_braced(inner, start + 5)
                text, end = _rd_braced(inner, end)
                columns.append((column, _rd_to_markdown(text)))
                start = inner.find("\\item", end)
        else:
            for item in re.split(r"\\item\s+", inner)[1:]:
                column, text = re.match(r"\\strong\{(.*?)\}:\s*(.*)", item.strip(), re.S).groups()
                columns.append((column, _rd_to_markdown(text)))
    doc = {key: text if key == "title" else _rd_to_markdown(text)
           for key, text in sections.items()}
    doc["columns"] = columns
    return doc


def _words(text):
    return " ".join(str(text).split())


@pytest.mark.parametrize("name", datasets.DATASETS)
def test_dataset_docs_follow_rwf_help_pages(reference, name):
    """DATASET_DOCS give rwf's help page of each dataset (DATA.R of rwf e95f6335) field by field:
    title, description, format, every column, source, details and references."""
    rd = reference("datasets_rd", keep_default_na=False).set_index("dataset").loc[name, "rd"]
    expected = _rd_sections(rd)
    doc = datasets.DATASET_DOCS[name]
    for field in ("title", "description", "format", "source", "details", "references"):
        assert _words(doc.get(field, "")) == _words(expected.get(field, "")), field
    columns = [(column, _words(text)) for column, text in doc["columns"]]
    assert columns == [(column, _words(text)) for column, text in expected["columns"]]
