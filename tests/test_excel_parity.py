"""Raw cell types and values of pwf's Excel helpers against rwf's (openxlsx) files, read from the sheet XML."""
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from conftest import REFERENCE_DIR
from pwf import functions_excel as fe

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

# make_reference.R's excel_special_df
SPECIAL_DF = pd.DataFrame({"num": [1.5, np.inf, -np.inf, np.nan, np.nan], "whole": [1, 2, np.nan, 4, 5],
                           "txt": ["a", None, "c", "Inf", ""],
                           "lg": pd.array([True, None, False, True, None], dtype="boolean")})


def raw_cells(path):
    """sheet name -> {cell: (type, value)} as stored in the file: shared strings resolved, blank cells left out."""
    out = {}
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])) for si in root.findall("m:si", NS)]
        book = ET.fromstring(z.read("xl/workbook.xml"))
        for k, sheet in enumerate(book.find("m:sheets", NS), start=1):
            cells = {}
            for c in ET.fromstring(z.read(f"xl/worksheets/sheet{k}.xml")).iter("{%s}c" % NS["m"]):
                v, kind = c.find("m:v", NS), c.get("t", "n")
                if v is None:
                    continue  # an empty cell; R and pwf may differ in whether it is stored (invisible)
                cells[c.get("r")] = ("s", strings[int(v.text)]) if kind == "s" else (kind, v.text)
            out[sheet.get("name")] = cells
    return out


def write_special(path):
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_matrix(SPECIAL_DF, workbook, sheet="matrix")
        fe.excel_critical_value(SPECIAL_DF, workbook, sheet="critical", critical={"num": "<2"})


def test_special_values_are_written_as_rwf_does(tmp_path):
    """Inf and -Inf are the error #NUM!, missing values are empty cells, A1 is the text "", "Inf" stays text."""
    path = tmp_path / "special.xlsx"
    write_special(path)
    mine, expected = raw_cells(path), raw_cells(REFERENCE_DIR / "excel_special.xlsx")
    assert list(mine) == list(expected)
    for name in expected:
        # pandas' NaN is the missing value (rwf's NA, an empty cell), so rwf's NaN (also #NUM!) is not testable here
        want = {ref: cell for ref, cell in expected[name].items() if ref != "B5"}
        assert mine[name] == want, name
    assert expected["matrix"]["B3"] == ("e", "#NUM!") and expected["matrix"]["B4"] == ("e", "#NUM!")
    assert expected["matrix"]["A1"] == ("s", "")


def test_helpers_workbook_cells_match_rwf_raw(tmp_path):
    """The cells of rwf's excel_helpers.xlsx (critical sheet: -Inf and "") with no tolerance for inf or ''."""
    reference = raw_cells(REFERENCE_DIR / "excel_helpers.xlsx")
    from test_functions_excel import EXCEL_DF
    path = tmp_path / "critical.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_critical_value(EXCEL_DF, workbook, sheet="critical", title="Critical values",
                                critical={"p": "<0.05", "z": ["<-1.96", ">1.96"], "group": '="a"'})
    mine = raw_cells(path)["critical"]
    assert mine == reference["critical"]


def test_diagonal_inf_is_an_error(tmp_path):
    """A diagonal cell holding Inf keeps the red fill and is the error #NUM!, not the text "inf"."""
    path = tmp_path / "diag.xlsx"
    frame = pd.DataFrame([[np.inf, 1.0], [2.0, -np.inf]], columns=["a", "b"], index=["x", "y"])
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_matrix(frame, workbook, sheet="d", diagonal=True)
    cells = raw_cells(path)["d"]
    assert cells["B2"] == ("e", "#NUM!") and cells["C3"] == ("e", "#NUM!")
    assert cells["A1"] == ("s", "")


def test_empty_row_name_and_date_column_match_rwf(tmp_path):
    """A row name "" is a text cell "", a Date is its plain serial number (rwf: writeData + excel_generic_format).
    Reference: excel_rowname_date.xlsx, written by rwf from the same frame (see the scratch recipe in the report)."""
    df = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", None, "2020-03-05"]), "x": [1.5, 2, 3]},
                      index=["a", "", "c"])
    path = tmp_path / "rn.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_generic_format(df, workbook, sheet="m")
    assert raw_cells(path) == raw_cells(REFERENCE_DIR / "excel_rowname_date.xlsx")


def test_column_widths_and_blank_cells_match_rwf(tmp_path):
    """
    openxlsx's auto widths (text bytes, numbers up to 11 characters, x 1 / 0.8575 on the first
    sheet only) and its empty cells with the column's style, against rwf's excel_widths.xlsx:
    assert_workbook_matches compares the widths in pixels and the stored cells.
    """
    from conftest import assert_workbook_matches
    dates = ["2020-01-01", None, "2021-06-30", "2020-01-01", "2020-01-01", "2020-01-01"]
    df = pd.DataFrame({"num": [1.5, np.inf, -np.inf, np.nan, 1 / 3, 2],
                       "whole": [1, 2, np.nan, 4, 123456, 6],
                       "txt": ["a", None, "", "\u03b1\u03b2\u03b3", "=~", "a long text value"],
                       "lg": pd.array([True, None, False, True, None, False], dtype="boolean"),
                       "dt": pd.to_datetime(dates),
                       "fac": pd.Categorical(["x", "y", None, "x", "yy", "x"]),
                       "int": pd.array([1, None, 3, 4, 5, 6], dtype="Int64"),
                       "big": [np.pi * 1e6, 1e-10, 12345678901, 0.000015, -2 / 3, 1e20]},
                      index=["r1", "r2", "", "r4", "r5", "a_long_row_name"])
    path = tmp_path / "widths.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_matrix(df, workbook, sheet="m")
        fe.excel_critical_value(df, workbook, sheet="c", critical={"num": "<2"})
        fe.excel_generic_format(df, workbook, sheet="g", title="A title")
    assert_workbook_matches(path, REFERENCE_DIR / "excel_widths.xlsx")
