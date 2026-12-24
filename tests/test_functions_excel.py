import numpy as np
import pandas as pd
import pytest

from conftest import REFERENCE_DIR, _load_data, assert_matches_reference, assert_workbook_matches
from pwf import functions_excel as fe
from pwf.functions_train_test import confusion_matrix_percent

# make_reference.R's excel_df: whole numbers, decimals, whole numbers with a missing value (no style in rwf),
# text with an empty string, and -Inf (rwf writes #NUM!; it and "" get no critical-value rule)
EXCEL_DF = pd.DataFrame({"id": range(1, 7), "score": [1.25, 2.5, np.nan, 4.75, 5, 6.125],
                         "count": [3, np.nan, 5, 6, 7, 8], "group": ["a", "b", "", "a", "b", "c"],
                         "p": [0.01, 0.2, 0.049, 0.5, np.nan, 0.03], "z": [-2.5, 0.3, 1.97, -np.inf, 2.4, np.nan]})


def test_excel_helpers_match_rwf(tmp_path):
    """rwf's styles, comments, colors (R's gray, purple and green), conditional rules and red diagonal."""
    insurance = _load_data("insurance")
    observed = [1, 1, 2, 2, 3, 3, 1, 2, 3, 1, 2, 3]
    predicted = [1, 2, 2, 2, 3, 1, 1, 2, 3, 3, 2, 3]
    path = tmp_path / "excel_helpers.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_critical_value(EXCEL_DF, workbook, sheet="critical", title="Critical values",
                                comment={"score": "Score note", "group": "Group note", "nothere": "ignored"},
                                critical={"p": "<0.05", "z": ["<-1.96", ">1.96"], "group": '="a"'})
        fe.excel_matrix(insurance[["age", "bmi", "children", "charges"]].corr(), workbook, sheet="matrix",
                        title="Correlations", comment={"age": "Age note"}, conditional_formatting=True, diagonal=True)
        fe.excel_matrix(insurance.loc[:2, ["age", "bmi", "charges", "children"]], workbook, sheet="rectangle",
                        numFmt="#0.000", diagonal=True)
        fe.excel_confusion_matrix(confusion_matrix_percent(observed, predicted), workbook)
    assert_workbook_matches(path, REFERENCE_DIR / "excel_helpers.xlsx")



def test_excel_confusion_matrix_styles_margins_by_position(tmp_path):
    """
    R: rwf::excel_confusion_matrix(confusion_matrix_percent(o, p)) with the classes "p" and "q"
    styles the last two rows and columns (Y: yellow, 0: "#0", 2: "#0.00"), not every "p" label.
    """
    from conftest import xlsx_summary
    frame = pd.DataFrame([[2, 1, 3, .67], [1, 3, 4, .75], [3, 4, 7, 1], [.67, .75, 1, .71]],
                         index=["p", "q", "sum", "p.1"], columns=["p", "q", "sum", "p"])
    path = tmp_path / "cm.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_confusion_matrix(frame, workbook)
    cells = xlsx_summary(path)["Confusion Matrix"]["cells"]
    def code(cell):
        return ("Y" if cell["fill"] else ".") + ("2" if cell["format"] == "#0.00" else "0")
    got = [" ".join(code(cells[c + r]) for c in "BCDE") for r in "2345"]
    assert got == [".0 .0 Y0 Y2", ".0 .0 Y0 Y2", "Y0 Y0 Y0 Y2", "Y2 Y2 Y2 Y2"]


def test_excel_confusion_matrix_styles_the_header_of_one_row(tmp_path):
    """
    R: rwf::excel_confusion_matrix of a one-row frame styles the header row (rows = nrow(df) is
    row 1), and of a one-column frame the row names (cols = ncol(df) is column A): yellow, gray
    border, "#0" (Y0); the corner A1 keeps the header style (.0).
    """
    from conftest import xlsx_summary
    frames = [pd.DataFrame([["2.00", "1.00", "3.00", "0.67"]], index=["p"],
                           columns=["a", "b", "sum", "p"]),
              pd.DataFrame({"p": ["2.00", "1.00", "3.00", "0.67"]}, index=["a", "b", "sum", "p"])]
    expected = [["A1 .0 B1 Y0 C1 Y0 D1 Y0 E1 Y0", "A2 .0 B2 Y2 C2 Y2 D2 Y2 E2 Y2"],
                ["A1 .0 B1 .0", "A2 Y0 B2 Y2", "A3 Y0 B3 Y2", "A4 Y0 B4 Y2", "A5 Y0 B5 Y2"]]
    for frame, want in zip(frames, expected):
        path = tmp_path / "cm.xlsx"
        with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
            fe.excel_confusion_matrix(frame, workbook)
        cells = xlsx_summary(path)["Confusion Matrix"]["cells"]
        def code(ref):
            cell = cells[ref]
            gray = cell["border"] == ("thin", "FFBEBEBE")
            assert gray == bool(cell["fill"])
            return ("Y" if cell["fill"] else ".") + ("2" if cell["format"] == "#0.00" else "0")
        got = [" ".join(f"{c}{r} {code(c + str(r))}" for c in "ABCDE"[:frame.shape[1] + 1])
               for r in range(1, len(frame) + 2)]
        assert got == want


def test_excel_confusion_matrix_keeps_number_labels_as_text(tmp_path):
    """
    R: rwf::excel_confusion_matrix(data.frame(`0` = 2, `1` = 1, sum = 3, row.names = "1")): the
    styled header keeps the class labels as text ("0", "1"), as openxlsx's writeData wrote them.
    """
    from conftest import xlsx_summary
    frame = pd.DataFrame([[2, 1, 3]], index=[1], columns=[0, 1, "sum"])
    path = tmp_path / "cm.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_confusion_matrix(frame, workbook)
    cells = xlsx_summary(path)["Confusion Matrix"]["cells"]
    assert [cells[ref]["value"] for ref in ("A1", "B1", "C1", "D1", "A2", "B2", "C2", "D2")] == \
        ["", "0", "1", "sum", "1", 2.0, 1.0, 3.0]
    assert [cells[ref]["fill"] for ref in ("A1", "B1", "C1", "D1")] == [None] + ["FFFFFF00"] * 3
    assert [cells[ref]["format"] for ref in ("B1", "B2")] == ["#0", "#0.00"]


def test_report_dataframe_matches_rwf(tmp_path, reference):
    file = tmp_path / "report_dataframe"
    assert fe.report_dataframe(EXCEL_DF.iloc[:3, :4], file=str(file), type="matrix", sheet="data",
                               conditional_formatting=True) is None
    assert_workbook_matches(f"{file}.xlsx", REFERENCE_DIR / "report_dataframe.xlsx")
    assert_matches_reference(fe.report_dataframe(EXCEL_DF, file=None),
                             reference("report_dataframe_no_file", keep_default_na=False, na_values=["NA"]))


def test_excel_critical_value_unknown_column_fails(tmp_path):
    """rwf's df[, i] fails on a column that isn't there."""
    with pd.ExcelWriter(tmp_path / "x.xlsx", engine="xlsxwriter") as workbook:
        with pytest.raises(KeyError, match="undefined columns selected"):
            fe.excel_critical_value(EXCEL_DF, workbook, critical={"nothere": "<0"})


def test_data_frame_index_matches_rwf(reference):
    assert_matches_reference(fe.data_frame_index(3, 2), reference("data_frame_index"))


def test_excel_generic_format_matches_rwf(tmp_path, load_data):
    """On a sheet of its own, written with the row names first, as excel_generic_format's example."""
    data = load_data("insurance").iloc[:6].copy()
    data.loc[[1, 4], "bmi"] = np.nan  # make_reference.R's plots_insurance[1:6, ]
    path = tmp_path / "excel_generic.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_generic_format(data, workbook, sheet="sheet", title="Generic",
                                comment={"age": "Age note", "region": "Region note"}, numFmt="#0.0")
    assert_workbook_matches(path, REFERENCE_DIR / "excel_generic.xlsx")


def test_text_that_looks_like_a_formula_stays_text(tmp_path):
    """openxlsx writes lavaan's "=~" as text. xlsxwriter's write(), which pandas uses, would store it as a formula
    (Err:510 in a spreadsheet), also in a writer the caller made the default way; row names included."""
    import openpyxl
    frame = pd.DataFrame({"op": ["=~", "~~", "{=A1}", "a"], "value": [1.5, 2.5, 3.5, 4.5]},
                         index=["=x", "r2", "r3", "r4"])
    path = tmp_path / "formulas.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as workbook:
        fe.excel_critical_value(frame, workbook, sheet="critical")
        fe.excel_matrix(frame, workbook, sheet="matrix")
        fe.excel_generic_format(frame, workbook, sheet="generic")
    for sheet in openpyxl.load_workbook(path).worksheets:
        names = [sheet.cell(row, 1) for row in range(2, 6)]
        ops = [sheet.cell(row, 2) for row in range(2, 6)]
        assert [c.value for c in names] == ["=x", "r2", "r3", "r4"], sheet.title
        assert [c.value for c in ops] == ["=~", "~~", "{=A1}", "a"], sheet.title
        assert all(c.data_type == "s" for c in names + ops), sheet.title
