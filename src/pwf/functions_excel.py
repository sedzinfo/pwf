# -*- coding: utf-8 -*-
"""
Python port of R rwf::FUNCTIONS_EXCEL.R on pandas.ExcelWriter (xlsxwriter
engine), with rwf's argument names: excel_generic_format, excel_matrix,
excel_critical_value and excel_confusion_matrix take (df, workbook, sheet,
title, comment, numFmt, ...), write row names as rwf (1..n for a default
index) and format as rwf (frozen header and row names, Liberation Sans 10,
gray borders, "#0" for whole-number columns, comments from title and
comment); report_dataframe(df, file, type, ...) writes one sheet.

The old pwf keyword names (writer, sheetname, comments, decimals) still
work with a DeprecationWarning.
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import os
import warnings

import numpy as np
import pandas as pd
from xlsxwriter.utility import xl_rowcol_to_cell

try:
    from ._rcompat import r_colon
except ImportError:
    from _rcompat import r_colon

# R's colors of the names rwf gives openxlsx (xlsxwriter's "gray", "purple" and "green" are other colors)
_R_GRAY, _R_PURPLE, _R_GREEN = "#BEBEBE", "#A020F0", "#00FF00"
_FONT = {"font_name": "Liberation Sans", "font_size": 10}
##########################################################################################
# COLUMN WIDTHS
##########################################################################################
def get_col_widths(df):
    """
    This function calculates the maximum width needed for each column in a dataframe including the index.

    The width of a column is defined as the maximum string length of all entries in that column.
    This is useful for formatting the dataframe when exporting it to a fixed-width file (like a text file).

    Parameters:
    df (pandas.DataFrame): The DataFrame for which to calculate column widths.

    Returns:
    list: A list of integers representing the maximum width of each column, with the index column width as the first element.
    """
    # First we find the maximum length of the index column
    idx_max=max([len(str(s)) for s in df.index.values]+[len(str(df.index.name))])
    # Then, we concatenate this to the max of the lengths of column name and its values for each column, left to right
    result=[idx_max]+[max([len(str(s)) for s in df[col].values]+[len(str(col))]) for col in df.columns]
    return result


def _openxlsx_cell_length(value):
    """
    The length openxlsx's setColWidths(widths = "auto") counts for a cell: the bytes of a text
    (UTF-8), the characters of a number as openxlsx stores it (fixed notation, 15 significant
    digits) but at most 11, 5 for the error #NUM! (Inf, -Inf), 1 for a logical (stored as 1 or 0),
    0 for a missing value.

    Examples:
    >>> [_openxlsx_cell_length(v) for v in ["αβ", 1 / 3, 0.5, 1e-10, np.inf, True, None, ""]]
    [4, 11, 3, 11, 5, 1, 0, 0]
    """
    if value is None or value is pd.NaT or value is pd.NA:
        return 0
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (bool, np.bool_)):
        return 1
    if isinstance(value, pd.Timestamp):  # a Date or date-time: its serial number
        value = (value - pd.Timestamp("1899-12-30")).total_seconds() / 86400
    if isinstance(value, (int, float, np.integer, np.floating)):
        if np.isnan(value):
            return 0
        if np.isinf(value):
            return len("#NUM!")
        text = np.format_float_positional(float(value), precision=15, unique=False,
                                          fractional=False, trim="-")
        return min(len(text), 11)
    return len(str(value).encode("utf-8"))


def _openxlsx_col_widths(frame, scale):
    """
    Column widths (Excel's character units, from the row names column on) of openxlsx's
    setColWidths(widths = "auto"), as rwf's excel_generic_format sets them: the longest cell of the
    column (header and row names included, see _openxlsx_cell_length) times scale, at least 3,
    plus 0.71. scale is openxlsx's character width of the cells' style over the base font's:
    1 / 0.8575 (Calibri 11 over Calibri 10, Liberation Sans not being in its table) on the first
    sheet rwf formats in a workbook, 1 on the later ones, whose style numbers openxlsx 4.2.9 looks
    up past the end of its table (measured on rwf's workbooks: 18.20 for 15 characters on the
    first sheet, 15.71 on the second).
    """
    columns = [[""] + [str(label) for label in frame.index]]
    for k in range(frame.shape[1]):
        columns.append([str(frame.columns[k])] + list(frame.iloc[:, k].astype(object)))
    return [max(max(_openxlsx_cell_length(value) for value in values) * scale, 3) + 0.71
            for values in columns]
##########################################################################################
# GENERIC FORMAT EXCEL
##########################################################################################
_LEGACY_NAMES = {"writer": "workbook", "sheetname": "sheet", "comments": "comment"}


def _legacy(kwargs, function):
    """Map the old pwf keyword names (writer, sheetname, comments, decimals) onto rwf's."""
    mapped = {}
    for key, value in kwargs.items():
        if key == "decimals":
            warnings.warn(f"{function}(decimals=) is deprecated, use numFmt=", DeprecationWarning, stacklevel=3)
            mapped["numFmt"] = "#0" if value == 0 else "#0." + "0" * value
        elif key in _LEGACY_NAMES:
            warnings.warn(f"{function}({key}=) is deprecated, use {_LEGACY_NAMES[key]}=", DeprecationWarning,
                          stacklevel=3)
            mapped[_LEGACY_NAMES[key]] = value
        else:
            raise TypeError(f"{function}() got an unexpected keyword argument {key!r}")
    return mapped


def _r_rows(df):
    """The frame as rwf writes it (openxlsx writeData(rowNames = TRUE)): a default index becomes 1..n."""
    frame = pd.DataFrame(df).copy()
    if isinstance(frame.index, pd.RangeIndex) and frame.index.start == 0 and frame.index.step == 1:
        frame.index = pd.RangeIndex(1, len(frame) + 1)
    return frame


def _write_num_error(worksheet, row, col, cell_format=None):
    """
    The cell openxlsx writes for Inf and -Inf: the error #NUM! (t="e"). xlsxwriter has no plain error
    cell, so it is a formula cell whose formula is the error literal and whose cached value is #NUM!:
    Excel, LibreOffice, openpyxl and pandas all read it as the error #NUM!.
    NaN is not written like this: in pandas it is the missing value, which rwf writes as an empty cell.
    """
    worksheet.write_formula(row, col, "#NUM!", cell_format, "#NUM!")


def _looks_like_formula(value):
    """
    A text that xlsxwriter's write() stores as a formula by default: one that starts with "=", or "{=...}".

    Examples:
    >>> [_looks_like_formula(v) for v in ["=~", "~~", "{=A1}", "", 1.0]]
    [True, False, True, False, False]
    """
    return isinstance(value, str) and (value.startswith("=") or (value.startswith("{=") and value.endswith("}")))


def _write_sheet(df, workbook, sheet):
    """
    openxlsx::addWorksheet + writeData(rowNames = TRUE): the row names are a
    first column of plain text under an empty header (pandas would write the
    index as bold numbers).
    """
    frame = _r_rows(df)
    if isinstance(frame.columns, pd.MultiIndex) or isinstance(frame.index, pd.MultiIndex):
        frame.to_excel(workbook, sheet_name=sheet, index=True)
        return frame
    out = frame.copy()
    out.insert(0, "", [str(label) for label in frame.index], allow_duplicates=True)
    out.to_excel(workbook, sheet_name=sheet, index=False)
    worksheet = workbook.sheets[sheet]
    # openxlsx writes the header of the row names as the text "" (a shared string), pandas leaves A1 blank
    worksheet.write_string(0, 0, "")
    # an empty row name is a text cell "" in openxlsx (writeData rowNames), pandas leaves it blank; and a row
    # name that looks like a formula stays text (see the text columns below)
    for row, label in enumerate(out.iloc[:, 0], start=1):
        if label == "" or _looks_like_formula(label):
            worksheet.write_string(row, 0, label)
    # openxlsx writes Inf and -Inf as the error cell #NUM!, pandas writes the text "inf"; and a "" in a text
    # column as a text cell (shared string ""), where pandas leaves the cell empty. NA stays empty in both.
    for k in range(1, frame.shape[1] + 1):
        values = frame.iloc[:, k - 1]  # by position: a repeated column name would give a frame
        if pd.api.types.is_datetime64_any_dtype(values):
            # openxlsx writes a Date as its plain serial number (no date format); NaT stays empty
            serial = (values - pd.Timestamp("1899-12-30")).dt.total_seconds().to_numpy(dtype=float) / 86400
            for row in np.flatnonzero(~np.isnan(serial)) + 1:
                worksheet.write_number(row, k, float(serial[row - 1]))
        elif not pd.api.types.is_numeric_dtype(values):
            for row in np.flatnonzero(values.astype(object).map(lambda value: isinstance(value, str) and value == "")) + 1:
                worksheet.write_string(row, k, "")
            # a text such as lavaan's operator "=~" is text in openxlsx; xlsxwriter's write() (pandas) makes a
            # formula of it (LibreOffice shows Err:510), unless the writer was made with strings_to_formulas off
            for row in np.flatnonzero(values.astype(object).map(_looks_like_formula)) + 1:
                worksheet.write_string(row, k, values.iat[row - 1])
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            infinite = np.isinf(pd.to_numeric(values, errors="coerce").to_numpy(dtype=float))
            for row in np.flatnonzero(infinite) + 1:
                _write_num_error(worksheet, row, k)
    return frame


def _column_style(column):
    """
    rwf's column style: "whole" ("#0") when all(y == round(y), na.rm = TRUE)
    is TRUE, which includes text columns and whole-number columns with missing
    values; "decimal" (numFmt) when it is FALSE.
    """
    if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        return "whole"
    values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)
    present = values[~np.isnan(values)]
    if np.any(present != np.round(present)):
        return "decimal"
    return "whole"


def _comment_size(text):
    """
    Size of a comment box from its text, as rwf's excel_generic_format: 5
    columns wide and max(3, ceiling(nchar(text) / 45) + line breaks) rows high.

    Parameters:
    text (str): The comment text.

    Returns:
    dict: xlsxwriter comment options "width" and "height" in pixels.

    Examples:
    >>> _comment_size("Rows: predicted class.")
    {'width': 320, 'height': 60}
    """
    rows = max(3, int(np.ceil(len(text) / 45)) + text.count("\n"))
    return {"width": 5 * 64, "height": rows * 20}


def excel_generic_format(df, workbook, sheet="output", title=None, comment=None, numFmt="#0.00", **kwargs):
    """
    Format a worksheet holding df, as rwf::excel_generic_format: frozen
    header row and row-name column, Liberation Sans 10, thin gray cell
    borders, numFmt for numeric columns with decimals and "#0" for
    whole-number columns, black borders on the header and row names,
    automatic column widths, title as a comment on A1 and comment's texts
    on the headers of the columns they name. When the sheet does not exist
    yet, df is first written to it with its row names (as rwf's callers do
    with openxlsx::writeData).

    Parameters:
    df (pandas.DataFrame): The data on the sheet.
    workbook (pandas.ExcelWriter): Open writer with the xlsxwriter engine.
    sheet (str, optional): Worksheet name. Defaults to "output".
    title (str, optional): Comment on cell A1. Defaults to None.
    comment (dict, optional): Column name -> comment on that column's header. Defaults to None.
    numFmt (str, optional): Excel number format of non-integer numeric columns. Defaults to "#0.00".

    Returns:
    None

    Examples:
    >>> with pd.ExcelWriter("out.xlsx", engine="xlsxwriter") as workbook:
    ...     excel_generic_format(df_blood_pressure, workbook, sheet="data", comment={"sex": "M/F"})
    """
    if kwargs:
        mapped = _legacy(kwargs, "excel_generic_format")
        workbook = mapped.get("workbook", workbook)
        sheet = mapped.get("sheet", sheet)
        comment = mapped.get("comment", comment)
    frame = _r_rows(df)
    if sheet not in workbook.sheets:
        _write_sheet(df, workbook, sheet)
    book = workbook.book
    worksheet = workbook.sheets[sheet]
    base = book.formats[0]  # openxlsx::modifyBaseFont: the font of every cell without a style of its own
    base.set_font_name(_FONT["font_name"])
    base.set_font_size(_FONT["font_size"])
    base.font_scheme = "none"
    content = book.add_format({**_FONT, "border": 1, "border_color": _R_GRAY, "valign": "bottom", "num_format": numFmt})
    whole = book.add_format({**_FONT, "border": 1, "border_color": _R_GRAY, "valign": "bottom", "num_format": "#0"})
    # rwf's header_style (header row and row-name column): black borders and numFmt, not bold
    header = book.add_format({**_FONT, "border": 1, "border_color": "black", "valign": "bottom", "num_format": numFmt})
    flat = not any(isinstance(labels, pd.MultiIndex) for labels in (frame.columns, frame.index))
    if not flat:
        widths = [width + 2 for width in get_col_widths(frame)]
    else:  # openxlsx's auto widths; xlsxwriter adds its own 5 pixel padding (5 / 7 of a character)
        formatted = getattr(workbook, "_pwf_openxlsx_sheets", 0)  # sheets formatted before this one
        workbook._pwf_openxlsx_sheets = formatted + 1
        scale = 1 / 0.8575 if formatted == 0 else 1
        widths = [width - 5 / 7 for width in _openxlsx_col_widths(frame, scale)]
    worksheet.set_column(0, 0, widths[0], header)
    for k, column in enumerate(frame.columns, start=1):
        style = {"whole": whole, "decimal": content}.get(_column_style(frame.iloc[:, k - 1]))
        worksheet.set_column(k, k, widths[k], style)
        if flat:
            # openxlsx's addStyle stores a missing value as an empty cell with the column's style;
            # pandas leaves the cell out (Excel then shows the column's style: it looks the same)
            missing = frame.iloc[:, k - 1].astype(object).map(
                lambda value: value is None or (not isinstance(value, str) and pd.isna(value)))
            for row in np.flatnonzero(missing.to_numpy(dtype=bool)) + 1:
                worksheet.write_blank(row, k, None, style)
    if not isinstance(frame.columns, pd.MultiIndex) and not isinstance(frame.index, pd.MultiIndex):
        for k, name in enumerate([""] + [str(column) for column in frame.columns]):
            worksheet.write_string(0, k, name, header)  # also "" in A1: a text cell, as openxlsx
    worksheet.freeze_panes(1, 1)
    if title is not None:
        worksheet.write_comment(0, 0, str(title), {"author": "pwf", "visible": False, **_comment_size(str(title))})
    for column, text in (comment or {}).items():
        if column in frame.columns:
            worksheet.write_comment(0, list(frame.columns).index(column) + 1, str(text),
                                    {"author": "pwf", "visible": False, **_comment_size(str(text))})
##########################################################################################
# MATRIX EXCEL
##########################################################################################
def excel_matrix(df, workbook, sheet="output", title=None, comment=None, numFmt="#0.00",
                 conditional_formatting=False, diagonal=False, diagonal_length=None, **kwargs):
    """
    Write a matrix to a new worksheet, as rwf::excel_matrix: the data with
    its row names, formatted by excel_generic_format, optionally with a
    red-yellow-green color scale over the values and a red diagonal.

    Parameters:
    df (pandas.DataFrame): The matrix.
    workbook (pandas.ExcelWriter): Open writer with the xlsxwriter engine.
    sheet (str, optional): Worksheet name. Defaults to "output".
    title (str, optional): Comment on cell A1. Defaults to None.
    comment (dict, optional): Column name -> header comment. Defaults to None.
    numFmt (str, optional): Excel number format. Defaults to "#0.00".
    conditional_formatting (bool, optional): Color scale red - yellow - green. Defaults to False.
    diagonal (bool, optional): Fill the diagonal of a square matrix red: as rwf
        (openxlsx's addStyle(stack = FALSE)), the red fill replaces the cells'
        style, so they lose their border and number format. Defaults to False.
    diagonal_length (int, optional): Number of diagonal cells filled. Defaults to the number of rows.

    Returns:
    None

    Examples:
    >>> with pd.ExcelWriter("out.xlsx", engine="xlsxwriter") as workbook:
    ...     excel_matrix(df_personality.select_dtypes("number").corr(), workbook, sheet="r",
    ...                  conditional_formatting=True, diagonal=True)
    """
    if kwargs:
        mapped = _legacy(kwargs, "excel_matrix")
        workbook, sheet = mapped.get("workbook", workbook), mapped.get("sheet", sheet)
        comment, numFmt = mapped.get("comment", comment), mapped.get("numFmt", numFmt)
    frame = _write_sheet(df, workbook, sheet)
    excel_generic_format(frame, workbook, sheet=sheet, title=title, comment=comment, numFmt=numFmt)
    worksheet = workbook.sheets[sheet]
    n_rows, n_cols = frame.shape
    if conditional_formatting and n_rows and n_cols:
        worksheet.conditional_format(1, 1, n_rows, n_cols, {
            "type": "3_color_scale", "min_color": "#FF0000", "mid_color": "#FFFF00", "max_color": "#00FF00"})
    if diagonal and n_rows == n_cols:
        red = workbook.book.add_format({**_FONT, "bg_color": "red", "pattern": 1})
        # rwf's rows = cols = 1:diagonal_length + 1 (sheet rows from 1; c(2, 1) for a length of 0)
        for k in r_colon(1, n_rows if diagonal_length is None else diagonal_length) + 1:
            row = k - 2  # the data row and column of sheet cell (k, k)
            if row < 0:
                worksheet.write_blank(k - 1, k - 1, None, red)
            elif row < n_rows:
                _write_value(worksheet, k - 1, k - 1, frame.iat[row, row], red)
            else:
                worksheet.write_blank(k - 1, k - 1, None, red)


def _write_value(worksheet, row, col, value, cell_format):
    """Rewrite a cell's value with another format (numbers as numbers, missing values blank)."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        worksheet.write_blank(row, col, None, cell_format)
    elif isinstance(value, (bool, np.bool_)):
        worksheet.write_boolean(row, col, bool(value), cell_format)
    elif isinstance(value, (float, np.floating)) and np.isinf(value):
        _write_num_error(worksheet, row, col, cell_format)
    elif isinstance(value, (int, float, np.integer, np.floating)):
        worksheet.write_number(row, col, float(value), cell_format)
    else:
        worksheet.write_string(row, col, str(value), cell_format)
##########################################################################################
# CRITICAL VALUE EXCEL
##########################################################################################
def excel_critical_value(df, workbook, sheet="output", title=None, comment=None, numFmt="#0.00", critical=None,
                         **kwargs):
    """
    Write a data frame to a new worksheet with highlighted critical values,
    as rwf::excel_critical_value: the data with its row names, formatted by
    excel_generic_format, and for each column named in critical a
    conditional rule on its non-missing cells: one rule (e.g. "<0.05")
    fills matching cells red; two rules (e.g. ["<-1.96", ">1.96"]) fill the
    first red and the second purple. As rwf (its remove_nc()), cells with
    Inf, -Inf or an empty text count as missing, and a column that isn't
    in df fails.

    Parameters:
    df (pandas.DataFrame): The data.
    workbook (pandas.ExcelWriter): Open writer with the xlsxwriter engine.
    sheet (str, optional): Worksheet name. Defaults to "output".
    title (str, optional): Comment on cell A1. Defaults to None.
    comment (dict, optional): Column name -> header comment. Defaults to None.
    numFmt (str, optional): Excel number format. Defaults to "#0.00".
    critical (dict, optional): Column name -> rule or [rule, rule], Excel comparisons such as "<0.05". Defaults to None.

    Returns:
    None

    Examples:
    >>> with pd.ExcelWriter("out.xlsx", engine="xlsxwriter") as workbook:
    ...     excel_critical_value(df_insurance, workbook, sheet="critical",
    ...                          critical={"charges": ">20000", "age": ["<25", ">50"]})
    """
    if kwargs:
        mapped = _legacy(kwargs, "excel_critical_value")
        workbook, sheet = mapped.get("workbook", workbook), mapped.get("sheet", sheet)
        comment = mapped.get("comment", comment)
    frame = _write_sheet(df, workbook, sheet)
    excel_generic_format(frame, workbook, sheet=sheet, title=title, comment=comment, numFmt=numFmt)
    worksheet = workbook.sheets[sheet]
    for column, rules in (critical or {}).items():
        if column not in frame.columns:  # rwf's df[, i]
            raise KeyError(f"undefined columns selected: {column!r} is not a column of df")
        rules = list(rules) if isinstance(rules, (list, tuple)) else [rules]
        k = list(frame.columns).index(column) + 1
        values = frame[column]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            present = np.isfinite(pd.to_numeric(values, errors="coerce").to_numpy(dtype=float))
        else:  # remove_nc() also makes "" missing
            present = (pd.notna(values) & (values.astype(str) != "")).to_numpy()
        for rule, color in zip(rules, ("red", _R_PURPLE)):
            fmt = workbook.book.add_format({"bg_color": color, "num_format": numFmt})
            for row in np.flatnonzero(present) + 1:
                cell = xl_rowcol_to_cell(row, k)
                worksheet.conditional_format(row, k, row, k, {"type": "formula", "criteria": f"={cell}{rule}",
                                                              "format": fmt})
##########################################################################################
# DATAFRAME TO EXCEL CONFUSION MATRIX
##########################################################################################
def excel_confusion_matrix(df, workbook, title="Rows: predicted class. Columns: observed class. p column: precision; p row: recall; bottom right: accuracy"):
    """
    Write a confusion matrix of confusion_matrix_percent (counts with "sum"
    and "p" margins) to the worksheet "Confusion Matrix", as
    rwf::excel_confusion_matrix: whole-number format, a white-green color
    scale over the counts, the "sum" margins in yellow with whole numbers
    and the "p" margins in yellow with 2 decimals, and title as a comment
    on A1.

    Parameters:
    df (pandas.DataFrame): The table of confusion_matrix_percent (text or numbers).
    workbook (pandas.ExcelWriter): Open writer with the xlsxwriter engine.
    title (str, optional): Comment on cell A1. Defaults to "Rows: predicted class. Columns: observed class. p column: precision; p row: recall; bottom right: accuracy" (rwf's text).

    Returns:
    None

    Examples:
    >>> with pd.ExcelWriter("out.xlsx", engine="xlsxwriter") as workbook:
    ...     excel_confusion_matrix(confusion_matrix_percent([0, 1, 1, 0], [0, 1, 0, 0]), workbook)
    """
    sheet = "Confusion Matrix"
    frame = df.apply(pd.to_numeric, errors="coerce")
    frame = _write_sheet(frame, workbook, sheet)
    excel_generic_format(frame, workbook, sheet=sheet, title=title, numFmt="#0")
    worksheet = workbook.sheets[sheet]
    book = workbook.book
    n_rows, n_cols = frame.shape
    if n_rows >= 2 and n_cols >= 2:
        # rwf's cols = 1:(length(df) - 1), rows = 1:(nrow(df) - 1): from A1, with the header and row names
        worksheet.conditional_format(0, 0, n_rows - 2, n_cols - 2,
                                     {"type": "2_color_scale", "min_color": "white", "max_color": _R_GREEN})
    base = {**_FONT, "border": 1, "border_color": _R_GRAY, "valign": "bottom", "bg_color": "yellow"}
    whole = book.add_format({**base, "num_format": "#0"})
    decimal = book.add_format({**base, "num_format": "#0.00"})
    for i in range(-1, n_rows):
        for j in range(-1, n_cols):
            # row -1 is the header and column -1 the row names: rwf's rows = nrow(df) and
            # cols = ncol(df) reach them when the frame has one row or one column
            if i == -1 or j == -1:
                if (i, j) == (-1, -1) or (i == -1 and n_rows != 1) or (j == -1 and n_cols != 1):
                    continue
                # the labels stay text, as _write_sheet wrote them (a class 0 is "0")
                label = frame.columns[j] if i == -1 else frame.index[i]
                worksheet.write_string(i + 1, j + 1, str(label), whole)
                continue
            # rwf styles by position (the last two rows and columns, the "sum" and "p" margins),
            # not by label: a class named "p" or "sum" is not a margin
            elif i == n_rows - 1 or j == n_cols - 1:
                fmt = decimal
            elif i == n_rows - 2 or j == n_cols - 2:
                fmt = whole
            else:
                continue
            value = frame.iat[i, j]
            worksheet.write(i + 1, j + 1, None if pd.isna(value) else value, fmt)
##########################################################################################
# REPORT DATAFRAME
##########################################################################################
def report_dataframe(df, file=None, type="critical_value", **kwargs):
    """
    Write a data frame to a formatted Excel workbook, or return it unchanged,
    as rwf::report_dataframe.

    Parameters:
    df (pandas.DataFrame): Data to report.
    file (str, optional): Output filename without extension; ".xlsx" is
        appended and an existing file is replaced. If None (default),
        nothing is written and df is returned.
    type (str, optional): "critical_value" (default) writes the sheet with
        excel_critical_value, "matrix" with excel_matrix.
    **kwargs: Passed to excel_critical_value or excel_matrix (sheet, title,
        comment, numFmt, critical, conditional_formatting, ...).

    Returns:
    pandas.DataFrame or None: df when file is None, otherwise None (as in R).

    Examples:
    >>> report_dataframe(df_blood_pressure)
    >>> report_dataframe(df_blood_pressure, file="blood_pressure", sheet="data", critical={"bp_before": ">170"})
    """
    if file is None:
        return df
    filename = f"{file}.xlsx"
    if os.path.exists(filename):
        os.remove(filename)
    with pd.ExcelWriter(filename, engine="xlsxwriter") as workbook:
        if type == "critical_value":
            excel_critical_value(df, workbook, **kwargs)
        if type == "matrix":
            excel_matrix(df, workbook, **kwargs)
    return None
##########################################################################################
# DATA FRAME INDEX
##########################################################################################
def data_frame_index(nrow, ncol):
    """
    Row/column index pairs for every cell of an nrow x ncol table, column by
    column, 1-based (port of rwf::data_frame_index).

    Parameters:
    nrow (int): Number of rows.
    ncol (int): Number of columns.

    Returns:
    pandas.DataFrame: nrow*ncol rows with columns ri (row) and ci (column),
    rwf's matrix's names.

    Examples:
    >>> data_frame_index(3, 2)
    """
    ri = np.tile(np.arange(1, nrow + 1), ncol)
    ci = np.repeat(np.arange(1, ncol + 1), nrow)
    return pd.DataFrame({"ri": ri, "ci": ci})
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    from pwf.datasets import load_dataset
    import os

    df_blood_pressure = load_dataset("blood_pressure")
    df_personality = load_dataset("personality")

    try:
        from .functions_train_test import confusion_matrix_percent
    except ImportError:
        from functions_train_test import confusion_matrix_percent
    with pd.ExcelWriter("functions_excel_example.xlsx", engine="xlsxwriter") as workbook:
        excel_matrix(df_personality.select_dtypes("number").corr(), workbook, sheet="matrix",
                     title="Pearson correlation matrix", conditional_formatting=True, diagonal=True)
        excel_critical_value(df_blood_pressure, workbook, sheet="critical", comment={"sex": "M/F"},
                             critical={"bp_before": ["<110", ">160"]})
        excel_confusion_matrix(confusion_matrix_percent([0, 0, 1, 1, 0, 1, 1, 0, 1, 0],
                                                        [0, 1, 1, 1, 0, 1, 0, 0, 1, 0]), workbook)
    print("saved functions_excel_example.xlsx (sheets: matrix, critical, Confusion Matrix)")
    report_dataframe(df_blood_pressure.head(), file="functions_excel_report", sheet="data")
