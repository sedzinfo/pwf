import datetime

import pandas as pd
import pytest

from conftest import assert_matches_reference
from pwf import functions_unix_time as fu

D1 = datetime.date(2026, 1, 15)
D2 = pd.Timestamp("2026-01-15 14:30:00", tz="GMT")
TIMES = ["2026-03-01 23:00:00", "2026-03-01 05:05:09", "2026-07-04 13:00:01", "2026-12-31 00:30:00"]
TEXT_COLUMNS = ["YEAR", "MONTH_NUMERIC", "DAY_NUMERIC", "HOUR", "MINUTE", "SECOND", "MILLISECOND"]


def _reference(reference, name):
    """Components, JULIAN among them, are zero-padded text: read them as text."""
    return reference(name, dtype=str)


@pytest.mark.parametrize("name, kwargs", [
    ("date", dict(x=D1)),
    ("date_extended", dict(x=D1, extended=True)),
    ("datetime", dict(x=D2)),
    ("datetime_extended", dict(x=D2, extended=True)),
    ("text_date", dict(x="01/15/1900", format="%m/%e/%Y", extended=True)),
    ("text_datetime", dict(x=TIMES, format="%Y-%m-%d %H:%M:%S", extended=True)),
    ("text_breaks", dict(x=TIMES, format="%Y-%m-%d %H:%M:%S", extended=True, breaks=(-1, 6, 12, 18, 22, 24))),
    ("text_tz", dict(x=TIMES, format="%Y-%m-%d %H:%M:%S", tz="America/New_York", extended=True)),
    ("fraction", dict(x=[D2 + pd.Timedelta(seconds=0.5), D2 + pd.Timedelta(seconds=3600.25)], extended=True)),
])
def test_decompose_datetime_matches_rwf(reference, name, kwargs):
    assert_matches_reference(fu.decompose_datetime(**kwargs), _reference(reference, f"unix_time_{name}"), rtol=1e-12)


def test_decompose_datetime_numeric_counts_seconds_from_origin():
    # rwf (R 4.6) counts numbers from the current time; the port uses origin, as documented
    result = fu.decompose_datetime([0, 86400 * 31 + 3600], extended=True)
    assert result["FULL_DATE"].tolist() == ["1970-01-01", "1970-02-01"]
    assert result["FULL_TIME"].tolist() == ["00:00", "01:00"]
    assert result["JULIAN"].tolist() == ["001", "032"]


def test_decompose_datetime_day_period_hours():
    # Night 0-5, Morning 6-11, Noon 12-13, Afternoon 14-17, Evening 18-23, as rwf documents
    hours = [0, 5, 6, 11, 12, 13, 14, 17, 18, 23]
    result = fu.decompose_datetime([f"2020-01-15 {hour:02d}:30:00" for hour in hours], extended=True)
    assert result["DAY_PERIOD"].tolist() == [
        "Night", "Night", "Morning", "Morning", "Noon", "Noon", "Afternoon", "Afternoon", "Evening", "Evening"]


def test_decompose_datetime_missing_values():
    """rwf: a missing value is written ";  ;  ;", so its pieces are "" and "  "."""
    result = fu.decompose_datetime(["2026-01-15 14:30:00", None], extended=True)
    assert result["FULL_DATE"].iloc[0] == "2026-01-15"
    assert result["FULL_DATE"].iloc[1] == "-  -  " and result["QUARTER"].iloc[1] == "QNA"
    assert result["FULL_TIME"].iloc[1] == "  :  " and pd.isna(result["DAY_PERIOD"].iloc[1])


@pytest.mark.parametrize("name, kwargs", [
    ("missing_date", dict(x=[D1, None, D1 + datetime.timedelta(days=200)], extended=True)),
    ("missing_text", dict(x=[None, *TIMES[:2], "2026-13-45 10:00:00"], format="%Y-%m-%d %H:%M:%S",
                          tz="Europe/Athens", extended=True)),
    ("missing_fraction", dict(x=[D2 + pd.Timedelta(seconds=0.5), None,
                                 D2 + pd.Timedelta(seconds=3600.25)])),
])
def test_decompose_datetime_missing_values_match_rwf(reference, name, kwargs):
    """rwf's pieces of a missing value: YEAR "", the others "  ", FULL_DATE "-  -  "; text that
    does not match the format is missing too."""
    expected = reference(f"unix_time_{name}", dtype=str, keep_default_na=False, na_values=["NA"])
    assert_matches_reference(fu.decompose_datetime(**kwargs), expected)


def test_decompose_datetime_ignores_trailing_text_as_rwf():
    """Values from rwf: strptime() ignores what follows the format, but text before it gives NA."""
    result = fu.decompose_datetime(["2026-01-15 10:00:00 extra", "x2026-01-15 10:00:00",
                                    "2026-1-5 1:2:3"], format="%Y-%m-%d %H:%M:%S")
    assert result["FULL_DATE"].tolist() == ["2026-01-15", "-  -  ", "2026-01-05"]
    assert result["FULL_TIME"].tolist() == ["10:00", "  :  ", "01:02"]
    assert result["SECOND"].tolist() == ["00", "  ", "03"]
    result = fu.decompose_datetime(["2026-01-15 10:30:00", "2026-02-01"], format="%Y-%m-%d")
    assert list(result.columns) == ["YEAR", "MONTH_NUMERIC", "DAY_NUMERIC", "FULL_DATE"]
    assert result["FULL_DATE"].tolist() == ["2026-01-15", "2026-02-01"]

@pytest.mark.parametrize("x", [None, [None], [None, None], []])
def test_decompose_datetime_without_dates_fails_as_rwf(x):
    """R: decompose_datetime(NA) fails in rep(";", max(str_count(...), na.rm = TRUE) + 1)."""
    with pytest.raises(ValueError, match="invalid 'times' argument"):
        fu.decompose_datetime(x)


def test_convert_excel_unix_timestamp_matches_rwf(reference):
    result = fu.convert_excel_unix_timestamp([1, 25569, 45000.5])
    assert_matches_reference(pd.DataFrame(result), reference("unix_time_excel"))
    assert fu.convert_excel_unix_timestamp(1) == {"unix_timestamp": -2209075200, "excel_timestamp": 1 / 86400 + 24107}


@pytest.mark.parametrize("tz, full_date, full_time, julian, day_period", [
    ("America/New_York", ["2026-01-14", "2026-06-30"], ["19:00", "20:00"], ["014", "181"],
     "Evening"),
    ("Asia/Tokyo", ["2026-01-15", "2026-07-01"], ["09:00", "09:00"], ["015", "182"], "Morning"),
])
def test_decompose_datetime_date_is_midnight_utc(tz, full_date, full_time, julian, day_period):
    """as.POSIXct() reads a Date as midnight UTC and shows it in tz (rwf's output)."""
    result = fu.decompose_datetime([D1, datetime.date(2026, 7, 1)], tz=tz, extended=True)
    assert result["FULL_DATE"].tolist() == full_date
    assert result["FULL_TIME"].tolist() == full_time
    assert result["JULIAN"].tolist() == julian
    assert result["DAY_PERIOD"].tolist() == [day_period] * 2


def test_convert_excel_unix_timestamp_null_gives_empty():
    """R: convert_excel_unix_timestamp(NULL) -> two numeric(0)."""
    result = fu.convert_excel_unix_timestamp(None)
    assert result["unix_timestamp"].size == 0 and result["excel_timestamp"].size == 0
