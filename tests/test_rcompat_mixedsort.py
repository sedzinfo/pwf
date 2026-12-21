# -*- coding: utf-8 -*-
"""
gtools::mixedsort order (pwf._rcompat.r_mixedsort_key) and cdf()'s MIN and MAX of text columns, which come from
it, against R (section "GTOOLS MIXEDSORT" of make_reference.R, gtools 3.9.5, R 4.6.2 in en_US.UTF-8).
"""
from pathlib import Path

import pandas as pd
import pytest

from pwf._rcompat import r_mixedsort_key
from pwf.functions_cdf import cdf

REF = Path(__file__).parent / "reference"


def test_mixedsort_key_orders_300_random_texts_as_gtools():
    cases = pd.read_csv(REF / "gtools_mixedsort.csv", dtype=str, keep_default_na=False)
    for case, rows in cases.groupby("case", sort=False):
        assert sorted(rows["input"], key=r_mixedsort_key) == list(rows["sorted"]), f"case {case}"


@pytest.mark.parametrize("values, expected", [
    # a sign belongs to the number, so negative codes come before 0 (pwf put them after the positive ones)
    (["2", "-1", "0", "1", "-2", "-10"], ["-10", "-2", "-1", "0", "1", "2"]),
    # a string that ends ranks after a number and before text at the same position
    (["a", "a1", "a10", "a2", "b", "a-1", "a.5"], ["a-1", "a.5", "a1", "a2", "a10", "a", "b"]),
    (["x10y", "x9y", "x9", "x", "10", "9a", "9"], ["9", "9a", "10", "x9", "x9y", "x10y", "x"]),
    # decimals without digits on one side, exponents, a plus sign; 1. and 1 tie and keep their input order
    (["1.", "1", "-.5", ".5", "1e-2", "2E1", "+3"], ["-.5", "1e-2", ".5", "1.", "1", "+3", "2E1"]),
    (["b", "", "a"], ["", "a", "b"]),  # blanks first
])
def test_mixedsort_key_named_cases(values, expected):  # each expected order printed by gtools::mixedsort in R
    assert sorted(values, key=r_mixedsort_key) == expected


def test_cdf_min_max_of_text_columns_match_rwf():
    expected = pd.read_csv(REF / "gtools_mixedsort_cdf.csv", dtype=str, keep_default_na=False)
    df = pd.DataFrame({"a": ["-2", "-1", "0", "1", "2", "10", "9", None],
                       "b": pd.Categorical(["x-1", "x-10", "x2", "x", "a", "B", "b", "A"]),
                       "c": ["2.", "2", "-.5", "1e3", "", "z", "Z", "-x"]})
    check = cdf(df)["check"]
    assert list(check["MIN"]) == list(expected["MIN"])
    assert list(check["MAX"]) == list(expected["MAX"])  # "Z": z and Z tie in gtools, so the input order decides
