import math

import numpy as np
import pandas as pd

from conftest import assert_matches_reference
from pwf import functions_mathematical as fm


def test_angle_conversions_match_rwf(reference):
    expected = reference("mathematical_angles")
    x = expected["x"].to_numpy()
    result = pd.DataFrame({"x": x, "rad2deg": fm.rad2deg(x), "deg2rad": fm.deg2rad(list(x))})
    assert_matches_reference(result, expected, rtol=1e-14)


def test_angle_conversions_of_numbers():
    assert fm.rad2deg(math.pi) == 180.0
    assert fm.deg2rad(180) == math.pi
    assert isinstance(fm.rad2deg(np.float64(1.0)), float)


def test_angle_conversions_keep_names_and_null():
    # R: rad2deg(c(a = pi, b = 1)) keeps the names; rad2deg(NULL) is numeric(0)
    result = fm.rad2deg(pd.Series([math.pi, 1], index=["a", "b"]))
    assert result.index.tolist() == ["a", "b"]
    np.testing.assert_allclose(result, [180, 57.2957795130823], rtol=1e-14)
    assert fm.deg2rad(None).size == 0


def test_angle_conversions_keep_dimnames():
    # R: rad2deg(matrix(c(pi, 0, 1, 2), 2, dimnames = list(c("r1", "r2"), c("c1", "c2"))))
    x = pd.DataFrame([[math.pi, 1], [0, 2]], index=["r1", "r2"], columns=["c1", "c2"])
    result = fm.rad2deg(x)
    assert result.index.tolist() == ["r1", "r2"] and result.columns.tolist() == ["c1", "c2"]
    np.testing.assert_allclose(result, [[180, 57.2957795130823], [0, 114.591559026165]],
                               rtol=1e-14)
