import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import assert_matches_reference
from pwf import glm_irt_u as irt


def test_response_and_information_functions_match_rwf(reference):
    expected = reference("irt_u_theta")
    theta = expected["theta"].to_numpy()
    result = pd.DataFrame({
        "theta": theta,
        "a5_b0": irt.compute_unidimensional_theta(a=5, b=0, theta=theta),
        "a1_bm1": irt.compute_unidimensional_theta(a=1, b=-1, theta=theta),
        "a10_g1": irt.compute_unidimensional_theta(a=10, b=0, g=.1, theta=theta),
        "a2_g2_i9": irt.compute_unidimensional_theta(a=2, b=.5, g=.2, i=.9, theta=theta),
        "a1_d1": irt.compute_unidimensional_theta(a=1, b=0, d=1, theta=theta),
        "info_1pl": irt.compute_info_1pl(b=1, theta=theta),
        "info_2pl": irt.compute_info_2pl(a=1.5, b=1, theta=theta),
        "info_3pl": irt.compute_info_3pl(a=1.5, b=1, g=.2, theta=theta),
        "se_2pl": irt.compute_se_theta(irt.compute_info_2pl(a=1.5, b=1, theta=theta)),
    })
    assert_matches_reference(result, expected, rtol=1e-12)


def test_response_function_is_vectorised_over_parameters(reference):
    result = irt.compute_unidimensional_theta(a=[1, 2, 0.5], b=[0, 1, -1], g=[0, .1, .2], i=[1, .9, .8], theta=0.5)
    assert_matches_reference(pd.DataFrame({"value": result}), reference("irt_u_theta_vectorised"), rtol=1e-12)


def test_ability_estimates_match_rwf(reference):
    result = [
        irt.compute_unidimensional_ability(a=[0.39, 0.45, 0.52, 0.3, 0.35, 0.43, 0.42, 0.44, 0.34, 0.42],
                                           b=[-1.96, -1.9, -1.38, -0.58, 0.48, -0.81, -0.35, 1.59, 1.33, 2.93],
                                           u=[1, 1, 1, 1, 0, 0, 1, 0, 1, 0], d=1.7, g=None),
        irt.compute_unidimensional_ability(a=[1.27, 0.9, 0.94, 0.95, 0.55, 0.6, 0.44, 0.4],
                                           b=[-0.54, 0.18, 0.21, 1.26, 1.73, -0.87, 1.72, 2.67],
                                           u=[1, 1, 1, 1, 0, 0, 0, 0], d=1.7, g=None),
        irt.compute_unidimensional_ability(a=[0.41, 0.32, 0.33, 1.2, 0.63, 0.62, 0.7, 0.61, 0.38, 0.53, 0.6, 1.16],
                                           b=[-1.4, -1.3, -1.17, 0.2, 0.71, 0.86, -0.12, 0.12, 2.06, 1.38, 1.18, -0.33],
                                           u=[1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0], d=1.7, g=None),
        irt.compute_unidimensional_ability(a=[1, 1.5, 2, 0.8], b=[-1, 0, 1, 2], g=[.2, .1, .25, .15], u=[1, 1, 0, 1]),
    ]
    assert_matches_reference(pd.DataFrame({"example": [1, 2, 3, 4], "theta": result}),
                             reference("irt_u_ability"), rtol=1e-10)


def test_ability_limits_match_rwf(reference):
    result = pd.DataFrame({"case": ["all_correct", "all_wrong"], "theta": [
        irt.compute_unidimensional_ability(a=[1, 1, 1], b=[0, 0, 0], u=[1, 1, 1]),
        irt.compute_unidimensional_ability(a=[1, 1, 1], b=[0, 0, 0], u=[0, 0, 0], lim_theta=(-4, 4)),
    ]})
    assert_matches_reference(result, reference("irt_u_ability_limits"), rtol=1e-10)


def test_scalars_give_floats():
    assert isinstance(irt.compute_unidimensional_theta(a=10, b=0), float)
    assert isinstance(irt.compute_info_3pl(a=1.5, b=1, g=.2, theta=0), float)
    assert np.isclose(irt.compute_se_theta(4), 0.5)


def test_recycling_and_overflow_like_r():
    """R values: recycled vectors, and exp() overflow without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        theta = irt.compute_unidimensional_theta(a=[1, 2], b=0, theta=[-1, 0, 1, 2])
        np.testing.assert_allclose(theta,
                                   [0.154204234067179, 0.5, 0.845795765932821, 0.998896318965105],
                                   rtol=1e-12)
        np.testing.assert_allclose(irt.compute_info_2pl(a=[1, 2], b=0, theta=[-1, 0, 1, 2]),
                                   [0.1966119332414819, 1, 0.1966119332414819, 0.0706508248531644],
                                   rtol=1e-12)
        np.testing.assert_allclose(irt.compute_info_3pl(a=[1, 2], b=0, g=.2, theta=[-1, 0, 1, 2]),
                                   [0.101894145671918, 0.666666666666667, 0.146509947100134,
                                    0.056314373138003], rtol=1e-12)
        assert irt.compute_unidimensional_theta(a=1, theta=-1000) == 0
        np.testing.assert_array_equal(irt.compute_se_theta([0, 4]), [np.inf, 0.5])
        # R: compute_info_3pl(a = 1, b = 0, g = 1, theta = 0) is NaN (0 / 0) without a warning
        assert np.isnan(irt.compute_info_3pl(a=1, b=0, g=1, theta=0))
        # R: a matrix theta keeps its shape and a runs down its columns
        theta = irt.compute_unidimensional_theta(a=[1, 2], theta=np.array([[-1, 1], [0, 2]]))
        np.testing.assert_allclose(theta, [[0.154204234067179, 0.845795765932821],
                                           [0.5, 0.998896318965105]], rtol=1e-12)
    with pytest.warns(RuntimeWarning, match="NaNs produced"):  # R: compute_se_theta(c(-1, 0, 4))
        np.testing.assert_array_equal(irt.compute_se_theta([-1, 0, 4]), [np.nan, np.inf, 0.5])
    with pytest.warns(UserWarning, match="not a multiple"):
        info = irt.compute_info_1pl(b=[0, 1, 2], theta=[-1, 0])
    np.testing.assert_allclose(info, [0.1966119332414819, 0.1966119332414819, 0.0451766597309121],
                               rtol=1e-12)


def _recorded(fn, **kwargs):
    """The result of fn and the number of warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(**kwargs)
    return result, len(caught)


def test_recycling_warns_once_per_operation_like_r():
    """R recycles and warns per operation, so the counts and the recycled values are R's."""
    # R: compute_info_2pl(a = c(1, 2), b = 0, theta = c(-1, 0, 1)) warns twice
    info, n = _recorded(irt.compute_info_2pl, a=[1, 2], b=0, theta=[-1, 0, 1])
    assert n == 2
    np.testing.assert_allclose(info, [0.196611933241482, 1, 0.196611933241482], rtol=1e-12)
    # R: compute_info_2pl(a = 1:5, b = c(0, 1), theta = c(-1, 0, 1)): theta - b has 3 values,
    # which run to 5 (the 4th is a[4] * (theta[1] - b[1]))
    info, n = _recorded(irt.compute_info_2pl, a=[1, 2, 3, 4, 5], b=[0, 1], theta=[-1, 0, 1])
    assert n == 2
    np.testing.assert_allclose(info, [0.196611933241482, 0.419974341614026, 0.406589937578208,
                                      0.282603299412658, 0.166201416769754], rtol=1e-12)
    # R: compute_info_3pl(a = c(1, 2), b = 0, g = .2, theta = c(-1, 0, 1)) warns twice
    info, n = _recorded(irt.compute_info_3pl, a=[1, 2], b=0, g=.2, theta=[-1, 0, 1])
    assert n == 2
    np.testing.assert_allclose(info, [0.1018941456719185, 0.666666666666667, 0.146509947100134],
                               rtol=1e-12)
    # R: compute_info_3pl(a = 1, b = 0, g = c(.1, .2), theta = c(-1, 0, 1)) warns 4 times
    info, n = _recorded(irt.compute_info_3pl, a=1, b=0, g=[.1, .2], theta=[-1, 0, 1])
    assert n == 4
    np.testing.assert_allclose(info, [0.1391310102292120, 0.1666666666666666, 0.1706720655090299],
                               rtol=1e-12)
    # R: compute_info_3pl(a = c(1, 2), b = c(0, 1, 2), g = c(.1, .2, .3, .4), theta = -1:3)
    info, n = _recorded(irt.compute_info_3pl, a=[1, 2], b=[0, 1, 2], g=[.1, .2, .3, .4],
                        theta=[-1, 0, 1, 2, 3])
    assert n == 7
    np.testing.assert_allclose(info, [0.1391310102292120, 0.1355952667452286, 0.0758080554196346,
                                      0.0420821900333794, 0.0932324626886741], rtol=1e-12)
    info, n = _recorded(irt.compute_info_3pl, a=[1, 2, 3, 4, 5], b=[0, 1], g=.2, theta=[-1, 0, 1])
    assert n == 2
    np.testing.assert_allclose(info, [0.10189414567191846, 0.13559526674522865, 0.32206501547370797,
                                      0.01896725312819237, 0.00433343313551421], rtol=1e-12)
    # R: compute_unidimensional_theta with the same a, b, g and theta warns 4 times
    p, n = _recorded(irt.compute_unidimensional_theta, a=[1, 2], b=[0, 1, 2], g=[.1, .2, .3, .4],
                     theta=[-1, 0, 1, 2, 3])
    assert n == 4
    np.testing.assert_allclose(p, [0.238783810660461, 0.225736550742317, 0.407942963847025,
                                   0.999337791379063, 0.971046380414894], rtol=1e-12)
    p, n = _recorded(irt.compute_unidimensional_theta, a=[1, 2, 3, 4, 5], b=[0, 1],
                     theta=[-1, 0, 1])
    assert n == 2
    np.testing.assert_allclose(p, [0.154204234067178703, 0.032170688427895930, 0.993976230097404656,
                                   0.001103681034895266, 0.000201403253470474], rtol=1e-12)
    # R: a = 1:4 against a 2 x 3 matrix theta keeps the matrix and warns twice
    info, n = _recorded(irt.compute_info_2pl, a=[1, 2, 3, 4], b=0,
                        theta=np.array([[-1, 1, 3], [0, 2, 4]]))
    assert n == 2
    np.testing.assert_allclose(info, [[0.196611933241482, 0.40658993757820799, 0.04517665973091200],
                                      [1, 0.00536380273210189, 0.00134095068302547]], rtol=1e-12)
    # R: compute_info_1pl(b = c(0, 1), theta = c(-1, 0, 1)) warns once; numeric(0) gives numeric(0)
    assert _recorded(irt.compute_info_1pl, b=[0, 1], theta=[-1, 0, 1])[1] == 1
    info, n = _recorded(irt.compute_info_2pl, a=[], b=0, theta=[1, 2])
    assert info.size == 0 and n == 0


def test_ability_missing_response_errors_like_r():
    """R: missing value where TRUE/FALSE needed (NA in u, or a and b shorter than u)."""
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        irt.compute_unidimensional_ability(a=[1, 1, 1, 1], b=[0, 0, 0, 0], u=[1, np.nan, 1, 0])
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        irt.compute_unidimensional_ability(a=[1, 1], b=[0, 0], u=[1, 0, 1])
    with pytest.raises(TypeError, match='argument "u" is missing'):
        irt.compute_unidimensional_ability(a=[1], b=[0])
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):  # R: d = NA
        irt.compute_unidimensional_ability(a=[1, 1.2], b=[0, 0.3], u=[1, 0], d=np.nan)


def test_ability_of_single_numbers_like_r():
    """R: compute_unidimensional_ability(a = 1.2, b = 0.3, u = 1) and with g = 0.2, u = 0."""
    assert np.isclose(irt.compute_unidimensional_ability(a=1.2, b=0.3, u=1), 5.38967426094314,
                      rtol=1e-12, atol=0)
    assert np.isclose(irt.compute_unidimensional_ability(a=1.2, b=0.3, g=0.2, u=0),
                      -4.75759956941927, rtol=1e-12, atol=0)
