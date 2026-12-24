import numpy as np
import pandas as pd
import pytest

from conftest import assert_matches_reference
from pwf import functions_statistical as stats

VECTOR = np.array([3, 7, 1, 7, np.nan, 12, 5, 9, 2, 7, 15, 4])
TYPES = ["z", "uz", "sten", "t", "stanine", "center", "center_reversed", "percent", "percentile", "scale_zero_one",
         "normal_density", "cumulative_density"]


def test_compute_standard_matches_rwf(reference):
    result = pd.DataFrame({t: stats.compute_standard(VECTOR, mean=2, sd=3, type=t) for t in TYPES})
    assert_matches_reference(result, reference("compute_standard_types"), rtol=1e-12)
    assert_matches_reference(stats.compute_standard(VECTOR, type="all"), reference("compute_standard_all"),
                             rtol=1e-12)


def test_compute_scaling_matches_rwf():
    np.testing.assert_allclose(
        stats.compute_scaling([1, 100, 564], min_input=1, max_input=564, min_output=1, max_output=10),
        [1.0, 2.582593250444049, 10.0], rtol=1e-14)
    np.testing.assert_allclose(stats.compute_scaling([1, 2, 3, 4, 5], min_input=1, max_input=5),
                               [1, 3.25, 5.5, 7.75, 10])
    np.testing.assert_allclose(stats.compute_scaling([2, 3, 4], min_input=1, max_input=5), [3.25, 5.5, 7.75])
    np.testing.assert_allclose(stats.compute_scaling([3, 7, 11], min_output=0, max_output=100), [0, 50, 100])
    np.testing.assert_allclose(stats.compute_scaling([1, 2, 3], min_output=10, max_output=1), [10, 5.5, 1])
    np.testing.assert_allclose(stats.compute_scaling([1, np.nan, 5]), [1, np.nan, 10])


def test_compute_scaling_stops_on_a_bad_scale():
    with pytest.raises(ValueError, match="larger"):
        stats.compute_scaling([2, 2])
    with pytest.raises(ValueError, match="larger"):
        stats.compute_scaling([1, 2, 3], min_input=5, max_input=1)
    with pytest.raises(ValueError, match="numeric"):
        stats.compute_scaling(["a", "b"])


def test_statistical_helpers_match_rwf(reference):
    noise = reference("disattenuation_data")
    expected = reference("statistical_helpers").iloc[0]
    adjustment = stats.compute_adjustment(0.05, 7)
    got = {"disattenuation": stats.compute_disattenuation(noise["v1"], noise["e1"], noise["v2"], noise["e2"]),
           "skewness": stats.compute_skewness(VECTOR), "kurtosis": stats.compute_kurtosis(VECTOR),
           "standard_error": stats.compute_standard_error(VECTOR),
           "confidence_interval": stats.compute_confidence_interval(VECTOR),
           "sidak": adjustment["sidak"], "bonferroni": adjustment["bonferroni"]}
    for name, value in got.items():
        assert value == pytest.approx(expected[name], rel=1e-12), name


def test_skewness_kurtosis_empty():
    # e1071-style formulas in rwf give NaN for a vector with no values
    assert np.isnan(stats.compute_skewness(np.array([])))
    assert np.isnan(stats.compute_kurtosis([np.nan, np.nan]))


def test_compute_adjustment_is_vectorised_as_rwf():
    """R: compute_adjustment(0.05, 0) gives sidak 1, bonferroni Inf; vectors give vectors."""
    assert stats.compute_adjustment(0.05, 0) == {"sidak": 1.0, "bonferroni": np.inf}
    result = stats.compute_adjustment([0.05, 0.01], [2, 4])
    np.testing.assert_allclose(result["sidak"], [0.02532057, 0.00250943], rtol=1e-6)
    np.testing.assert_allclose(result["bonferroni"], [0.025, 0.0025])


def test_compute_standard_with_an_unknown_input_as_rwf():
    """R: compute_standard(c(1, 2, 3, 4, 6), type = "center", input = "raw") is
    -2.2 -1.2 -0.2 0.8 2.8 and type = "percent" 16.66667 ... 100 (z is not used); type = "z" or
    "all" fail: "object 'z' not found"."""
    vector = [1, 2, 3, 4, 6]
    np.testing.assert_allclose(stats.compute_standard(vector, type="center", input="raw"),
                               [-2.2, -1.2, -0.2, 0.8, 2.8])
    np.testing.assert_allclose(stats.compute_standard(vector, type="percent", input="raw"),
                               [100 / 6, 200 / 6, 50, 400 / 6, 100])
    for score_type in ["z", "all"]:
        with pytest.raises(ValueError, match="object 'z' not found"):
            stats.compute_standard(vector, type=score_type, input="raw")


def test_compute_scaling_rejects_logical_input_as_rwf():
    with pytest.raises(ValueError, match="x must be numeric"):
        stats.compute_scaling([True, False])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("vector", [[], [np.nan], [5]])
def test_standard_error_of_fewer_than_two_values_is_na_as_rwf(vector):
    """R: compute_standard_error(numeric(0)) and (5) are NA, without warnings."""
    assert np.isnan(stats.compute_standard_error(vector))
    assert np.isnan(stats.compute_confidence_interval(vector))


def test_compute_adjustment_recycles_as_rwf():
    """R: compute_adjustment(c(.05, .01, .1, .2), c(2, 4)); lengths 3 and 2 give R's warning."""
    result = stats.compute_adjustment([0.05, 0.01, 0.1, 0.2], [2, 4])
    np.testing.assert_allclose(result["sidak"], [0.02532056551910367, 0.00250943006631887,
                                                 0.05131670194948623, 0.05425839099682417],
                               rtol=1e-14)
    np.testing.assert_allclose(result["bonferroni"], [0.025, 0.0025, 0.05, 0.05], rtol=1e-14)
    with pytest.warns(UserWarning, match="longer object length is not a multiple"):
        result = stats.compute_adjustment([0.05, 0.01, 0.1], [2, 4])
    np.testing.assert_allclose(result["sidak"], [0.02532056551910367, 0.00250943006631887,
                                                 0.05131670194948623], rtol=1e-14)


def test_compute_adjustment_null_and_warnings_like_rwf():
    """R: compute_adjustment(NULL, 3) and (0.05, NULL) give numeric(0) for both; lengths 2 and 3
    warn twice (sidak's power and bonferroni's division)."""
    import warnings
    for a, ntests in [(None, 3), (0.05, None), ([], 3)]:
        result = stats.compute_adjustment(a, ntests)
        assert result["sidak"].size == 0 and result["bonferroni"].size == 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = stats.compute_adjustment([0.05, 0.01], [1, 2, 3])
    assert [str(w.message) for w in caught] == [
        "longer object length is not a multiple of shorter object length"] * 2
    np.testing.assert_allclose(result["sidak"], [0.05, 0.005012562893380035, 0.016952427508441503],
                               rtol=1e-14)
    np.testing.assert_allclose(result["bonferroni"], [0.05, 0.005, 0.05 / 3], rtol=1e-14)


@pytest.mark.parametrize("x", [[True, None], pd.array([True, None], dtype="boolean"),
                               pd.Categorical([1, 2])])
def test_compute_scaling_rejects_logical_with_na_and_factors_as_rwf(x):
    """R: compute_scaling(c(TRUE, NA)) and compute_scaling(factor(c(1, 2))) stop with
    'x must be numeric'."""
    with pytest.raises(ValueError, match="x must be numeric"):
        stats.compute_scaling(x)


@pytest.mark.filterwarnings("error")
def test_standard_error_with_an_infinite_value_is_nan_as_rwf():
    """R: compute_standard_error(c(1, Inf)) and compute_confidence_interval(c(1, Inf)) are NaN."""
    assert np.isnan(stats.compute_standard_error([1, np.inf]))
    assert np.isnan(stats.compute_confidence_interval([1, np.inf]))
