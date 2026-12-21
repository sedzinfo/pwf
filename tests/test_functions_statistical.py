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
