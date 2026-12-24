"""
The generate_* functions of rwf draw R's random numbers: after pwf.set_seed(s) the values, and the
generator state afterwards (a following runif(3)), equal those of set.seed(s) and rwf's function.
References: make_reference.R, section "RNG GENDATA" (rng_gendata_*.csv).
"""
import numpy as np
import pandas as pd
import pytest

import pwf
from pwf import functions_generate_data as fg
from pwf import functions_generic as fgen


def _frame(reference, name, **kw):
    return reference(name, **kw)


def _matrix(frame):
    """The long (row, col, value) format back to an array."""
    nrow, ncol = int(frame["row"].max()), int(frame["col"].max())
    out = np.full((nrow, ncol), np.nan)
    out[frame["row"].to_numpy() - 1, frame["col"].to_numpy() - 1] = frame["value"].to_numpy(dtype=float)
    return out


def _inputs(reference, case):
    table = reference("rng_gendata_inputs")
    return _matrix(table[table["case"] == case])


def _codes(df):
    return np.column_stack([pd.Categorical(df[c]).codes + 1 for c in df.columns])


def _call(case):
    """The pwf call matching each reference case (the seed is set by the caller)."""
    cm2 = np.array([[1, .5], [.5, 1]])
    cm3 = np.array([[1, .3, .2], [.3, 1, .4], [.2, .4, 1]])
    return {
        "data_normal": lambda: fg.generate_data(10, 5),
        "data_normal_ms": lambda: fg.generate_data(10, 3, mean=2, sd=3),
        "data_uniform": lambda: fg.generate_data(10, 5, min=1, max=5, type="uniform"),
        "data_uniform_decimal": lambda: fg.generate_data(10, 4, min=1.5, max=4, type="uniform"),
        "data_uniform_single": lambda: fg.generate_data(10, 3, min=3, max=3, type="uniform"),
        "factor_random": lambda: _codes(fg.generate_factor(list("ABCDE"), nrows=10, ncols=3, type="random")),
        "string": lambda: fg.generate_string(nchar=10, vector_length=5),
        "string_pool": lambda: fg.generate_string(vector=["x", "y", "z"], nchar=6, vector_length=3),
        "multiple_response": lambda: fg.generate_multiple_response_vector(range(1, 5), range(1, 5), 10),
        "multiple_response_one": lambda: fg.generate_multiple_response_vector(["a", "b", "c"], 2, 8),
        "correlation_matrix_2": lambda: fg.generate_correlation_matrix(cm2, nrows=20),
        "correlation_matrix_3": lambda: fg.generate_correlation_matrix(cm3, nrows=6),
        "correlation_matrix_default": lambda: fg.generate_correlation_matrix(nrows=5),
    }[case]


NUMERIC_CASES = ["data_normal", "data_normal_ms", "data_uniform", "data_uniform_decimal", "data_uniform_single",
                 "factor_random", "correlation_matrix_2", "correlation_matrix_3", "correlation_matrix_default"]
TEXT_CASES = ["string", "string_pool", "multiple_response", "multiple_response_one"]


def _seeds(reference, case):
    return sorted(reference("rng_gendata_next").query("case == @case")["seed"].unique())


def _check_next(reference, case, seed):
    expected = reference("rng_gendata_next").query("case == @case and seed == @seed")[["u1", "u2", "u3"]]
    np.testing.assert_allclose(pwf.get_rng().runif(3), expected.to_numpy()[0], rtol=1e-12, err_msg="state after")


@pytest.mark.parametrize("case", NUMERIC_CASES)
@pytest.mark.parametrize("which", [0, 1])
def test_numeric_matches_rwf(reference, case, which):
    seed = _seeds(reference, case)[which]
    table = reference("rng_gendata_numeric").query("case == @case and seed == @seed")
    pwf.set_seed(int(seed))
    result = np.asarray(_call(case)(), dtype=float)
    expected = _matrix(table)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    _check_next(reference, case, seed)


@pytest.mark.parametrize("case", TEXT_CASES)
@pytest.mark.parametrize("which", [0, 1])
def test_text_matches_rwf(reference, case, which):
    seed = _seeds(reference, case)[which]
    table = reference("rng_gendata_text", keep_default_na=False).query("case == @case and seed == @seed")
    pwf.set_seed(int(seed))
    assert [str(v) for v in _call(case)()] == table["value"].astype(str).tolist()
    _check_next(reference, case, seed)


def test_misspelled_alias_forwards():
    pwf.set_seed(5)
    a = fg.generate_multiple_responce_vector(responces=range(1, 5), responded=range(1, 5), length=10)
    pwf.set_seed(5)
    assert a == fg.generate_multiple_response_vector(range(1, 5), range(1, 5), 10)


def test_default_correlation_matrix_consumes_the_uniform_draws():
    """R draws nrows * nrows values from the one-element pool 0.1 before the rnorm draw."""
    pwf.set_seed(1)
    fg._default_correlation_matrix(3)
    after = pwf.get_rng().runif(1)
    pwf.set_seed(1)
    pwf.get_rng().sample_int(1, 9, True)
    assert after[0] == pwf.get_rng().runif(1)[0]


@pytest.mark.skipif(fg._reference_lapack() is None,
                    reason="eigenvector signs equal R's only on the same (reference) LAPACK as the references")
@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("name", ["p2", "p3", "p4", "p5", "p6", "three", "ties", "missing"])
def test_simulate_correlation_from_sample_matches_rwf(reference, name, which):
    case = f"simulate_{name}"
    seed = _seeds(reference, case)[which]
    data = pd.DataFrame(_inputs(reference, case))
    expected = _matrix(reference("rng_gendata_numeric").query("case == @case and seed == @seed"))
    pwf.set_seed(int(seed))
    result = fg.simulate_correlation_from_sample(data, nrows=10).to_numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-8)
    _check_next(reference, case, seed)


@pytest.mark.parametrize("which", [0, 1])
def test_generate_missing_matches_rwf(reference, which):
    seed = _seeds(reference, "missing_vector")[which]
    numeric = reference("rng_gendata_numeric")
    pwf.set_seed(int(seed))
    x = pwf.get_rng().rnorm(10)
    result = fg.generate_missing(x, 5)
    expected = _matrix(numeric.query("case == 'missing_vector' and seed == @seed"))[:, 0].astype(int) - 1
    assert np.flatnonzero(np.isnan(result)).tolist() == sorted(expected.tolist())
    _check_next(reference, "missing_vector", seed)
    # the same positions for a pandas Series
    pwf.set_seed(int(seed))
    x = pwf.get_rng().rnorm(10)
    assert np.flatnonzero(fg.generate_missing(pd.Series(x), 5).isna()).tolist() == sorted(expected.tolist())

    seed = _seeds(reference, "missing_frame")[which]
    pwf.set_seed(int(seed))
    frame = fg.generate_missing(pd.DataFrame({"a": range(1, 7), "b": list("abcdef")}), 2)
    expected = _matrix(numeric.query("case == 'missing_frame' and seed == @seed")).astype(int) - 1
    assert np.flatnonzero(frame["a"].isna()).tolist() == sorted(expected[:, 0].tolist())
    assert np.flatnonzero(frame["b"].isna()).tolist() == sorted(expected[:, 1].tolist())
    _check_next(reference, "missing_frame", seed)


def test_missing_zero_draws_nothing():
    pwf.set_seed(3)
    before = list(pwf.get_rng().random_seed)
    fg.generate_missing(np.arange(5.0), 0)
    assert list(pwf.get_rng().random_seed) == before


def test_generic_namesakes_delegate():
    """functions_generic's generate_correlation_matrix / simulate_correlation_from_sample draw R's numbers too."""
    target = np.array([[1, .5], [.5, 1]])
    pwf.set_seed(6)
    a = fgen.generate_correlation_matrix(target, nrows=20)
    pwf.set_seed(6)
    np.testing.assert_allclose(a.to_numpy(), fg.generate_correlation_matrix(target, nrows=20).to_numpy())
    data = pd.DataFrame({"u": [1, 2, 3, 5, 4, 7], "v": [2, 1, 4, 4, 6, 5]})
    pwf.set_seed(7)
    b = fgen.simulate_correlation_from_sample(data, nrows=10)
    pwf.set_seed(7)
    np.testing.assert_allclose(b.to_numpy(), fg.simulate_correlation_from_sample(data, nrows=10).to_numpy())


@pytest.mark.parametrize("name", ["generate_correlation_matrix",
                                  "simulate_correlation_from_sample"])
def test_generic_examples_show_rwf(name):
    """The docstring examples print R's values: rwf after set.seed(12345), same calls (R 4.6.2)."""
    import doctest
    function = getattr(fgen, name)
    test = doctest.DocTestParser().get_doctest(function.__doc__, dict(vars(fgen)), name, None, 0)
    assert doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE).run(test).failed == 0


# Values from rwf under the reference BLAS/LAPACK (seeds 11 and 99; the frame below), nrows = 1.
@pytest.mark.skipif(fg._reference_lapack() is None, reason="needs the reference LAPACK R used")
@pytest.mark.parametrize("seed, values, nxt", [
    (11, [5.18995782305157, 3.62666176692537, 2.00889592876848], 0.08649589),
    (99, [4.15900151109164, 3.71211094067717, 4.71789274226384], 0.6714276),
])
def test_simulate_one_row_is_p_by_one_like_r(seed, values, nxt):
    """R's mvrnorm(1, ...) drops to a vector, so rwf returns p rows x 1 column."""
    data = pd.DataFrame({"u": [1, 2, 3, 5, 4, 7], "v": [2, 1, 4, 4, 6, 5], "w": [3, 5, 2, 8, 1, 2]})
    pwf.set_seed(seed)
    result = fg.simulate_correlation_from_sample(data, nrows=1)
    assert result.shape == (3, 1)
    assert result.index.tolist() == ["u", "v", "w"]
    np.testing.assert_allclose(result.iloc[:, 0].to_numpy(), values, rtol=1e-10)
    np.testing.assert_allclose(pwf.get_rng().runif(1)[0], nxt, atol=1e-7)


def test_generate_missing_matrix_unchanged_like_r():
    """R: a matrix takes the data-frame branch with names(df) NULL: unchanged, nothing drawn (seed 11, next runif 0.2772498)."""
    m = np.arange(1, 7).reshape(2, 3)
    pwf.set_seed(11)
    result = fg.generate_missing(m, 1)
    np.testing.assert_array_equal(result, m)
    assert result is not m
    np.testing.assert_allclose(pwf.get_rng().runif(1)[0], 0.2772498, atol=1e-7)
