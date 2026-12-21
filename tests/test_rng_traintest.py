"""k_fold and k_sample draw R's random numbers: pwf.set_seed(s) then the function gives the folds of set.seed(s)
then rwf's function in R, and leaves the generator in R's state (references: make_reference.R, "RNG TRAINTEST")."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pwf
from pwf import functions_train_test as ftt

REF = Path(__file__).parent / "reference"


def _csv(name):
    return pd.read_csv(REF / f"rng_traintest_{name}.csv", keep_default_na=False)


STATUS = _csv("status")
INDEX = _csv("index")
AFTER = _csv("after")
MTCARS = _csv("mtcars").drop(columns="row")


def _frame(data):
    if data == "mtcars":
        return MTCARS, "mpg ~ cyl + disp + hp"
    n = int(data[1:])
    return pd.DataFrame({"y": np.arange(1, n + 1), "x": 2 * np.arange(1, n + 1)}), "y ~ x"


def _vector(case, part, fold):
    rows = INDEX[(INDEX["case"] == case) & (INDEX["part"] == part) & (INDEX["fold"] == fold)]
    return rows.sort_values("position")["value"].to_numpy().astype(int)


def _run(row, capsys):
    frame, formula = _frame(row["data"])
    pwf.set_seed(int(row["seed"]))
    function = getattr(ftt, row["fn"])
    try:
        return function(frame, formula, k=int(row["k"]))
    finally:
        capsys.readouterr()


def _next_uniforms(case):
    return AFTER[AFTER["case"] == case].sort_values("draw")["u"].to_numpy()


@pytest.mark.parametrize("case", STATUS[STATUS["fn"] == "k_fold"]["case"])
def test_k_fold_draws_are_rs(case, capsys):
    row = STATUS[STATUS["case"] == case].iloc[0]
    result = _run(row, capsys)
    np.testing.assert_array_equal(result["index"], _vector(case, "index", "all"))
    for i in range(1, int(row["k"]) + 1):
        np.testing.assert_array_equal(result["f"]["index"][f"f{i}"], _vector(case, "test", f"f{i}"))
    # the generator is where R's is
    np.testing.assert_allclose(pwf.get_rng().runif(3), _next_uniforms(case), rtol=1e-14, atol=0)


@pytest.mark.parametrize("case", STATUS[(STATUS["fn"] == "k_sample") & (STATUS["status"] == "ok")]["case"])
def test_k_sample_draws_are_rs(case, capsys):
    row = STATUS[STATUS["case"] == case].iloc[0]
    result = _run(row, capsys)
    np.testing.assert_array_equal(result["index"], _vector(case, "index", "all")) if int(row["k"]) > 1 else None
    for part in ["train", "test", "validation"]:
        for i in range(1, int(row["k"]) + 1):
            expected = _vector(case, part, f"fold{i}")
            np.testing.assert_array_equal(result["f"]["index"][part][f"fold{i}"], expected, err_msg=f"{part} {i}")
            # the rows of the sets are those the indices name (1-based)
            frame, _ = _frame(row["data"])
            pd.testing.assert_frame_equal(result["f"][part][f"fold{i}"],
                                          frame[result["f"][part][f"fold{i}"].columns].iloc[expected - 1])
    np.testing.assert_allclose(pwf.get_rng().runif(3), _next_uniforms(case), rtol=1e-14, atol=0)


@pytest.mark.parametrize("case", STATUS[STATUS["status"] != "ok"]["case"])
def test_k_sample_failure_and_draws_before_it_are_rs(case, capsys):
    """Folds too small to split fail as in R; with a lone row j (n = 7, k = 7) R's sample(j) draws a
    permutation of 1..j, which the state at the failure shows (a plain sample of the row would draw nothing)."""
    row = STATUS[STATUS["case"] == case].iloc[0]
    with pytest.raises(IndexError, match="subscript out of bounds"):
        _run(row, capsys)
    np.testing.assert_allclose(pwf.get_rng().runif(3), _next_uniforms(case), rtol=1e-14, atol=0)


def test_k_sample_lone_row_draws_a_permutation_of_one_to_j(capsys):
    """sample(7) is a permutation of 1..7, not the row 7: in a fold holding only row 7 a split uses all of them."""
    pwf.set_seed(1)
    expected = pwf.get_rng().sample_int(7)
    pwf.set_seed(1)
    drawn = pwf.get_rng().sample(7)
    np.testing.assert_array_equal(drawn, expected)
    assert len(drawn) == 7


def test_k_fold_k_sample_k_one_draw_nothing_for_the_index(capsys):
    """k = 1: rep(1, n), no draw for the index; k_sample's one sample(which(index == 1)) is the only draw."""
    frame, formula = _frame("n12")
    pwf.set_seed(7)
    ftt.k_sample(frame, formula, k=1)
    capsys.readouterr()
    after = pwf.get_rng().runif(3)
    pwf.set_seed(7)
    pwf.get_rng().sample(np.arange(1, 13))
    np.testing.assert_array_equal(after, pwf.get_rng().runif(3))


def test_k_fold_k_one_fails_before_any_draw_as_rs_cut(capsys):
    # R: cut(1:10, breaks = 1) -> "invalid number of intervals", nothing drawn;
    # after set.seed(1) the next runif(1) is 0.2655087 (checked in R)
    df = pd.DataFrame({"y": np.arange(1.0, 11), "x": 2.0 * np.arange(1, 11)})
    pwf.set_seed(1)
    with pytest.raises(ValueError, match="invalid number of intervals"):
        ftt.k_fold(df, "y ~ x", k=1)
    assert pwf.get_rng().runif(1)[0] == pytest.approx(0.2655087, abs=1e-7)
