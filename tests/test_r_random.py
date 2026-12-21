"""pwf._r_random must reproduce R's random numbers exactly (references: make_reference.R, "R RANDOM")."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pwf._r_random import RRandom, next_rng_stream, next_rng_substream, qnorm

REF = Path(__file__).parent / "reference"
SEEDS = ["1", "42", "2147483647", "m7"]
LEC_SEEDS = ["123", "1", "m5"]


def _seed(tag):
    return int(tag.replace("m", "-"))


def _floats(name):
    return pd.read_csv(REF / f"{name}.csv", dtype={"value": str})["value"].astype(float).to_numpy()


def _ints(name):
    return pd.read_csv(REF / f"{name}.csv")["value"].to_numpy()


@pytest.mark.parametrize("tag", SEEDS)
def test_runif_exact(tag):
    np.testing.assert_array_equal(RRandom(_seed(tag)).runif(2000), _floats(f"r_random_runif_{tag}"))
    np.testing.assert_array_equal(RRandom(_seed(tag)).runif(50, -3, 8), _floats(f"r_random_runif_range_{tag}"))


@pytest.mark.parametrize("tag", SEEDS)
def test_rnorm_exact(tag):
    np.testing.assert_array_equal(RRandom(_seed(tag)).rnorm(2000), _floats(f"r_random_rnorm_{tag}"))
    np.testing.assert_array_equal(RRandom(_seed(tag)).rnorm(50, 100, 15), _floats(f"r_random_rnorm_params_{tag}"))


def test_qnorm_exact_in_every_branch():
    ref = pd.read_csv(REF / "r_random_qnorm.csv", dtype=str)
    np.testing.assert_array_equal(qnorm(ref["p"].astype(float).to_numpy()), ref["value"].astype(float).to_numpy())


@pytest.mark.parametrize("tag", SEEDS)
def test_sample_exact(tag):
    s = _seed(tag)
    np.testing.assert_array_equal(RRandom(s).sample_int(1000, 300), _ints(f"r_random_sample_int_{tag}"))
    np.testing.assert_array_equal(RRandom(s).sample_int(37, 300, replace=True), _ints(f"r_random_sample_replace_{tag}"))
    np.testing.assert_array_equal(RRandom(s).sample_int(100000, 200, replace=True), _ints(f"r_random_sample_large_{tag}"))
    np.testing.assert_array_equal(RRandom(s).sample_int(int(2e7), 20), _ints(f"r_random_sample_hash_{tag}"))
    np.testing.assert_array_equal(RRandom(s).sample([5, 10, 15, 20, 25, 30, 35], 5), _ints(f"r_random_sample_vector_{tag}"))


@pytest.mark.parametrize("tag", SEEDS)
def test_state_carries_over_between_functions(tag):
    r = RRandom(_seed(tag))
    got = np.concatenate([r.runif(3), r.rnorm(2), r.sample_int(10, 4), r.runif(1)])
    np.testing.assert_array_equal(got, _floats(f"r_random_mixed_{tag}"))


def test_draws_in_pieces_equal_one_draw():
    r = RRandom(5)
    pieces = np.concatenate([r.runif(1), r.runif(700), r.runif(0), r.runif(1000)])
    np.testing.assert_array_equal(pieces, RRandom(5).runif(1701))


@pytest.mark.parametrize("tag", LEC_SEEDS)
def test_lecuyer_exact(tag):
    s = _seed(tag)
    r = RRandom(kind="L'Ecuyer-CMRG").set_seed(s)
    assert r.random_seed == _ints(f"r_random_lecuyer_seed_{tag}").tolist()
    np.testing.assert_array_equal(r.runif(500), _floats(f"r_random_lecuyer_runif_{tag}"))
    np.testing.assert_array_equal(RRandom(s, "L'Ecuyer-CMRG").rnorm(100), _floats(f"r_random_lecuyer_rnorm_{tag}"))
    np.testing.assert_array_equal(RRandom(s, "L'Ecuyer-CMRG").sample_int(1000, 100), _ints(f"r_random_lecuyer_sample_{tag}"))


@pytest.mark.parametrize("tag", LEC_SEEDS)
def test_streams_exact(tag):
    ref = pd.read_csv(REF / f"r_random_lecuyer_streams_{tag}.csv")
    r = RRandom(_seed(tag), "L'Ecuyer-CMRG")
    seed = r.random_seed
    s1 = r.next_rng_stream()
    assert s1 == ref["stream1"].tolist()
    assert next_rng_stream(s1) == ref["stream2"].tolist()
    sub1 = r.next_rng_substream()
    assert sub1 == ref["substream1"].tolist()
    assert next_rng_substream(sub1) == ref["substream2"].tolist()
    assert r.random_seed == seed  # the generator itself is not advanced
    r.random_seed = s1  # assign(".Random.seed", s1)
    np.testing.assert_array_equal(r.runif(20), _floats(f"r_random_lecuyer_stream1_runif_{tag}"))


def test_rng_kind_switch_uses_one_draw_of_the_old_generator():
    ref = pd.read_csv(REF / "r_random_rngkind_switch.csv", dtype=str)
    r = RRandom(99).rng_kind("L'Ecuyer-CMRG")
    assert r.random_seed == ref["seed"].astype(int).tolist()
    assert r.runif(1)[0] == float(ref["value"].iloc[0])


def test_single_number_sample_and_errors():
    assert RRandom(1).sample(10, 3).tolist() == [9, 4, 7]
    with pytest.raises(ValueError):
        RRandom(1).sample_int(5, 6)
    with pytest.raises(RuntimeError):
        RRandom().runif(1)
    with pytest.raises(ValueError):
        next_rng_stream([10403, 1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize("seed", [1, 42])
def test_sample_with_prob_exact(seed):
    small = [0.1, 0.3, 0.05, 0.3, 0.25]
    tied = [1, 2, 2, 3, 3, 3, 1, 5]  # ties exercise revsort's order
    big = _floats("r_random_prob_big_weights")
    np.testing.assert_array_equal(RRandom(seed).sample_int(5, 200, True, small), _ints(f"r_random_prob_replace_{seed}"))
    np.testing.assert_array_equal(RRandom(seed).sample_int(5, 5, False, small), _ints(f"r_random_prob_noreplace_{seed}"))
    np.testing.assert_array_equal(RRandom(seed).sample_int(8, 100, True, tied), _ints(f"r_random_prob_tied_replace_{seed}"))
    np.testing.assert_array_equal(RRandom(seed).sample_int(8, 8, False, tied), _ints(f"r_random_prob_tied_noreplace_{seed}"))
    np.testing.assert_array_equal(RRandom(seed).sample_int(500, 400, True, big), _ints(f"r_random_prob_walker_{seed}"))
    np.testing.assert_array_equal(RRandom(seed).sample_int(500, 100, False, big), _ints(f"r_random_prob_big_noreplace_{seed}"))


def test_sample_prob_errors():
    with pytest.raises(ValueError):
        RRandom(1).sample_int(3, 2, prob=[1, -1, 1])
    with pytest.raises(ValueError):
        RRandom(1).sample_int(3, 2, prob=[1, 1])
    with pytest.raises(ValueError):
        RRandom(1).sample_int(3, 3, prob=[1, 0, 0])


def test_sample_of_a_number_below_one_is_a_one_element_vector():
    # set.seed(1); sample(0.5, 3, TRUE); runif(1) gives 0.5 0.5 0.5 and then 0.90820778999477625
    r = RRandom(1)
    assert r.sample(0.5, 3, True).tolist() == [0.5, 0.5, 0.5]
    assert r.runif(1)[0] == 0.90820778999477625


def test_session_generator_follows_set_seed():
    from pwf._r_random import get_rng, set_seed
    set_seed(1)
    assert get_rng().runif(3).round(7).tolist() == [0.2655087, 0.3721239, 0.5728534]
    set_seed(1, kind="L'Ecuyer-CMRG")
    assert get_rng().kind == "L'Ecuyer-CMRG"
    assert get_rng().runif(2).tolist() == RRandom(1, kind="L'Ecuyer-CMRG").runif(2).tolist()
    set_seed(1, kind="Mersenne-Twister")
    assert get_rng().kind == "Mersenne-Twister"
