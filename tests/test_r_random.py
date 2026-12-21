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


# ---------------------------------------------------------------------------------------------------------
# Long runs against R (make_reference.R, "R RANDOM LONG RUNS"): every step-th value and the whole .Random.seed
# afterwards, so that the bulk code paths (numpy MT19937, L'Ecuyer lanes, blocks of rejection sampling) are
# held to R's numbers and to R's state, and take not one uniform too many or too few.
# ---------------------------------------------------------------------------------------------------------
def _w(n):
    """The prob weights of the reference: zeros and many ties (make_reference.R: r_long_w)."""
    return ((np.arange(1, n + 1) * 7919) % 13).astype(float)


_LONG = {
    "runif": (61, lambda r: r.runif(int(1e5))),
    "rnorm": (61, lambda r: r.rnorm(int(1e5))),
    "runif3m": (1009, lambda r: r.runif(int(3e6))),
    "rnorm22m": (1009, lambda r: r.rnorm(int(2.2e6))),
    "rep10": (31, lambda r: r.sample_int(10, int(1e5), replace=True)),
    "rep1": (31, lambda r: r.sample_int(1, int(1e5), replace=True)),
    "rep1000": (31, lambda r: r.sample_int(1000, int(1e5), replace=True)),
    "rep1024": (31, lambda r: r.sample_int(1024, int(1e5), replace=True)),
    "rep1025": (31, lambda r: r.sample_int(1025, int(1e5), replace=True)),
    "rep65537": (31, lambda r: r.sample_int(65537, int(1e5), replace=True)),
    "rep1e9": (31, lambda r: r.sample_int(int(1e9), int(1e5), replace=True)),
    "rep5e9": (31, lambda r: r.sample_int(int(5e9), int(1e5), replace=True)),  # above 2^31
    "rep2p40": (31, lambda r: r.sample_int(2 ** 40 + 3, int(1e5), replace=True)),
    "rep4e15": (31, lambda r: r.sample_int(int(4e15), int(1e5), replace=True)),  # near R's limit 2^52
    "perm1e5": (31, lambda r: r.sample_int(int(1e5))),
    "perm2000": (1, lambda r: r.sample_int(2000)),
    "part1e5": (31, lambda r: r.sample_int(int(1e5), int(3e4))),
    "part33": (1, lambda r: r.sample_int(33, 20)),
    "hash1.2e7": (31, lambda r: r.sample_int(int(1.2e7), int(1e5))),  # R's hashed sample2
    "hash5e9": (31, lambda r: r.sample_int(int(5e9), int(1e5))),
    "hash_dups": (31, lambda r: r.sample_int(int(1.0000001e7), int(3e5))),  # about 4500 repeats are redrawn
    "probrep50": (31, lambda r: r.sample_int(50, int(1e5), True, _w(50))),
    "probrep199": (31, lambda r: r.sample_int(199, int(1e5), True, _w(199))),  # below the Walker threshold
    "walker1000": (31, lambda r: r.sample_int(1000, int(1e5), True, _w(1000))),
    "walker1025": (31, lambda r: r.sample_int(1025, int(1e5), True, _w(1025))),
    "probnorep300": (1, lambda r: r.sample_int(300, 276, False, _w(300))),
    "probnorep2000": (1, lambda r: r.sample_int(2000, 1846, False, _w(2000))),
}
_LONG_ONCE = {"runif3m", "rnorm22m", "rep1", "rep4e15", "hash_dups", "probnorep2000"}  # on the first seed of a kind only
_LONG_RUNS = [("mt", "Mersenne-Twister", 1), ("mt", "Mersenne-Twister", 42), ("mt", "Mersenne-Twister", -7),
              ("lec", "L'Ecuyer-CMRG", 123), ("lec", "L'Ecuyer-CMRG", -5)]
_LONG_PARAMS = [pytest.param(short, kind, seed, case, id=f"{short}_{case}_s{seed}")
                for short, kind, seed in _LONG_RUNS for case in _LONG
                if not (case in _LONG_ONCE and seed not in (1, 123))]


@pytest.mark.parametrize("short,kind,seed,case", _LONG_PARAMS)
def test_long_runs_equal_r_with_state(short, kind, seed, case):
    step, call = _LONG[case]
    name = f"r_random_long_{short}_{case}_s{str(seed).replace('-', 'm')}"
    r = RRandom(seed, kind)
    got = call(r)
    ref = pd.read_csv(REF / f"{name}.csv", dtype={"value": str})["value"]
    if got.dtype.kind == "f":
        np.testing.assert_array_equal(got[::step], ref.astype(float).to_numpy())
    else:
        np.testing.assert_array_equal(got[::step], ref.astype(np.int64).to_numpy())
    assert r.random_seed == _ints(f"{name}_seed").tolist()  # R's .Random.seed after the call


def test_unif_index_with_size_equals_single_calls():
    a, b = RRandom(3), RRandom(3)
    one = [a.unif_index(1000) for _ in range(500)]
    assert b.unif_index(1000, 500).tolist() == one
    assert a.random_seed == b.random_seed


@pytest.mark.parametrize("kind", ["Mersenne-Twister", "L'Ecuyer-CMRG"])
def test_draws_in_pieces_equal_one_draw_every_size(kind):
    # the L'Ecuyer lanes start at 600 draws; pieces on both sides of it must continue one stream
    whole = RRandom(9, kind).runif(5000)
    r = RRandom(9, kind)
    pieces = np.concatenate([r.runif(k) for k in (1, 599, 600, 601, 2, 1200, 1997)])
    np.testing.assert_array_equal(pieces, whole)


def test_qnorm_far_tail_matches_r_4_6():
    # R >= 4.3 has its own branch for r = sqrt(-log p) > 27 (p below about 2.5e-317); values from R 4.6.2
    p = [5e-324, 1e-323, 2e-323, 1e-320, 1e-318, 1e-315, 1e-312, 2.5e-317, 2.6e-317]
    want = [-38.467405617144344, -38.449394480875988, -38.431374914948272, -38.269125343032648,
            -38.148681370155138, -37.967300351067365, -37.785049894419622, -38.064268816481068,
            -38.06323912710485]
    np.testing.assert_array_equal(qnorm(p), want)


@pytest.mark.parametrize("n, size, replace", [(0, 1, True), (0, 1, False), (-1, 1, True),
                                              (4500000000000001, 3, True), (4500000000000001, 3, False)])
def test_sample_int_invalid_first_argument_like_r(n, size, replace):
    with pytest.raises(ValueError, match="invalid first argument"):
        RRandom(1).sample_int(n, size, replace)


def test_sample_int_empty_population_with_size_zero_like_r():
    assert RRandom(1).sample_int(0, 0, True).tolist() == []
