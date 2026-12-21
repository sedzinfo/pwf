"""psych::alpha's bootstrap (n.iter) drawn from R's generator: pwf.set_seed(s) then report_alpha
equals set.seed(s) then rwf::report_alpha with options(mc.cores = 1) (references: make_reference.R,
section RNG ALPHA BOOTSTRAP), generator state afterwards included."""
import contextlib
import io
import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import pwf  # noqa: E402
from conftest import assert_matches_reference  # noqa: E402
from pwf import glm_reliability  # noqa: E402

KEY = {"f1": ["X1", "X2", "X3"], "f2": ["X4", "X5", "X6"]}
CASES = {
    "seed12345": (12345, dict(n_iter=5)),
    "seed7": (7, dict(n_iter=4)),
    "reverse_cumulative": (12345, dict(n_iter=3, cumulative=True, mini=1, maxi=9,
                                       reverse={"f1": [1, -1, 1], "f2": [1, 1, 1]})),
}


def _run(df, seed, kwargs):
    pwf.set_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return glm_reliability.report_alpha(df, key=KEY, **kwargs)


@pytest.mark.parametrize("case", list(CASES))
def test_report_alpha_bootstrap_matches_rwf(reference, case):
    seed, kwargs = CASES[case]
    result = _run(reference("rng_alphaboot_data"), seed, kwargs)
    expected = reference(f"rng_alphaboot_{case}_boot")
    boot = result["result_boot"]
    assert len(boot) == len(expected)
    # the bootstrap CI, which follows from all the resampled rows
    total = reference(f"rng_alphaboot_{case}_total")
    for col in ["boot_ci_2_5%", "boot_ci_50%", "boot_ci_97_5%"]:
        np.testing.assert_allclose(result["result_total"][col].to_numpy(float), total[col].to_numpy(), rtol=1e-10)
    # the 5 (3, 4) rows of every scale: raw_alpha, std_alpha, g6, average_r, s/n, ase (Q), var_r, median_r
    for col in ["raw_alpha", "std_alpha", "average_r", "s/n", "ase", "var_r", "median_r"]:
        np.testing.assert_allclose(boot[col].to_numpy(float), expected[col].to_numpy(), rtol=1e-9, atol=1e-12,
                                   err_msg=col)
    # the generator state afterwards: the next draws are R's
    np.testing.assert_allclose(pwf.get_rng().runif(3), reference(f"rng_alphaboot_{case}_next")["u"], rtol=1e-12)


def test_report_alpha_bootstrap_is_reproducible_and_seed_dependent(reference):
    df = reference("rng_alphaboot_data")
    a = _run(df, 1, dict(n_iter=3))["result_boot"]
    b = _run(df, 1, dict(n_iter=3))["result_boot"]
    c = _run(df, 2, dict(n_iter=3))["result_boot"]
    assert a.equals(b)
    assert not a.equals(c)


NA_CASES = {
    # case: (seed, n_iter, key)
    "with_na": (99, 4, KEY),
    "overlap": (3, 6, {"f1": ["X1", "X2", "X3"], "f2": ["X2", "X3", "X4"]}),
    "tiny5": (1, 3, {"f1": ["X1", "X2", "X3"]}),
    # 3 rows: a resample can be singular (psych's Pinv) or constant (NaN correlations)
    "tiny3": (2, 2, {"f1": ["X1", "X2", "X3"]}),
}


@pytest.mark.parametrize("case", list(NA_CASES))
def test_report_alpha_bootstrap_na_and_tiny_matches_rwf(reference, case):
    seed, n_iter, key = NA_CASES[case]
    df = reference(f"rng_alphaboot_na_{case}_data")
    pwf.set_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = glm_reliability.report_alpha(df, key=key, n_iter=n_iter)
    expected = reference(f"rng_alphaboot_na_{case}_boot")
    boot = result["result_boot"]
    assert len(boot) == len(expected)
    # bootstrap correlations are cov2cor(cov(xi, use = "pairwise")), not pairwise cor: they differ with NA
    for col in ["raw_alpha", "std_alpha", "g6(smc)", "average_r", "s/n", "ase", "var_r", "median_r"]:
        np.testing.assert_allclose(boot[col].to_numpy(float), expected[col].to_numpy(float), rtol=1e-9,
                                   atol=1e-12, equal_nan=True, err_msg=col)
    total = reference(f"rng_alphaboot_na_{case}_total")
    for col in ["boot_ci_2_5%", "boot_ci_50%", "boot_ci_97_5%"]:
        np.testing.assert_allclose(result["result_total"][col].to_numpy(float), total[col].to_numpy(float),
                                   rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(pwf.get_rng().runif(3), reference(f"rng_alphaboot_na_{case}_next")["u"], rtol=1e-12)
