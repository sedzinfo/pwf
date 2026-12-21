"""psych::alpha's bootstrap (n.iter) drawn from R's generator: pwf.set_seed(s) then report_alpha
equals set.seed(s) then rwf::report_alpha with options(mc.cores = 1) (references: make_reference.R,
section RNG ALPHA BOOTSTRAP), generator state afterwards included."""
import contextlib
import io
import pathlib
import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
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


# ---------------------------------------------------------------------------------------------------------
# rwf::report_alpha edge cases: every output, the errors and the warnings, against rwf under set.seed
# (make_reference.R, section RNG ALPHA EDGE CASES; options(mc.cores = 1)). 2 and 3 items, NA, keys that reverse
# items, items without variance, n = 1..3, resamples with a constant item or fewer distinct rows than items.
# ---------------------------------------------------------------------------------------------------------
REFERENCE_DIR = pathlib.Path(__file__).parent / "reference"


def _long(name):
    return pd.read_csv(REFERENCE_DIR / f"rng_alphaedge_{name}.csv", dtype=str, keep_default_na=False)


def _numbers(values):
    """R's text of a column as numbers (NA, NaN, Inf), or None when it is text."""
    words = {"NA": np.nan, "NaN": np.nan, "Inf": np.inf, "-Inf": -np.inf}
    try:
        return [words[v] if v in words else float(v) for v in values]
    except ValueError:
        return None


def _frame(long, case):
    """A table of the long reference (case, row, column, value) back in its columns."""
    part = long[long["case"] == case]
    if part.empty:
        return pd.DataFrame()
    out = {}
    for column in dict.fromkeys(part["column"]):
        cells = part[part["column"] == column].sort_values("row", key=lambda r: r.astype(int))["value"].tolist()
        numbers = _numbers(cells)
        out[column] = numbers if numbers is not None else [np.nan if c == "NA" else c for c in cells]
    return pd.DataFrame(out)


def _arguments(row):
    """The case's arguments as written by make_reference.R: name=v1,v2;name=v1,v2 (questions v1|v2)."""
    def named(text, sep, convert):
        return {part.split("=")[0]: [convert(v) for v in part.split("=", 1)[1].split(sep)]
                for part in text.split(";")} if text else None
    number = lambda v: float(v) if "." in v else int(v)  # noqa: E731
    return dict(key=named(row["key"], ",", str), reverse=named(row["reverse"], ",", number),
                questions=named(row["questions"], "|", str),
                mini=None if row["mini"] == "NA" else float(row["mini"]),
                maxi=None if row["maxi"] == "NA" else float(row["maxi"]),
                cumulative=row["cumulative"] == "TRUE", n_iter=int(row["n_iter"]))


_EDGE_ARGS = _long("args").set_index("case")
_EDGE_DATA = _long("data")
_EDGE_TABLES = {part: _long(part) for part in
                ["result_total", "result_boot", "result_item_statistics", "result_dropped"]}
_EDGE_STATUS = _long("status").set_index("case")["error"]
_EDGE_WARNINGS = _long("warnings")
_EDGE_NEXT = _long("nextu")


@pytest.mark.parametrize("case", list(_EDGE_ARGS.index))
def test_report_alpha_edge_cases_match_rwf(case):
    row = _EDGE_ARGS.loc[case]
    data = _frame(_EDGE_DATA, case)
    pwf.set_seed(int(row["seed"]))
    result, error = None, None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
            warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = glm_reliability.report_alpha(data, **_arguments(row))
        except ValueError as e:
            error = str(e)
    expected_error = _EDGE_STATUS[case]
    assert error == (None if expected_error == "NA" else expected_error)
    expected_warnings = _EDGE_WARNINGS[_EDGE_WARNINGS["case"] == case].sort_values(
        "order", key=lambda o: o.astype(int))["text"].tolist()
    assert [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)] == expected_warnings
    if error is None:
        for part, long in _EDGE_TABLES.items():
            expected = _frame(long, case)
            got = result[part].reset_index(drop=True)
            assert list(got.columns) == list(expected.columns), part
            assert len(got) == len(expected), part
            for column in expected.columns:
                if isinstance(expected[column].iloc[0], str) or got[column].dtype == object:
                    assert got[column].astype(str).tolist() == expected[column].astype(str).tolist(), (part, column)
                else:
                    np.testing.assert_allclose(got[column].to_numpy(float), expected[column].to_numpy(float),
                                               rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=f"{part}.{column}")
    expected_next = _numbers(_EDGE_NEXT[_EDGE_NEXT["case"] == case]["u"].tolist())
    np.testing.assert_allclose(pwf.get_rng().runif(3), expected_next, rtol=1e-12)


def test_report_alpha_two_item_scale_has_all_outputs():
    """A 2-item scale: psych's hand-written alpha-if-dropped rows (var_r 0, alpha se NA), no division by zero."""
    result = glm_reliability.report_alpha(_frame(_EDGE_DATA, "two_items"))
    assert result["result_total"]["items"].tolist() == [2]
    dropped = result["result_dropped"]
    assert dropped["var_r"].tolist() == [0.0, 0.0]
    assert dropped["alpha se"].isna().all()


def test_report_alpha_bootstrap_table_has_unidim_and_goodfit():
    """psych's bootstrap table: ... ase (Feldt's Q), unidim, goodfit, var_r, median_r, as rwf prints it."""
    pwf.set_seed(5)
    result = glm_reliability.report_alpha(_frame(_EDGE_DATA, "three_items"), n_iter=3)
    assert list(result["result_boot"].columns)[3:] == [
        "raw_alpha", "std_alpha", "g6(smc)", "average_r", "s/n", "ase", "unidim", "goodfit", "var_r", "median_r"]


def test_glm_reliability_demo_seeds_pwf_not_numpy():
    """The module's __main__ demo (and its docstring examples) draw R's numbers: pwf.set_seed, not numpy's seed."""
    source = (pathlib.Path(glm_reliability.__file__)).read_text()
    assert "np.random.seed" not in source
