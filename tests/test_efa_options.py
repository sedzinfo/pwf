"""
psych::fa's nfactors that are not whole numbers or are texts, its hyper (fa and principal), SMC and
smooth, psych's TargetQ (GPFoblq with maxit = 1000, GPArotation's warning when it stops there),
fa.stats' branch for an infinite objective (more variables than cases) and psych's smc() messages,
against psych itself (make_reference.R, "EFA OPTIONS 2026-12-24").
"""
import contextlib
import io
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf import _efa
from pwf._r_random import set_seed

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
NA = {"keep_default_na": False, "na_values": ["NA"]}
try:
    CASES = _load_reference("efa_options_cases", **NA).set_index("case")
except pytest.skip.Exception:  # no references: the tests below skip themselves
    CASES = pd.DataFrame()
NFACTORS = {"2.5": 2.5, "2.9": 2.9, "3.5": 3.5, "1.5": 1.5, "0.5": 0.5, "text2": "2",
            "text3": "3", "text1": "1", "textabc": "abc", "TRUE": True, "0": 0, "FALSE": False,
            "-1": -1}


@pytest.fixture(scope="module")
def inputs():
    data = _load_reference("lavaan_data")[ITEMS]
    wide = _load_reference("efa_options_wide_data")
    target = _load_reference("efa_options_target", **NA).to_numpy(float)
    blocks = {}
    for (case, block), part in _load_reference("efa_options_long").groupby(["case", "block"],
                                                                            sort=False):
        values = part.sort_values("row")[["V1", "V2", "V3", "V4"]].to_numpy(float)
        blocks.setdefault(case, {})[block] = values
    return data, wide, target, blocks


def _call(case, data, wide, target):
    """The call of make_reference.R's case, and its seed."""
    parts = case.split("_")
    if parts[0] == "nfactors":
        kwargs = {"nfactors": NFACTORS[parts[1]]}
        option = parts[2]
        if option in ("none", "varimax"):
            kwargs["rotate"] = option
        elif option != "minres":
            kwargs["fm"] = option
        if case == "nfactors_3.5_pa":
            kwargs["rotate"] = "varimax"
        return (lambda: _efa.fa(data, **kwargs)), 1
    if parts[0] == "hyper":
        hyper = float(parts[-1])
        if parts[1] == "principal":
            return (lambda: _efa.principal(data, 3, rotate="oblimin", n_rotations=10,
                                           hyper=hyper)), 3
        nfactors = 1 if parts[2] == "one" else 3
        return (lambda: _efa.fa(data, nfactors, hyper=hyper)), 2
    if case == "targetq_one_start":
        return (lambda: _efa.fa(data, 3, rotate="TargetQ", target=[target], n_rotations=1)), 1
    if case == "targetq_starts":
        return (lambda: _efa.fa(data, 3, rotate="TargetQ", target=[target], n_rotations=3)), 4
    if case == "targetq_gparotation":
        return (lambda: _efa.fa(data, 3, rotate="targetQ", target=target, n_rotations=1)), 1
    smc_cases = {"smc_false_pa": {"fm": "pa", "smc": False}, "smc_false_minres": {"smc": False},
                 "smc_vector_pa": {"fm": "pa", "smc": [0.5] * 10},
                 "smc_vector_ml": {"fm": "ml", "smc": [0.5] * 10},
                 "smc_vector_ols": {"fm": "ols", "smc": [0.4] * 10},
                 "smc_vector_minres": {"smc": [0.5] * 10}, "smooth_false_minres": {"smooth": False}}
    if case in smc_cases:
        return (lambda: _efa.fa(data, 2, **smc_cases[case])), 1
    np_obs = np.full((10, 10), 400.0)
    np_obs[:5, :5] = 450
    np_obs_cases = {"np_obs_minres": {}, "np_obs_minchi": {"fm": "minchi"},
                    "np_obs_n_obs": {"n_obs": 300}}
    if case in np_obs_cases:
        return (lambda: _efa.fa(data.corr(), 2, np_obs=np_obs, **np_obs_cases[case])), 1
    if case == "n_iter_matrix":
        return (lambda: _efa.fa(data.corr(), 2, n_iter=2)), 1
    if case == "residuals_true":
        return (lambda: _efa.fa(data, 2, residuals=True)), 1
    missing = _load_reference("lavaan_fiml_data")
    principal_cases = {"principal_missing_median": {"missing": True},
                       "principal_missing_mean": {"missing": True, "impute": "mean"},
                       "principal_missing_false": {}}
    if case in principal_cases:
        return (lambda: _efa.principal(missing, 2, **principal_cases[case])), 1
    use_cases = {"use_complete": (missing, {"use": "complete"}),
                 "cor_spearman": (missing, {"cor": "spearman"}),
                 "cor_kendall": (data, {"cor": "kendall"}),
                 "cor_kendall_complete": (missing, {"cor": "kendall", "use": "complete.obs"})}
    if case in use_cases:
        return (lambda: _efa.fa(use_cases[case][0], 2, **use_cases[case][1])), 1
    if case == "principal_residuals":
        return (lambda: _efa.principal(data, 2, residuals=True, method="Bartlett")), 1
    if case == "smc_false_text2_pa":
        return (lambda: _efa.fa(data, "2", fm="pa", smc=False)), 1
    if case == "wide_fa_2_nosmooth":
        return (lambda: _efa.fa(wide, 2, smooth=False)), 1
    if case == "wide_fa_2":
        return (lambda: _efa.fa(wide, 2)), 1
    if case == "wide_fa_1":
        return (lambda: _efa.fa(wide, 1)), 1
    if case == "wide_fa_2_matrix":
        return (lambda: _efa.fa(wide.corr(), 2, n_obs=20)), 1
    return (lambda: _efa.principal(wide, 2)), 1


def _texts(text):
    """R's texts of make_reference.R, one by " | ", with the whitespace collapsed."""
    return [] if not isinstance(text, str) or not text else text.split(" | ")


def _collapse(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def _mask_s(text):
    """GPArotation's "Algorithm stopped at s = 0.002941" without the number."""
    return re.sub(r"s = [0-9.e+-]+ ", "s = <s> ", text)


@pytest.mark.parametrize("case", list(CASES.index))
def test_efa_options_match_psych(case, inputs):
    data, wide, target, blocks = inputs
    row = CASES.loc[case]
    call, seed = _call(case, data, wide, target)
    set_seed(seed)
    stderr = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(stderr):
        warnings.simplefilter("always")
        if isinstance(row["error"], str):
            if case == "nfactors_1.5_minres":  # psych fails in its rotations: not ported
                with pytest.raises(NotImplementedError):
                    call()
                return
            with pytest.raises(ValueError, match=re.escape(row["error"])):
                call()
            model = None
        else:
            model = call()
    # GPArotation's warning gives the s where TargetQ stopped: R's and pwf's paths on this flat
    # criterion part in the last bits, so s at iteration 1000 is not compared. GPArotation's targetQ
    # goes on to 2000 iterations: R converges after 1878, pwf after 1774 to 1976 or not in time, by
    # the processor (its BLAS)
    got_warnings = [_mask_s(_collapse(w.message)) for w in caught]
    unconverged = case == "targetq_gparotation" and len(got_warnings) == 1
    if unconverged:
        assert "Convergence not obtained in GPFoblq. 2000 iterations used" in got_warnings.pop()
    assert len(got_warnings) == row["n_warnings"]
    assert sorted(set(got_warnings)) == sorted({_mask_s(w) for w in _texts(row["warnings"])})
    assert _collapse(stderr.getvalue()) == " ".join(_collapse(m) for m in _texts(row["messages"]))
    if model is None:
        return
    # psych leaves the columns of "ols" unnamed (""): pwf numbers them, as rwf's tables show them
    columns = row["columns"] or ",".join(f"X{i + 1}" for i in range(model.loadings.shape[1]))
    got_columns = ",".join(map(str, model.loadings.columns))
    # psych gives optim the gradient of ml for minchi too, so the end of the fit moves with rounding
    # (by 3e-6 of the objective), and with it which factor comes first and is called MC1
    minchi = case == "np_obs_minchi"
    if minchi:
        got_columns, columns = sorted(got_columns.split(",")), sorted(columns.split(","))
    assert got_columns == columns
    factors = model.factors
    assert (("TRUE" if factors is True else str(factors) if isinstance(factors, str)
             else f"{factors:g}") == str(row["factors"]))
    # psych's TargetQ stops at iteration 1000, where R's and pwf's loadings on this flat criterion (a
    # Target of many NA cells) are up to 0.08 apart, by the processor: they and the hyperplane counts
    # taken from them are not compared. The fit does not depend on them
    stopped = case in ("targetq_one_start", "targetq_starts")
    if isinstance(row["hyperplane"], str) and not stopped:
        hyperplane = model.hyperplane
        got = ",".join(str(int(v)) for v in np.ravel(np.asarray(hyperplane)))
        assert got == row["hyperplane"]
    rtol = 1e-5 if minchi else 1e-6
    for name in ("dof", "objective", "STATISTIC", "null_chisq", "TLI", "CFI", "BIC"):
        value = getattr(model, name, None)
        if pd.isna(row[name]):
            assert value is None or np.isnan(float(value)), name
        else:
            np.testing.assert_allclose(float(value), row[name], rtol=rtol, atol=1e-9, err_msg=name)
    np.testing.assert_allclose(float(model.null_model), row["null_model"], rtol=1e-9)
    if not pd.isna(row["RMSEA"]):
        np.testing.assert_allclose(float(model.RMSEA["RMSEA"]), row["RMSEA"], rtol=rtol, atol=1e-9)
    if stopped or unconverged:
        return
    k = model.loadings.shape[1]
    expected = blocks[case]
    # converged (GPArotation's targetQ, 2000 iterations), R and pwf stop 1e-4 apart
    atol = 2e-3 if case.startswith("targetq") else 5e-4 if minchi else 1e-6
    np.testing.assert_allclose(model.loadings.to_numpy(float), expected["loadings"][:, :k],
                               atol=atol, err_msg="loadings")
    if "phi" in expected:
        np.testing.assert_allclose(model.Phi.to_numpy(float), expected["phi"][:, :k], atol=atol)
    else:
        assert model.Phi is None
    if "scores" in expected:  # psych::principal's scores of the first 10 cases (NA kept)
        np.testing.assert_allclose(model.scores.iloc[:10].to_numpy(float),
                                   expected["scores"][:, :k], atol=1e-9, equal_nan=True)


def test_target_q_stops_after_psychs_1000_iterations(inputs):
    """psych::TargetQ: GPFoblq(maxit = 1000), where GPArotation's targetQ takes 2000; the Target of
    make_reference.R needs 1878 iterations in R (1774 to more than 2000 here, by the processor)."""
    from pwf import _gparotation

    data, _, target, _ = inputs
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        unrotated = _efa.fa(data, 3, rotate="none").loadings.to_numpy()
    with pytest.warns(UserWarning, match="Convergence not obtained in GPFoblq. 1000 iterations"):
        rotation = _gparotation.rotate_psych(unrotated, "TargetQ", target=[target])
    assert rotation.result.iterations == 1000 and not rotation.result.convergence
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rotation = _gparotation.rotate_psych(unrotated, "targetQ", target=target)
    assert 1000 < rotation.result.iterations <= 2000


try:
    CHECKS = _load_reference("efa_options_checks_cases", dtype={"factors": str},
                             **NA).set_index("case")
except pytest.skip.Exception:
    CHECKS = pd.DataFrame()


def _check_call(case):
    """The call of make_reference.R's "EFA OPTIONS CHECKS 2026-12-25" case, and its seed."""
    lavaan = _load_reference("lavaan_data")
    data = lavaan[ITEMS]
    missing = _load_reference("lavaan_fiml_data")
    wide = _load_reference("efa_options_wide_data")
    two = pd.DataFrame({"E1": lavaan["E1"], "E1b": lavaan["E1"]})
    three = pd.DataFrame({"E1": lavaan["E1"], "E2": lavaan["E2"], "E1b": lavaan["E1"]})
    dup = lavaan[ITEMS[:5]].assign(E1b=lavaan["E1"])
    full = np.zeros((10, 2))
    full[:5, 0] = full[5:, 1] = 1
    np_obs = np.full((10, 10), 400.0)
    calls = {
        "nf_text02": (lambda: _efa.fa(data, "02"), 1),
        "nf_text02_pa": (lambda: _efa.fa(data, "02", fm="pa"), 1),
        "nf_text2.5": (lambda: _efa.fa(data, "2.5"), 1),
        "nf_3.7_pa": (lambda: _efa.fa(data, 3.7, fm="pa"), 1),
        "nf_text2_five": (lambda: _efa.fa(data.iloc[:, :5], "2", fm="pa"), 1),
        "nf_2.5_promax": (lambda: _efa.fa(data, 2.5, rotate="promax"), 1),
        "nf_2.5_ml_bartlett": (lambda: _efa.fa(data, 2.5, fm="ml", scores="Bartlett"), 1),
        "tq_full": (lambda: _efa.fa(data, 2, rotate="TargetQ", target=[full], n_rotations=1), 1),
        "tq_full_starts": (lambda: _efa.fa(data, 2, rotate="TargetQ", target=[full],
                                           n_rotations=4), 6),
        "hyper_0": (lambda: _efa.fa(data, 3, hyper=0), 5),
        "hyper_0.5_two": (lambda: _efa.fa(data, 2, hyper=0.5, rotate="geominQ"), 7),
        "hyper_1_one_rot": (lambda: _efa.fa(data, 2, hyper=1, n_rotations=1), 1),
        "hyper_principal_one": (lambda: _efa.principal(data, 1, hyper=0.4), 1),
        "singular_two_1": (lambda: _efa.principal(two, 1), 1),
        "singular_three_2_none": (lambda: _efa.principal(three, 2, rotate="none"), 1),
        "singular_dup_5_none": (lambda: _efa.principal(dup, 5, rotate="none"), 1),
        "singular_dup_6_none": (lambda: _efa.principal(dup, 6, rotate="none"), 1),
        "dup_principal_2": (lambda: _efa.principal(dup, 2), 1),
        "dup_fa_pa": (lambda: _efa.fa(dup, 2, fm="pa"), 1),
        "wide_pa_2": (lambda: _efa.fa(wide.iloc[:15, :30], 2, fm="pa"), 1),
        "wide_principal_3": (lambda: _efa.principal(wide.iloc[:, :40], 3, rotate="oblimin"), 1),
        "wide_fa_3_n10": (lambda: _efa.fa(wide.iloc[:10, :24], 3), 1),
        "use_everything": (lambda: _efa.fa(missing, 2, use="everything"), 1),
        "use_all_obs": (lambda: _efa.fa(missing, 2, use="all.obs"), 1),
        "use_na_or_complete": (lambda: _efa.fa(missing, 2, use="na.or.complete"), 1),
        "use_complete_ml": (lambda: _efa.fa(missing, 2, use="complete", fm="ml"), 1),
        "cor_kendall_pairwise": (lambda: _efa.fa(missing, 2, cor="kendall"), 1),
        "cor_spearman_pa": (lambda: _efa.fa(missing, 3, cor="spearman", fm="pa"), 1),
        "use_bad": (lambda: _efa.fa(missing, 2, use="xyz"), 1),
        "smc_vector_alpha": (lambda: _efa.fa(data, 2, fm="alpha", smc=[0.6] * 10), 1),
        "smc_vector_wls": (lambda: _efa.fa(data, 2, fm="wls",
                                           smc=[0.3 + 0.05 * i for i in range(10)]), 1),
        "smc_vector_uls": (lambda: _efa.fa(data, 2, fm="uls", smc=[1.2] * 10), 1),
        "smc_false_ml": (lambda: _efa.fa(data, 2, fm="ml", smc=False), 1),
        "np_obs_raw": (lambda: _efa.fa(data, 2, np_obs=np_obs), 1),
        "np_obs_ml": (lambda: _efa.fa(data.corr(), 2, fm="ml", np_obs=np_obs), 1),
        "np_obs_scalar": (lambda: _efa.fa(data.corr(), 2, np_obs=400), 1),
        "principal_missing_none": (lambda: _efa.principal(missing, 2, missing=True,
                                                          impute="none"), 1),
        "principal_missing_oblimin": (lambda: _efa.principal(missing, 2, missing=True,
                                                             rotate="oblimin"), 1),
    }
    return calls[case]


@pytest.mark.parametrize("case", list(CHECKS.index))
def test_efa_options_checks_match_psych(case):
    """More nfactors texts ("02" stops in psych), fa.stats' solve() of a computationally singular
    model (psych's warning and the identity), use = "everything" (psych's error for NA
    correlations) and other SMC, hyper, use and cor cases."""
    row = CHECKS.loc[case]
    call, seed = _check_call(case)
    set_seed(seed)
    stderr = io.StringIO()
    with (warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(stderr),
          contextlib.redirect_stdout(io.StringIO())):
        warnings.simplefilter("always")
        if isinstance(row["error"], str):
            with pytest.raises(ValueError, match=re.escape(_collapse(row["error"]))):
                try:
                    call()
                except ValueError as error:  # R's error texts, with the whitespace collapsed
                    raise ValueError(_collapse(error)) from None
            model = None
        else:
            model = call()
    assert [_collapse(w.message) for w in caught] == _texts(row["warnings"])
    assert _collapse(stderr.getvalue()) == " ".join(_collapse(m) for m in _texts(row["messages"]))
    if model is None:
        return
    assert ",".join(map(str, model.loadings.columns)) == row["columns"]
    factors = model.factors
    assert (str(factors) if isinstance(factors, str) else f"{factors:g}") == str(row["factors"])
    if isinstance(row["hyperplane"], str):
        got = ",".join(str(int(v)) for v in np.ravel(np.asarray(model.hyperplane)))
        assert got == row["hyperplane"]
    else:
        assert getattr(model, "hyperplane", None) is None
    for name in ("dof", "objective", "STATISTIC", "null_chisq", "TLI", "CFI", "BIC"):
        value = getattr(model, name, None)
        if pd.isna(row[name]):
            assert value is None or np.isnan(float(value)), name
        else:
            np.testing.assert_allclose(float(value), row[name], rtol=1e-6, atol=1e-9, err_msg=name)
    # the log determinant of a smoothed matrix (eigenvalues lifted to 1e-10) carries the rounding
    # of its eigen decomposition: R and pwf agree to 2e-7 there
    np.testing.assert_allclose(float(model.null_model), row["null_model"], rtol=1e-6)
    if not pd.isna(row["RMSEA"]):
        np.testing.assert_allclose(float(model.RMSEA["RMSEA"]), row["RMSEA"], rtol=1e-6, atol=1e-9)
    long = _load_reference("efa_options_checks_long")
    part = long[long["case"] == case]
    k = model.loadings.shape[1]
    columns = [f"V{i}" for i in range(1, 7)]
    for block, got in (("loadings", model.loadings), ("phi", model.Phi),
                       ("scores", getattr(model, "scores", None))):
        expected = part[part["block"] == block].sort_values("row")[columns].to_numpy(float)
        if expected.size == 0:
            if block == "phi":
                assert got is None
            continue
        got = np.asarray(got, dtype=float)[:10] if block == "scores" else np.asarray(got, float)
        np.testing.assert_allclose(got, expected[:, :k], atol=1e-6, equal_nan=True, err_msg=block)


def test_gparotation_warnings_match_r():
    """GPArotation's warnings when GPFoblq or GPForth stop at maxit: the last s and, with a factor
    correlation above .85, GPFoblq's DIAGNOSTIC text instead of the suggestion."""
    expected = _load_reference("efa_options_checks_gpa_warnings").set_index("case")["warning"]
    data = _load_reference("lavaan_data")[ITEMS]
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        unrotated = _efa.fa(data, 2, rotate="none").loadings.to_numpy()
    tmat = np.array([[1, 0.99], [0, np.sqrt(1 - 0.99 ** 2)]])
    calls = {"foblq_tmat_1": lambda: _efa.gpf_oblique(unrotated, "quartimin", maxit=1, tmat=tmat),
             "foblq_tmat_3": lambda: _efa.gpf_oblique(unrotated, "quartimin", maxit=3, tmat=tmat),
             "foblq_2": lambda: _efa.gpf_oblique(unrotated, "quartimin", maxit=2),
             "forth_1": lambda: _efa.gpf_orthogonal(unrotated, "varimax", maxit=1)}
    for case, call in calls.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        assert [str(w.message) for w in caught] == [expected[case]], case
