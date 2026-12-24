"""
psych::fa's extraction methods and rotations against psych itself (make_reference.R, "EFA METHODS AND
ROTATIONS"), and rwf::report_efa on models of other methods.

The references of GPArotation's rotations are psych's with n.rotations = 1, and the tests make the same
calls; varimax, promax and equamax use psych's default of 20 starts, which they ignore.
"""
import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf import _efa
from pwf._r_random import get_rng, set_seed
from pwf.glm_efa import report_efa

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
STATS = ["rms", "crms", "RMSEA", "RMSEA.lower", "RMSEA.upper", "TLI", "CFI", "STATISTIC", "dof", "objective", "BIC",
         "SABIC", "EBIC", "ESABIC", "fit", "fit.off", "null.chisq"]


def _stats(model):
    return [model.rms, model.crms, model.RMSEA["RMSEA"], model.RMSEA["lower"], model.RMSEA["upper"], model.TLI,
            model.CFI, model.STATISTIC, model.dof, model.objective, model.BIC, model.SABIC, model.EBIC, model.ESABIC,
            model.fit, model.fit_off, model.null_chisq]


def _data(data_case="complete"):
    # "rotation" models are fitted on the complete data
    if data_case == "missing":
        return _load_reference("lavaan_fiml_data")
    return _load_reference("lavaan_data")[ITEMS]


def _matrix(block):
    shape = (block["row"].max(), block["column"].max())
    result = np.full(shape, np.nan)
    result[block["row"] - 1, block["column"] - 1] = block["value"].to_numpy(dtype=float)
    return result


try:
    METHODS = _load_reference("psych_fa_methods")
    COLUMNS = _load_reference("psych_fa_methods_columns").set_index("model")["columns"]
    ERRORS = _load_reference("psych_fa_methods_errors").set_index("model")["error"]
    KEYS = list(dict.fromkeys(METHODS["model"]))
except pytest.skip.Exception:  # no references: the tests below skip themselves
    METHODS, COLUMNS, ERRORS, KEYS = None, None, None, []


@pytest.mark.parametrize("key", KEYS)
def test_fa_matches_psych(key):
    data_case, fm, nfactors, rotate = key.split("|")
    # the extraction methods with rwf's oblique.scores = TRUE, the rotations with psych's default FALSE;
    # make_reference.R's n.rotations: 1, but 20 for the rotations that have no random starts
    n_rotations = 20 if data_case == "rotation" and rotate in ("varimax", "promax", "equamax") else 1
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        model = _efa.fa(_data(data_case), nfactors=int(nfactors), fm=fm, rotate=rotate,
                        oblique_scores=data_case != "rotation", n_rotations=n_rotations)
    parts = dict(list(METHODS[METHODS["model"] == key].groupby("part")))
    # psych leaves the columns of "ols" unnamed (empty in the reference); pwf numbers them as rwf's data frames
    expected_columns = COLUMNS[key] if isinstance(COLUMNS[key], str) else ",".join(
        f"X{i + 1}" for i in range(int(nfactors)))
    assert ",".join(model.loadings.columns) == expected_columns
    # psych fits minchi with optim()'s L-BFGS-B at its default tolerance, so the solution holds to about 1e-4;
    # on some machines rounding sends the optimizer down another path, which stops elsewhere within it
    atol, rel = (1e-3, 1e-3) if fm == "minchi" else (1e-6, 1e-6)
    for part, got in [("loadings", model.loadings), ("weights", model.weights), ("Vaccounted", model.Vaccounted),
                      ("Phi", model.Phi)]:
        if part not in parts:
            assert got is None, part
            continue
        np.testing.assert_allclose(np.asarray(got, dtype=float), _matrix(parts[part]), atol=atol, err_msg=part)
    for part, got in [("communality", model.communality), ("communalities", model.communalities),
                      ("uniquenesses", model.uniquenesses), ("complexity", model.complexity),
                      ("values", model.values), ("e.values", model.e_values)]:
        np.testing.assert_allclose(np.atleast_1d(np.asarray(got, dtype=float)), _matrix(parts[part])[:, 0],
                                   atol=atol, err_msg=part)
    expected = _matrix(parts["stats"])[:, 0]
    for name, got, want in zip(STATS, _stats(model), expected):
        if np.isnan(want):
            assert np.isnan(got), name
        else:
            assert got == pytest.approx(want, rel=rel, abs=1e-8), name


def test_unknown_method_is_minres_with_psychs_message():
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        model = _efa.fa(_data(), nfactors=2, fm="foo", n_rotations=1)
    assert "factor method not specified correctly" in stderr.getvalue()
    assert model.fm == "minres"
    assert ",".join(model.loadings.columns) == COLUMNS["complete|foo|2|oblimin"]


@pytest.mark.parametrize("key", ["complete|alpha|1|oblimin", "missing|alpha|1|oblimin", "rotation|minres|2|foo"])
def test_psychs_errors(key):
    data_case, fm, nfactors, rotate = key.split("|")
    # psych's alpha factoring of one factor takes diag() of one number (an identity matrix of that size)
    assert ERRORS[key] == ("non-conformable arguments" if fm == "alpha" else "object 'rot.mat' not found")
    message = "non-conformable" if fm == "alpha" else "object 'rot.mat' not found"
    with pytest.raises(ValueError, match=message), contextlib.redirect_stderr(io.StringIO()):
        _efa.fa(_data(data_case), nfactors=int(nfactors), fm=fm, rotate=rotate)


def test_methods_and_rotations_not_ported():
    with pytest.raises(NotImplementedError, match="minrank"):
        _efa.fa(_data(), nfactors=2, fm="minrank")
    with pytest.raises(NotImplementedError, match="specialT"):
        _efa.fa(_data(), nfactors=2, rotate="specialT")
    # bifactor is ported (_gparotation.py); with 2 factors psych stops ("non-numeric matrix extent")
    with pytest.raises(ValueError, match="at least 3 factors"):
        _efa.fa(_data(), nfactors=2, rotate="bifactor", n_rotations=1)
    # one factor is never rotated, so psych accepts any rotation name there
    assert _efa.fa(_data(), nfactors=1, rotate="bifactor").Phi is None


@pytest.mark.parametrize("fm", ["pa", "ols", "wls"])
def test_report_efa_with_other_methods(reference, fm):
    data = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _efa.fa(data, nfactors=2, fm=fm, rotate="oblimin", oblique_scores=True, n_rotations=1)
        report = report_efa(model, data, scores=True)
    expected = reference(f"report_efa_methods_{fm}_loadings", keep_default_na=False, dtype=str)
    got = report["loadings"].astype(object).where(report["loadings"].notna(), "NA")
    assert list(got.columns) == list(expected.columns)
    assert got.iloc[:, :2].astype(str).values.tolist() == expected.iloc[:, :2].values.tolist()
    numbers = expected.columns[2:-2]
    np.testing.assert_allclose(pd.to_numeric(got[numbers].stack(), errors="coerce").to_numpy(dtype=float),
                               pd.to_numeric(expected[numbers].stack(), errors="coerce").to_numpy(dtype=float),
                               atol=1e-6)
    np.testing.assert_allclose(report["weights"].to_numpy(dtype=float),
                               reference(f"report_efa_methods_{fm}_weights").to_numpy(dtype=float), atol=1e-6)
    np.testing.assert_allclose(report["scores"].to_numpy(dtype=float),
                               reference(f"report_efa_methods_{fm}_scores").to_numpy(dtype=float), atol=1e-6)
    correlations = reference(f"report_efa_methods_{fm}_correlations")
    np.testing.assert_allclose(report["correlations"][ITEMS].to_numpy(dtype=float),
                               correlations[ITEMS].to_numpy(dtype=float), atol=1e-6)
    stats = reference(f"report_efa_methods_{fm}_residual_stats")
    np.testing.assert_allclose(report["residual_stats"]["value"].to_numpy(dtype=float),
                               stats["value"].to_numpy(dtype=float), atol=1e-8)


# ------------------------------------------------------------------------------------------------
# fa() with the rotations of _gparotation.py and the score methods of _factor_scores.py
# (make_reference.R, "EFA FA HOOK 2026-12-24"): psych::fa on the test data, bfi, mtcars and Harman74
# ------------------------------------------------------------------------------------------------
HOOK_NA = {"keep_default_na": False, "na_values": ["NA"]}
try:
    HOOK_CASES = _load_reference("efa_hook_cases", **HOOK_NA).set_index("case")
except pytest.skip.Exception:
    HOOK_CASES = pd.DataFrame()
# R's errors and what pwf raises for them
HOOK_ERRORS = {"non-numeric matrix extent": (ValueError, "at least 3 factors"),
               "must be square": (np.linalg.LinAlgError, "square"),
               "requires numeric/complex matrix/vector arguments": (TypeError, "requires numeric"),
               "non-conformable arguments": (ValueError, "non-conformable")}


@pytest.fixture(scope="module")
def hook_inputs():
    data = {"test": _data(), "fiml": _data("missing")}
    for name in ("bfi", "mtcars", "harman"):
        data[name] = _load_reference(f"efa_hook_data_{name}")
    blocks = {}
    long = _load_reference("efa_hook_long")
    for (case, block), part in long.groupby(["case", "block"], sort=False):
        values = part.sort_values("row")[["V1", "V2", "V3", "V4"]].to_numpy(float)
        blocks.setdefault(case, {})[block] = values
    return data, blocks


def _hook_fit(row, data, blocks):
    k = int(row["k"])
    kwargs = {"rotate": row["rotate"], "n_rotations": int(row["nrot"]), "scores": row["scores"],
              "oblique_scores": bool(row["oblique"]), "missing": bool(row["missing"]),
              "impute": row["impute"], "grice": bool(row["grice"])}
    if row["ds"] == "harman":
        kwargs["n_obs"] = 145
    if row["rotate"] in ("targetT", "TargetT", "targetQ", "TargetQ"):
        target = blocks[f"target_{row['ds']}_{k}"]["target"][:, :k]
        kwargs["target"] = [target] if row["rotate"] == "TargetQ" else target
    return _efa.fa(data[row["ds"]], k, **kwargs)


@pytest.mark.parametrize("case", list(HOOK_CASES.index))
def test_hook_matches_psych(case, hook_inputs):
    data, blocks = hook_inputs
    row = HOOK_CASES.loc[case]
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("always")
        if isinstance(row["error"], str):
            error, match = next(v for k, v in HOOK_ERRORS.items() if k in row["error"])
            with pytest.raises(error, match=match):
                _hook_fit(row, data, blocks)
            return
        model = _hook_fit(row, data, blocks)
    expected = blocks[case]
    k = int(row["k"])
    got = {"loadings": model.loadings, "phi": model.Phi, "rot_mat": model.rot_mat,
           "weights": model.weights, "r_scores": model.r_scores,
           "scores": None if model.scores is None else model.scores.iloc[:10]}
    # the Phi of psych's Promax fallback comes from a Varimax run of more than 100 iterations
    # (stats::varimax, eps = 1e-5), where R itself moves by about 1e-6 and pwf by up to 3.3e-6
    # with another BLAS (c39: 1.2e-6 on a Linux CI runner, 3.3e-6 on Windows; pwf's Promax on
    # R's own unrotated loadings: 6.8e-7); R2, computed from Phi, moves with it (c39 on Windows:
    # 3.4e-7)
    fallback = "Promax was used instead" in str(row["warnings"])
    for name, value in got.items():
        if name not in expected:
            # weights, scores and r_scores are not stored for the rotation cases
            assert value is None or name in ("weights", "scores", "r_scores"), name
            continue
        np.testing.assert_allclose(np.asarray(value, dtype=float), expected[name][:, :k],
                                   atol=1e-5 if fallback and name == "phi" else 1e-8, err_msg=name)
    for name, value in (("R2", model.R2), ("R2_scores", model.R2_scores)):
        if name not in expected:
            continue
        want = expected[name][0, :k]
        value = np.atleast_1d(np.asarray(value, dtype=float))
        # psych sets an R2 above 1 to .999: an R2 of 1 up to the last bit is 1 or .999 by that bit
        at_cap = np.isin(np.round(want, 12), (1, .999)) & np.isin(np.round(value, 12), (1, .999))
        np.testing.assert_allclose(np.where(at_cap, want, value), want,
                                   atol=1e-6 if fallback else 1e-8, err_msg=name)
    assert ",".join(model.loadings.columns) == row["columns"]
    assert model.method == row["method"]
    messages = " | ".join(str(w.message) for w in caught)
    for text in ("Promax was used instead", "ultra-Heywood"):
        assert (text in messages) == (text in str(row["warnings"])), text


def test_hook_call_text_is_psychs(hook_inputs):
    """n.rotations, Target (after the formals, as psych's ...) and Grice in the call text."""
    from pwf.functions_strings import call_to_string
    data, blocks = hook_inputs
    df = data["test"]
    tg = blocks["target_test_3"]["target"][:, :3]
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        models = [_efa.fa(df, 3, rotate="varimin", n_rotations=1),
                  _efa.fa(df, 3, rotate="targetT", target=tg, n_rotations=1),
                  _efa.fa(df, 3, rotate="TargetQ", target=[tg]),
                  _efa.fa(df, 2, scores="Bartlett", grice=True, missing=True, impute="mean"),
                  _efa.fa(df, 3, rotate="bifactor", scores="tenBerge", oblique_scores=True,
                          n_rotations=1)]
    expected = _load_reference("efa_hook_call_text")["call"].tolist()
    assert [call_to_string(m) for m in models] == expected


def test_hook_target_with_rotations_that_take_none_as_psych(hook_inputs):
    """psych::fa(Harman74, 3, Target = tg) (R 4.6.2, psych 2.6.9): equamax, promax, bifactor (one
    start), biquartimin, varimin and cluster stop with "unused argument (Target = ...)"; the other
    rotations ignore it, bifactor too with n.rotations = 20 (faRotations calls it without ...)."""
    data, blocks = hook_inputs
    tg = blocks["target_harman_3"]["target"][:, :3]
    harman = data["harman"]
    for rotate, n_rotations in (("equamax", 1), ("promax", 20), ("bifactor", 1),
                                ("biquartimin", 20), ("varimin", 1), ("cluster", 20)):
        with pytest.raises(TypeError, match="unused argument"):
            _efa.fa(harman, 3, n_obs=145, rotate=rotate, target=tg, n_rotations=n_rotations)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rotate, n_rotations in (("varimax", 1), ("oblimin", 20), ("Promax", 1), ("geominQ", 20),
                                    ("bifactor", 20)):
            set_seed(1)  # the same random starts
            with_target = _efa.fa(harman, 3, n_obs=145, rotate=rotate, target=tg,
                                  n_rotations=n_rotations)
            set_seed(1)
            without = _efa.fa(harman, 3, n_obs=145, rotate=rotate, n_rotations=n_rotations)
            np.testing.assert_array_equal(with_target.loadings, without.loadings)


@pytest.mark.parametrize("ds", ["test", "harman"])
def test_hook_targetq_without_target_falls_back_as_psych(ds, hook_inputs):
    """psych::fa(rotate = "targetQ") without a Target and with the default n.rotations = 20 falls
    back on Promax (faRotations catches the failure); targetT, TargetT and TargetQ stop
    (make_reference.R, "EFA FA HOOK 2026-12-24", efa_hook_no_target.csv)."""
    data, _ = hook_inputs
    kwargs = {"n_obs": 145} if ds == "harman" else {}
    expected = _load_reference("efa_hook_no_target")
    blocks = {b: part.sort_values("row")[["V1", "V2", "V3"]].to_numpy(dtype=float)
              for (case, b), part in expected.groupby(["case", "block"]) if case == f"{ds}_targetQ"}
    with pytest.warns(UserWarning, match="Promax was used instead"):
        model = _efa.fa(data[ds], 3, rotate="targetQ", **kwargs)
    assert model.rot_mat is None
    for name, value in (("loadings", model.loadings), ("phi", model.Phi),
                        ("weights", model.weights), ("R2", np.atleast_2d(model.R2))):
        np.testing.assert_allclose(np.asarray(value, dtype=float), blocks[name], atol=1e-8,
                                   err_msg=name)
    for rotate in ("targetT", "TargetT", "TargetQ"):
        assert expected.query("case == @ds + '_' + @rotate")["V1"].item() == 1
        # R: GPArotation's "Argument 'Target' must be specified.", psych::TargetQ's "argument
        # Target must be specified."
        with pytest.raises(ValueError, match="rgument '?Target'? must be specified"):
            _efa.fa(data[ds], 3, rotate=rotate, **kwargs)


@pytest.mark.parametrize("n_rotations", [1, 20])
@pytest.mark.parametrize("rotate", ["targetT", "TargetT", "TargetQ"])
@pytest.mark.parametrize("shape", [(11, 3), (11, 1), (5, 2)])
def test_target_of_another_shape_fails_as_psych(rotate, n_rotations, shape):
    """psych::fa(mtcars, 2, rotate, Target = <shape>) stops with "non-conformable arrays"
    (L - Target)."""
    target = np.ones(shape)
    with pytest.raises(ValueError, match=r"^non-conformable arrays \(GPArotation's L - Target"):
        _efa.fa(_load_reference("efa_hook_data_mtcars"), 2, rotate=rotate, n_rotations=n_rotations,
                target=[target] if rotate == "TargetQ" else target)


@pytest.mark.parametrize("target", [None, np.tile([1.0, 0, 0], (11, 1))])
def test_targetq_with_one_start_falls_back_on_promax_as_psych(target):
    """psych::fa(mtcars, 2, rotate = "targetQ", n.rotations = 1), without a Target or with an 11 x 3
    one: fac's try(targetQ) fails, psych warns and uses Promax; rot.mat is t(solve(Th)) of
    Varimax."""
    with pytest.warns(UserWarning, match="Promax was used instead"):
        model = _efa.fa(_load_reference("efa_hook_data_mtcars"), 2, rotate="targetQ", n_rotations=1,
                        target=target)
    loadings = model.loadings.to_numpy(dtype=float)
    np.testing.assert_allclose(loadings[[0, 5, 10]],
                               [[-0.569499330733034, 0.537138609186971],
                                [0.362758248405242, -0.699922773812411],
                                [0.878949945663032, 0.279911335319363]], atol=1e-12)
    np.testing.assert_allclose(np.asarray(model.Phi, dtype=float)[0, 1], -0.392245250276621,
                               atol=1e-12)
    np.testing.assert_allclose(model.rot_mat, [[0.732154742994767, -0.681138335663371],
                                               [0.681138335663371, 0.732154742994767]], atol=1e-12)


def test_unknown_score_method_fails_as_psych():
    """psych::fa(mtcars, 2, scores = "foo"): factor.scores stops with "object 'w' not found"."""
    data = _load_reference("efa_hook_data_mtcars")
    for model_input in (data, data.corr()):
        with pytest.raises(ValueError, match="^object 'w' not found"):
            _efa.fa(model_input, 2, scores="foo")


ENGINE_ROTATIONS = ("varimax", "Varimax", "quartimax", "bentlerT", "geominT", "equamax", "promax",
                    "Promax", "oblimin", "quartimin", "simplimax", "geominQ", "bentlerQ")


@pytest.mark.parametrize("rotate", ENGINE_ROTATIONS)
@pytest.mark.parametrize("ds", ["test", "harman"])
def test_hook_engine_rotations_rot_mat_as_psych(ds, rotate, hook_inputs):
    """psych::fa's rot.mat (before its sign flip and ordering) for the rotations of _efa.py's own
    engine (make_reference.R, "EFA FA HOOK 2026-12-24", efa_hook_rot_mat.csv)."""
    data, _ = hook_inputs
    kwargs = {"n_obs": 145} if ds == "harman" else {}
    expected = _load_reference("efa_hook_rot_mat").query("case == @ds + '_' + @rotate")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _efa.fa(data[ds], 3, rotate=rotate, n_rotations=1, **kwargs)
    np.testing.assert_allclose(model.rot_mat,
                               expected.sort_values("row")[["V1", "V2", "V3"]].to_numpy(float),
                               atol=1e-8)


@pytest.mark.parametrize("rotate", ["bifactor", "biquartimin"])
def test_hook_random_start_rotations_draw_psychs_starts(rotate):
    """psych's default n.rotations = 20 keeps the best of 20 random starts for these, as pwf does
    since it draws them (no warning): 20 starts of 3 x 3 normal numbers (R: set.seed(1);
    psych::fa(x, 3, rotate = rotate); rnorm(1) is -1.23132342155804, test_efa_random_starts.py)."""
    set_seed(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _efa.fa(_data(), 3, rotate=rotate)
    assert not [w for w in caught if "random starts" in str(w.message)]
    assert get_rng().rnorm(1)[0] == pytest.approx(-1.23132342155804, abs=1e-14)


def test_hook_no_rotation_has_no_rot_mat():
    assert _efa.fa(_data(), 3, rotate="none").rot_mat is None
    assert _efa.fa(_data(), 1, rotate="cluster").rot_mat is None
