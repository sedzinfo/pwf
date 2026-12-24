"""
psych's random starts (faRotations: psych::fa's default n.rotations = 20, psych::principal's
n.rotations > 1) after set.seed(), psych::principal's rotations with one start, its Target and its
nfactors that are not whole numbers, against psych itself (make_reference.R, "EFA RANDOM STARTS
2026-12-24"). After pwf.set_seed(s), pwf draws psych's starts from R's random numbers, keeps the
same best start and leaves R's random state where psych leaves it (the next rnorm(1)).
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

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
NA = {"keep_default_na": False, "na_values": ["NA"]}
try:
    CASES = _load_reference("efa_random_starts_cases", **NA).set_index("case")
except pytest.skip.Exception:  # no references: the tests below skip themselves
    CASES = pd.DataFrame()
# R's errors and what pwf raises for them
ERRORS = {"object 'rot.mat' not found": (ValueError, "rot.mat"),
          "argument Target must be specified": (ValueError, "argument Target must be specified"),
          "unused argument": (TypeError, "unused argument"),
          "Argument 'Target' must be specified": (ValueError,
                                                  "Argument 'Target' must be specified"),
          "non-numeric matrix extent": (ValueError, "at least 3 factors"),
          "must be an array of at least two dimensions": (ValueError, "at least two dimensions")}
WARNING = "The requested transformaton failed, Promax was used instead as an oblique transformation"


@pytest.fixture(scope="module")
def inputs():
    data = {"test": _load_reference("lavaan_data")[ITEMS],
            "bfi": _load_reference("efa_hook_data_bfi"),
            "harman": _load_reference("efa_hook_data_harman")}
    data["harman"].index = data["harman"].columns
    blocks = {}
    long = _load_reference("efa_random_starts_long")
    for (case, block), part in long.groupby(["case", "block"], sort=False):
        values = part.sort_values("row")[["V1", "V2", "V3"]].to_numpy(float)
        blocks.setdefault(case, {})[block] = values
    return data, blocks


def _target(data, ds, k):
    """make_reference.R's rs_target: 1 where the varimax loading of the unrotated solution is
    largest."""
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        unrotated = _efa.fa(data[ds], k, rotate="none", n_obs=145 if ds == "harman" else None)
    main = np.argmax(np.abs(_efa.r_varimax(unrotated.loadings.to_numpy())[0]), axis=1)
    return (main[:, None] == np.arange(k)[None, :]).astype(float)


def _call(case, data):
    kind, ds, k, rotate, option = case.split("|")
    if kind == "principal1":
        nfactors = {"2.5": 2.5, "2.9": 2.9, "0.5": 0.5, "1.5": 1.5}.get(k, k)
        if nfactors in ("2", "3") and rotate != "varimax":
            nfactors = int(nfactors)
        kwargs = {"rotate": rotate}
        if option == "TRUE":
            kwargs["target"] = _target(data, "test", 3)[:, :int(k)]
        return lambda: _efa.principal(data["test"], nfactors, **kwargs)
    kwargs = {"rotate": rotate, "n_rotations": 20}
    if kind == "fa":
        if ds == "harman":
            kwargs["n_obs"] = 145
        if rotate in ("targetT", "TargetT"):
            kwargs["target"] = _target(data, ds, int(k))
        if rotate == "TargetQ":
            kwargs["target"] = [_target(data, ds, int(k))]
        return lambda: _efa.fa(data[ds], int(k), **kwargs)
    return lambda: _efa.principal(data[ds], int(k), **kwargs)


@pytest.mark.parametrize("case", list(CASES.index))
def test_random_starts_match_psych(case, inputs):
    data, blocks = inputs
    row = CASES.loc[case]
    call = _call(case, data)
    seed = int(case.split("|")[-1]) if case.split("|")[0] != "principal1" else 1
    stderr = io.StringIO()
    set_seed(seed)
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(stderr):
        warnings.simplefilter("always")
        if isinstance(row["error"], str):
            error, match = next(v for key, v in ERRORS.items() if key in row["error"])
            with pytest.raises(error, match=match):
                call()
            model = None
        else:
            model = call()
    # psych's starts take R's random numbers: the next one is R's next one
    assert get_rng().rnorm(1)[0] == pytest.approx(row["next_rnorm"], abs=1e-14)
    n_warnings = row["n_warnings"] if WARNING in str(row["warnings"]) else 0
    assert sum(WARNING in str(w.message) for w in caught) == n_warnings
    not_found = "Specified rotation not found, rotate='none' used"
    assert stderr.getvalue().count(not_found) == row["n_messages"]
    if model is None:
        return
    try:
        assert ",".join(model.loadings.columns) == row["columns"]
        k = model.loadings.shape[1]
        expected = blocks[case]
        parts = (("loadings", model.loadings), ("phi", model.Phi), ("rot_mat", model.rot_mat))
        for name, value in parts:
            if name not in expected:
                assert value is None, name
                continue
            np.testing.assert_allclose(np.asarray(value, dtype=float), expected[name][:, :k],
                                       atol=1e-6, err_msg=name)
    except AssertionError:
        # biquartimin's criterion is so flat that every start stops (after 100 to 180 iterations,
        # where R's and pwf's last bits part) at the same criterion value, 1e-9 apart, but at mean
        # item complexities up to 5e-4 apart, and psych keeps the start of the smallest complexity
        if case.split("|")[3] == "biquartimin":
            pytest.xfail("biquartimin: the last bits of R's long runs decide the best start")
        raise


def test_random_starts_are_qr_of_r_normals():
    """psych's randStart: qr.Q(qr(matrix(rnorm(k^2), k, k))), the first start replaced by the
    identity (R: set.seed(1), then the second of two qr.Q(qr(matrix(rnorm(9), 3, 3))))."""
    set_seed(1)
    starts = _efa._random_starts(3, 2)
    np.testing.assert_array_equal(starts[0], np.eye(3))
    np.testing.assert_allclose(starts[1], [[-0.191968640, -0.4981190732, 0.84559176330],
                                           [0.950313067, -0.3094960471, 0.03342561276],
                                           [0.245057373, 0.8099935714, 0.53278259943]], atol=1e-9)


@pytest.mark.parametrize("rotate", ["targetT", "TargetT"])
@pytest.mark.parametrize("k, next_rnorm", [(2, -0.568668732818502), (3, -1.23132342155804)])
def test_principal_target_rotations_with_starts_stop_after_drawing_them(rotate, k, next_rnorm):
    """psych::principal(x, k, rotate = "targetT" or "TargetT", n.rotations = 20) after set.seed(1):
    faRotations draws the 20 starts, then the rotation of the first start has no Target (principal
    passes no ... to faRotations) and stops; R's next rnorm(1) shows the k^2 * 20 normals drawn."""
    x = _load_reference("lavaan_data")[ITEMS]
    set_seed(1)
    with pytest.raises(ValueError, match="Argument 'Target' must be specified"):
        _efa.principal(x, nfactors=k, rotate=rotate, n_rotations=20)
    assert get_rng().rnorm(1)[0] == pytest.approx(next_rnorm, abs=1e-14)


# R's errors of make_reference.R's "EFA RANDOM STARTS ERRORS 2026-12-24" and what pwf raises for them
ERRORS_AFTER_STARTS = {"object 'rot.mat' not found": (ValueError, "object 'rot.mat' not found"),
                       "unused argument (Target": (TypeError, "unused argument"),
                       "non-conformable arrays": (ValueError, "non-conformable arrays"),
                       "unused arguments": (ValueError, "unused arguments"),
                       "NA/NaN argument": (ValueError, "NA/NaN argument")}


@pytest.mark.parametrize("case", ["fa|foo|20", "fa|Oblimin|20", "fa|foo|1", "fa|cluster|Target",
                                  "fa|varimin|Target", "fa|biquartimin|Target", "fa|equamax|Target",
                                  "fa|promax|Target", "fa|targetT|narrow", "fa|TargetQ|narrow",
                                  "fa|TargetQ|matrix", "principal|abc|1"])
def test_errors_in_the_starts_come_after_drawing_them(case):
    """psych::fa's faRotations draws all its starts before its loop, so what fails in the loop (an
    unknown rotation, after a message per start; a Target that the rotation does not take or of
    another shape) leaves R's random state 20 k^2 normals on. With n.rotations = 1 an unknown
    rotation is not rotated, with one message. psych::principal(x, "abc") stops ("1:nfactors")."""
    expected = _load_reference("efa_random_starts_errors", **NA).set_index("case").loc[case]
    x = _load_reference("lavaan_data")[ITEMS]
    target = _target({"test": x}, "test", 3)
    fun, rotate, option = case.split("|")
    kwargs = {"rotate": rotate, "n_rotations": {"foo": 20, "Oblimin": 5}.get(rotate, 20)}
    if option == "1":
        kwargs["n_rotations"] = 1
    if option in ("Target", "matrix"):
        kwargs["target"] = target
    if option == "narrow":
        kwargs["target"] = [target[:, :2]] if rotate == "TargetQ" else target[:, :2]
    set_seed(2 if rotate in ("foo", "Oblimin") else 3)
    stderr = io.StringIO()
    model = None
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(stderr):
        warnings.simplefilter("always")
        if fun == "principal":
            with pytest.raises(ValueError, match="NA/NaN argument"):
                _efa.principal(x, rotate)
        elif isinstance(expected["error"], str):
            error, match = next(v for key, v in ERRORS_AFTER_STARTS.items()
                                if expected["error"].startswith(key))
            with pytest.raises(error, match=match):
                _efa.fa(x, 3, **kwargs)
        else:
            model = _efa.fa(x, 3, **kwargs)
    assert get_rng().rnorm(1)[0] == pytest.approx(expected["next_rnorm"], abs=1e-14)
    assert stderr.getvalue().count("Specified rotation not found") == expected["n_messages"]
    assert len(caught) == expected["n_warnings"]
    if model is not None:  # not rotated: psych's unrotated loadings
        loadings = _load_reference("efa_random_starts_errors_loadings").set_index("variable")
        assert ",".join(model.loadings.columns) == expected["columns"]
        assert model.Phi is None and model.rot_mat is None
        np.testing.assert_allclose(model.loadings.to_numpy(), loadings.to_numpy(), atol=1e-6)


def test_target_q_with_starts_can_leave_a_nan_objective_as_psych():
    """psych::fa(mtcars[, 1:7], 2, rotate = "targetQ", n.rotations = 3) after set.seed(5): the
    loadings stay unrotated with the Phi of the loop's Promax, det(solve(model, r)) < 0, so R's log()
    warns "NaNs produced", the objective is NaN and factor.stats reports no RMSEA, BIC and SABIC."""
    expected = _load_reference("efa_random_starts_nan").iloc[0]
    x = _load_reference("efa_hook_data_mtcars").iloc[:, :7]
    set_seed(5)
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("always")
        model = _efa.fa(x, 2, rotate="targetQ", n_rotations=3)
    assert get_rng().rnorm(1)[0] == pytest.approx(expected["next_rnorm"], abs=1e-14)
    messages = [str(w.message) for w in caught]
    assert sum(WARNING in m for m in messages) == expected["n_promax"]
    assert messages.count("NaNs produced") == expected["n_nan"]
    for name in ("objective", "STATISTIC", "TLI", "CFI"):
        assert np.isnan(getattr(model, name)) and np.isnan(expected[name]), name
    assert expected["RMSEA_null"] and model.RMSEA is None
    assert expected["BIC_null"] and model.BIC is None
    assert expected["SABIC_null"] and model.SABIC is None


@pytest.mark.parametrize("fun", ["fa", "principal"])
@pytest.mark.parametrize("narrow", [False, True])
def test_target_q_with_one_start_prints_rs_try_error(fun, narrow):
    """psych's fac (n.rotations = 1) and principal try() GPArotation's targetQ: R prints its error
    (without a Target "Argument 'Target' must be specified.", with a Target of another shape "Error in
    L - Target : non-conformable arrays"), warns once and uses Promax (R: psych::fa(x, 3, rotate =
    "targetQ", n.rotations = 1) and psych::principal(x, 3, rotate = "targetQ"), with and without
    Target = matrix(1, 10, 2))."""
    x = _load_reference("lavaan_data")[ITEMS]
    kwargs = {"rotate": "targetQ", "target": np.ones((10, 2)) if narrow else None}
    if fun == "fa":
        kwargs["n_rotations"] = 1
    stderr = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(stderr):
        warnings.simplefilter("always")
        model = getattr(_efa, fun)(x, 3, **kwargs)
    text = "Error in L - Target : non-conformable arrays" if narrow else "Argument 'Target' must be specified."
    assert stderr.getvalue().count(text) == 1
    assert sum(WARNING in str(w.message) for w in caught) == 1
    if fun == "principal":  # R: TC1, TC2, TC3
        assert list(model.loadings.columns) == ["TC1", "TC2", "TC3"]
