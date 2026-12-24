"""
Tests of src/pwf/_gparotation.py against R: GPArotation's targetT/targetQ/pstT/pstQ/bifactorT/bifactorQ/varimin,
psych's bifactor/biquartimin/varimin/TargetQ/target.rot, and psych::fa(rotate = <each>) on the same unrotated loadings.
References: tests/reference/gparotation_*.csv (section "GPA ROTATIONS" of make_reference.R).
"""
import warnings

import numpy as np
import pytest

from conftest import _load_reference
from pwf import _gparotation as gp
from pwf._r_random import RRandom, get_rng, set_seed

CASES = [f"{ds}_{k}" for ds in ("bfi", "har") for k in (2, 3, 4)]
ATOL = 1e-10
# Note: R itself is unstable at about 1e-5 for oblique runs of more than ~100 iterations (1e-15 noise in the input
# changes its iteration count), so a NEW oblique case needing many iterations may need a looser atol (about 1e-4).


def _long(name):
    """A long reference file as {case: {block: array}}; matrices keep as many columns as the case has factors."""
    frame = _load_reference(name)
    out = {}
    for (case, block), part in frame.groupby(["case", "block"], sort=False):
        k = int(case.split("_")[1])
        values = part.sort_values("row")[["V1", "V2", "V3", "V4"]].to_numpy(dtype=float)
        out.setdefault(case, {})[block] = values if block == "summary" else values[:, :k]
    return out


@pytest.fixture(scope="module")
def inputs():
    return _long("gparotation_input")


# name of the reference file -> function(inputs of the case) -> GPResult, as the R section calls them
RUNS = {
    "targetT": lambda g: gp.target_t(g["unrotated"], g["target_partial"]),
    "targetQ": lambda g: gp.target_q(g["unrotated"], g["target_partial"]),
    "targetT_full": lambda g: gp.target_t(g["unrotated"], g["target_full"]),
    "targetQ_full": lambda g: gp.target_q(g["unrotated"], g["target_full"]),
    "pstT": lambda g: gp.pst_t(g["unrotated"], g["w"], np.zeros_like(g["unrotated"])),
    "pstQ": lambda g: gp.pst_q(g["unrotated"], g["w"], np.zeros_like(g["unrotated"])),
    "bifactorT": lambda g: gp.bifactor_t(g["unrotated"]),
    "bifactorQ": lambda g: gp.bifactor_q(g["unrotated"]),
    "psych_bifactor": lambda g: gp.psych_bifactor(g["unrotated"]),
    "psych_biquartimin": lambda g: gp.biquartimin(g["unrotated"]),
    "psych_varimin": lambda g: gp.varimin(g["unrotated"]),
    "gpa_varimin": lambda g: gp.gp_forth(g["unrotated"], gp.vgq_varimin),
    "psych_TargetQ": lambda g: gp.rotate_psych(g["unrotated"], "TargetQ", target=[g["target_full"]]).result,
    "targetT_normalize": lambda g: gp.target_t(g["unrotated"], g["target_partial"], normalize=True),
    "targetQ_normalize": lambda g: gp.target_q(g["unrotated"], g["target_partial"], normalize=True),
    "bifactorQ_normalize": lambda g: gp.bifactor_q(g["unrotated"], normalize=True),
    "pstT_normalize": lambda g: gp.pst_t(g["unrotated"], g["w"], np.zeros_like(g["unrotated"]), normalize=True),
    "targetT_start": lambda g: gp.target_t(g["unrotated"], g["target_partial"], tmat=g["start"]),
    "targetQ_start": lambda g: gp.target_q(g["unrotated"], g["target_partial"], tmat=g["start"]),
    "bifactorT_start": lambda g: gp.bifactor_t(g["unrotated"], tmat=g["start"]),
    "targetT_maxit": lambda g: gp.target_t(g["unrotated"], g["target_partial"], maxit=5, eps=1e-12),
}
TWO_FACTOR_FAILS = ("psych_bifactor", "psych_biquartimin")  # psych's vgQ.bimin needs 3 or more factors


@pytest.mark.parametrize("name", list(RUNS))
@pytest.mark.parametrize("case", CASES)
def test_criterion_matches_gparotation_and_psych(inputs, name, case):
    reference = _long(f"gparotation_{name}")
    g = inputs[case]
    if case not in reference:
        assert name in TWO_FACTOR_FAILS and case.endswith("_2")
        with pytest.raises(ValueError, match="at least 3 factors"):
            RUNS[name](g)
        return
    expected = reference[case]
    with _quiet_if_not_converged(expected):
        result = RUNS[name](g)
    np.testing.assert_allclose(result.loadings, expected["loadings"], atol=ATOL, err_msg="loadings")
    np.testing.assert_allclose(result.th, expected["th"], atol=ATOL, err_msg="Th")
    if "phi" in expected:
        np.testing.assert_allclose(result.phi, expected["phi"], atol=ATOL, err_msg="Phi")
    else:
        assert result.phi is None
    f, iterations, converged, table_rows = expected["summary"][0]
    assert result.f == pytest.approx(f, rel=1e-10, abs=1e-12)
    assert result.iterations == iterations
    assert result.convergence == bool(converged)
    assert len(result.table) == table_rows


def _quiet_if_not_converged(expected):
    """A non-converged reference (the maxit = 5 case) makes GPArotation warn, so pwf must warn as well."""
    if expected["summary"][0][2] == 0:
        return pytest.warns(UserWarning, match="Convergence not obtained")
    import contextlib
    return contextlib.nullcontext()


def test_every_reference_case_converges_except_the_maxit_one():
    for name in RUNS:
        if name == "targetT_maxit":
            continue
        for case, blocks in _long(f"gparotation_{name}").items():
            assert blocks["summary"][0][2] == 1, (name, case)


def test_maxit_reference_is_not_converged():
    # With maxit = 5 five of the six cases stop at the limit; har_2 happens to converge on its 5th step in R too.
    flags = {case: blocks["summary"][0][1:3] for case, blocks in _long("gparotation_targetT_maxit").items()}
    assert all(iterations == 5 for iterations, _ in flags.values())
    assert sorted(case for case, (_, converged) in flags.items() if converged == 1) == ["har_2"]


@pytest.mark.parametrize("case", CASES)
def test_pwf_engine_agrees_with_this_driver_for_the_criteria_both_have(inputs, case):
    """gp_forth/gp_foblq are the same algorithm as _efa.gpf_orthogonal/gpf_oblique (the numbers are R's, see test_efa_engine)."""
    from pwf import _efa
    a = inputs[case]["unrotated"]
    for method, criterion in (("varimax", _efa._vgq_varimax), ("quartimax", _efa._vgq_quartimax)):
        pwf_loadings, _ = _efa.gpf_orthogonal(a, method)
        np.testing.assert_allclose(gp.gp_forth(a, criterion).loadings, pwf_loadings, atol=1e-12)
    loadings, phi = _efa.gpf_oblique(a, "oblimin")
    ours = gp.gp_foblq(a, _efa._vgq_oblimin)
    np.testing.assert_allclose(ours.loadings, loadings, atol=1e-12)
    np.testing.assert_allclose(ours.phi, phi, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_cluster_matches_psych(inputs, case):
    expected = _long("gparotation_cluster")[case]
    keys = gp.factor2cluster(_varimax(inputs[case]["unrotated"]))
    np.testing.assert_array_equal(keys, expected["keys"])
    result = gp.rotate_psych(inputs[case]["unrotated"], "cluster")
    np.testing.assert_allclose(result.loadings, expected["loadings"], atol=ATOL)
    np.testing.assert_allclose(result.rot_mat, expected["th"], atol=ATOL)
    np.testing.assert_allclose(result.phi, expected["phi"], atol=ATOL)


def _varimax(a):
    from pwf import _efa
    return _efa.r_varimax(a)[0]


def _fa_finish(loadings, phi):
    """What psych::fa does after the rotation (fac): sign of each column, then order by the variance explained."""
    signs = np.sign(loadings.sum(axis=0))
    signs[signs == 0] = 1
    loadings = loadings * signs
    if phi is not None:
        phi = np.diag(signs) @ phi @ np.diag(signs)
    variance = np.diag(loadings.T @ loadings) if phi is None else np.diag(phi @ loadings.T @ loadings)
    order = np.argsort(-variance, kind="stable")
    return loadings[:, order], None if phi is None else phi[np.ix_(order, order)]


FA_ROTATES = ("targetT", "TargetT", "targetQ", "TargetQ", "bifactor", "biquartimin", "varimin", "cluster")


def _fa_reference(rotate, n_rotations):
    """gparotation_fa_<rotate>_<n>; TargetT and TargetQ add "_upper" (Windows ignores case)."""
    upper = "_upper" if rotate in ("TargetT", "TargetQ") else ""
    return _long(f"gparotation_fa_{rotate}{upper}_{n_rotations}")


def _fa_inputs(inputs, case, rotate):
    g = inputs[case]
    if rotate == "TargetQ":
        return [g["target_full"]]
    return g["target_full"] if rotate in ("targetT", "TargetT", "targetQ") else None


@pytest.mark.parametrize("rotate", FA_ROTATES)
@pytest.mark.parametrize("case", CASES)
def test_one_start_matches_psych_fa(inputs, rotate, case):
    reference = _fa_reference(rotate, 1)
    if case not in reference:  # psych::fa fails with 2 factors for bifactor and biquartimin
        assert rotate in ("bifactor", "biquartimin") and case.endswith("_2")
        with pytest.raises(ValueError, match="at least 3 factors"):
            gp.rotate_psych(inputs[case]["unrotated"], rotate)
        return
    expected = reference[case]
    result = gp.rotate_psych(inputs[case]["unrotated"], rotate, target=_fa_inputs(inputs, case, rotate), n_rotations=1)
    loadings, phi = _fa_finish(result.loadings, result.phi)
    np.testing.assert_allclose(loadings, expected["loadings"], atol=ATOL)
    if "phi" in expected:
        np.testing.assert_allclose(phi, expected["phi"], atol=ATOL)
        np.testing.assert_allclose(loadings @ phi, expected["structure"], atol=ATOL)
    else:
        assert phi is None
    np.testing.assert_allclose(result.rot_mat, expected["rot_mat"], atol=ATOL)  # psych's rot.mat is not flipped or sorted
    complexity = (loadings ** 2).sum(axis=1) ** 2 / (loadings ** 4).sum(axis=1)
    np.testing.assert_allclose(complexity, expected["complexity"][:, 0], atol=ATOL)
    assert expected["warnings"][0, 0] == 0


@pytest.mark.parametrize("rotate", ("targetT", "TargetT", "targetQ"))
@pytest.mark.parametrize("case", CASES)
def test_default_twenty_starts_leave_target_rotations_unrotated(inputs, rotate, case):
    """psych::fa(n.rotations = 20, the default) fails to rotate towards a target and warns: faRotations' second call has no Target."""
    expected = _fa_reference(rotate, 20)[case]
    with pytest.warns(UserWarning, match="Promax was used instead"):
        result = gp.rotate_psych(inputs[case]["unrotated"], rotate, target=inputs[case]["target_full"], n_rotations=20)
    assert result.rot_mat is None and "rot_mat" not in expected
    loadings, phi = _fa_finish(result.loadings, result.phi)
    np.testing.assert_allclose(loadings, expected["loadings"], atol=ATOL)
    if rotate == "targetQ":
        np.testing.assert_allclose(phi, expected["phi"], atol=1e-8)  # psych::Promax's Phi, from its own eps = 1e-5 rotation
    else:
        assert phi is None and "phi" not in expected
    assert expected["warnings"][0, 0] >= 1


@pytest.mark.parametrize("rotate", ("bifactor", "biquartimin", "varimin", "cluster", "TargetQ"))
@pytest.mark.parametrize("case", [c for c in CASES if not c.endswith("_2")])
def test_twenty_starts_match_psych_after_the_same_seed(inputs, rotate, case):
    """psych's default n.rotations = 20 keeps the start with the most near-zero loadings: after
    set.seed(1) in R and set_seed(1) here, the same starts and the same best one."""
    expected = _fa_reference(rotate, 20)[case]
    set_seed(1)
    result = gp.rotate_psych(inputs[case]["unrotated"], rotate, target=_fa_inputs(inputs, case, rotate),
                             n_rotations=20)
    loadings, phi = _fa_finish(result.loadings, result.phi)
    if rotate == "biquartimin" and np.max(np.abs(loadings - expected["loadings"])) > 1e-6:
        # every start stops after 100 or more iterations at the same criterion value, but at mean
        # complexities that the last bits of those runs move, and psych keeps the smallest
        pytest.xfail(f"biquartimin: the starts end where the last bits of R's long runs put them: {case}")
    np.testing.assert_allclose(loadings, expected["loadings"], atol=1e-6)
    if "phi" in expected:
        np.testing.assert_allclose(phi, expected["phi"], atol=1e-6)
    np.testing.assert_allclose(result.rot_mat, expected["rot_mat"], atol=1e-6)


def test_target_rotations_need_a_target():
    a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
    with pytest.raises(ValueError, match="Argument 'Target' must be specified"):
        gp.target_t(a)
    with pytest.raises(ValueError, match="Argument 'W' must be specified"):
        gp.pst_q(a)
    with pytest.raises(ValueError, match="Argument 'Target' must be specified"):
        gp.rotate_psych(a, "targetT")
    with pytest.raises(ValueError, match="argument Target must be specified"):
        gp.rotate_psych(a, "TargetQ")
    # psych::fa(x, 2, rotate = "targetT", n.rotations = 20) after set.seed(1): faRotations draws
    # its 20 starts first (R's next rnorm(1) -0.568668732818502)
    set_seed(1)
    with pytest.raises(ValueError, match="Argument 'Target' must be specified"):
        gp.rotate_psych(a, "targetT", n_rotations=20)
    assert get_rng().rnorm(1)[0] == pytest.approx(-0.568668732818502, abs=1e-14)
    # psych::fa(rotate = "targetQ", n.rotations = 1) catches the failure and uses Promax
    with pytest.warns(UserWarning, match="Promax was used instead"):
        assert gp.rotate_psych(a, "targetQ").phi.shape == (2, 2)


def test_target_of_another_shape_fails_as_in_gparotation():
    # R: GPArotation::targetT(L, Target = <11 x 3>) and targetQ(...): "non-conformable arrays"
    a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
    for rotation in (gp.target_t, gp.target_q):
        for target in (np.ones((4, 3)), np.ones((4, 1)), np.ones((2, 2))):
            with pytest.raises(ValueError, match="^non-conformable arrays"):
                rotation(a, target)


def test_matrix_target_fails_for_psych_TargetQ_as_in_r():
    a = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
    target = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    with pytest.raises(ValueError, match="unused arguments"):
        gp.rotate_psych(a, "TargetQ", target=target)


@pytest.mark.parametrize("rotate", ("specialT", "specialQ"))
def test_placeholder_rotations_fail_as_in_psych(rotate):
    with pytest.raises(ValueError, match="dummy function"):
        gp.rotate_psych(np.eye(3), rotate)


def test_single_factor_is_refused_like_gparotation():
    with pytest.raises(ValueError, match="single-factor"):
        gp.gp_forth(np.ones((4, 1)), gp.vgq_varimin)
    with pytest.raises(ValueError, match="single-factor"):
        gp.gp_foblq(np.ones((4, 1)), gp.vgq_bimin)


def test_factor2cluster_drops_empty_clusters_and_keeps_signs():
    keys = gp.factor2cluster(np.array([[.8, .1, .0], [.1, -.7, .0], [.6, .2, .1]]))
    assert keys.tolist() == [[1, 0], [0, -1], [1, 0]]
    assert gp.factor2cluster(np.array([[.2, .1], [.1, .15]]), cut=.18).shape == (2, 1)


@pytest.mark.parametrize("rotate", ("bifactor", "biquartimin"))
def test_random_start_rotations_draw_starts_when_n_rotations_is_above_one(inputs, rotate):
    """psych keeps the best of n.rotations random starts for these; pwf draws them too (3 x 3
    normal numbers each), without the warning it gave when it rotated from the identity only."""
    a = inputs["bfi_3"]["unrotated"]
    set_seed(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.rotate_psych(a, rotate, n_rotations=5)
    assert not [w for w in caught if "random starts" in str(w.message)]
    expected = RRandom(1)
    expected.rnorm(45)
    assert get_rng().rnorm(1)[0] == expected.rnorm(1)[0]


@pytest.mark.parametrize("rotate", ("bifactor", "biquartimin", "varimin", "cluster"))
def test_target_with_a_rotation_that_has_no_target_raises_like_psych(inputs, rotate):
    a = inputs["bfi_3"]["unrotated"]
    with pytest.raises(TypeError, match="unused argument"):
        gp.rotate_psych(a, rotate, target=inputs["bfi_3"]["target_full"])


# small_pst_errors of make_reference.R: GPArotation::pstT and pstQ with W and Target of other shapes
# (R's errors), and with vectors that R recycles down the columns (the loadings)
SMALL_A = np.array([[.8, .3], [.7, .4], [.6, -.5], [.5, -.6]])
SMALL_W = np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=float)
SMALL_PST = {
    "w4x2_t3x2": (SMALL_W, np.zeros((3, 2))), "w3x2_t3x2": (SMALL_W[:3], np.zeros((3, 2))),
    "w4x3_t4x3": (np.column_stack([SMALL_W, np.ones(4)]), np.zeros((4, 3))),
    "w4x2_t1x2": (SMALL_W, np.zeros((1, 2))), "w4x2_t9": (SMALL_W, np.zeros(9)),
    "w4x2_t2": (SMALL_W, np.array([.5, 0])), "w4x2_t3": (SMALL_W, np.array([.5, 0, .2])),
    "w8_t4x2": (SMALL_W.ravel(order="F"), np.full((4, 2), .1)),
}


@pytest.mark.parametrize("case", list(SMALL_PST))
@pytest.mark.parametrize("rotation", ("pstT", "pstQ"))
def test_pst_checks_w_and_target_as_gparotation(case, rotation):
    expected = _load_reference("small_pst_errors", keep_default_na=False)
    expected = expected[(expected["case"] == case) & (expected["rotation"] == rotation)]
    w, target = SMALL_PST[case]
    function = gp.pst_t if rotation == "pstT" else gp.pst_q
    message = expected["error"].iloc[0]
    if message:
        with pytest.raises(ValueError) as failure:
            function(SMALL_A, w, target)
        assert str(failure.value).startswith(message)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function(SMALL_A, w, target)
    # R warns that 8 is not a multiple of 3 when it recycles the Target of three values
    assert any("not a multiple" in str(item.message) for item in caught) == (case == "w4x2_t3")
    np.testing.assert_allclose(result.loadings.ravel(order="F"), expected["loading"].astype(float),
                               atol=1e-6)


# small2_pst_empty of make_reference.R: a W or Target of length zero makes GPArotation's gradient
# numeric(0), and GPForth's crossprod(A, Gq) (GPFoblq's t(L) %*% Gq) stops
SMALL2_PST = {"t_empty": (SMALL_W, np.zeros(0)), "w_empty": (np.zeros(0), np.zeros((4, 2))),
              "both_empty": (np.zeros(0), np.zeros(0)),
              "w3_t_empty": (np.array([1., 0, 1]), np.zeros(0))}


@pytest.mark.parametrize("case", list(SMALL2_PST))
@pytest.mark.parametrize("rotation", ("pstT", "pstQ"))
def test_pst_stops_for_w_or_target_of_length_zero_as_gparotation(case, rotation):
    expected = _load_reference("small2_pst_empty", keep_default_na=False)
    rows = (expected["case"] == case) & (expected["rotation"] == rotation)
    expected = expected[rows].iloc[0]
    w, target = SMALL2_PST[case]
    function = gp.pst_t if rotation == "pstT" else gp.pst_q
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError) as failure:
            function(SMALL_A, w, target)
    assert str(failure.value) == expected["error"]
    # R's warnings in order: w3_t_empty recycles W over the 8 loadings in W * L, twice
    assert "|".join(str(item.message) for item in caught) == expected["warnings"]
