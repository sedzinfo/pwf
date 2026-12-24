"""
Fit measures with missing = "ml" against lavaan 0.7.4 (make_reference.R, "SEM FIML MEASURES, CONSTRAINED AND RANDOM
X"): the classic GFI family and the FIML-corrected ("robust") CFI, TLI, NNFI, RNI, RMSEA and GFI, for models with
labels, equality, non-linear and inequality constraints, fixed predictors and random predictors (fixed_x = False).
"""
import numpy as np
import pytest

from _lavaan_checks import RESIDUAL_MEASURES
from conftest import _load_reference
from pwf import _sem

MODELS = {
    "random_x": ("E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3; E ~ age + gender; N ~ E", "x", False),
    "label": ("E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", "fiml", True),
    "equality": ("E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; a == b + 0.1", "fiml", True),
    "nonlinear": ("E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; a == b*b", "fiml", True),
    "inequality": ("E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; a > -0.5", "fiml", True),
    "label_x": ("E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + N2 + N3; E ~ age + gender; N ~ E", "x", True),
}
ROBUST = ["cfi.robust", "tli.robust", "nnfi.robust", "rni.robust", "rmsea.robust", "rmsea.ci.lower.robust",
          "rmsea.ci.upper.robust", "rmsea.pvalue.robust", "rmsea.notclose.pvalue.robust", "gfi.robust",
          "gfi.ci.lower.robust", "gfi.ci.upper.robust"]


# lavaan's warning (lav_data_full) when fixed predictors are missing: the number of cases it deletes
DELETED_X = {"label_x": 20, ("mimic", True): 25, ("path", True): 43}
# and its warning about cases with every variable missing: their row numbers (with fixed_x = TRUE
# they are among the deleted ones); row 7 of lavaan_fiml_data is empty
EMPTY = {"label": "7", "equality": "7", "nonlinear": "7", "inequality": "7",
         ("path", False): "166 247"}


def _fit_warning_as_lavaan(key, *args, **kwargs):
    """sem(), expecting lavaan's warning about the deleted or empty cases where lavaan gives it."""
    if key in EMPTY:
        with pytest.warns(UserWarning, match=rf"^some cases are empty and will be ignored: "
                                             rf"{EMPTY[key]}\.$"):
            return _sem.sem(*args, **kwargs)
    if key not in DELETED_X:
        return _sem.sem(*args, **kwargs)
    message = rf"^{DELETED_X[key]} cases were deleted due to missing values in exogenous "
    message += r"variable\(s\), while fixed_x = TRUE\.$"
    with pytest.warns(UserWarning, match=message):
        return _sem.sem(*args, **kwargs)


@pytest.fixture(scope="module")
def fits():
    data = {"x": _load_reference("lavaan_x_missing_data"), "fiml": _load_reference("lavaan_fiml_data")}
    return {case: _fit_warning_as_lavaan(case, model, data[source], missing="ml", fixed_x=fixed_x)
            for case, (model, source, fixed_x) in MODELS.items()}


@pytest.mark.parametrize("case", MODELS)
def test_fiml_fit_measures_match_lavaan(fits, case):
    expected = _load_reference(f"sem_fiml_{case}_fit").set_index("measure")["value"]
    got = fits[case].fit_measures()
    assert list(got) == list(expected.index)
    for measure, value in expected.items():
        if np.isnan(value):
            assert np.isnan(got[measure]), measure
        else:
            # measured: 5e-8 relative (9e-7 for the non-linear constraint's optimizer); the residual means
            # inherit the optimizer's 1e-6
            rel, noise = (1e-5, 1e-7) if measure in RESIDUAL_MEASURES else (5e-6, 1e-9)
            assert got[measure] == pytest.approx(value, rel=rel, abs=noise), measure


@pytest.mark.parametrize("case", MODELS)
def test_no_fiml_measure_is_missing(fits, case):
    """The robust measures and the GFI family exist for every model lavaan gives them for."""
    got = fits[case].fit_measures()
    for measure in ROBUST + ["gfi_lisrel", "agfi_lisrel", "pgfi"]:
        assert np.isfinite(got[measure]), measure


DF0 = {"one": "visual =~ x1 + x2 + x3", "mimic": "visual =~ x1 + x2 + x3; visual ~ z1",
       "path": "x1 ~ z1 + z2; x2 ~ x1"}


@pytest.mark.parametrize("fixed_x", [True, False])
@pytest.mark.parametrize("case", DF0)
def test_saturated_fiml_model_robust_measures(case, fixed_x):
    """With df = 0 lavaan still reports the robust measures (cfi 1, rmsea 0, gfi 1, ...)."""
    fit = _fit_warning_as_lavaan((case, fixed_x), DF0[case], _load_reference("sem_fiml_df0_data"),
                                 missing="ml", fixed_x=fixed_x)
    expected = _load_reference(f"sem_fiml_df0_{case}_{str(fixed_x).upper()}_fit").set_index("measure")["value"]
    got = fit.fit_measures()
    assert list(got) == list(expected.index)
    for measure, value in expected.items():
        if np.isnan(value):
            assert np.isnan(got[measure]), measure
        else:
            rel, noise = (1e-5, 1e-6) if measure in RESIDUAL_MEASURES else (5e-6, 1e-8)
            assert got[measure] == pytest.approx(value, rel=rel, abs=noise), measure
