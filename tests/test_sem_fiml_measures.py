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


@pytest.fixture(scope="module")
def fits():
    data = {"x": _load_reference("lavaan_x_missing_data"), "fiml": _load_reference("lavaan_fiml_data")}
    return {case: _sem.sem(model, data[source], missing="ml", fixed_x=fixed_x)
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
