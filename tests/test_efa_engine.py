import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import _load_reference
from pwf import _efa
from pwf._r_random import get_rng, set_seed
from pwf._rcompat import r_cov

ITEMS = [f"E{i}" for i in range(1, 6)] + [f"N{i}" for i in range(1, 6)]
STATS = {"RMSEA": lambda m: m.RMSEA["RMSEA"], "RMSEA.lower": lambda m: m.RMSEA["lower"],
         "RMSEA.upper": lambda m: m.RMSEA["upper"], "RMSEA.conf": lambda m: m.RMSEA["confidence"],
         "rms": lambda m: m.rms, "CFI": lambda m: m.CFI, "TLI": lambda m: m.TLI, "STATISTIC": lambda m: m.STATISTIC,
         "dof": lambda m: m.dof, "objective": lambda m: m.objective, "null.chisq": lambda m: m.null_chisq,
         "null.dof": lambda m: m.null_dof, "n.obs": lambda m: m.n_obs}


@pytest.fixture(scope="module")
def datasets():
    return {"complete": _load_reference("lavaan_data")[ITEMS], "missing": _load_reference("lavaan_fiml_data")}


@pytest.mark.parametrize("nfactors", [1, 2, 3])
@pytest.mark.parametrize("case", ["complete", "missing"])
def test_fa_matches_psych(datasets, reference, case, nfactors):
    model = _efa.fa(datasets[case], nfactors=nfactors, fm="ml")
    prefix = f"psych_fa_{case}_{nfactors}"
    # the oblimin rotation stops at psych's tolerance (1e-5), so loadings agree to about 1e-4
    for name, frame in [("loadings", model.loadings), ("structure", model.Structure)]:
        expected = reference(f"{prefix}_{name}").set_index("variable")
        assert list(frame.index) == list(expected.index)
        np.testing.assert_allclose(frame.to_numpy(), expected.to_numpy(), atol=3e-4, err_msg=name)
    np.testing.assert_allclose(model.residual.to_numpy(), reference(f"{prefix}_residual").to_numpy(), atol=1e-4)
    if nfactors > 1:
        np.testing.assert_allclose(model.Phi.to_numpy(), reference(f"{prefix}_phi").to_numpy(), atol=3e-4)
    for _, row in reference(f"{prefix}_stats").iterrows():
        value = STATS[row["stat"]](model)
        if np.isnan(row["value"]):
            assert np.isnan(value), row["stat"]
        else:
            assert value == pytest.approx(row["value"], rel=1e-4, abs=1e-8), row["stat"]


@pytest.mark.parametrize("nfactors", [1, 2, 3])
@pytest.mark.parametrize("case", ["complete", "missing"])
def test_model_loadings_matches_rwf(datasets, reference, case, nfactors):
    result = _efa.model_loadings(_efa.fa(datasets[case], nfactors=nfactors, fm="ml"), cut=0.001)
    expected = reference(f"psych_fa_{case}_{nfactors}_model_loadings", keep_default_na=False, dtype=str)
    assert result.iloc[:, :2].astype(str).values.tolist() == expected.iloc[:, :2].values.tolist()
    # rwf leaves the loadings below the cut NA (they were "" before 21/12)
    got = result.iloc[:, 2:].astype(object).where(result.iloc[:, 2:].notna(), "NA").astype(str)
    assert got.values.tolist() == expected.iloc[:, 2:].values.tolist()


def test_default_cut_is_the_critical_loading_of_the_sample_size(datasets):
    model = _efa.fa(datasets["complete"].iloc[:340], nfactors=2)
    assert _efa.critical_loading(340)[0] == .35
    default = _efa.model_loadings(model)
    explicit = _efa.model_loadings(model, cut=.35)
    assert default.equals(explicit)
    model.n_obs = np.nan
    with pytest.raises(ValueError, match="no number of observations"):
        _efa.model_loadings(model)


def test_gpf_oblique_returns_unit_factor_variances(datasets):
    loadings, phi = _efa.gpf_oblique(_efa.fa(datasets["complete"], nfactors=2, rotate="none").loadings.to_numpy())
    np.testing.assert_allclose(np.diag(phi), 1)


def test_fa_of_r_cor_matches_psych_in_an_ultra_heywood_case():
    """efa_infert_heywood of make_reference.R: psych::fa(cor(x), 2, n.obs = 1) for five columns of
    infert after set.seed(1). Two uniquenesses end on optim's lower bound (0.005), where minres's
    gradient is not the gradient of its objective, so a last-bit change of the matrix sends
    L-BFGS-B on another path: pandas' corr() differs from R's cor() by an ulp, and the objectives
    are then 7e-5 apart. Given R's cor() to the last bit (r_cov), pwf follows R's path (1e-9), or
    the other one where the processor's BLAS gives eigen() other last bits."""
    x = _load_reference("infert")[["age", "parity", "induced", "case", "spontaneous"]]
    r = pd.DataFrame(np.asarray(r_cov(x.to_numpy(dtype=float), cor=True)), index=x.columns,
                     columns=x.columns)
    expected = _load_reference("efa_infert_heywood").iloc[0]
    loadings = _load_reference("efa_infert_heywood_loadings").set_index("variable")
    set_seed(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _efa.fa(r, nfactors=2, n_obs=1)
    assert get_rng().rnorm(1)[0] == pytest.approx(expected["next_rnorm"], abs=1e-14)
    other_path = float(model.objective) == pytest.approx(0.155539369, rel=1e-7)  # R: 0.155550810
    tolerance = 3e-4 if other_path else 1e-6
    for name in ("objective", "TLI", "BIC"):
        assert float(getattr(model, name)) == pytest.approx(expected[name], rel=tolerance), name
    assert list(model.loadings.columns) == ["MR2", "MR1"]
    np.testing.assert_allclose(model.loadings.to_numpy(), loadings[["MR2", "MR1"]].to_numpy(),
                               atol=tolerance)
    np.testing.assert_allclose(np.asarray(model.uniquenesses, dtype=float),
                               loadings["uniquenesses"].to_numpy(), atol=tolerance)
