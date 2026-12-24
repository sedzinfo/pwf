import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from conftest import assert_matches_reference  # noqa: E402
from pwf import explore_time_series  # noqa: E402


def test_plot_ts_data_matches_rwf(reference):
    lh = reference("lh")["value"]
    assert_matches_reference(explore_time_series.plot_ts(lh.to_numpy()).data, reference("plot_ts_lh"))


def test_plot_acf_matches_rwf(reference):
    lh = reference("lh")["value"].to_numpy()
    plot = explore_time_series.plot_acf(lh)
    data = plot.data.copy()
    data["type"] = data["type"].astype(str)
    assert_matches_reference(data, reference("plot_acf_lh"), rtol=1e-10, atol=1e-14)
    # the dashed white-noise bounds, +-qnorm(0.975) / sqrt(n), on the correlation and partial correlation facets
    bounds = next(layer.geom.data for layer in plot.layers
                  if isinstance(layer.geom.data, pd.DataFrame) and "type" in layer.geom.data)[["type", "yintercept"]].copy()
    bounds["type"] = bounds["type"].astype(str)
    assert_matches_reference(bounds, reference("plot_acf_lh_bounds"), rtol=1e-14)
    short = explore_time_series.plot_acf(lh, lag_max=10).data.copy()
    short["type"] = short["type"].astype(str)
    assert_matches_reference(short, reference("plot_acf_lh_10"), rtol=1e-10, atol=1e-14)


def test_compute_moving_average_matches_rwf(reference):
    lh = reference("lh")["value"]
    result = explore_time_series.compute_moving_average(pd.DataFrame({"a": lh, "b": lh ** 2}), 2)
    assert_matches_reference(result, reference("compute_moving_average_lh"), rtol=1e-12)


def test_ts_smoothing_lowess_is_r_lowess():
    """rwf draws lines(lowess(df, f = i)) for each value of seq(start, stop, step); f above 1 is not capped."""
    import matplotlib.pyplot as plt
    from pwf._rcompat import r_lowess
    lh = np.sin(np.linspace(0, 6, 40)) + np.linspace(0, 1, 40)
    explore_time_series.ts_smoothing(lh, start=0.5, stop=1.5, step=0.5, type="lowess")
    lines = plt.gca().lines[1:]
    assert len(lines) == 3
    for line, f in zip(lines, [0.5, 1.0, 1.5]):
        np.testing.assert_array_equal(line.get_ydata(), r_lowess(np.arange(1, 41), lh, f=f)[1])


def test_ts_smoothing_draws():
    lh = np.sin(np.linspace(0, 6, 40))
    for kind in ["default", "kernel", "lowess", "friedman", "splines", "polynomial", "linear"]:
        explore_time_series.ts_smoothing(lh, start=0.1, stop=0.9, step=0.4, type=kind)


def _tied_data(reference):
    data = reference("ts_smoothing_tied_data")
    return data["x"].to_numpy(), data["y"].to_numpy(), data["w"].to_numpy()


def test_supsmu_matches_r(reference):
    """R's supsmu: fixed spans, the automatic 'cv' span, ties in x, weights and bass."""
    from pwf._supsmu import supsmu
    lh = reference("lh")["value"].to_numpy()
    tx, ty, tw = _tied_data(reference)
    expected = reference("ts_supsmu")
    cases = [("lh", "0.1"), ("lh", "0.3"), ("lh", "0.6"), ("lh", "cv"), ("tied", "0.2"), ("tied", "cv"),
             ("tied_w_bass5", "cv")]
    for data, span in cases:
        part = expected[(expected["data"] == data) & (expected["span"].astype(str) == span)]
        if data == "lh":
            x, y = np.arange(1, len(lh) + 1, dtype=float), lh
            got = supsmu(x, y, span="cv" if span == "cv" else float(span))
        elif data == "tied":
            got = supsmu(tx, ty, span="cv" if span == "cv" else float(span))
        else:
            got = supsmu(tx, ty, wt=tw, span="cv", bass=5)
        assert len(part) == len(got[0]) > 0, (data, span)
        np.testing.assert_allclose(got[0], part["x"].to_numpy(), rtol=1e-12)
        np.testing.assert_allclose(got[1], part["y"].to_numpy(), rtol=1e-9, atol=1e-11, err_msg=f"{data} {span}")


def _spline_case_inputs(reference):
    lh = reference("lh")["value"].to_numpy()
    walks = reference("ts_smoothing_random_walks")
    tied = reference("ts_smoothing_tied_data")
    return {"lh": (np.arange(1, len(lh) + 1, dtype=float), lh),
            "rw20": (np.arange(1, 21, dtype=float), walks[walks["n"] == 20]["y"].to_numpy()),
            "rw50": (np.arange(1, 51, dtype=float), walks[walks["n"] == 50]["y"].to_numpy()),
            "tied": (tied["x"].to_numpy(), tied["y"].to_numpy())}, tied["w"].to_numpy()


def _spline_kwargs(label, weights):
    fixed = {"cv": {"cv": True}, "df5": {"df": 5}, "df8": {"df": 8}, "gcv": {}, "weights": {"w": weights},
             "weights_spar": {"w": weights, "spar": .4}, "lambda": {"lam": 1e-3}, "penalty": {"penalty": 1.2},
             "df_offset": {"df_offset": .5}}
    if label in fixed:
        return fixed[label]
    if label.startswith("lambda"):
        return {"lam": float(label[6:])}
    if label.startswith("sweep"):  # R's seq(.01, 2, .1): from + k * by, not the printed decimal
        return {"spar": .01 + round((float(label[5:]) - .01) / .1) * .1}
    return {"spar": float(label.replace("spar", ""))}


def _spar_of(label):
    return float(label.replace("sweep", "").replace("spar", "")) if label.startswith(("spar", "sweep")) else 0.0


def test_smooth_spline_matches_r(reference):
    """R's smooth.spline: spar, GCV (n = 20, 50, ties, weights), CV, df matching, lambda (also 0), penalty,
    df.offset, large spar and a sweep of spar values: fit, leverages and criteria. The solve is R's banded
    Cholesky and the ratio tr(X'WX)/tr(SIGMA) is summed sequentially as in sbart.c (numpy's pairwise sum
    was 2 ulp off, which the ill conditioned large-spar fits amplified to 3e-4). Measured largest differences:
    1.4e-11 in y, 1.5e-11 in leverages, 3.4e-10 in df, 7e-12 in crit (GCV searches end at the same spar to 1e-11)."""
    import warnings
    from pwf._smooth_spline import smooth_spline
    data, weights = _spline_case_inputs(reference)
    rows, summary = reference("ts_smooth_spline"), reference("ts_smooth_spline_summary")
    assert len(summary) == 64
    for name in summary["case"]:
        source, label = name.split("_", 1)
        x, y = data[source]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smooth_spline(x, y, **_spline_kwargs(label, weights))
        part = rows[rows["case"] == name]
        info = summary[summary["case"] == name].iloc[0]
        tol = 1e-8
        np.testing.assert_allclose(fit["x"], part["x"].to_numpy(), rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(fit["y"], part["y"].to_numpy(), rtol=tol, atol=tol, err_msg=name)
        np.testing.assert_allclose(fit["lev"], part["lev"].to_numpy(), rtol=tol, atol=tol, err_msg=name)
        for key in ["df", "crit", "cv_crit", "pen_crit"]:
            np.testing.assert_allclose(fit[key], info[key], rtol=tol, atol=tol, err_msg=f"{name} {key}")
        if not label.startswith("lambda"):
            np.testing.assert_allclose(fit["spar"], info["spar"], rtol=1e-7, atol=1e-8, err_msg=name)
        if label != "lambda0":
            np.testing.assert_allclose(fit["lambda"], info["lambda"], rtol=1e-7, err_msg=name)


def test_smooth_spline_too_large_spar_warns_like_r():
    """R: spar = 3 -> 'smoothing parameter value too large', df = 1 and the mean; a too small spar is an error."""
    import pytest
    from pwf._smooth_spline import smooth_spline
    x = np.arange(1, 31, dtype=float)
    y = np.sin(x / 3)
    with pytest.warns(UserWarning, match="too large"):
        fit = smooth_spline(x, y, spar=3)
    assert fit["df"] == 1
    np.testing.assert_allclose(fit["y"], np.mean(y))


def test_smooth_spline_is_fast():
    """A guard, not a benchmark: n = 500 (R: about 0.1 s per default GCV fit)."""
    import time
    from pwf._smooth_spline import smooth_spline
    rng = np.random.default_rng(1)
    x = np.arange(500, dtype=float)
    y = np.cumsum(rng.normal(size=500))
    start = time.time()
    smooth_spline(x, y)
    smooth_spline(x, y, spar=.5)
    assert time.time() - start < 10


def test_ts_smoothing_friedman_and_splines_are_r_fits():
    """ts_smoothing draws supsmu(time(df), df, span = i) and smooth.spline(time(df), df, spar = i), any spar."""
    import matplotlib.pyplot as plt
    from pwf._smooth_spline import smooth_spline
    from pwf._supsmu import supsmu
    lh = np.sin(np.linspace(0, 6, 40)) + np.linspace(0, 1, 40)
    t = np.arange(1, 41, dtype=float)
    explore_time_series.ts_smoothing(lh, start=0.2, stop=0.6, step=0.2, type="friedman")
    lines = plt.gca().lines[1:]
    assert len(lines) == 3
    for line, span in zip(lines, [0.2, 0.4, 0.6]):
        np.testing.assert_array_equal(line.get_ydata(), supsmu(t, lh, span=span)[1])
    explore_time_series.ts_smoothing(lh, start=0.5, stop=1.5, step=0.5, type="splines")
    lines = plt.gca().lines[1:]
    assert len(lines) == 3
    for line, spar in zip(lines, [0.5, 1.0, 1.5]):
        np.testing.assert_array_equal(line.get_ydata(), smooth_spline(t, lh, spar=spar)["y"])


def test_smooth_spline_errors_like_r():
    """R stops on NA weights / NA spar, and on nknots = 3 (ratio NaN: 'NA lev[]...' after the spar-finding warnings)."""
    import pytest
    from pwf._smooth_spline import smooth_spline
    x = np.arange(1, 31, dtype=float)
    y = np.sin(x / 3)
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        smooth_spline(x, y, w=np.r_[np.nan, np.ones(29)])
    with pytest.raises(ValueError, match=r"NA/NaN/Inf in foreign function call \(arg 15\)"):
        smooth_spline(x, y, spar=np.nan)
    with pytest.warns(UserWarning, match="spar-finding: non-finite value nan; using BIG value"):
        with pytest.raises(ValueError, match="NA lev"):
            smooth_spline(x, y, nknots=3)


def test_smooth_spline_cache_is_not_reused_for_other_data():
    from pwf._smooth_spline import smooth_spline
    x = np.arange(1, 31, dtype=float)
    y = np.sin(x / 3)
    cache = {}
    smooth_spline(x, y, spar=.5, _cache=cache)
    shared = smooth_spline(x, 3 * y, spar=.5, _cache=cache)
    np.testing.assert_array_equal(shared["y"], smooth_spline(x, 3 * y, spar=.5)["y"])


def test_ts_smoothing_colours_are_rwf_rainbow():
    """
    R: rainbow(5, end = 4 / 5) is #FF0000 #CCFF00 #00FF66 #0066FF #CC00FF; the curves use colours
    2 to 6, the 6th is NA, so the last curve is not seen.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    explore_time_series.ts_smoothing(np.sin(np.arange(40.0)), start=1, stop=5, step=1,
                                     type="lowess")
    colours = [to_hex(line.get_color(), keep_alpha=True) for line in plt.gca().lines[1:]]
    assert colours == ["#ccff00ff", "#00ff66ff", "#0066ffff", "#cc00ffff", "#00000000"]
