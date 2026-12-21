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
    ci = reference("plot_acf_lh_ci")
    lines = explore_time_series._acf_ci(lh, len(lh))
    np.testing.assert_allclose(lines[["upper", "mean", "lower"]].to_numpy(), ci[["upper", "mean", "lower"]].to_numpy(),
                               rtol=1e-10, atol=1e-14)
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


def test_smooth_spline_matches_r(reference):
    """R's smooth.spline: spar, GCV, CV, df matching, lambda, ties and weights (fit, leverages, criteria)."""
    from pwf._smooth_spline import smooth_spline
    lh = reference("lh")["value"].to_numpy()
    lx = np.arange(1, len(lh) + 1, dtype=float)
    tx, ty, tw = _tied_data(reference)
    rows, summary = reference("ts_smooth_spline"), reference("ts_smooth_spline_summary")
    cases = {
        "lh_spar0.5": (lx, lh, {"spar": .5}), "lh_spar1.2": (lx, lh, {"spar": 1.2}), "lh_gcv": (lx, lh, {}),
        "lh_cv": (lx, lh, {"cv": True}), "lh_df5": (lx, lh, {"df": 5}), "lh_lambda": (lx, lh, {"lam": 1e-3}),
        "tied_gcv": (tx, ty, {}), "tied_spar0.7": (tx, ty, {"spar": .7}), "tied_df8": (tx, ty, {"df": 8}),
        "tied_weights": (tx, ty, {"w": tw}), "tied_weights_spar": (tx, ty, {"w": tw, "spar": .4})}
    for name, (x, y, kwargs) in cases.items():
        fit = smooth_spline(x, y, **kwargs)
        part = rows[rows["case"] == name]
        info = summary[summary["case"] == name].iloc[0]
        np.testing.assert_allclose(fit["x"], part["x"].to_numpy(), rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(fit["y"], part["y"].to_numpy(), rtol=1e-6, atol=1e-8, err_msg=name)
        np.testing.assert_allclose(fit["lev"], part["lev"].to_numpy(), rtol=1e-6, atol=1e-8, err_msg=name)
        for key, column in [("lambda", "lambda"), ("df", "df"), ("crit", "crit"), ("cv_crit", "cv_crit"),
                            ("pen_crit", "pen_crit")]:
            np.testing.assert_allclose(fit[key], info[column], rtol=1e-6, err_msg=f"{name} {key}")
        if "lam" not in kwargs:
            np.testing.assert_allclose(fit["spar"], info["spar"], rtol=1e-6, err_msg=name)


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
