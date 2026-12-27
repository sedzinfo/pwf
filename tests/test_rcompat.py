import warnings

import numpy as np
import pytest

from pwf._rcompat import (r_boxplot_stats, r_chol, r_cov, r_curve, r_density, r_hist,
                          r_layout_as_tree, r_layout_in_circle, r_lowess, r_merge_rows, r_ppoints,
                          r_pretty, r_qqnorm, r_quantile7)


def test_density_matches_r(reference, load_data):
    """R's density(): bw.nrd0, linear binning and the FFT convolution, within rounding of the FFT."""
    insurance = load_data("insurance")
    for name, column, kwargs in (("r_density_bmi", "bmi", {}),
                                 ("r_density_age_from_to", "age", {"n": 100, "from_": 10, "to": 70})):
        expected = reference(name)
        x, y, bw = r_density(insurance[column].to_numpy(dtype=float), **kwargs)
        np.testing.assert_allclose(bw, expected["bw"].iloc[0], rtol=1e-14)
        np.testing.assert_allclose(x, expected["x"], rtol=1e-14)
        np.testing.assert_allclose(y, expected["y"], rtol=1e-12, atol=1e-15)


def test_pretty_matches_r(reference):
    """R's pretty(), including tiny and zero ranges and ranges ending at 0 that need min.n divisions."""
    expected = reference("r_pretty")
    for case, rows in expected.groupby("case", sort=False):
        first = rows.iloc[0]
        result = r_pretty([first["lo"], first["hi"]], n=int(first["n"]), min_n=int(first["min_n"]))
        np.testing.assert_allclose(result, rows["value"], rtol=1e-14, atol=0, err_msg=case)


@pytest.mark.parametrize("variable", ["age", "bmi", "charges", "children"])
def test_hist_matches_r(reference, load_data, variable):
    """R's hist(): pretty() breaks on Sturges', Scott's, Freedman-Diaconis' or a given number of classes, right-closed."""
    expected = reference("r_hist")
    values = load_data("insurance")[variable].to_numpy(dtype=float)
    for breaks, rows in expected[expected["variable"] == variable].groupby("breaks", sort=False):
        edges, counts = r_hist(values, int(breaks) if breaks.isdigit() else breaks)
        np.testing.assert_allclose(edges[:-1], rows["left"], rtol=1e-14, err_msg=breaks)
        np.testing.assert_allclose(edges[1:], rows["right"], rtol=1e-14, err_msg=breaks)
        assert counts.tolist() == rows["count"].tolist(), breaks


def test_boxplot_stats_match_r(reference, load_data):
    """R's boxplot.stats(): Tukey's hinges (fivenum), whiskers within 1.5 IQR and the notch."""
    expected = reference("r_boxplot_stats")
    insurance = load_data("insurance")
    for variable, rows in expected.groupby("variable", sort=False):
        box = r_boxplot_stats(insurance[variable])
        result = np.r_[box["stats"], box["conf"], len(box["out"])]
        np.testing.assert_allclose(result, rows["value"], rtol=1e-14, err_msg=variable)


def test_ppoints_follow_r():
    np.testing.assert_allclose(r_ppoints(5), (np.arange(1, 6) - 3 / 8) / (5 + 1 - 3 / 4))
    np.testing.assert_allclose(r_ppoints(11), (np.arange(1, 12) - 0.5) / 11)


def test_layout_as_tree_matches_igraph(reference):
    """igraph's Reingold-Tilford layout_as_tree(root = roots, flip.y = TRUE): several roots, cycles, unreachable vertices."""
    expected = reference("r_layout_as_tree")
    for case, rows in expected.groupby("case", sort=False):
        first = rows.iloc[0]
        # a graph without edges is written as ">" (paste0 of empty vectors)
        edges = [tuple(map(int, e.split(">"))) for e in str(first["edges"]).split(";") if e != ">"]
        roots = [int(r) for r in str(first["roots"]).split(";")]
        layout = r_layout_as_tree(int(first["n"]), edges, roots)
        np.testing.assert_allclose(layout[:, 0], rows["x"], rtol=0, atol=1e-12, err_msg=str(case))
        np.testing.assert_allclose(layout[:, 1], rows["y"], rtol=0, atol=1e-12, err_msg=str(case))


def test_layout_in_circle_matches_igraph(reference):
    expected = reference("r_layout_in_circle")
    for n, rows in expected.groupby("n"):
        np.testing.assert_allclose(r_layout_in_circle(int(n)), rows[["x", "y"]].to_numpy(), rtol=0, atol=1e-15)


def test_curve_matches_grid(reference):
    """grid's curveGrob (geom_curve): calcControlPoints and the open X-spline, point for point (inches, 1200 ppi steps)."""
    expected = reference("r_curve_points")
    for case, rows in expected.groupby("case", sort=False):
        first = rows.iloc[0]
        x, y = r_curve(first["x1"], first["y1"], first["x2"], first["y2"], curvature=first["curvature"], angle=90, ncp=5)
        assert len(x) == len(rows), case
        np.testing.assert_allclose(x, rows["x"], rtol=0, atol=1e-12, err_msg=str(case))
        np.testing.assert_allclose(y, rows["y"], rtol=0, atol=1e-12, err_msg=str(case))


def test_lowess_matches_r(reference):
    """R's lowess (clowess): sorted x, ties fitted once, delta skipping and robustness iterations."""
    expected = reference("r_lowess")
    for case, rows in expected.groupby("case", sort=False):
        x, y = r_lowess(rows["x"].to_numpy(), rows["y"].to_numpy(), f=rows["f"].iloc[0], iter=int(rows["iter"].iloc[0]))
        np.testing.assert_allclose(x, rows["lowess_x"], rtol=1e-15, err_msg=str(case))
        np.testing.assert_allclose(y, rows["lowess_y"], rtol=1e-13, atol=1e-14, err_msg=str(case))


def test_qqnorm_and_quantile7_follow_r():
    """qqnorm(): ranks with ties in order, NA kept in place; quantile(type = 7): (1 - h) * x[lo] + h * x[hi]."""
    x, y = r_qqnorm([3.0, 1.0, np.nan, 1.0, 2.0])
    # R: qqnorm(c(3, 1, NA, 1, 2), plot.it = FALSE)$x
    np.testing.assert_allclose(x[[1, 3, 4, 0]], [-1.0491313979639711, -0.29930691046566704, 0.29930691046566704,
                                                 1.0491313979639711], rtol=1e-14)
    assert np.isnan(x[2]) and np.isnan(y[2])
    np.testing.assert_allclose(r_quantile7([4.0, 1.0, 3.0, 2.0, np.nan], [0.25, 0.75]), [1.75, 3.25], rtol=0)


def test_merge_rows_follow_r():
    """merge(x, y, by.x = "key", by.y = "name"): R's Shell sort leaves the tied "a" rows as 7, 2 (not 2, 7)."""
    x = ["b", "E3", "a", "N1", "b", "E3", "C", "a", "N1", "e3", "B"]
    y = ["N1", "a", "E3", "b", "C", "e3"]
    rows, names = r_merge_rows(x, y)
    assert rows == [7, 2, 0, 4, 6, 9, 1, 5, 3, 8]  # R: m$row
    assert names == [1, 1, 3, 3, 4, 5, 2, 2, 0, 0]  # R: m$yrow


def _hex(colour):
    """An R or plotnine color as "#RRGGBB" (R gives missing values the name grey50)."""
    from pwf._rcompat import _r_rgb
    return "#{:02X}{:02X}{:02X}".format(*_r_rgb(colour))


def test_r_scale_fill_gradient2_matches_ggplot2(reference):
    """ggplot2's colors, interpolated in Lab, values outside the limits censored before the mid-point
    rescaling (grey50, as missing values), and R's color names (green, gray and purple are X11's)."""
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    from plotnine import aes, geom_tile, ggplot

    from pwf._rcompat import r_scale_fill_gradient2
    cases = {"limits": dict(midpoint=0, limits=(-1, 1)), "asymmetric": dict(midpoint=0, limits=(-0.5, 1)),
             "colours": dict(low="#5E912C", mid="white", high="#5F2C91", midpoint=0),
             "names": dict(low="green", mid="gray", high="purple", midpoint=1)}
    expected = reference("scale_fill_gradient2_fills")
    for case, arguments in cases.items():
        rows = expected[expected["case"] == case]
        data = pd.DataFrame({"x": np.arange(1, len(rows) + 1), "value": rows["value"].to_numpy()})
        p = ggplot(data, aes("x", 1, fill="value")) + geom_tile() + r_scale_fill_gradient2(**arguments)
        p.draw()
        assert [_hex(f) for f in p.layers[0].data["fill"]] == [_hex(f) for f in rows["fill"]], case
    assert _hex(r_scale_fill_gradient2(mid="grey50").palette([0.5])[0]) == "#7F7F7F"  # R's name, not matplotlib's
    with pytest.raises(ValueError, match="unknown colour"):
        r_scale_fill_gradient2(low="steelblue3")


# R 4.6.2: qt(p, df, lower.tail = lower), one call per row
R_QT = [(0.975, 1, True, 12.706204736174694), (0.975, 2, True, 4.3026527297494619),
        (0.95, 3, True, 2.3533634348018246), (0.995, 4, True, 4.6040948713499921),
        (0.975, 5, True, 2.5705818356363137), (0.9, 7.25, True, 1.4098848953259022),
        (0.025, 10, True, -2.2281388519862744), (1e-10, 48, True, -8.0276818140274617),
        (0.6, 2.5, True, 0.28145951274854752), (0.975, 1000, True, 1.9623390808264076),
        (0.05, 3.7, False, 2.1824938039146016), (0.999999, 25, True, 6.1458649844189965),
        (0.975, 0.5, True, 164.55767348049446)]
# R 4.6.2: qf(p, df1, df2, lower.tail = lower), one call per row
R_QF = [(0.05, 2, 27, False, 3.3541308285291973), (0.05, 1, 5, False, 6.6078909737033653),
        (0.05, 4, 145, False, 2.4340651357887793), (0.95, 3, 12, True, 3.4902948194976036),
        (0.99, 1, 98, True, 6.9007669818517723), (0.5, 5, 1000, True, 0.87088038003719781),
        (0.05, 3, 1e6, False, 2.6049093010837265)]


def test_r_qt_matches_r():
    """R's qt() within a few ulp; scipy 1.15's t.ppf is up to 4e-11 (relative) away."""
    from pwf._rcompat import r_qt
    for p, df, lower, expected in R_QT:
        assert r_qt(p, df, lower_tail=lower) == pytest.approx(expected, rel=1e-15, abs=0), (p, df)
    p, df, lower, expected = (np.array(column) for column in zip(*R_QT))
    np.testing.assert_allclose(r_qt(p[lower], df[lower]), expected[lower], rtol=1e-15)
    # R: qt(c(0, 1, 0.5, 0.9, 0.9), c(3, 3, 3, 0, NA))
    np.testing.assert_array_equal(r_qt([0, 1, 0.5, 0.9, 0.9], [3, 3, 3, 0, np.nan]),
                                  [-np.inf, np.inf, 0, np.nan, np.nan])
    assert r_qt(0, 3, lower_tail=False) == np.inf


R_PT = [  # R 4.6.2: q, df, pt(q, df) and pt(q, df, lower.tail = FALSE)
    (-2.0, 10.0, 0.036694017385370196, 0.96330598261462974),
    (0.5, 3.0, 0.67427601757592448, 0.32572398242407552),
    (5.0, 117.56040227040889, 0.99999898824073696, 1.0117592630979542e-06),
    (-30.0, 2.5, 0.00014553235457869776, 0.9998544676454213),
    (4.1, 30.0, 0.99985505708343547, 0.00014494291656459135),
    (-6.2, 57.3, 3.3156822846490727e-08, 0.99999996684317716),
]


def test_r_pt_matches_r():
    """R's pt() through the incomplete beta of nmath/pt.c, both tails, within a few ulp."""
    from pwf._rcompat import r_pt
    for q, df, lower, upper in R_PT:
        assert r_pt(q, df) == pytest.approx(lower, rel=1e-14, abs=0), (q, df)
        assert r_pt(q, df, lower_tail=False) == pytest.approx(upper, rel=1e-14, abs=0), (q, df)
    q, df, lower, upper = (np.array(column) for column in zip(*R_PT))
    np.testing.assert_allclose(r_pt(q, df, lower_tail=False), upper, rtol=1e-14)
    # R: pt(c(-Inf, Inf, 0, NA), 3); pt(-Inf, 3, lower.tail = FALSE)
    np.testing.assert_array_equal(r_pt([-np.inf, np.inf, 0, np.nan], 3), [0, 1, 0.5, np.nan])
    assert r_pt(-np.inf, 3, lower_tail=False) == 1


R_PNF = [  # R 4.6.2: q = qf(0.05, df1, df2, lower.tail = FALSE), df1, df2, ncp, pf(q, df1, df2, ncp)
    # and pf(q, df1, df2, ncp, lower.tail = FALSE); the last case goes through pnchisq (df2 > 1e8)
    (3.3541308285291973, 2, 27, 4.5, 0.58219586898842624, 0.41780413101157376),
    (4.9646027437307128, 1, 10, 0.3, 0.92124798004610842, 0.078752019953891583),
    (2.6993925975521833, 3, 96, 12.7, 0.15347518751721606, 0.84652481248278399),
    (3.1588427192606447, 2, 57, 150, 4.7138273275820636e-22, 1),
    (2.3942489116038468, 4, 400, 0.0001, 0.94999515910767951, 0.05000484089232049),
    (5.317655071578713, 1, 8, 25, 0.0086495790595097159, 0.99135042094049031),
    (2.1031100000373408, 6, 2000, 40, 0.00049718806613654066, 0.99950281193386348),
    (3.3541308285291973, 2, 27, 0, 0.94999999999999996, 0.050000000000000044),
    (3.8414588206941258, 1, 1e9, 3, 0.59003188846240606, 0.40996811153759394),
]


def test_r_pnf_matches_r():
    """R's pf() with ncp sums nmath's pnbeta series until the error left is below 1e-9: pwf sums the
    same terms, with R's lbeta, and lands within 5e-15 of R's upper tails (the power of an F test),
    where scipy's ncf.sf was up to 2e-8 away; the lower tails are within scipy's betainc's 1e-15."""
    from pwf._rcompat import r_pnf
    q, df1, df2, ncp, lower, upper = (np.array(column, dtype=float) for column in zip(*R_PNF))
    np.testing.assert_allclose(r_pnf(q, df1, df2, ncp, lower_tail=False), upper, rtol=1e-14)
    np.testing.assert_allclose(r_pnf(q, df1, df2, ncp), lower, rtol=1e-14, atol=1e-15)
    # R: pf(c(0, Inf, NA), 2, 10, 1, lower.tail = FALSE) is 1, 0, NA without a warning;
    # pf(2, 2, 10, Inf) and pf(2, 0, 10, 1) are NaN with "NaNs produced"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(r_pnf([0, np.inf, np.nan], 2, 10, 1, lower_tail=False),
                                      [1, 0, np.nan])
    for arguments in [(2.0, 2, 10, np.inf), (2.0, 0, 10, 1.0)]:
        with pytest.warns(RuntimeWarning, match="NaNs produced"):
            assert np.isnan(r_pnf(*arguments))


def test_r_sum_and_r_mean_follow_r():
    """R 4.6.2: sum(c(0.1, 0.2, 0.3)) is 0.6 (a long double sum), sum(c(-Inf, 1)) and
    mean(c(-Inf, 1)) are -Inf, sum(c(Inf, -Inf)) and mean(c(NA, 1)) NaN, sum(c(-0, -0)) is +0."""
    from pwf._rcompat import r_mean, r_sum
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert r_sum([0.1, 0.2, 0.3]) == 0.6 and r_mean([0.1, 0.2, 0.3]) == 0.2
        assert r_sum([-np.inf, 1.0]) == -np.inf and r_mean([-np.inf, 1.0]) == -np.inf
        assert np.isnan(r_sum([np.inf, -np.inf])) and np.isnan(r_mean([np.nan, 1.0]))
        zero = r_sum([-0.0, -0.0])
    assert zero == 0 and not np.signbit(zero)


def test_r_qf_matches_r():
    """R's qf(), through qbeta as R, within a few ulp."""
    from pwf._rcompat import r_qf
    for p, df1, df2, lower, expected in R_QF:
        assert r_qf(p, df1, df2, lower_tail=lower) == pytest.approx(expected, rel=1e-15, abs=0), \
            (p, df1, df2)
    # R: qf(c(0, 1), 2, 3); qf(0.5, 0, 3)
    np.testing.assert_array_equal(r_qf([0, 1], 2, 3), [0, np.inf])
    with pytest.warns(RuntimeWarning, match="NaNs produced"):  # R warns too
        assert np.isnan(r_qf(0.5, 0, 3))
    with warnings.catch_warnings():  # R: qf(NA, 2, 3) is NA without a warning
        warnings.simplefilter("error")
        assert np.isnan(r_qf(np.nan, 2, 3))


@pytest.mark.parametrize("case", ["collinear", "empty_cell"])
@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning")
def test_r_lm_influence_of_an_aliased_model_matches_r(reference, load_data, case):
    """R's lm.influence on an aliased lm (age_bmi = age + bmi makes bmi NA; no smoker in the
    southwest makes smokeryes:regionsouthwest NA): hat values and sigma from the rank, and dfbeta
    columns only for the coefficients that are not NA (tests/reference/make_reference.R)."""
    import statsmodels.formula.api as smf
    from pwf._rcompat import r_lm_influence
    insurance = load_data("insurance")
    if case == "collinear":
        data = insurance.iloc[:40].copy()
        data["age_bmi"] = data["age"] + data["bmi"]
        fit = smf.ols("charges ~ age + age_bmi + bmi + children", data=data).fit()
    else:
        data = insurance.iloc[:60]
        data = data[~((data["smoker"] == "yes") & (data["region"] == "southwest"))]
        fit = smf.ols("charges ~ smoker * region", data=data).fit()
    influence = r_lm_influence(fit.model.exog, fit.resid.to_numpy())
    expected = reference(f"lm_influence_aliased_{case}")
    assert influence["rank"] == fit.model.exog.shape[1] - 1
    assert len(influence["kept"]) == expected.filter(like="dfbeta.").shape[1]
    for key, column in [("hat", "hatvalues"), ("sigma", "sigma"), ("rstandard", "rstandard"),
                        ("rstudent", "rstudent"), ("cooks", "cooks_distance"),
                        ("dffits", "dffits"), ("covratio", "covratio")]:
        np.testing.assert_allclose(influence[key], expected[column], rtol=1e-11, atol=1e-13,
                                   err_msg=column)
    dfbeta = expected.filter(like="dfbeta.").to_numpy()
    np.testing.assert_allclose(influence["dfbeta"], dfbeta, rtol=1e-11,
                               atol=1e-9 * np.abs(dfbeta).max())


def r_cov_expected(reference, case):
    """A matrix of tests/reference/r_cov_results.csv: R's values in hexadecimal, NaN for NA."""
    rows = reference("r_cov_results", keep_default_na=False)
    rows = rows[rows["case"] == case]
    values = [np.nan if value == "NA" else float.fromhex(value) for value in rows["value"]]
    return np.array(values).reshape((int(rows["nrow"].iloc[0]), -1), order="F")


R_COV_CASES = {  # case of r_cov_results: (x columns, y columns or None, use, cor)
    "cov_everything": (slice(None), None, "everything", False),
    "cor_everything": (slice(None), None, "everything", True),
    "cov_complete": (slice(None), None, "complete", False),
    "cor_complete": (slice(None), None, "complete", True),
    "cov_pairwise": (slice(None), None, "pairwise", False),
    "cor_pairwise": (slice(None), None, "pairwise", True),
    "cov_xy_complete": (slice(0, 2), slice(2, None), "complete", False),
    "cor_xy_complete": (slice(0, 2), slice(2, None), "complete", True),
    "cor_xy_pairwise": (slice(0, 2), slice(2, None), "pairwise", True),
}


@pytest.mark.parametrize("case", R_COV_CASES)
def test_r_cov_matches_r_to_the_last_bit(reference, case):
    """
    R's cov() and cor() (stats/src/cov.c): the same bits, also with NAs, ties, a constant column
    and a y matrix (MASS::mvrnorm's eigenvectors flip sign on a last-bit difference).
    """
    columns_x, columns_y, use, cor = R_COV_CASES[case]
    x = reference("r_cov_input").to_numpy(dtype=float)
    y = None if columns_y is None else x[:, columns_y]
    result = r_cov(x[:, columns_x], y, use=use, cor=cor)
    np.testing.assert_array_equal(result, r_cov_expected(reference, case))


@pytest.mark.parametrize("products, divisor, factor", [
    # R 4.6.2 with its reference BLAS: sprintf("%a", chol(products / divisor)), column by column
    ([[15, -10, -2, 6, 5], [-10, 21, -2, -1, 11], [-2, -2, 18, -13, -4], [6, -1, -13, 17, 5],
      [5, 11, -4, 5, 16]], 7,
     ["0x1.76bee17a3789dp+0", "-0x1.f3a92ca2f4b7cp-1", "0x1.6e52c3f2bc996p+0",
      "-0x1.8fba8a1bf6f96p-3", "-0x1.54c40f9467ffcp-2", "0x1.8e74a8f908747p+0",
      "0x1.2bcbe794f93bp-1", "0x1.32b0746bf733p-2", "-0x1.0e4378ee0107cp+0", "0x1.e0b36c910bbbep-1",
      "0x1.f3a92ca2f4b7cp-2", "0x1.6e52c3f2bc995p+0", "0x0p+0", "0x1.10ab24a39175ep-53",
      "0x1.6a09e667f3bcdp-26"]),
    ([[27, -6, -8, 11, 21], [-6, 19, 9, -6, 13], [-8, 9, 18, -1, 1], [11, -6, -1, 7, 5],
      [21, 13, 1, 5, 34]], 3, None),
])
def test_chol_of_a_singular_matrix_as_r(products, divisor, factor):
    """The fifth variable is the sum of the first two, so the last bits decide whether R's chol() stops:
    it factors the first matrix and stops for the second ("the leading minor of order 5 is not
    positive"). numpy decides both the other way."""
    result = r_chol(np.array(products) / divisor)
    if factor is None:
        assert result is None
        return
    assert [value.hex() for value in result.T[np.tril_indices(5)].tolist()] == [
        float.fromhex(value).hex() for value in factor]
    np.testing.assert_array_equal(np.tril(result, -1), 0)


def test_chol_reads_the_upper_triangle_and_refuses_nan_as_r():
    """R 4.6.2: chol(matrix(c(4, 99, 2, 5), 2)) is [2 1; 0 2]; chol() of a matrix with NaN stops."""
    np.testing.assert_array_equal(r_chol(np.array([[4.0, 2.0], [99.0, 5.0]])), [[2, 1], [0, 2]])
    assert r_chol(np.array([[1.0, np.nan], [np.nan, 1.0]])) is None


@pytest.mark.parametrize("arg, expected", [
    ("g", "greater"), ("t", "two.sided"), ("less", "less"), (None, "two.sided"),
    (["two.sided", "less", "greater"], "two.sided"), (["l"], "less"),
    ("", "'arg' should be one of “two.sided”, “less”, “greater”"),
    ("x", "'arg' should be one of “two.sided”, “less”, “greater”"),
    (["two.sided", "less"], "'arg' must be of length 1"),
])
def test_match_arg_as_r(arg, expected):
    """R: match.arg(arg, c("two.sided", "less", "greater")) gives these values and messages."""
    from pwf._rcompat import r_match_arg
    choices = ["two.sided", "less", "greater"]
    if expected in choices:
        assert r_match_arg(arg, choices) == expected
    else:
        with pytest.raises(ValueError) as error:
            r_match_arg(arg, choices)
        assert str(error.value) == expected


@pytest.mark.parametrize("value, expected", [
    # R 4.6.2: as.character(c(123456789012345678, 2^53 + 2, 3e9, 2147483648, 2147483647L, 1e+05))
    (123456789012345678, "123456789012345680"), (2 ** 53 + 2, "9007199254740994"),
    (3000000000, "3e+09"), (np.int64(-3000000000), "-3e+09"), (2147483648, "2147483648"),
    (1234567890123456789012, "1.23456789012346e+21"),
    (2147483647, "2147483647"), (100000, "100000"), (1e5, "1e+05"), (True, "TRUE"),
])
def test_r_label_writes_integers_beyond_r_integers_as_doubles(value, expected):
    """A Python int outside R's integer range is a double in R."""
    from pwf._rcompat import r_label
    assert r_label(value) == expected
