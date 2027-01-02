# -*- coding: utf-8 -*-
"""
Python port of R rwf::GLM_EFA.R: scree plots, loading tables and plots,
residual statistics and the EFA report (report_efa), plus the critical loading,
parallel analysis, item checks and factor reliability of 2026-12-20
(compute_critical_loading, compute_parallel_analysis, plot_parallel_analysis,
compute_item_checks, compute_factor_reliability).

Models come from fa() (also as _fit_efa), pwf's port of psych::fa with
its extraction methods (all but "minrank") and its common rotations (see
pwf._efa), which reproduces psych's loadings, communalities, eigenvalues,
fit statistics and regression factor scores, or from principal(), the port of
psych::principal; both take raw data or a correlation or covariance matrix, and
every function here takes either, as rwf's take psych's. Bartlett's test and KMO
follow psych::cortest.bartlett and psych::KMO. Attribute names with dots in R
(model$e.values, model$fit.off) use underscores (e_values, fit_off).
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
from types import SimpleNamespace
import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
from scipy import special, stats
from plotnine import (
    ggplot, aes, geom_hline, geom_line, geom_point, geom_tile, geom_text, geom_bar,
    theme, scale_x_continuous, scale_color_manual, labs, annotate,
    element_blank, element_text, coord_flip, facet_wrap, lims,
)

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import gg_linewidth, gg_point, theme_bw
except ImportError:
    from _rcompat import gg_linewidth, gg_point, theme_bw

try:
    from ._efa import (fa, principal, fa_values, is_matrix_input, is_correlation, score_adequacy, critical_loading as _critical_loading,
                       model_loadings as _model_loadings, _CRITICAL_SAMPLES, _CRITICAL_LOADINGS)
    from ._rcompat import (_sort_key, gg_text_size, r_label, r_make_names, r_make_unique, r_round,
                           r_scale_fill_gradient2)
    from .functions_plot import _show_plot, plot_multiplot, report_pdf
    from .functions_strings import str_proper, call_to_string
    from .explore_assumptions import plot_histogram
except ImportError:
    from _efa import (fa, principal, fa_values, is_matrix_input, is_correlation, score_adequacy, critical_loading as _critical_loading,
                      model_loadings as _model_loadings, _CRITICAL_SAMPLES, _CRITICAL_LOADINGS)
    from _rcompat import (_sort_key, gg_text_size, r_label, r_make_names, r_make_unique, r_round,
                          r_scale_fill_gradient2)
    from functions_plot import _show_plot, plot_multiplot, report_pdf
    from functions_strings import str_proper, call_to_string
    from explore_assumptions import plot_histogram

try:  # psych::fa.parallel's random eigenvalues with R's random numbers
    from . import _fa_parallel
except ImportError:
    import _fa_parallel
##########################################################################################
# FIT EFA (internal helper, R psych::fa-like model wrapper)
##########################################################################################
def _fit_efa(df, n_factors, rotation="oblimin", method="minres", **kwargs):
    """
    Fit an exploratory factor analysis, as psych::fa(df, nfactors, rotate,
    fm) (rwf's functions take a psych::fa model). A thin wrapper around
    pwf's psych-compatible engine, fa(); kept for code that calls it.

    Parameters:
    df (pandas.DataFrame): Raw data; correlations are pairwise.
    n_factors (int): Number of factors.
    rotation (str, optional): Any rotation of fa(); "oblimin" by default.
    method (str, optional): Any extraction method of fa(); "minres" by
        default (psych's default).
    **kwargs: Other arguments of fa() (oblique_scores, min_err, max_iter, ...).

    Returns:
    FAResult: The fitted model (see fa()).

    Examples:
    >>> model = _fit_efa(df_ocean[["E1", "E2", "E3", "E4", "E5"]], n_factors=1)
    >>> model = _fit_efa(df_ocean[["E1", "E2", "N1", "N2"]], n_factors=2, rotation="varimax", method="pa")
    """
    return fa(df, nfactors=n_factors, rotate=rotation, fm=method, **kwargs)
##########################################################################################
# PLOT SCREE
##########################################################################################
def plot_scree(df=None, base_size=15, title="", color=("#5F2C91", "#5E912C"), correlation=None):
    """
    Scree plot showing eigenvalues of the correlation matrix, with the
    Kaiser (eigenvalue > 1) and Jolliffe (eigenvalue > 0.7) extraction
    criteria annotated.

    Parameters:
    df (pandas.DataFrame): Numeric data to compute the correlation matrix
        from (pairwise complete observations); a text column fails, as R's
        cor(). True/False columns count as 1/0. Not needed when correlation is given.
    base_size (int, optional): Base font size. Defaults to 15.
    title (str, optional): Appended to the plot title. Defaults to "".
    color (tuple, optional): (Kaiser line color, Jolliffe line color).
    correlation (array-like, optional): Correlation matrix to use instead of the Pearson correlations
        of df, such as model.r of a model.

    Returns:
    plotnine.ggplot

    Examples:
    >>> plot_scree(df=df_insurance.select_dtypes("number"), title="")
    """
    if correlation is None:
        text = [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        if text:  # R's cor(): "'x' must be numeric"
            raise ValueError(f"'x' must be numeric: {', '.join(text)} is not")
        correlation = df.astype(float).corr(method='pearson')
    eigenvalues = np.sort(np.linalg.eigvalsh(np.asarray(correlation, dtype=float)))[::-1]
    eigenvalues_df = pd.DataFrame({'x': np.arange(1, len(eigenvalues) + 1), 'eigenvalues': eigenvalues})

    kaiser = int(np.sum(eigenvalues > 1))
    jolliffe = int(np.sum(eigenvalues > 0.7))

    return (ggplot(eigenvalues_df, aes(x='x', y='eigenvalues'))
            # ggplot2 4: line widths and the stroke from the theme; R's size is not in points
            + geom_hline(yintercept=1, color=color[0], size=gg_linewidth(base_size / 22))
            + geom_hline(yintercept=0.7, color=color[1], size=gg_linewidth(base_size / 22))
            + geom_line(color=color[0], size=gg_linewidth(base_size / 22))
            + geom_point(color=color[0], **gg_point(base_size, size=base_size / 4))
            + scale_x_continuous(breaks=eigenvalues_df['x'].tolist())
            + theme_bw(base_size=base_size)
            + labs(x="index", y="Eigenvalue", title=f"Scree plot {title}")
            + annotate("text", x=eigenvalues_df['x'].max(), y=eigenvalues_df['eigenvalues'].max(),
                       label=f"Top line: Kaiser criterion:{kaiser}\nBottom line: Jolliffe criterion:{jolliffe}",
                       ha='right', va='top', size=gg_text_size(base_size / 4))
            + theme(legend_title=element_blank(), legend_position='bottom', axis_title_x=element_blank()))
##########################################################################################
# CRITICAL LOADING
##########################################################################################
def compute_critical_loading(n):
    """
    Smallest factor loading that is significant for a sample size, from the table of Hair et al. (2010):
    the row of the largest tabled sample size (50, 60, ..., 350) that n reaches, .75 below 50 cases
    and .30 from 350 cases (port of rwf::compute_critical_loading).

    Parameters:
    n (int or float or array-like): Sample size, one or more.

    Returns:
    numpy.ndarray: The critical loading of each sample size; NaN when the sample size is missing.

    Examples:
    >>> compute_critical_loading(n=[32, 96, 100, 349, 2800])
    """
    return _critical_loading(n)  # one copy of the rule, in _efa.py
##########################################################################################
# FACTOR PATTERN STRUCTURE MATRIX
##########################################################################################
# the table of compute_critical_loading(), from the arrays of _efa that apply it (the numbers exist once)
_LOADING_CRITICAL = pd.DataFrame({
    'sample': _CRITICAL_SAMPLES.astype(int),
    'critical_loading': _CRITICAL_LOADINGS,
})


def model_loadings(model, cut=None, matrix_type="pattern", sort=True):
    """
    Pattern and/or structure loadings rounded to 2 decimals, sorted like
    psych::fa.sort, with loadings below cut blanked (port of
    rwf::model_loadings).

    Parameters:
    model (FAResult): A model from fa() / _fit_efa() or principal().
    cut (float, optional): Smallest absolute loading shown. By default the
        critical loading for the sample size (Hair et al., 2010: the row of the largest tabled
        sample size the data reach, see compute_critical_loading()), as rwf; a model without a number
        of cases (a matrix given to fa() without n_obs) stops with "the model has no number of
        observations: give cut".
    matrix_type (str, optional): "pattern" (default), "structure" or "all".
    sort (bool, optional): Sort the items. Defaults to True.

    Returns:
    pandas.DataFrame: Columns Matrix, variable and one per factor. As in rwf, the loadings are numbers
    (rounded to 2 decimals) and those below the cut are NaN (R's NA), so the factor columns stay float.

    Examples:
    rwf's example uses R's mtcars, which pwf does not ship; this one uses ten items of df_ocean
    (E1-E5 and N1-N5).

    >>> items = df_ocean[[f"{s}{i}" for s in "EN" for i in range(1, 6)]]
    >>> model = fa(items, nfactors=2, rotate="oblimin", fm="pa", oblique_scores=True)
    >>> model_loadings(model=model, cut=None, matrix_type="pattern")
    >>> model_loadings(model=model, cut=0.4, matrix_type="structure")
    >>> model_loadings(model=model, cut=0.4, matrix_type="all", sort=False)
    """
    return _model_loadings(model, cut=cut, matrix_type=matrix_type, sort=sort)
##########################################################################################
# LOADINGS PLOT STACKED WITH CORRELATION
##########################################################################################
def plot_loadings(model, matrix_type=None, title="", base_size=10,
                   color=("#5E912C", "white", "#5F2C91"), sort=True, print_plot=True):
    """
    Plot factor loadings as a stacked bar chart alongside the variable
    correlation matrix heatmap, plus a per-factor faceted loading bar plot.

    Parameters:
    model: An EFA model from fa() / _fit_efa() or principal().
    matrix_type (str): "pattern" or "structure" (required).
    title (str, optional): Appended to the faceted plot's title. Defaults to "".
    base_size (int, optional): Base font size. Defaults to 10.
    color (tuple, optional): (low, mid, high) fill colors: negative loadings and correlations are the first
        color, positive ones the last. Defaults to ("#5E912C", "white", "#5F2C91").
    sort (bool, optional): Sort loadings by dominant factor. Defaults to True.
    print_plot (bool, optional): Show the plots (rwf prints them). Defaults to True; the plots are
        returned either way.

    Returns:
    dict: {'correlation_loadings': list of matplotlib Figures (via
    plot_multiplot: correlation heatmap + stacked loadings side by
    side), 'plot_barplot': plotnine.ggplot (per-factor faceted bars)}.

    Examples:
    >>> model = _fit_efa(df_insurance.select_dtypes("number"), n_factors=2)
    >>> plot_loadings(model=model, matrix_type="pattern")
    """
    if matrix_type is None:
        raise ValueError("specify matrix_type either pattern or structure")

    load = model_loadings(model, cut=0, matrix_type=matrix_type, sort=sort)
    if not sort:  # rwf: load[order(row.names(load)), order(names(load))]
        load = load.iloc[sorted(range(len(load)), key=lambda i: _sort_key(load['variable'].iloc[i]))]
        load = load[sorted(load.columns, key=_sort_key)]
    factor_names = [c for c in load.columns if c not in ("Matrix", "variable")]
    # rwf's variable columns are text, which ggplot puts in alphabetical order on every axis (sort only
    # changes the order of the data)
    variable_order = sorted(load['variable'], key=_sort_key)

    # rwf: data.frame(model$r, variable = row.names(model$r)) (make.names on the columns), rows and columns
    # sorted by name
    correlation_matrix = model.r.copy()
    correlation_matrix.columns = r_make_names(correlation_matrix.columns)
    correlation_matrix = correlation_matrix.loc[sorted(correlation_matrix.index, key=_sort_key),
                                                sorted(correlation_matrix.columns, key=_sort_key)]
    relation_order = list(correlation_matrix.columns)
    correlation_matrix.insert(0, 'variable', correlation_matrix.index)

    loadings_long = load.melt(id_vars='variable', value_vars=factor_names, var_name='Factor', value_name='Loading')
    loadings_long['Loading'] = pd.to_numeric(loadings_long['Loading'], errors='coerce')
    loadings_long['AbsLoading'] = loadings_long['Loading'].abs()
    loadings_long['variable'] = pd.Categorical(loadings_long['variable'], categories=variable_order, ordered=True)
    loadings_long['Factor'] = pd.Categorical(loadings_long['Factor'], categories=factor_names)  # melt's factor

    correlations_long = correlation_matrix.melt(id_vars='variable', var_name='Relation', value_name='Correlation')
    correlations_long['CorrelationRounded'] = correlations_long['Correlation'].map(lambda v: r_round(v, 2))
    # ggplot2 writes the numeric label with as.character(): 1 and 0.5, not 1.0 and 0.50
    correlations_long['label'] = correlations_long['CorrelationRounded'].map(r_label)
    correlations_long['variable'] = pd.Categorical(correlations_long['variable'], categories=variable_order, ordered=True)
    correlations_long['Relation'] = pd.Categorical(correlations_long['Relation'], categories=relation_order)

    correlation_plot = (ggplot(correlations_long, aes('Relation', 'variable', fill='Correlation'))
                         + geom_tile()
                         + r_scale_fill_gradient2(low=color[0], mid=color[1], high=color[2], midpoint=0)
                         + geom_text(aes(label='label'), size=gg_text_size(base_size / 4))
                         + labs(y="Loading", title="Correlation Matrix")
                         + theme_bw(base_size=base_size)
                         + theme(axis_title_x=element_blank(), axis_title_y=element_blank(),
                                 axis_text_x=element_text(color="white"), legend_position="none"))

    stacked_loadings = (ggplot(loadings_long, aes('variable', 'AbsLoading', fill='Factor'))
                         + geom_bar(stat="identity")
                         + coord_flip()
                         + labs(y="Loading",
                                title=f"{str_proper(matrix_type)} Matrix: absolute loadings, stacked across factors")
                         + theme_bw(base_size=base_size)
                         + theme(axis_title_y=element_blank(), axis_title_x=element_blank(),
                                 axis_ticks_y=element_blank(), axis_text_y=element_blank()))

    plot_barplot = (ggplot(loadings_long, aes('variable', 'AbsLoading', fill='Loading'))
                    + facet_wrap('~Factor', nrow=1)
                    + geom_bar(stat="identity")
                    # rwf: scale_fill_gradient2(high = color[3], mid = color[2], low = color[1]): positive loadings
                    # take the last color (purple), negative ones the first (green)
                    + r_scale_fill_gradient2(name="Loading", high=color[2], mid=color[1], low=color[0],
                                             midpoint=0)
                    + coord_flip()
                    + labs(y="Loading", x="", title=f"{str_proper(matrix_type)} Matrix {title}")
                    + theme_bw(base_size=base_size)
                    # loadings above 1 (Heywood cases) stretch the axis instead of being dropped
                    + lims(y=(0, max(1, float(loadings_long['AbsLoading'].max())))))

    correlation_loadings = plot_multiplot(correlation_plot, stacked_loadings, cols=2)
    if print_plot:
        for plot in [*correlation_loadings, plot_barplot]:
            _show_plot(plot)
    else:  # a notebook shows the figures that are open at the end of a cell
        for page in correlation_loadings:
            plt.close(page)
    return {'correlation_loadings': correlation_loadings, 'plot_barplot': plot_barplot}
##########################################################################################
# EFA OBSERVED AND EXPECTED CORRELATION MATRIX RESIDUALS
##########################################################################################
def compute_residual_stats(model, data=None):
    """
    Root Mean Squared Residual, count and proportion of large
    (>0.05) absolute residuals. Accepts an EFA model, or two
    correlation/covariance matrices to compare directly.

    Parameters:
    model: An EFA model from _fit_efa (uses model.residual), or a
        correlation/covariance matrix if `data` is given.
    data (array-like, optional): A second matrix to subtract from
        `model` directly (residuals = model - data), instead of using
        a fitted EFA model's own residual matrix. As rwf, every element
        of model - data counts then (both triangles and the diagonal),
        and the proportion divides by its number of rows.

    Returns:
    pandas.DataFrame: 3 rows (RMSR, count, proportion), with 'value',
    'critical', and 'formula' columns.

    Examples:
    >>> model = _fit_efa(df_insurance.select_dtypes("number"), n_factors=2)
    >>> compute_residual_stats(model)
    """
    if data is not None:
        residuals = np.atleast_2d(np.asarray(model, dtype=float) - np.asarray(data, dtype=float))
    else:  # the upper triangle as a one-column matrix
        residual_matrix = model.residual.to_numpy()
        residuals = residual_matrix[np.triu_indices_from(residual_matrix, k=1)][:, None]

    large_residuals = np.abs(residuals) > 0.05
    n_large = int(large_residuals.sum())
    prop_large = n_large / residuals.shape[0]  # R: nrow(residuals)
    rmsr = float(np.sqrt(np.mean(residuals ** 2)))

    return pd.DataFrame({
        'residual_statistics': ["Root Mean Squared Residual", "Number of absolute residuals > 0.05",
                                 "Proportion of absolute residuals > 0.05"],
        'value': [rmsr, n_large, prop_large],
        'critical': [np.nan, np.nan, 0.5],
        'formula': ["sqrt(mean(residuals^2))", "abs(residuals)>0.05", "numberLargeResiduals/nrow(residuals)"],
    })
##########################################################################################
# PARALLEL ANALYSIS
##########################################################################################
def compute_parallel_analysis(model, n_obs=None, n_iter=20):
    """
    Compares the eigenvalues of the correlation matrix of an EFA model with those of random data of
    the same size, to suggest how many factors and components to keep (port of
    rwf::compute_parallel_analysis, which calls psych::fa.parallel on model$r).

    The random data come from R's random numbers: after pwf.set_seed(s) the random eigenvalues
    equal rwf's after set.seed(s) with options(mc.cores = 1), generator state afterwards included,
    under Mersenne-Twister or L'Ecuyer-CMRG. pwf runs the data sets serially; with R's default
    mc.cores (2) and Mersenne-Twister, psych's forked workers seed themselves, so R cannot repeat
    its own results. With L'Ecuyer-CMRG and mc.cores 2, R splits the data sets over two streams
    and gives other (repeatable) numbers than pwf's serial run.

    Parameters:
    model (FAResult): A model from fa() / _fit_efa().
    n_obs (int, optional): Number of cases the correlations come from. Defaults to model.n_obs.
    n_iter (int, optional): Number of random data sets. Defaults to 20.

    Returns:
    dict: eigenvalues (DataFrame: number, fa_observed, fa_random, pc_observed, pc_random; the random
    ones are the 95th percentile), factors and components (the suggested numbers; NaN when the data
    beat the random data throughout), and fm (the extraction method of the factor eigenvalues:
    the model's, minres when psych cannot use it).

    Examples:
    rwf's example uses R's mtcars, which pwf does not ship; this one uses ten items of df_ocean
    (E1-E5 and N1-N5).

    >>> items = df_ocean[[f"{s}{i}" for s in "EN" for i in range(1, 6)]]
    >>> model = fa(items, nfactors=2, rotate="oblimin", fm="minres")
    >>> from pwf import set_seed
    >>> set_seed(1)
    >>> compute_parallel_analysis(model=model)
    """
    if n_obs is None:
        n_obs = getattr(model, "n_obs", None)
    if n_obs is None or pd.isna(n_obs):
        raise ValueError("the model has no number of observations: give n_obs")
    fm = model.fm if getattr(model, "fm", None) in ("minres", "uls", "ols", "wls", "gls", "pa", "ml", "minchi",
                                                    "minrank", "old.min") else "minres"
    observed = model.r.to_numpy(dtype=float)
    n_variables = observed.shape[0]
    pc_observed = np.linalg.eigvalsh(observed)[::-1]
    fa_observed = fa_values(r=observed, fm=fm, nfactors=1, smc=True)
    # psych::fa.parallel's values: a row per data set, components' eigenvalues, then factors'
    values = _fa_parallel.parallel_values(n_obs, n_variables, fm=fm, n_iter=n_iter)
    pc_random = values[:, :n_variables]
    fa_random = values[:, n_variables:]
    pc_limit = np.quantile(pc_random, .95, axis=0)
    fa_limit = np.quantile(fa_random, .95, axis=0)
    eigenvalues = pd.DataFrame({
        'number': np.arange(1, n_variables + 1),
        'fa_observed': fa_observed,
        'fa_random': fa_limit,
        'pc_observed': pc_observed,
        'pc_random': pc_limit,
    })

    def leading(observed_values, limit):  # R: which(!(x > limit))[1] - 1
        failed = np.flatnonzero(~(observed_values > limit))
        return int(failed[0]) if len(failed) else np.nan

    return {'eigenvalues': eigenvalues, 'factors': leading(fa_observed, fa_limit),
            'components': leading(pc_observed, pc_limit), 'fm': fm}
##########################################################################################
# PLOT PARALLEL ANALYSIS
##########################################################################################
def plot_parallel_analysis(parallel_analysis, base_size=10, title="", color=("#5F2C91", "#5E912C")):
    """
    Plots the eigenvalues of the data and of random data from a parallel analysis, for factors and
    components (port of rwf::plot_parallel_analysis).

    Parameters:
    parallel_analysis (dict): Result of compute_parallel_analysis().
    base_size (int, optional): Base font size. Defaults to 10.
    title (str, optional): Appended to the plot title. Defaults to "".
    color (tuple, optional): Colors of the factors and the components.

    Returns:
    plotnine.ggplot

    Examples:
    rwf's example uses R's mtcars, which pwf does not ship; this one uses ten items of df_ocean
    (E1-E5 and N1-N5).

    >>> items = df_ocean[[f"{s}{i}" for s in "EN" for i in range(1, 6)]]
    >>> model = fa(items, nfactors=2, rotate="oblimin", fm="minres")
    >>> parallel_analysis = compute_parallel_analysis(model=model)
    >>> plot_parallel_analysis(parallel_analysis=parallel_analysis)
    """
    eigenvalues = parallel_analysis['eigenvalues']
    rows = len(eigenvalues)
    long = pd.DataFrame({
        'number': np.tile(eigenvalues['number'].to_numpy(), 4),
        'eigenvalue': np.concatenate([eigenvalues['fa_observed'], eigenvalues['fa_random'],
                                      eigenvalues['pc_observed'], eigenvalues['pc_random']]),
        'solution': np.repeat(["factors", "components"], 2 * rows),
        'series': np.tile(np.repeat(["data", "random data (95th percentile)"], rows), 2),
    })

    def number(value):  # R's paste() writes NA for a missing number
        return "NA" if pd.isna(value) else str(int(value))

    return (ggplot(long, aes(x='number', y='eigenvalue', color='solution', linetype='series'))
            + geom_line(size=gg_linewidth(base_size / 22))  # ggplot2 4: sizes from the theme
            + geom_point(**gg_point(base_size, size=base_size / 8))
            + scale_x_continuous(breaks=eigenvalues['number'].tolist())
            + scale_color_manual(values={'factors': color[0], 'components': color[1]})
            + labs(x="factor or component", y="eigenvalue", title=f"Parallel analysis {title}",
                   subtitle=f"suggests {number(parallel_analysis['factors'])} factors and "
                            f"{number(parallel_analysis['components'])} components")
            + theme_bw(base_size=base_size)
            + theme(legend_position='bottom', legend_title=element_blank()))
##########################################################################################
# ITEM CHECKS
##########################################################################################
def compute_item_checks(model, cut=None, residual_cut=0.05):
    """
    Flags the items of an EFA model that are Heywood cases or that load on several factors or on none,
    and lists the item pairs with large residual correlations (port of rwf::compute_item_checks).

    Parameters:
    model (FAResult): A model from fa() / _fit_efa().
    cut (float, optional): Smallest absolute pattern loading that counts as salient. By default the
        critical loading of Hair et al. (2010) for the sample size (see compute_critical_loading()).
    residual_cut (float, optional): Smallest absolute residual correlation of the pairs listed.
        Defaults to 0.05.

    Returns:
    dict: items (DataFrame indexed by item: primary_factor, primary_loading, secondary_factor,
    secondary_loading, salient_loadings, cross_loading, no_salient_loading, communality, heywood,
    largest_residual, largest_residual_with), residual_pairs (DataFrame: item_1, item_2, observed,
    reproduced, residual; absolute residual above residual_cut, largest first) and cut (the salient
    loading cut used).

    Examples:
    rwf's example uses the 25 items of psych::bfi, which pwf does not ship; this one uses the
    same kind of items from df_ocean (A1-A5, C1-C5, E1-E5, N1-N5 and O1-O5, in bfi's order).

    >>> items = df_ocean[[f"{s}{i}" for s in "ACENO" for i in range(1, 6)]]
    >>> model = fa(items, nfactors=5, rotate="oblimin", fm="minres")
    >>> compute_item_checks(model=model)
    >>> compute_item_checks(model=model, cut=0.4, residual_cut=0.1)
    """
    if cut is None:
        if getattr(model, "n_obs", None) is None or pd.isna(model.n_obs):
            raise ValueError("the model has no number of observations: give cut")
        cut = float(compute_critical_loading(n=model.n_obs)[0])
    loadings = model.loadings.to_numpy(dtype=float)
    factors = np.array(model.loadings.columns, dtype=object)
    observed = model.r.to_numpy(dtype=float)
    residual = model.residual.to_numpy(dtype=float).copy()
    np.fill_diagonal(residual, np.nan)
    names = np.array(model.loadings.index, dtype=object)
    rows = np.arange(loadings.shape[0])
    ranked = np.argsort(-np.abs(loadings), axis=1, kind="stable")  # R's order(decreasing = TRUE) keeps ties
    primary = ranked[:, 0]
    largest = np.nanargmax(np.abs(residual), axis=1)
    has_secondary = loadings.shape[1] > 1  # with one factor R's ranked[2] is NA
    secondary = ranked[:, 1] if has_secondary else None
    salient_loadings = (np.abs(loadings) >= cut).sum(axis=1)
    communality = model.communality.to_numpy(dtype=float)
    items = pd.DataFrame({
        'primary_factor': factors[primary],
        'primary_loading': loadings[rows, primary],
        'secondary_factor': factors[secondary] if has_secondary else np.full(len(rows), np.nan, dtype=object),
        'secondary_loading': loadings[rows, secondary] if has_secondary else np.full(len(rows), np.nan),
        'salient_loadings': salient_loadings,
        'cross_loading': salient_loadings > 1,
        'no_salient_loading': salient_loadings == 0,
        'communality': communality,
        'heywood': communality >= .995,
        'largest_residual': residual[rows, largest],
        'largest_residual_with': names[largest],
    }, index=names)
    # R's which(upper.tri(), arr.ind = TRUE) runs down the columns
    row_index, columns = np.triu_indices_from(residual, k=1)
    order = np.lexsort((row_index, columns))
    row_index, columns = row_index[order], columns[order]
    residual_pairs = pd.DataFrame({
        'item_1': names[row_index],
        'item_2': names[columns],
        'observed': observed[row_index, columns],
        'reproduced': observed[row_index, columns] - residual[row_index, columns],
        'residual': residual[row_index, columns],
    })
    residual_pairs = residual_pairs[residual_pairs['residual'].abs() > residual_cut]
    residual_pairs = residual_pairs.iloc[np.argsort(-residual_pairs['residual'].abs().to_numpy(),
                                                    kind="stable")].reset_index(drop=True)
    return {'items': items, 'residual_pairs': residual_pairs, 'cut': cut}
##########################################################################################
# FACTOR RELIABILITY
##########################################################################################
def compute_factor_reliability(model, cut=None):
    """
    Standardized alpha and omega of the items that load saliently on each factor of an EFA model
    (port of rwf::compute_factor_reliability). Each item goes to the factor of its largest absolute
    pattern loading when that loading reaches cut, and items with negative loadings are reversed.
    Omega is (sum |loading|)^2 / 1'R1, the share of the variance of the items' sum due to this factor
    alone, from the pattern loadings of the whole model. It is not McDonald's omega total: with
    correlated factors or cross-loadings it can fall below alpha.

    Parameters:
    model (FAResult): A model from fa() / _fit_efa().
    cut (float, optional): Smallest absolute pattern loading that assigns an item to its factor. By
        default the critical loading for the sample size (see compute_critical_loading()).

    Returns:
    pandas.DataFrame: One row per factor: factor, items (the number of items assigned to it), alpha,
    omega (both NaN for fewer than 2 items) and item_names (the items, joined with ", ").

    Examples:
    rwf's example uses the 25 items of psych::bfi, which pwf does not ship; this one uses the
    same kind of items from df_ocean (A1-A5, C1-C5, E1-E5, N1-N5 and O1-O5, in bfi's order).

    >>> items = df_ocean[[f"{s}{i}" for s in "ACENO" for i in range(1, 6)]]
    >>> model = fa(items, nfactors=5, rotate="oblimin", fm="minres")
    >>> compute_factor_reliability(model=model)
    >>> compute_factor_reliability(model=model, cut=0.4)
    """
    checks = compute_item_checks(model=model, cut=cut)['items']
    loadings = model.loadings
    observed = model.r
    assigned = (checks['salient_loadings'] > 0).to_numpy()
    rows = []
    for factor_name in loadings.columns:
        items = list(checks.index[assigned & (checks['primary_factor'] == factor_name).to_numpy()])
        k = len(items)
        alpha = omega = np.nan
        if k > 1:
            lambda_ = loadings.loc[items, factor_name].to_numpy(dtype=float)
            reflect = np.sign(lambda_)
            total = float(np.sum(observed.loc[items, items].to_numpy(dtype=float) * np.outer(reflect, reflect)))
            alpha = k / (k - 1) * (1 - k / total)
            omega = float(np.sum(np.abs(lambda_)) ** 2 / total)
        rows.append({'factor': factor_name, 'items': k, 'alpha': alpha, 'omega': omega,
                     'item_names': ", ".join(items)})
    return pd.DataFrame(rows)
##########################################################################################
# REPORT EFA
##########################################################################################
def _chi2_upper_tail(x, df):
    """
    pchisq(x, df, lower.tail = FALSE), also where scipy's sf underflows to 0.

    R returns denormal numbers (1.7e-313) for the very small p values of large
    correlation matrices; the tail is then built in log space from the
    continued fraction of the upper incomplete gamma function.
    """
    value = stats.chi2.sf(x, df)
    if value > 1e-290 or x <= df:
        return value
    a, z = df / 2, x / 2
    tiny = 1e-300
    b = z + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            break
    return float(np.exp(-z + a * np.log(z) - special.gammaln(a) + np.log(h)))


def _bartlett_sphericity(r, n):
    """psych::cortest.bartlett(R, n)."""
    p = r.shape[0]
    statistic = -np.log(np.linalg.det(r)) * (n - 1 - (2 * p + 5) / 6)
    df = p * (p - 1) / 2
    return statistic, df, _chi2_upper_tail(statistic, df)


def _kmo(r):
    """psych::KMO(r): overall and per item measures of sampling adequacy."""
    q = np.linalg.inv(r)
    d = 1 / np.sqrt(np.diag(q))
    partial = q * np.outer(d, d)
    np.fill_diagonal(partial, 0)
    off = r.copy()
    np.fill_diagonal(off, 0)
    msa = np.sum(off ** 2) / (np.sum(off ** 2) + np.sum(partial ** 2))
    msa_items = (off ** 2).sum(axis=0) / ((off ** 2).sum(axis=0) + (partial ** 2).sum(axis=0))
    return msa, msa_items


_INSTRUCTION_KAISER = ('Eigenvalues: the variance that each principal component explains. '
                       "Kaiser's criterion keeps the components above 1; it is accurate for fewer "
                       'than 30 variables with communalities above .7, or when the sample size '
                       'exceeds 250 and the average communality is above .6')
_INSTRUCTION_RESIDUALS = ('The histogram of the residuals (plot_residual_histogram) may show '
                          'outliers or a bad model fit, and items that may have to be removed')
_INSTRUCTION_COMMUNALITIES = ('h2: communality, the proportion of common variance within a '
                              'variable: the share of its variance that the common factors '
                              'explain')
_INSTRUCTION_LOADINGS = ("Pattern loadings: the unique effect of each factor on the item, with the other factors held "
                         "constant (regression weights). Use them to assign items to factors.\nStructure loadings: the "
                         "correlation between each item and each factor (pattern loadings multiplied by the factor "
                         "correlations).\nBoth come after rotation. With uncorrelated factors (e.g. varimax) they are "
                         "identical.")
_TITLE_FACTOR_CORRELATIONS = ("correlations between the factors (Phi) after the oblique rotation. Read the pattern "
                              "loadings with them: the higher the correlations, the more the pattern and structure "
                              "loadings differ. Correlations below .32 (less than 10% shared variance) suggest that an "
                              "orthogonal rotation would do (Tabachnick & Fidell, 2013); correlations above .85 "
                              "suggest that two factors may not be distinct (Kline, 2016)")


def _title_weights(model):
    method = getattr(model, "method", None)  # rwf: model$method (NULL for principal())
    method = "principal components" if method is None else method
    return (f"factor score weights that turn the standardized items into factor score estimates (psych's {method} "
            "method; with oblique.scores = TRUE they come from the pattern loadings instead of the structure "
            "loadings)")


def _r_number(value):
    """as.character() of a number: 100 -> "100", 0.3 -> "0.3"."""
    return f"{value:.15g}"


_EFA_COMMENTS = {'r': {'type': 'observed correlations: the correlation matrix the model analyzed (Pearson, unless the call in the '
               'call sheet sets cor)\n'
               'reproduced correlations: correlations implied by the factor model; the diagonal holds the '
               'communalities\n'
               'residual correlations: observed minus reproduced correlations; the diagonal holds the uniquenesses. '
               'Small residuals mean the model reproduces the data well'},
 'residual_stats': {'residual_statistics': 'summaries of the residual correlations above the diagonal (observed '
                                           'minus reproduced correlations)',
                    'value': 'value of the statistic',
                    'critical': 'critical value: if more than half of the absolute residuals are above 0.05, the '
                                'model may not fit well',
                    'formula': 'how the statistic is computed'},
 'residual_pairs': {'item_1': 'first item of the pair',
                    'item_2': 'second item of the pair',
                    'observed': 'observed correlation of the pair',
                    'reproduced': 'correlation of the pair reproduced by the factor model',
                    'residual': 'residual correlation: observed minus reproduced. Absolute values above .10 are '
                                'highlighted, red when positive and purple when negative: the pair shares variance '
                                'that the factors do not explain, for example through similar wording or content '
                                '(Kline, 2016). A positive residual means the two items correlate more than the '
                                'model implies'},
 'fit_index': {'n': 'number of cases (rows) the model was fitted to; the model chi square, RMSEA, TLI, CFI, BIC and '
                    'SABIC use it. With missing data, the empirical chi square weights each residual by its number '
                    'of pairwise observations, and RMS, CRMS, EBIC and ESABIC use the harmonic mean of the pairwise '
                    'counts',
               'x_squared[model]': 'chi square test of the model: (N - 1 - (2p + 5) / 6 - 2k / 3) * F, where F is '
                                   'the maximum likelihood fitting function, p the number of items and k the number '
                                   'of factors. It tests whether the model reproduces the correlations exactly',
               'df[model]': 'degrees of freedom of the model: p(p - 1) / 2 - pk + k(k - 1) / 2',
               'p[model]': 'p value of the chi square test of the model: p < .05 means that the model does not '
                           'reproduce the correlations exactly. With large samples even trivial misfit is '
                           'significant, so read it with RMSEA, TLI and CFI',
               'RMSEA': 'root mean square error of approximation, from the model chi square. Below .05 suggests a '
                        'close fit, below .08 an acceptable fit (Browne & Cudeck, 1993)',
               'lower': 'lower bound of the RMSEA confidence interval',
               'upper': 'upper bound of the RMSEA confidence interval',
               'confidence': 'confidence level of the RMSEA interval',
               'RMS': 'root mean square residual: the square root of the mean squared residual correlation above the '
                      'diagonal. Unlike RMSEA, it assumes no normality',
               'CRMS': 'RMS corrected for degrees of freedom: the sum of squared residuals is divided by the degrees '
                       'of freedom instead of the number of correlations, which penalizes models with more factors',
               'TLI': 'Tucker-Lewis index, also called the non-normed fit index. Above .95 suggests a good fit (Hu & '
                      'Bentler, 1999)',
               'CFI': 'comparative fit index: how much better the model fits than a model of uncorrelated items. '
                      'Above .95 suggests a good fit (Hu & Bentler, 1999)',
               'BIC': 'Bayesian information criterion: chi square - df * log(N), from the model chi square. Lower is '
                      'better; compare models fitted to the same data',
               'SABIC': 'sample size adjusted BIC: chi square - df * log((N + 2) / 24). Lower is better',
               'EBIC': 'empirical BIC: chi square - df * log(N), from the empirical chi square (N times the sum of '
                       'squared residual correlations), which assumes no normality. Lower is better',
               'ESABIC': 'empirical sample size adjusted BIC: empirical chi square - df * log((N + 2) / 24). Lower '
                         'is better',
               'fit': 'how well the model reproduces the correlation matrix, diagonal included: 1 - SUM residual^2 / '
                      'SUM r^2. The diagonal residuals are the uniquenesses, so fit stays below 1 even for a perfect '
                      'model: fit.off is the better guide',
               'fit.off': 'how well the model reproduces the correlations off the diagonal: 1 - SUM residual^2 / SUM '
                          'r^2, without the diagonal. Closer to 1 is better'},
 'parallel_analysis': {'number': 'number of the factor or component',
                       'fa_observed': 'eigenvalue of the factor in the data: an eigenvalue of the correlation matrix '
                                      'with the communalities of a one-factor solution in its diagonal',
                       'fa_random': '95th percentile of the same eigenvalue in random normal data of the same size '
                                    '(N cases, p items). Keep the factors whose eigenvalue in the data is above it',
                       'pc_observed': 'eigenvalue of the component in the data: an eigenvalue of the correlation '
                                      'matrix',
                       'pc_random': '95th percentile of the same eigenvalue in random normal data of the same size. '
                                    'Keep the components whose eigenvalue in the data is above it'},
 'loadings': {'Matrix': 'Pattern: the unique effect of each factor on the item\n'
                        'Structure: the correlation between the item and each factor',
              'variable': 'item',
              'type': 'variance accounted: the variance that each factor explains',
              'row.names.model.Vaccounted.': 'SS loadings: the variance the factor explains: the sum of its squared '
                                             'loadings with uncorrelated factors, the sum of pattern times structure '
                                             'loadings with correlated factors\n'
                                             'Proportion Var: share of the total variance that the factor explains\n'
                                             'Cumulative Var: cumulative share of the total variance\n'
                                             'Proportion Explained: share of the explained variance that the factor '
                                             'explains\n'
                                             'Cumulative Proportion: cumulative share of the explained variance'},
 'item_checks': {'primary_factor': 'factor with the largest absolute pattern loading: the factor the item belongs to',
                 'primary_loading': 'pattern loading of the item on its primary factor',
                 'secondary_factor': 'factor with the second largest absolute pattern loading',
                 'secondary_loading': 'pattern loading of the item on its secondary factor. The closer it is to the '
                                      'primary loading, the less clearly the item belongs to one factor',
                 'salient_loadings': 'number of factors on which the absolute pattern loading of the item reaches '
                                     'the salient loading cut (in the first cell of the sheet)',
                 'cross_loading': 'TRUE when the item has salient loadings on two or more factors: it does not '
                                  'measure one factor clearly. Consider rewording or removing it',
                 'no_salient_loading': 'TRUE when no loading of the item reaches the cut: it measures none of the '
                                       'factors well. Consider removing it',
                 'communality': 'share of the variance of the item that the common factors explain',
                 'heywood': 'TRUE when the communality is .995 or more: a Heywood case, an improper solution in '
                            'which the factors explain all the variance of the item, or more. Consider fewer '
                            'factors, another extraction method or removing the item',
                 'largest_residual': 'the largest residual correlation of the item in absolute value, with the item '
                                     'in largest_residual_with. Above .10 in absolute value, the pair shares '
                                     'variance that the factors do not explain (Kline, 2016)',
                 'largest_residual_with': 'item with which the item has its largest absolute residual correlation'},
 'loading_critical_values': {'sample': 'sample size',
                             'critical_loading': ('smallest loading that is significant at alpha '
                                                  '= .05 with power .80 for this sample size '
                                                  '(Hair et al., 2010). The table starts at 50 '
                                                  'cases: for fewer, the reports use .75 as a '
                                                  'floor, and the loading needed is higher')},
 'determinant': {'determinant': 'determinant of the correlation matrix the model analyzed (observed in the r sheet). '
                                'It should be above 0.00001: lower values indicate multicollinearity, and '
                                'calculations on such a matrix are unstable',
                 'above_critical': 'TRUE when the determinant is above 0.00001'},
 'bartlett_test': {'x_squared[bartlett]': "chi square of Bartlett's test of sphericity: -(N - 1 - (2p + 5) / 6) * "
                                          'log(determinant), with p items and N cases (with missing data, the '
                                          'harmonic mean of the pairwise numbers of cases)',
                   'df[bartlett]': "degrees of freedom of Bartlett's test: p(p - 1) / 2",
                   'p[bartlett]': "p value of Bartlett's test, which tests whether the correlation matrix is an "
                                  'identity matrix, that is, whether the items are uncorrelated. A significant '
                                  'result (p < .05) shows only that the correlations are not all zero; with large '
                                  'samples even trivial correlations are significant, so judge with the KMO too'},
 'msa': {'Overall_MSA': 'Kaiser-Meyer-Olkin measure of sampling adequacy of all items: SUM r^2 / (SUM r^2 + SUM '
                        'partial r^2). Below .5 unacceptable, .5 to .6 miserable, .6 to .7 mediocre, .7 to .8 '
                        'middling, .8 to .9 meritorious, .9 and above marvelous (Kaiser, 1974)',
         'MSA': 'measure of sampling adequacy of each item, from its own correlations. Items below .5 are candidates '
                'for removal',
         'Kaiser_1974': "Kaiser's (1974) label for the MSA of each item: below .5 Unacceptable, .5 to .6 Miserable, "
                        '.6 to .7 Mediocre, .7 to .8 Middling, .8 to .9 Meritorious, .9 and above Marvelous. A value '
                        'on a boundary gets the higher label'},
 'communalities': {'complexity': "Hofmann's index of complexity for each item: (SUM a_i^2)^2 / SUM a_i^4, where a_i "
                                 'is the pattern loading on factor i. It is 1 when the item loads on one factor only '
                                 'and grows with the number of factors it loads on (Hofmann, 1978)',
                   'communality': 'communality estimates for each item: the share of its variance explained by the '
                                  "common factors. With uncorrelated factors this is the sum of the item's squared "
                                  'loadings; with correlated factors it is the sum of pattern times structure '
                                  'loadings',
                   'communalities': 'minimum rank factor analysis (fm = minrank) only: the total common variance of '
                                    'each item, which can exceed the communality. For other methods psych puts other '
                                    'numbers here (for pa, one value repeated): read communality',
                   'uniquenesses': 'uniqueness of each item: the share of its variance that the common factors do '
                                   'not explain, 1 - communality'},
 'eigenvalues': {'number': 'number of the component or factor',
                 'e.values': 'eigenvalues of the correlation matrix the model analyzed (observed in the r sheet): '
                             "the variance that each principal component explains. Kaiser's criterion keeps the "
                             "components above 1, Jolliffe's those above 0.7",
                 'proportion': 'share of the total variance that each principal component explains: e.values / SUM '
                               'e.values, where SUM e.values is the number of items',
                 'cumulative': 'share of the total variance that the first principal components explain together',
                 'values': 'eigenvalues of the common factor solution: the eigenvalues of the correlation matrix '
                           'with the communalities in its diagonal, so they describe only the variance the items '
                           'share (not in principal component models)'},
 'sample_size': {'n': 'number of cases (rows) the model was fitted to; empty when the model was fitted to a '
                      'correlation matrix without n.obs',
                 'complete_cases': 'cases with no missing value on any item; empty when df is a correlation matrix',
                 'harmonic_n': 'harmonic mean of the pairwise numbers of cases (the n sheet); it equals n when no '
                               'data are missing',
                 'items': 'number of items, p',
                 'factors': 'number of factors, k',
                 'n_per_item': 'cases per item, n / p. Rules of thumb ask for 5 to 10 or more, but the sample a '
                               'solution needs depends more on the communalities and on how many items load on each '
                               'factor (MacCallum et al., 1999)',
                 'missing_percent': 'percentage of missing values in the data',
                 'mean_communality': 'mean communality of the items. With communalities all above .6, samples below '
                                     '100 can be enough; around .5, 100 to 200 cases; lower communalities with few '
                                     'items per factor can need more than 500 cases (MacCallum et al., 1999)'},
 'reliability': {'factor': 'factor',
                 'items': 'number of items assigned to the factor: those whose largest absolute pattern loading is '
                          'on it and reaches the salient loading cut of the item checks sheet',
                 'alpha': "standardized Cronbach's alpha of the items, with items that load negatively reversed: k / "
                          '(k - 1) * (1 - k / SUM R), with R the correlations of the items. Empty with fewer than 2 '
                          'items; .70 or more is usually acceptable for research (Nunnally & Bernstein, 1994). From '
                          'polychoric correlations it is ordinal alpha',
                 'omega': ('omega of the items: (SUM |loading|)^2 / SUM R, the share of the '
                           'variance of their sum due to this factor alone, from the pattern '
                           "loadings of the model. It is not McDonald's omega total: with "
                           'correlated factors or cross-loadings, part of the shared variance '
                           'comes through the other factors, so it can fall below alpha. Values '
                           'below .70 are flagged red, as for alpha'),
                 'item_names': 'the items assigned to the factor'},
 'score_adequacy': {'factor': 'factor',
                    'correlation': 'correlation of the factor scores with the factor: the square root of r2. Scores '
                                   'substitute well for the factor when it is .90 or more (Gorsuch, 1983)',
                    'r2': "multiple R square of the factor scores with the factor: the share of the factor's "
                          'variance the scores capture',
                    'minimum_correlation': 'minimum correlation between two sets of equally valid factor scores, 2 * '
                                           'r2 - 1. Below 0, two equally valid sets of scores could correlate '
                                           'negatively and rank people in opposite orders: the factor is poorly '
                                           'determined (Guttman, 1955)',
                    'adequate': 'TRUE when the correlation is .90 or more'},
 'call': {'call': 'the call that fitted the model',
          'fm': 'factoring method, such as minres, ml or pa (principal components for psych::principal)',
          'rotation': 'rotation of the factors: orthogonal ones, such as varimax, keep the factors uncorrelated; '
                      'oblique ones, such as oblimin and promax, let them correlate',
          'factors': 'number of factors',
          'scores': "method of the factor scores (psych's scores argument)",
          'correlation': 'correlation type: cor (Pearson), spearman, kendall, poly (polychoric), tet (tetrachoric) '
                         'or mixed'}}


def _msa_label(value):
    """Kaiser's (1974) label of a measure of sampling adequacy (R's cut(right = FALSE): a boundary gets the higher)."""
    if pd.isna(value):
        return np.nan
    for bound, label in zip([.5, .6, .7, .8, .9], ["Unacceptable", "Miserable", "Mediocre", "Middling", "Meritorious"]):
        if value < bound:
            return label
    return "Marvelous"


def _color_diverging(writer, sheet, first_row, last_row, first_col, last_col):
    """Green (-1) - white (0) - purple (1) color scale; rows and columns are 0-based sheet positions."""
    writer.sheets[sheet].conditional_format(first_row, first_col, last_row, last_col, {
        "type": "3_color_scale", "min_type": "num", "min_value": -1, "mid_type": "num", "mid_value": 0,
        "max_type": "num", "max_value": 1, "min_color": "#AEC895", "mid_color": "#FFFFFF", "max_color": "#AF95C8"})


def report_efa(model, df, file=None, w=10, h=5, cut=0, base_size=10, scores=False):
    """
    Exploratory factor analysis report (port of rwf::report_efa): observed, reproduced and residual correlations,
    residual statistics and pairs, determinant, Bartlett's test of sphericity and KMO (on model.r, with the
    harmonic number of cases) with Kaiser's (1974) labels, fit indices, parallel analysis, loadings with variance
    accounted, item checks, factor reliability, factor score adequacy, sample size, communalities, eigenvalues,
    score weights, and scree, parallel analysis, loading and residual plots (returned, and written to
    <file>.pdf), optionally written with help comments to <file>.xlsx.

    As in rwf, it takes the models of principal() and of fa() fitted to a correlation matrix: what they lack
    (RMSEA, TLI, CFI, BIC, SABIC, EBIC and ESABIC of a principal components model; every statistic that needs the
    number of cases for a matrix without n_obs) is empty in fit_index, there is no n sheet without the pairwise
    counts, and a matrix of unknown size gets no parallel analysis (with a warning).

    Parameters:
    model (FAResult): A model from fa() / _fit_efa() or principal() (rwf: psych::fa or psych::principal).
    df (pandas.DataFrame): The data the model was fitted on, or the correlation matrix.
    file (str, optional): Output filename without extension.
    w, h (float, optional): PDF page size in inches. Defaults to 10, 5.
    cut (float, optional): Loading cut passed to model_loadings. Defaults to 0. The item checks use cut when it
        is above 0, otherwise the critical loading for the sample size.
    base_size (int, optional): Base font size of the plots. Defaults to 10.
    scores (bool, optional): Add the factor scores. Defaults to False.

    Returns:
    dict: correlations, npobs (None without pairwise counts), residual_stats, residual_pairs, determinant_test,
    bartlett_test, kmo_test, fit_index, item_checks, communalities, eigenvalues, sample_size, reliability,
    score_adequacy, call, plots and, as in rwf's names(), only the keys that have a value: loadings,
    factor_correlations (correlated factors), parallel_analysis (when it could be run),
    instruction_loading_critical_values, weights and (scores=True, with scores) scores.

    Examples:
    >>> model = fa(df_ocean[["E1", "E2", "E3", "E4", "E5"]], nfactors=1)
    >>> report_efa(model=model, df=df_ocean[["E1", "E2", "E3", "E4", "E5"]])
    """
    # a correlation matrix in df has no cases: then only the model's n_obs gives the sample size
    is_correlation_df = is_correlation(df)
    n = getattr(model, "n_obs", np.nan)
    n = np.nan if n is None else float(n)
    if np.isnan(n) and not is_correlation_df:
        n = float(len(df))
    nh = getattr(model, "nh", None)
    n_bartlett = n if nh is None or pd.isna(nh) else float(nh)
    correlationmatrix = model.r.to_numpy(dtype=float)  # the matrix the model analyzed
    statistic, bartlett_df, p_value = _bartlett_sphericity(correlationmatrix, n_bartlett)
    bartlett_test = pd.DataFrame({"x_squared[bartlett]": [statistic], "df[bartlett]": [bartlett_df],
                                  "p[bartlett]": [p_value]})
    determinant = float(np.linalg.det(correlationmatrix))
    determinant_test = pd.DataFrame({"determinant": [determinant], "above_critical": [determinant > 0.00001]})
    msa, msa_items = _kmo(correlationmatrix)
    kmo_test = pd.DataFrame({"Overall_MSA": msa, "MSA": msa_items,
                             "Kaiser_1974": [_msa_label(v) for v in msa_items]}, index=model.r.index)

    # principal() models and matrices without n_obs lack some indices: they are empty
    def value_of(name):
        value = getattr(model, name, None)
        return np.nan if value is None else value

    rmsea = getattr(model, "RMSEA", None)
    rmsea = pd.Series({"RMSEA": np.nan, "lower": np.nan, "upper": np.nan, "confidence": np.nan}) if rmsea is None \
        else rmsea
    fit_index = pd.DataFrame({
        "n": [value_of("n_obs")], "x_squared[model]": [value_of("STATISTIC")], "df[model]": [value_of("dof")],
        "p[model]": [value_of("PVAL")],
        "RMSEA": [rmsea["RMSEA"]], "lower": [rmsea["lower"]], "upper": [rmsea["upper"]],
        "confidence": [rmsea["confidence"]], "RMS": [value_of("rms")], "CRMS": [value_of("crms")],
        "TLI": [value_of("TLI")], "CFI": [value_of("CFI")], "BIC": [value_of("BIC")], "SABIC": [value_of("SABIC")],
        "EBIC": [value_of("EBIC")], "ESABIC": [value_of("ESABIC")], "fit": [value_of("fit")],
        "fit.off": [value_of("fit_off")],
    })

    user_cut = cut is not None and cut > 0
    if user_cut:
        salient_cut = cut
    else:
        salient_cut = float(compute_critical_loading(n)[0])
        if np.isnan(salient_cut):
            salient_cut = .4  # without a sample size there is no critical loading: a common rule of thumb instead
    checks = compute_item_checks(model, cut=salient_cut)
    if user_cut:
        cut_source = "(the cut argument)"
    elif np.isnan(n):
        cut_source = "(the sample size is unknown, so a common rule of thumb)"
    elif n < 50:
        cut_source = (f"(N = {_r_number(n)} is below the 50 cases where the table of Hair et al., 2010, starts: "
                      "their .75, as a floor; the loading needed is higher)")
    else:
        cut_source = f"(the critical loading of Hair et al., 2010, for N = {_r_number(n)})"
    title_item_checks = (f"checks of each item, from the pattern loadings; flagged cells are red. Salient loading "
                         f"cut: {_r_number(salient_cut)} " + cut_source)
    reliability = compute_factor_reliability(model, cut=salient_cut)
    # rwf: model$R2, psych's factor.stats R2 (Grice's with Grice = TRUE); no table without it
    score_adequacy_table = None
    if getattr(model, "R2", None) is not None:
        r2 = np.asarray(model.R2, dtype=float)
        # NA stays NA, as R
        adequate = pd.Series(np.sqrt(r2) >= .9, dtype="boolean").mask(np.isnan(r2))
        score_adequacy_table = pd.DataFrame({
            "factor": list(model.loadings.columns), "correlation": np.sqrt(r2), "r2": r2,
            "minimum_correlation": 2 * r2 - 1,
            "adequate": adequate if adequate.isna().any() else adequate.astype(bool)})
    nvar = correlationmatrix.shape[1]
    sample_size = pd.DataFrame({
        "n": [n], "complete_cases": [np.nan if is_correlation_df else int(df.notna().all(axis=1).sum())],
        "harmonic_n": [n_bartlett], "items": [nvar], "factors": [model.factors], "n_per_item": [n / nvar],
        "missing_percent": [np.nan if is_correlation_df else 100 * float(df.isna().to_numpy().mean())],
        "mean_communality": [float(np.mean(model.communality))]})

    plots = {}
    parallel_analysis = None
    title_parallel = None
    if len(model.values) > 0:
        if np.isnan(n):
            warnings.warn("no parallel analysis: the sample size is unknown; fit the model with n.obs")
        else:
            try:
                parallel_analysis = compute_parallel_analysis(model, n_obs=n)
            except Exception as error:  # rwf: warning and NULL
                warnings.warn(f"parallel analysis failed: {error}")
        plots["plot_scree"] = plot_scree(correlation=model.r, base_size=base_size, title="")
        if parallel_analysis is not None:
            title_parallel = (f"parallel analysis (Horn, 1965) suggests {parallel_analysis['factors']} factors and "
                              f"{parallel_analysis['components']} components: keep those whose eigenvalue in the data "
                              "is above the one in random data. With large samples it tends to suggest more factors, "
                              "so read it with the scree plot, the fit indices and how interpretable the factors are. "
                              "The random data change from run to run: call pwf.set_seed() before report_efa() to "
                              "repeat the results")
            plots["plot_parallel_analysis"] = plot_parallel_analysis(parallel_analysis, base_size=base_size)
        loadings_structure = plot_loadings(model, matrix_type="structure", base_size=base_size, print_plot=False)
        loadings_pattern = plot_loadings(model, matrix_type="pattern", base_size=base_size, print_plot=False)
        plots["plot_loadings_structure"] = loadings_structure["correlation_loadings"]
        plots["plot_barplot_structure"] = loadings_structure["plot_barplot"]
        plots["plot_loadings_pattern"] = loadings_pattern["correlation_loadings"]
        plots["plot_barplot_pattern"] = loadings_pattern["plot_barplot"]
    residual_offdiag = model.residual.to_numpy()[np.triu_indices_from(model.residual.to_numpy(), k=1)]
    plots["plot_residual_histogram"] = next(iter(plot_histogram(  # rwf: a list holding the one plot
        pd.DataFrame({"data": residual_offdiag}), bins=30, title="Histogram of residuals",
        base_size=base_size).values()))
    if file is not None:  # the plots go to the pdf file only; they are returned in plots
        flat_plots = []
        for plot in plots.values():
            flat_plots.extend(plot if isinstance(plot, list) else [plot])
        report_pdf(plotlist=flat_plots, file=file, w=w, h=h, print_plot=False)

    residual_stats = compute_residual_stats(model)
    model_communality = pd.DataFrame({"complexity": model.complexity, "communality": model.communality})
    if getattr(model, "fm", None) == "minrank":  # psych's communalities are the total common variance for minrank only
        model_communality["communalities"] = model.communalities
    model_communality["uniquenesses"] = model.uniquenesses
    # principal() keeps the eigenvalues of the correlation matrix in values and has no e.values
    has_e_values = getattr(model, "e_values", None) is not None
    e_values = np.asarray(model.e_values if has_e_values else model.values, dtype=float)
    eigenvalues = pd.DataFrame({"number": np.arange(1, len(e_values) + 1), "e.values": e_values,
                                "proportion": e_values / e_values.sum(),
                                "cumulative": np.cumsum(e_values) / e_values.sum()})
    if has_e_values:
        eigenvalues["values"] = np.asarray(model.values, dtype=float)

    # principal() keeps no reproduced matrix: it is the observed minus the residual correlations
    reproduced = model.model if getattr(model, "model", None) is not None else model.r - model.residual
    correlations = pd.concat([
        pd.concat([pd.DataFrame({"type": "reproduced correlations"}, index=reproduced.index), reproduced], axis=1),
        pd.concat([pd.DataFrame({"type": "observed correlations"}, index=model.r.index), model.r], axis=1),
        pd.concat([pd.DataFrame({"type": "residual correlations"}, index=model.residual.index), model.residual],
                  axis=1),
    ])
    correlations.index = r_make_unique(correlations.index, sep="")  # R's rbind(): E1, ..., E11, ..., E12, ...
    vaccounted = model.Vaccounted.copy()
    vaccounted.insert(0, "row.names.model.Vaccounted.", vaccounted.index)
    vaccounted.insert(0, "type", "variance accounted")
    loadings = pd.concat([model_loadings(model, cut, matrix_type="all"), vaccounted.reset_index(drop=True)],
                         ignore_index=True)
    loadings = loadings[[c for c in loadings.columns if c not in ("type", "row.names.model.Vaccounted.")]
                        + ["type", "row.names.model.Vaccounted."]]
    is_principal = getattr(model, "fm", None) is None
    model_call = pd.DataFrame({"call": [call_to_string(model)],
                               "fm": ["principal components" if is_principal else model.fm],
                               "rotation": ["none" if getattr(model, "rotation", None) is None else model.rotation],
                               "factors": [model.factors],
                               "scores": [np.nan if getattr(model, "method", None) is None
                                          else model.method],
                               "correlation": ["cor"]})
    result = {"correlations": correlations, "npobs": getattr(model, "np_obs", None), "residual_stats": residual_stats,
              "residual_pairs": checks["residual_pairs"], "determinant_test": determinant_test,
              "bartlett_test": bartlett_test, "kmo_test": kmo_test, "fit_index": fit_index,
              "item_checks": checks["items"], "communalities": model_communality, "eigenvalues": eigenvalues,
              "sample_size": sample_size, "reliability": reliability, "score_adequacy": score_adequacy_table,
              "call": model_call, "plots": plots}
    # rwf assigns with result[[name]] <- value, which drops the key of a NULL: no Phi for uncorrelated factors,
    # no parallel analysis when it could not be run
    if len(model.values) > 0:
        result["loadings"] = loadings
        if model.Phi is not None:
            result["factor_correlations"] = model.Phi
        if parallel_analysis is not None:
            result["parallel_analysis"] = parallel_analysis
        result["instruction_loading_critical_values"] = _LOADING_CRITICAL.copy()
        if getattr(model, "weights", None) is not None:  # scores = "none" leaves no weights
            result["weights"] = model.weights
    if scores and model.scores is not None:
        result["scores"] = model.scores

    if file is not None:
        try:
            from .functions_excel import excel_matrix, excel_critical_value
        except ImportError:
            from functions_excel import excel_matrix, excel_critical_value
        comment = _EFA_COMMENTS
        with pd.ExcelWriter(f"{file}.xlsx", engine="xlsxwriter") as writer:
            excel_matrix(correlations, writer, sheet="r", comment=comment["r"], conditional_formatting=False,
                         numFmt="#0.00")
            _color_diverging(writer, "r", 1, len(correlations), 2, correlations.shape[1])
            if model.np_obs is not None:  # principal() models and correlation matrices have no pairwise counts
                excel_matrix(model.np_obs, writer, sheet="n", conditional_formatting=True, numFmt="#0.00",
                             title="number of pairwise complete observations for each pair of items")
            excel_matrix(sample_size, writer, sheet="sample size", comment=comment["sample_size"])
            excel_matrix(residual_stats, writer, sheet="residual stats", title=_INSTRUCTION_RESIDUALS,
                         comment=comment["residual_stats"],
                         conditional_formatting=False)
            excel_critical_value(checks["residual_pairs"], writer, sheet="residual pairs",
                                 title="item pairs whose absolute residual correlation is above 0.05 (counted in the "
                                       "sheet residual stats), largest first",
                                 comment=comment["residual_pairs"], critical={"residual": [">0.1", "<-0.1"]})
            excel_critical_value(fit_index, writer, sheet="fit_index", comment=comment["fit_index"])
            if len(model.values) > 0:
                if parallel_analysis is not None:
                    excel_matrix(parallel_analysis["eigenvalues"], writer, sheet="parallel analysis",
                                 title=title_parallel, comment=comment["parallel_analysis"])
                excel_matrix(loadings, writer, sheet="loadings", title=_INSTRUCTION_LOADINGS,
                             comment=comment["loadings"], conditional_formatting=False)
                # the loadings rows only (the variance accounted rows below are not loadings); column A of the
                # sheet holds the row index, so the frame's column i is the sheet's column i + 1 (0-based)
                is_loading = loadings["Matrix"].notna().to_numpy()
                columns = [i + 1 for i, c in enumerate(loadings.columns) if c in list(model.loadings.columns)]
                _color_diverging(writer, "loadings", 1, int(is_loading.sum()), min(columns), max(columns))
                if model.Phi is not None:
                    excel_matrix(model.Phi, writer, sheet="factor correlations", title=_TITLE_FACTOR_CORRELATIONS)
                    _color_diverging(writer, "factor correlations", 1, model.Phi.shape[0], 1, model.Phi.shape[1])
                excel_critical_value(checks["items"], writer, sheet="item checks", title=title_item_checks,
                                     comment=comment["item_checks"],
                                     critical={"cross_loading": "<>FALSE", "no_salient_loading": "<>FALSE",
                                               "heywood": "<>FALSE"})
                excel_critical_value(reliability, writer, sheet="reliability", comment=comment["reliability"],
                                     critical={"alpha": "<0.7", "omega": "<0.7"})
                if score_adequacy_table is not None:
                    excel_critical_value(score_adequacy_table, writer, sheet="score adequacy",
                                         comment=comment["score_adequacy"],
                                         critical={"minimum_correlation": "<0",
                                                   "adequate": "<>TRUE"})
                excel_matrix(_LOADING_CRITICAL, writer, sheet="loading critical values",
                             comment=comment["loading_critical_values"], conditional_formatting=False)
                excel_matrix(model.weights, writer, sheet="weights", title=_title_weights(model),
                             conditional_formatting=False)
            excel_critical_value(determinant_test, writer, sheet="determinant", comment=comment["determinant"])
            excel_critical_value(bartlett_test, writer, sheet="bartlett test", comment=comment["bartlett_test"])
            excel_critical_value(kmo_test, writer, sheet="msa", comment=comment["msa"])
            excel_matrix(model_communality, writer, sheet="communalities", title=_INSTRUCTION_COMMUNALITIES,
                         comment=comment["communalities"], conditional_formatting=False)
            excel_matrix(eigenvalues, writer, sheet="eigenvalues", title=_INSTRUCTION_KAISER,
                         comment=comment["eigenvalues"],
                         conditional_formatting=False)
            if scores and model.scores is not None:
                excel_matrix(model.scores, writer, sheet="scores", title="factor score estimates of each case",
                             conditional_formatting=False)
            excel_matrix(model_call, writer, sheet="call", comment=comment["call"])
    return result
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    from pwf.datasets import load_dataset
    import matplotlib
    matplotlib.use("Agg")
    import os

    df_insurance = load_dataset("insurance")

    np.random.seed(0)
    cm = np.array([[1, .8, .8, .1, .1, .1], [.8, 1, .8, .1, .1, .1], [.8, .8, 1, .1, .1, .1],
                   [.1, .1, .1, 1, .8, .8], [.1, .1, .1, .8, 1, .8], [.1, .1, .1, .8, .8, 1]])
    data = np.random.multivariate_normal(mean=np.zeros(6), cov=cm, size=1000)
    df_sim = pd.DataFrame(data, columns=[f"V{i + 1}" for i in range(6)])

    print("=" * 80, "\n_fit_efa\n", "=" * 80, sep="")
    model = _fit_efa(df_sim, n_factors=2, rotation="oblimin", method="minres")
    print("loadings:\n", model.loadings.round(2))
    print("Phi (factor correlations):\n", model.Phi.round(2))
    print("RMSEA:", model.RMSEA['RMSEA'], "| rms:", model.rms, "| crms:", model.crms)

    print("\n" + "=" * 80, "\nplot_scree\n", "=" * 80, sep="")
    p = plot_scree(df_sim, base_size=15, title="")
    p.save("plot_scree_example.png", verbose=False)
    print("saved plot_scree_example.png")

    print("\n" + "=" * 80, "\nmodel_loadings\n", "=" * 80, sep="")
    print(model_loadings(model=model, cut=None, matrix_type="pattern"))

    print("\n" + "=" * 80, "\nplot_loadings\n", "=" * 80, sep="")
    result = plot_loadings(model=model, matrix_type="pattern", base_size=30)
    result['correlation_loadings'][0].savefig("plot_loadings_correlation.png")
    result['plot_barplot'].save("plot_loadings_barplot.png", verbose=False)
    print("saved plot_loadings_correlation.png, plot_loadings_barplot.png")

    print("\n" + "=" * 80, "\ncompute_residual_stats\n", "=" * 80, sep="")
    print(compute_residual_stats(model))

    print("\n" + "=" * 80, "\ncompute_critical_loading\n", "=" * 80, sep="")
    print(compute_critical_loading(n=[32, 96, 100, 349, 2800]))

    print("\n" + "=" * 80, "\ncompute_parallel_analysis\n", "=" * 80, sep="")
    from pwf import set_seed  # R's set.seed(): the random data are R's numbers
    set_seed(1)
    parallel_analysis = compute_parallel_analysis(model=model)
    print(parallel_analysis)
    plot_parallel_analysis(parallel_analysis=parallel_analysis).save("plot_parallel_analysis_example.png",
                                                                      verbose=False)
    print("saved plot_parallel_analysis_example.png")

    print("\n" + "=" * 80, "\ncompute_item_checks\n", "=" * 80, sep="")
    print(compute_item_checks(model=model))

    print("\n" + "=" * 80, "\ncompute_factor_reliability\n", "=" * 80, sep="")
    print(compute_factor_reliability(model=model))

    print("\n" + "=" * 80, "\nreport_efa\n", "=" * 80, sep="")
    result2 = report_efa(model=model, df=df_sim)
    print("keys:", list(result2.keys()))
    print("bartlett_test:\n", result2['bartlett_test'])
    print("kmo_test:\n", result2['kmo_test'])
