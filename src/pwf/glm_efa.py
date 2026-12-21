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
fit statistics and regression factor scores. Bartlett's test and KMO follow
psych::cortest.bartlett and psych::KMO. Attribute names with dots in R
(model$e.values, model$fit.off) use underscores (e_values, fit_off).
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import stats
from plotnine import (
    ggplot, aes, geom_hline, geom_line, geom_point, geom_tile, geom_text, geom_bar,
    theme, scale_x_continuous, scale_color_manual, labs, annotate,
    element_blank, element_text, coord_flip, facet_wrap, lims,
)

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import theme_bw
except ImportError:
    from _rcompat import theme_bw

try:
    from ._efa import fa, fa_values, model_loadings as _model_loadings
    from ._rcompat import (_sort_key, gg_text_size, r_label, r_make_names, r_make_unique, r_round,
                           r_scale_fill_gradient2)
    from .functions_plot import plot_multiplot, report_pdf
    from .functions_strings import str_proper, call_to_string
    from .explore_assumptions import plot_histogram
except ImportError:
    from _efa import fa, fa_values, model_loadings as _model_loadings
    from _rcompat import (_sort_key, gg_text_size, r_label, r_make_names, r_make_unique, r_round,
                          r_scale_fill_gradient2)
    from functions_plot import plot_multiplot, report_pdf
    from functions_strings import str_proper, call_to_string
    from explore_assumptions import plot_histogram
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
def plot_scree(df, base_size=15, title="", color=("#5F2C91", "#5E912C")):
    """
    Scree plot showing eigenvalues of the correlation matrix, with the
    Kaiser (eigenvalue > 1) and Jolliffe (eigenvalue > 0.7) extraction
    criteria annotated.

    Parameters:
    df (pandas.DataFrame): Numeric data to compute the correlation matrix
        from (pairwise complete observations); a text column fails, as R's
        cor(). True/False columns count as 1/0.
    base_size (int, optional): Base font size. Defaults to 15.
    title (str, optional): Appended to the plot title. Defaults to "".
    color (tuple, optional): (Kaiser line color, Jolliffe line color).

    Returns:
    plotnine.ggplot

    Examples:
    >>> plot_scree(df=df_insurance.select_dtypes("number"), title="")
    """
    text = [str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if text:  # R's cor(): "'x' must be numeric"
        raise ValueError(f"'x' must be numeric: {', '.join(text)} is not")
    corr_matrix = df.astype(float).corr(method='pearson')
    eigenvalues = np.sort(np.linalg.eigvalsh(corr_matrix.to_numpy()))[::-1]
    eigenvalues_df = pd.DataFrame({'x': np.arange(1, len(eigenvalues) + 1), 'eigenvalues': eigenvalues})

    kaiser = int(np.sum(eigenvalues > 1))
    jolliffe = int(np.sum(eigenvalues > 0.7))

    return (ggplot(eigenvalues_df, aes(x='x', y='eigenvalues'))
            + geom_hline(yintercept=1, color=color[0])
            + geom_hline(yintercept=0.7, color=color[1])
            + geom_line(color=color[0])
            + geom_point(size=base_size / 4, color=color[0])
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
    n = np.atleast_1d(np.asarray(n, dtype=float))
    rows = np.maximum(1, np.searchsorted(_LOADING_CRITICAL['sample'].to_numpy(), n, side="right"))
    result = _LOADING_CRITICAL['critical_loading'].to_numpy()[rows - 1]
    return np.where(np.isnan(n), np.nan, result)
##########################################################################################
# FACTOR PATTERN STRUCTURE MATRIX
##########################################################################################
_LOADING_CRITICAL = pd.DataFrame({
    'sample': [50, 60, 70, 85, 100, 120, 150, 200, 250, 350],
    'critical_loading': [.75, .70, .65, .60, .55, .50, .45, .40, .35, .30],
})


def model_loadings(model, cut=None, matrix_type="pattern", sort=True):
    """
    Pattern and/or structure loadings rounded to 2 decimals, sorted like
    psych::fa.sort, with loadings below cut blanked (port of
    rwf::model_loadings).

    Parameters:
    model (FAResult): A model from fa() / _fit_efa().
    cut (float, optional): Smallest absolute loading shown. By default the
        critical loading for the sample size (Stevens' table), as rwf.
    matrix_type (str, optional): "pattern" (default), "structure" or "all".
    sort (bool, optional): Sort the items. Defaults to True.

    Returns:
    pandas.DataFrame: Columns Matrix, variable and one per factor. As in rwf,
    the loadings are text when some are blanked and numbers otherwise.

    Examples:
    >>> model_loadings(model=model, cut=None, matrix_type="pattern")
    """
    return _model_loadings(model, cut=cut, matrix_type=matrix_type, sort=sort)
##########################################################################################
# LOADINGS PLOT STACKED WITH CORRELATION
##########################################################################################
def plot_loadings(model, matrix_type=None, title="", base_size=10,
                   color=("#5E912C", "white", "#5F2C91"), sort=True):
    """
    Plot factor loadings as a stacked bar chart alongside the variable
    correlation matrix heatmap, plus a per-factor faceted loading bar plot.

    Parameters:
    model: An EFA model from _fit_efa.
    matrix_type (str): "pattern" or "structure" (required).
    title (str, optional): Appended to the faceted plot's title. Defaults to "".
    base_size (int, optional): Base font size. Defaults to 10.
    color (tuple, optional): (low, mid, high) fill colors. Defaults to
        ("#5E912C", "white", "#5F2C91").
    sort (bool, optional): Sort loadings by dominant factor. Defaults to True.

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
                         + labs(y="Loading", title=f"{str_proper(matrix_type)} Matrix Loadings")
                         + theme_bw(base_size=base_size)
                         + theme(axis_title_y=element_blank(), axis_title_x=element_blank(),
                                 axis_ticks_y=element_blank(), axis_text_y=element_blank()))

    plot_barplot = (ggplot(loadings_long, aes('variable', 'AbsLoading', fill='Loading'))
                    + facet_wrap('~Factor', nrow=1)
                    + geom_bar(stat="identity")
                    + r_scale_fill_gradient2(name="Loading", high=color[0], mid=color[1], low=color[2],
                                             midpoint=0)
                    + coord_flip()
                    + labs(y="Loading", x="", title=f"{str_proper(matrix_type)} Matrix {title}")
                    + theme_bw(base_size=base_size)
                    + lims(y=(0, 1)))

    correlation_loadings = plot_multiplot(correlation_plot, stacked_loadings, cols=2)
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

    The random data come from numpy's global generator: call np.random.seed() first to repeat the
    results. They are not R's random numbers, so the random eigenvalues agree with rwf's up to the
    simulation error, not to the digit; the eigenvalues of the data agree exactly.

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
    >>> model = fa(df_sim, nfactors=2, rotate="oblimin", fm="minres")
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
    pc_random = np.empty((n_iter, n_variables))
    fa_random = np.empty((n_iter, n_variables))
    for i in range(n_iter):
        simulated = np.corrcoef(np.random.standard_normal((int(n_obs), n_variables)), rowvar=False)
        pc_random[i] = np.linalg.eigvalsh(simulated)[::-1]
        fa_random[i] = fa_values(r=simulated, fm=fm, nfactors=1, smc=False)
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
    >>> parallel_analysis = compute_parallel_analysis(model=fa(df_sim, nfactors=2))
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
            + geom_line()
            + geom_point(size=base_size / 8)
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
    >>> model = fa(df_sim, nfactors=2, rotate="oblimin", fm="minres")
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

    Parameters:
    model (FAResult): A model from fa() / _fit_efa().
    cut (float, optional): Smallest absolute pattern loading that assigns an item to its factor. By
        default the critical loading for the sample size (see compute_critical_loading()).

    Returns:
    pandas.DataFrame: One row per factor: factor, items (the number of items assigned to it), alpha,
    omega (both NaN for fewer than 2 items) and item_names (the items, joined with ", ").

    Examples:
    >>> model = fa(df_sim, nfactors=2, rotate="oblimin", fm="minres")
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
def _bartlett_sphericity(r, n):
    """psych::cortest.bartlett(R, n)."""
    p = r.shape[0]
    statistic = -np.log(np.linalg.det(r)) * (n - 1 - (2 * p + 5) / 6)
    df = p * (p - 1) / 2
    return statistic, df, stats.chi2.sf(statistic, df)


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


def report_efa(model, df, file=None, w=10, h=5, cut=0, base_size=10, scores=False):
    """
    Exploratory factor analysis report (port of rwf::report_efa): observed,
    reproduced and residual correlations, residual statistics, determinant,
    Bartlett's test of sphericity, KMO, fit indices, loadings with variance
    accounted, score weights and scree, loading and residual plots,
    optionally written to <file>.xlsx and <file>.pdf.

    Parameters:
    model (FAResult): A model from fa() / _fit_efa() (rwf: psych::fa).
    df (pandas.DataFrame): The data the model was fitted on.
    file (str, optional): Output filename without extension.
    w, h (float, optional): PDF page size in inches. Defaults to 10, 5.
    cut (float, optional): Loading cut passed to model_loadings. Defaults to 0.
    base_size (int, optional): Base font size of the plots. Defaults to 10.
    scores (bool, optional): Add the factor scores. Defaults to False.

    Returns:
    dict: correlations, npobs, residual_stats, determinant_test,
    bartlett_test, kmo_test, loadings, instruction_loading_critical_values,
    weights and (scores=True) scores, as in rwf.

    Examples:
    >>> model = fa(df_ocean[["E1", "E2", "E3", "E4", "E5"]], nfactors=1)
    >>> report_efa(model=model, df=df_ocean[["E1", "E2", "E3", "E4", "E5"]])
    """
    correlationmatrix = df.corr().to_numpy()
    statistic, bartlett_df, p_value = _bartlett_sphericity(correlationmatrix, len(df))
    bartlett_test = pd.DataFrame({"x_squared[bartlett]": [statistic], "df[bartlett]": [bartlett_df],
                                  "p[bartlett]": [p_value]})
    determinant = float(np.linalg.det(correlationmatrix))
    determinant_test = pd.DataFrame({"determinant": [determinant], "above_critical": [determinant > 0.00001]})
    msa, msa_items = _kmo(correlationmatrix)
    kmo_test = pd.DataFrame({"Overall_MSA": msa, "MSA": msa_items, "Kaiser_1974": np.nan}, index=df.columns)

    fit_index = pd.DataFrame({
        "RMSEA": [model.RMSEA["RMSEA"]], "lower": [model.RMSEA["lower"]], "upper": [model.RMSEA["upper"]],
        "confidence": [model.RMSEA["confidence"]], "RMS": [model.rms], "CRMS": [model.crms], "TLI": [model.TLI],
        "CFI": [model.CFI], "BIC": [model.BIC], "SABIC": [model.SABIC], "EBIC": [model.EBIC],
        "ESABIC": [model.ESABIC], "fit": [model.fit], "fit.off": [model.fit_off],
    })

    plots = {
        "plot_scree": plot_scree(df, base_size=base_size, title=""),
        "plot_loadings_structure": plot_loadings(model, matrix_type="structure", base_size=base_size),
        "plot_loadings_pattern": plot_loadings(model, matrix_type="pattern", base_size=base_size),
    }
    residual_offdiag = model.residual.to_numpy()[np.triu_indices_from(model.residual.to_numpy(), k=1)]
    plots["plot_residual_histogram"] = next(iter(plot_histogram(  # rwf: a list holding the one plot
        pd.DataFrame({"data": residual_offdiag}), bins=30, title="Histogram of residuals",
        base_size=base_size).values()))
    if file is not None:
        flat_plots = [plots["plot_scree"], plots["plot_loadings_structure"]["plot_barplot"],
                      plots["plot_loadings_pattern"]["plot_barplot"], plots["plot_residual_histogram"]]
        report_pdf(plotlist=flat_plots, file=file, w=w, h=h, print_plot=False)

    residual_stats = compute_residual_stats(model)
    model_communality = pd.DataFrame({
        "complexity": model.complexity, "communality": model.communality, "communalities": model.communalities,
        "uniquenesses": model.uniquenesses, "values": model.values, "e.values": model.e_values})
    correlations = pd.concat([
        pd.concat([pd.DataFrame({"type": "reproduced correlations"}, index=model.model.index), model.model], axis=1),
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
    model_call = pd.DataFrame({"call": [f"fa(nfactors={model.factors},fm='{model.fm}')"]})
    result = {"correlations": correlations, "npobs": model.np_obs, "residual_stats": residual_stats,
              "determinant_test": determinant_test, "bartlett_test": bartlett_test, "kmo_test": kmo_test,
              "loadings": loadings, "instruction_loading_critical_values": _LOADING_CRITICAL.copy(),
              "weights": model.weights}
    if scores:
        result["scores"] = model.scores

    if file is not None:
        try:
            from .functions_excel import excel_matrix, excel_critical_value
        except ImportError:
            from functions_excel import excel_matrix, excel_critical_value
        with pd.ExcelWriter(f"{file}.xlsx", engine="xlsxwriter") as writer:
            # rwf's sheets, writers and options
            excel_matrix(correlations, writer, sheet="r", conditional_formatting=True, numFmt="#0.00")
            excel_matrix(model.np_obs, writer, sheet="n", conditional_formatting=True, numFmt="#0.00")
            excel_matrix(residual_stats, writer, sheet="residual stats", conditional_formatting=False)
            excel_critical_value(fit_index, writer, sheet="fit_index")
            if len(model.values) > 0:
                excel_matrix(loadings, writer, sheet="loadings", conditional_formatting=True,
                             title="structure loadings: loadings after rotation, pattern loadings: loadings before "
                                   "rotation")
                excel_matrix(_LOADING_CRITICAL, writer, sheet="loading critical values", conditional_formatting=True)
                excel_matrix(model.weights, writer, sheet="weights", conditional_formatting=False)
            excel_critical_value(determinant_test, writer, sheet="determinant")
            excel_critical_value(bartlett_test, writer, sheet="bartlett test")
            excel_critical_value(kmo_test, writer, sheet="msa")
            excel_matrix(model_communality, writer, sheet="communalities", conditional_formatting=False)
            if scores:
                excel_matrix(model.scores, writer, sheet="scores", conditional_formatting=True)
            excel_matrix(model_call, writer, sheet="call")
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
    np.random.seed(1)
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
    result2 = report_efa(model=model, df=df_sim, print_plot=False if False else None) if False else \
        report_efa(model=model, df=df_sim)
    print("keys:", list(result2.keys()))
    print("bartlett_test:\n", result2['bartlett_test'])
    print("kmo_test:\n", result2['kmo_test'])
