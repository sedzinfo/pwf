# -*- coding: utf-8 -*-
"""
Python port of R rwf::GLM_SEM.R: path diagrams (plot_cfa_gg, plot_cfa), a
full CFA/SEM report (report_cfa) and fit across sample sizes
(simulate_cfa_fit).

Models are fitted with pwf's own lavaan-compatible engine (pwf._sem, also
available here as cfa, sem and simulate_data), which reproduces lavaan's
estimates, standard errors, standardized solution, fit measures,
modification indices and factor scores for maximum likelihood, with
listwise deletion (default) or with missing = "ml" (full information
maximum likelihood, as lavaan's missing = "ml", with its FIML-corrected
("robust") fit indices and the GFI family). Equality, non-linear equality and
inequality constraints work. Categorical CFAs (cfa(..., ordered=...), fitted
by pwf._ordinal with lavaan's WLSMV and related estimators) and multi-group
fits (cfa(..., group=..., group_equal=..., group_partial=...)) go through
the same functions. No R installation is needed.

plot_cfa_gg's layouts are ports of igraph's, with rwf's coordinates: "tree"
is layout_as_tree, "circle" layout_in_circle, and "spring" layout_with_fr,
whose random start and moves are R's numbers from pwf's generator, so after
pwf.set_seed(s) the picture is rwf's after set.seed(s) (unseeded, every call
differs, as in rwf).

Deviations from the R original, by design:
  - plot_cfa_gg draws its covariance arcs with geom_path along grid's curve
    (geom_curve's control points and X-spline).
  - inspect(fit, "est"/"std") results are dicts of DataFrames (one per
    model matrix), and the text summary written to the log is pwf's own
    layout, not lavaan's summary() print.
  - report_cfa and simulate_cfa_fit write their plots to the PDF only; rwf
    also draws them on the screen.
  - simulate_cfa_fit runs its sample sizes one after another (rwf runs them
    in parallel with future.apply). Its draws are R's: every sample size
    uses the L'Ecuyer-CMRG stream future.apply gives it, so after
    pwf.set_seed(s) the results equal rwf's after set.seed(s) (the df
    branch needs the same LAPACK as R, see simulate_correlation_from_sample).
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import contextlib
import io
import os
import warnings

import numpy as np
import pandas as pd
from plotnine import (
    ggplot, aes, geom_segment, geom_rect, geom_text, geom_label, geom_path,
    coord_fixed, theme_void, theme, labs, arrow, element_text,
)

try:
    from ._igraph_layout import layout_with_fr
    from ._rcompat import (gg_linewidth, gg_text_size, gg_unit_pt, r_curve, r_layout_as_tree, r_layout_in_circle,
                           r_make_names, r_match_arg, r_merge_rows)
    from ._sem import SEMFit, _GroupFit, _lavaan_call, cfa, sem, simulate_data
    from ._ordinal import OrdinalSEM
    from .functions import remove_nc
    from .functions_generate_data import simulate_correlation_from_sample
    from .functions_environment import write_txt
    from .functions_excel import excel_critical_value, excel_generic_format, excel_matrix
    from .functions_strings import output_separator
    from .functions_plot import report_pdf
    from .glm_linear_regression import plot_scatterplot
except ImportError:
    from _igraph_layout import layout_with_fr
    from _rcompat import (gg_linewidth, gg_text_size, gg_unit_pt, r_curve, r_layout_as_tree, r_layout_in_circle,
                          r_make_names, r_match_arg, r_merge_rows)
    from _sem import SEMFit, _GroupFit, _lavaan_call, cfa, sem, simulate_data
    from _ordinal import OrdinalSEM
    from functions import remove_nc
    from functions_generate_data import simulate_correlation_from_sample
    from functions_environment import write_txt
    from functions_excel import excel_critical_value, excel_generic_format, excel_matrix
    from functions_strings import output_separator
    from functions_plot import report_pdf
    from glm_linear_regression import plot_scatterplot

__all__ = ["cfa", "sem", "simulate_data", "plot_cfa_gg", "plot_cfa", "report_cfa", "simulate_cfa_fit"]
##########################################################################################
# GRAPH LAYOUT (internal)
##########################################################################################
def _check_model(model):
    if not isinstance(model, (SEMFit, OrdinalSEM)):
        raise TypeError("model must be a fitted model from pwf cfa() or sem() (rwf: a lavaan object)")


def _format_f3(values):
    """R's formatC(x, digits = 3, format = "f"); NA as "NA"."""
    return [("NA" if pd.isna(v) else f"{float(v):.3f}") for v in values]
##########################################################################################
# MODEL PLOT
##########################################################################################
def plot_cfa_gg(model, what="std", layout="tree", label_size=3.2, edge_label_size=2.6,
                color_latent="#4f8ef7", color_observed="#e8eaf0", **kwargs):
    """
    Path diagram of a fitted CFA/SEM model, drawn with plotnine (port of
    rwf::plot_cfa_gg). Loadings are arrows from each latent variable to its
    indicators, labeled with their estimates; covariances between latent
    variables are dashed arcs. Sizes are ggplot2's (text in mm, line widths
    in ggplot2's unit), converted for plotnine.

    Parameters:
    model (SEMFit): A model fitted with cfa() or sem().
    what (str, optional): "std" (standardized), "est" (unstandardized),
        or "eq" (the parameters' labels, a*x, and the estimates of the
        others). Defaults to "std". As in rwf, "eq" needs a model with
        labels: on a model without any it raises ValueError, as rwf fails.
        A multi-group fit's group_equal gives labels. As rwf, which draws
        lavaan's stacked parameter table, every group's edges and labels
        of a multi-group fit are drawn at the same places.
    layout (str, optional): "tree", "circle", or "spring". Defaults to "tree".
        As R's match.arg, what and layout take a unique prefix ("st", "tr"),
        and None means the default.
        "spring" is igraph's layout_with_fr(niter = 1000), which starts from
        random positions: call pwf.set_seed() first for a repeatable picture
        (rwf's after set.seed() with the same seed).
    label_size (float, optional): Node label size (ggplot2's mm). Defaults to 3.2.
    edge_label_size (float, optional): Path coefficient label size (mm). Defaults to 2.6.
    color_latent (str, optional): Fill color for latent variable nodes.
    color_observed (str, optional): Fill color for observed variable nodes.
    **kwargs: Ignored (kept for API compatibility with plot_cfa).

    Returns:
    plotnine.ggplot

    Examples:
    rwf's example (lavaan::simulateData is pwf's simulate_data):

    >>> from pwf._sem import cfa, simulate_data
    >>> from pwf.functions_generate_data import generate_missing
    >>> model = '''LATENT1=~X1+X2+X3
    ...        LATENT2=~X4+X5+X6'''
    >>> df = simulate_data(model=model, model_type="cfa", return_type="data.frame",
    ...                    sample_nobs=100)
    >>> df = generate_missing(df)
    >>> fit = cfa(model, data=df, missing="ML")
    >>> plot_cfa_gg(fit, what="std")
    >>> plot_cfa_gg(fit, what="std", layout="tree")
    >>> plot_cfa_gg(fit, what="std", layout="circle")
    >>> plot_cfa_gg(fit, what="std", layout="spring")
    """
    _check_model(model)
    what = r_match_arg(what, ["std", "est", "eq"])
    layout = r_match_arg(layout, ["tree", "circle", "spring"])

    pe = model.parameter_estimates()
    pe = pe[pe["op"] != "r2"].reset_index(drop=True)
    edge_col = {"std": "std.all", "est": "est", "eq": "label"}[what]

    latent_vars = pe.loc[pe["op"] == "=~", "lhs"].unique().tolist()
    observed_vars = pe.loc[pe["op"] == "=~", "rhs"].unique().tolist()
    all_nodes = list(dict.fromkeys(latent_vars + observed_vars))
    node_df = pd.DataFrame({"name": all_nodes, "is_lat": [n in latent_vars for n in all_nodes]})

    edge_list = pe[pe["op"].isin(["=~", "~"])][["lhs", "rhs"]]
    edge_list = edge_list[edge_list["lhs"].isin(all_nodes) & edge_list["rhs"].isin(all_nodes)]
    index = {name: i for i, name in enumerate(all_nodes)}
    edges = [(index[a], index[b]) for a, b in edge_list.itertuples(index=False, name=None)]

    if layout == "circle":
        coords = r_layout_in_circle(len(all_nodes))
    elif layout == "tree":  # roots: the latent variables
        coords = r_layout_as_tree(len(all_nodes), edges, [index[n] for n in all_nodes if n in latent_vars])
    else:  # the edges are in rwf's order (the "=~" and "~" rows), igraph's edge order
        coords = layout_with_fr(len(all_nodes), edges, niter=1000)
    if what == "eq" and "label" not in pe.columns:
        # lavaan's parameterEstimates() has no label column without labels, and rwf's ifelse() on it fails. rwf
        # fails after the layout, so a "spring" layout has drawn its random numbers by then (plot_cfa goes on)
        raise ValueError('what = "eq" needs a model with parameter labels (rwf fails on a model without them)')

    def safe_scale(v):
        rng = v.max() - v.min()
        return np.full(len(v), 5.0) if rng == 0 else (v - v.min()) / rng * 10

    node_df["x"] = safe_scale(coords[:, 0])
    node_df["y"] = safe_scale(coords[:, 1])
    node_df["hw"] = np.where(node_df["is_lat"], 0.90, 0.70)
    node_df["hh"] = np.where(node_df["is_lat"], 0.55, 0.42)
    node_df["xmin"] = node_df["x"] - node_df["hw"]
    node_df["xmax"] = node_df["x"] + node_df["hw"]
    node_df["ymin"] = node_df["y"] - node_df["hh"]
    node_df["ymax"] = node_df["y"] + node_df["hh"]

    def _attach_coords(edf, xcol, ycol, side):  # rwf's merge(edf, node_df, by.x = side, by.y = "name"), in R's row order
        rows, nodes = r_merge_rows(edf[side], node_df["name"])
        merged = edf.iloc[rows].reset_index(drop=True)
        merged[xcol] = node_df["x"].to_numpy()[nodes]
        merged[ycol] = node_df["y"].to_numpy()[nodes]
        return merged

    loadings = pe[pe["op"] == "=~"].copy()
    edge_df = _attach_coords(_attach_coords(loadings, "x_from", "y_from", "lhs"), "x_to", "y_to", "rhs")
    if what == "eq":
        label = edge_df["label"]
        edge_df["display"] = np.where(label.isna() | (label == ""), _format_f3(edge_df["est"]), label)
    else:
        edge_df["display"] = _format_f3(edge_df[edge_col])
    edge_df["mx"] = (edge_df["x_from"] + edge_df["x_to"]) / 2
    edge_df["my"] = (edge_df["y_from"] + edge_df["y_to"]) / 2

    cov_df = pe[(pe["op"] == "~~") & (pe["lhs"] != pe["rhs"]) &
                pe["lhs"].isin(latent_vars) & pe["rhs"].isin(latent_vars)].copy()
    if len(cov_df) > 0:
        cov_df = _attach_coords(_attach_coords(cov_df, "x_from", "y_from", "lhs"), "x_to", "y_to", "rhs")
        # formatC() of the label column (text) leaves it as it is, "" for parameters without a label
        cov_df["display"] = cov_df["label"].fillna("") if what == "eq" else _format_f3(cov_df[edge_col])
        cov_df["mx"] = (cov_df["x_from"] + cov_df["x_to"]) / 2
        cov_df["my"] = (cov_df["y_from"] + cov_df["y_to"]) / 2

    plot_title = {"std": "Standardized Estimates", "est": "Unstandardized Estimates",
                  "eq": "Parameters with Equality Constraints"}[what]
    edge_font = gg_text_size(edge_label_size)

    try:
        from ._rcompat import gg_ggplot_with_margin
    except ImportError:
        from _rcompat import gg_ggplot_with_margin
    # rwf's theme(plot.margin = margin(20, 20, 20, 20)): 20 pt, worked out from the figure size when drawn
    p = (gg_ggplot_with_margin(20)
         + geom_segment(data=edge_df, mapping=aes(x="x_from", y="y_from", xend="x_to", yend="y_to"),
                        colour="#555a6b", size=gg_linewidth(0.55),
                        arrow=arrow(length=gg_unit_pt(6), type="closed", ends="last"))
         # ggplot2's label.padding = unit(1.5, "pt") and label.r = 0.15 lines; matplotlib pads in font sizes
         + geom_label(data=edge_df, mapping=aes(x="mx", y="my", label="display"),
                      size=edge_font, fill="white", label_size=0, colour="#333745",
                      label_padding=1.5 * 72 / 72.27 / edge_font, label_r=0.18)
         + geom_rect(data=node_df[~node_df["is_lat"]],
                     mapping=aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"),
                     fill=color_observed, colour="#8890a8", size=gg_linewidth(0.4))
         + geom_rect(data=node_df[node_df["is_lat"]],
                     mapping=aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"),
                     fill=color_latent, colour="#2a5cc7", size=gg_linewidth(0.5))
         + geom_text(data=node_df[~node_df["is_lat"]], mapping=aes(x="x", y="y", label="name"),
                     size=gg_text_size(label_size), colour="#222533")
         + geom_text(data=node_df[node_df["is_lat"]], mapping=aes(x="x", y="y", label="name"),
                     size=gg_text_size(label_size), colour="white", fontweight="bold")
         + coord_fixed()
         + theme_void(base_size=11)
         + theme(plot_title=element_text(ha="center", size=12, margin={"b": 8, "units": "pt"}))
         + labs(title=f"{plot_title} \u2014 {layout}"))

    if len(cov_df) > 0:
        arcs = []
        for idx, row in enumerate(cov_df.itertuples()):
            # geom_curve(curvature = 0.35): ggplot2's angle = 90 and ncp = 5; coord_fixed keeps the shape
            xs_arc, ys_arc = r_curve(row.x_from, row.y_from, row.x_to, row.y_to, curvature=0.35, angle=90, ncp=5,
                                     inches_per_unit=0.5)
            arcs.append(pd.DataFrame({"x": xs_arc, "y": ys_arc, "arc_id": idx}))
        arc_df = pd.concat(arcs, ignore_index=True)
        p = (p
             + geom_path(data=arc_df, mapping=aes(x="x", y="y", group="arc_id"),
                         colour="#e87c4f", size=gg_linewidth(0.5), linetype="dashed",
                         arrow=arrow(length=gg_unit_pt(5), type="open", ends="both"))
             + geom_label(data=cov_df, mapping=aes(x="mx", y="my", label="display"),
                          size=edge_font, fill="#fff5f0", label_size=0, colour="#993c1d",
                          label_padding=0.3, label_r=0.18))
    return p
##########################################################################################
# MODEL PLOT (batch)
##########################################################################################
def plot_cfa(model, **kwargs):
    """
    Path diagrams of a CFA/SEM model in every layout x display combination
    (port of rwf::plot_cfa).

    Parameters:
    model (SEMFit): A model fitted with cfa() or sem().
    **kwargs: Passed to plot_cfa_gg().

    Returns:
    dict: {"<layout>_<mode>": plotnine.ggplot}, e.g. "circle_estimates",
    "tree_standard_estimates", "spring_parameters_with_equality_constraints"
    (spelled as rwf spells it). Combinations that fail are skipped with a
    printed message.

    Examples:
    >>> from pwf._sem import cfa, simulate_data
    >>> model_sim = '''LATENT1=~X1+X2+X3
    ...             LATENT2=~X4+X5+X6'''
    >>> df = simulate_data(model=model_sim, model_type="cfa", return_type="data.frame",
    ...                    sample_nobs=100)
    >>> model = '''LATENT1=~X1+a*X2+a*X3
    ...         LATENT2=~X4+b*X5+b*X6'''
    >>> fit = cfa(model=model, data=df)
    >>> plots = plot_cfa(model=fit)
    >>> list(plots)
    >>> plots["tree_standard_estimates"]
    """
    layouts = ["circle", "tree", "spring"]
    whats = ["est", "std", "eq"]
    what_key = {"est": "estimates", "std": "standard_estimates", "eq": "parameters_with_equality_constraints"}
    plots = {}
    for lay in layouts:
        for wh in whats:
            key = f"{lay}_{what_key[wh]}"
            try:
                plots[key] = plot_cfa_gg(model, what=wh, layout=lay, **kwargs)
            except Exception as exc:  # noqa: BLE001 - rwf also skips diagrams it cannot draw
                print(f"Skipping {key}: {exc}")
    return plots
##########################################################################################
# MODEL
##########################################################################################
def _summary_text(model, fit_indices):
    """A short text summary of the model, in place of lavaan's summary() print."""
    fit = fit_indices["fit"]
    if isinstance(model, OrdinalSEM):
        # DWLS and ULS have lavaan's standard test only: no scaled line
        scaled = [f"Scaled chi-square: {fit['chisq.scaled']:.3f}    df: {fit['df.scaled']:.3f}    "
                  f"p: {fit['pvalue.scaled']:.4f}"] if "chisq.scaled" in fit.index else []
        head = [f"Estimator: {model.estimator}    Observations: {model.n}    "
                f"Free parameters: {model.npar}",
                f"Chi-square: {fit['chisq']:.3f}    df: {fit['df']:.0f}    p: {fit['pvalue']:.4f}"]
        return "\n".join(head + scaled + [
            f"CFI: {fit['cfi']:.3f}    TLI: {fit['tli']:.3f}    RMSEA: {fit['rmsea']:.3f} "
            f"[{fit['rmsea.ci.lower']:.3f}, {fit['rmsea.ci.upper']:.3f}]    SRMR: {fit['srmr']:.3f}"])
    lines = [
        f"Estimator: ML    Observations: {model.n}    Free parameters: {len(model.free)}"
        + (f"    Equality constraints: {len(model.free) - model.npar}" if model.npar < len(model.free) else ""),
        f"Chi-square: {fit['chisq']:.3f}    df: {fit['df']:.0f}    p: {fit['pvalue']:.4f}",
        f"CFI: {fit['cfi']:.3f}    TLI: {fit['tli']:.3f}    RMSEA: {fit['rmsea']:.3f} "
        f"[{fit['rmsea.ci.lower']:.3f}, {fit['rmsea.ci.upper']:.3f}]    SRMR: {fit['srmr']:.3f}",
    ]
    return "\n".join(lines)


def _exogenous_flags(model, parameters):
    """
    lavaan's exo column: 1 for the variances, covariances and means fixed at the predictors' sample values
    (fixed.x), 0 for every other row (with fixed.x = FALSE the predictors' rows are free, so 0).
    """
    exo = {(prm.lhs, prm.op, prm.rhs) for prm in model.table if getattr(prm, "exo", False)}
    return [int((lhs, op, rhs) in exo) for lhs, op, rhs in zip(parameters["lhs"], parameters["op"], parameters["rhs"])]


def _matrices_text(estimates):
    """The model matrices as text for the log; a multi-group fit's under each group's label."""
    def block(matrices):
        return "\n".join(f"{k}:\n{v}" for k, v in matrices.items())

    if estimates and all(isinstance(v, dict) for v in estimates.values()):
        return "\n".join(f"{label}:\n{block(matrices)}" for label, matrices in estimates.items())
    return block(estimates)


def _group_report(model):
    """
    rwf's report_cfa pieces that differ for a multi-group fit: r_squared (a column
    r_squared.<group> per group, R's data.frame names), sample_covariance (the groups side by side,
    columns X1, ..., Xp, X1.1, ...), the group frame and predict (the data columns V1, ..., Vp and
    the factor scores, the groups one after another).
    """
    rsquare = model.rsquare()
    names = r_make_names([f"r_squared.{label}" for label in rsquare])
    r_squared = pd.DataFrame({name: pd.Series(values)
                              for name, values in zip(names, rsquare.values())})
    observed = [f"X{k + 1}" for k in range(len(model.observed))]
    columns = observed + [f"{name}.{g}" for g in range(1, len(model.groups)) for name in observed]
    sample_covariance = pd.DataFrame(np.hstack(model.sample_cov), columns=columns)
    group = pd.DataFrame({"GROUP_COLUMN": model.group, "GROUPS": model.groups,
                          "NGROUPS": len(model.groups), "OBSERVATIONS": model.n_g,
                          "ORIGINAL_OBSERVATIONS": model.n_original, "TOTAL": model.n})
    data_part = model.data.reset_index(drop=True)
    # rbind.data.frame of the matrices
    data_part.columns = [f"V{k + 1}" for k in range(data_part.shape[1])]
    scores = pd.concat(list(model.predict().values()), ignore_index=True)
    return r_squared, sample_covariance, group, pd.concat([data_part, scores], axis=1)


def report_cfa(model, file=None, w=10, h=10):
    """
    Full report of a fitted CFA/SEM model (port of rwf::report_cfa): R
    squared, fit indices, parameter estimates, modification indices, sample
    covariance, (un)standardized model matrices, factor scores and path
    diagrams, optionally written to <file>_diagram.pdf, <file>.log and
    <file>.xlsx.

    Parameters:
    model (SEMFit): A model fitted with cfa() or sem() (rwf: a lavaan object).
    file (str, optional): Output filename without extension.
    w, h (float, optional): PDF page size in inches. Defaults to 10, 10.

    Returns:
    dict: r_squared, fit_indices (lavaan's fitMeasures), parameters
    (parameterEstimates with standardized values and R squared),
    modification_indices, sample_covariance (columns X1, X2, ... in the
    order of the observed variables), unstandardized_estimates and
    standardized_estimates (dicts of model matrices), group (empty: one
    group), predict (data and factor scores, only for the cases used, with
    the items named X1, X2, ... and the rows numbered 1 to n) and call, as
    in rwf. Of a multi-group fit (cfa(..., group=...)) as rwf's: r_squared
    has a column r_squared.<group> per group, the estimates are dicts by
    group, sample_covariance has the groups side by side (X1, ..., X1.1,
    ...), group has a row per group (GROUP_COLUMN, GROUPS, NGROUPS,
    OBSERVATIONS, ORIGINAL_OBSERVATIONS, TOTAL), and predict the data
    columns V1, V2, ... and the factor scores, the groups one after another;
    the diagrams draw every group's edges at the same places, as rwf's.

    Unlike rwf, the diagrams are not drawn on the screen (rwf prints them to
    the open device); they are in the PDF and in plot_cfa().

    Examples:
    rwf's example; its file goes into a new temporary folder (rwf: R's temporary folder).

    >>> import os, shutil, tempfile
    >>> from pwf._sem import cfa, simulate_data
    >>> from pwf.functions_generate_data import generate_missing
    >>> folder = tempfile.mkdtemp()
    >>> file = os.path.join(folder, "cfa")
    >>> model = "LATENT=~ITEM1+ITEM2+ITEM3+ITEM4+ITEM5"
    >>> df = simulate_data(model=model, model_type="cfa", return_type="data.frame",
    ...                    sample_nobs=100)
    >>> df = generate_missing(df=df)
    >>> fit = cfa(model=model, data=df, missing="ML")
    >>> report_cfa(model=fit)
    >>> report_cfa(model=fit, file=file)
    >>> shutil.rmtree(folder)  # R removes its temporary folder when the session ends
    """
    _check_model(model)
    grouped = isinstance(model, _GroupFit)
    if grouped:
        r_squared, sample_covariance, group, predict = _group_report(model)
    else:
        r_squared = pd.DataFrame({"r_squared": pd.Series(model.rsquare())})
    fit_indices = pd.DataFrame({"fit": pd.Series(model.fit_measures())})
    if isinstance(model, OrdinalSEM):
        parameters = model.parameter_estimates(remove_eq=False, rsquare=True)
    else:
        # rwf's remove.eq = FALSE and remove.ineq = FALSE: the user's ==, < and > rows too
        parameters = model.parameter_estimates(remove_eq=False, remove_ineq=False)
    if "exo" not in parameters.columns:  # rwf's parameterEstimates() has lavaan's exo column after rhs (or label)
        after = "label" if "label" in parameters.columns else "rhs"
        parameters.insert(parameters.columns.get_loc(after) + 1, "exo", _exogenous_flags(model, parameters))
    modification_indices = model.modification_indices()
    unstandardized_estimates = model.inspect("est")
    standardized_estimates = model.inspect("std")
    if not grouped:
        # rwf's data.frame(model@SampleStats@cov): a matrix without names, so X1, X2, ... and
        # rows 1, 2, ...
        observed_names = [f"X{k + 1}" for k in range(len(model.observed))]
        # under missing = "ml" lavaan's SampleStats@cov is the pairwise covariance times
        # (N - 1) / N, not the EM estimate the fit uses (_start_cov holds it)
        covariance = model._start_cov if getattr(model, "missing", None) == "ml" \
            else model.sample_cov
        sample_covariance = pd.DataFrame(np.asarray(covariance), columns=observed_names)
        group = pd.DataFrame()
        # rwf's data.frame(model@Data@X, lavaan::predict(model)): the data columns are
        # X1, X2, ... as well
        data = model.ordered_data if isinstance(model, OrdinalSEM) else model.data
        data_part = data.reset_index(drop=True)
        data_part.columns = [f"X{k + 1}" for k in range(data_part.shape[1])]
        try:
            scores = model.predict().reset_index(drop=True)
        except NotImplementedError as error:
            # a fit whose factor scores are not ported (none since lavaan's GHK integration is):
            # keep the other nine components rather than lose the whole report, and say what
            # is missing
            warnings.warn(f"report_cfa: the factor scores are not computed, so predict holds the "
                          f"data only ({error})")
            scores = pd.DataFrame(index=data_part.index)
        predict = pd.concat([data_part, scores], axis=1)
    call_lines = getattr(model, "r_call", None) or _lavaan_call("sem", None, model.model_syntax, None, model.std_lv,
                                                                  "listwise", False)
    call_string = "\n".join(call_lines)
    call = pd.DataFrame({"call": call_lines})
    result = {
        "r_squared": r_squared, "fit_indices": fit_indices, "parameters": parameters,
        "modification_indices": modification_indices, "sample_covariance": sample_covariance,
        "unstandardized_estimates": unstandardized_estimates, "standardized_estimates": standardized_estimates,
        "group": group, "predict": predict, "call": call,
    }

    plots = plot_cfa(model)
    report_pdf(plotlist=list(plots.values()), file=file, title="diagram", w=w, h=h, print_plot=False)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        for section, output in [
            ("SUMMARY", _summary_text(model, fit_indices)), ("R_SQUARED", r_squared),
            ("FIT INDICES", fit_indices), ("PARAMETERS", parameters),
            ("UNSTANDARDIZED PARAMETERS", _matrices_text(unstandardized_estimates)),
            ("STANDARDIZED PARAMETERS", _matrices_text(standardized_estimates)),
            ("SAMPLE COVARIANCE", sample_covariance), ("CALL", call_string),
        ]:
            output_separator(section, output=output)
    write_txt(buffer.getvalue().rstrip("\n"), file=file)

    if file is not None:
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:  # the op cells ("=~") stay text: _write_sheet
            excel_critical_value(r_squared, writer, sheet="R_Squared")  # rwf: the names are row names
            excel_critical_value(fit_indices, writer, sheet="Fit_Indices")
            excel_critical_value(parameters, writer, sheet="Parameters")
            excel_critical_value(modification_indices, writer, sheet="Modification_Indices")
            excel_critical_value(group, writer, sheet="Groups")
            excel_matrix(sample_covariance, writer, sheet="Sample_Covariance")
            excel_matrix(predict, writer, sheet="Scores")
            excel_critical_value(call, writer, sheet="Call")
    return result
##########################################################################################
# SIMULATE CFA FROM COEFFICIENTS
##########################################################################################
def _future_seeds(count):
    """
    The per-element seeds of future.apply::future_lapply(future.seed = TRUE) after set.seed(s): the stream is the
    L'Ecuyer-CMRG state that RNGkind("L'Ecuyer-CMRG") would give (the session generator's own state when it is
    that kind), element i takes nextRNGSubStream of it and the stream moves on with nextRNGStream. The session
    generator is left as R leaves it: two draws further, which the two next_random_seed() calls of
    future_lapply and make_rng_seeds use up.
    """
    try:
        from ._r_random import RRandom, get_rng, next_rng_stream, next_rng_substream
    except ImportError:
        from _r_random import RRandom, get_rng, next_rng_stream, next_rng_substream
    rng = get_rng()
    if rng.kind == "L'Ecuyer-CMRG":
        stream = rng.random_seed
    else:
        scratch = RRandom()
        scratch.random_seed = rng.random_seed
        stream = scratch.rng_kind("L'Ecuyer-CMRG").random_seed
    seeds = []
    for _ in range(count):
        seeds.append(next_rng_substream(stream))
        stream = next_rng_stream(stream)
    rng.sample_int(1, 1)
    rng.sample_int(1, 1)
    return seeds


def simulate_cfa_fit(model_sim=None, model=None, df=None, minnobs=50, maxnobs=1000, stepping=10,
                     file=None, w=10, h=10):
    """
    Fit a CFA to one simulated data set for each sample size and collect its
    fit indices (port of rwf::simulate_cfa_fit). Each sample size gets one
    data set and one fit, so the curves also show sampling noise; no power is
    computed. Data come either from model_sim (lavaan syntax with fixed
    values, simulated with simulate_data) or from df (multivariate normal
    data with its means and pairwise covariance matrix, drawn with
    simulate_correlation_from_sample: no rows are resampled, so its
    non-normality is lost).

    The draws are R's, as rwf's: rwf runs the sample sizes with future.apply
    (future.seed = TRUE), which gives every sample size its own L'Ecuyer-CMRG
    stream (nextRNGSubStream of the stream before it, the first from the
    session generator's first draw) and uses up two draws of the session
    generator. After pwf.set_seed(s) the results equal those of
    set.seed(s); simulate_cfa_fit(...) in R, the session generator
    included. The sizes still run one after another.

    Parameters:
    model_sim (str, optional): Model with fixed values, e.g. "F =~ 1*x1 + 0.8*x2".
    model (str): Model with free parameters, fitted at every sample size.
    df (pandas.DataFrame, optional): Observed data whose means and covariance
        matrix the simulated data take.
    minnobs, maxnobs, stepping (int, optional): Sample sizes from minnobs to
        maxnobs in steps of stepping. Defaults to 50, 1000, 10.
    file (str, optional): Output filename (without extension) for a PDF and
        an Excel workbook. Unlike rwf, which also draws every scatter plot on
        the screen (with or without file), pwf only writes them to the PDF.
    w, h (float, optional): PDF page size in inches. Defaults to 10, 10.

    Returns:
    list: [sim_results (DataFrame, one row per sample size: observations and
    every fit index), plots (dict of scatter plots, one per fit index
    against sample size)].

    Examples:
    rwf's example; the files go into a new temporary folder (rwf: R's temporary folder).

    >>> import os, shutil, tempfile
    >>> from pwf._sem import simulate_data
    >>> from pwf.functions_plot import plot_multiplot
    >>> folder = tempfile.mkdtemp()
    >>> file = os.path.join(folder, "report")
    >>> model_sim = "LATENT =~ 1*X1 + 0.5*X2 + 1.5*X3 + 1.5*X4 + X5"
    >>> model = "LATENT =~ X1 + X2 + X3 + X4 + X5"
    >>> # from known population parameters
    >>> result = simulate_cfa_fit(model_sim=model_sim, model=model,
    ...                           minnobs=50, maxnobs=1000, stepping=100, file=file)
    >>> plot_multiplot(plotlist=list(result[1].values())[:2], cols=2)
    >>> # from the means and covariance matrix of observed data
    >>> df = simulate_data(model=model_sim, model_type="cfa", return_type="data.frame",
    ...                    sample_nobs=1000)
    >>> result = simulate_cfa_fit(model=model, df=df, minnobs=50, maxnobs=500, stepping=150)
    >>> result[0][["observations", "cfi", "rmsea"]]
    >>> shutil.rmtree(folder)  # R removes its temporary folder when the session ends
    """
    try:
        from ._r_random import get_rng
    except ImportError:
        from _r_random import get_rng
    sizes = list(range(minnobs, maxnobs + 1, stepping))
    rng = get_rng()
    seeds = _future_seeds(len(sizes))
    session = rng.random_seed  # R's workers draw from their own streams, the session generator is untouched
    rows = []
    try:
        for nobs, seed in zip(sizes, seeds):
            rng.random_seed = seed
            if model_sim is not None:
                sim = simulate_data(model_sim, sample_nobs=nobs, orthogonal=True, model_type="cfa")
            if df is not None:  # as rwf, df wins when both are given (model_sim's draws are still used up)
                sim = simulate_correlation_from_sample(df, nrows=nobs)
            row = {"observations": nobs}
            row.update(cfa(model, sim).fit_measures())
            rows.append(row)
    finally:
        rng.random_seed = session
    sim_results = pd.DataFrame(rows)
    plot_data = remove_nc(sim_results, remove_rows=True, aggressive=False, remove_cols=True,
                          remove_zero_variance=True)
    combinations = pd.DataFrame({"x": ["observations"] * len(plot_data.columns), "y": list(plot_data.columns)})
    combinations = combinations[combinations["y"] != "observations"]
    plots = plot_scatterplot(df=plot_data, combinations=combinations)

    if file is not None:
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            excel_generic_format(sim_results, writer, sheet="simulation")
        report_pdf(plotlist=[p for p in plots.values() if p is not None], w=w, h=h, file=file, print_plot=False)
    return [sim_results, plots]
##########################################################################################
# EXAMPLES
##########################################################################################
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    print("=" * 80, "\nplot_cfa_gg / plot_cfa\n", "=" * 80, sep="")
    data = simulate_data("LATENT1 =~ 1*X1 + 0.8*X2 + 0.6*X3; LATENT2 =~ 1*X4 + 0.7*X5 + 0.9*X6",
                         sample_nobs=200, seed=12345)
    fit_multi = cfa("LATENT1 =~ X1 + X2 + X3; LATENT2 =~ X4 + X5 + X6", data)
    print(list(plot_cfa(fit_multi)))

    print("\n" + "=" * 80, "\nreport_cfa\n", "=" * 80, sep="")
    data2 = simulate_data("LATENT =~ 1*ITEM1 + 0.8*ITEM2 + 0.7*ITEM3 + 0.9*ITEM4 + 0.6*ITEM5", sample_nobs=200, seed=1)
    result = report_cfa(cfa("LATENT =~ ITEM1 + ITEM2 + ITEM3 + ITEM4 + ITEM5", data2))
    print(result["parameters"])

    print("\n" + "=" * 80, "\nsimulate_cfa_fit\n", "=" * 80, sep="")
    sim_result = simulate_cfa_fit(model_sim="LATENT =~ 1*X1 + 0.5*X2 + 1.5*X3 + 1.5*X4 + X5",
                                  model="LATENT =~ X1 + X2 + X3 + X4 + X5", minnobs=50, maxnobs=250, stepping=100)
    print(sim_result[0][["observations", "chisq", "cfi", "rmsea"]])
