# -*- coding: utf-8 -*-
"""
Reports for xgboost models (port of rwf ML_XGBOOST.R): a combined diagram
of all trees (plot_trees_xgboost) and a report of the model's structure,
training log, feature importance and validation performance
(report_xgboost).

Differences from rwf:
  - The model is a Python xgboost.Booster (from xgboost.train) or a
    scikit-learn style XGBModel, whose booster is used.
  - A Python Booster does not keep its evaluation log, call or the
    parameters it was trained with, as R's does. Pass them to
    report_xgboost with evals_result (the dict that xgboost.train fills),
    params and call; otherwise the parameters are read from the model's
    configuration and the log is empty.
  - plot_trees_xgboost draws the same merged tree diagram as
    xgb.plot.multi.trees into a self-contained HTML file with an SVG
    image, instead of a DiagrammeR widget (no Graphviz needed).
"""
##########################################################################################
# LOAD SYSTEM
##########################################################################################
import html
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from plotnine import (
    ggplot, aes, geom_point, geom_line, geom_col, labs, coord_flip, position_dodge,
)

try:  # plotnine's theme_bw with ggplot2's left-aligned title
    from ._rcompat import theme_bw
except ImportError:
    from _rcompat import theme_bw
try:
    from ._rcompat import gg_linewidth, gg_point, r_data_matrix, r_number
    from .functions_excel import excel_confusion_matrix, excel_critical_value
    from .functions_plot import report_pdf
    from .functions_strings import str_aes
    from .functions_train_test import result_confusion_performance
    from .glm_linear_regression import plot_scatterplot
except ImportError:
    from _rcompat import gg_linewidth, gg_point, r_data_matrix, r_number
    from functions_excel import excel_confusion_matrix, excel_critical_value
    from functions_plot import report_pdf
    from functions_strings import str_aes
    from functions_train_test import result_confusion_performance
    from glm_linear_regression import plot_scatterplot
##########################################################################################
# HELPERS
##########################################################################################
def _booster(model):
    if isinstance(model, xgb.Booster):
        return model
    if hasattr(model, "get_booster"):
        return model.get_booster()
    raise TypeError("model must be an xgboost Booster from xgboost.train (or an XGBModel)")


def _r_format(values, digits=5):
    """
    R's format(x, digits = 5) of a numeric vector: enough significant digits (at most `digits`)
    for every element, a common number of decimals, fixed or scientific notation, whichever is
    narrower (fixed on a tie), right-justified to a common width.
    """
    values = [float(v) for v in values]
    decimals, significant_max = 0, 1
    for v in values:
        if v == 0 or not np.isfinite(v):
            continue
        mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
        significant = len(mantissa.replace("-", "").replace(".", "").rstrip("0") or "0")
        significant_max = max(significant_max, significant)
        decimals = max(decimals, significant - 1 - int(exponent))
    fixed = [f"{v:.{decimals}f}" for v in values]
    scientific = [f"{v:.{significant_max - 1}e}" for v in values]
    strings = fixed if max(map(len, fixed)) <= max(map(len, scientific)) else scientific
    width = max(len(s) for s in strings)
    return [s.rjust(width) for s in strings]


def _tree_table(booster):
    """xgb.model.dt.tree: one row per node (Tree, Node, ID, Feature, Yes, No, Gain, Cover)."""
    table = booster.trees_to_dataframe()
    return table[["Tree", "Node", "ID", "Feature", "Split", "Yes", "No", "Missing", "Gain", "Cover"]]
##########################################################################################
# TREE PLOT
##########################################################################################
def _multi_trees(booster, features_keep=10):
    """Nodes and edges of xgb.plot.multi.trees: all trees merged by node position."""
    tree = _tree_table(booster).copy()
    position = {}
    for row in tree.itertuples():
        if row.Node == 0:
            position[row.ID] = "0"
    pending = [r for r in tree.itertuples() if r.Node == 0]
    while pending:
        children = []
        for row in pending:
            if isinstance(row.Yes, str):
                position[row.Yes] = position[row.ID] + "_0"
                position[row.No] = position[row.ID] + "_1"
                children.append(row.Yes)
                children.append(row.No)
        pending = [r for r in tree.itertuples() if r.ID in set(children)]
    tree["abs.node.position"] = tree["ID"].map(position)
    gains = tree.groupby(["abs.node.position", "Feature"], sort=False)["Gain"].sum().reset_index()
    nodes = []
    for node_position, group in gains.groupby("abs.node.position", sort=False):
        keep = group.head(features_keep)
        labels = [f"{f} ({g})" for f, g in zip(keep["Feature"], _r_format(keep["Gain"]))]
        nodes.append({"abs.node.position": node_position, "Text": "\n".join(labels)})
    nodes = pd.DataFrame(nodes)
    splits = tree[tree["Feature"] != "Leaf"]
    edges = pd.concat([
        pd.DataFrame({"From": splits["abs.node.position"], "To": splits["abs.node.position"] + "_0"}),
        pd.DataFrame({"From": splits["abs.node.position"], "To": splits["abs.node.position"] + "_1"}),
    ], ignore_index=True).drop_duplicates().reset_index(drop=True)
    return nodes, edges


def _tree_svg(nodes, edges):
    """Left-to-right layered drawing of the merged tree, as SVG."""
    depth = {p: p.count("_") for p in nodes["abs.node.position"]}
    by_depth = {}
    for p in nodes["abs.node.position"]:
        by_depth.setdefault(depth[p], []).append(p)
    lines = {p: t.split("\n") for p, t in zip(nodes["abs.node.position"], nodes["Text"])}
    char_w, line_h, pad, gap_x, gap_y = 7.2, 15, 8, 60, 16
    widths = {p: max(len(line) for line in lines[p]) * char_w + 2 * pad for p in lines}
    heights = {p: len(lines[p]) * line_h + 2 * pad for p in lines}
    column_w = {d: max(widths[p] for p in ps) for d, ps in by_depth.items()}
    x0, coords = {}, {}
    x = 10
    for d in sorted(by_depth):
        x0[d] = x
        x += column_w[d] + gap_x
    column_h = {d: sum(heights[p] for p in ps) + gap_y * (len(ps) - 1) for d, ps in by_depth.items()}
    total_h = max(column_h.values()) + 20
    for d, ps in by_depth.items():
        y = (total_h - column_h[d]) / 2
        for p in ps:
            coords[p] = (x0[d], y)
            y += heights[p] + gap_y
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{x:.0f}" height="{total_h:.0f}" '
             'font-family="Helvetica, Arial, sans-serif" font-size="12">',
             '<defs><marker id="vee" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="9" markerHeight="9" '
             'orient="auto"><path d="M0,0 L10,5 L0,10 L3,5 z" fill="DimGray"/></marker></defs>']
    for start, end in zip(edges["From"], edges["To"]):
        if start not in coords or end not in coords:
            continue
        (sx, sy), (ex, ey) = coords[start], coords[end]
        parts.append(f'<line x1="{sx + widths[start]:.1f}" y1="{sy + heights[start] / 2:.1f}" x2="{ex:.1f}" '
                     f'y2="{ey + heights[end] / 2:.1f}" stroke="DimGray" marker-end="url(#vee)"/>')
    for p, (nx, ny) in coords.items():
        parts.append(f'<rect x="{nx:.1f}" y="{ny:.1f}" width="{widths[p]:.1f}" height="{heights[p]:.1f}" '
                     'fill="beige" stroke="DimGray"/>')
        for i, line in enumerate(lines[p]):
            parts.append(f'<text x="{nx + pad:.1f}" y="{ny + pad + (i + 0.8) * line_h:.1f}" '
                         f'xml:space="preserve">{html.escape(line)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def plot_trees_xgboost(model, train, file="xgboost"):
    """
    Draw all trees of an xgboost model merged into one diagram, keeping the
    10 most important features per position, and save it as <file>.html
    (port of rwf::plot_trees_xgboost, which uses xgb.plot.multi.trees).

    Parameters:
    model (xgboost.Booster or XGBModel): The model.
    train (pandas.DataFrame or array): Training data; its column names label
        the features when the model has none and the counts match.
    file (str, optional): Output filename without extension, relative to
        the working directory or absolute. Defaults to "xgboost".

    Returns:
    dict: file (path written), nodes (abs.node.position, Text) and edges
    (From, To) of the diagram.

    Examples:
    rwf's example (in rwf its plot_trees_xgboost calls are commented out). R's MASS::Boston is not
    shipped by pwf, so the regression model uses df_insurance; the files go into a new temporary
    folder (rwf: R's temporary folder).

    >>> import os, shutil, tempfile
    >>> import xgboost
    >>> folder = tempfile.mkdtemp()
    >>> infert_formula = "case ~ education + spontaneous + induced"
    >>> insurance_formula = "charges ~ age + bmi + children"
    >>> train_test_classification = k_fold(df=df_infert, model_formula=infert_formula)
    >>> train_test_regression = k_fold(df=df_insurance, model_formula=insurance_formula)
    >>> fold = train_test_classification["xgb"]["f1"]
    >>> xgb_classification = xgboost.train(
    ...     {"eta": 0.1, "nthread": 8, "objective": "binary:logistic"}, fold["train"],
    ...     num_boost_round=20, evals=[(d, name) for name, d in fold["watchlist"].items()])
    >>> fold = train_test_regression["xgb"]["f1"]
    >>> xgb_regression = xgboost.train(
    ...     {"eta": 0.3, "nthread": 8}, fold["train"], num_boost_round=20,
    ...     evals=[(d, name) for name, d in fold["watchlist"].items()])
    >>> plot_trees_xgboost(model=xgb_classification, train=train_test_classification["xgb"]["f1"],
    ...                    file=os.path.join(folder, "Classification"))
    >>> plot_trees_xgboost(model=xgb_regression, train=train_test_regression["xgb"]["f1"],
    ...                    file=os.path.join(folder, "Regression"))
    >>> shutil.rmtree(folder)  # R removes its temporary folder when the session ends
    """
    booster = _booster(model)
    columns = list(getattr(train, "columns", []))
    if not booster.feature_names and columns and booster.num_features() == len(columns):
        booster = booster.copy()
        booster.feature_names = [str(c) for c in columns]
    nodes, edges = _multi_trees(booster, features_keep=10)
    path = os.path.abspath(f"{file}.html")
    page = ("<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>xgboost trees</title></head>\n"
            f"<body style=\"margin:0\">\n{_tree_svg(nodes, edges)}\n</body></html>\n")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(page)
    return {"file": path, "nodes": nodes, "edges": edges}
##########################################################################################
# XGBOOST REPORT
##########################################################################################
def _is_linear(booster):
    """True for booster = "gblinear", which has no trees."""
    config = json.loads(booster.save_config())["learner"]
    return config["gradient_booster"]["name"] == "gblinear"


def _leaf_depths(booster):
    """xgb.plot.deepness(plot = FALSE): one row per leaf with ID, Tree, Depth, Cover, Weight."""
    if _is_linear(booster):  # rwf's tryCatch drops the depth plots of a linear model
        return pd.DataFrame(columns=["ID", "Tree", "Depth", "Cover", "Weight"])
    tree = _tree_table(booster)
    parent = {}
    for row in tree[tree["Feature"] != "Leaf"].itertuples():
        parent[row.Yes] = row.ID
        parent[row.No] = row.ID
    rows = []
    for row in tree[tree["Feature"] == "Leaf"].itertuples():
        depth, node = 1, row.ID
        while node in parent:
            node, depth = parent[node], depth + 1
        rows.append({"ID": row.ID, "Tree": int(row.Tree), "Depth": depth, "Cover": row.Cover, "Weight": row.Gain})
    depths = pd.DataFrame(rows, columns=["ID", "Tree", "Depth", "Cover", "Weight"])
    return depths.sort_values(["Tree", "ID"], kind="mergesort").reset_index(drop=True)


def _importance(booster, feature_names):
    """
    xgb.importance: for a tree model Feature, Gain, Cover, Frequency (shares), by decreasing Gain;
    for a linear model Feature and Weight (the coefficients, by decreasing absolute value), and
    Class when the model has several output groups.
    """
    if _is_linear(booster):
        return _linear_importance(booster, feature_names)
    tree = _tree_table(booster)
    splits = tree[tree["Feature"] != "Leaf"]
    if splits.empty:
        return pd.DataFrame(columns=["Feature", "Gain", "Cover", "Frequency"])
    grouped = splits.groupby("Feature", sort=False).agg(Gain=("Gain", "sum"), Cover=("Cover", "sum"),
                                                        Frequency=("Gain", "size"))
    grouped = grouped / grouped.sum()
    if feature_names and all(str(f).startswith("f") and str(f)[1:].isdigit() for f in grouped.index):
        grouped.index = [feature_names[int(str(f)[1:])] for f in grouped.index]
    grouped = grouped.rename_axis("Feature").reset_index()
    return grouped.sort_values("Gain", ascending=False, kind="mergesort").reset_index(drop=True)


def _linear_importance(booster, feature_names):
    """xgb.importance of a gblinear model: the weights, n_features per output group, bias last."""
    model = json.loads(booster.save_raw("json"))["learner"]["gradient_booster"]["model"]
    n_features = booster.num_features()
    names = list(feature_names) if feature_names else [f"f{i}" for i in range(n_features)]
    # the model keeps float32 weights, which R reads as doubles: 0.011080552 is 0.0110805518925...
    weights = np.asarray(model["weights"], dtype=np.float32).astype(float)
    groups = len(weights) // (n_features + 1)
    weights = weights[:n_features * groups].reshape(n_features, groups)
    importance = pd.DataFrame({"Feature": np.repeat(names, groups), "Weight": weights.ravel()})
    if groups > 1:
        importance["Class"] = np.tile(np.arange(groups), n_features)
        importance = importance.sort_values(["Class", "Weight"], kind="mergesort",
                                            key=lambda c: c if c.name == "Class" else -c.abs())
    else:
        importance = importance.sort_values("Weight", key=lambda c: -c.abs(), kind="mergesort")
    return importance.reset_index(drop=True)


def _config_parameters(booster):
    """Training parameters from the model's configuration (Python boosters do not keep the ones given)."""
    config = json.loads(booster.save_config())["learner"]
    params = {"objective": config["objective"]["name"]}
    gradient_booster = config.get("gradient_booster", {})
    for section in ("gbtree_train_param", "tree_train_param"):
        params.update(gradient_booster.get(section, {}))
    return params


def report_xgboost(model, validation_data=None, label=None, file="xgboost", w=10, h=10, base_size=10, title="",
                   fast=False, evals_result=None, params=None, call=None):
    """
    Report of an xgboost model (port of rwf::report_xgboost): structure of
    the trees, training log, feature importance and, with validation data,
    predictions, validation metrics and (for classification) cut-point
    performance. With file, the plots go to <file>_<title>.pdf (<file>_.pdf for the
    default title "", as rwf's report_pdf) and the tables to <file>.xlsx.

    Parameters:
    model (xgboost.Booster or XGBModel): The model.
    validation_data (pandas.DataFrame, optional): Data with the model's
        features and the label column. As R's data.matrix(), a factor
        (categorical) column becomes its codes, a text column the codes of
        its sorted levels and a logical column 0 and 1. For a model trained
        on a matrix without column names, its columns other than label are
        the predictors, in the training order, and there must be as many as
        the model has features; without validation_data, such a model's
        features are named f0, f1, ..., as xgboost names them.
    label (str, optional): Outcome column of validation_data.
    file (str, optional): Output filename without extension; None writes
        nothing. Defaults to "xgboost", as in rwf.
    w, h (float, optional): PDF page size in inches. Default 10.
    base_size (float, optional): Base font size. Default 10.
    title (str, optional): Added to plot titles and the PDF name.
    fast (bool, optional): Leave the evaluation log out of the workbook.
    evals_result (dict, optional): Python only: the dict xgboost.train(...,
        evals_result=...) filled, e.g. {"train": {"logloss": [...]}}; gives
        the evaluation log (R keeps it in the model).
    params (dict, optional): Python only: the parameters the model was
        trained with; defaults to those in the model's configuration.
    call (str, optional): Python only: text of the training call.

    Returns:
    dict: plots (regression, performance, depth, cover, weight, error,
    importance), result (importance, parameters, model_call,
    evaluation_log, model_summary, validation_metrics), observed,
    predicted, feature_names, as in rwf.

    Examples:
    rwf's example. R's MASS::Boston is not shipped by pwf, so the regression model uses
    df_insurance; the files go into a new temporary folder (rwf: R's temporary folder).

    >>> import os, shutil, tempfile
    >>> import xgboost
    >>> folder = tempfile.mkdtemp()
    >>> infert_formula = "case ~ education + spontaneous + induced"
    >>> insurance_formula = "charges ~ age + bmi + children"
    >>> train_test_classification = k_fold(df=df_infert, model_formula=infert_formula)
    >>> train_test_regression = k_fold(df=df_insurance, model_formula=insurance_formula)
    >>> fold = train_test_classification["xgb"]["f1"]
    >>> evals_classification = {}
    >>> xgb_classification = xgboost.train(
    ...     {"objective": "binary:logistic"}, fold["train"], num_boost_round=20,
    ...     evals=[(d, name) for name, d in fold["watchlist"].items()],
    ...     evals_result=evals_classification)
    >>> fold = train_test_regression["xgb"]["f1"]
    >>> evals_regression = {}
    >>> xgb_regression = xgboost.train(
    ...     {}, fold["train"], num_boost_round=20,
    ...     evals=[(d, name) for name, d in fold["watchlist"].items()],
    ...     evals_result=evals_regression)
    >>> report_xgboost(model=xgb_classification,
    ...                validation_data=train_test_classification["f"]["test"]["f1"],
    ...                label=train_test_classification["outcome"],
    ...                file=os.path.join(folder, "Classification"),
    ...                evals_result=evals_classification)
    >>> report_xgboost(model=xgb_regression,
    ...                validation_data=train_test_regression["f"]["test"]["f1"],
    ...                label=train_test_regression["outcome"],
    ...                file=os.path.join(folder, "Regression"), evals_result=evals_regression)
    >>> shutil.rmtree(folder)  # R removes its temporary folder when the session ends
    """
    booster = _booster(model)
    if validation_data is not None and (label is None or label not in validation_data.columns):
        raise ValueError("label must be provided and exist in validation_data")
    plots, result = {}, {}
    observed = predicted = None
    objective = json.loads(booster.save_config())["learner"]["objective"]["name"]
    is_regression = objective.startswith(("reg:", "count:", "survival:"))

    # the features in the model's order, as rwf: the model's own names; for a model trained on a matrix without
    # column names, the predictors of validation_data in their order; without validation_data, the names xgboost
    # gives such a model (f0, f1, ...). Not the tree table's names: they come in the order of each one's first split
    feature_names = list(booster.feature_names or [])
    if not feature_names and validation_data is not None:
        feature_names = [c for c in validation_data.columns if c != label]
        if feature_names and booster.num_features() != len(feature_names):
            raise ValueError(f"the model has no feature names and {booster.num_features()} features, but "
                             f"validation_data has {len(feature_names)} columns besides label: give only the label "
                             "and the predictors, in the training order")
    elif not feature_names:
        feature_names = [f"f{i}" for i in range(booster.num_features())]

    if validation_data is not None:
        if not feature_names:
            raise ValueError("Could not infer predictor columns. Provide validation_data with predictor columns "
                             "and label.")
        missing = [f for f in feature_names if f not in validation_data.columns]
        if missing:
            raise ValueError("validation_data is missing required features: " + ", ".join(missing))
        observed = validation_data[label].to_numpy()
        # R's data.matrix(): factors and text become their codes, logicals 0 and 1
        matrix = xgb.DMatrix(r_data_matrix(validation_data[feature_names]),
                             feature_names=feature_names if booster.feature_names else None)
        # R's predict() stops at the best iteration of a model trained with early stopping; Booster.predict uses all
        best = int(booster.attr("best_iteration")) if booster.attr("best_iteration") is not None else None
        predicted = booster.predict(matrix, iteration_range=(0, best + 1) if best is not None else (0, 0))
        frame = pd.DataFrame({"observed": observed})
        if predicted.ndim == 2 and predicted.shape[1] > 1:  # data.frame() names a matrix's columns
            for i in range(predicted.shape[1]):
                frame[f"predicted.{i + 1}"] = predicted[:, i]
        else:
            frame["predicted"] = predicted.ravel()
        plots["regression"] = plot_scatterplot(frame)
        # a multi-class model predicts a matrix: rwf finds it not comparable and writes no metrics
        numeric = (pd.api.types.is_numeric_dtype(validation_data[label])
                   and predicted.size == len(observed))
        observed_float = observed.astype(float) if numeric else None
        if numeric and is_regression:
            error = predicted - observed_float
            keep = ~np.isnan(error)
            r = np.corrcoef(observed_float[keep], predicted[keep])[0, 1]
            result["validation_metrics"] = pd.DataFrame({
                "Metric": ["N", "RMSE", "MAE", "Mean error", "R squared"],
                "value": [keep.sum(), np.sqrt(np.mean(error[keep] ** 2)), np.mean(np.abs(error[keep])),
                          np.mean(error[keep]), r ** 2]})
        elif (numeric and np.isin(observed_float[~np.isnan(observed_float)], [0, 1]).all()
              and ((predicted >= 0) & (predicted <= 1)).all()):
            from sklearn.metrics import roc_auc_score
            keep = ~np.isnan(observed_float) & ~np.isnan(predicted)
            y = observed_float[keep]
            p = np.clip(predicted[keep], 1e-15, 1 - 1e-15)
            try:
                auc = roc_auc_score(y, p)
            except ValueError:
                auc = np.nan
            result["validation_metrics"] = pd.DataFrame({
                "Metric": ["N", "AUC", "Log loss", "Accuracy (cut-off 0.5)"],
                "value": [len(y), auc, -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                          np.mean((p >= 0.5) == y)]})
        if not is_regression:
            try:
                plots["performance"] = result_confusion_performance(observed=observed, predicted=predicted)
            except Exception:  # noqa: BLE001 - rwf also drops the cut-point plot when it cannot be made
                pass

    params = _config_parameters(booster) if params is None else dict(params)
    result["parameters"] = pd.DataFrame({"Hyperparameter": list(params), "value": [str(v) for v in params.values()]})
    result["model_call"] = pd.DataFrame({"Parameters": ["Call"], "value": [call.replace(" ", "") if call else np.nan]})

    evaluation_log = pd.DataFrame()
    if evals_result:
        columns = {f"{data}_{metric}": values for data, metrics in evals_result.items() for metric, values in metrics.items()}
        evaluation_log = pd.DataFrame({"iter": np.arange(1, len(next(iter(columns.values()))) + 1), **columns})
    result["evaluation_log"] = evaluation_log

    best_iteration = getattr(booster, "best_iteration", None) if "best_iteration" in booster.attributes() else None
    best_score = booster.attributes().get("best_score")
    if best_score is not None:
        best_score = r_number(float(f"{float(best_score):.4g}"))  # signif(best_score, 4)
        if evals_result:  # R names it by the monitored data and metric: the last of each, as early stopping's
            last_data = list(evals_result)[-1]
            best_score = f"{last_data}-{list(evals_result[last_data])[-1]}: {best_score}"
    result["model_summary"] = pd.DataFrame({
        "Statistic": ["Objective", "Boosting rounds", "Features", "Best iteration", "Best score"],
        "value": [objective, str(booster.num_boosted_rounds()), str(len(feature_names)),
                  str(best_iteration + 1) if best_iteration is not None else np.nan,
                  best_score if best_score is not None else np.nan]})

    depths = _leaf_depths(booster)
    if len(depths):
        for column in ["Depth", "Cover", "Weight"]:
            plots[column.lower()] = (ggplot(depths, aes(y=column, x="Tree"))
                                     + geom_point(alpha=0.1, **gg_point(base_size))  # ggplot2 4
                                     + labs(x="Tree", y=column, title="") + theme_bw(base_size=base_size))
    if len(evaluation_log):
        error_df = evaluation_log.melt(id_vars="iter", var_name="Metric", value_name="value")
        error_df = error_df.rename(columns={"iter": "Iteration"})
        error_df["Metric"] = [str_aes(m) for m in error_df["Metric"]]
        plots["error"] = (ggplot(error_df, aes(y="value", x="Iteration", color="Metric"))
                          + geom_line(size=gg_linewidth(base_size / 15))  # ggplot2's linewidth
                          + labs(x="Iteration", y="Metric Value", title=f"Training Log: {title}")
                          + theme_bw(base_size=base_size))

    importance = _importance(booster, feature_names)
    result["importance"] = importance
    metrics = [c for c in ["Gain", "Cover", "Frequency", "Weight"] if c in importance.columns]
    if len(importance):
        order = importance.sort_values(metrics[0], kind="mergesort")["Feature"].tolist()
        repeated = [i for i, name in enumerate(order) if name in order[:i]]
        if repeated:  # rwf's factor() fails on a feature named in several classes (gblinear)
            raise ValueError(f"factor level [{repeated[0] + 1}] is duplicated")
        long = importance.melt(id_vars="Feature", value_vars=metrics,
                               var_name="Metric", value_name="value").rename(columns={"Feature": "Factor"})
        long["Factor"] = pd.Categorical(long["Factor"], categories=order)
        # reshape2::melt's variable is a factor in column order, not sorted as text
        long["Metric"] = pd.Categorical(long["Metric"], categories=metrics)
        plots["importance"] = (ggplot(long, aes(y="value", x="Factor", fill="Metric"))
                               + geom_col(position=position_dodge(), colour="white",
                                          size=gg_linewidth(base_size / 22))
                               + labs(x="Predictor", y="Relative Importance", title=f"Importance {title}")
                               + theme_bw(base_size=base_size) + coord_flip())

    if file is not None and plots:
        figures = []
        for value in plots.values():
            if isinstance(value, dict):
                figures += [v for v in value.values() if hasattr(v, "draw") or hasattr(v, "savefig")]
            elif value is not None:
                figures.append(value)
        report_pdf(plotlist=figures, file=file, title=title, w=w, h=h, print_plot=False)  # rwf: <file>_<title>.pdf
    if file is not None:
        filename = f"{file}.xlsx"
        if os.path.exists(filename):
            os.remove(filename)
        with pd.ExcelWriter(filename, engine="xlsxwriter") as writer:
            performance = plots.get("performance")
            if isinstance(performance, dict) and performance.get("confusion_matrix") is not None:
                excel_confusion_matrix(performance["confusion_matrix"], writer)
            excel_critical_value(result["model_summary"], writer, sheet="Model Summary", numFmt="#0.00")
            if "validation_metrics" in result:
                excel_critical_value(result["validation_metrics"], writer, sheet="Validation Metrics", numFmt="#0.000")
            if len(importance):
                excel_critical_value(importance, writer, sheet="Feature Importance", numFmt="#0.00")
            if len(result["parameters"]):
                excel_critical_value(result["parameters"], writer, sheet="Hyperparameters", numFmt="#0.00")
            if not fast and len(evaluation_log):
                excel_critical_value(evaluation_log, writer, sheet="Evaluation Log", numFmt="#0.00")
    return {"plots": plots, "result": result, "observed": observed, "predicted": predicted,
            "feature_names": feature_names}
