import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import xgboost as xgb  # noqa: E402

from conftest import REFERENCE_DIR, _load_reference, assert_matches_reference  # noqa: E402
from pwf import ml_xgboost  # noqa: E402

# Same splits and features as xgb_cases in tests/reference/make_reference.R; the models themselves
# were trained in R and saved as xgboost JSON, so both sides read identical trees.
XGB_CASES = {
    "classification": ("admission", "admit", ["gre", "gpa", "rank"]),
    "regression": ("insurance", "charges", ["age", "bmi", "children"]),
}


@pytest.fixture(params=list(XGB_CASES))
def case(request, load_data):
    name = request.param
    data, label, features = XGB_CASES[name]
    df = load_data(data)
    booster = xgb.Booster(model_file=str(REFERENCE_DIR / f"xgb_{name}.json"))
    return name, booster, df.iloc[300:400].reset_index(drop=True), label, features


def evals_from_reference(log):
    """The evaluation log R stores in the model, as the evals_result dict xgboost.train fills in Python."""
    result = {}
    for column in log.columns.drop("iter"):
        data, metric = column.split("_", 1)
        result.setdefault(data, {})[metric] = log[column].tolist()
    return result


def test_report_xgboost(case, reference):
    name, booster, test, label, _ = case
    log = reference(f"report_xgboost_{name}_evaluation_log")
    report = ml_xgboost.report_xgboost(booster, validation_data=test, label=label, file=None,
                                       evals_result=evals_from_reference(log))
    result = report["result"]
    # split gains are float32 in xgboost; R and Python read them from different dump formats
    assert_matches_reference(result["importance"], reference(f"report_xgboost_{name}_importance"), rtol=1e-6)
    assert_matches_reference(result["model_summary"],
                             reference(f"report_xgboost_{name}_model_summary", dtype={"value": str}))
    # predictions are float32 in xgboost
    assert_matches_reference(result["validation_metrics"], reference(f"report_xgboost_{name}_validation_metrics"),
                             rtol=1e-5)
    predicted = reference(f"report_xgboost_{name}_predicted")
    np.testing.assert_allclose(report["predicted"], predicted["predicted"], rtol=1e-6)
    np.testing.assert_array_equal(report["observed"], predicted["observed"])
    assert_matches_reference(result["evaluation_log"], log)
    assert report["feature_names"] == XGB_CASES[name][2]
    assert {"regression", "depth", "cover", "weight", "error", "importance"} <= set(report["plots"])
    assert ("performance" in report["plots"]) == (name == "classification")
    # the order of rwf's legend: reshape2::melt's factor, not sorted as text
    assert report["plots"]["importance"].data["Metric"].cat.categories.tolist() == ["Gain", "Cover", "Frequency"]


def test_leaf_depths(case, reference):
    name, booster, *_ = case
    assert_matches_reference(ml_xgboost._leaf_depths(booster), reference(f"report_xgboost_{name}_depth"),
                             rtol=1e-6)


def test_plot_trees_xgboost(case, reference, tmp_path):
    name, booster, test, _, features = case
    out = ml_xgboost.plot_trees_xgboost(booster, train=test[features], file=str(tmp_path / "trees"))
    expected_nodes = reference(f"plot_trees_xgboost_{name}_nodes", keep_default_na=False)
    assert out["nodes"]["abs.node.position"].tolist() == expected_nodes["abs.node.position"].astype(str).tolist()
    for got, want in zip(out["nodes"]["Text"], expected_nodes["Text"]):
        got_lines, want_lines = got.split("\n"), want.split("\n")
        assert [g.split(" (")[0] for g in got_lines] == [w.split(" (")[0] for w in want_lines]
        # same notation as R's format(digits = 5); values agree to float32 precision
        assert ["e+" in g for g in got_lines] == ["e+" in w for w in want_lines]
        got_values = [float(g.split(" (")[1].rstrip(")")) for g in got_lines]
        want_values = [float(w.split(" (")[1].rstrip(")")) for w in want_lines]
        np.testing.assert_allclose(got_values, want_values, rtol=1e-6)
    expected_edges = reference(f"plot_trees_xgboost_{name}_edges")
    assert list(zip(out["edges"]["From"], out["edges"]["To"])) == list(zip(expected_edges["From"].astype(str),
                                                                           expected_edges["To"].astype(str)))
    with open(out["file"], encoding="utf-8") as handle:
        page = handle.read()
    assert page.count("<rect") == len(expected_nodes)


def test_report_xgboost_writes_files(load_data, tmp_path):
    df = load_data("admission")
    train, test = df.iloc[:300], df.iloc[300:400]
    dtrain = xgb.DMatrix(train[["gre", "gpa", "rank"]], label=train["admit"])
    evals = {}
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2, "nthread": 1}, dtrain, 5,
                        evals=[(dtrain, "train")], evals_result=evals, verbose_eval=False)
    file = str(tmp_path / "xgb")
    ml_xgboost.report_xgboost(booster, validation_data=test, label="admit", file=file, title="test",
                              evals_result=evals)
    sheets = list(pd.read_excel(f"{file}.xlsx", sheet_name=None))
    assert sheets == ["Confusion Matrix", "Model Summary", "Validation Metrics", "Feature Importance",
                      "Hyperparameters", "Evaluation Log"]
    assert (tmp_path / "xgb_test.pdf").exists()


def test_report_xgboost_early_stopping_matches_rwf(load_data, reference, tmp_path):
    """A model trained with early stopping (in R, saved as JSON): rwf's best iteration and "data-metric: score",
    predictions up to the best iteration (R's predict() default), <file>_.pdf for the default title "" and the
    validation metrics' "#0.000" format."""
    booster = xgb.Booster(model_file=str(REFERENCE_DIR / "xgb_early_stop.json"))
    test = load_data("admission").iloc[300:400].reset_index(drop=True)
    log = reference("report_xgboost_early_stop_evaluation_log")
    file = str(tmp_path / "xgboost")
    report = ml_xgboost.report_xgboost(booster, validation_data=test, label="admit", file=file,
                                       evals_result=evals_from_reference(log))
    result = report["result"]
    assert_matches_reference(result["model_summary"],
                             reference("report_xgboost_early_stop_model_summary", dtype={"value": str}))
    assert_matches_reference(result["validation_metrics"], reference("report_xgboost_early_stop_validation_metrics"),
                             rtol=1e-6)  # predictions are float32
    assert (tmp_path / "xgboost_.pdf").exists()
    from openpyxl import load_workbook
    sheet = load_workbook(f"{file}.xlsx")["Validation Metrics"]
    assert sheet["C3"].number_format == "#0.000"


def unnamed_booster(max_depth=2, rounds=5):
    """A booster trained on a matrix without column names, whose trees split first on the third column."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 3))
    y = (x[:, 2] + 0.3 * x[:, 0] + rng.normal(scale=0.3, size=400) > 0).astype(float)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": max_depth, "nthread": 1},
                        xgb.DMatrix(x, label=y), rounds)
    return booster, x, y


def features_value(report):
    summary = report["result"]["model_summary"]
    return summary.loc[summary["Statistic"] == "Features", "value"].item()


def test_report_xgboost_unnamed_model_keeps_each_importance():
    """As rwf: a model without feature names gets xgboost's names f0, f1, ..., each with its own importance, not
    the tree table's names, which come in the order of each feature's first split."""
    booster, _, _ = unnamed_booster()
    report = ml_xgboost.report_xgboost(booster, file=None)
    assert report["feature_names"] == ["f0", "f1", "f2"]
    assert features_value(report) == "3"
    importance = report["result"]["importance"]
    gain = booster.get_score(importance_type="total_gain")
    total = sum(gain.values())
    assert dict(zip(importance["Feature"], importance["Gain"])) == pytest.approx({f: g / total for f, g in gain.items()})
    assert importance["Feature"][0] == "f2"
    # a model that splits on one column still has three features
    one_split, _, _ = unnamed_booster(max_depth=1, rounds=1)
    report = ml_xgboost.report_xgboost(one_split, file=None)
    assert report["result"]["importance"]["Feature"].tolist() == ["f2"]
    assert features_value(report) == "3"


def test_report_xgboost_unnamed_model_scores_validation_data():
    booster, x, y = unnamed_booster()
    test = pd.DataFrame({"outcome": y[:100], "a": x[:100, 0], "b": x[:100, 1], "c": x[:100, 2]})
    report = ml_xgboost.report_xgboost(booster, validation_data=test, label="outcome", file=None)
    np.testing.assert_array_equal(report["predicted"], booster.predict(xgb.DMatrix(x[:100])))
    assert report["feature_names"] == ["a", "b", "c"]
    assert report["result"]["importance"]["Feature"][0] == "c"
    with pytest.raises(ValueError, match="the model has no feature names and 3 features, but validation_data has 4 "
                                         "columns besides label"):
        ml_xgboost.report_xgboost(booster, validation_data=test.assign(extra=1.0), label="outcome", file=None)
    with pytest.raises(ValueError, match="Could not infer predictor columns"):
        ml_xgboost.report_xgboost(booster, validation_data=test[["outcome"]], label="outcome", file=None)
    with pytest.raises(ValueError, match="label must be provided"):
        ml_xgboost.report_xgboost(booster, validation_data=test, file=None)


def iris_report(name):
    """report_xgboost of a model rwf trained on iris (make_reference.R), on its saved test set."""
    booster = xgb.Booster(model_file=str(REFERENCE_DIR / f"xgb_iris_{name}.json"))
    test = _load_reference(f"xgb_iris_{name}_test")
    return ml_xgboost.report_xgboost(booster, validation_data=test, label="y", file=None)


def test_report_xgboost_multi_class_validation_matches_rwf(reference):
    """A multi:softprob model predicts a matrix: rwf plots it and writes no validation metrics."""
    report = iris_report("multi")
    assert list(report["plots"]) == reference("report_xgboost_iris_multi_plots")["plot"].tolist()
    expected = reference("report_xgboost_iris_multi_predicted").to_numpy()
    np.testing.assert_allclose(report["predicted"], expected, rtol=1e-6)
    assert "validation_metrics" not in report["result"]
    assert_matches_reference(report["result"]["importance"],
                             reference("report_xgboost_iris_multi_importance"), rtol=1e-6)


# xgboost 3.5 warns that gblinear is deprecated (through its logging callback); not a pwf warning
@pytest.mark.filterwarnings("ignore:.*`booster=gblinear` is deprecated:UserWarning")
def test_report_xgboost_gblinear_matches_rwf(reference):
    """booster = "gblinear": no depth plots, importance is Feature and Weight (the coefficients)."""
    report = iris_report("gblinear")
    assert list(report["plots"]) == reference("report_xgboost_iris_gblinear_plots")["plot"].tolist()
    # the float32 weights read as doubles, as R reads them
    assert_matches_reference(report["result"]["importance"],
                             reference("report_xgboost_iris_gblinear_importance"), rtol=1e-12)
    metrics = reference("report_xgboost_iris_gblinear_validation_metrics")
    assert_matches_reference(report["result"]["validation_metrics"], metrics, rtol=1e-6)


# xgboost 3.5 warns that gblinear is deprecated (through its logging callback); not a pwf warning
@pytest.mark.filterwarnings("ignore:.*`booster=gblinear` is deprecated:UserWarning")
def test_report_xgboost_multi_class_gblinear_fails_as_rwf(reference):
    """A multi-class linear model: xgb.importance gives Feature, Weight and Class, each feature once
    per class, and rwf's importance plot then fails with "factor level [4] is duplicated"."""
    booster = xgb.Booster(model_file=str(REFERENCE_DIR / "xgb_iris_multi_gblinear.json"))
    names = ["Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"]
    importance = ml_xgboost._importance(booster, names)
    assert_matches_reference(importance, reference("report_xgboost_iris_multi_gblinear_importance"),
                             rtol=1e-12)
    test = _load_reference("xgb_iris_multi_test")
    with pytest.raises(ValueError, match=r"factor level \[4\] is duplicated"):
        ml_xgboost.report_xgboost(booster, validation_data=test, label="y", file=None)


def _data_matrix_validation(reference):
    """The validation rows of the data.matrix() case of make_reference.R, with R's column types:
    size a factor with an unused level, colour text and flag logical (both with missing values), x
    numbers."""
    data = reference("xgb_data_matrix_data")
    data["size"] = pd.Categorical(data["size"], categories=["small", "medium", "large", "huge"])
    return data.iloc[160:].reset_index(drop=True)


def test_report_xgboost_scores_factors_text_and_logicals_as_rwf(reference):
    """rwf's report_xgboost scores validation_data through data.matrix(): a factor by its levels
    (an unused one counted), text by the levels R sorts (a < A < b < B), a logical as 0 and 1,
    missing values missing. The model was trained in R on data.matrix() of the same columns; a text
    column failed with a ValueError."""
    from pwf import _rcompat
    validation = _data_matrix_validation(reference)
    assert pd.api.types.is_string_dtype(validation["colour"]) and validation["flag"].dtype == object
    features = ["size", "colour", "flag", "x"]
    codes = reference("report_xgboost_data_matrix_codes").to_numpy(dtype=float)
    np.testing.assert_array_equal(_rcompat.r_data_matrix(validation[features]), codes)
    booster = xgb.Booster(model_file=str(REFERENCE_DIR / "xgb_data_matrix.json"))
    report = ml_xgboost.report_xgboost(booster, validation_data=validation, label="y", file=None)
    names = reference("report_xgboost_data_matrix_feature_names")["feature"].tolist()
    assert report["feature_names"] == names
    predicted = reference("report_xgboost_data_matrix_predicted")
    np.testing.assert_array_equal(report["observed"], predicted["observed"])
    # predictions are float32 in xgboost
    np.testing.assert_allclose(report["predicted"], predicted["predicted"], rtol=1e-6)
    assert_matches_reference(report["result"]["validation_metrics"],
                             reference("report_xgboost_data_matrix_validation_metrics"), rtol=1e-6)
    performance = report["plots"]["performance"]
    assert_matches_reference(performance["cut_performance"],
                             reference("report_xgboost_data_matrix_cut_performance"), rtol=1e-6)
    confusion = reference("report_xgboost_data_matrix_confusion_matrix", dtype=str,
                          keep_default_na=False)
    table = performance["confusion_matrix"]
    assert table.index.tolist() == confusion["row"].tolist()
    assert table.columns.tolist() == confusion.columns[1:].tolist()
    assert table.to_numpy().tolist() == confusion.iloc[:, 1:].to_numpy().tolist()


def test_r_data_matrix_follows_r():
    """R's data.matrix() of the other column types: numbers as they are (pandas' missing integers
    too), a logical column without missing values (numpy bools) 0 and 1, a categorical with every
    value missing NaN, no columns an empty matrix."""
    from pwf import _rcompat
    frame = pd.DataFrame({"n": pd.array([1, None, 3], dtype="Int64"), "b": [True, False, True],
                          "c": pd.Categorical([None, None, None], categories=["x", "y"]),
                          "t": ["Zeta", "alpha", "Alpha"]})
    expected = [[1, 1, np.nan, 3], [np.nan, 0, np.nan, 1], [3, 1, np.nan, 2]]
    np.testing.assert_array_equal(_rcompat.r_data_matrix(frame), expected)
    assert _rcompat.r_data_matrix(frame[[]]).shape == (3, 0)


def test_r_data_matrix_keeps_the_numbers_of_object_columns(reference):
    """pandas' object columns as the R columns they stand for: numbers (an object column, as a frame
    filled a row at a time has) stay numbers, as in R's numeric column, and numbers among text are
    R's text of them, sorted with it ("10" < "2" < "2.5" < "a" < "TRUE"). The numbers of an object
    column were the ranks of their values, which report_xgboost then scored."""
    from pwf import _rcompat
    frame = pd.DataFrame({"num": pd.Series([0.5, 10, None, 2.25, -3, 1e6], dtype=object),
                          "int": pd.Series([3, None, 1, 2, 10, 7], dtype=object),
                          "mixed": [2, 10, "a", 2.5, None, True]})
    expected = reference("data_matrix_object_columns").to_numpy(dtype=float)
    np.testing.assert_array_equal(_rcompat.r_data_matrix(frame), expected)
