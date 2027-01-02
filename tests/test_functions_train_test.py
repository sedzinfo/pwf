import matplotlib

matplotlib.use("Agg")

import re  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from conftest import assert_matches_reference  # noqa: E402
from pwf import functions_train_test  # noqa: E402

# Same cases as confusion_cases in tests/reference/make_reference.R
CONFUSION_CASES = {
    "perfect": dict(observed=[0, 0, 0, 1, 1, 1, 1], predicted=[0, 0, 0, 1, 1, 1, 1]),
    "positive_0": dict(observed=[0, 0, 0, 1, 1, 1, 1], predicted=[0, 0, 0, 1, 1, 1, 0], positive=0),
    "positive_1": dict(observed=[0, 0, 0, 1, 1, 1, 1], predicted=[0, 0, 0, 1, 1, 1, 0], positive=1),
    "majority": dict(observed=["no"] * 40 + ["yes"] * 10,
                     predicted=["no"] * 35 + ["yes"] * 5 + ["no"] * 3 + ["yes"] * 7),
    "no_positive_predictions": dict(observed=["a", "a", "b", "b"], predicted=["a", "a", "a", "a"]),
}


@pytest.mark.parametrize("case", CONFUSION_CASES)
def test_plot_confusion_extended_data(case, reference):
    p = functions_train_test.plot_confusion_extended(**CONFUSION_CASES[case])
    expected = reference(f"plot_confusion_extended_{case}", keep_default_na=False, na_values=["NA"])
    assert_matches_reference(p.data, expected)


def test_plot_confusion_extended_draws(tmp_path):
    p = functions_train_test.plot_confusion_extended(**CONFUSION_CASES["majority"], title="test")
    p.save(tmp_path / "confusion.png", width=5, height=5, verbose=False)
    assert (tmp_path / "confusion.png").stat().st_size > 0


def test_plot_confusion_extended_needs_two_classes():
    with pytest.raises(ValueError, match="binary"):
        functions_train_test.plot_confusion_extended(observed=[1, 2, 3], predicted=[1, 2, 3])


TRAIN_TEST_CASES = {
    "numbers": dict(observed=[1, 2, 3, 4, 5, 10], predicted=[1, 2, 3, 4, 5, 11]),
    "ordinal": dict(observed=[1, 2, 2, 2, 2, 3, 3, 1, 2], predicted=[1, 1, 2, 2, 2, 3, 2, 2, 3]),
    "labels": dict(observed=["no", "no", "yes", "yes", "no"], predicted=["no", "yes", "yes", "no", "no"]),
}


def test_confusion_counts_a_categorical_by_its_labels():
    # rwf's test-FUNCTIONS_TRAIN_TEST.R: a factor in one vector only no longer adds its codes as classes
    for observed, predicted in [([0, 0, 1, 1, 0], pd.Categorical([0, 1, 1, 1, 0])),
                                (pd.Categorical([0, 0, 1, 1, 0]), [0, 1, 1, 1, 0])]:
        counts = functions_train_test.confusion(observed=observed, predicted=predicted)
        assert counts.index.tolist() == ["0", "1"]
        assert counts.columns.tolist() == ["0", "1"]
        assert counts.to_numpy().tolist() == [[2, 0], [1, 2]]
    counts = functions_train_test.confusion(observed=pd.Categorical(["no", "yes", "yes"]),
                                            predicted=["no", "no", "yes"])
    assert counts.index.tolist() == ["no", "yes"]
    assert counts.to_numpy().tolist() == [[1, 1], [0, 1]]


@pytest.mark.parametrize("case", TRAIN_TEST_CASES)
def test_confusion_matrix_percent_matches_rwf(case, reference):
    table = functions_train_test.confusion_matrix_percent(**TRAIN_TEST_CASES[case])
    expected = reference(f"confusion_matrix_percent_{case}", dtype=str, keep_default_na=False)
    assert table.index.tolist() == expected["row"].tolist()
    assert table.columns.tolist() == expected.columns[1:].tolist()
    assert table.to_numpy().tolist() == expected.iloc[:, 1:].to_numpy().tolist()


@pytest.mark.parametrize("observed, predicted, rows, columns, last", [
    # rwf::confusion_matrix_percent (R 4.6.2): data.frame() makes the row names unique with
    # make.unique, the columns keep their names
    (["p", "q", "p", "q"], ["p", "q", "q", "q"], ["p", "q", "sum", "p.1"],
     ["p", "q", "sum", "p"], ["0.50", "1.00", "1.00", "0.75"]),
    (["sum", "a", "a"], ["sum", "a", "sum"], ["a", "sum", "sum.1", "p"],
     ["a", "sum", "sum", "p"], ["0.50", "1.00", "1.00", "0.67"]),
    (["p", "sum", "p.1", "p"], ["p", "sum", "p", "p.1"], ["p", "p.1", "sum", "sum.1", "p.2"],
     ["p", "p.1", "sum", "sum", "p"], ["0.50", "0.00", "1.00", "1.00", "0.50"]),
    (["sum.1", "sum", "x"], ["sum.1", "sum", "sum"], ["sum", "sum.1", "x", "sum.2", "p"],
     ["sum", "sum.1", "x", "sum", "p"], ["1.00", "1.00", "0.00", "1.00", "0.67"]),
])
def test_confusion_matrix_percent_makes_row_names_unique_as_rwf(observed, predicted, rows, columns,
                                                                last):
    table = functions_train_test.confusion_matrix_percent(observed, predicted)
    assert table.index.tolist() == rows
    assert table.columns.tolist() == columns
    assert table.iloc[-1].tolist() == last


@pytest.mark.parametrize("case", TRAIN_TEST_CASES)
def test_compute_proportion_accurate_matches_rwf(case, reference):
    result = functions_train_test.compute_proportion_accurate(**TRAIN_TEST_CASES[case])
    assert_matches_reference(result, reference(f"compute_proportion_accurate_{case}"), rtol=1e-12)


@pytest.mark.parametrize("step", [0.1, 0.05])
def test_result_confusion_performance_matches_rwf(step, reference):
    data = reference("confusion_performance_data")
    result = functions_train_test.result_confusion_performance(data["observed"], data["predicted"], step=step)
    label = round(step * 100)
    assert_matches_reference(result["cut_performance"], reference(f"confusion_performance_{label}_cut_performance"),
                             rtol=1e-12, atol=1e-12)
    assert result["cut"].tolist() == pytest.approx(reference(f"confusion_performance_{label}_cut")["cut"].tolist())


def test_plot_roc_matches_proc(reference):
    """
    pROC's AUC and DeLong's CI with the direction of predicted (not pROC's automatic one) and rwf's
    captions, for the data as they are, turned around (an AUC below 50%) and with missing values.
    """
    data = reference("confusion_performance_data")
    expected = reference("plot_roc_auc")
    missing = data.astype({"observed": float})
    missing.loc[[2, 39], "observed"] = np.nan  # R's rows 3 and 40
    missing.loc[[4, 76, 119], "predicted"] = np.nan  # R's rows 5, 77 and 120
    variants = {"as_is": data, "reversed": data.assign(predicted=1 - data["predicted"]), "missing": missing}
    for variant, d in variants.items():
        rows = expected[expected["variant"] == variant]
        plots = functions_train_test.plot_roc(d["observed"], d["predicted"])
        assert list(plots) == ["1, 0", "0, 1"]
        keep = d["observed"].notna() & d["predicted"].notna()
        observed = np.array([str(int(v)) for v in d["observed"][keep]])
        predicted = d["predicted"][keep].to_numpy()
        for (_, row), plot in zip(rows.iterrows(), plots.values(), strict=True):
            control = str(int(row["control"]))
            case = "0" if control == "1" else "1"
            roc = functions_train_test._roc(observed, predicted, control, case, row["direction"])
            assert roc["auc"] == pytest.approx(row["auc"], rel=1e-12)
            assert roc["ci"][0] == pytest.approx(row["ci_lower"], rel=1e-9)
            assert roc["ci"][2] == pytest.approx(row["ci_upper"], rel=1e-9)
            assert plot.labels.caption == row["caption"]


def test_plot_roc_draws_the_lines_of_rwf(reference):
    """
    What ggplot2 draws: the points of each curve in their order (those with the same specificity join as steps,
    not as the teeth of a saw) and the line of chance, which goes from corner to corner.
    """
    data = reference("confusion_performance_data")
    expected = reference("plot_roc_lines")
    missing = data.astype({"observed": float})
    missing.loc[[2, 39], "observed"] = np.nan
    missing.loc[[4, 76, 119], "predicted"] = np.nan
    variants = {"as_is": data, "reversed": data.assign(predicted=1 - data["predicted"]), "missing": missing}
    for variant, d in variants.items():
        for name, plot in functions_train_test.plot_roc(d["observed"], d["predicted"]).items():
            rows = expected[(expected["variant"] == variant) & (expected["plot"] == name)]
            figure = plot.draw()
            curve, chance = (layer.data for layer in plot.layers)
            np.testing.assert_allclose(curve[["x", "y"]].to_numpy(float), rows[["x", "y"]].to_numpy(), atol=1e-12)
            assert chance[["intercept", "slope"]].to_numpy(float).tolist() == [[1, 1]]
            axes = figure.axes[0]
            (x0, y0), (x1, y1) = axes.collections[-1].get_segments()[0]
            np.testing.assert_allclose([x0, x1], axes.get_xlim())
            np.testing.assert_allclose([y0, y1], axes.get_ylim())


def test_cut_performance_plot_has_the_series_of_rwf(reference):
    """The series in the order of the table's columns, as reshape2::melt's factor, each with ggplot2's color."""
    data = reference("confusion_performance_data")
    expected = reference("cut_performance_series", dtype=str)
    plot = functions_train_test.result_confusion_performance(data["observed"], data["predicted"])["plot_performance"]
    assert plot.data["variable"].cat.categories.tolist() == expected["series"].tolist()
    plot.draw()
    drawn = plot.layers[0].data.drop_duplicates("group").sort_values("group")
    assert [color.upper() for color in drawn["color"]] == expected["color"].tolist()
    assert drawn["linetype"].tolist() == functions_train_test._r_linetypes(len(expected))


def test_plot_roc_captions_of_small_cases():
    """rwf's captions (R 4.6.2, pROC 1.19.1, 21/12): no CI with one case; perfect predictions and text labels."""
    plots = functions_train_test.plot_roc(observed=[0, 0, 0, 1], predicted=[0.1, 0.2, 0.3, 0.9])
    assert {name: plot.labels.caption for name, plot in plots.items()} == {
        "1, 0": "Observations:4\nAUC:100%\n95% CI:NA% to NA%\nControl Level:1\nDirection:>",
        "0, 1": "Observations:4\nAUC:100%\n95% CI:NA% to NA%\nControl Level:0\nDirection:<",
    }
    plots = functions_train_test.plot_roc(observed=["no", "yes", None, "yes", "no", "yes"],
                                          predicted=[0.2, 0.7, 0.5, np.nan, 0.4, 0.6])
    assert {name: plot.labels.caption for name, plot in plots.items()} == {
        "yes, no": "Observations:4\nAUC:100%\n95% CI:100% to 100%\nControl Level:yes\nDirection:>",
        "no, yes": "Observations:4\nAUC:100%\n95% CI:100% to 100%\nControl Level:no\nDirection:<",
    }


def test_plot_roc_needs_two_classes():
    """rwf stops unless observed has two classes."""
    for observed in ([0, 1, 2, 0, 1, 2], [1, 1, 1, 1, 1, 1]):
        with pytest.raises(ValueError, match="two classes"):
            functions_train_test.plot_roc(observed=observed, predicted=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


@pytest.mark.parametrize("case", ["two", "one"])
def test_recode_scale_dummy_matches_rwf(case, reference):
    data = reference("recode_scale_dummy_data")
    data = data if case == "two" else data.iloc[:, :3]
    result = functions_train_test.recode_scale_dummy(data)
    assert_matches_reference(result, reference(f"recode_scale_dummy_{case}"), rtol=1e-12)


def test_plot_separability_matches_rwf(reference):
    """as.factor() levels (-1, 1, 2, 10) and R's density of each class over the range of all predictions."""
    import numpy as np
    data = reference("plot_separability_data")
    p = functions_train_test.plot_separability(data["observed"], data["predicted"], title="T")
    labels = reference("plot_separability_labels")
    assert p.labels.get("title", None) == labels["title"].iloc[0]
    assert p.labels.get("caption", None) == labels["caption"].iloc[0]
    expected = reference("plot_separability_density", dtype={"observed": str})
    assert list(p.data["observed"].cat.categories) == list(dict.fromkeys(expected["observed"]))
    p.draw()
    density = p.layers[0].data.sort_values(["group", "x"], kind="stable")
    levels = list(p.data["observed"].cat.categories)
    assert [levels[g - 1] for g in density["group"]] == expected["observed"].tolist()
    np.testing.assert_allclose(density["x"], expected["x"], rtol=1e-13)
    np.testing.assert_allclose(density["y"], expected["density"], rtol=1e-11, atol=1e-14)


def test_r_cut_labels_match_rwf(reference):
    """R's cut(1:n, breaks = k, labels = FALSE), which k_fold and k_sample shuffle into folds."""
    import numpy as np
    for (n, k), labels in reference("cut_labels").groupby(["n", "k"], sort=False):
        np.testing.assert_array_equal(functions_train_test._r_cut_labels(n, k), labels["label"], err_msg=f"{n} {k}")


def test_k_fold_matches_rwf(reference, load_data, capsys):
    """The folds are random, their sizes are not: the printed lines are rwf's."""
    import numpy as np
    import pwf
    pwf.set_seed(1)  # as set.seed(1) before rwf's run: the draws are R's, from the session generator
    result = functions_train_test.k_fold(load_data("insurance"), "charges ~ age + bmi + smoker", k=7)
    assert capsys.readouterr().out.splitlines() == reference("k_fold_printed")["line"].tolist()
    parts = reference("k_fold_parts").iloc[0]
    assert ",".join(result["variables"]) == parts["variables"] and ",".join(result["predictors"]) == parts["predictors"]
    assert result["outcome"] == parts["outcome"] and len(result["index"]) == parts["n_index"]
    rows = np.sort(np.concatenate([result["f"]["index"][f"f{i}"] for i in range(1, 8)]))
    np.testing.assert_array_equal(rows, np.arange(1, 1339))  # every row is in one test set
    assert result["xgb"]["f1"]["test"].num_row() == len(result["f"]["test"]["f1"])


def test_k_sample_matches_rwf(reference, capsys):
    """k_sample's halving into train, test and validation (and its "Validation:" count), and R's failure on a
    fold too small to split."""
    import pwf
    pwf.set_seed(1)  # as set.seed(1) before rwf's run: the draws are R's, from the session generator
    for _, row in reference("k_sample_printed").iterrows():
        n = int(row["n"])
        frame = pd.DataFrame({"y": range(1, n + 1), "x": [2 * v for v in range(1, n + 1)]})
        if row["line"].startswith("ERROR: "):
            with pytest.raises(IndexError, match=re.escape(row["line"][len("ERROR: "):])):
                functions_train_test.k_sample(frame, "y ~ x", k=1)
            capsys.readouterr()
        else:
            result = functions_train_test.k_sample(frame, "y ~ x", k=1)
            assert capsys.readouterr().out == row["line"] + "\n", n
            # rwf fixed in 5dd59f4: yvalidation holds the outcomes of the validation set, not of the test set
            pd.testing.assert_series_equal(result["xgb"]["fold1"]["yvalidation"],
                                           result["f"]["validation"]["fold1"]["y"])


def test_plot_confusion_matches_rwf(reference):
    """rwf's tiles, counts, class order (numbers by value, text by R's collation) and caption, and its colors:
    ggplot2's scale_fill_continuous(low = "#fafaff") interpolated in Lab."""
    cases = {"numbers": dict(observed=[1, 2, 3, 1, 2, 3, 10, 2], predicted=[1, 2, 3, 1, 1, 3, 10, 2]),
             "text": dict(observed=["male"] * 10 + ["female"] * 10 + ["male", "male"],
                          predicted=["male"] * 10 + ["female"] * 10 + ["female", "female"]),
             "unequal": dict(observed=["a", "b", "c", "a", "B"], predicted=["a", "b", "b", "a", "a"])}
    expected = reference("plot_confusion_tiles")
    for case, arguments in cases.items():
        want = expected[expected["case"] == case]
        p = functions_train_test.plot_confusion(**arguments, title="T")
        assert ",".join(p.data["observed"].cat.categories) == want["observed"].iloc[0], case
        assert ",".join(p.data["predicted"].cat.categories) == want["predicted"].iloc[0], case
        assert p.labels.get("title", None) == want["title"].iloc[0]
        assert p.labels.get("caption", None) == want["caption"].iloc[0]
        p.draw()
        tiles = p.layers[0].data.merge(p.layers[1].data[["x", "y", "label"]], on=["x", "y"]).sort_values(["x", "y"])
        assert tiles[["x", "y"]].to_numpy().tolist() == want[["x", "y"]].to_numpy().tolist(), case
        assert tiles["fill"].str.upper().tolist() == want["fill"].tolist(), case
        assert tiles["label"].astype(int).tolist() == want["label"].tolist(), case


def test_k_fold_k_sample_failures_match_rwf(reference, load_data, capsys):
    """Where rwf fails (an empty fold, no rows, a missing variable, a bad label, a bad k) pwf fails with R's
    message, after the same printed folds; k_fold's and k_sample's section ONE COLUMN NAMES AND K FOLD FAILURES."""
    import pwf
    mtcars = load_data("insurance")
    mt5 = mtcars.iloc[:5]
    fo2 = "charges ~ age + bmi"
    factor_outcome = mtcars.assign(charges=pd.Categorical(mtcars["charges"]))
    chr_outcome = mtcars.assign(charges=mtcars["charges"].astype(str))
    calls = {
        "k_fold_empty_fold_k10": lambda: functions_train_test.k_fold(mt5, fo2, 10),
        "k_fold_empty_fold_k6": lambda: functions_train_test.k_fold(mt5, fo2, 6),
        "k_fold_one_row_k2": lambda: functions_train_test.k_fold(mtcars.iloc[:1], fo2, 2),
        "k_fold_k5_ok": lambda: functions_train_test.k_fold(mt5, fo2, 5),
        "k_fold_no_rows": lambda: functions_train_test.k_fold(mtcars.iloc[:0], fo2, 2),
        "k_fold_missing_variable": lambda: functions_train_test.k_fold(mtcars, "charges ~ age + zzz", 2),
        "k_fold_k_float": lambda: functions_train_test.k_fold(mtcars, fo2, 2.5),
        "k_fold_k_na": lambda: functions_train_test.k_fold(mtcars, fo2, float("nan")),
        "k_fold_factor_outcome": lambda: functions_train_test.k_fold(factor_outcome, fo2, 3),
        "k_fold_character_outcome": lambda: functions_train_test.k_fold(chr_outcome, fo2, 3),
        "k_sample_empty_fold": lambda: functions_train_test.k_sample(mt5, fo2, 10),
        "k_sample_k0": lambda: functions_train_test.k_sample(mtcars, fo2, 0),
        "k_sample_k_float": lambda: functions_train_test.k_sample(mtcars, fo2, 2.5),
        "k_sample_missing_variable": lambda: functions_train_test.k_sample(mtcars, "charges ~ age + zzz", 1),
    }
    expected = reference("k_fold_failures", keep_default_na=False).set_index("case")
    assert set(calls) == set(expected.index)
    for case, call in calls.items():
        pwf.set_seed(1)
        capsys.readouterr()
        row = expected.loc[case]
        if row["class"] == "none":
            call()
        else:
            with pytest.raises(Exception) as caught:
                call()
            message = str(caught.value)
            # R's "subscript out of bounds" is a bare message; pwf's adds why
            assert message.startswith(row["message"]) if row["class"] == "subscriptOutOfBoundsError" \
                else message == row["message"], case
        assert capsys.readouterr().out.count("Fold Cases") == row["printed_folds"], case


def test_k_fold_codes_text_predictors_as_rwf(reference):
    """k_fold's xgboost matrices are data.matrix() of each training and test set, as rwf's: text by
    the levels R sorts in that set (a < A < b < B, where Python's sort puts the capitals first), a
    logical as 0 and 1."""
    import pwf
    data = reference("k_fold_data_matrix_data")
    pwf.set_seed(6)  # as set.seed(6) before rwf's k_fold: the same folds
    result = functions_train_test.k_fold(df=data, model_formula="y ~ colour + flag + x", k=4)
    expected = reference("k_fold_data_matrix_codes")
    for (part, fold), codes in expected.groupby(["part", "fold"], sort=False):
        matrix = result["xgb"][fold][part].get_data().toarray()
        codes = codes[["colour", "flag", "x"]].to_numpy(dtype=np.float32)  # xgboost keeps float32
        np.testing.assert_array_equal(matrix, codes)


def test_k_fold_and_k_sample_fail_on_one_text_predictor_as_rwf(reference, capsys):
    """An rwf bug, copied: with one predictor rwf's train[, predictors] is a vector, which
    data.matrix() turns into a character matrix for text or a factor, and xgb.DMatrix stops with
    R's message (the training set's rows in it); one logical or numeric predictor works. A training
    set of one row is one text, which xgb.DMatrix takes as a file name (xgboost's error)."""
    import pwf
    from xgboost.core import XGBoostError
    data = reference("k_fold_one_predictor_data")
    data["size"] = pd.Categorical(data["size"], categories=["s", "m", "l"])
    expected = reference("k_fold_one_predictor_outcomes")
    for row in expected.itertuples():
        pwf.set_seed(8)
        if row.fn == "k_fold_two_rows":
            with pytest.raises(XGBoostError) as error:
                functions_train_test.k_fold(df=data.iloc[:2], model_formula="y ~ colour", k=2)
            assert str(error.value) == row.outcome
            continue
        function = getattr(functions_train_test, row.fn)
        arguments = {"k": 3} if row.fn == "k_fold" else {}
        if row.outcome == "ok":
            function(df=data, model_formula=f"y ~ {row.predictor}", **arguments)
        else:
            with pytest.raises(ValueError) as error:
                function(df=data, model_formula=f"y ~ {row.predictor}", **arguments)
            assert str(error.value) == row.outcome
    capsys.readouterr()


def test_k_fold_and_k_sample_matrices_have_rwf_feature_names(reference, capsys):
    """rwf's data.matrix() of two or more predictors keeps their names, so the xgboost matrices of
    k_fold and k_sample, and the models trained on them, have the predictors' names in the
    formula's order; one predictor is a vector, whose matrix has none. pwf's matrices had no names,
    so their models named the features f0, f1, ..."""
    import pwf
    data = reference("k_fold_feature_names_data")
    expected = reference("k_fold_feature_names", keep_default_na=False)  # "NULL" stays text
    for formula, rows in expected.groupby("formula", sort=False):
        pwf.set_seed(8)
        fold = functions_train_test.k_fold(df=data, model_formula=formula, k=3)["xgb"]["f1"]
        pwf.set_seed(8)
        sample = functions_train_test.k_sample(df=data, model_formula=formula)["xgb"]
        sample = next(iter(sample.values()))
        matrices = {"k_fold_train": fold["train"], "k_fold_test": fold["test"],
                    "k_sample_train": sample["train"], "k_sample_test": sample["test"],
                    "k_sample_validation": sample["validation"]}
        for row in rows.itertuples():
            names = matrices[row.matrix].feature_names
            names = ";".join(names) if names else "NULL"
            assert names == row.feature_names, (formula, row.matrix)
    capsys.readouterr()
