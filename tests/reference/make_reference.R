##########################################################################################
# REFERENCE OUTPUTS FROM rwf FOR pwf PARITY TESTS
##########################################################################################
# Runs rwf functions on the same CSVs pwf uses (pwf/data) and writes their results
# next to this script as CSV. tests/test_*.py compare the Python ports against them.
#
# Run from anywhere (needs rwf installed in R):
#   Rscript tests/reference/make_reference.R
#   make reference RSCRIPT="C:/Program Files/R/R-4.6.2/bin/Rscript.exe"
##########################################################################################
suppressPackageStartupMessages(library(rwf))
grDevices::pdf(NULL)  # rwf's plot_* functions print their plots; draw them nowhere, not into Rplots.pdf
# Rscript on Windows starts with useFancyQuotes = FALSE, R on Linux (where the references were made) with
# TRUE: the texts of match.arg() and dQuote() need the curly quotes of Linux
options(useFancyQuotes = TRUE)

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
out_dir <- dirname(normalizePath(sub("^--file=", "", script_arg)))
data_dir <- normalizePath(file.path(out_dir, "..", "..", "src", "pwf", "data"))

load_data <- function(name) {
  utils::read.csv(file.path(data_dir, paste0(name, ".csv")), stringsAsFactors = FALSE)
}
ref <- function(name, x) {
  # binary connection: on Windows a text connection turns newlines inside values into \r\n
  con <- file(file.path(out_dir, paste0(name, ".csv")), open = "wb")
  on.exit(close(con))
  utils::write.csv(x, con, row.names = FALSE)
  cat("wrote", name, "\n")
}
# rwf functions that use a `result` they never set (str_split_df(type = "cell"), report_alpha() with no scale of two
# items) look it up in the global environment and then on the search path, where a full run of this script has one:
# the ANOVA sections' `result`, and future::result once a section has attached future. hide_result() evaluates such a
# call with neither there, so it gives R's error, as in a fresh session or a section run alone.
hide_result <- function(expr) {
  had <- exists("result", envir = globalenv(), inherits = FALSE)
  if (had) {
    saved <- get("result", envir = globalenv())
    rm("result", envir = globalenv())
  }
  hidden <- setdiff(find("result"), ".GlobalEnv")
  hidden_pos <- match(hidden, search())
  for (p in rev(hidden)) detach(p, character.only = TRUE)
  on.exit({
    for (i in seq_along(hidden)) {
      suppressPackageStartupMessages(library(sub("^package:", "", hidden[i]), pos = hidden_pos[i],
                                             character.only = TRUE))
    }
    if (had) assign("result", saved, envir = globalenv())
  })
  expr
}

df_blood_pressure <- load_data("blood_pressure")
df_insurance <- load_data("insurance")
# blood pressure with a few missing values, to check NA handling
df_blood_pressure_na <- df_blood_pressure
df_blood_pressure_na$bp_before[c(3, 50, 99)] <- NA
df_blood_pressure_na$agegrp[c(10, 70)] <- NA
##########################################################################################
# EXPLORE_DESCRIPTIVES
##########################################################################################
df_ocean <- utils::read.delim(file.path(data_dir, "ocean.csv"), stringsAsFactors = FALSE)
df_ocean_N <- df_ocean[, grep("^N", names(df_ocean))]
df_responses <- load_data("responses")
ref("compute_descriptives", compute_descriptives(df = df_insurance, dv = c(1, 3, 7)))
ref("compute_descriptives_iv", compute_descriptives(df = df_insurance, dv = c(1, 7), iv = c(2, 4)))
ref("compute_descriptives_na", compute_descriptives(df = df_blood_pressure_na, dv = 4:5, iv = 3))
ref("compute_aggregate", compute_aggregate(df = df_insurance, iv = c(2, 5)))
ref("compute_aggregate_na", compute_aggregate(df = df_blood_pressure_na[, -1], iv = 2))
ref("compute_aggregate_numeric_iv", compute_aggregate(df = df_insurance[, c("age", "children", "charges")], iv = 2))
ref("compute_frequencies", compute_frequencies(df = df_insurance[, c(2, 4, 5, 6)]))
ref("compute_frequencies_na", compute_frequencies(df = df_blood_pressure_na[, c(2, 3)]))
ref("response_frequency", response_frequency(df_ocean_N))
for (type in c("frequency", "proportion", "percent", "all")) {
  ref(paste0("response_frequency_", type), response_frequency(df_ocean_N, uniqueitems = 1:5, type = type))
}
ref("response_frequency_responses_na", response_frequency(df_responses[, 2:12], uniqueitems = 1:5, type = "all"))
ref("compute_crosstable", compute_crosstable(df = df_insurance, factor_index = c(2, 5, 6)))
ref("compute_crosstable_combinations", compute_crosstable(
  df = df_insurance, combinations = data.frame(index1 = c("sex", "smoker"), index2 = c("region", "children"))))
ref("compute_crosstable_na", compute_crosstable(df = df_blood_pressure_na, factor_index = 2:3))
crosstable_plots <- plot_crosstable(df = df_insurance, factor_index = c(2, 5, 6))
ref("plot_crosstable_names", data.frame(name = names(crosstable_plots)))
ref("plot_crosstable_region_sex", crosstable_plots[["region_sex"]]$data)
mosaic_plots <- plot_mosaic(df = df_insurance, factor_index = c(2, 5, 6))
ref("plot_mosaic_names", data.frame(name = names(mosaic_plots)))
ref("plot_mosaic_region_smoker", mosaic_plots[["region smoker"]]$data)
mosaic_na <- plot_mosaic(df = df_blood_pressure_na, factor_index = 2:3)
ref("plot_mosaic_na_agegrp_sex", mosaic_na[["agegrp sex"]]$data)
response_plots <- plot_response_frequencies(df = df_ocean_N, factor_index = 1:2)
ref("plot_response_frequencies_N1", response_plots[["N1"]]$data)
ref("plot_response_frequencies_titles", data.frame(name = names(response_plots),
  title = sapply(response_plots, function(p) p$labels$title),
  caption = sapply(response_plots, function(p) p$labels$caption)))
##########################################################################################
# EXPLORE_ASSUMPTIONS
##########################################################################################
for (method in c("mean", "median", "boxplot")) {
  outlier_plots <- plot_outlier(df = df_blood_pressure_na[, c("bp_before", "bp_after")], method = method, title = "bp")
  ref(paste0("plot_outlier_", method), outlier_plots[["bp_before"]]$data)
  ref(paste0("plot_outlier_", method, "_labels"), data.frame(
    name = names(outlier_plots),
    x = sapply(outlier_plots, function(p) p$labels$x),
    y = sapply(outlier_plots, function(p) p$labels$y),
    caption = sapply(outlier_plots, function(p) p$labels$caption),
    hlines = sapply(outlier_plots, function(p) paste(sapply(p$layers[3:5], function(l) format(l$data$yintercept, digits = 15)), collapse = ";"))))
}
# report_normality_tests returns NULL; a copy whose last line returns its result table gives the exact values
report_normality_tests_table <- rwf::report_normality_tests
body(report_normality_tests_table)[[length(body(report_normality_tests_table))]] <- quote(result_df)
environment(report_normality_tests_table) <- asNamespace("rwf")
df_normality <- data.frame(df_insurance[, c("age", "bmi", "charges")],
                           bp = c(df_blood_pressure$bp_before, rep(NA, 1218)),
                           few = c(1:5, rep(NA, 1333)), constant = 1)
invisible(capture.output(normality <- suppressWarnings(report_normality_tests_table(df = df_normality))))
ref("report_normality_tests", normality)
##########################################################################################
# FUNCTIONS_CHECK_DATAFRAME
##########################################################################################
# titanic with one column of every type; rebuilt identically in tests/test_functions_cdf.py
df_titanic <- load_data("titanic")
df_types <- df_titanic[, c("survived", "pclass", "name", "sex", "age", "fare", "cabin", "body")]
df_types$sex <- factor(df_types$sex)
df_types$class <- factor(c("first", "second", "third")[df_types$pclass],
                         levels = c("first", "second", "third"), ordered = TRUE)
df_types$alive <- df_types$survived == 1
df_types$alive[c(5, 9)] <- NA
df_types$date <- as.Date("2020-01-01") + seq_len(nrow(df_types)) - 1
df_types$fare[1:2] <- c(Inf, -Inf)
for (case in list(list(name = "cdff_types", args = list()),
                  list(name = "cdff_types_nuniques", args = list(nuniques = 3)),
                  list(name = "cdff_head_nuniques", args = list(nuniques = 25, name_length = 5), rows = 20))) {
  data <- if (is.null(case$rows)) df_types else df_types[seq_len(case$rows), ]
  result <- do.call(cdff, c(list(df = data), case$args))
  ref(paste0(case$name, "_check"), result$check)
  ref(paste0(case$name, "_summary"), result$summary)
}
##########################################################################################
# FUNCTIONS_TRAIN_TEST
##########################################################################################
confusion_cases <- list(
  perfect = list(observed = c(0, 0, 0, 1, 1, 1, 1), predicted = c(0, 0, 0, 1, 1, 1, 1)),
  positive_0 = list(observed = c(0, 0, 0, 1, 1, 1, 1), predicted = c(0, 0, 0, 1, 1, 1, 0), positive = 0),
  positive_1 = list(observed = c(0, 0, 0, 1, 1, 1, 1), predicted = c(0, 0, 0, 1, 1, 1, 0), positive = 1),
  majority = list(observed = c(rep("no", 40), rep("yes", 10)),
                  predicted = c(rep("no", 35), rep("yes", 5), rep("no", 3), rep("yes", 7))),
  no_positive_predictions = list(observed = c("a", "a", "b", "b"), predicted = c("a", "a", "a", "a"))
)
for (case in names(confusion_cases)) {
  p <- do.call(plot_confusion_extended, confusion_cases[[case]])
  ref(paste0("plot_confusion_extended_", case), p$data)
}
##########################################################################################
# GLM_ANOVA
##########################################################################################
ref("compute_kruskal_wallis_test",
    compute_kruskal_wallis_test(formula = bp_before ~ agegrp, df = df_blood_pressure))
ref("compute_kruskal_wallis_test_na",
    compute_kruskal_wallis_test(formula = bp_before ~ agegrp, df = df_blood_pressure_na))
set.seed(1)
ref("compute_kruskal_wallis_test_ci",
    compute_kruskal_wallis_test(formula = bp_before ~ agegrp, df = df_blood_pressure, ci = TRUE, nboot = 5000))
df_co2 <- load_data("co2")
for (var_equal in c(TRUE, FALSE)) {
  ref(paste0("compute_one_way_test_", var_equal),
      compute_one_way_test(bp_before ~ agegrp, df = df_blood_pressure, var.equal = var_equal))
  ref(paste0("compute_one_way_test_na_", var_equal),
      compute_one_way_test(bp_before ~ agegrp, df = df_blood_pressure_na, var.equal = var_equal))
  ref(paste0("compute_one_way_test_region_", var_equal),
      compute_one_way_test(charges ~ region, df = df_insurance, var.equal = var_equal))
}
for (case in list(list("bp", df_blood_pressure$bp_before, df_blood_pressure$agegrp),
                  list("region", df_insurance$charges, df_insurance$region))) {
  post_hoc <- compute_posthoc(case[[2]], case[[3]])$output
  ref(paste0("compute_posthoc_", case[[1]], "_tukey"), data.frame(pair = rownames(post_hoc$tukey), post_hoc$tukey))
  ref(paste0("compute_posthoc_", case[[1]], "_games_howell"),
      data.frame(pair = rownames(post_hoc$games.howell), post_hoc$games.howell))
}
ref("compute_friedman_test", compute_friedman_test(uptake ~ conc | Plant, df = df_co2))
df_co2_missing <- df_co2[-c(3, 40), ]
ref("compute_friedman_test_incomplete", compute_friedman_test(uptake ~ conc | Plant, df = df_co2_missing))
set.seed(1)
ref("compute_friedman_test_ci", compute_friedman_test(uptake ~ conc | Plant, df = df_co2, ci = TRUE, nboot = 5000))
# factorial designs: 36 participants, B1 and B2 between (4 per cell), W1 and W2 within
set.seed(12345)
df_factorial <- expand.grid(W1 = c("A", "B", "C"), W2 = c("D", "E", "F"), id = 1:36, stringsAsFactors = FALSE)
df_factorial$B1 <- c("G", "H", "I")[(df_factorial$id - 1) %% 3 + 1]
df_factorial$B2 <- c("J", "K", "L")[(df_factorial$id - 1) %/% 3 %% 3 + 1]
df_factorial <- df_factorial[, c("id", "B1", "B2", "W1", "W2")]
df_factorial$DV1 <- round(rnorm(nrow(df_factorial), 10), 3) + match(df_factorial$W1, c("A", "B", "C")) +
  match(df_factorial$B1, c("G", "H", "I"))
df_factorial$DV2 <- round(rnorm(nrow(df_factorial), 10), 3) + (df_factorial$W2 == "F") * 0.8
ref("factorial_data", df_factorial)
factorial_cases <- list(
  between = list(between = c("B1", "B2")),
  between_unadjusted = list(between = c("B1", "B2"), white.adjust = FALSE),
  within = list(within = c("W1", "W2"), within_full = c("W1", "W2")),
  within_unadjusted = list(within = c("W1", "W2"), white.adjust = FALSE),
  mixed = list(within = "W1", between = "B1"),
  mixed_2x2 = list(within = c("W1", "W2"), between = c("B1", "B2")),
  mixed_observed = list(within = "W1", between = "B1", white.adjust = FALSE, observed = "B1")
)
for (case in names(factorial_cases)) {
  result <- suppressMessages(suppressWarnings(do.call(report_factorial_anova,
    c(list(df = df_factorial, wid = "id", dv = c("DV1", "DV2")), factorial_cases[[case]]))))
  ref(paste0("report_factorial_anova_", case, "_omnibus"), result$omnibus)
  ref(paste0("report_factorial_anova_", case, "_effect_size"), result$omnibus_effect_size)
  ref(paste0("report_factorial_anova_", case, "_post_hoc"), result$post_hoc)
}
unbalanced <- df_factorial[!df_factorial$id %in% c(1, 2, 14), ]
result <- suppressMessages(suppressWarnings(report_factorial_anova(df = unbalanced, wid = "id", dv = "DV1",
                                                                    within = "W1", between = "B1")))
ref("report_factorial_anova_unbalanced_omnibus", result$omnibus)
ref("report_factorial_anova_unbalanced_effect_size", result$omnibus_effect_size)
ref("report_factorial_anova_unbalanced_post_hoc", result$post_hoc)
old_contrasts <- options(contrasts = c("contr.sum", "contr.poly"))
manova_cases <- list(
  bp = manova(cbind(bp_before, bp_after) ~ sex * agegrp, data = df_blood_pressure),
  insurance = manova(cbind(age, bmi, charges) ~ smoker * region, data = df_insurance)
)
for (case in names(manova_cases)) {
  invisible(capture.output(manova_result <- report_manova(model = manova_cases[[case]])))
  ref(paste0("report_manova_", case, "_multivariate"), manova_result$multivariate)
  type_three <- manova_result$type_three
  pillai <- t(sapply(type_three$terms, function(term) {
    eig <- Re(eigen(solve(type_three$SSPE) %*% type_three$SSP[[term]])$values)
    stats:::Pillai(eig, type_three$df[term], type_three$error.df)
  }))
  colnames(pillai) <- c("test stat", "approx F", "num Df", "den Df")
  ref(paste0("report_manova_", case, "_type_three"), data.frame(term = type_three$terms, Df = type_three$df, pillai,
    "Pr(>F)" = stats::pf(pillai[, 2], pillai[, 3], pillai[, 4], lower.tail = FALSE), check.names = FALSE))
}
for (ss in c("I", "II", "III")) {
  ref(paste0("compute_aov_es_oneway_", ss), compute_aov_es(aov(uptake ~ Treatment, data = df_co2), ss = ss))
  ref(paste0("compute_aov_es_factorial_", ss), compute_aov_es(aov(uptake ~ Treatment * Type, data = df_co2), ss = ss))
  ref(paste0("compute_aov_es_unbalanced_", ss), compute_aov_es(aov(charges ~ smoker * region, data = df_insurance), ss = ss))
}
options(old_contrasts)
oneway <- report_oneway(df = df_blood_pressure_na, dv = 4:5, iv = 2:3)
for (table in c("fisher", "welch", "kruskal_wallis", "games_howell", "tukey", "homogeneity")) {
  ref(paste0("report_oneway_", table), oneway[[table]])
}
##########################################################################################
# GLM_MEANS
##########################################################################################
ref("compute_cohens_d", data.frame(
  formula = c("bp_before ~ sex", "bp_after ~ sex", "charges ~ smoker"),
  d = c(compute_cohens_d(bp_before ~ sex, df_blood_pressure),
        compute_cohens_d(bp_after ~ sex, df_blood_pressure),
        compute_cohens_d(charges ~ smoker, df_insurance))))
bp_two_groups <- df_blood_pressure[df_blood_pressure$agegrp %in% c("30-45", "46-59"), ]
children_4_5 <- df_insurance[df_insurance$children %in% c(4, 5), ]
ref("compute_wilcoxon_effect_size", data.frame(
  case = c("bp_before_agegrp", "bp_before_agegrp_nocorrect", "charges_children_4_5"),
  r = c(compute_wilcoxon_effect_size(bp_before ~ agegrp, bp_two_groups),
        compute_wilcoxon_effect_size(bp_before ~ agegrp, bp_two_groups, correct = FALSE),
        compute_wilcoxon_effect_size(charges ~ children, children_4_5))))
for (alt in c("two.sided", "less", "greater")) {
  ref(paste0("report_ttests_", alt),
      report_ttests(df = df_blood_pressure, dv = 4:5, iv = 2:3, alternative = alt))
  ref(paste0("report_wtests_", alt),
      report_wtests(df = df_blood_pressure, dv = 4:5, iv = 2:3, alternative = alt))
}
ref("report_ttests_var_equal",
    report_ttests(df = df_blood_pressure, dv = 4, iv = 2:3, var.equal = TRUE))
ref("report_ttests_na", report_ttests(df = df_blood_pressure_na, dv = 4, iv = 3))
ref("report_wtests_na", report_wtests(df = df_blood_pressure_na, dv = 4, iv = 3))
ref("report_ttests_insurance", report_ttests(df = df_insurance, dv = 7, iv = c(2, 4)))
ref("report_wtests_insurance", report_wtests(df = df_insurance, dv = 7, iv = c(2, 4)))
ref("report_wtests_insurance_less", report_wtests(df = df_insurance, dv = 7, iv = 4, alternative = "less"))
##########################################################################################
# ML_NLP
##########################################################################################
nlp_texts <- c(
  "word_one word_two word_three",
  "word_three word_four word_six",
  "All the Lorem Ipsum generators on the Internet tend to repeat predefined chunks as necessary, making this the first true generator on the Internet.",
  "It uses a dictionary of over 200 Latin words, combined with a handful of model sentence structures, to generate Lorem Ipsum which looks reasonable.",
  "The generated Lorem Ipsum is therefore always free from repetition, injected humour, or non-characteristic words etc.",
  "I'm sure it's   2024 -- they don't know (yet) what a b c means; café & naïve — résumé!",
  "There are many variations of passages of Lorem Ipsum available, but the majority have suffered alteration in some form, by injected humour, or randomised words which don't look even slightly believable."
)
ref("nlp_texts", data.frame(text = nlp_texts))
ref("clear_text", data.frame(text = clear_text(nlp_texts)))
ref("clear_stopwords", data.frame(text = clear_stopwords(nlp_texts)))
nlp_words <- strsplit(nlp_texts, split = " ")
similarity <- do.call(rbind, lapply(seq_along(nlp_words), function(j) {
  data.frame(i = 1, j = j, compute_text_similarity(nlp_words[[1]], nlp_words[[j]]))
}))
similarity <- rbind(similarity, data.frame(i = 3, j = 4, compute_text_similarity(nlp_words[[3]], nlp_words[[4]])),
                    data.frame(i = 5, j = 7, compute_text_similarity(nlp_words[[5]], nlp_words[[7]])))
ref("compute_text_similarity", similarity)
tversky_cases <- list(list(c("a", "b", "c", "d"), c("b", "c", "d", "e"), 0.5, 0.5),
                      list(c("a", "b", "c", "d"), c("b", "c", "d", "e"), 1, 1),
                      list(c("a", "b", "c", "d"), c("b", "c", "d", "e"), 0.9, 0.1),
                      list(c("a", "a", "b"), c("b", "b", "c"), 0.5, 0.5),
                      list(c(1, 2, 3), c("2", "3", "4"), 0.5, 0.5),
                      list(c("a", "b"), c("c", "d"), 0.5, 0.5))
ref("compute_tversky_index", data.frame(case = seq_along(tversky_cases), value = sapply(tversky_cases, function(k)
  compute_tversky_index(k[[1]], k[[2]], alpha = k[[3]], beta = k[[4]]))))
ref("stat_word_char", stat_word_char(nlp_texts))
tagged <- tag_pos(nlp_texts[3:5])
ref("tag_pos", data.frame(tag = tagged$POStags))
##########################################################################################
# ML_XGBOOST
##########################################################################################
multi_trees_tables <- function(model, features_keep) {
  `:=` <- data.table::`:=`
  tree.matrix <- xgboost::xgb.model.dt.tree(model = model)
  data.table::setDT(tree.matrix)
  root.nodes <- tree.matrix[tree.matrix$Node == 0, ]$ID
  tree.matrix$abs.node.position <- NA_character_
  tree.matrix$abs.node.position[tree.matrix$ID %in% root.nodes] <- tree.matrix$ID[tree.matrix$ID %in% root.nodes]
  precedent.nodes <- root.nodes
  while (sum(is.na(tree.matrix$abs.node.position)) > 0) {
    yes.rows <- tree.matrix[tree.matrix$abs.node.position %in% precedent.nodes & !is.na(tree.matrix$Yes), ]
    no.rows <- tree.matrix[tree.matrix$abs.node.position %in% precedent.nodes & !is.na(tree.matrix$No), ]
    yes.pos <- paste0(yes.rows$abs.node.position, "_0")
    no.pos <- paste0(no.rows$abs.node.position, "_1")
    tree.matrix$abs.node.position[match(yes.rows$Yes, tree.matrix$ID)] <- yes.pos
    tree.matrix$abs.node.position[match(no.rows$No, tree.matrix$ID)] <- no.pos
    precedent.nodes <- c(yes.pos, no.pos)
  }
  tree.matrix$Yes[!is.na(tree.matrix$Yes)] <- paste0(tree.matrix$abs.node.position[!is.na(tree.matrix$Yes)], "_0")
  tree.matrix$No[!is.na(tree.matrix$No)] <- paste0(tree.matrix$abs.node.position[!is.na(tree.matrix$No)], "_1")
  for (nm in c("abs.node.position", "Yes", "No")) tree.matrix[[nm]] <- sub("^[0-9]+-", "", tree.matrix[[nm]])
  gains <- tree.matrix[, list(Gain = sum(Gain)), by = list(abs.node.position, Feature)]
  nodes <- gains[, list(Text = paste0(paste0(Feature[seq_len(min(length(Feature), features_keep))], " (",
    format(Gain[seq_len(min(length(Gain), features_keep))], digits = 5), ")"), collapse = "\n")),
    by = abs.node.position]
  splits <- tree.matrix[tree.matrix$Feature != "Leaf", ]
  edges <- unique(rbind(data.frame(From = splits$abs.node.position, To = splits$Yes),
                        data.frame(From = splits$abs.node.position, To = splits$No)))
  list(nodes = as.data.frame(nodes), edges = edges)
}
# models trained here and saved as xgboost JSON, so pwf analyses the very same trees
df_admission <- load_data("admission")
xgb_cases <- list(
  classification = list(data = df_admission, label = "admit", features = c("gre", "gpa", "rank"),
                        params = list(objective = "binary:logistic", nthread = 1, max_depth = 3, eta = 0.3)),
  regression = list(data = df_insurance, label = "charges", features = c("age", "bmi", "children"),
                    params = list(objective = "reg:squarederror", nthread = 1, max_depth = 3, eta = 0.3))
)
for (case in names(xgb_cases)) {
  k <- xgb_cases[[case]]
  train <- k$data[1:300, ]
  test <- k$data[301:400, ]
  dtrain <- xgboost::xgb.DMatrix(as.matrix(train[, k$features]), label = train[[k$label]])
  dtest <- xgboost::xgb.DMatrix(as.matrix(test[, k$features]), label = test[[k$label]])
  set.seed(1)
  model <- xgboost::xgb.train(params = k$params, data = dtrain, nrounds = 15,
                              evals = list(train = dtrain, eval = dtest), verbose = 0)
  xgboost::xgb.save(model, file.path(out_dir, paste0("xgb_", case, ".json")))
  report <- report_xgboost(model = model, validation_data = test, label = k$label, file = NULL)
  ref(paste0("report_xgboost_", case, "_importance"), report$result$importance)
  ref(paste0("report_xgboost_", case, "_model_summary"), report$result$model_summary)
  ref(paste0("report_xgboost_", case, "_validation_metrics"), report$result$validation_metrics)
  ref(paste0("report_xgboost_", case, "_evaluation_log"), report$result$evaluation_log)
  ref(paste0("report_xgboost_", case, "_predicted"), data.frame(observed = report$observed, predicted = report$predicted))
  ref(paste0("report_xgboost_", case, "_depth"), as.data.frame(report$plots$depth$data))
  # xgb.plot.multi.trees needs DiagrammeR only to draw; this is its own code up to that point
  multi <- multi_trees_tables(model, features_keep = 10)
  ref(paste0("plot_trees_xgboost_", case, "_nodes"), multi$nodes)
  ref(paste0("plot_trees_xgboost_", case, "_edges"), multi$edges)
}
##########################################################################################
# LAVAAN ENGINE (pwf's Python CFA/SEM estimator is checked against lavaan itself)
##########################################################################################
df_ocean_500 <- df_ocean[1:500, c(paste0("E", 1:5), paste0("N", 1:5), paste0("A", 1:3))]
ref("lavaan_data", df_ocean_500)
lavaan_cases <- list(
  cfa2 = list(model = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", std.lv = FALSE),
  cfa2_stdlv = list(model = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", std.lv = TRUE),
  sem = list(model = "E =~ E1 + E2 + 0.8*E3 + E4; N =~ N1 + N2 + N3 + N4; A =~ A1 + A2 + A3; A ~ E + N; E1 ~~ E2",
             std.lv = FALSE)
)
for (case in names(lavaan_cases)) {
  k <- lavaan_cases[[case]]
  fit <- lavaan::sem(k$model, data = df_ocean_500, std.lv = k$std.lv)
  pe <- lavaan::parameterEstimates(fit, standardized = TRUE, rsquare = TRUE)
  ref(paste0("lavaan_", case, "_parameters"), pe)
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("lavaan_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
for (case in c("cfa2", "sem")) {
  k <- lavaan_cases[[case]]
  fit <- lavaan::sem(k$model, data = df_ocean_500, std.lv = k$std.lv)
  mi <- lavaan::modificationIndices(fit, standardized = TRUE, cov.std = TRUE, information = "expected", power = TRUE,
                                    delta = 0.1, alpha = 0.05, high.power = 0.75, sort. = TRUE, minimum.value = 0,
                                    free.remove = FALSE, na.remove = TRUE, op = NULL)
  ref(paste0("lavaan_", case, "_modindices"), data.frame(mi))
  ref(paste0("lavaan_", case, "_predict"), data.frame(lavaan::lavPredict(fit)))
}
fit <- lavaan::sem(lavaan_cases$sem$model, data = df_ocean_500)
for (what in c("est", "std")) {
  matrices <- lavaan::inspect(fit, what)
  for (name in c("lambda", "theta", "psi", "beta")) {
    ref(paste0("lavaan_sem_inspect_", what, "_", name), data.frame(unclass(matrices[[name]]), check.names = FALSE))
  }
}
# FIML: the same data with about 5% of the values removed at random
set.seed(2024)
df_ocean_missing <- df_ocean_500[1:300, c(paste0("E", 1:5), paste0("N", 1:5))]
holes <- matrix(runif(prod(dim(df_ocean_missing))) < 0.05, nrow(df_ocean_missing))
df_ocean_missing[holes] <- NA
df_ocean_missing[7, ] <- NA  # a respondent without any answer
ref("lavaan_fiml_data", df_ocean_missing)
fit <- lavaan::cfa("E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", data = df_ocean_missing,
                   missing = "ML", meanstructure = TRUE)
ref("lavaan_fiml_parameters", lavaan::parameterEstimates(fit, standardized = TRUE, rsquare = TRUE))
fm <- lavaan::fitMeasures(fit)
ref("lavaan_fiml_fit", data.frame(measure = names(fm), value = as.numeric(fm)))
scores <- matrix(NA_real_, nrow(df_ocean_missing), 2)
scores[lavaan::lavInspect(fit, "case.idx"), ] <- lavaan::lavPredict(fit)
ref("lavaan_fiml_predict", data.frame(E = scores[, 1], N = scores[, 2]))
ref("lavaan_fiml_info", data.frame(information = fit@Options$information[1], h1 = fit@Options$h1.information[1],
                                   ntotal = lavaan::lavInspect(fit, "ntotal"), npar = lavaan::lavInspect(fit, "npar")))
mi <- lavaan::modificationIndices(fit, standardized = TRUE, cov.std = TRUE, information = "expected", power = TRUE,
                                  delta = 0.1, alpha = 0.05, high.power = 0.75, sort. = TRUE, minimum.value = 0,
                                  free.remove = FALSE, na.remove = TRUE, op = NULL)
ref("lavaan_fiml_modindices", data.frame(mi))
##########################################################################################
# PSYCH EFA ENGINE (pwf's Python EFA is checked against psych::fa itself)
##########################################################################################
efa_data <- list(complete = df_ocean_500[, c(paste0("E", 1:5), paste0("N", 1:5))], missing = df_ocean_missing)
for (data_case in names(efa_data)) {
  for (nfactors in 1:3) {
    model <- psych::fa(efa_data[[data_case]], nfactors = nfactors, rotate = "oblimin", fm = "ml", residuals = TRUE)
    prefix <- paste0("psych_fa_", data_case, "_", nfactors)
    ref(paste0(prefix, "_loadings"), data.frame(variable = rownames(model$loadings), unclass(model$loadings), check.names = FALSE))
    ref(paste0(prefix, "_structure"), data.frame(variable = rownames(model$Structure), unclass(model$Structure), check.names = FALSE))
    if (!is.null(model$Phi)) ref(paste0(prefix, "_phi"), data.frame(unclass(model$Phi), check.names = FALSE))
    ref(paste0(prefix, "_residual"), data.frame(unclass(model$residual), check.names = FALSE))
    stats_out <- c(RMSEA = unname(model$RMSEA[1]), RMSEA.lower = unname(model$RMSEA[2]), RMSEA.upper = unname(model$RMSEA[3]),
                   RMSEA.conf = unname(model$RMSEA[4]), rms = model$rms, CFI = if (is.null(model$CFI)) NA else model$CFI,
                   TLI = model$TLI, STATISTIC = model$STATISTIC, dof = model$dof, objective = model$objective,
                   null.chisq = model$null.chisq, null.dof = model$null.dof, n.obs = model$n.obs)
    ref(paste0(prefix, "_stats"), data.frame(stat = names(stats_out), value = unname(stats_out)))
    ref(paste0(prefix, "_model_loadings"), model_loadings(model, matrix_type = "pattern", cut = 0.001, sort = TRUE))
  }
}
##########################################################################################
# GLM_VALIDITY
##########################################################################################
efa_items <- c(paste0("E", 1:10), paste0("N", 1:10))
efa_reverse <- c("E2", "E4", "E6", "E8", "E10", "N2", "N4")
df_efa <- df_ocean[1:400, efa_items]
df_efa[df_efa == 0] <- NA
ref("efa_cfa_data", df_efa)
efa_dimensions <- data.frame(dimension = substr(efa_items, 1, 1), subquestion_text = efa_items,
                             key = ifelse(efa_items %in% efa_reverse, 1, -1))
efa_result <- suppressMessages(suppressWarnings(compute_efa_cfa(dimensions = efa_dimensions, df_response = df_efa,
                                                                filename = file.path(tempdir(), "efa_cfa.xlsx"))))
ref("compute_efa_cfa_models", efa_result$efa_cfa_models)
ref("compute_efa_cfa_scores", efa_result$cfa_scores)
ref("compute_efa_cfa_coefficients", efa_result$cfa_coefficients)
##########################################################################################
# GLM_RELIABILITY (variance components)
##########################################################################################
set.seed(42)
vc_design <- expand.grid(time = 1:3, item = 1:3, person = 1:10)
vc_design$response <- vc_design$time + vc_design$item + rnorm(10, 0, 1)[vc_design$person] + rnorm(90, 0, 0.5)
ref("vc_design", vc_design)
vc_factors <- change_data_type(vc_design, type = "factor")
vc_factors$response <- vc_design$response
vc_model <- mixlm::lm(response ~ r(time) * r(person) + r(item) * r(person), data = vc_factors)
vc_result <- extract_components(vc_model)
ref("extract_components", vc_result$components)
vc_anova <- mixlm::Anova(vc_model, type = "III")
ref("extract_components_anova", data.frame(term = rownames(vc_anova$anova), as.data.frame(vc_anova$anova), check.names = FALSE))
##########################################################################################
# GLM_EFA (psych::fa with minres and ml, and rwf::report_efa)
##########################################################################################
for (data_case in names(efa_data)) {
  for (fm in c("minres", "ml")) {
    for (nfactors in 1:3) {
      model <- psych::fa(efa_data[[data_case]], nfactors = nfactors, rotate = "oblimin", fm = fm)
      prefix <- paste0("psych_fa_full_", data_case, "_", fm, "_", nfactors)
      ref(paste0(prefix, "_loadings"), data.frame(unclass(model$loadings), check.names = FALSE))
      ref(paste0(prefix, "_items"), data.frame(communality = model$communality, communalities = model$communalities,
                                               uniquenesses = model$uniquenesses, complexity = model$complexity,
                                               values = model$values, e.values = model$e.values))
      ref(paste0(prefix, "_weights"), data.frame(unclass(model$weights), check.names = FALSE))
      ref(paste0(prefix, "_scores"), data.frame(model$scores, check.names = FALSE))
      ref(paste0(prefix, "_vaccounted"), data.frame(unclass(model$Vaccounted), check.names = FALSE))
      stats_out <- c(crms = model$crms, BIC = model$BIC, SABIC = model$SABIC, EBIC = model$EBIC, ESABIC = model$ESABIC,
                     fit = model$fit, fit.off = model$fit.off, rms = model$rms, TLI = model$TLI, CFI = model$CFI,
                     RMSEA = unname(model$RMSEA[1]), STATISTIC = model$STATISTIC)
      ref(paste0(prefix, "_stats"), data.frame(stat = names(stats_out), value = unname(stats_out)))
    }
  }
}
for (data_case in names(efa_data)) {
  model <- psych::fa(efa_data[[data_case]], nfactors = 2, rotate = "oblimin", fm = "minres")
  report <- report_efa(model, efa_data[[data_case]])
  for (part in c("residual_stats", "determinant_test", "bartlett_test", "kmo_test", "loadings", "correlations")) {
    ref(paste0("report_efa_", data_case, "_", part), report[[part]])
  }
}
##########################################################################################
# TETRACHORIC POLYCHORIC POLYSERIAL BISERIAL (psych, through rwf::report_choric_serial)
##########################################################################################
choric_items <- c(paste0("E", 1:5), paste0("N", 1:5))
choric_data <- list(
  complete = df_ocean_500[, choric_items],
  missing = df_ocean_missing,
  small = df_ocean_500[1:40, choric_items],
  unequal = within(df_ocean_500[, choric_items], N5 <- pmin(N5, 3))
)
for (case in names(choric_data)) {
  items <- choric_data[[case]]
  tet <- report_choric_serial((items > 3) * 1, type = "tetrachoric")
  ref(paste0("tetrachoric_", case, "_rho"), data.frame(tet$rho, check.names = FALSE))
  ref(paste0("tetrachoric_", case, "_tau"), data.frame(item = names(tet$tau), tau = as.numeric(tet$tau)))
  pol <- suppressWarnings(report_choric_serial(items, type = "polychoric"))
  ref(paste0("polychoric_", case, "_rho"), data.frame(pol$rho, check.names = FALSE))
  ref(paste0("polychoric_", case, "_tau"), data.frame(pol$tau, check.names = FALSE))
}
serial_x <- data.frame(E = rowSums(df_ocean_500[, paste0("E", 1:5)]), A = rowSums(df_ocean_500[, paste0("A", 1:3)]))
ref("polyserial_data", cbind(serial_x, df_ocean_500[, paste0("N", 1:3)]))
ref("polyserial", report_choric_serial(serial_x, df_ocean_500[, paste0("N", 1:3)], type = "polyserial"))
ref("biserial", report_choric_serial(serial_x, (df_ocean_500[, paste0("N", 1:3)] > 3) * 1, type = "biserial"))
# psych's options through report_choric_serial: weights (with zeros), global = FALSE, na.rm, delete,
# the x/y form of psych::tetrachoric and psych::polychoric (rwf's own y does not reach them: psych
# is called directly), and polychoric's 2 x 2 table. Self-contained (lavaan_data.csv,
# lavaan_fiml_data.csv); one long file: case, part, row, column, value (conditions as text).
choric_op <- options(mc.cores = 1)
choric_long <- function(case, part, m) {
  m <- as.matrix(m)
  if (is.null(rownames(m))) rownames(m) <- seq_len(nrow(m))
  if (is.null(colnames(m))) colnames(m) <- seq_len(ncol(m))
  data.frame(case = case, part = part, row = rep(rownames(m), ncol(m)),
             column = rep(colnames(m), each = nrow(m)), value = as.vector(m))
}
choric_complete <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))
choric_complete <- choric_complete[, c(paste0("E", 1:5), paste0("N", 1:5))]
choric_missing <- utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv"))
choric_weight <- rep(c(0, 1, 2, 0.5), length.out = nrow(choric_missing))
choric_e2_na <- choric_complete[1:120, ]
choric_e2_na$E2[c(3, 50)] <- NA
choric_tet <- function(items) (items > 3) * 1
choric_cases <- list(
  tet_weight = list("tetrachoric", choric_tet(choric_missing), list(weight = choric_weight)),
  tet_weight_local = list("tetrachoric", choric_tet(choric_missing),
                          list(weight = choric_weight, global = FALSE)),
  tet_local = list("tetrachoric", choric_tet(choric_complete[1:100, ]), list(global = FALSE)),
  tet_xy = list("tetrachoric", choric_tet(choric_complete[, 1:5]),
                list(y = choric_tet(choric_complete[, 6:8]))),
  tet_na_rm = list("tetrachoric", choric_tet(choric_e2_na), list(na.rm = FALSE)),
  tet_keep = list("tetrachoric", choric_tet(choric_e2_na), list(na.rm = FALSE, delete = FALSE)),
  tet_constant = list("tetrachoric", cbind(choric_tet(choric_complete[1:60, 1:3]), K = 1),
                      list(delete = FALSE)),
  pol_weight = list("polychoric", choric_missing, list(weight = choric_weight)),
  pol_weight_local = list("polychoric", choric_missing[1:150, ],
                          list(weight = choric_weight[1:150], global = FALSE)),
  pol_unequal_weight = list("polychoric", within(choric_complete[1:200, ], N5 <- pmin(N5, 3)),
                            list(weight = choric_weight[1:200])),
  pol_xy = list("polychoric", choric_missing[1:80, 1:3], list(y = choric_missing[1:80, 6:7])),
  pol_xy_shifted = list("polychoric", choric_complete[1:80, 1:3],
                        list(y = choric_complete[1:80, 6:7] + 1)),
  pol_na_rm = list("polychoric", choric_e2_na, list(na.rm = FALSE)),
  pol_keep = list("polychoric", choric_e2_na, list(na.rm = FALSE, delete = FALSE, polycor = TRUE)),
  pol_table = list("polychoric", matrix(c(40, 0, 12, 38), 2), list()),
  tet_table_weight = list("tetrachoric", c(10, 0, 5, 7), list(weight = 1:2))
)
choric_rows <- list()
for (case in names(choric_cases)) {
  k <- choric_cases[[case]]
  conditions <- character()
  res <- withCallingHandlers(
    if (is.null(k[[3]]$y)) {
      do.call(report_choric_serial, c(list(x = k[[2]], type = k[[1]]), k[[3]]))
    } else {
      do.call(getExportedValue("psych", k[[1]]), c(list(x = k[[2]]), k[[3]]))
    },
    warning = function(w) {
      conditions <<- c(conditions, paste("warning:", conditionMessage(w)))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      conditions <<- c(conditions, paste("message:", sub("\n$", "", conditionMessage(m))))
      invokeRestart("muffleMessage")
    }
  )
  res <- Filter(Negate(is.null), res)
  for (part in intersect(names(res), c("rho", "tau", "tauy", "objective", "tau.row", "tau.col"))) {
    choric_rows[[length(choric_rows) + 1]] <- choric_long(case, part, res[[part]])
  }
  if (!is.null(res$n.obs)) {
    choric_rows[[length(choric_rows) + 1]] <- choric_long(case, "n.obs", res$n.obs)
  }
  if (length(conditions) > 0) {
    choric_rows[[length(choric_rows) + 1]] <- data.frame(case = case, part = "condition",
                                                         row = seq_along(conditions),
                                                         column = conditions, value = NA)
  }
}
ref("choric_options", do.call(rbind, choric_rows))
# psych's empty cells: the complete cases of a and b show a = 0 only, and psych still finds rho
choric_toy <- data.frame(a = c(0, 0, 0, 0, 1, 1, NA, NA, 1, 0),
                         b = c(1, 0, 1, 0, NA, NA, 1, 0, NA, 1),
                         c = c(1, 1, 0, 0, 1, 0, 1, 0, 1, 0))
ref("choric_options_toy", data.frame(psych::tetrachoric(choric_toy)$rho, check.names = FALSE))
options(choric_op)
##########################################################################################
# REPORT CORRELATION (psych::corr.test through rwf)
##########################################################################################
correlation_cases <- list(
  complete = list(x = df_insurance[, c("age", "bmi", "children", "charges")], y = NULL, use = "pairwise",
                  method = "pearson", adjust = "holm"),
  missing = list(x = df_ocean_missing[, 1:5], y = NULL, use = "pairwise", method = "pearson", adjust = "holm"),
  spearman = list(x = df_ocean_missing[, 1:5], y = NULL, use = "pairwise", method = "spearman", adjust = "BH"),
  kendall = list(x = df_ocean_missing[, 1:5], y = NULL, use = "complete", method = "kendall", adjust = "none"),
  xy = list(x = df_ocean_missing[, 1:3], y = df_ocean_missing[, 6:8], use = "pairwise", method = "pearson",
            adjust = "hommel")
)
for (case in names(correlation_cases)) {
  k <- correlation_cases[[case]]
  result <- report_correlation(k$x, k$y, use = k$use, method = k$method, adjust = k$adjust, scatterplot = FALSE)
  for (part in setdiff(names(result), "ci")) ref(paste0("report_correlation_", case, "_", part), result[[part]])
  ref(paste0("report_correlation_", case, "_ci"), data.frame(pair = rownames(result$ci), result$ci))
}
##########################################################################################
# REPORT REGRESSION
##########################################################################################
regression_cases <- list(simple = charges ~ age, mixed = charges ~ age * bmi + smoker + region,
                         additive = charges ~ age + bmi + children)
for (case in names(regression_cases)) {
  model <- eval(bquote(lm(.(regression_cases[[case]]), data = df_insurance)))
  set.seed(1)
  result <- report_regression(model, plot_diagnostics = FALSE)
  for (part in c("r", "coefficients", "deviance", "durbin_watson", "vif", "call")) {
    ref(paste0("report_regression_", case, "_", part), result[[part]])
  }
  ref(paste0("report_regression_", case, "_anova"), data.frame(term = rownames(result$anova), result$anova,
                                                                 check.names = FALSE))
  ref(paste0("report_regression_", case, "_variance_covariance"), result$variance_covariance)
  ref(paste0("report_regression_", case, "_outlier_test"), data.frame(observation = rownames(result$outlier_test),
                                                                        result$outlier_test))
  ref(paste0("report_regression_", case, "_diagnostics"), result$diagnostics)
}
##########################################################################################
# LM INFLUENCE MEASURES OF AN ALIASED MODEL (stats::lm.influence on R's pivoted QR: the hat values
# and sigma use the rank, dfbeta has a column for each coefficient that is not NA; rwf's
# report_regression stops on such a model, pwf's runs)
##########################################################################################
aliased_collinear <- df_insurance[1:40, ]
aliased_collinear$age_bmi <- aliased_collinear$age + aliased_collinear$bmi
aliased_cell <- df_insurance[1:60, ]
aliased_cell <- aliased_cell[!(aliased_cell$smoker == "yes" & aliased_cell$region == "southwest"), ]
aliased_cases <- list(
  collinear = lm(charges ~ age + age_bmi + bmi + children, data = aliased_collinear),
  empty_cell = lm(charges ~ smoker * region, data = aliased_cell)
)
for (case in names(aliased_cases)) {
  model <- aliased_cases[[case]]
  ref(paste0("lm_influence_aliased_", case), data.frame(
    hatvalues = stats::hatvalues(model), sigma = stats::lm.influence(model)$sigma,
    rstandard = stats::rstandard(model), rstudent = stats::rstudent(model),
    cooks_distance = stats::cooks.distance(model), dffits = stats::dffits(model),
    covratio = stats::covratio(model), dfbeta = stats::dfbeta(model), check.names = FALSE
  ))
}
##########################################################################################
# REPORT LOGISTIC (rwf::report_logistic returns only its result: its body is rerun returning the confusion matrix
# and the cut search too)
##########################################################################################
infert_data <- datasets::infert[, c("education", "age", "parity", "induced", "case", "spontaneous")]
infert_data$education <- as.character(infert_data$education)
ref("infert", infert_data)
infert_data <- utils::read.csv(file.path(out_dir, "infert.csv"), stringsAsFactors = FALSE)
report_logistic_result <- rwf::report_logistic
report_logistic_body <- as.list(body(report_logistic_result))
# since 2026-12-22 the body ends with return(result), which would end the call before the return added here
if (identical(report_logistic_body[[length(report_logistic_body)]], quote(return(result)))) {
  report_logistic_body <- report_logistic_body[-length(report_logistic_body)]
}
body(report_logistic_result) <- as.call(c(report_logistic_body, quote(
  return(list(result = result, cmatrix = cmatrix, confusion_performance = confusion_performance)))))
environment(report_logistic_result) <- asNamespace("rwf")
logistic_cases <- list(
  education = list(formula = case ~ education, family = "binomial", validation = FALSE),
  numeric = list(formula = case ~ age + parity + spontaneous, family = "binomial", validation = FALSE),
  mixed = list(formula = case ~ education + age, family = "binomial", validation = FALSE),
  validation = list(formula = case ~ age + parity + spontaneous, family = "binomial", validation = TRUE),
  poisson = list(formula = spontaneous ~ age + parity, family = "poisson", validation = FALSE),
  gaussian = list(formula = age ~ parity + induced, family = "gaussian", validation = FALSE)
)
for (case in names(logistic_cases)) {
  k <- logistic_cases[[case]]
  model <- eval(bquote(glm(.(k$formula), family = .(as.name(k$family)), data = infert_data)))
  out <- report_logistic_result(model, validation_data = if (k$validation) infert_data else NULL)
  result <- out$result
  for (part in c("result_R2_logistic", "result_X2_logistic", "logistic_output", "scores", "model_call")) {
    ref(paste0("report_logistic_", case, "_", part), result[[part]])
  }
  ref(paste0("report_logistic_", case, "_coefficients"), data.frame(term = rownames(result$coefficients),
                                                                    result$coefficients, check.names = FALSE))
  ref(paste0("report_logistic_", case, "_VIF"), data.frame(term = rownames(result$VIF), result$VIF,
                                                           check.names = FALSE))
  ref(paste0("report_logistic_", case, "_score_descriptives"), result$score_descriptives)
  ref(paste0("report_logistic_", case, "_cmatrix"), data.frame(out$cmatrix, check.names = FALSE))
  ref(paste0("report_logistic_", case, "_cut_performance"), out$confusion_performance$cut_performance)
  ref(paste0("report_logistic_", case, "_cut"), data.frame(out$confusion_performance$cut))
}
##########################################################################################
# GLM INFLUENCE MEASURES (R 4.6.2: Pearson residuals, and no leave-one-out dispersion for binomial
# and poisson; a logistic model with an influential point and weighted fits)
##########################################################################################
influence_toy <- data.frame(x = c(1:19, 30), y = c(1, rep(0, 9), 1, 1, 1, 0, 1, 1, 1, 1, 1, 0))
influence_weights <- rep(c(1, 2, 3, 1), 62)
influence_cases <- list(
  toy = glm(y ~ x, family = binomial, data = influence_toy),
  binomial_weighted = glm(case ~ education + spontaneous, family = binomial, data = infert_data,
                          weights = influence_weights),
  poisson_weighted = glm(spontaneous ~ age + parity, family = poisson, data = infert_data,
                         weights = influence_weights),
  quasibinomial_weighted = glm(case ~ age + parity, family = quasibinomial, data = infert_data,
                               weights = influence_weights),
  gaussian_weighted = glm(age ~ parity + spontaneous, family = gaussian, data = infert_data,
                          weights = influence_weights)
)
for (case in names(influence_cases)) {
  model <- influence_cases[[case]]
  ref(paste0("glm_influence_", case), data.frame(
    rstandard = stats::rstandard(model), rstudent = stats::rstudent(model),
    dffits = stats::dffits(model), hatvalues = stats::hatvalues(model),
    cooks_distance = stats::cooks.distance(model), dfbeta = stats::dfbeta(model),
    check.names = FALSE
  ))
}
##########################################################################################
# TRAIN TEST (confusion tables, cut search, kappas, dummy coding, ROC)
##########################################################################################
train_test_cases <- list(
  numbers = list(observed = c(1, 2, 3, 4, 5, 10), predicted = c(1, 2, 3, 4, 5, 11)),
  ordinal = list(observed = c(1, 2, 2, 2, 2, 3, 3, 1, 2), predicted = c(1, 1, 2, 2, 2, 3, 2, 2, 3)),
  labels = list(observed = c("no", "no", "yes", "yes", "no"), predicted = c("no", "yes", "yes", "no", "no"))
)
for (case in names(train_test_cases)) {
  k <- train_test_cases[[case]]
  ref(paste0("confusion_matrix_percent_", case), data.frame(row = rownames(confusion_matrix_percent(k$observed, k$predicted)),
                                                            confusion_matrix_percent(k$observed, k$predicted),
                                                            check.names = FALSE))
  ref(paste0("compute_proportion_accurate_", case), compute_proportion_accurate(k$observed, k$predicted))
}
set.seed(11)
cut_observed <- rbinom(150, 1, 0.4)
cut_predicted <- round(pmin(1, cut_observed * 0.3 + runif(150, 0, 0.7)), 6)
ref("confusion_performance_data", data.frame(observed = cut_observed, predicted = cut_predicted))
for (step in c(0.1, 0.05)) {
  cp <- result_confusion_performance(cut_observed, cut_predicted, step = step)
  ref(paste0("confusion_performance_", step * 100, "_cut_performance"), cp$cut_performance)
  ref(paste0("confusion_performance_", step * 100, "_cut"), data.frame(cut = cp$cut))
}
# plot_roc_auc: in "PLOT ROC WITH THE DIRECTION OF predicted" at the end, since rwf's plot_roc() of 21/12
dummy_data <- data.frame(numeric_var = c(1, 2, 3, 4, 5), n2 = c(5, 3, 3, 9, 1),
                         factor_var = c("B", "A", "A", "B", "C"), other = c("x", "y", "x", "x", "x"))
ref("recode_scale_dummy_data", dummy_data)
ref("recode_scale_dummy_two", recode_scale_dummy(dummy_data))
ref("recode_scale_dummy_one", recode_scale_dummy(dummy_data[, 1:3]))
##########################################################################################
# REPORT HLR
##########################################################################################
sleepstudy <- data.frame(lme4::sleepstudy)
sleepstudy$Subject <- as.character(sleepstudy$Subject)
sleepstudy$Fatigue <- round(sleepstudy$Reaction / 50 + sin(seq_len(nrow(sleepstudy))), 4)
ref("sleepstudy", sleepstudy)
ref("report_hlr_sleepstudy", report_hlr(df = sleepstudy, corlist = c(1, 4), factorlist = 3, predictor = "Days",
                                        random_effect = "Subject"))
# as rwf's example, grouping by the predictor: the random-effect variances are 0 at the maximum
ref("report_hlr_infert", report_hlr(df = utils::read.csv(file.path(out_dir, "infert.csv"), stringsAsFactors = FALSE),
                                    corlist = c(2, 3, 4, 6), factorlist = 1, predictor = "case",
                                    random_effect = "case"))
##########################################################################################
# REPORT LDA (MASS::lda)
##########################################################################################
ref("iris", datasets::iris)
iris_data <- utils::read.csv(file.path(out_dir, "iris.csv"), stringsAsFactors = FALSE)
infert_data <- utils::read.csv(file.path(out_dir, "infert.csv"), stringsAsFactors = FALSE)
lda_models <- list(infert = MASS::lda(case ~ ., data = infert_data),
                   iris = MASS::lda(Species ~ ., data = iris_data),
                   iris_two = MASS::lda(Species ~ Sepal.Length + Petal.Width, data = iris_data))
for (case in names(lda_models)) {
  result <- report_lda(lda_models[[case]])
  ref(paste0("report_lda_", case, "_prior_counts"), data.frame(class = rownames(result$prior_counts),
                                                               result$prior_counts, check.names = FALSE))
  ref(paste0("report_lda_", case, "_coefficients"), data.frame(variable = rownames(result$coefficients),
                                                              result$coefficients, check.names = FALSE))
  ref(paste0("report_lda_", case, "_model_description"), result$model_description)
  ref(paste0("report_lda_", case, "_cmatrix"), data.frame(row = rownames(result$cmatrix), result$cmatrix,
                                                          check.names = FALSE))
  ref(paste0("report_lda_", case, "_call"), result$call)
  ref(paste0("report_lda_", case, "_posterior"), data.frame(predict(lda_models[[case]])$posterior, check.names = FALSE))
}
##########################################################################################
# TIME SERIES
##########################################################################################
lh_values <- as.numeric(datasets::lh)
ref("lh", data.frame(value = lh_values))
ref("plot_ts_lh", plot_ts(lh_values)$data)
acf_plot <- plot_acf(lh_values)
ref("plot_acf_lh", acf_plot$data)
# the dashed white-noise bounds: the data of the one layer with a type column
ref("plot_acf_lh_bounds", Filter(function(layer) "type" %in% names(layer$data), acf_plot$layers)[[1]]$data)
ref("plot_acf_lh_10", plot_acf(lh_values, lag.max = 10)$data)
moving <- data.frame(a = lh_values, b = lh_values^2)
ref("compute_moving_average_lh", compute_moving_average(moving, 2))
##########################################################################################
# STATISTICAL HELPERS
##########################################################################################
standard_vector <- c(3, 7, 1, 7, NA, 12, 5, 9, 2, 7, 15, 4)
ref("compute_standard_all", compute_standard(standard_vector, type = "all"))
ref("compute_standard_types", data.frame(sapply(c("z", "uz", "sten", "t", "stanine", "center", "center_reversed",
                                                  "percent", "percentile", "scale_zero_one", "normal_density",
                                                  "cumulative_density"),
                                                function(type) compute_standard(standard_vector, mean = 2, sd = 3,
                                                                                type = type))))
set.seed(3)
noise <- data.frame(v1 = rnorm(50), e1 = rnorm(50, sd = 0.5), v2 = rnorm(50), e2 = rnorm(50, sd = 0.3))
noise$v2 <- noise$v2 + noise$v1
ref("disattenuation_data", noise)
ref("statistical_helpers", data.frame(
  disattenuation = compute_disattenuation(noise$v1, noise$e1, noise$v2, noise$e2),
  skewness = compute_skewness(standard_vector), kurtosis = compute_kurtosis(standard_vector),
  standard_error = compute_standard_error(standard_vector),
  confidence_interval = compute_confidence_interval(standard_vector),
  sidak = compute_adjustment(0.05, 7)$sidak, bonferroni = compute_adjustment(0.05, 7)$bonferroni))
##########################################################################################
# STRING HELPERS
##########################################################################################
words <- c("_hello world_", "TES.T", "a  b\tc", "mixed-Case_text", "x", "Long sentence that needs wrapping at twelve")
ref("strings_vectorised", data.frame(
  input = words, proper = str_proper(words), aes = str_aes(words), aes_plain = str_aes(words, proper = FALSE),
  right = str_sub(words, 3, "right"), left = str_sub(words, 3, "left"), squish = str_squish(words),
  wrap = str_wrap(words, 12), pad_left = str_pad(words, 8, "left", "*"), pad_both = str_pad(words, 9, "both", "-"),
  count_e = str_count(words, "e"), count_fixed = str_count(words, fixed(".")),
  replace = str_replace(words, "[aeiou]", "#"), replace_all = str_replace_all(words, "[aeiou]", "#"),
  replace_fixed = str_replace_all(words, fixed("."), "!"),
  mgsub = str_mgsub(words, c("[.]", "_", "-"), "+")))
ref("str_split", str_split(c("a/b/c", "d/e/f"), include_original = TRUE))
ref("str_split_fixed", data.frame(str_split_fixed(c("a-b-c-d", "e-f", "g"), "-", 3)))
# str_split_fixed() and str_count() on edge cases: matches at the start or end, doubled
# separators, NA, "", Greek, regex specials, zero-length matches; n = 1, 2, 3 and Inf
grid_strings <- c(".a.b.", "..", "a..b", "a.b.c.d", NA, "", "α.β.γ", "a+b|c", "a(b)c\\d",
                  "a$b^c", "a b  c", " a b ", "aXbxc")
grid_patterns <- list(fixed("."), "\\.", ".", "[.,]", "", "\\s+", " ", fixed("+"), "\\|",
                      fixed("("), "\\\\", fixed("\\"), "b*", "(?=b)", "^a", "c$", "\\$|\\^",
                      "(?i)x", "β?", fixed(""))
grid_split <- list()
grid_count <- list()
for (pattern in grid_patterns) {
  is_fixed <- inherits(pattern, "fixed_pattern")
  grid_count[[length(grid_count) + 1]] <- data.frame(
    pattern = as.character(pattern), fixed = is_fixed, row = seq_along(grid_strings),
    count = str_count(grid_strings, pattern))
  for (n in c(1, 2, 3, Inf)) {
    pieces <- str_split_fixed(grid_strings, pattern, n)
    grid_split[[length(grid_split) + 1]] <- data.frame(
      pattern = as.character(pattern), fixed = is_fixed, n = n, row = c(row(pieces)),
      col = c(col(pieces)), value = c(pieces))
  }
}
ref("str_split_fixed_grid", do.call(rbind, grid_split))
ref("str_count_grid", do.call(rbind, grid_count))
##########################################################################################
# CDF (the original, slower check of rwf)
##########################################################################################
df_titanic <- load_data("titanic")
df_types <- df_titanic[, c("survived", "pclass", "name", "sex", "age", "fare", "cabin", "body")]
df_types$sex <- factor(df_types$sex)
df_types$class <- factor(c("first", "second", "third")[df_types$pclass],
                         levels = c("first", "second", "third"), ordered = TRUE)
df_types$alive <- df_types$survived == 1
df_types$alive[c(5, 9)] <- NA
df_types$date <- as.Date("2020-01-01") + seq_len(nrow(df_types)) - 1
df_types$fare[1:2] <- c(Inf, -Inf)
df_types$empty <- NA_real_
for (case in list(list(name = "cdf_types", args = list()),
                  list(name = "cdf_types_nuniques", args = list(nuniques = 3)),
                  list(name = "cdf_head_nuniques", args = list(nuniques = 25, name_length = 5), rows = 20))) {
  data <- if (is.null(case$rows)) df_types else df_types[seq_len(case$rows), ]
  result <- suppressWarnings(do.call(cdf, c(list(df = data), case$args)))
  ref(paste0(case$name, "_check"), result$check)
  ref(paste0(case$name, "_summary"), result$summary)
}
##########################################################################################
# ANOVA PLOTS (data behind the plots)
##########################################################################################
oneway <- plot_oneway(df = df_insurance, dv = c(3, 7), iv = c(2, 5, 6))
ref("plot_oneway_plot_data_df", oneway$plot_data_df)
ref("plot_oneway_keys", data.frame(key = names(oneway$plot_data)))
interaction <- plot_interaction(df = df_insurance, dv = 7, iv = c(2, 5, 6))
ref("plot_interaction_plot_data_df", interaction$plot_data_df)
ref("plot_interaction_keys", data.frame(key = names(interaction$plot_data)))
##########################################################################################
# LAVAAN WLSMV (ordered indicators)
##########################################################################################
wlsmv_items <- c(paste0("E", 1:5), paste0("N", 1:5))
wlsmv_data <- list(ordinal = df_ocean_500[, wlsmv_items],
                   binary = data.frame(lapply(df_ocean_500[, wlsmv_items], function(x) as.integer(x > 3))))
ref("wlsmv_binary_data", wlsmv_data$binary)
wlsmv_model <- "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5"
for (case in names(wlsmv_data)) {
  for (parameterization in c("delta", "theta")) {
    fit <- lavaan::cfa(wlsmv_model, data = wlsmv_data[[case]], ordered = wlsmv_items, estimator = "WLSMV",
                       parameterization = parameterization)
    prefix <- paste0("wlsmv_", case, "_", parameterization)
    ref(paste0(prefix, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
    fm <- lavaan::fitMeasures(fit)
    ref(paste0(prefix, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
    if (parameterization == "delta") {
      sampstat <- lavaan::lavInspect(fit, "sampstat")
      ref(paste0("wlsmv_", case, "_th"), data.frame(th = as.numeric(sampstat$th), name = names(sampstat$th)))
      ref(paste0("wlsmv_", case, "_cor"), data.frame(unclass(sampstat$cov), check.names = FALSE))
      ref(paste0("wlsmv_", case, "_gamma"), data.frame(unclass(lavaan::lavInspect(fit, "gamma")), check.names = FALSE))
      ref(paste0("wlsmv_", case, "_wls_v"), data.frame(w = diag(lavaan::lavInspect(fit, "wls.v"))))
    }
  }
}
##########################################################################################
# THURSTONIAN IRT (thurstonianIRT::fit_TIRT_lavaan on its triplets data, rwf's examples)
##########################################################################################
suppressPackageStartupMessages(library(thurstonianIRT))
tirt_env <- new.env()
utils::data("triplets", package = "thurstonianIRT", envir = tirt_env)
triplets <- tirt_env$triplets
ref("tirt_triplets", triplets)
tirt_blocks <- set_block(c("i1", "i2", "i3"), traits = c("t1", "t2", "t3"), signs = c(1, 1, 1)) +
  set_block(c("i4", "i5", "i6"), traits = c("t1", "t2", "t3"), signs = c(-1, 1, 1)) +
  set_block(c("i7", "i8", "i9"), traits = c("t1", "t2", "t3"), signs = c(1, 1, -1)) +
  set_block(c("i10", "i11", "i12"), traits = c("t1", "t2", "t3"), signs = c(1, -1, 1))
triplets_long <- make_TIRT_data(data = triplets, blocks = tirt_blocks, direction = "larger", format = "pairwise",
                                family = "bernoulli", range = c(0, 1))
writeLines(thurstonianIRT:::make_lavaan_code(triplets_long), file.path(out_dir, "tirt_lavaan_model.txt"))
for (estimator in c("ULSMV", "WLSMV")) {
  tirt_fit <- fit_TIRT_lavaan(triplets_long, estimator = estimator)
  prefix <- paste0("tirt_", tolower(estimator))
  ref(paste0(prefix, "_parameters"), lavaan::parameterEstimates(tirt_fit$fit))
  fm <- lavaan::fitMeasures(tirt_fit$fit)
  ref(paste0(prefix, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  pars <- extract_tirt_params(tirt_fit)
  ref(paste0(prefix, "_lambda"), data.frame(indicator = rownames(pars$lambda), unclass(pars$lambda), check.names = FALSE))
  ref(paste0(prefix, "_vectors"), data.frame(indicator = names(pars$theta_diag), theta_diag = as.numeric(pars$theta_diag),
                                             tau = as.numeric(pars$tau), nu = as.numeric(pars$nu)))
  ref(paste0(prefix, "_psi"), data.frame(unclass(pars$Psi), check.names = FALSE))
  heywood <- check_heywood(tirt_fit$fit, verbose = FALSE)
  ref(paste0(prefix, "_heywood"), data.frame(item = names(heywood), value = vapply(heywood, function(x)
    if (is.data.frame(x)) nrow(x) else if (is.logical(x)) as.numeric(x) else NA_real_, numeric(1))))
}
##########################################################################################
# DATASETS (how R reads pwf's CSVs)
##########################################################################################
dataset_summary <- do.call(rbind, lapply(c("admission", "automotive_data", "blood_pressure", "co2", "crop_yield",
                                           "difficile", "insurance", "ocean", "personality", "responses",
                                           "responses_state", "sexual_comp", "titanic"), function(name) {
  path <- file.path(data_dir, paste0(name, ".csv"))
  df <- if (name == "ocean") utils::read.delim(path, stringsAsFactors = FALSE) else utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
  data.frame(dataset = name, column = names(df), numeric = vapply(df, is.numeric, logical(1)),
             missing = vapply(df, function(x) sum(is.na(x)), numeric(1)),
             total = vapply(df, function(x) if (is.numeric(x)) sum(x, na.rm = TRUE) else NA_real_, numeric(1)),
             row.names = NULL)
}))
ref("datasets_summary", dataset_summary)
# the help pages of rwf's datasets (roxygen of DATA.R), as Rd source: pwf's DATASET_DOCS follow them
rd_db <- tools::Rd_db("rwf")
rd_names <- grep("^df_", names(rd_db), value = TRUE)
ref("datasets_rd", data.frame(
  dataset = sub("^df_(.*)[.]Rd$", "\\1", rd_names),
  rd = vapply(rd_db[rd_names], function(rd) paste(as.character(rd, deparse = TRUE), collapse = ""),
              character(1)),
  row.names = NULL))
##########################################################################################
# UTILITY MODULES (recode, keys, unix time, matrix, mathematical, generate data, IRT U)
##########################################################################################

matrix_df <- function(m) {
  # a matrix as a data frame: rownames (if any) in a "row" column, then the cells
  d <- as.data.frame(m, stringsAsFactors = FALSE)
  names(d) <- if (is.null(colnames(m))) paste0("V", seq_len(ncol(m))) else colnames(m)
  if (!is.null(rownames(m))) d <- cbind(row = rownames(m), d)
  d
}
vector_df <- function(...) {
  data.frame(..., stringsAsFactors = FALSE, check.names = FALSE)
}

##########################################################################################
# FUNCTIONS_RECODE
##########################################################################################
ref("recode_dummy_arrange_text", dummy_arrange(c("Agree,Hi", "All", "Hi,All,Agree", "Hi")))
ref("recode_dummy_arrange_numeric", dummy_arrange(c(1, 3, 2, 4, 1)))
ref("recode_dummy_arrange_case", dummy_arrange(c("b", "B", "a", "A")))
ref("recode_dummy_arrange_spaces", dummy_arrange(c("A, B", "B", "")))
ref("recode_dummy_arrange_na", dummy_arrange(c("A,B", NA, "C")))
ref("recode_dummy_arrange_sort", dummy_arrange(c("2,10", "1", "10,3")))
# one response value: R drops the one-column data frame to a vector
ref("recode_dummy_arrange_single", vector_df(value = dummy_arrange(c("x", "x"))))
# edge cases of the split by rwf's str_split_fixed(n = Inf): leading, trailing and doubled commas,
# spaces, tabs, numbers, factors, NA, "", names of the placeholder columns (X1, V1); one row per
# result column with its cells pasted ("(vector)" for a vector, "(none)" for no column)
dummy_cases <- list(
  commas = c(",A,B", "A,,B", "A,B,", ",", "A , B", " A,B ", "A"), one = "A", ones = c("A", "A"),
  decimal = c(1.5, 2), na_first = c(NA, "A,B"), empty = c("", "A,B"),
  factor = factor(c("A,B", "B")), inf = c("Inf,A", "-Inf,B"), tabs = c("A\tB,C", "A\n,B"),
  na_text = c("NA,A", "B"), all_na = c(NA, NA), x1 = c("X1,B", "B"), x2 = c("X2,B", "B,C"),
  wide = c("A,B,C,D", "E"),
  logical = c(TRUE, FALSE), greek = c("α,β", "Ω"), blank = c(" ", "A,B"), semicolon = c("A;B", "C"),
  trailing = c("A,,", ",,B"), only_commas = c(",,", "A,B"), big = c(1e6, 25), negative = c(-1, 2),
  overlap = c("1,2", "2,3"), space_after = c("A, B", "B,A"), space_before = c(" A", "A"),
  twice = c("A,A", "B"), numbers_text = c("10", "9", "1,100"), empties = c("", ""),
  dot = c("A.B", "C"), mixed = c("x,y", NA, "", "y"), v1 = c("V1,B", "C"))
ref("recode_dummy_arrange_grid", do.call(rbind, lapply(names(dummy_cases), function(case) {
  result <- dummy_arrange(vector = dummy_cases[[case]])
  if (!is.data.frame(result)) {
    return(vector_df(case = case, column = "(vector)", cells = paste(result, collapse = "")))
  }
  if (ncol(result) == 0) {
    return(vector_df(case = case, column = "(none)", cells = strrep("-", nrow(result))))
  }
  vector_df(case = case, column = names(result),
            cells = vapply(result, paste, character(1), collapse = ""))
})))

ref("recode_flatten_list_named", flatten_list(list(a = list(x = 1:2, y = c("p", "q")), b = list(x = 3:4))))
ref("recode_flatten_list_unnamed", flatten_list(list(list(x = 1:2), list(x = 3:4, z = 5))))
ref("recode_flatten_list_vectors", flatten_list(list(a = 1:2, b = 3:4)))
ref("recode_flatten_list_frames", flatten_list(list(a = data.frame(m = 1, n = "z"), b = data.frame(m = 2))))

ref("recode_swap_numeric", vector_df(input = c(1:10, 1, 2, 3), output = swap(c(1:10, 1, 2, 3))))
ref("recode_swap_na", vector_df(input = c(1L, 3L, 3L, NA, 2L), output = swap(c(1L, 3L, 3L, NA, 2L))))
ref("recode_swap_text", vector_df(input = c("b", "B", "a", "A", "b"), output = swap(c("b", "B", "a", "A", "b"))))
ref("recode_swap_decimal", vector_df(input = c(1.5, 10, 2), output = swap(c(1.5, 10, 2))))

drop_levels_df <- function(d) {
  # factors as text plus their levels joined by "|"
  out <- list()
  for (n in names(d)) {
    out[[n]] <- as.character(d[[n]])
    if (is.factor(d[[n]])) out[[paste0(n, "_levels")]] <- rep(paste(levels(d[[n]]), collapse = "|"), nrow(d))
  }
  data.frame(out, stringsAsFactors = FALSE, check.names = FALSE)
}
df_levels <- data.frame(
  numeric1 = 1:20,
  factor1 = factor(c(rep("A", 10), rep("B", 10)), levels = c("A", "B", "C", "D")),
  factor2 = factor(c(rep("A", 3), rep("B", 17)))
)
ref("recode_drop_levels_9", drop_levels_df(drop_levels(df_levels, minimum_frequency = 9)))
ref("recode_drop_levels_10", drop_levels_df(drop_levels(df_levels, minimum_frequency = 10)))
ref("recode_drop_levels_index", drop_levels_df(drop_levels(df_levels, factor_index = 3, minimum_frequency = 3)))
df_levels_other <- data.frame(g = factor(c("Other", "x", "x", "y")), h = c("a", "a", "b", "c"))
ref("recode_drop_levels_other", drop_levels_df(drop_levels(df_levels_other, minimum_frequency = 1)))
ref("recode_drop_levels_character", drop_levels_df(drop_levels(df_levels_other, factor_index = 2, minimum_frequency = 1)))

##########################################################################################
# FUNCTIONS_KEYS
##########################################################################################
keys_df <- function(key_list) {
  do.call(rbind, lapply(seq_along(key_list), function(i) {
    data.frame(dimension = rep(i, length(key_list[[i]])), question = key_list[[i]])
  }))
}
ref("keys_questions_by_keys", keys_df(questions_by_keys(c(1, 2, 3, 4, 5, 1, 2, 3, 4, 5))))
ref("keys_questions_by_keys_uneven", keys_df(questions_by_keys(c(3, 1, 1, 2, 3, 3))))
ref("keys_questions_by_keys_no_one", data.frame(lengths = lengths(questions_by_keys(c(2, 2, 3)))))
ref("keys_questions_dimensions_dataframe",
    questions_dimensions_dataframe(c(3, 1, 1, 2, 3, 3), paste0("Dimension", 1:3),
                                   paste0("Elaborated_Dimension", 1:3), paste0("Question", 1:6)))

##########################################################################################
# FUNCTIONS_UNIX_TIME
##########################################################################################
d1 <- as.Date("2026-01-15")
d2 <- as.POSIXct("2026-01-15 14:30:00", tz = "GMT")
ref("unix_time_date", decompose_datetime(x = d1))
ref("unix_time_date_extended", decompose_datetime(x = d1, extended = TRUE))
ref("unix_time_datetime", decompose_datetime(x = d2))
ref("unix_time_datetime_extended", decompose_datetime(x = d2, extended = TRUE))
ref("unix_time_text_date", decompose_datetime(x = "01/15/1900", format = "%m/%e/%Y", extended = TRUE))
times <- c("2026-03-01 23:00:00", "2026-03-01 05:05:09", "2026-07-04 13:00:01", "2026-12-31 00:30:00")
ref("unix_time_text_datetime",
    decompose_datetime(x = times, format = "%Y-%m-%d %H:%M:%S", extended = TRUE))
ref("unix_time_text_breaks",
    decompose_datetime(x = times, format = "%Y-%m-%d %H:%M:%S", extended = TRUE, breaks = c(-1, 6, 12, 18, 22, 24)))
ref("unix_time_text_tz",
    decompose_datetime(x = times, format = "%Y-%m-%d %H:%M:%S", tz = "America/New_York", extended = TRUE))
ref("unix_time_fraction", decompose_datetime(x = c(d2 + 0.5, d2 + 3600.25), extended = TRUE))
# a missing value (NA, or text that does not match the format) gives rwf's pieces of ";  ;  ;"
ref("unix_time_missing_date", decompose_datetime(x = c(d1, NA, d1 + 200), extended = TRUE))
ref("unix_time_missing_text",
    decompose_datetime(x = c(NA, times[1:2], "2026-13-45 10:00:00"), format = "%Y-%m-%d %H:%M:%S",
                       tz = "Europe/Athens", extended = TRUE))
ref("unix_time_missing_fraction", decompose_datetime(x = c(d2 + 0.5, NA, d2 + 3600.25)))
ref("unix_time_excel", data.frame(convert_excel_unix_timestamp(c(1, 25569, 45000.5))))

##########################################################################################
# FUNCTIONS_MATRIX
##########################################################################################
m1 <- matrix(1:9, nrow = 3, ncol = 3)
m2 <- matrix(c(11:18, 0.5), nrow = 3, ncol = 3)
ref("matrix_triangle_lower", matrix_df(matrix_triangle(m = m1)))
ref("matrix_triangle_lower_na", matrix_df(matrix_triangle(m = m1, diagonal = NA, type = "lower")))
ref("matrix_triangle_upper_na", matrix_df(matrix_triangle(m = m1, diagonal = NA, type = "upper")))
ref("matrix_triangle_upper", matrix_df(matrix_triangle(m = m1, diagonal = NULL, type = "upper")))
df_matrix <- data.frame(a = c(1, 2, 3), b = c(4, 5, 6), c = c(7, 8, 9), row.names = c("r1", "r2", "r3"))
ref("matrix_triangle_frame", matrix_df(matrix_triangle(df_matrix, off_diagonal = 0, diagonal = c(-1, -2, -3), type = "upper")))
ref("matrix_triangle_wide", matrix_df(matrix_triangle(matrix(1:6, 2))))
ref("matrix_triangle_tall", matrix_df(matrix_triangle(matrix(1:6, 3), type = "upper")))
ref("matrix_display_upper", matrix_df(display_upper_lower_triangle(m_upper = m1, m_lower = m2, diagonal = "upper")))
ref("matrix_display_lower", matrix_df(display_upper_lower_triangle(m_upper = m1, m_lower = m2, diagonal = "lower")))
ref("matrix_display_na", matrix_df(display_upper_lower_triangle(m_upper = m1, m_lower = m2, diagonal = NA)))
ref("matrix_display_value", matrix_df(display_upper_lower_triangle(m_upper = m1, m_lower = m2, diagonal = 1)))
ref("matrix_display_values", matrix_df(display_upper_lower_triangle(m_upper = m1, m_lower = m2, diagonal = c(1, 2, 3))))
ref("matrix_display_text", matrix_df(display_upper_lower_triangle(m_upper = m1, m_lower = m2, diagonal = c("X1", "X2", "X3"))))
m_lower <- matrix_triangle(matrix(1:9, nrow = 3, ncol = 3), type = "lower", diagonal = NA)
m_upper <- matrix_triangle(matrix(11:19, nrow = 3, ncol = 3), type = "upper", diagonal = NA)
ref("matrix_symmetric_lower", matrix_df(symmetric_matrix(matrix = m_lower, duplicate = "lower", diagonal = NA)))
ref("matrix_symmetric_upper", matrix_df(symmetric_matrix(matrix = m_upper, duplicate = "upper", diagonal = NA)))
ref("matrix_symmetric_frame", matrix_df(symmetric_matrix(as.matrix(df_matrix), duplicate = "upper")))
ref("matrix_off_diagonal_index", off_diagonal_index(length = 6))

##########################################################################################
# FUNCTIONS_MATHEMATICAL
##########################################################################################
angles <- c(-pi, 0, 0.5, pi / 2, pi, 10)
ref("mathematical_angles", data.frame(x = angles, rad2deg = rad2deg(angles), deg2rad = deg2rad(angles)))

##########################################################################################
# FUNCTIONS_GENERATE_DATA (random: structure and deterministic parts only)
##########################################################################################
set.seed(12345)
structure_row <- function(call, x) {
  x <- as.data.frame(x)
  data.frame(call = call, nrow = nrow(x), ncol = ncol(x), names = paste(names(x), collapse = "|"),
             classes = paste(sapply(x, function(v) class(v)[1]), collapse = "|"),
             levels = paste(sapply(x, function(v) paste(levels(v), collapse = ",")), collapse = "|"),
             na = sum(is.na(x)), stringsAsFactors = FALSE)
}
ref("generate_data_structure", rbind(
  structure_row("generate_data_normal", generate_data(nrows = 10, ncols = 5)),
  structure_row("generate_data_uniform", generate_data(nrows = 10, ncols = 5, min = 1, max = 5, type = "uniform")),
  structure_row("generate_data_decimal", generate_data(nrows = 10, ncols = 2, min = 1.5, max = 4, type = "uniform")),
  structure_row("generate_data_other", generate_data(nrows = 3, ncols = 2, type = "other")),
  structure_row("generate_factor_random", generate_factor(vector = LETTERS[1:5], ncols = 5, nrows = 10, type = "random")),
  structure_row("generate_factor_balanced", generate_factor(vector = LETTERS[1:5], ncols = 5, nrows = 10, type = "balanced")),
  structure_row("generate_factor_numeric", generate_factor(vector = c(3, 1, 2), ncols = 2, nrows = 4)),
  structure_row("generate_correlation_matrix_default", generate_correlation_matrix(nrows = 4)),
  structure_row("generate_correlation_matrix_named",
                generate_correlation_matrix(matrix(c(1, .5, .5, 1), 2, dimnames = list(c("p", "q"), c("p", "q"))), nrows = 3)),
  structure_row("simulate_correlation_from_sample",
                simulate_correlation_from_sample(data.frame(u = c(1, 2, 3, 5), v = c(2, 1, 4, 4)), nrows = 3)),
  structure_row("generate_missing_frame", generate_missing(data.frame(a = 1:4, b = letters[1:4]), missing = 2))
))
ref("generate_data_balanced", generate_factor(vector = LETTERS[1:5], ncols = 3, nrows = 10, type = "balanced"))
ref("generate_data_balanced_single", data.frame(x = generate_factor(vector = LETTERS[1:5], ncols = 1, nrows = 10, type = "balanced")))
uniform_pool <- function(min, max) {
  paste(sort(unique(unlist(generate_data(nrows = 200, ncols = 5, min = min, max = max, type = "uniform")))), collapse = "|")
}
ref("generate_data_uniform_pool", data.frame(
  min = c(1, 1.5, 3, 0.1), max = c(5, 4, 3, 1),
  values = c(uniform_pool(1, 5), uniform_pool(1.5, 4), uniform_pool(3, 3), uniform_pool(0.1, 1))
))
# the default target correlation matrix of generate_correlation_matrix(nrows = 4), built the way rwf builds it
default_target <- symmetric_matrix(as.matrix(generate_data(ncols = 4, nrows = 4, min = 0.1, max = 1, type = "uniform")))
diag(default_target) <- 1
ref("generate_data_default_target", matrix_df(unname(default_target)))
mr <- generate_multiple_response_vector(responses = c("a", "b", "c"), responded = 2, length = 200)
ref("generate_data_multiple_response", data.frame(
  value = sort(unique(unlist(strsplit(mr, ", ", fixed = TRUE)))), stringsAsFactors = FALSE))
ref("generate_data_multiple_response_counts", data.frame(counts = sort(unique(lengths(strsplit(mr, ", ", fixed = TRUE))))))

##########################################################################################
# GLM_IRT_U
##########################################################################################
theta <- seq(-3, 3, by = 0.5)
ref("irt_u_theta", data.frame(
  theta = theta,
  a5_b0 = compute_unidimensional_theta(a = 5, b = 0, theta = theta),
  a1_bm1 = compute_unidimensional_theta(a = 1, b = -1, theta = theta),
  a10_g1 = compute_unidimensional_theta(a = 10, b = 0, g = .1, theta = theta),
  a2_g2_i9 = compute_unidimensional_theta(a = 2, b = .5, g = .2, i = .9, theta = theta),
  a1_d1 = compute_unidimensional_theta(a = 1, b = 0, d = 1, theta = theta),
  info_1pl = compute_info_1pl(b = 1, theta = theta),
  info_2pl = compute_info_2pl(a = 1.5, b = 1, theta = theta),
  info_3pl = compute_info_3pl(a = 1.5, b = 1, g = .2, theta = theta),
  se_2pl = compute_se_theta(compute_info_2pl(a = 1.5, b = 1, theta = theta))
))
ref("irt_u_theta_vectorised", data.frame(
  value = compute_unidimensional_theta(a = c(1, 2, 0.5), b = c(0, 1, -1), g = c(0, .1, .2), i = c(1, .9, .8), theta = 0.5)
))
ref("irt_u_ability", data.frame(
  example = 1:4,
  theta = c(
    compute_unidimensional_ability(a = c(0.39, 0.45, 0.52, 0.3, 0.35, 0.43, 0.42, 0.44, 0.34, 0.42),
                                   b = c(-1.96, -1.9, -1.38, -0.58, 0.48, -0.81, -0.35, 1.59, 1.33, 2.93),
                                   u = c(1, 1, 1, 1, 0, 0, 1, 0, 1, 0), d = 1.7, g = NULL),
    compute_unidimensional_ability(a = c(1.27, 0.9, 0.94, 0.95, 0.55, 0.6, 0.44, 0.4),
                                   b = c(-0.54, 0.18, 0.21, 1.26, 1.73, -0.87, 1.72, 2.67),
                                   u = c(1, 1, 1, 1, 0, 0, 0, 0), d = 1.7, g = NULL),
    compute_unidimensional_ability(a = c(0.41, 0.32, 0.33, 1.2, 0.63, 0.62, 0.7, 0.61, 0.38, 0.53, 0.6, 1.16),
                                   b = c(-1.4, -1.3, -1.17, 0.2, 0.71, 0.86, -0.12, 0.12, 2.06, 1.38, 1.18, -0.33),
                                   u = c(1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0), d = 1.7, g = NULL),
    compute_unidimensional_ability(a = c(1, 1.5, 2, 0.8), b = c(-1, 0, 1, 2), g = c(.2, .1, .25, .15),
                                   u = c(1, 1, 0, 1))
  )
))
ref("irt_u_ability_limits", data.frame(
  case = c("all_correct", "all_wrong"),
  theta = c(compute_unidimensional_ability(a = c(1, 1, 1), b = c(0, 0, 0), u = c(1, 1, 1)),
            compute_unidimensional_ability(a = c(1, 1, 1), b = c(0, 0, 0), u = c(0, 0, 0), lim_theta = c(-4, 4)))
))
##########################################################################################
# FUNCTIONS (data frame utilities)
##########################################################################################
df_round <- data.frame(x = c(0.15, 2.675, 1.005, -0.5, 2.5, NA, 0.285, -0.05), y = 1:8, label = letters[1:8])
for (type in c("round", "ceiling", "floor", "tenth")) {
  ref(paste0("round_dataframe_", type), round_dataframe(df_round, digits = 1, type = type))
}
df_types <- data.frame(f = c(1, 0.1 + 0.2, NA, 1e-20, 123456789.123), i = c(1L, NA, 3L, 4L, 5L),
                       s = c("\t a \n", "b", NA, " c", "1.5"), l = c(TRUE, FALSE, NA, TRUE, TRUE),
                       stringsAsFactors = FALSE)
ref("change_data_type_character", change_data_type(df_types, "character"))
ref("change_data_type_numeric", suppressWarnings(change_data_type(df_types, "numeric")))
# levels of text with leading whitespace follow the platform's collation, so this column has none
factors <- change_data_type(data.frame(df_types[, c("f", "i", "l")], s = c("b", "B", "a", NA, "A10")), "factor")
ref("change_data_type_factor_levels", data.frame(column = names(factors),
                                                 levels = vapply(factors, function(x) paste(levels(x), collapse = "|"), "")))
combinations <- comparison_combinations(data.frame(b = 1, a = 2, C = 3, `d e` = 4, check.names = FALSE))
ref("comparison_combinations", data.frame(row = row.names(combinations), combinations))
bound <- rbind_all(data.frame(A = 1:2, B = c("x", "y")), data.frame(B = c("z", "w"), C = c(7.5, 8.5), row.names = c("r3", "r4")))
ref("rbind_all", data.frame(row = row.names(bound), bound))
df_nc <- data.frame(a = c(1, NA, Inf, 4), b = c(NA, NA, NA, NA), c = c(5, 5, 5, 5), d = c(-Inf, NaN, 2, 3))
ref("remove_nc_value", remove_nc(df_nc, value = 0))
for (aggressive in c(FALSE, TRUE)) {
  kept <- remove_nc(df_nc[, c("a", "d")], remove_rows = TRUE, aggressive = aggressive)
  ref(paste0("remove_nc_rows_", tolower(aggressive)), data.frame(row = row.names(kept), kept))
}
ref("remove_nc_cols", remove_nc(df_nc, remove_cols = TRUE, remove_zero_variance = TRUE))
ref("replace_na_with_previous", data.frame(value = replace_na_with_previous(c(NA, NA, 3, NA, 5, NA))))
ref("padNA", rwf:::padNA(data.frame(A = 1:2, B = c("x", "y")), 4, first = FALSE))
v1 <- 1:3
v2 <- c(10.5, 20.5)
m <- data.frame(p = 1:4, q = letters[1:4])
ref("c_bind", c_bind(v1, v2, m))
extremes <- min_max_index(c(3, 1, 3, 2, 1))
ref("min_max_index", data.frame(which = rep(c("max", "min"), lengths(extremes)), index = unlist(extremes)))
##########################################################################################
# POWER OF A CORRELATION (pwr::pwr.r.test through rwf)
##########################################################################################
power_cases <- list(two_sided = list(n = 30, r = 0.3, sig.level = 0.05, alternative = "two.sided"),
                    less = list(n = 20, r = -0.25, sig.level = 0.01, alternative = "less"),
                    greater = list(n = 25, r = 0.2, sig.level = 0.05, alternative = "greater"))
for (case in names(power_cases)) {
  ref(paste0("compute_power_r_", case), do.call(compute_power_r, power_cases[[case]])$power_table)
}
power_matrix <- matrix(c(1, 0.3, -0.5, 0.3, 1, 0.1, -0.5, 0.1, 1), nrow = 3)
ref("compute_power_r_matrix", compute_power_r_matrix(power_matrix, n = 15)$power_table)
##########################################################################################
# LOGISTIC MODEL COMPARISON
##########################################################################################
infert_logistic <- utils::read.csv(file.path(out_dir, "infert.csv"), stringsAsFactors = FALSE)
ref("output_compare_model_logistic", output_compare_model_logistic(
  glm(case ~ 1, family = binomial, data = infert_logistic),
  glm(case ~ age + parity + spontaneous, family = binomial, data = infert_logistic)))
ref("compute_y_logistic", data.frame(x = -2:2, y = compute_y_logistic(intercept = 0.5, coefficient = -1.2, x = -2:2)))
##########################################################################################
# CRONBACH'S ALPHA (rwf::report_alpha through psych::alpha, and the alpha helpers)
##########################################################################################
alpha_data <- list(complete = utils::read.csv(file.path(out_dir, "lavaan_data.csv")),
                   missing = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")))
alpha_key <- list(E = paste0("E", 1:5), N = paste0("N", 1:5), single = "E1")
alpha_parts <- c("result_total", "result_item_statistics", "result_dropped")
for (case in names(alpha_data)) {
  invisible(capture.output(alpha <- suppressWarnings(report_alpha(alpha_data[[case]], key = alpha_key))))
  for (part in alpha_parts) ref(paste0("report_alpha_", case, "_", sub("result_", "", part)), alpha[[part]])
}
invisible(capture.output(alpha <- suppressWarnings(report_alpha(
  alpha_data$complete, key = alpha_key[1:2], reverse = list(E = c(1, -1, 1, -1, 1), N = c(1, 1, 1, 1, -1)),
  mini = 1, maxi = 5, cumulative = TRUE))))
for (part in alpha_parts) ref(paste0("report_alpha_reverse_", sub("result_", "", part)), alpha[[part]])
alpha_items <- alpha_data$missing[, paste0("E", 1:5)]
ref("compute_raw_alpha", data.frame(alpha = compute_raw_alpha(alpha_items)))
ref("compute_alpha_diagnostics", compute_alpha_diagnostics(alpha_items))
ref("compute_mean_sd_alpha", compute_mean_sd_alpha(alpha_items))
ref("compute_mean_sd_alpha_divisor", compute_mean_sd_alpha(alpha_items, divisor = 5))
ref("key_to_cfa_model", data.frame(model = key_to_cfa_model(alpha_key[1:2])))
# rwf's workbooks themselves: the E and N scales, and E with a bootstrap of 6 draws after set.seed(1) (serial, as
# psych::alpha draws through mclapply)
alpha_workbook_dir <- tempfile("alpha")
dir.create(alpha_workbook_dir)
alpha_workbook_op <- options(mc.cores = 1)
invisible(capture.output(suppressWarnings(report_alpha(alpha_data$complete, key = alpha_key[1:2],
                                                       file = file.path(alpha_workbook_dir, "alpha")))))
set.seed(1)
invisible(capture.output(suppressWarnings(report_alpha(alpha_data$complete, key = alpha_key[1], n.iter = 6,
                                                       file = file.path(alpha_workbook_dir, "boot")))))
options(alpha_workbook_op)
file.copy(file.path(alpha_workbook_dir, "alpha.xlsx"), file.path(out_dir, "report_alpha_workbook.xlsx"), overwrite = TRUE)
file.copy(file.path(alpha_workbook_dir, "boot.xlsx"), file.path(out_dir, "report_alpha_workbook_boot.xlsx"),
          overwrite = TRUE)
# compute_shrout: in "SHROUT RELIABILITY" at the end, since rwf's compute_shrout() of 21/12
##########################################################################################
# THURSTONIAN IRT HELPERS (scoring with the ULSMV parameters above, and the data helpers)
##########################################################################################
tirt_lambda <- utils::read.csv(file.path(out_dir, "tirt_ulsmv_lambda.csv"), check.names = FALSE)
tirt_lambda <- as.matrix(data.frame(tirt_lambda[, -1], row.names = tirt_lambda$indicator, check.names = FALSE))
tirt_vectors <- utils::read.csv(file.path(out_dir, "tirt_ulsmv_vectors.csv"))
tirt_psi <- as.matrix(utils::read.csv(file.path(out_dir, "tirt_ulsmv_psi.csv"), check.names = FALSE))
tirt_patterns <- utils::read.csv(file.path(out_dir, "tirt_triplets.csv"))[1:25, rownames(tirt_lambda)]
tirt_patterns[3, 2] <- NA
tirt_patterns[5, c(1, 7)] <- NA
ref("score_tirt", data.frame(score_tirt(tirt_patterns, tirt_lambda, tirt_vectors$theta_diag, tirt_vectors$tau,
                                        tirt_psi, tirt_vectors$nu)))
tirt_ranks <- data.frame(a = c(1, 3, 2, 2, 1, 3), b = c(2, 1, 3, 1, 3, 2), c = c(3, 2, 1, 3, 2, 1),
                         d = c(2, 3, 1, 1, 2, 3), e = c(1, 2, 3, 3, 1, 2), f = c(3, 1, 2, 2, 3, 1))
ref("rank_to_binary", data.frame(rank_to_binary(tirt_ranks[, 1:3], 3)))
ref("rank_df_to_binary", rank_df_to_binary(tirt_ranks, 3))
ref("rank3_to_triplets", rank3_to_triplets(rank_to_binary(tirt_ranks[, 1:3], 3)))
ref("generate_matrix_A", data.frame(generate_matrix_A(2, 4)))
ref("generate_matrix_lambda_hat", data.frame(generate_matrix_lambda_hat(2, 3)))
ref("name_triplet_pairs", data.frame(pair = name_triplet_pairs(7, strict = FALSE)))
tirt_ability <- compute_ability(c(1, 0, 1), seq(-3, 3, 0.25), gamma = c(0.2, -0.3, 0.1), lambda = c(1, 1.5, 0.8),
                                psi = c(0.5, 0.7, 0.6))
ref("compute_ability_icc", tirt_ability$icc)
ref("compute_ability", data.frame(ability_ml = tirt_ability$ability_ml, ability_map = tirt_ability$ability_map))
ref("compute_solve", data.frame(compute_solve(matrix(c(4, 1, 2, 1, 3, 0.5, 2, 0.5, 5), 3), matrix(1:6, 3))))
##########################################################################################
# OUTLIERS AND EFA RESIDUAL STATISTICS
##########################################################################################
set.seed(11)
outlier_vector <- c(rnorm(300), 4.2, -3.9, 6, NA, NA)
ref("outlier_vector", data.frame(v = outlier_vector))
outlier_vector <- utils::read.csv(file.path(out_dir, "outlier_vector.csv"))$v
ref("outlier_summary", rbind(outlier_summary(outlier_vector), outlier_summary(c(1:19, 100))))
ref("remove_outliers", data.frame(default = remove_outliers(outlier_vector),
                                  type6 = remove_outliers(outlier_vector, probs = c(0.1, 0.9), type = 6)))
residual_a <- matrix(c(1, 0.5, 0.3, 0.5, 1, 0.2, 0.3, 0.2, 1), 3)
residual_b <- matrix(c(1, 0.42, 0.36, 0.42, 1, 0.27, 0.36, 0.27, 1.1), 3)
ref("compute_residual_stats_matrices", compute_residual_stats(residual_a, residual_b))
##########################################################################################
# EXPLORE PLOT CAPTIONS (rwf::plot_histogram, plot_qq, plot_boxplot)
##########################################################################################
caption_data <- utils::read.csv(file.path(out_dir, "..", "..", "src", "pwf", "data", "insurance.csv"))
caption_data$bmi[c(3, 9)] <- NA
caption_data <- caption_data[, c("age", "sex", "bmi", "charges")]
caption_histograms <- plot_histogram(caption_data)
caption_qq <- plot_qq(caption_data)
ref("explore_plot_captions", data.frame(
  plot = c(paste0("histogram_", names(caption_histograms)), paste0("qq_", names(caption_qq)), "boxplot"),
  caption = c(vapply(caption_histograms, function(p) p$labels$caption, ""), vapply(caption_qq, function(p) p$labels$caption, ""),
              plot_boxplot(caption_data)$labels$caption)))
##########################################################################################
# GLM_MEANS OPTIONS (mu, conf.level, exact, correct)
##########################################################################################
means_bp <- utils::read.csv(file.path(out_dir, "..", "..", "src", "pwf", "data", "blood_pressure.csv"),
                            stringsAsFactors = FALSE)
ref("report_ttests_mu_conf", report_ttests(df = means_bp, dv = 4:5, iv = 2:3, mu = 2, conf.level = 0.9))
ref("report_wtests_asymptotic_uncorrected", suppressWarnings(
  report_wtests(df = means_bp, dv = 4:5, iv = 2:3, exact = FALSE, correct = FALSE, conf.level = 0.9)))
ref("report_wtests_mu", suppressWarnings(report_wtests(df = means_bp, dv = 4, iv = 2, mu = 3)))
ref("report_wtests_exact", suppressWarnings(report_wtests(df = means_bp[c(1:12, 61:72), ], dv = 4:5, iv = 2,
                                                          exact = TRUE)))
##########################################################################################
# REPORT REGRESSION (polynomial, log outcome, no intercept, missing values)
##########################################################################################
regression_data <- utils::read.csv(file.path(out_dir, "..", "..", "src", "pwf", "data", "insurance.csv"),
                                   stringsAsFactors = FALSE)
regression_na <- regression_data
regression_na$bmi[c(5, 50, 500)] <- NA
regression_na$children[c(7, 70)] <- NA
regression_more <- list(poly = lm(charges ~ age + I(age^2) + sex, data = regression_data),
                        log = lm(log(charges) ~ age + smoker * sex, data = regression_data),
                        noint = lm(charges ~ 0 + age + bmi, data = regression_data),
                        na = lm(charges ~ bmi + children + smoker, data = regression_na))
for (case in names(regression_more)) {
  set.seed(1)
  invisible(capture.output(result <- suppressWarnings(report_regression(regression_more[[case]],
                                                                         plot_diagnostics = FALSE))))
  for (part in c("r", "coefficients", "deviance", "vif")) {
    ref(paste0("report_regression_", case, "_", part), result[[part]])
  }
  ref(paste0("report_regression_", case, "_anova"), data.frame(term = rownames(result$anova), result$anova,
                                                                 check.names = FALSE))
}
##########################################################################################
# FLATTEN LIST (nested lists, R's data.frame() naming)
##########################################################################################
ref("flatten_list_nested", flatten_list(list(a = list(c = 2, d = list(e = 3)), b = list(c = 4, d = list(e = 5, f = 6)))))
##########################################################################################
# LAVAAN CALL TEXT AND MODIFICATION INDEX ROW NUMBERS (rwf::report_cfa)
##########################################################################################
SEM_MODEL <- "E =~ E1 + E2 + 0.8*E3 + E4; N =~ N1 + N2 + N3 + N4; A =~ A1 + A2 + A3; A ~ E + N; E1 ~~ E2"
data <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))
# direct calls: lavaan keeps the names the arguments were given with (do.call would pass the values)
for (fit in list(sem = lavaan::sem(SEM_MODEL, data = data), cfa = lavaan::cfa(SEM_MODEL, data = data))) {
  invisible(capture.output(suppressWarnings(result <- report_cfa(fit))))
  ref(paste0("report_cfa_call_", fit@Options$model.type), result$call)
}
fit <- lavaan::cfa(SEM_MODEL, data = data, std.lv = TRUE)
invisible(capture.output(suppressWarnings(result <- report_cfa(fit))))
ref("report_cfa_call_cfa_std_lv", result$call)
ref("report_cfa_modification_rows", data.frame(row = as.integer(rownames(result$modification_indices)),
                                               result$modification_indices[, c("lhs", "op", "rhs")]))
# std.lv = TRUE with an endogenous latent variable: lavaan fixes its residual variance to 1 too
fit <- lavaan::sem(SEM_MODEL, data = data, std.lv = TRUE)
ref("lavaan_sem_std_lv_parameters", lavaan::parameterEstimates(fit)[, c("lhs", "op", "rhs", "est", "se")])
ref("lavaan_sem_std_lv_fit", data.frame(measure = c("chisq", "df"), value = as.numeric(lavaan::fitMeasures(fit, c("chisq", "df")))))
##########################################################################################
# R GRAPHICS HELPERS AND PLOT DATA (density, pretty, hist, boxplot.stats; rwf plot data)
##########################################################################################
# self-contained, so the section can be generated alone
graphics_data_dir <- normalizePath(file.path(out_dir, "..", "..", "src", "pwf", "data"))
graphics_insurance <- utils::read.csv(file.path(graphics_data_dir, "insurance.csv"), stringsAsFactors = FALSE)
d <- stats::density(graphics_insurance$bmi)
ref("r_density_bmi", data.frame(x = d$x, y = d$y, bw = d$bw))
d <- stats::density(graphics_insurance$age, n = 100, from = 10, to = 70)
ref("r_density_age_from_to", data.frame(x = d$x, y = d$y, bw = d$bw))
pretty_ranges <- list(c(0, 1e-13), c(-15, 0), c(18, 64), c(15.96, 53.13), c(1121.8739, 63770.42801), c(-2.3, 7.9),
                      c(0.001, 0.0011), c(5, 5), c(0, 0), c(-1e6, 3))
pretty_rows <- list()
for (i in seq_along(pretty_ranges)) for (n in c(1, 5, 12, 25)) for (min_n in unique(c(0, n %/% 3, n))) {
  pretty_rows[[length(pretty_rows) + 1]] <- data.frame(case = paste(i, n, min_n), lo = pretty_ranges[[i]][1],
                                                       hi = pretty_ranges[[i]][2], n = n, min_n = min_n,
                                                       value = pretty(pretty_ranges[[i]], n = n, min.n = min_n))
}
ref("r_pretty", do.call(rbind, pretty_rows))
hist_rows <- list()
for (v in c("age", "bmi", "charges", "children")) for (br in list("Sturges", "Scott", "FD", 7)) {
  h <- graphics::hist(graphics_insurance[[v]], breaks = br, plot = FALSE)
  hist_rows[[length(hist_rows) + 1]] <- data.frame(variable = v, breaks = as.character(br), left = utils::head(h$breaks, -1),
                                                   right = h$breaks[-1], count = h$counts)
}
ref("r_hist", do.call(rbind, hist_rows))
box_rows <- list()
for (v in c("bmi", "charges", "children")) {
  b <- grDevices::boxplot.stats(graphics_insurance[[v]])
  box_rows[[v]] <- data.frame(variable = v, statistic = c("whisker_low", "hinge_low", "median", "hinge_high", "whisker_high",
                                                          "conf_low", "conf_high", "outliers"),
                              value = c(b$stats, b$conf, length(b$out)))
}
ref("r_boxplot_stats", do.call(rbind, box_rows))
# rwf::plot_qq: ggplot2's stat_qq puts the sorted values at qnorm(ppoints(n))
p <- plot_qq(graphics_insurance[, "bmi", drop = FALSE])
ref("plot_qq_bmi_points", ggplot2::ggplot_build(p$bmi)$data[[1]][, c("x", "y")])
# rwf::plot_separability: as.factor() levels and ggplot2's density of each class
set.seed(11)
separability <- data.frame(observed = rep(c(-1, 1, 10, 2), each = 30),
                           predicted = round(c(stats::rbeta(30, 2, 5), stats::rbeta(30, 5, 2), stats::rbeta(30, 3, 3),
                                               stats::rbeta(30, 1, 1)), 3))
ref("plot_separability_data", separability)
p <- plot_separability(separability$observed, separability$predicted, title = "T")
b <- ggplot2::ggplot_build(p)$data[[1]]
ref("plot_separability_density", data.frame(observed = levels(p$data$observed)[b$group], x = b$x, density = b$density))
ref("plot_separability_labels", data.frame(title = p$labels$title, caption = p$labels$caption))
# rwf::plot_logistic_model: the title argument, melt()'s predictor order and the binomial smooth of a predictor
logistic_plot <- data.frame(outcome = c(rep(1, 10), rep(0, 10)), z2 = c(rep(1, 11), rep(0, 9)), b1 = c(rep(1, 9), rep(0, 11)),
                            a3 = c(5.2, 4.1, 6.3, 3.9, 5.5, 7.1, 4.8, 6.0, 5.9, 3.5, 8.2, 9.1, 7.7, 10.4, 8.8, 9.9, 7.2,
                                   11.0, 8.5, 6.6))
p <- plot_logistic_model(logistic_plot, title = "T")
b <- suppressWarnings(suppressMessages(ggplot2::ggplot_build(p)))$data[[1]]
ref("plot_logistic_model_labels", data.frame(title = p$labels$title, caption = p$labels$caption,
                                             predictors = paste(levels(p$data$Predictor), collapse = ",")))
ref("plot_logistic_model_smooth_a3", b[b$group == 3, c("x", "y")])
# rwf::plot_icc_thurstonian: items keep their column order (item1, ..., item10, ...)
icc <- compute_icc_thurstonian(eta = seq(-3, 3, by = 1), gamma = rep(0.5, 12), lambda = rep(1, 12), psi = rep(1, 12))$icc
ref("plot_icc_thurstonian_levels", data.frame(level = levels(plot_icc_thurstonian(icc)$data$variable)))
# rwf::plot_loadings: the variables are text, in alphabetical order on the axis; without sort rows and factors sorted
ocean <- utils::read.delim(file.path(graphics_data_dir, "ocean.csv"), stringsAsFactors = FALSE)
set.seed(3)  # psych labels the factors after random starts; in this state E1-E5 load on MR1, as in pwf
model <- psych::fa(ocean[1:500, c(paste0("E", 1:5), paste0("N", 1:5))], nfactors = 2, rotate = "oblimin", fm = "minres")
for (s in c(TRUE, FALSE)) {
  p <- plot_loadings(model, matrix_type = "structure", sort = s, title = "T")
  # rwf names the columns factor_name and loading since 2026-12; the references (and pwf's data) keep Factor, Loading
  bars <- p$plot_barplot$data
  names(bars)[names(bars) == "factor_name"] <- "Factor"
  names(bars)[names(bars) == "loading"] <- "Loading"
  ref(paste0("plot_loadings_barplot_", tolower(s)), data.frame(bars, check.names = FALSE))
  ref(paste0("plot_loadings_axis_", tolower(s)), data.frame(variable = ggplot2::layer_scales(p$plot_barplot)$x$get_limits()))
}
# rwf::plot_mtmm: R's collation for the methods and traits (m1, m2, M3), lower-case names, labels
set.seed(7)
mtmm_base <- matrix(stats::rnorm(60 * 9), 60, 9)
mtmm_method <- function(shift) {
  d <- as.data.frame(round(mtmm_base + matrix(stats::rnorm(60 * 9, sd = shift), 60, 9) + 3, 1))
  names(d) <- paste0("x", 1:9)
  d
}
mtmm_data <- rbind(mtmm_method(0.5), mtmm_method(1), mtmm_method(1.5))
mtmm_data$method <- rep(c("m1", "m2", "M3"), each = 60)
mtmm_data$id <- rep(1:60, 3)
mtmm_data[c(5, 70, 150), "x2"] <- NA
ref("plot_mtmm_data", mtmm_data)
g <- plot_mtmm(mtmm_data, key = list(b = paste0("x", 1:3), A = paste0("x", 4:6), c = paste0("x", 7:9)),
               method = "method", subject = "id", title = "T")
mtmm_plot <- g$data
mtmm_plot[] <- lapply(mtmm_plot, function(v) if (is.factor(v)) as.character(v) else v)
mtmm_plot$label <- ggplot2::ggplot_build(g)$data[[2]]$label
ref("plot_mtmm_plot_data", mtmm_plot)
ref("plot_mtmm_levels", data.frame(trait_x = paste(levels(g$data$trait_x), collapse = ","),
                                   trait_y = paste(levels(g$data$trait_y), collapse = ","),
                                   method_x = paste(levels(g$data$method_x), collapse = ",")))
##########################################################################################
# PATH DIAGRAMS, DIAGNOSTIC PANELS AND IRT CURVES (igraph layouts, grid's curve, lowess; plot data)
##########################################################################################
# self-contained, so the section can be generated alone
plots_data_dir <- normalizePath(file.path(out_dir, "..", "..", "src", "pwf", "data"))
plots_insurance <- utils::read.csv(file.path(plots_data_dir, "insurance.csv"), stringsAsFactors = FALSE)
plots_blood_pressure <- utils::read.csv(file.path(plots_data_dir, "blood_pressure.csv"), stringsAsFactors = FALSE)
# igraph::layout_as_tree (Reingold-Tilford, several roots, unreachable vertices) and layout_in_circle
set.seed(41)
tree_rows <- list()
for (case in 1:60) {
  n <- sample(2:16, 1)
  if (case %% 2 == 0) {  # path-diagram shaped: latent variables point at indicators and at each other
    nl <- sample(1:min(4, n - 1), 1)
    from <- c(sample(nl, n - nl, replace = TRUE), sample(nl, sample(0:2, 1), replace = TRUE))
    to <- c((nl + 1):n, sample(nl, length(from) - (n - nl), replace = TRUE))
    roots <- seq_len(nl)
  } else {
    m <- sample(0:(2 * n), 1)
    from <- sample(n, m, replace = TRUE)
    to <- sample(n, m, replace = TRUE)
    roots <- sort(sample(n, sample(1:max(1, n %/% 3), 1)))
  }
  g <- igraph::add_edges(igraph::make_empty_graph(n, directed = TRUE), as.vector(rbind(from, to)))
  l <- igraph::layout_as_tree(g, root = roots, flip.y = TRUE)
  tree_rows[[case]] <- data.frame(case = case, n = n, edges = paste(paste0(from - 1, ">", to - 1), collapse = ";"),
                                  roots = paste(roots - 1, collapse = ";"), vertex = seq_len(n) - 1, x = l[, 1], y = l[, 2])
}
ref("r_layout_as_tree", do.call(rbind, tree_rows))
ref("r_layout_in_circle", do.call(rbind, lapply(1:12, function(n) {
  l <- igraph::layout_in_circle(igraph::make_empty_graph(n))
  data.frame(n = n, vertex = seq_len(n) - 1, x = l[, 1], y = l[, 2])
})))
# grid's curveGrob (ggplot2::geom_curve): the X-spline's points in inches on the 7 x 7 inch pdf(NULL) device
curve_rows <- list()
set.seed(43)
for (case in 1:12) {
  p <- round(stats::runif(4, 0, 7), 3)
  if (case == 6) p[3] <- p[1]
  if (case == 9) p[4] <- p[2]
  curvature <- c(0.35, -0.35, 0.5, 1, -1.2, 0.1)[(case %% 6) + 1]
  g <- grid::curveGrob(p[1], p[2], p[3], p[4], default.units = "inches", curvature = curvature, angle = 90, ncp = 5,
                       square = FALSE, squareShape = 1, inflect = FALSE, open = TRUE)
  points <- grid::xsplinePoints(grid:::calcCurveGrob(g, FALSE)$children[[1]])
  curve_rows[[case]] <- data.frame(case = case, x1 = p[1], y1 = p[2], x2 = p[3], y2 = p[4], curvature = curvature,
                                   x = as.numeric(points$x), y = as.numeric(points$y))
}
ref("r_curve_points", do.call(rbind, curve_rows))
# stats::lowess (clowess): ties, robustness iterations, delta
set.seed(47)
lowess_rows <- list()
for (case in 1:12) {
  n <- c(1, 2, 3, 7, 12, 30, 60, 120, 200, 45, 80, 25)[case]
  x <- switch((case %% 4) + 1, stats::rnorm(n), sample(1:3, n, TRUE) + 0, round(stats::runif(n, 0, 10), 1), stats::rexp(n))
  y <- if (case %% 3 == 0) ifelse(stats::runif(n) < 0.1, 50, stats::rnorm(n)) else x^2 + stats::rnorm(n, sd = 0.3)
  f <- c(2/3, 0.3, 0.9)[(case %% 3) + 1]
  iter <- c(3, 0, 1)[(case %% 3) + 1]
  l <- stats::lowess(x, y, f = f, iter = iter)
  lowess_rows[[case]] <- data.frame(case = case, f = f, iter = iter, x = x, y = y, lowess_x = l$x, lowess_y = l$y)
}
ref("r_lowess", do.call(rbind, lowess_rows))
# rwf::plot_cfa_gg and plot_cfa: igraph layouts, R's merge() order, formatC labels; "eq" fails without labels
plots_layer_rows <- function(p) {
  b <- ggplot2::ggplot_build(p)
  do.call(rbind, lapply(seq_along(b$data), function(i) {
    d <- b$data[[i]]
    data.frame(layer = i, geom = class(p$layers[[i]]$geom)[1],
               x = if (is.null(d$x)) (d$xmin + d$xmax) / 2 else d$x, y = if (is.null(d$y)) (d$ymin + d$ymax) / 2 else d$y,
               xend = if (is.null(d$xend)) NA else d$xend, yend = if (is.null(d$yend)) NA else d$yend,
               label = if (is.null(d$label)) NA else as.character(d$label))
  }))
}
cfa_data <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))
cfa_fit <- lavaan::sem("E =~ E1 + E2 + 0.8*E3 + E4; N =~ N1 + N2 + N3 + N4; A =~ A1 + A2 + A3; A ~ E + N; E1 ~~ E2",
                       data = cfa_data)
for (layout in c("tree", "circle")) for (what in c("std", "est")) {
  p <- plot_cfa_gg(cfa_fit, what = what, layout = layout)
  ref(paste0("plot_cfa_gg_", layout, "_", what), data.frame(title = p$labels$title, plots_layer_rows(p)))
}
cross_fit <- lavaan::cfa("b =~ E1 + E2 + E3 + N1; a =~ N1 + N2 + N3 + E3; C =~ A1 + A2 + A3", data = cfa_data)
ref("plot_cfa_gg_cross_tree_std", data.frame(title = "", plots_layer_rows(plot_cfa_gg(cross_fit, what = "std", layout = "tree"))))
ref("plot_cfa_keys", data.frame(key = names(suppressMessages(plot_cfa(cfa_fit)))))
# rwf::plot_oneway_diagnostics and the autoplot() of rwf::report_regression and report_logistic (ggfortify)
autoplot_rows <- function(mp, name, drop_panels = integer()) {
  # one row per point of each layer of each panel, and one row of labels (title, caption, x range) per panel
  layers <- list()
  labels <- list()
  for (k in setdiff(seq_along(mp@plots), drop_panels)) {
    p <- mp@plots[[k]]
    b <- suppressWarnings(ggplot2::ggplot_build(p))
    layers[[k]] <- do.call(rbind, lapply(seq_along(b$data), function(i) {
      d <- b$data[[i]]
      column <- function(column_name) if (is.null(d[[column_name]])) NA else d[[column_name]]
      data.frame(panel = k, layer = i, geom = class(p$layers[[i]]$geom)[1], x = column("x"), y = column("y"),
                 ymax = column("ymax"), slope = column("slope"), intercept = column("intercept"),
                 yintercept = column("yintercept"), label = if (is.null(d$label)) NA else as.character(d$label))
    }))
    labels[[k]] <- data.frame(panel = k, title = if (is.null(p$labels$title)) NA else p$labels$title,
                              caption = p$labels$caption, x_min = b$layout$panel_params[[1]]$x.range[1],
                              x_max = b$layout$panel_params[[1]]$x.range[2])
  }
  ref(paste0(name, "_layers"), do.call(rbind, layers))
  ref(paste0(name, "_labels"), do.call(rbind, labels))
}
diagnostics <- plot_oneway_diagnostics(plots_insurance, dv = c(3, 7), iv = c(5, 6, 4))
ref("plot_oneway_diagnostics_keys", data.frame(key = names(diagnostics)))
autoplot_rows(diagnostics[["smoker_charges"]], "plot_oneway_diagnostics_smoker_charges")
# equal group sizes: panel 5 plots the residuals against the factor levels (panel 6's lowess over equal leverages
# depends on the last bits of R's leverages, so it is left out)
autoplot_rows(plot_oneway_diagnostics(plots_blood_pressure, dv = 4, iv = 3)[[1]], "plot_oneway_diagnostics_balanced",
              drop_panels = 6)
infert_data <- utils::read.csv(file.path(out_dir, "infert.csv"))
model <- stats::lm(age ~ parity + induced, data = infert_data)
plot <- ggfortify:::autoplot.lm(model, which = 1:6, ncol = 2) +
  ggplot2::labs(title = "", caption = paste0(deparse(model$terms), "\nobservations=", nrow(model$model))) +
  ggplot2::theme_bw(base_size = 10)
autoplot_rows(plot, "report_regression_diagnostics")
model <- stats::glm(case ~ age + parity + spontaneous, family = binomial, data = infert_data)
plot <- ggfortify:::autoplot.lm(model) +
  ggplot2::labs(title = "T", caption = paste0(deparse(model$terms), "\nobservations=", nrow(model$model))) +
  ggplot2::theme_bw(base_size = 10)
autoplot_rows(plot, "report_logistic_diagnostics")
# rwf::plot_irt_onefactor (mirt): factor levels of the series (their colors) and the curves; responses saved
set.seed(53)
irt_items <- as.data.frame(psych::sim.rasch(nvar = 11, n = 1000, low = -3, high = 3, d = NULL, a = 1, mu = 0, sd = 1)$items)
ref("plot_irt_onefactor_items", irt_items)
p <- plot_irt_onefactor(mirt::mirt(irt_items, 1, verbose = FALSE), title = "T")
ref("plot_irt_onefactor_data", data.frame(type = p$data$type, theta = p$data$theta,
                                          variable = as.character(p$data$variable), value = p$data$value))
ref("plot_irt_onefactor_levels", data.frame(level = levels(p$data$variable), title = p$labels$title))
##########################################################################################
# REPORT XGBOOST WITH EARLY STOPPING (best iteration and score, predictions up to the best iteration)
##########################################################################################
# self-contained, so the section can be generated alone; the model is saved as xgboost JSON as above
early_admission <- utils::read.csv(file.path(out_dir, "..", "..", "src", "pwf", "data", "admission.csv"))
early_train <- early_admission[1:300, ]
early_test <- early_admission[301:400, ]
early_features <- c("gre", "gpa", "rank")
early_dtrain <- xgboost::xgb.DMatrix(as.matrix(early_train[, early_features]), label = early_train$admit)
early_dtest <- xgboost::xgb.DMatrix(as.matrix(early_test[, early_features]), label = early_test$admit)
set.seed(1)
model <- xgboost::xgb.train(params = list(objective = "binary:logistic", nthread = 1, max_depth = 2, eta = 0.3),
                            data = early_dtrain, nrounds = 50, evals = list(train = early_dtrain, test = early_dtest),
                            early_stopping_rounds = 3, verbose = 0)
xgboost::xgb.save(model, file.path(out_dir, "xgb_early_stop.json"))
report <- report_xgboost(model = model, validation_data = early_test, label = "admit", file = NULL)
ref("report_xgboost_early_stop_model_summary", report$result$model_summary)
ref("report_xgboost_early_stop_validation_metrics", report$result$validation_metrics)
ref("report_xgboost_early_stop_evaluation_log", report$result$evaluation_log)
##########################################################################################
# REPORT XGBOOST: MULTI-CLASS WITH VALIDATION DATA, LINEAR BOOSTER
##########################################################################################
# self-contained; the models and test sets are saved so pwf reads identical models
set.seed(1)
iris_data <- datasets::iris
iris_data$y <- as.integer(iris_data$Species) - 1
iris_data$Species <- NULL
iris_rows <- sample(150, 100)
iris_train <- iris_data[iris_rows, ]
iris_test <- iris_data[-iris_rows, ]
utils::write.csv(iris_test, file.path(out_dir, "xgb_iris_multi_test.csv"), row.names = FALSE)
model <- xgboost::xgb.train(
  params = list(objective = "multi:softprob", num_class = 3, max_depth = 2, nthread = 1),
  data = xgboost::xgb.DMatrix(as.matrix(iris_train[, 1:4]), label = iris_train$y), nrounds = 5
)
xgboost::xgb.save(model, file.path(out_dir, "xgb_iris_multi.json"))
report <- report_xgboost(model = model, validation_data = iris_test, label = "y", file = NULL)
ref("report_xgboost_iris_multi_plots", data.frame(plot = names(report$plots)))
ref("report_xgboost_iris_multi_predicted", as.data.frame(report$predicted))
ref("report_xgboost_iris_multi_importance", report$result$importance)
# a multi-class linear model: xgb.importance names each feature once per class, and
# report_xgboost then fails with "factor level [4] is duplicated" (an rwf bug)
model <- xgboost::xgb.train(
  params = list(objective = "multi:softprob", num_class = 3, booster = "gblinear", nthread = 1),
  data = xgboost::xgb.DMatrix(as.matrix(iris_train[, 1:4]), label = iris_train$y), nrounds = 5
)
xgboost::xgb.save(model, file.path(out_dir, "xgb_iris_multi_gblinear.json"))
ref(
  "report_xgboost_iris_multi_gblinear_importance",
  as.data.frame(xgboost::xgb.importance(model = model))
)
iris_binary <- datasets::iris[datasets::iris$Species != "setosa", ]
iris_binary$y <- as.integer(iris_binary$Species == "virginica")
iris_binary$Species <- NULL
utils::write.csv(iris_binary, file.path(out_dir, "xgb_iris_gblinear_test.csv"), row.names = FALSE)
model <- xgboost::xgb.train(
  params = list(objective = "binary:logistic", booster = "gblinear", nthread = 1),
  data = xgboost::xgb.DMatrix(as.matrix(iris_binary[, 1:4]), label = iris_binary$y), nrounds = 10
)
xgboost::xgb.save(model, file.path(out_dir, "xgb_iris_gblinear.json"))
report <- report_xgboost(model = model, validation_data = iris_binary, label = "y", file = NULL)
ref("report_xgboost_iris_gblinear_plots", data.frame(plot = names(report$plots)))
ref("report_xgboost_iris_gblinear_importance", report$result$importance)
ref("report_xgboost_iris_gblinear_validation_metrics", report$result$validation_metrics)
##########################################################################################
# THURSTONIAN IRT INDEX AND SCORING HELPERS (R's 2:1 loops, recycling, row names, optim's controls)
##########################################################################################
# self-contained, so the section can be generated alone
ref("compute_dummy_comparisons", data.frame(items = 0:6, comparisons = compute_dummy_comparisons(0:6)))
tirt_index <- lapply(c(0, 2, 3, 4), generate_unique_comparisons_index)
ref("generate_unique_comparisons_index", data.frame(items = rep(c(0, 2, 3, 4), sapply(tirt_index, nrow)),
                                                    row = unlist(lapply(tirt_index, rownames)),
                                                    do.call(rbind, tirt_index)))
ref("generate_comparisons_matrix", data.frame(generate_comparisons_matrix(4)))
# one block gives three rows: rwf's for (i in 2:blocks) runs over 2:1
ref("increase_index", do.call(rbind, lapply(list(c(1, 3), c(2, 3), c(3, 2), c(0, 2), c(2.5, 2)), function(a) {
  m <- increase_index(a[1], a[2])
  data.frame(blocks = a[1], items = a[2], row = as.vector(row(m)), col = as.vector(col(m)), value = as.vector(m))
})))
tirt_dimension_cases <- list(list(1:18, 3, c(1, 2)), list(1:12, 3, c(2, 3)), list(1:8, 3, c(1, 3)), list(1:2, 3, c(1, 2)),
                             list(1:9, 3, c(1, 4)), list(c(0.5, 2, 3.5, 4, 5, 6), 2, 2))
ref("response_dimension", do.call(rbind, lapply(seq_along(tirt_dimension_cases), function(i) {
  a <- tirt_dimension_cases[[i]]
  data.frame(case = i, value = response_dimension(a[[1]], a[[2]], a[[3]]))
})))
ref("cfa_icc_index", do.call(rbind, lapply(list(c(18, 3), c(12, 4), c(6, 2), c(6, 1), c(7, 3)), function(a) {
  x <- cfa_icc_index(a[1], a[2])
  m <- x$index_matrix
  data.frame(nitems = a[1], nfactors = a[2], row = as.vector(row(m)), col = as.vector(col(m)), matrix = as.vector(m),
             vector = x$index_vector)
})))
ref("icc_cfa", data.frame(case = rep(1:3, c(5, 3, 4)), value = c(
  icc_cfa(seq(-2, 2, 1), 1, 1, 1),
  icc_cfa(c(-1, 0, 1), c(0.5, -0.2, 0.1), c(1, 2, -1), c(1, 2, 0.5)),
  icc_cfa(c(-1, 0, 1, 2), c(0.5, -0.2), 1, 1))))  # gamma recycled, as R's arithmetic
ref("compute_map", data.frame(eta = seq(-2, 2, 0.5), standard = compute_map(seq(-2, 2, 0.5)),
                              shifted = compute_map(seq(-2, 2, 0.5), 0.5, 2)))
# rwf's examples of compute_ability and compute_scores, which pass eta, gamma, lambda and psi by position
tirt_gamma <- c(0.556, -1.253, -1.729, 0.618, 0.937, 0.295, -0.672, -1.127, -0.446, 0.632, 1.147, 0.498)
tirt_item_psi <- c(2.172, 1.883, 2.055, 1.869, 2.231, 2.100, 1.762, 1.803, 1.565, 1.892, 1.794, 1.686)
tirt_item_lambda <- c(1.082, 1.082, -1.297, -1.297, 0.802, 0.802, 1.083, 1.083)
tirt_gamma <- tirt_gamma[response_dimension(c(1:12), 3, c(1, 2))]
tirt_item_psi <- tirt_item_psi[response_dimension(c(1:12), 3, c(1, 2))]
tirt_eta <- seq(-6, 6, by = 0.1)
tirt_responses <- data.frame(rbind(c(0, 0, 0, 0, 0, 0, 0, 0), c(1, 1, 1, 1, 1, 1, 1, 1), c(1, 0, 1, 0, 1, 0, 1, 0),
                                   c(0, 1, 0, 1, 0, 1, 0, 1), c(1, 1, 0, 0, 1, 1, 0, 0)))
ref("compute_scores", data.frame(ability = compute_scores(tirt_responses, tirt_eta, tirt_gamma, tirt_item_lambda,
                                                          tirt_item_psi, map = compute_map(tirt_eta), plot = FALSE)))
# with plot = TRUE rwf prints the curves and returns the likelihood and posterior scaled up by tens
tirt_plotted <- compute_ability(c(1, 1, 0, 0, 1, 1, 0, 0), tirt_eta, tirt_gamma, tirt_item_lambda, tirt_item_psi,
                                plot = TRUE)
ref("compute_ability_plot", tirt_plotted$icc)
ref("compute_ability_plot_title", data.frame(title = ggplot2::last_plot()$labels$title))
# score_tirt_pattern with optim's controls, a starting point and missing responses (ULSMV parameters above)
tirt_lambda <- utils::read.csv(file.path(out_dir, "tirt_ulsmv_lambda.csv"), check.names = FALSE)
tirt_lambda <- as.matrix(data.frame(tirt_lambda[, -1], row.names = tirt_lambda$indicator, check.names = FALSE))
tirt_vectors <- utils::read.csv(file.path(out_dir, "tirt_ulsmv_vectors.csv"))
tirt_psi <- as.matrix(utils::read.csv(file.path(out_dir, "tirt_ulsmv_psi.csv"), check.names = FALSE))
tirt_pattern <- as.numeric(utils::read.csv(file.path(out_dir, "tirt_triplets.csv"))[1, rownames(tirt_lambda)])
tirt_score_cases <- list(
  default = list(pattern = tirt_pattern),
  maxit = list(pattern = tirt_pattern, control = list(maxit = 3)),
  init = list(pattern = tirt_pattern, init = c(0.5, -0.5, 0.2)),
  reltol = list(pattern = tirt_pattern, control = list(reltol = 1e-4)),
  parscale = list(pattern = tirt_pattern, control = list(parscale = c(2, 1, 0.5), maxit = 5)),
  fnscale = list(pattern = tirt_pattern, control = list(fnscale = 10, maxit = 5)),
  missing = list(pattern = replace(tirt_pattern, c(2, 5, 9), NA)),
  all_missing = list(pattern = rep(NA_real_, length(tirt_pattern))))
ref("score_tirt_pattern", do.call(rbind, lapply(names(tirt_score_cases), function(case) {
  estimate <- do.call(score_tirt_pattern, c(tirt_score_cases[[case]], list(
    lambda = tirt_lambda, theta_diag = tirt_vectors$theta_diag, tau = tirt_vectors$tau, Psi = tirt_psi,
    nu = tirt_vectors$nu)))
  data.frame(case = case, trait = names(estimate), value = as.numeric(estimate))
})))
# R's errors and warnings that pwf repeats
tirt_condition <- function(expr) tryCatch(expr, error = conditionMessage, warning = conditionMessage)
ref("tirt_helper_conditions", data.frame(
  call = c("generate_comparisons_matrix(1)", "rank_to_binary(one item)", "increase_index(2, 0)",
           "score_tirt_pattern(control = list(foo = 1))"),
  message = c(tirt_condition(generate_comparisons_matrix(1)),
              tirt_condition(rank_to_binary(data.frame(a = 1:3)[, 1, drop = FALSE], 1)),
              tirt_condition(increase_index(2, 0)),
              tirt_condition(score_tirt_pattern(tirt_pattern, tirt_lambda, tirt_vectors$theta_diag, tirt_vectors$tau,
                                                tirt_psi, control = list(foo = 1))))))
##########################################################################################
# STRING HELPER EDGE CASES (strsplit's trailing separator, data.frame()'s names, strwrap, call_to_string)
##########################################################################################
# self-contained, so the section can be generated alone
string_warning <- function(expr) {
  message <- NA_character_
  value <- withCallingHandlers(expr, warning = function(w) {
    message <<- conditionMessage(w)
    invokeRestart("muffleWarning")
  })
  list(value = value, warning = message)
}
ref("str_split_trailing", str_split(c("a/b/", "c/d/")))  # strsplit() drops a trailing empty piece
string_ragged <- string_warning(str_split(c("a/b", "c/d/e")))  # matrix() refills the rows, with a warning
ref("str_split_ragged", string_ragged$value)
ref("str_split_one_piece", str_split(c("a", "b"), include_original = TRUE))  # data.frame() names the matrix
string_df <- data.frame(X1 = c(10, 20), b = c("u", "v"), row.names = c("1/aa", "2/bb"))
ref("str_split_df_row", data.frame(row = row.names(str_split_df(string_df)), str_split_df(string_df)))
string_ids <- data.frame(id = c("x-1-p", "y-2-q"), v = 1:2)
ref("str_split_df_column", str_split_df(string_ids, split = "-", type = "column", index = 1, include_original = TRUE))
ref("str_split_df_automatic", str_split_df(data.frame(v = 1:3)))
ref("str_trim_df", str_trim_df(data.frame(s = c("  a   b  ", " c", "x.  y", "p\tq", "end?  Yes"),
                                          t = c("u", " v ", "w  ", "z", ""))))
string_insurance <- load_data("insurance")
string_infert <- load_data("infert")
ref("call_to_string", data.frame(case = c("lm", "glm_long", "poisson", "Call", "none"), call = c(
  call_to_string(lm(charges ~ age + bmi, data = string_insurance)),
  call_to_string(glm(case ~ education + age + parity + induced + spontaneous + age:parity + age:induced,
                     family = binomial, data = string_infert)),
  call_to_string(glm(spontaneous ~ age + parity, family = poisson, data = string_infert)),
  call_to_string(list(Call = quote(f(x = 1, y = "a b")))),
  call_to_string(list(a = 1)))))
ref("output_separator", data.frame(line = c(
  utils::capture.output(output_separator("TITLE", output = "OUT", instruction = "Read me", length = 25)),
  utils::capture.output(output_separator("TITLE2", length = 22.5)))))
string_cell <- hide_result(tryCatch(str_split_df(string_ids, type = "cell", index = 1), error = conditionMessage))
ref("string_conditions", data.frame(call = c("str_split(ragged)", "str_split_df(type = cell)"),
                                    message = c(string_ragged$warning, string_cell)))
##########################################################################################
# EXCEL HELPERS (rwf's workbooks themselves: excel_helpers.xlsx and report_dataframe.xlsx)
##########################################################################################
# self-contained, so the section can be generated alone; tests read the cells, styles, comments and
# conditional formats of these files and of pwf's
excel_df <- data.frame(id = 1:6, score = c(1.25, 2.5, NA, 4.75, 5, 6.125), count = c(3, NA, 5, 6, 7, 8),
                       group = c("a", "b", "", "a", "b", "c"), p = c(0.01, 0.2, 0.049, 0.5, NA, 0.03),
                       z = c(-2.5, 0.3, 1.97, -Inf, 2.4, NA), stringsAsFactors = FALSE)
excel_insurance <- load_data("insurance")
excel_r <- stats::cor(excel_insurance[, c("age", "bmi", "children", "charges")])
excel_observed <- c(1, 1, 2, 2, 3, 3, 1, 2, 3, 1, 2, 3)
excel_predicted <- c(1, 2, 2, 2, 3, 1, 1, 2, 3, 3, 2, 3)
excel_wb <- openxlsx::createWorkbook()
excel_critical_value(excel_df, excel_wb, sheet = "critical", title = "Critical values",
                     comment = list(score = "Score note", group = "Group note", nothere = "ignored"),
                     critical = list(p = "<0.05", z = c("<-1.96", ">1.96"), group = "=\"a\""))
excel_matrix(excel_r, excel_wb, sheet = "matrix", title = "Correlations", comment = list(age = "Age note"),
             conditional_formatting = TRUE, diagonal = TRUE)
excel_matrix(excel_insurance[1:3, c("age", "bmi", "charges", "children")], excel_wb, sheet = "rectangle",
             numFmt = "#0.000", diagonal = TRUE)
excel_confusion_matrix(confusion_matrix_percent(excel_observed, excel_predicted), excel_wb)
openxlsx::saveWorkbook(excel_wb, file.path(out_dir, "excel_helpers.xlsx"), overwrite = TRUE)
report_dataframe(excel_df[1:3, 1:4], file = file.path(out_dir, "report_dataframe"), type = "matrix",
                 sheet = "data", conditional_formatting = TRUE)
ref("report_dataframe_no_file", report_dataframe(excel_df, file = NULL))
ref("data_frame_index", data.frame(data_frame_index(3, 2)))
##########################################################################################
# ENVIRONMENT HELPERS (combine_files: list.files() order, readLines() lines; print() under environment_options)
##########################################################################################
# self-contained, so the section can be generated alone; the test writes the same files
environment_dir <- file.path(tempfile("combine_files"))
dir.create(file.path(environment_dir, "in", "sub"), recursive = TRUE)
dir.create(file.path(environment_dir, "in", "dir.R"))  # a directory matching the pattern
environment_files <- list("a.R" = "a <- 1\nx <- 2", "Z.R" = "Z <- 1\n", "sub/c.r" = "c <- 3\r\nd <- 4\r\n",
                          "note.txt" = "not r\n", "ff.R" = "f\fg\n", "m.R" = "old\r\nmac\rline\n", "empty.R" = "")
for (name in names(environment_files)) {
  writeBin(charToRaw(environment_files[[name]]), file.path(environment_dir, "in", name))
}
environment_wd <- setwd(environment_dir)
environment_combined <- list(recursive = combine_files(input_dir = "in", output_file = "out_rec.R"),
                             flat = combine_files(input_dir = "in", output_file = "in/out_flat.R", recursive = FALSE))
ref("combine_files_list", data.frame(recursive = rep(names(environment_combined), lengths(environment_combined)),
                                     file = unlist(environment_combined, use.names = FALSE)))
ref("combine_files_lines", rbind(data.frame(recursive = "recursive", line = readLines("out_rec.R")),
                                 data.frame(recursive = "flat", line = readLines("in/out_flat.R"))))
setwd(environment_wd)
environment_numbers <- c(16884.924, 0.000012345, 1.5, 1 / 3, 123456789.123, -2.5e-7, 100, 0.1 + 0.2, 9.99995, 0)
environment_old <- options(digits = 4, scipen = 999)  # what environment_options() sets for printing numbers
ref("environment_options_print", data.frame(x = environment_numbers, printed = vapply(environment_numbers, function(x)
  sub("^\\[1\\] ", "", utils::capture.output(print(x))), character(1))))
options(environment_old)
##########################################################################################
# K FOLD, K SAMPLE AND PLOT CONFUSION (fold sizes and printed lines; tiles, colors and caption)
##########################################################################################
# self-contained, so the section can be generated alone. The folds are random, their sizes are not: the
# printed lines of k_fold and of k_sample's halving into train, test and validation are compared
ref("cut_labels", do.call(rbind, lapply(list(c(10, 3), c(8, 3), c(1338, 10), c(7, 7), c(5, 2)), function(a)
  data.frame(n = a[1], k = a[2], label = cut(seq_len(a[1]), breaks = a[2], labels = FALSE)))))
fold_insurance <- load_data("insurance")
set.seed(1)
ref("k_fold_printed", data.frame(line = utils::capture.output(
  fold_result <- k_fold(fold_insurance, charges ~ age + bmi + smoker, k = 7))))
ref("k_fold_parts", data.frame(variables = paste(fold_result$variables, collapse = ","),
                               predictors = paste(fold_result$predictors, collapse = ","),
                               outcome = fold_result$outcome, n_index = length(fold_result$index)))
ref("k_sample_printed", do.call(rbind, lapply(1:12, function(n) {
  frame <- data.frame(y = seq_len(n), x = seq_len(n) * 2)
  line <- tryCatch(utils::capture.output(invisible(k_sample(frame, y ~ x, k = 1))),
                   error = function(e) paste("ERROR:", conditionMessage(e)))
  data.frame(n = n, line = line)
})))
tiles_cases <- list(numbers = list(observed = c(1, 2, 3, 1, 2, 3, 10, 2), predicted = c(1, 2, 3, 1, 1, 3, 10, 2)),
                    text = list(observed = c(rep("male", 10), rep("female", 10), "male", "male"),
                                predicted = c(rep("male", 10), rep("female", 10), "female", "female")),
                    unequal = list(observed = c("a", "b", "c", "a", "B"), predicted = c("a", "b", "b", "a", "a")))
ref("plot_confusion_tiles", do.call(rbind, lapply(names(tiles_cases), function(case) {
  p <- do.call(plot_confusion, c(tiles_cases[[case]], title = "T"))
  built <- ggplot2::ggplot_build(p)
  tiles <- merge(built$data[[1]][, c("x", "y", "fill")], built$data[[2]][, c("x", "y", "label", "size")])
  data.frame(case = case, tiles[order(tiles$x, tiles$y), ],
             observed = paste(levels(p$data$observed), collapse = ","),
             predicted = paste(levels(p$data$predicted), collapse = ","),
             title = p$labels$title, caption = p$labels$caption)
})))
##########################################################################################
# PLOT HELPERS (plot_scree, plot_scatterplot's captions, plot_normality_diagnostics' panels, excel_generic_format)
##########################################################################################
# self-contained, so the section can be generated alone
plots_insurance <- load_data("insurance")
plots_insurance$bmi[c(2, 5)] <- NA
plots_insurance$charges[7] <- NA
# plot_scree: the eigenvalues of the pairwise correlations, the criteria note and the labels
plots_scree <- plot_scree(plots_insurance[, c("age", "bmi", "children", "charges")], base_size = 12, title = "T")
plots_scree_built <- ggplot2::ggplot_build(plots_scree)
ref("plot_scree_line", plots_scree_built$data[[3]][, c("x", "y")])
ref("plot_scree_labels", data.frame(title = plots_scree$labels$title, x = plots_scree$labels$x,
                                    y = plots_scree$labels$y, note = plots_scree_built$data[[5]]$label,
                                    note_x = plots_scree_built$data[[5]]$x, note_y = plots_scree_built$data[[5]]$y))
# plot_scatterplot: rwf draws ggExtra::ggMarginal's grob, so its caption is read from the grob's texts
plots_texts <- function(grob) {
  out <- character(0)
  if (inherits(grob, "text") && !is.null(grob$label)) out <- c(out, paste(grob$label, collapse = " | "))
  for (child in c(if (!is.null(grob$children)) as.list(grob$children), if (!is.null(grob$grobs)) grob$grobs)) {
    out <- c(out, plots_texts(child))
  }
  out
}
plots_scatter <- list(
  default = plot_scatterplot(plots_insurance[, c("age", "bmi", "children")], title = "T"),
  poly = plot_scatterplot(plots_insurance[, c("age", "bmi")], formula = y ~ poly(x, 2), str_aes = FALSE),
  too_few = plot_scatterplot(data.frame(a = c(1, NA, 3), b = c(NA, 2, NA))))
ref("plot_scatterplot_captions", do.call(rbind, lapply(names(plots_scatter), function(case) {
  do.call(rbind, lapply(names(plots_scatter[[case]]), function(name) {
    p <- plots_scatter[[case]][[name]]
    texts <- if (is.null(p)) character(0) else plots_texts(p$layers[[1]]$geom_params$grob)
    data.frame(case = case, name = name, drawn = !is.null(p),
               caption = if (is.null(p)) NA_character_ else texts[grepl("^Pairwise n", texts)])
  }))
})))
# plot_normality_diagnostics' four panels are R's hist(), density(), boxplot() and qqnorm() with qqline()
plots_vector <- stats::na.omit(plots_insurance$bmi)
for (plots_breaks in list("Sturges", 5)) {
  plots_hist <- graphics::hist(plots_vector, breaks = plots_breaks, plot = FALSE)
  ref(paste0("plot_normality_hist_", plots_breaks), data.frame(left = utils::head(plots_hist$breaks, -1),
                                                               right = plots_hist$breaks[-1],
                                                               count = plots_hist$counts))
}
plots_density <- stats::density(plots_vector)
ref("plot_normality_density", data.frame(x = plots_density$x, y = plots_density$y, bw = plots_density$bw))
plots_box <- grDevices::boxplot.stats(plots_vector)
ref("plot_normality_box", data.frame(part = c(rep("stats", 5), rep("out", length(plots_box$out))),
                                     value = c(plots_box$stats, plots_box$out)))
plots_qq <- stats::qqnorm(plots_vector, plot.it = FALSE)
plots_quartiles <- stats::quantile(plots_vector, c(0.25, 0.75), names = FALSE)
plots_slope <- diff(plots_quartiles) / diff(stats::qnorm(c(0.25, 0.75)))
ref("plot_normality_qq", data.frame(x = plots_qq$x, y = plots_qq$y, slope = plots_slope,
                                    intercept = plots_quartiles[1] - plots_slope * stats::qnorm(0.25)))
ref("plot_normality_caption", data.frame(caption = paste0(  # rwf's title(sub = ...)
  "\nVariable=", str_aes("bmi"), "\nObservations=", length(plots_vector), "\nMean=", round(mean(plots_vector), 2),
  "\nSD=", round(stats::sd(plots_vector), 2), "\nMedian=", round(stats::median(plots_vector), 2))))
# excel_generic_format on a sheet written with the row names, as its example
plots_wb <- openxlsx::createWorkbook()
openxlsx::addWorksheet(plots_wb, "sheet")
openxlsx::writeData(plots_wb, sheet = "sheet", x = plots_insurance[1:6, ], colNames = TRUE, rowNames = TRUE)
excel_generic_format(plots_insurance[1:6, ], plots_wb, sheet = "sheet", title = "Generic",
                     comment = list(age = "Age note", region = "Region note"), numFmt = "#0.0")
openxlsx::saveWorkbook(plots_wb, file.path(out_dir, "excel_generic.xlsx"), overwrite = TRUE)
##########################################################################################
# REPORT IRT (rwf::report_irt on a mirt model of the plot_irt_onefactor items; pwf needs R through rpy2)
##########################################################################################
# self-contained, so the section can be generated alone
irt_report_items <- utils::read.csv(file.path(out_dir, "plot_irt_onefactor_items.csv"))
irt_report <- report_irt(mirt::mirt(irt_report_items, 1, verbose = FALSE))
for (part in c("model_coefficients", "model_coefficients_oblimin", "model_options", "q3_matrix", "exp_residuals",
               "item_fit", "g2_fit", "m2_fit")) {
  ref(paste0("report_irt_", part), data.frame(row = row.names(irt_report[[part]]), irt_report[[part]],
                                              check.names = FALSE))
}
ref("report_irt_model_call", data.frame(call = irt_report$model_call))
# four graded items have too few degrees of freedom for M2: rwf's m2_fit is try()'s error text
set.seed(1)
irt_m2_items <- as.data.frame(matrix(sample(0:3, 2000, replace = TRUE), nrow = 500))
ref("report_irt_m2_error_items", irt_m2_items)
irt_m2_report <- report_irt(mirt::mirt(irt_m2_items, 1, verbose = FALSE))
ref("report_irt_m2_error", data.frame(m2_fit = as.character(irt_m2_report$m2_fit)))
##########################################################################################
# GRADIENT FILLS (ggplot2's scale_fill_gradient2: colors interpolated in Lab, censored before rescaling)
##########################################################################################
# self-contained, so the section can be generated alone
gradient_cases <- list(
  limits = list(values = seq(-1, 1, 0.1), args = list(midpoint = 0, limit = c(-1, 1))),
  asymmetric = list(values = c(-0.8, -0.5, -0.2, 0, 0.3, 0.6, 1, NA), args = list(midpoint = 0, limit = c(-0.5, 1))),
  colours = list(values = c(-0.37, -0.1, 0, 0.25, 0.5, 0.81), args = list(low = "#5E912C", mid = "white",
                                                                        high = "#5F2C91", midpoint = 0)),
  names = list(values = c(0, 1, 2, 3, 4), args = list(low = "green", mid = "gray", high = "purple", midpoint = 1)))
ref("scale_fill_gradient2_fills", do.call(rbind, lapply(names(gradient_cases), function(case) {
  data <- data.frame(x = seq_along(gradient_cases[[case]]$values), value = gradient_cases[[case]]$values)
  p <- ggplot2::ggplot(data, ggplot2::aes(x, 1, fill = value)) + ggplot2::geom_tile() +
    do.call(ggplot2::scale_fill_gradient2, gradient_cases[[case]]$args)
  data.frame(case = case, value = data$value, fill = ggplot2::ggplot_build(p)$data[[1]]$fill)
})))
# rwf's plots with scale_fill_gradient2: plot_corrplot, and plot_loadings' correlation tiles and loading bars
gradient_insurance <- load_data("insurance")
gradient_corrplot <- ggplot2::ggplot_build(plot_corrplot(stats::cor(gradient_insurance[, c("age", "bmi", "children",
                                                                                           "charges")]), title = "T"))
ref("plot_corrplot_fills", gradient_corrplot$data[[1]][, c("x", "y", "fill")])
gradient_ocean <- utils::read.delim(file.path(data_dir, "ocean.csv"), stringsAsFactors = FALSE)
set.seed(3)  # psych labels the factors after random starts; in this state E1-E5 load on MR1, as in pwf
gradient_model <- psych::fa(gradient_ocean[1:500, c(paste0("E", 1:5), paste0("N", 1:5))], nfactors = 2,
                            rotate = "oblimin", fm = "minres")
gradient_loadings <- plot_loadings(gradient_model, matrix_type = "structure", title = "T")
# the correlation tiles are drawn inside ggpubr::ggarrange's first grob: its rects' fills and its texts' labels
gradient_grobs <- function(grob, kind) {
  out <- list()
  if (inherits(grob, kind) && length(if (kind == "rect") grob$gp$fill else grob$label) > 1) {
    out <- list(if (kind == "rect") grob$gp$fill else grob$label)
  }
  for (child in c(if (!is.null(grob$children)) as.list(grob$children), if (!is.null(grob$grobs)) grob$grobs)) {
    out <- c(out, gradient_grobs(child, kind))
  }
  out
}
gradient_tiles <- gradient_loadings$correlation_loadings$layers[[1]]$geom_params$grob
gradient_fills <- gradient_grobs(gradient_tiles, "rect")[[1]]
gradient_labels <- Filter(function(x) length(x) == length(gradient_fills), gradient_grobs(gradient_tiles, "text"))[[1]]
ref("plot_loadings_correlation_fills", data.frame(label = gradient_labels, fill = gradient_fills))
gradient_bars <- ggplot2::ggplot_build(gradient_loadings$plot_barplot)
ref("plot_loadings_barplot_fills", data.frame(variable = gradient_loadings$plot_barplot$data$variable,
                                              Factor = gradient_loadings$plot_barplot$data$factor_name,
                                              Loading = gradient_loadings$plot_barplot$data$loading,
                                              fill = gradient_bars$data[[1]]$fill))
##########################################################################################
# LAVAAN LABELS AND CONSTRAINTS (shared labels, == constraints, := definitions; ML and FIML)
##########################################################################################
# self-contained, so the section can be generated alone; the data are the LAVAAN ENGINE section's
labels_data <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))
labels_fiml_data <- utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv"))
labels_cases <- list(
  equal = list(model = "E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + b*N2 + b*N3 + N4 + N5"),
  constraint = list(model = "E =~ E1 + l2*E2 + l3*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; l2 == l3 + 0.2"),
  variances = list(model = "E =~ E1 + E2 + E3; E1 ~~ v*E1; E2 ~~ v*E2; E3 ~~ v*E3"),
  combined = list(model = paste("E =~ E1 + a*E2 + a*E3 + l4*E4; N =~ N1 + N2 + l3*N3 + N4; A =~ A1 + A2 + A3;",
                                "def1 := l4*2; N ~ r*E; l4 == -l3 - 0.4; A ~ s*N; ind := r*s; N2 ~~ v*N2;",
                                "N4 ~~ v*N4")),
  stdlv = list(model = "E =~ a*E1 + a*E2 + a*E3 + E4 + E5", std.lv = TRUE),
  fixed_label = list(model = "E =~ a*E1 + a*E3 + E2 + E4 + E5"),  # E3 is fixed at E1's 1 by the label
  fiml = list(model = "E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", missing = "ml"))
for (case in names(labels_cases)) {
  k <- labels_cases[[case]]
  fit <- if (identical(k$missing, "ml")) {
    lavaan::sem(k$model, data = labels_fiml_data, missing = "ML", meanstructure = TRUE)
  } else {
    lavaan::sem(k$model, data = labels_data, std.lv = isTRUE(k$std.lv))
  }
  pe <- lavaan::parameterEstimates(fit, standardized = TRUE, rsquare = TRUE)
  ref(paste0("labels_", case, "_parameters"), data.frame(row = row.names(pe), pe, check.names = FALSE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("labels_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  mi <- suppressWarnings(lavaan::modificationIndices(fit, standardized = TRUE, cov.std = TRUE,
                                                     information = "expected", power = TRUE, delta = 0.1,
                                                     alpha = 0.05, high.power = 0.75, sort. = TRUE,
                                                     minimum.value = 0, free.remove = FALSE, na.remove = TRUE,
                                                     op = NULL))
  ref(paste0("labels_", case, "_modindices"), data.frame(row = row.names(mi), mi, check.names = FALSE))
}
# rwf's report_cfa asks for the user's == rows too (remove.eq = FALSE, remove.system.eq = TRUE)
labels_fit <- lavaan::sem(labels_cases$combined$model, data = labels_data)
labels_report <- lavaan::parameterEstimates(labels_fit, se = TRUE, zstat = TRUE, pvalue = TRUE, ci = TRUE,
                                            level = 0.95, boot.ci.type = "perc", standardized = TRUE, fmi = FALSE,
                                            remove.system.eq = TRUE, remove.eq = FALSE, remove.ineq = FALSE,
                                            remove.def = FALSE, rsquare = TRUE, add.attributes = TRUE)
ref("labels_combined_report_parameters", data.frame(row = row.names(labels_report), labels_report,
                                                    check.names = FALSE))
# rwf's "eq" diagrams, which need labels: a labeled covariance arc and a constraint; plot_cfa's keys
labels_layer_rows <- function(p) {  # as plots_layer_rows() above
  b <- ggplot2::ggplot_build(p)
  do.call(rbind, lapply(seq_along(b$data), function(i) {
    d <- b$data[[i]]
    data.frame(layer = i, geom = class(p$layers[[i]]$geom)[1],
               x = if (is.null(d$x)) (d$xmin + d$xmax) / 2 else d$x,
               y = if (is.null(d$y)) (d$ymin + d$ymax) / 2 else d$y,
               xend = if (is.null(d$xend)) NA else d$xend, yend = if (is.null(d$yend)) NA else d$yend,
               label = if (is.null(d$label)) NA else as.character(d$label))
  }))
}
labels_diagram_fit <- lavaan::sem("E =~ E1 + a*E3 + a*E5 + E2; N =~ N1 + b*N3 + l5*N5 + N2; E ~~ c*N; l5 == b - 0.2",
                                  data = labels_data)
for (layout in c("tree", "circle")) {
  p <- plot_cfa_gg(labels_diagram_fit, what = "eq", layout = layout)
  ref(paste0("labels_plot_cfa_gg_", layout, "_eq"), data.frame(title = p$labels$title, labels_layer_rows(p)))
}
ref("labels_plot_cfa_keys", data.frame(key = names(suppressMessages(plot_cfa(labels_diagram_fit)))))
##########################################################################################
# EFA METHODS AND ROTATIONS (psych::fa's fm, rotate and oblique.scores; rwf::report_efa with them)
##########################################################################################
# self-contained; the data are the LAVAAN ENGINE section's. psych::fa rotates from the identity and 19 random
# orthogonal starts (n.rotations = 20, R's random numbers) and keeps the start with most loadings below .15;
# pwf rotates from the identity, so GPArotation's rotations are made with n.rotations = 1. varimax, promax and
# equamax have no random starts in psych and use its defaults.
methods_data <- list(
  complete = utils::read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5), paste0("N", 1:5))],
  missing = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")))
fa_long <- function(model, key) {
  block <- function(part, x) {
    if (is.null(x)) return(NULL)
    x <- as.matrix(unclass(x))
    data.frame(model = key, part = part, row = rep(seq_len(nrow(x)), ncol(x)),
               column = rep(seq_len(ncol(x)), each = nrow(x)), value = as.vector(x))
  }
  stats <- c(rms = model$rms, crms = model$crms, RMSEA = unname(model$RMSEA[1]), RMSEA.lower = unname(model$RMSEA[2]),
             RMSEA.upper = unname(model$RMSEA[3]), TLI = model$TLI, CFI = model$CFI, STATISTIC = model$STATISTIC,
             dof = model$dof, objective = model$objective, BIC = model$BIC, SABIC = model$SABIC, EBIC = model$EBIC,
             ESABIC = model$ESABIC, fit = model$fit, fit.off = model$fit.off, null.chisq = model$null.chisq)
  rbind(block("loadings", model$loadings), block("Phi", model$Phi), block("weights", model$weights),
        block("Vaccounted", model$Vaccounted), block("communality", model$communality),
        block("communalities", model$communalities), block("uniquenesses", model$uniquenesses),
        block("complexity", model$complexity), block("values", model$values), block("e.values", model$e.values),
        data.frame(model = key, part = "stats", row = seq_along(stats), column = 1, value = unname(stats)))
}
fa_methods <- list()
fa_columns <- list()
fa_errors <- list()
fit_case <- function(key, ...) {
  model <- tryCatch(suppressMessages(suppressWarnings(psych::fa(...))), error = function(e) e)
  if (inherits(model, "error")) {
    fa_errors[[key]] <<- data.frame(model = key, error = conditionMessage(model))
    return(NULL)
  }
  fa_methods[[key]] <<- fa_long(model, key)
  fa_columns[[key]] <<- data.frame(model = key, columns = paste(colnames(model$loadings), collapse = ","))
  model
}
# every extraction method, oblimin from the identity, rwf's oblique.scores = TRUE
for (data_case in names(methods_data)) {
  for (fm in c("minres", "uls", "ols", "wls", "gls", "ml", "minchi", "old.min", "pa", "alpha")) {
    for (nfactors in 1:3) {
      fit_case(paste(data_case, fm, nfactors, "oblimin", sep = "|"), methods_data[[data_case]], nfactors = nfactors,
               fm = fm, rotate = "oblimin", n.rotations = 1, oblique.scores = TRUE)
    }
  }
}
# every rotation of the complete data, minres (psych's default extraction), psych's default scores
for (rotate in c("none", "varimax", "Varimax", "quartimax", "bentlerT", "geominT", "equamax", "promax", "Promax",
                 "oblimin", "quartimin", "simplimax", "geominQ", "bentlerQ")) {
  for (nfactors in 2:3) {
    n_rotations <- if (rotate %in% c("varimax", "promax", "equamax")) 20 else 1
    fit_case(paste("rotation", "minres", nfactors, rotate, sep = "|"), methods_data$complete, nfactors = nfactors,
             fm = "minres", rotate = rotate, n.rotations = n_rotations)
  }
}
fit_case("rotation|minres|2|foo", methods_data$complete, nfactors = 2, rotate = "foo")
fit_case("complete|foo|2|oblimin", methods_data$complete, nfactors = 2, fm = "foo", rotate = "oblimin",
         n.rotations = 1, oblique.scores = TRUE)
ref("psych_fa_methods", do.call(rbind, unname(fa_methods)))
ref("psych_fa_methods_columns", do.call(rbind, unname(fa_columns)))
ref("psych_fa_methods_errors", do.call(rbind, unname(fa_errors)))
# rwf::report_efa on models of other methods (rwf's examples use oblique.scores = TRUE); scores of two models
for (fm in c("pa", "ols", "wls")) {
  model <- suppressMessages(psych::fa(methods_data$complete, nfactors = 2, fm = fm, rotate = "oblimin",
                                      n.rotations = 1, oblique.scores = TRUE))
  # rwf's compute_item_checks fails for every fm = "ols" model (psych leaves its loadings without column names; an
  # rwf bug listed in rwf's TODO.md): report_efa stops there, so the ols files written on 23/11 (with rwf's
  # report_efa of that day) stay as they are, and pa and wls are written
  report <- tryCatch(report_efa(model, methods_data$complete, scores = TRUE), error = function(e) {
    message("report_efa of an fm = \"", fm, "\" model stopped (the rwf bug of compute_item_checks): ",
            conditionMessage(e))
    NULL
  })
  if (is.null(report)) next
  for (part in c("loadings", "correlations", "residual_stats", "weights", "scores")) {
    ref(paste0("report_efa_methods_", fm, "_", part), data.frame(report[[part]], check.names = FALSE))
  }
}
##########################################################################################
# R'S OPTIM L-BFGS-B (pwf._lbfgsb, which pwf's EFA uses: par, value, counts, convergence and message)
##########################################################################################
# self-contained. Generated on the reference BLAS, as R on Windows: an R linked to OpenBLAS sums some dot
# products in another order, which changes the last bits of the iterates (on Linux: LD_PRELOAD of
# libblas.so.3 and liblapack.so.3)
lbfgsb_rosen <- function(x) {
  n <- length(x)
  sum(100 * (x[-1] - x[-n]^2)^2 + (1 - x[-n])^2)
}
lbfgsb_rosen_gr <- function(x) {
  n <- length(x)
  g <- numeric(n)
  g[-n] <- -400 * x[-n] * (x[-1] - x[-n]^2) - 2 * (1 - x[-n])
  g[-1] <- g[-1] + 200 * (x[-1] - x[-n]^2)
  g
}
lbfgsb_quad <- function(x) sum(seq_along(x) * (x - cos(seq_along(x)))^2)
lbfgsb_quad_gr <- function(x) 2 * seq_along(x) * (x - cos(seq_along(x)))
lbfgsb_cases <- list(
  rosen2 = list(par = c(-1.2, 1), fn = lbfgsb_rosen, gr = lbfgsb_rosen_gr),
  rosen5_bounds = list(par = rep(-1, 5), fn = lbfgsb_rosen, gr = lbfgsb_rosen_gr, lower = -0.5, upper = 0.8),
  rosen4_numerical = list(par = c(0.5, 0.5, 0.5, 0.5), fn = lbfgsb_rosen, lower = 0),
  rosen6_maxit = list(par = rep(-1, 6), fn = lbfgsb_rosen, gr = lbfgsb_rosen_gr, maxit = 5),
  quad8_scaled = list(par = rep(0, 8), fn = lbfgsb_quad, gr = lbfgsb_quad_gr,
                      lower = c(-Inf, 0, 0.5, -Inf, -1, 0, -Inf, 0.2), upper = c(Inf, Inf, 1, 0, 1, 0.1, Inf, 0.3),
                      parscale = c(1, 2, 0.5, 1, 1, 10, 1, 0.01), fnscale = 2),
  quad3_maximize = list(par = c(1, 1, 1), fn = function(x) -lbfgsb_quad(x), gr = function(x) -lbfgsb_quad_gr(x),
                        fnscale = -1, upper = 0.4),
  quad4_numerical_on_bound = list(par = c(0, 1, 0, 0), fn = lbfgsb_quad, lower = 0, upper = 1, ndeps = rep(1e-4, 4)),
  rosen3_lmm_factr = list(par = c(-1, 2, -1), fn = lbfgsb_rosen, gr = lbfgsb_rosen_gr, lmm = 3, factr = 1e3,
                          pgtol = 1e-8))
lbfgsb_results <- lbfgsb_par <- list()
for (case in names(lbfgsb_cases)) {
  x <- lbfgsb_cases[[case]]
  control <- x[intersect(names(x), c("maxit", "parscale", "fnscale", "ndeps", "lmm", "factr", "pgtol"))]
  fit <- stats::optim(x$par, x$fn, x$gr, method = "L-BFGS-B", lower = if (is.null(x$lower)) -Inf else x$lower,
                      upper = if (is.null(x$upper)) Inf else x$upper, control = control)
  lbfgsb_results[[case]] <- data.frame(case = case, value = fit$value, fn_count = unname(fit$counts[1]),
                                       gr_count = unname(fit$counts[2]), convergence = fit$convergence,
                                       message = fit$message)
  lbfgsb_par[[case]] <- data.frame(case = case, index = seq_along(fit$par), par = fit$par)
}
ref("optim_lbfgsb_results", do.call(rbind, unname(lbfgsb_results)))
ref("optim_lbfgsb_par", do.call(rbind, unname(lbfgsb_par)))
##########################################################################################
# LAVAAN OBSERVED PREDICTORS (fixed.x, lavaan's dummy latent variables, auto.cov.y; rwf::report_cfa, plot_cfa_gg)
##########################################################################################
# self-contained: respondents of the ocean data with a plausible age and gender 1 or 2, and a copy with values
# removed (age too: lavaan then drops those cases)
x_ocean <- utils::read.delim(file.path(data_dir, "ocean.csv"), stringsAsFactors = FALSE)
x_data <- x_ocean[x_ocean$age < 100 & x_ocean$gender %in% 1:2, ][1:500, c("age", "gender", paste0("E", 1:5),
                                                                        paste0("N", 1:5))]
rownames(x_data) <- NULL
ref("lavaan_x_data", x_data)
set.seed(7)
x_missing <- x_data
x_missing$age[sample(500, 20)] <- NA
x_missing$E2[sample(500, 30)] <- NA
x_missing$N1[sample(500, 25)] <- NA
ref("lavaan_x_missing_data", x_missing)
x_cases <- list(
  mimic = list(model = "E =~ E1 + E2 + E3 + E4 + E5; E ~ age + gender"),
  mimic_direct = list(model = "E =~ E1 + E2 + E3 + E4 + E5; E ~ age + gender; E5 ~ age"),
  two_outcomes = list(model = "E =~ E1 + E2 + E3; N =~ N1 + N2 + N3; E ~ age; N ~ age + gender"),
  mediation = list(model = "E =~ E1 + E2 + E3; N =~ N1 + N2 + N3; N ~ E + age; E ~ gender"),
  path = list(model = "E1 ~ age + gender; E2 ~ E1 + age"),
  ov_outcome = list(model = "E =~ E2 + E3 + E4; E1 ~ E + age"),
  ov_mediator = list(model = "E =~ E1 + E2 + E3 + E4 + E5; N1 ~ age; E ~ N1"),
  random_x = list(model = "E =~ E1 + E2 + E3 + E4 + E5; E ~ age + gender", fixed.x = FALSE),
  user_x = list(model = "E =~ E1 + E2 + E3 + E4 + E5; E ~ age + gender; age ~~ gender"),
  fiml = list(model = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3; E ~ age + gender; N ~ E", missing = "ml"),
  stdlv = list(model = "E =~ E1 + E2 + E3 + E4 + E5; E ~ age + gender", std.lv = TRUE),
  labels = list(model = "E =~ E1 + E2 + E3; N =~ N1 + N2 + N3; N ~ b*E + age; E ~ a*gender; ab := a*b"))
x_rows <- list(parameters = list(), fit = list(), rsquare = list(), mi = list(), inspect = list(), predict = list())
for (case in names(x_cases)) {
  x <- x_cases[[case]]
  data <- if (identical(x$missing, "ml")) x_missing else x_data
  fit <- suppressWarnings(do.call(lavaan::sem, c(list(model = x$model, data = data), x[setdiff(names(x), "model")])))
  # rwf::report_cfa's arguments
  pe <- lavaan::parameterEstimates(fit, se = TRUE, zstat = TRUE, pvalue = TRUE, ci = TRUE, level = 0.95,
                                   boot.ci.type = "perc", standardized = TRUE, fmi = FALSE, remove.system.eq = TRUE,
                                   remove.eq = FALSE, remove.ineq = FALSE, remove.def = FALSE, rsquare = TRUE,
                                   add.attributes = TRUE)
  x_rows$parameters[[case]] <- data.frame(case = case, row = rownames(pe), data.frame(pe, check.names = FALSE),
                                          check.names = FALSE)
  fm <- lavaan::fitMeasures(fit)
  x_rows$fit[[case]] <- data.frame(case = case, measure = names(fm), value = unname(as.numeric(fm)))
  r2 <- lavaan::lavInspect(fit, "rsquare")
  x_rows$rsquare[[case]] <- data.frame(case = case, name = names(r2), value = unname(r2))
  mi <- lavaan::modificationIndices(fit, standardized = TRUE, cov.std = TRUE, information = "expected", power = TRUE,
                                    delta = 0.1, alpha = 0.05, high.power = 0.75, sort. = TRUE, minimum.value = 0,
                                    free.remove = FALSE, na.remove = TRUE, op = NULL)
  x_rows$mi[[case]] <- data.frame(case = case, row = as.integer(rownames(mi)), data.frame(mi))
  for (what in c("est", "std")) {
    matrices <- lavaan::lavInspect(fit, what)
    for (name in names(matrices)) {
      a <- unclass(matrices[[name]])
      x_rows$inspect[[paste(case, what, name)]] <- data.frame(
        case = case, what = what, matrix = name, row = rep(rownames(a), ncol(a)),
        column = rep(colnames(a), each = nrow(a)), value = as.vector(a))
    }
  }
  scores <- lavaan::lavPredict(fit)
  if (ncol(scores) > 0) {
    x_rows$predict[[case]] <- data.frame(case = case, row = rep(seq_len(nrow(scores)), ncol(scores)),
                                         column = rep(colnames(scores), each = nrow(scores)),
                                         value = as.vector(scores), nobs = lavaan::lavInspect(fit, "nobs"))
  }
}
for (kind in names(x_rows)) ref(paste0("lavaan_x_", kind), do.call(plyr::rbind.fill, unname(x_rows[[kind]])))
# rwf::report_cfa and its path diagrams of a model with a direct effect of a predictor on an indicator
x_layer_rows <- function(p) {  # as plots_layer_rows() of the PATH DIAGRAMS section
  b <- ggplot2::ggplot_build(p)
  do.call(rbind, lapply(seq_along(b$data), function(i) {
    d <- b$data[[i]]
    data.frame(layer = i, geom = class(p$layers[[i]]$geom)[1],
               x = if (is.null(d$x)) (d$xmin + d$xmax) / 2 else d$x,
               y = if (is.null(d$y)) (d$ymin + d$ymax) / 2 else d$y,
               xend = if (is.null(d$xend)) NA else d$xend, yend = if (is.null(d$yend)) NA else d$yend,
               label = if (is.null(d$label)) NA else as.character(d$label))
  }))
}
x_fit <- lavaan::sem(x_cases$mimic_direct$model, data = x_data)
invisible(capture.output(suppressWarnings(x_report <- report_cfa(x_fit))))
ref("lavaan_x_report_parameters", data.frame(row = rownames(x_report$parameters), x_report$parameters,
                                             check.names = FALSE))
ref("lavaan_x_report_r_squared", data.frame(name = rownames(x_report$r_squared), x_report$r_squared))
for (layout in c("tree", "circle")) for (what in c("std", "est")) {
  p <- plot_cfa_gg(x_fit, what = what, layout = layout)
  ref(paste0("lavaan_x_plot_cfa_gg_", layout, "_", what), data.frame(title = p$labels$title, x_layer_rows(p)))
}
ref("lavaan_x_plot_cfa_keys", data.frame(key = names(suppressMessages(plot_cfa(x_fit)))))
##########################################################################################
# LAVAAN MEAN STRUCTURES (meanstructure = TRUE with complete data, intercepts in the syntax, df = 0)
##########################################################################################
# self-contained; the data are the LAVAAN ENGINE and LAVAAN OBSERVED PREDICTORS sections'
ms_data <- list(ld = utils::read.csv(file.path(out_dir, "lavaan_data.csv")),
                lm = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")),
                xd = utils::read.csv(file.path(out_dir, "lavaan_x_data.csv")))
ms_cases <- list(
  cfa = list(data = "ld", model = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", meanstructure = TRUE),
  sem = list(data = "ld", model = paste("E =~ E1 + E2 + 0.8*E3 + E4; N =~ N1 + N2 + N3 + N4; A =~ A1 + A2 + A3;",
                                        "A ~ E + N; E1 ~~ E2"), meanstructure = TRUE),
  mimic = list(data = "xd", model = "E =~ E1 + E2 + E3 + E4 + E5; E ~ age + gender; E5 ~ age", meanstructure = TRUE),
  path = list(data = "xd", model = "E1 ~ age + gender; E2 ~ E1 + age", meanstructure = TRUE),
  stdlv = list(data = "ld", model = "E =~ E1 + E2 + E3 + E4 + E5", meanstructure = TRUE, std.lv = TRUE),
  latent_mean = list(data = "ld", model = "E =~ E1 + E2 + E3 + E4 + E5; E1 ~ 0*1; E ~ 1"),
  equal_intercepts = list(data = "ld", model = "E =~ E1 + E2 + E3 + E4 + E5; E2 ~ a*1; E4 ~ a*1; E5 ~ 3*1",
                          meanstructure = TRUE),
  intercept_only = list(data = "ld", model = "E =~ E1 + E2 + E3; E1 ~ 1"),
  fiml_latent_mean = list(data = "lm", model = "E =~ E1 + E2 + E3 + E4 + E5; E1 ~ 0*1; E ~ 1", missing = "ml"))
ms_rows <- list(parameters = list(), fit = list(), rsquare = list(), mi = list(), inspect = list(), predict = list())
for (case in names(ms_cases)) {
  x <- ms_cases[[case]]
  fit <- suppressWarnings(do.call(lavaan::sem, c(list(model = x$model, data = ms_data[[x$data]]),
                                                 x[setdiff(names(x), c("model", "data"))])))
  # rwf::report_cfa's arguments
  pe <- lavaan::parameterEstimates(fit, se = TRUE, zstat = TRUE, pvalue = TRUE, ci = TRUE, level = 0.95,
                                   boot.ci.type = "perc", standardized = TRUE, fmi = FALSE, remove.system.eq = TRUE,
                                   remove.eq = FALSE, remove.ineq = FALSE, remove.def = FALSE, rsquare = TRUE,
                                   add.attributes = TRUE)
  ms_rows$parameters[[case]] <- data.frame(case = case, row = rownames(pe), data.frame(pe, check.names = FALSE),
                                           check.names = FALSE)
  fm <- lavaan::fitMeasures(fit)
  ms_rows$fit[[case]] <- data.frame(case = case, measure = names(fm), value = unname(as.numeric(fm)))
  r2 <- lavaan::lavInspect(fit, "rsquare")
  ms_rows$rsquare[[case]] <- data.frame(case = case, name = names(r2), value = unname(r2))
  mi <- suppressWarnings(lavaan::modificationIndices(fit, standardized = TRUE, cov.std = TRUE,
                                                     information = "expected", power = TRUE, delta = 0.1,
                                                     alpha = 0.05, high.power = 0.75, sort. = TRUE,
                                                     minimum.value = 0, free.remove = FALSE, na.remove = TRUE,
                                                     op = NULL))
  ms_rows$mi[[case]] <- data.frame(case = case, row = as.integer(rownames(mi)), data.frame(mi))
  for (what in c("est", "std")) {
    matrices <- lavaan::lavInspect(fit, what)
    for (name in names(matrices)) {
      a <- unclass(matrices[[name]])
      ms_rows$inspect[[paste(case, what, name)]] <- data.frame(
        case = case, what = what, matrix = name, row = rep(rownames(a), ncol(a)),
        column = rep(colnames(a), each = nrow(a)), value = as.vector(a))
    }
  }
  scores <- suppressWarnings(lavaan::lavPredict(fit))
  if (ncol(scores) > 0) {  # with missing data, a case without answers is a row of NA
    ms_rows$predict[[case]] <- data.frame(case = case, row = rep(seq_len(nrow(scores)), ncol(scores)),
                                          column = rep(colnames(scores), each = nrow(scores)),
                                          value = as.vector(scores), nobs = lavaan::lavInspect(fit, "nobs"))
  }
}
for (kind in names(ms_rows)) ref(paste0("lavaan_ms_", kind), do.call(plyr::rbind.fill, unname(ms_rows[[kind]])))
# rwf::report_cfa of a model with a free latent mean
ms_fit <- lavaan::sem(ms_cases$latent_mean$model, data = ms_data$ld)
invisible(capture.output(suppressWarnings(ms_report <- report_cfa(ms_fit))))
ref("lavaan_ms_report_parameters", data.frame(row = rownames(ms_report$parameters), ms_report$parameters,
                                              check.names = FALSE))
##########################################################################################
# EFA CRITICAL LOADING, PARALLEL ANALYSIS, ITEM CHECKS AND FACTOR RELIABILITY
##########################################################################################
# self-contained, so the section can be generated alone (the model data are the lavaan_data and lavaan_fiml_data
# references of the LAVAAN ENGINE section, and the first rows of ocean.csv). The functions are those added to
# GLM_EFA.R on 2026-12-20; the random eigenvalues of compute_parallel_analysis come from R's
# random numbers: 2000 data sets under L'Ecuyer-CMRG with R's default mc.cores (2: do not set
# the option before this loop), which pwf repeats with two nextRNGStream streams.
ref("critical_loading", data.frame(n = c(NA, 1, 32, 49, 50, 59, 60, 96, 100, 349, 350, 351, 2800),
                                   critical_loading = compute_critical_loading(n = c(NA, 1, 32, 49, 50, 59, 60, 96, 100, 349, 350, 351, 2800))))
efa_items <- c(paste0("E", 1:5), paste0("N", 1:5))
efa_ocean <- utils::read.delim(file.path(data_dir, "ocean.csv"), stringsAsFactors = FALSE)
efa_check_data <- list(
  complete = efa_ocean[1:500, efa_items],
  missing = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")),
  five = efa_ocean[1:1000, unlist(lapply(c("E", "N", "A", "C", "O"), function(trait) paste0(trait, 1:5)))],
  small = efa_ocean[1:40, efa_items],
  one = efa_ocean[1:500, paste0("E", 1:5)]
)
efa_check_models <- list(
  complete = list(data = "complete", nfactors = 2, fm = "minres"),
  missing = list(data = "missing", nfactors = 2, fm = "ml"),
  five = list(data = "five", nfactors = 5, fm = "minres"),
  small = list(data = "small", nfactors = 2, fm = "pa"),
  one = list(data = "one", nfactors = 1, fm = "ml")
)
for (case in names(efa_check_models)) {
  k <- efa_check_models[[case]]
  model <- suppressWarnings(psych::fa(efa_check_data[[k$data]], nfactors = k$nfactors, rotate = "oblimin", fm = k$fm))
  checks <- compute_item_checks(model = model)
  ref(paste0("efa_checks_", case, "_items"), data.frame(item = rownames(checks$items), checks$items))
  ref(paste0("efa_checks_", case, "_pairs"), checks$residual_pairs)
  ref(paste0("efa_checks_", case, "_cut"), data.frame(cut = checks$cut))
  custom <- compute_item_checks(model = model, cut = 0.4, residual_cut = 0.1)
  ref(paste0("efa_checks_", case, "_items_custom"), data.frame(item = rownames(custom$items), custom$items))
  ref(paste0("efa_checks_", case, "_pairs_custom"), custom$residual_pairs)
  ref(paste0("efa_reliability_", case), compute_factor_reliability(model = model))
  ref(paste0("efa_reliability_", case, "_custom"), compute_factor_reliability(model = model, cut = 0.4))
  RNGkind("L'Ecuyer-CMRG")
  set.seed(1)
  parallel <- compute_parallel_analysis(model = model, n_iter = 2000)
  ref(paste0("efa_parallel_", case), parallel$eigenvalues)
  ref(paste0("efa_parallel_", case, "_summary"), data.frame(factors = parallel$factors, components = parallel$components, fm = parallel$fm))
  RNGkind("Mersenne-Twister")
}
# compute_parallel_analysis repeated exactly (needs efa_check_data above). psych's mclapply runs the
# data sets one after the other with mc.cores = 1 (any RNG kind), and on nextRNGStream streams with
# L'Ecuyer-CMRG and more cores (fewer cores when n_iter is smaller; serial for one data set).
# runif(3) after the call is the state it leaves. The fm cases fit the complete data with that fm
# (alpha: two factors, and compute_parallel_analysis then uses minres).
efa_parallel_case <- function(data, nfactors, fm, kind, cores, seed, n_iter) {
  list(data = data, nfactors = nfactors, fm = fm, kind = kind, cores = cores, seed = seed,
       n_iter = n_iter)
}
efa_mt <- "Mersenne-Twister"
efa_lecuyer <- "L'Ecuyer-CMRG"
efa_parallel_exact <- list(
  complete_mt = efa_parallel_case("complete", 2, "minres", efa_mt, 1, 1, 20),
  missing_mt = efa_parallel_case("missing", 2, "ml", efa_mt, 1, 2, 10),
  five_mt = efa_parallel_case("five", 5, "minres", efa_mt, 1, 3, 10),
  small_mt = efa_parallel_case("small", 2, "pa", efa_mt, 1, 4, 20),
  one_lecuyer = efa_parallel_case("one", 1, "ml", efa_lecuyer, 1, 5, 10),
  complete_lecuyer_3 = efa_parallel_case("complete", 2, "minres", efa_lecuyer, 3, 6, 7),
  complete_lecuyer_4 = efa_parallel_case("complete", 2, "minres", efa_lecuyer, 4, 7, 3),
  complete_lecuyer_one = efa_parallel_case("complete", 2, "minres", efa_lecuyer, 2, 8, 1)
)
for (fm in c("uls", "ols", "wls", "gls", "minchi", "old.min", "alpha")) {
  efa_parallel_exact[[paste0("fm_", fm)]] <- efa_parallel_case("complete", 2, fm, efa_mt, 1, 9, 5)
}
efa_parallel_rows <- NULL
efa_parallel_summary <- NULL
for (case in names(efa_parallel_exact)) {
  k <- efa_parallel_exact[[case]]
  model <- suppressWarnings(psych::fa(efa_check_data[[k$data]], nfactors = k$nfactors,
                                      rotate = "oblimin", fm = k$fm))
  efa_parallel_op <- options(mc.cores = k$cores)
  RNGkind(k$kind)
  set.seed(k$seed)
  parallel <- compute_parallel_analysis(model = model, n_iter = k$n_iter)
  after <- stats::runif(3)
  RNGkind(efa_mt)
  options(efa_parallel_op)
  efa_parallel_rows <- rbind(efa_parallel_rows, data.frame(case = case, parallel$eigenvalues))
  efa_parallel_summary <- rbind(efa_parallel_summary, data.frame(
    case = case, data = k$data, kind = k$kind, cores = k$cores, seed = k$seed, n_iter = k$n_iter,
    model_fm = k$fm, nfactors = k$nfactors, factors = parallel$factors,
    components = parallel$components, fm = parallel$fm,
    after_1 = after[1], after_2 = after[2], after_3 = after[3]))
}
ref("efa_parallel_exact", efa_parallel_rows)
ref("efa_parallel_exact_summary", efa_parallel_summary)
# psych::fa.parallel's values (one row per data set) as rwf calls it, on three L'Ecuyer-CMRG
# streams: the order of the rows shows which stream drew which data set
efa_parallel_model <- suppressWarnings(psych::fa(efa_check_data$complete, nfactors = 2,
                                                 rotate = "oblimin", fm = "minres"))
efa_parallel_op <- options(mc.cores = 3)
RNGkind(efa_lecuyer)
set.seed(6)
invisible(utils::capture.output(efa_parallel_values <- suppressWarnings(psych::fa.parallel(
  as.matrix(efa_parallel_model$r), n.obs = efa_parallel_model$n.obs, fm = "minres", fa = "both",
  n.iter = 7, plot = FALSE))))
RNGkind(efa_mt)
options(efa_parallel_op)
ref("efa_parallel_exact_values", as.data.frame(efa_parallel_values$values))
##########################################################################################
# CFA ORDINAL REPORT (report_cfa on a categorical WLSMV fit)
##########################################################################################
cfa_ordinal_items <- c(paste0("E", 1:5), paste0("N", 1:5))
cfa_ordinal_model <- "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5"
cfa_ordinal_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))[, cfa_ordinal_items]
cfa_ordinal_fit <- lavaan::cfa(cfa_ordinal_model, data = cfa_ordinal_df, ordered = cfa_ordinal_items)
cfa_ordinal_report <- report_cfa(cfa_ordinal_fit)
ref("cfa_ordinal_r_squared", data.frame(name = rownames(cfa_ordinal_report$r_squared), value = cfa_ordinal_report$r_squared$r_squared))
ref("cfa_ordinal_fit_indices", data.frame(name = rownames(cfa_ordinal_report$fit_indices), value = cfa_ordinal_report$fit_indices$fit))
ref("cfa_ordinal_parameters", cfa_ordinal_report$parameters)
ref("cfa_ordinal_modification_indices", cfa_ordinal_report$modification_indices)
ref("cfa_ordinal_sample_covariance", cfa_ordinal_report$sample_covariance)
ref("cfa_ordinal_predict", cfa_ordinal_report$predict)
ref("cfa_ordinal_call", cfa_ordinal_report$call)
for (kind in c("unstandardized_estimates", "standardized_estimates")) {
  for (mat in names(cfa_ordinal_report[[kind]])) {
    m <- cfa_ordinal_report[[kind]][[mat]]
    ref(paste0("cfa_ordinal_", kind, "_", mat), data.frame(row = rownames(m), unclass(m), check.names = FALSE))
  }
}
##########################################################################################
# EFA REPORT 2026-12-21 (rwf::report_efa with the item checks, reliability, adequacy sheets; model_loadings with NA)
##########################################################################################
# self-contained: the data of the EFA METHODS section (lavaan_data.csv, lavaan_fiml_data.csv). Each file is written by
# one section only: the parts of report_efa that the GLM_EFA section writes (residual_stats, determinant_test,
# bartlett_test, kmo_test, loadings, correlations), the report_efa_methods_* files of the EFA METHODS AND ROTATIONS
# section, and psych_fa_*_model_loadings of the PSYCH EFA ENGINE section are not written again here (all of them come
# out of rwf's current functions, with NA for the blank loadings).
methods_data <- list(
  complete = utils::read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5), paste0("N", 1:5))],
  missing = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")))
# psych names the factors after its random rotation starts: with a seed, the labels of the item_checks, reliability and
# score_adequacy files do not depend on the sections that ran before (the tests read the order from the files)
set.seed(2026)
for (data_case in names(methods_data)) {
  model <- psych::fa(methods_data[[data_case]], nfactors = 2, rotate = "oblimin", fm = "minres")
  report <- report_efa(model, methods_data[[data_case]])
  for (part in c("fit_index", "residual_pairs", "item_checks", "communalities", "eigenvalues", "sample_size",
                 "reliability", "score_adequacy")) {
    ref(paste0("report_efa_", data_case, "_", part), report[[part]])
  }
  ref(paste0("report_efa_", data_case, "_call"), report$call[, c("fm", "rotation", "factors", "scores", "correlation")])
}
# the default cut: 340 cases give .35 in rwf (the largest tabled sample size reached is 250)
model_340 <- psych::fa(methods_data$complete[1:340, ], nfactors = 2, rotate = "oblimin", fm = "minres")
ref("model_loadings_340", model_loadings(model_340, matrix_type = "all"))
##########################################################################################
# TS SMOOTHING SUPSMU SMOOTH.SPLINE
##########################################################################################
# supsmu and smooth.spline of R, the engines of ts_smoothing(type = "friedman" / "splines")
ts_lh_x <- as.numeric(stats::time(datasets::lh))
ts_lh_y <- as.numeric(datasets::lh)
set.seed(1)
ts_tied_x <- sort(round(stats::runif(120, 0, 10), 1))
ts_tied_y <- sin(ts_tied_x) + stats::rnorm(120, 0, .3)
ts_tied_w <- stats::runif(120, .5, 2)
ref("ts_smoothing_tied_data", data.frame(x = ts_tied_x, y = ts_tied_y, w = ts_tied_w))
supsmu_rows <- NULL
for (case in list(list("lh", .1), list("lh", .3), list("lh", .6), list("lh", "cv"), list("tied", .2), list("tied", "cv"))) {
  xx <- if (case[[1]] == "lh") ts_lh_x else ts_tied_x
  yy <- if (case[[1]] == "lh") ts_lh_y else ts_tied_y
  fit <- stats::supsmu(xx, yy, span = case[[2]])
  supsmu_rows <- rbind(supsmu_rows, data.frame(data = case[[1]], span = as.character(case[[2]]), x = fit$x, y = fit$y))
}
fit <- stats::supsmu(ts_tied_x, ts_tied_y, wt = ts_tied_w, span = "cv", bass = 5)
supsmu_rows <- rbind(supsmu_rows, data.frame(data = "tied_w_bass5", span = "cv", x = fit$x, y = fit$y))
ref("ts_supsmu", supsmu_rows)
spline_rows <- NULL
spline_summary <- NULL
set.seed(7)
ts_rw20 <- cumsum(stats::rnorm(20))
ts_rw50 <- cumsum(stats::rnorm(50))
ref("ts_smoothing_random_walks", data.frame(n = c(rep(20, 20), rep(50, 50)), x = c(1:20, 1:50),
                                            y = c(ts_rw20, ts_rw50)))
ts_cases_data <- list(lh = list(ts_lh_x, ts_lh_y), tied = list(ts_tied_x, ts_tied_y),
                      rw20 = list(1:20, ts_rw20), rw50 = list(1:50, ts_rw50))
spline_cases <- list(
  list("lh", "spar0.5", list(spar = .5)), list("lh", "spar1.2", list(spar = 1.2)), list("lh", "gcv", list()),
  list("lh", "cv", list(cv = TRUE)), list("lh", "df5", list(df = 5)), list("lh", "lambda", list(lambda = 1e-3)),
  list("tied", "gcv", list()), list("tied", "spar0.7", list(spar = .7)), list("tied", "df8", list(df = 8)),
  list("tied", "weights", list(w = ts_tied_w)), list("tied", "weights_spar", list(w = ts_tied_w, spar = .4)),
  list("rw20", "gcv", list()), list("rw50", "gcv", list()), list("rw50", "cv", list(cv = TRUE)),
  list("tied", "penalty", list(penalty = 1.2)), list("tied", "df_offset", list(df.offset = .5)),
  list("lh", "spar-1.5", list(spar = -1.5)), list("lh", "spar1.5", list(spar = 1.5)),
  list("lh", "spar1.7", list(spar = 1.7)), list("lh", "spar2", list(spar = 2)), list("lh", "spar3", list(spar = 3)),
  list("lh", "lambda0", list(lambda = 0)), list("lh", "lambda1e-12", list(lambda = 1e-12)),
  list("lh", "lambda1e-9", list(lambda = 1e-9)))
for (sp in seq(.01, 2, .1)) {  # a thinned ts_smoothing(type = "splines") sweep
  spline_cases[[length(spline_cases) + 1]] <- list("lh", paste0("sweep", sp), list(spar = sp))
  spline_cases[[length(spline_cases) + 1]] <- list("rw50", paste0("sweep", sp), list(spar = sp))
}
for (case in spline_cases) {
  xx <- ts_cases_data[[case[[1]]]][[1]]
  yy <- ts_cases_data[[case[[1]]]][[2]]
  fit <- suppressWarnings(do.call(stats::smooth.spline, c(list(xx, yy), case[[3]])))
  name <- paste(case[[1]], case[[2]], sep = "_")
  spline_rows <- rbind(spline_rows, data.frame(case = name, x = fit$x, y = fit$y, lev = fit$lev))
  spline_summary <- rbind(spline_summary, data.frame(case = name, spar = fit$spar, lambda = fit$lambda, df = fit$df,
                                                     crit = fit$crit, cv_crit = fit$cv.crit, pen_crit = fit$pen.crit))
}
ref("ts_smooth_spline", spline_rows)
ref("ts_smooth_spline_summary", spline_summary)
##########################################################################################
# FACTORIAL ANOVA OPTIONS (type 1 and 2 sums of squares, covariates)
##########################################################################################
df_factorial_options <- utils::read.csv(file.path(out_dir, "factorial_data.csv"), stringsAsFactors = FALSE)
factorial_options_unbalanced <- df_factorial_options[!df_factorial_options$id %in% c(1, 2, 14), ]
factorial_options_cases <- list(
  type2_between = list(between = c("B1", "B2"), type = 2),
  type2_between_unadjusted = list(between = c("B1", "B2"), type = 2, white.adjust = FALSE),
  type2_mixed = list(within = "W1", between = "B1", type = 2),
  type2_mixed_2x2 = list(within = c("W1", "W2"), between = c("B1", "B2"), type = 2, white.adjust = FALSE),
  type2_within = list(within = c("W1", "W2"), type = 2),
  type1_mixed = list(within = "W1", between = "B1", type = 1),
  type1_mixed_2x2 = list(within = c("W1", "W2"), between = c("B1", "B2"), type = 1, white.adjust = FALSE),
  type1_within = list(within = c("W1", "W2"), type = 1),
  between_covariate = list(within = "W1", between = "B1", between_covariates = "B2"),
  within_covariate = list(within = "W1", between = "B1", within_covariates = "W2"),
  both_covariates = list(within = "W1", between = "B1", within_covariates = "W2", between_covariates = "B2",
                         type = 2)
)
for (case in names(factorial_options_cases)) {
  result <- suppressMessages(suppressWarnings(do.call(report_factorial_anova,
    c(list(df = df_factorial_options, wid = "id", dv = c("DV1", "DV2")), factorial_options_cases[[case]]))))
  ref(paste0("report_factorial_anova_options_", case, "_omnibus"), result$omnibus)
  ref(paste0("report_factorial_anova_options_", case, "_effect_size"), result$omnibus_effect_size)
  ref(paste0("report_factorial_anova_options_", case, "_post_hoc"), result$post_hoc)
}
factorial_options_unbalanced_cases <- list(
  unbalanced_type2_mixed = list(within = "W1", between = "B1", type = 2),
  unbalanced_type1_mixed = list(within = "W1", between = "B1", type = 1),
  unbalanced_type2_between = list(between = c("B1", "B2"), type = 2),
  unbalanced_type2_between_unadjusted = list(between = c("B1", "B2"), type = 2, white.adjust = FALSE),
  unbalanced_type1_between = list(between = c("B1", "B2"), type = 1, white.adjust = FALSE)
)
for (case in names(factorial_options_unbalanced_cases)) {
  result <- suppressMessages(suppressWarnings(do.call(report_factorial_anova,
    c(list(df = factorial_options_unbalanced, wid = "id", dv = "DV1"), factorial_options_unbalanced_cases[[case]]))))
  ref(paste0("report_factorial_anova_options_", case, "_omnibus"), result$omnibus)
  ref(paste0("report_factorial_anova_options_", case, "_effect_size"), result$omnibus_effect_size)
  ref(paste0("report_factorial_anova_options_", case, "_post_hoc"), result$post_hoc)
}
# type 4 (or any type but 1, 2 and 3): rwf passes it to ez, which tests a within-only design with
# car's type 3 whatever type says; with between factors car's match.arg(type) stops (inside ez's
# try() when there are within factors too). rwf pastes a string type into the ez call it parses.
factorial_options_type4_cases <- list(
  type4_within = list(within = c("W1", "W2"), type = 4),
  type4_within_string = list(within = "W1", type = "4", white.adjust = FALSE)
)
for (case in names(factorial_options_type4_cases)) {
  result <- suppressMessages(suppressWarnings(do.call(report_factorial_anova,
    c(list(df = df_factorial_options, wid = "id", dv = c("DV1", "DV2")),
      factorial_options_type4_cases[[case]]))))
  ref(paste0("report_factorial_anova_options_", case, "_omnibus"), result$omnibus)
  ref(paste0("report_factorial_anova_options_", case, "_effect_size"), result$omnibus_effect_size)
  ref(paste0("report_factorial_anova_options_", case, "_post_hoc"), result$post_hoc)
}
factorial_options_type4_errors <- list(
  type4_between = list(df_factorial_options, list(between = "B1", type = 4)),
  type4_mixed = list(df_factorial_options, list(within = "W1", between = "B1", type = 4)),
  type4_between_unbalanced = list(factorial_options_unbalanced, list(between = "B1", type = 4)),
  type4_mixed_unbalanced = list(factorial_options_unbalanced,
                                list(within = "W1", between = "B1", type = 4)),
  type_text_within = list(df_factorial_options, list(within = "W1", type = "III"))
)
ref("report_factorial_anova_options_type4_errors", data.frame(
  case = names(factorial_options_type4_errors),
  message = vapply(factorial_options_type4_errors, function(k) {
    tryCatch(suppressMessages(suppressWarnings(utils::capture.output(do.call(report_factorial_anova,
      c(list(df = k[[1]], wid = "id", dv = "DV1"), k[[2]])), type = "message"))),
      error = function(e) conditionMessage(e))
  }, character(1))
))
##########################################################################################
# CFA ORDINAL LISTWISE (cfa(ordered) drops rows with a missing indicator)
##########################################################################################
cfa_ordinal_na_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5), paste0("N", 1:5))]
cfa_ordinal_na_df$E1[1:20] <- NA
cfa_ordinal_na_df$N3[100:105] <- NA
ref("cfa_ordinal_na_data", cfa_ordinal_na_df)
cfa_ordinal_na_fit <- lavaan::cfa("E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", data = cfa_ordinal_na_df,
                                  ordered = names(cfa_ordinal_na_df))
ref("cfa_ordinal_na_parameters", lavaan::parameterEstimates(cfa_ordinal_na_fit, standardized = TRUE))
ref("cfa_ordinal_na_nobs", data.frame(n = lavaan::nobs(cfa_ordinal_na_fit)))
##########################################################################################
# SEM INEQUALITY AND NON-LINEAR CONSTRAINTS (a > 0, a == b*b)
##########################################################################################
sem_constraints_data <- lavaan::HolzingerSwineford1939[, paste0("x", 1:6)]
ref("sem_constraints_data", sem_constraints_data)
sem_constraints_base <- "visual =~ x1 + a*x2 + b*x3; textual =~ x4 + c*x5 + e*x6"
sem_constraints_cases <- list(
  ineq_inactive = "a > 0.1",
  ineq_active = "a > 0.8",
  ineq_active_def = "a > 0.8; ab := a*b",
  ineq_two = "a > 0.8; e < 0.9",
  nonlin_eq = "a == b*b",
  nonlin_eq_def = "a == b*b; ab := a*b",
  nonlin_eq_offset = "c == b*b + 0.2"
)
for (case in names(sem_constraints_cases)) {
  fit <- suppressWarnings(lavaan::cfa(paste(sem_constraints_base, sem_constraints_cases[[case]], sep = "; "),
                                      data = sem_constraints_data))
  ref(paste0("sem_constraints_", case, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_constraints_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
##########################################################################################
# R RANDOM (R's own random numbers: tests/test_r_random.py, src/pwf/_r_random.py)
##########################################################################################
# Values at 17 significant digits (write.csv's 15 would not show a one-bit difference).
r_random_digits <- function(x) data.frame(value = format(x, digits = 17, scientific = FALSE, trim = TRUE))
for (seed in c(1, 42, 2147483647, -7)) {
  tag <- gsub("-", "m", as.character(seed))
  set.seed(seed); ref(paste0("r_random_runif_", tag), r_random_digits(runif(2000)))
  set.seed(seed); ref(paste0("r_random_runif_range_", tag), r_random_digits(runif(50, -3, 8)))
  set.seed(seed); ref(paste0("r_random_rnorm_", tag), r_random_digits(rnorm(2000)))
  set.seed(seed); ref(paste0("r_random_rnorm_params_", tag), r_random_digits(rnorm(50, 100, 15)))
  set.seed(seed); ref(paste0("r_random_sample_int_", tag), data.frame(value = sample.int(1000, 300)))
  set.seed(seed); ref(paste0("r_random_sample_replace_", tag), data.frame(value = sample.int(37, 300, replace = TRUE)))
  set.seed(seed); ref(paste0("r_random_sample_large_", tag), data.frame(value = sample.int(100000, 200, replace = TRUE)))
  set.seed(seed); ref(paste0("r_random_sample_hash_", tag), data.frame(value = sample.int(2e7, 20)))
  set.seed(seed); ref(paste0("r_random_sample_vector_", tag), data.frame(value = sample(c(5, 10, 15, 20, 25, 30, 35), 5)))
  # mixed calls on one stream: the state carries over between functions
  set.seed(seed); mixed <- c(runif(3), rnorm(2), sample.int(10, 4), runif(1))
  ref(paste0("r_random_mixed_", tag), r_random_digits(mixed))
}
# qnorm at the AS 241 branches (central, r <= 5, r > 5)
r_random_p <- c(1e-300, 1e-100, 1e-20, 1e-12, 1e-8, 1e-5, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.93, 0.99, 1 - 1e-5, 1 - 1e-12)
ref("r_random_qnorm", data.frame(p = format(r_random_p, digits = 17, trim = TRUE), value = format(qnorm(r_random_p), digits = 17, trim = TRUE)))
# L'Ecuyer-CMRG and the parallel streams
RNGkind("L'Ecuyer-CMRG")
for (seed in c(123, 1, -5)) {
  tag <- gsub("-", "m", as.character(seed))
  set.seed(seed)
  ref(paste0("r_random_lecuyer_seed_", tag), data.frame(value = .Random.seed))
  ref(paste0("r_random_lecuyer_runif_", tag), r_random_digits(runif(500)))
  set.seed(seed); ref(paste0("r_random_lecuyer_rnorm_", tag), r_random_digits(rnorm(100)))
  set.seed(seed); ref(paste0("r_random_lecuyer_sample_", tag), data.frame(value = sample.int(1000, 100)))
  set.seed(seed)
  s1 <- parallel::nextRNGStream(.Random.seed)
  s2 <- parallel::nextRNGStream(s1)
  sub1 <- parallel::nextRNGSubStream(.Random.seed)
  sub2 <- parallel::nextRNGSubStream(sub1)
  ref(paste0("r_random_lecuyer_streams_", tag),
      data.frame(stream1 = s1, stream2 = s2, substream1 = sub1, substream2 = sub2))
  .Random.seed <- s1
  ref(paste0("r_random_lecuyer_stream1_runif_", tag), r_random_digits(runif(20)))
}
RNGkind("Mersenne-Twister")
# RNGkind() with a seeded old generator: the new seed is one draw of the old one
set.seed(99); RNGkind("L'Ecuyer-CMRG")
ref("r_random_rngkind_switch", data.frame(seed = .Random.seed, value = c(format(runif(1), digits = 17), rep(NA, 6))))
RNGkind("Mersenne-Twister")
# sample(prob =): ProbSampleReplace, ProbSampleNoReplace (with ties in prob) and Walker's alias method (> 200 probabilities)
r_random_prob_small <- c(0.1, 0.3, 0.05, 0.3, 0.25)
r_random_prob_tied <- c(1, 2, 2, 3, 3, 3, 1, 5)
set.seed(11); r_random_prob_big <- runif(500)
ref("r_random_prob_big_weights", r_random_digits(r_random_prob_big))
for (seed in c(1, 42)) {
  set.seed(seed); ref(paste0("r_random_prob_replace_", seed), data.frame(value = sample.int(5, 200, replace = TRUE, prob = r_random_prob_small)))
  set.seed(seed); ref(paste0("r_random_prob_noreplace_", seed), data.frame(value = sample.int(5, 5, prob = r_random_prob_small)))
  set.seed(seed); ref(paste0("r_random_prob_tied_replace_", seed), data.frame(value = sample.int(8, 100, replace = TRUE, prob = r_random_prob_tied)))
  set.seed(seed); ref(paste0("r_random_prob_tied_noreplace_", seed), data.frame(value = sample.int(8, 8, prob = r_random_prob_tied)))
  set.seed(seed); ref(paste0("r_random_prob_walker_", seed), data.frame(value = sample.int(500, 400, replace = TRUE, prob = r_random_prob_big)))
  set.seed(seed); ref(paste0("r_random_prob_big_noreplace_", seed), data.frame(value = sample.int(500, 100, prob = r_random_prob_big)))
}
##########################################################################################
# CFA ORDINAL VARIANTS (just-identified model, theta, ULSMV, std.lv)
##########################################################################################
cfa_variant_items <- c(paste0("E", 1:5), paste0("N", 1:5))
cfa_variant_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))[, cfa_variant_items]
cfa_variant_model <- "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5"
cfa_variant_cases <- list(
  identified = list(model = "A =~ E1 + E2 + E3", args = list()),
  theta = list(model = cfa_variant_model, args = list(parameterization = "theta")),
  ulsmv = list(model = cfa_variant_model, args = list(estimator = "ULSMV")),
  ulsmv_theta = list(model = cfa_variant_model, args = list(estimator = "ULSMV", parameterization = "theta")),
  std_lv = list(model = cfa_variant_model, args = list(std.lv = TRUE)),
  std_lv_theta = list(model = cfa_variant_model,
                      args = list(std.lv = TRUE, parameterization = "theta")),
  # lavaan's other estimators with ordered: DWLS (WLSMV's estimates and se) and ULS (ULSMV's)
  # with the standard test only, WLSM and ULSM with the satorra.bentler test
  dwls = list(model = cfa_variant_model, args = list(estimator = "DWLS")),
  uls = list(model = cfa_variant_model, args = list(estimator = "ULS")),
  wlsm = list(model = cfa_variant_model, args = list(estimator = "WLSM")),
  ulsm_theta = list(model = cfa_variant_model,
                    args = list(estimator = "ULSM", parameterization = "theta")))
for (case in names(cfa_variant_cases)) {
  spec <- cfa_variant_cases[[case]]
  fit <- do.call(lavaan::cfa, c(list(spec$model, data = cfa_variant_df, ordered = TRUE), spec$args))
  prefix <- paste0("cfa_variant_", case)
  ref(paste0(prefix, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0(prefix, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  std <- lavaan::inspect(fit, "std")
  ref(paste0(prefix, "_std_delta"), data.frame(item = rownames(std$delta), delta = as.numeric(std$delta)))
}
##########################################################################################
# SEM LATENT MEAN OPTIMUM (a fixed intercept and a free latent mean once ended in a Heywood optimum)
##########################################################################################
sem_latmean_data <- lavaan::HolzingerSwineford1939[, paste0("x", 1:9)]
ref("sem_latmean_data", sem_latmean_data)
sem_latmean_base <- "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9"
sem_latmean_cases <- list(one = "x1 ~ 0*1; visual ~ 1", two = "x1 ~ 0*1; x4 ~ 0*1; visual ~ 1; textual ~ 1")
for (case in names(sem_latmean_cases)) {
  fit <- lavaan::cfa(paste(sem_latmean_base, sem_latmean_cases[[case]], sep = "; "), data = sem_latmean_data)
  ref(paste0("sem_latmean_", case, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_latmean_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
##########################################################################################
# SEM FIML MEASURES, CONSTRAINED AND RANDOM X (the GFI family and the FIML-corrected robust indices)
##########################################################################################
sem_fiml_x_data <- read.csv(file.path(out_dir, "lavaan_x_missing_data.csv"))
sem_fiml_data <- read.csv(file.path(out_dir, "lavaan_fiml_data.csv"))
sem_fiml_cases <- list(
  random_x = list(model = "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3; E ~ age + gender; N ~ E",
                  data = "sem_fiml_x_data", fixed.x = FALSE),
  label = list(model = "E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5", data = "sem_fiml_data"),
  equality = list(model = "E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; a == b + 0.1",
                  data = "sem_fiml_data"),
  nonlinear = list(model = "E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; a == b*b",
                   data = "sem_fiml_data"),
  inequality = list(model = "E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5; a > -0.5",
                    data = "sem_fiml_data"),
  label_x = list(model = "E =~ E1 + a*E2 + a*E3 + E4 + E5; N =~ N1 + N2 + N3; E ~ age + gender; N ~ E",
                 data = "sem_fiml_x_data")
)
for (case in names(sem_fiml_cases)) {
  spec <- sem_fiml_cases[[case]]
  fit <- suppressWarnings(lavaan::cfa(spec$model, data = get(spec$data), missing = "ml",
                                      fixed.x = if (is.null(spec$fixed.x)) TRUE else spec$fixed.x))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_fiml_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
##########################################################################################
# EXCEL SPECIAL VALUES (Inf, -Inf, NaN, NA and "" in numeric, text and logical columns; excel_special.xlsx)
##########################################################################################
excel_special_df <- data.frame(num = c(1.5, Inf, -Inf, NaN, NA), whole = c(1, 2, NA, 4, 5),
                               txt = c("a", NA, "c", "Inf", ""), lg = c(TRUE, NA, FALSE, TRUE, NA),
                               stringsAsFactors = FALSE)
excel_special_wb <- openxlsx::createWorkbook()
excel_matrix(excel_special_df, excel_special_wb, sheet = "matrix")
excel_critical_value(excel_special_df, excel_special_wb, sheet = "critical", critical = list(num = "<2"))
openxlsx::saveWorkbook(excel_special_wb, file.path(out_dir, "excel_special.xlsx"), overwrite = TRUE)
cat("wrote excel_special.xlsx\n")
##########################################################################################
# RNG ALPHA BOOTSTRAP (psych::alpha n.iter through rwf::report_alpha, serial: options(mc.cores = 1))
##########################################################################################
rng_alphaboot_op <- options(mc.cores = 1)
set.seed(12345)
rng_alphaboot_cm <- matrix(.5, ncol = 6, nrow = 6)
diag(rng_alphaboot_cm) <- 1
rng_alphaboot_df <- as.data.frame(round(generate_correlation_matrix(rng_alphaboot_cm, nrows = 1000), 0) + 5)
names(rng_alphaboot_df) <- paste0("X", 1:6)
ref("rng_alphaboot_data", rng_alphaboot_df)
rng_alphaboot_key <- list(f1 = c("X1", "X2", "X3"), f2 = c("X4", "X5", "X6"))
rng_alphaboot_cases <- list(
  seed12345 = list(seed = 12345, args = list(n.iter = 5)),
  seed7 = list(seed = 7, args = list(n.iter = 4)),
  reverse_cumulative = list(seed = 12345, args = list(n.iter = 3, cumulative = TRUE,
                                                       reverse = list(f1 = c(1, -1, 1), f2 = c(1, 1, 1)),
                                                       mini = 1, maxi = 9)))
for (case in names(rng_alphaboot_cases)) {
  spec <- rng_alphaboot_cases[[case]]
  set.seed(spec$seed)
  invisible(capture.output(alpha <- suppressWarnings(do.call(
    report_alpha, c(list(df = rng_alphaboot_df, key = rng_alphaboot_key), spec$args)))))
  ref(paste0("rng_alphaboot_", case, "_boot"), alpha$result_boot)
  ref(paste0("rng_alphaboot_", case, "_total"), alpha$result_total)
  ref(paste0("rng_alphaboot_", case, "_next"), data.frame(u = runif(3)))
}
options(rng_alphaboot_op)
##########################################################################################
# RNG DWBOOT (car::durbinWatsonTest bootstrap draws under set.seed; rwf's report_regression calls it with defaults)
##########################################################################################
rng_dwboot_cases <- list(a = list(formula = charges ~ age, seed = 1), b = list(formula = charges ~ age + bmi, seed = 2))
for (case in names(rng_dwboot_cases)) {
  k <- rng_dwboot_cases[[case]]
  model <- eval(bquote(lm(.(k$formula), data = df_insurance)))
  n <- length(residuals(model))
  set.seed(k$seed)
  draw <- sample(residuals(model), n * 1000, replace = TRUE)
  ref(paste0("rng_dwboot_", case, "_draw"), data.frame(draw = draw[1:20]))
  set.seed(k$seed)
  dw <- car::durbinWatsonTest(model)
  ref(paste0("rng_dwboot_", case, "_dw"), data.frame(r = dw$r, dw = dw$dw, p = dw$p, alternative = dw$alternative))
  ref(paste0("rng_dwboot_", case, "_after"), data.frame(u = runif(3)))
  set.seed(k$seed)
  result <- report_regression(model, plot_diagnostics = FALSE)
  ref(paste0("rng_dwboot_", case, "_report"), result$durbin_watson)
  ref(paste0("rng_dwboot_", case, "_report_after"), data.frame(u = runif(3)))
}
##########################################################################################
# RNG TRAINTEST (k_fold and k_sample draw R's random numbers: index vectors, 1-based, and the generator state after)
##########################################################################################
# formula: mpg ~ cyl + disp + hp on mtcars (R's datasets::mtcars, written as rng_traintest_mtcars); the synthetic
# frames are data.frame(y = 1:n, x = 2 * (1:n)). Folds of fewer than 4 rows fail in R: the cases with n = 7, k = 7
# (every fold one row, the sample(j) trap) and n = 10, k = 4 end in an error, with the draws made until then. Long format: case, part, fold, position, value.
mt <- data.frame(row = rownames(mtcars), mtcars, check.names = FALSE)
ref("rng_traintest_mtcars", mt)
rt_long <- function(case, part, lst) {
  do.call(rbind, lapply(names(lst), function(f)
    data.frame(case = case, part = part, fold = f, position = seq_along(lst[[f]]), value = as.numeric(lst[[f]]))))
}
rt_cases <- list(
  list(case = "fold_s1_k5", fn = "k_fold", seed = 1, k = 5, data = "mtcars"),
  list(case = "fold_s2_k10", fn = "k_fold", seed = 2, k = 10, data = "mtcars"),
  list(case = "sample_s3_k3", fn = "k_sample", seed = 3, k = 3, data = "mtcars"),
  list(case = "sample_s4_k1", fn = "k_sample", seed = 4, k = 1, data = "mtcars"),
  list(case = "sample_s5_k4_n10", fn = "k_sample", seed = 5, k = 4, data = "n10"),
  list(case = "sample_s8_k4_n20", fn = "k_sample", seed = 8, k = 4, data = "n20"),
  list(case = "sample_s6_k7_n7", fn = "k_sample", seed = 6, k = 7, data = "n7"),
  list(case = "sample_s9_k7_n7", fn = "k_sample", seed = 9, k = 7, data = "n7"),
  list(case = "sample_s10_k7_n7", fn = "k_sample", seed = 10, k = 7, data = "n7"),
  list(case = "sample_s11_k7_n7", fn = "k_sample", seed = 11, k = 7, data = "n7"),
  list(case = "sample_s12_k7_n7", fn = "k_sample", seed = 12, k = 7, data = "n7"),
  list(case = "sample_s7_k1_n12", fn = "k_sample", seed = 7, k = 1, data = "n12"))
rt_out <- list(); rt_after <- list(); rt_status <- list()
for (cs in rt_cases) {
  frame <- switch(cs$data, mtcars = mtcars, n7 = data.frame(y = 1:7, x = 2 * (1:7)),
                  n10 = data.frame(y = 1:10, x = 2 * (1:10)), n20 = data.frame(y = 1:20, x = 2 * (1:20)),
                  n12 = data.frame(y = 1:12, x = 2 * (1:12)))
  fml <- if (cs$data == "mtcars") mpg ~ cyl + disp + hp else y ~ x
  set.seed(cs$seed)
  res <- tryCatch({
    utils::capture.output(r <- get(cs$fn)(frame, fml, k = cs$k))
    r
  }, error = function(e) e)
  if (inherits(res, "error")) {
    rt_status[[cs$case]] <- data.frame(case = cs$case, fn = cs$fn, seed = cs$seed, k = cs$k, data = cs$data,
                                       status = paste("ERROR:", conditionMessage(res)))
    # a failed call still consumed draws (a lone row j draws sample(j)): the state at the error is pinned
    rt_after[[cs$case]] <- data.frame(case = cs$case, u = runif(3), draw = 1:3)
    next
  }
  rt_status[[cs$case]] <- data.frame(case = cs$case, fn = cs$fn, seed = cs$seed, k = cs$k, data = cs$data,
                                     status = "ok")
  rt_after[[cs$case]] <- data.frame(case = cs$case, u = runif(3), draw = 1:3)
  parts <- list(data.frame(case = cs$case, part = "index", fold = "all", position = seq_along(res$index),
                           value = as.numeric(res$index)))
  if (cs$fn == "k_fold") {
    parts[[2]] <- rt_long(cs$case, "test", res$f$index)
  } else {
    for (p in c("train", "test", "validation")) parts[[length(parts) + 1]] <- rt_long(cs$case, p, res$f$index[[p]])
  }
  rt_out[[cs$case]] <- do.call(rbind, parts)
}
ref("rng_traintest_index", do.call(rbind, rt_out))
ref("rng_traintest_after", do.call(rbind, rt_after))
ref("rng_traintest_status", do.call(rbind, rt_status))
##########################################################################################
# RNG GENDATA (rwf's generate_* functions under set.seed: values and the generator state after)
##########################################################################################
# Long formats: rng_gendata_numeric (case, seed, row, col, value), rng_gendata_text (case, seed, index, value),
# rng_gendata_next (case, seed, u1-u3: runif(3) right after the call = the state afterwards) and
# rng_gendata_inputs (case, row, col, value: the data/matrices handed to the function).
rg_num <- list(); rg_txt <- list(); rg_next <- list(); rg_in <- list()
rg_long <- function(case, seed, x) {
  x <- as.matrix(x)
  data.frame(case = case, seed = seed, row = as.vector(row(x)), col = as.vector(col(x)), value = as.numeric(x))
}
rg_run <- function(case, seed, expr, kind = "num") {
  set.seed(seed)
  value <- force(expr)
  nxt <- stats::runif(3)
  rg_next[[length(rg_next) + 1]] <<- data.frame(case = case, seed = seed, u1 = nxt[1], u2 = nxt[2], u3 = nxt[3])
  if (kind == "num") {
    rg_num[[length(rg_num) + 1]] <<- rg_long(case, seed, value)
  } else {
    rg_txt[[length(rg_txt) + 1]] <<- data.frame(case = case, seed = seed, index = seq_along(value), value = as.character(value))
  }
}
rg_input <- function(case, x) {
  rg_in[[length(rg_in) + 1]] <<- rg_long(case, NA, x)[, c("case", "row", "col", "value")]
}
for (s in c(1, 11)) {
  rg_run("data_normal", s, generate_data(10, 5))
  rg_run("data_normal_ms", s, generate_data(10, 3, mean = 2, sd = 3))
}
for (s in c(2, 12)) {
  rg_run("data_uniform", s, generate_data(10, 5, min = 1, max = 5, type = "uniform"))
  rg_run("data_uniform_decimal", s, generate_data(10, 4, min = 1.5, max = 4, type = "uniform"))
  rg_run("data_uniform_single", s, generate_data(10, 3, min = 3, max = 3, type = "uniform"))
}
for (s in c(3, 13)) {
  rg_run("factor_random", s, sapply(generate_factor(LETTERS[1:5], nrows = 10, ncols = 3, type = "random"), as.integer))
}
for (s in c(4, 14)) {
  rg_run("string", s, generate_string(nchar = 10, vector_length = 5), kind = "txt")
  rg_run("string_pool", s, generate_string(vector = c("x", "y", "z"), nchar = 6, vector_length = 3), kind = "txt")
}
for (s in c(5, 15)) {
  rg_run("multiple_response", s, generate_multiple_response_vector(1:4, 1:4, 10), kind = "txt")
  rg_run("multiple_response_one", s, generate_multiple_response_vector(c("a", "b", "c"), 2, 8), kind = "txt")
}
rg_cm2 <- matrix(c(1, .5, .5, 1), 2)
rg_cm3 <- matrix(c(1, .3, .2, .3, 1, .4, .2, .4, 1), 3)
rg_input("corr2", rg_cm2)
rg_input("corr3", rg_cm3)
for (s in c(6, 16)) {
  rg_run("correlation_matrix_2", s, generate_correlation_matrix(rg_cm2, nrows = 20))
  rg_run("correlation_matrix_3", s, generate_correlation_matrix(rg_cm3, nrows = 6))
  rg_run("correlation_matrix_default", s, generate_correlation_matrix(nrows = 5))
}
# source data of the mvrnorm cases: rounded normal draws (seed 100 + k), p = 2..6, and two with tied eigenvalues
rg_sim <- list()
for (k in 2:6) {
  set.seed(100 + k)
  rg_sim[[paste0("p", k)]] <- round(matrix(stats::rnorm(40 * k), 40, k), 3)
}
rg_sim$three <- data.frame(u = c(1, 2, 3, 5, 4, 7), v = c(2, 1, 4, 4, 6, 5), w = c(3, 5, 2, 8, 1, 2))
rg_sim$ties <- cbind(c(1, -1, 0, 0, 0, 0), c(0, 0, 1, -1, 0, 0), c(0, 0, 0, 0, 1, -1))
rg_sim$missing <- data.frame(u = c(1, 2, 3, 5, 4, 7), v = c(2, 1, 4, 4, 6, 5), w = c(NA, 5, 2, 8, 1, 2))
for (nm in names(rg_sim)) {
  rg_input(paste0("simulate_", nm), rg_sim[[nm]])
  for (s in c(7, 17)) {
    rg_run(paste0("simulate_", nm), s, simulate_correlation_from_sample(as.data.frame(rg_sim[[nm]]), nrows = 10))
  }
}
for (s in c(8, 18)) {
  rg_run("missing_vector", s, which(is.na(generate_missing(stats::rnorm(10), 5))))
  rg_run("missing_frame", s, {
    m <- generate_missing(data.frame(a = 1:6, b = letters[1:6]), 2)
    cbind(a = which(is.na(m$a)), b = which(is.na(m$b)))
  })
}
ref("rng_gendata_numeric", do.call(rbind, rg_num))
ref("rng_gendata_text", do.call(rbind, rg_txt))
ref("rng_gendata_next", do.call(rbind, rg_next))
ref("rng_gendata_inputs", do.call(rbind, rg_in))
##########################################################################################
# RNG ALPHA BOOTSTRAP NA AND TINY (resamples with missing values, and 3-5 rows where a resample can be singular)
##########################################################################################
# Data frames are written as inputs (rng_alphaboot_na_<case>_data), the R result next to them. options(mc.cores = 1).
rng_alphaboot2_op <- options(mc.cores = 1)
rng_alphaboot2_mk <- function(n, k, dseed, na = FALSE) {
  set.seed(dseed)
  m <- matrix(round(rnorm(n * k) + rnorm(n) * .8, 0) + 5, n, k)
  if (na) {
    m[sample(n * k, floor(n * k * .05))] <- NA
    m[sample(n, 3), 1] <- NA
  }
  d <- as.data.frame(m)
  names(d) <- paste0("X", 1:k)
  d
}
rng_alphaboot2_cases <- list(
  with_na = list(n = 50, k = 6, d = 2, na = TRUE, seed = 99, iter = 4,
                 key = list(f1 = c("X1", "X2", "X3"), f2 = c("X4", "X5", "X6"))),
  overlap = list(n = 37, k = 4, d = 1, na = FALSE, seed = 3, iter = 6,
                 key = list(f1 = c("X1", "X2", "X3"), f2 = c("X2", "X3", "X4"))),
  tiny5 = list(n = 5, k = 3, d = 5, na = FALSE, seed = 1, iter = 3, key = list(f1 = c("X1", "X2", "X3"))),
  tiny3 = list(n = 3, k = 3, d = 6, na = FALSE, seed = 2, iter = 2, key = list(f1 = c("X1", "X2", "X3"))))
for (case in names(rng_alphaboot2_cases)) {
  cs <- rng_alphaboot2_cases[[case]]
  d <- rng_alphaboot2_mk(cs$n, cs$k, cs$d, cs$na)
  ref(paste0("rng_alphaboot_na_", case, "_data"), d)
  set.seed(cs$seed)
  invisible(capture.output(alpha <- suppressWarnings(suppressMessages(report_alpha(d, key = cs$key, n.iter = cs$iter)))))
  ref(paste0("rng_alphaboot_na_", case, "_boot"), alpha$result_boot)
  ref(paste0("rng_alphaboot_na_", case, "_total"), alpha$result_total)
  ref(paste0("rng_alphaboot_na_", case, "_next"), data.frame(u = runif(3)))
}
options(rng_alphaboot2_op)
##########################################################################################
# SEM MULTI-GROUP, HIGHER-ORDER FACTORS AND SIMULATED DATA WITH OBSERVED REGRESSIONS (lavaan group =, group.equal, group.partial, lavTestLRT, simulateData)
##########################################################################################
sem_group_data <- lavaan::HolzingerSwineford1939[, c("id", "sex", "ageyr", "agemo", "school", "grade", paste0("x", 1:9))]
sem_group_data$age3 <- cut(sem_group_data$ageyr + sem_group_data$agemo / 12,
                           breaks = stats::quantile(sem_group_data$ageyr + sem_group_data$agemo / 12, c(0, 1/3, 2/3, 1)),
                           labels = c("young", "middle", "old"), include.lowest = TRUE)
sem_group_data$age3 <- as.character(sem_group_data$age3)
ref("sem_group_data", sem_group_data)
sem_group_model <- "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9"
sem_group_cases <- list(
  configural = list(group = "school"),
  metric = list(group = "school", group.equal = "loadings"),
  scalar = list(group = "school", group.equal = c("loadings", "intercepts")),
  strict = list(group = "school", group.equal = c("loadings", "intercepts", "residuals")),
  partial = list(group = "school", group.equal = c("loadings", "intercepts"), group.partial = c("visual =~ x2", "x3 ~ 1")),
  full = list(group = "school", group.equal = c("loadings", "intercepts", "means", "residuals", "residual.covariances",
                                                "lv.variances", "lv.covariances")),
  three_configural = list(group = "age3"),
  three_metric = list(group = "age3", group.equal = "loadings"),
  three_scalar = list(group = "age3", group.equal = c("loadings", "intercepts")),
  stdlv_metric = list(group = "school", group.equal = "loadings", std.lv = TRUE),
  configural_ms = list(group = "school", meanstructure = TRUE)
)
sem_group_fits <- list()
for (case in names(sem_group_cases)) {
  fit <- do.call(lavaan::cfa, c(list(model = sem_group_model, data = sem_group_data), sem_group_cases[[case]]))
  sem_group_fits[[case]] <- fit
  ref(paste0("sem_group_", case, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  pt <- lavaan::parTable(fit)
  ref(paste0("sem_group_", case, "_partable"), pt[pt$op != "==" | TRUE, intersect(c("id", "lhs", "op", "rhs", "block", "group", "free", "exo", "label", "plabel", "start", "est"), names(pt))])
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_group_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  # per-group pieces: chi-square, baseline chi-square, log-likelihoods, SRMR (lavaan's two versions), sample size
  res <- lavaan:::lav_residuals_summary(fit, se = FALSE, unbiased = FALSE)
  ref(paste0("sem_group_", case, "_groups"), data.frame(
    group = seq_along(fit@Data@group.label), label = fit@Data@group.label, nobs = unlist(fit@SampleStats@nobs),
    chisq = fit@test[[1]]$stat.group, baseline_chisq = fit@baseline$test[[1]]$stat.group,
    logl = fit@loglik$loglik.group, unrestricted_logl = fit@h1$logl$loglik.group,
    fx = fit@Fit@fx.group,
    srmr_bentler = sapply(lapply(res, "[[", "srmr"), function(x) if (fit@Model@meanstructure) x$total else x$cov),
    srmr_mplus = as.numeric(lavaan:::lav_fit_srmr_mplus(fit))))
  # sample statistics and model-implied moments per group (long format)
  moments <- list()
  for (kind in c("sampstat", "implied")) {
    mom <- lavaan::lavInspect(fit, kind)
    for (g in seq_along(mom)) {
      cv <- mom[[g]]$cov
      idx <- which(lower.tri(cv, diag = TRUE), arr.ind = TRUE)
      moments[[length(moments) + 1]] <- data.frame(kind = kind, group = g, stat = "cov", row = rownames(cv)[idx[, 1]],
                                                    col = colnames(cv)[idx[, 2]], value = cv[idx])
      if (!is.null(mom[[g]]$mean)) {
        moments[[length(moments) + 1]] <- data.frame(kind = kind, group = g, stat = "mean", row = names(mom[[g]]$mean),
                                                      col = "", value = as.numeric(mom[[g]]$mean))
      }
    }
  }
  ref(paste0("sem_group_", case, "_moments"), do.call(rbind, moments))
  rs <- lavaan::lavInspect(fit, "rsquare")
  ref(paste0("sem_group_", case, "_rsquare"), do.call(rbind, lapply(seq_along(rs), function(g)
    data.frame(group = g, variable = names(rs[[g]]), r2 = as.numeric(rs[[g]])))))
}
# modification indices (every row, lavaan's default sort) and factor scores (groups stacked in group order)
for (case in c("configural", "scalar", "partial")) {
  fit <- sem_group_fits[[case]]
  ref(paste0("sem_group_", case, "_modindices"), suppressWarnings(lavaan::modificationIndices(fit, sort. = FALSE)))
  sc <- lavaan::lavPredict(fit)
  ref(paste0("sem_group_", case, "_predict"), do.call(rbind, lapply(seq_along(sc), function(g)
    data.frame(group = g, case = lavaan::lavInspect(fit, "case.idx")[[g]], unclass(sc[[g]])))))
}
# measurement invariance tests: lavTestLRT on nested models, and the partial model between the configural model with means and the scalar model
lrt_table <- function(...) {
  fits <- list(...)
  tab <- do.call(lavaan::lavTestLRT, c(unname(fits), list(model.names = names(fits))))
  data.frame(model = names(fits), as.data.frame(tab), row.names = NULL, check.names = FALSE)
}
ref("sem_group_lrt_chain", lrt_table(configural = sem_group_fits$configural, metric = sem_group_fits$metric,
                                     scalar = sem_group_fits$scalar, strict = sem_group_fits$strict))
ref("sem_group_lrt_partial", lrt_table(configural_ms = sem_group_fits$configural_ms, partial = sem_group_fits$partial,
                                       scalar = sem_group_fits$scalar))
ref("sem_group_lrt_three", lrt_table(configural = sem_group_fits$three_configural, metric = sem_group_fits$three_metric,
                                     scalar = sem_group_fits$three_scalar))
# what rwf::report_cfa makes of a multi-group fit, and the layers of its diagrams (groups are stacked, not separated)
report_fit <- sem_group_fits$scalar
report_out <- NULL
utils::capture.output(report_out <- suppressMessages(rwf::report_cfa(report_fit)))
ref("sem_group_report_group", report_out$group)
ref("sem_group_report_r_squared", data.frame(row = rownames(report_out$r_squared), report_out$r_squared))
ref("sem_group_report_fit_indices", data.frame(measure = rownames(report_out$fit_indices), value = as.numeric(report_out$fit_indices$fit)))
ref("sem_group_report_parameters", report_out$parameters)
ref("sem_group_report_sample_covariance", data.frame(row = rownames(report_out$sample_covariance), report_out$sample_covariance))
ref("sem_group_report_predict", report_out$predict)
ref("sem_group_report_call", report_out$call)
ref("sem_group_report_modification_indices", report_out$modification_indices)
est_names <- names(report_out$unstandardized_estimates)
ref("sem_group_report_estimate_groups", data.frame(group = est_names,
    matrices = vapply(est_names, function(g) paste(names(report_out$unstandardized_estimates[[g]]), collapse = " "), "")))
ref("sem_group_report_est_lambda_1", data.frame(row = rownames(report_out$unstandardized_estimates[[1]]$lambda), unclass(report_out$unstandardized_estimates[[1]]$lambda)))
ref("sem_group_report_std_nu_2", data.frame(row = rownames(report_out$standardized_estimates[[2]]$nu), unclass(report_out$standardized_estimates[[2]]$nu)))
plots <- suppressMessages(rwf::plot_cfa(report_fit))
ref("sem_group_plot_keys", data.frame(key = names(plots)))
layers <- do.call(rbind, lapply(names(plots)[1:2], function(key) {
  b <- ggplot2::ggplot_build(plots[[key]])
  data.frame(key = key, layer = seq_along(b$data), rows = vapply(b$data, nrow, 1L))
}))
ref("sem_group_plot_layers", layers)
# higher-order factors: single group, and over the two schools (configural, and equal loadings; with equal intercepts the model is not identified)
sem_higher_model <- "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; g =~ visual + textual + speed"
sem_higher_cases <- list(
  single = list(),
  single_stdlv = list(std.lv = TRUE),
  single_ms = list(meanstructure = TRUE),
  groups_metric = list(group = "school", group.equal = "loadings"),
  groups_configural = list(group = "school")
)
for (case in names(sem_higher_cases)) {
  fit <- do.call(lavaan::cfa, c(list(model = sem_higher_model, data = sem_group_data), sem_higher_cases[[case]]))
  ref(paste0("sem_higher_", case, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_higher_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  rs <- lavaan::lavInspect(fit, "rsquare")
  if (!is.list(rs)) rs <- list(rs)
  ref(paste0("sem_higher_", case, "_rsquare"), do.call(rbind, lapply(seq_along(rs), function(g)
    data.frame(group = g, variable = names(rs[[g]]), r2 = as.numeric(rs[[g]])))))
  sc <- lavaan::lavPredict(fit)
  if (!is.list(sc)) sc <- list(sc)
  ref(paste0("sem_higher_", case, "_predict"), do.call(rbind, lapply(seq_along(sc), function(g)
    data.frame(group = g, unclass(sc[[g]])))))
  ref(paste0("sem_higher_", case, "_modindices"), suppressWarnings(lavaan::modificationIndices(fit, sort. = FALSE)))
  est <- lavaan::lavInspect(fit, "est")
  if (is.null(names(est)) || "lambda" %in% names(est)) est <- list(est)
  ref(paste0("sem_higher_", case, "_inspect_names"), data.frame(group = seq_along(est),
      matrices = vapply(est, function(x) paste(names(x), collapse = " "), "")))
  ref(paste0("sem_higher_", case, "_inspect_beta"), data.frame(row = rownames(est[[1]]$beta), unclass(est[[1]]$beta)))
  ref(paste0("sem_higher_", case, "_inspect_psi"), data.frame(row = rownames(est[[1]]$psi), unclass(est[[1]]$psi)))
  ref(paste0("sem_higher_", case, "_inspect_lambda"), data.frame(row = rownames(est[[1]]$lambda), unclass(est[[1]]$lambda)))
}
# rwf's plot_cfa on a higher-order fit (the diagram of g -> visual, textual, speed)
higher_plot_fit <- lavaan::cfa(sem_higher_model, data = sem_group_data)
higher_plots <- suppressMessages(rwf::plot_cfa(higher_plot_fit))
ref("sem_higher_plot_keys", data.frame(key = names(higher_plots)))
ref("sem_higher_plot_layers", do.call(rbind, lapply(names(higher_plots)[1:2], function(key) {
  b <- ggplot2::ggplot_build(higher_plots[[key]])
  data.frame(key = key, layer = seq_along(b$data), rows = vapply(b$data, nrow, 1L))
})))
# simulateData with observed regressions: rwf calls lavaan::simulateData(model, model.type = "cfa", orthogonal = TRUE, return.type = "data.frame");
# data under set.seed, and the population moments lavaan draws from (the exact target of any simulator)
sem_simdata_cases <- list(
  regression = list(model = "y ~ 0.5*x1 + 0.3*x2", model.type = "sem", orthogonal = FALSE),
  regression_cov = list(model = "y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2; y ~~ 0.8*y", model.type = "sem", orthogonal = FALSE),
  mediation = list(model = "m ~ 0.4*x; y ~ 0.3*m + 0.2*x", model.type = "sem", orthogonal = FALSE),
  latent_observed = list(model = "F =~ 1*a1 + 0.8*a2 + 0.6*a3; G =~ 1*b1 + 0.7*b2 + 0.9*b3; G ~ 0.5*F + 0.3*x; y ~ 0.4*G + 0.2*x",
                         model.type = "sem", orthogonal = FALSE),
  intercepts = list(model = "y ~ 0.5*x + 0.2*1; x ~ 0.1*1", model.type = "sem", orthogonal = FALSE),
  cfa_type = list(model = "y ~ 0.5*x1 + 0.3*x2", model.type = "cfa", orthogonal = TRUE),
  cfa_latent = list(model = "F =~ 1*a1 + 0.8*a2 + 0.6*a3; F ~ 0.5*x", model.type = "cfa", orthogonal = TRUE)
)
for (case in names(sem_simdata_cases)) {
  spec <- sem_simdata_cases[[case]]
  set.seed(2026)
  sim <- lavaan::simulateData(model = spec$model, model.type = spec$model.type, orthogonal = spec$orthogonal,
                              return.type = "data.frame", sample.nobs = 200, return.fit = TRUE)
  fit <- attr(sim, "fit")
  attr(sim, "fit") <- NULL
  ref(paste0("sem_simdata_", case, "_data"), sim)
  sigma <- lavaan::lavInspect(fit, "implied")
  cv <- sigma$cov
  mu <- sigma$mean
  idx <- which(lower.tri(cv, diag = TRUE), arr.ind = TRUE)
  ref(paste0("sem_simdata_", case, "_population"), rbind(
    data.frame(stat = "cov", row = rownames(cv)[idx[, 1]], col = colnames(cv)[idx[, 2]], value = cv[idx]),
    if (!is.null(mu)) data.frame(stat = "mean", row = names(mu), col = "", value = as.numeric(mu))))
}
##########################################################################################
# FACTORIAL ANOVA DIFF, ERRORS, BOOTSTRAPS AND PTUKEY (anova_, factorial_ and ptukey_ files)
##########################################################################################
# data of the verification designs: 24 participants, mixed W (3) x B (2) with a two-level within covariate WC,
# a between covariate BC; an unbalanced 3 x 2 between design; a 2 x 2 within design
set.seed(4242)
anova_n <- 24
anova_mix <- expand.grid(id = 1:anova_n, W = c("w1", "w2", "w3"))
anova_mix$B <- ifelse(anova_mix$id <= 12, "b1", "b2")
anova_bc <- sample(c("c1", "c2", "c3"), anova_n, TRUE)
anova_mix$BC <- anova_bc[anova_mix$id]
anova_mix$WC <- as.character(factor(sample(c("k1", "k2"), nrow(anova_mix), TRUE)))
anova_mixed <- merge(anova_mix[, c("id", "W", "B", "BC")], data.frame(WC = c("k1", "k2")))
anova_subject <- rnorm(anova_n)[anova_mixed$id]
anova_mixed$DV <- round(5 + anova_subject + 0.5 * (anova_mixed$W == "w2") +
  1 * (anova_mixed$W == "w3") * (anova_mixed$B == "b2") + 0.4 * (anova_mixed$WC == "k2") +
  rnorm(nrow(anova_mixed)), 3)
anova_nb <- c(5, 9, 7, 6, 11, 8)
anova_bt <- expand.grid(A = c("a1", "a2", "a3"), B = c("b1", "b2"))
anova_unb <- anova_bt[rep(1:6, anova_nb), ]
anova_unb$id <- seq_len(nrow(anova_unb))
anova_unb$DV <- round(rnorm(nrow(anova_unb), 10 + as.integer(anova_unb$A) +
  (anova_unb$B == "b2") * as.integer(anova_unb$A) * 0.5, 2), 3)
anova_within <- expand.grid(id = 1:20, W1 = c("x1", "x2"), W2 = c("y1", "y2"))
anova_within$DV <- round(rnorm(20)[anova_within$id] + 0.5 * (anova_within$W1 == "x2") +
  0.3 * (anova_within$W2 == "y2") * (anova_within$W1 == "x2") + rnorm(nrow(anova_within)), 3)
ref("anova_mixed_data", anova_mixed)
ref("anova_unbalanced_data", anova_unb)
ref("anova_within_data", anova_within)
anova_run <- function(...) suppressMessages(suppressWarnings(report_factorial_anova(...)))
# diff names a within covariate: rwf finishes (the difference scores are analysed)
anova_diff_cases <- list(
  wcov = list(within = "W", within_covariates = "WC", diff = "WC"),
  wcov_reverse = list(within = "W", within_covariates = "WC", diff = "WC", reverse_diff = TRUE),
  wcov_between = list(within = "W", between = "B", within_covariates = "WC", diff = "WC"),
  wcov_between_reverse = list(within = "W", between = "B", within_covariates = "WC", diff = "WC", reverse_diff = TRUE)
)
for (case in names(anova_diff_cases)) {
  result <- do.call(anova_run, c(list(df = anova_mixed, wid = "id", dv = "DV"), anova_diff_cases[[case]]))
  ref(paste0("anova_diff_", case, "_omnibus"), result$omnibus)
  ref(paste0("anova_diff_", case, "_effect_size"), result$omnibus_effect_size)
  ref(paste0("anova_diff_", case, "_post_hoc"), result$post_hoc)
}
# a participant who lacks one covariate level in one within cell: R carries on
anova_lacking <- anova_mixed[!(anova_mixed$id == 3 & anova_mixed$WC == "k2" & anova_mixed$W == "w2"), ]
ref("anova_lacking_data", anova_lacking)
result <- anova_run(df = anova_lacking, wid = "id", dv = "DV", within = "W", within_covariates = "WC")
ref("anova_lacking_omnibus", result$omnibus)
ref("anova_lacking_effect_size", result$omnibus_effect_size)
ref("anova_lacking_post_hoc", result$post_hoc)
# data of designs where rwf stops; anova_error_messages: in "FACTORIAL ANOVA WITH diff, within_full AND NUMERIC
# COVARIATES" at the end, since rwf's report_factorial_anova() of 22/12
anova_unb_balanced <- anova_unb[anova_unb$id %in% unlist(lapply(split(anova_unb$id, paste(anova_unb$A, anova_unb$B)),
                                                                function(i) i[1:5])), ]
ref("anova_balanced_data", anova_unb_balanced)
anova_one_level <- anova_mixed[!(anova_mixed$id == 3 & anova_mixed$WC == "k2"), ]
ref("anova_onelevel_data", anova_one_level)
# type 1 on an unbalanced between design finishes (ez's aov strata)
result <- anova_run(df = anova_unb, wid = "id", dv = "DV", between = c("A", "B"), type = 1, white.adjust = FALSE)
ref("anova_type1_unbalanced_omnibus", result$omnibus)
# bootstrap intervals: R's sample.int(n, replace = TRUE), one resample after the other, two seeds
for (seed in c(1, 123)) {
  set.seed(seed)
  ref(paste0("anova_boot_kruskal_seed", seed),
      compute_kruskal_wallis_test(formula = bp_before ~ agegrp, df = df_blood_pressure, ci = TRUE, nboot = 300))
  set.seed(seed)
  ref(paste0("anova_boot_friedman_seed", seed),
      compute_friedman_test(uptake ~ conc | Plant, df = df_co2, ci = TRUE, nboot = 300))
}
# ptukey: nmeans 2 to 50, df 2 to 1e5 and Inf, q from tiny to the far tail, both tails (17 digits, as text)
ptukey_grid <- expand.grid(nmeans = c(2, 3, 4, 7, 10, 20, 50),
                           df = c(2, 2.5, 3, 5, 10, 30, 100, 101, 154, 230, 250, 500, 801, 2000, 3685, 4345, 5001,
                                  8122, 8713, 1e4, 14979, 15297, 24999, 25000, 25001, 1e5, Inf),
                           q = c(1e-6, 0.01, 0.3, 1, 2, 3, 3.5, 5, 8, 12, 25, 60), nranges = 1)
ptukey_ranges <- expand.grid(nmeans = c(3, 10), df = c(5, 50, Inf), q = c(0.5, 2, 4, 8), nranges = c(2, 3, 6))
ptukey_grid <- rbind(ptukey_grid, ptukey_ranges)
ptukey_grid <- ptukey_grid[rep(seq_len(nrow(ptukey_grid)), 2), ]
ptukey_grid$lower_tail <- rep(c(TRUE, FALSE), each = nrow(ptukey_grid) / 2)
ptukey_p <- mapply(function(q, n, d, rr, lt) ptukey(q, n, d, rr, lower.tail = lt),
                   ptukey_grid$q, ptukey_grid$nmeans, ptukey_grid$df, ptukey_grid$nranges, ptukey_grid$lower_tail)
ptukey_grid$df <- ifelse(is.infinite(ptukey_grid$df), "Inf", format(ptukey_grid$df, digits = 15, trim = TRUE))
ptukey_grid$p <- sprintf("%.17g", ptukey_p)
ref("ptukey_grid", ptukey_grid)
##########################################################################################
# R RANDOM LONG RUNS (1e5 draws and more: the bulk paths of src/pwf/_r_random.py; tests/test_r_random.py)
##########################################################################################
# Every case: set.seed(seed, kind), one call, then every `step`-th value and the whole .Random.seed
# afterwards (it shows that no uniform was taken too many or too few). Cases are named
# r_random_long_<kind>_<what>_s<seed>; tests/test_r_random.py repeats the same calls.
r_long_digits <- function(x) data.frame(value = format(x, digits = 17, scientific = FALSE, trim = TRUE))
r_long_w <- function(n) as.numeric((seq_len(n) * 7919) %% 13)  # zeros and many ties, no random numbers needed
r_long_cases <- list(
  runif = list(step = 61, f = function() runif(1e5)),
  rnorm = list(step = 61, f = function() rnorm(1e5)),
  runif3m = list(step = 1009, once = TRUE, f = function() runif(3e6)),
  rnorm22m = list(step = 1009, once = TRUE, f = function() rnorm(2.2e6)),
  rep10 = list(step = 31, f = function() sample.int(10, 1e5, replace = TRUE)),
  rep1 = list(step = 31, once = TRUE, f = function() sample.int(1, 1e5, replace = TRUE)),
  rep1000 = list(step = 31, f = function() sample.int(1000, 1e5, replace = TRUE)),
  rep1024 = list(step = 31, f = function() sample.int(1024, 1e5, replace = TRUE)),
  rep1025 = list(step = 31, f = function() sample.int(1025, 1e5, replace = TRUE)),
  rep65537 = list(step = 31, f = function() sample.int(65537, 1e5, replace = TRUE)),
  rep1e9 = list(step = 31, f = function() sample.int(1e9, 1e5, replace = TRUE)),
  rep5e9 = list(step = 31, f = function() sample.int(5e9, 1e5, replace = TRUE)),
  rep2p40 = list(step = 31, f = function() sample.int(2^40 + 3, 1e5, replace = TRUE)),
  rep4e15 = list(step = 31, once = TRUE, f = function() sample.int(4e15, 1e5, replace = TRUE)),
  perm1e5 = list(step = 31, f = function() sample.int(1e5)),
  perm2000 = list(step = 1, f = function() sample.int(2000)),
  part1e5 = list(step = 31, f = function() sample.int(1e5, 3e4)),
  part33 = list(step = 1, f = function() sample.int(33, 20)),
  hash1.2e7 = list(step = 31, f = function() sample.int(1.2e7, 1e5)),
  hash5e9 = list(step = 31, f = function() sample.int(5e9, 1e5)),
  hash_dups = list(step = 31, once = TRUE, f = function() sample.int(1.0000001e7, 3e5)),
  probrep50 = list(step = 31, f = function() sample.int(50, 1e5, replace = TRUE, prob = r_long_w(50))),
  probrep199 = list(step = 31, f = function() sample.int(199, 1e5, replace = TRUE, prob = r_long_w(199))),
  walker1000 = list(step = 31, f = function() sample.int(1000, 1e5, replace = TRUE, prob = r_long_w(1000))),
  walker1025 = list(step = 31, f = function() sample.int(1025, 1e5, replace = TRUE, prob = r_long_w(1025))),
  probnorep300 = list(step = 1, f = function() sample.int(300, 276, prob = r_long_w(300))),
  probnorep2000 = list(step = 1, once = TRUE, f = function() sample.int(2000, 1846, prob = r_long_w(2000)))
)
r_long_runs <- list(list("mt", "Mersenne-Twister", 1), list("mt", "Mersenne-Twister", 42),
                    list("mt", "Mersenne-Twister", -7), list("lec", "L'Ecuyer-CMRG", 123),
                    list("lec", "L'Ecuyer-CMRG", -5))
r_long_first <- c(mt = 1, lec = 123)  # the seeds that also get the "once" cases
for (run in r_long_runs) {
  for (case in names(r_long_cases)) {
    spec <- r_long_cases[[case]]
    if (isTRUE(spec$once) && run[[3]] != r_long_first[[run[[1]]]]) next
    set.seed(run[[3]], kind = run[[2]], normal.kind = "Inversion", sample.kind = "Rejection")
    x <- spec$f()
    idx <- seq(1, length(x), by = spec$step)
    name <- paste0("r_random_long_", run[[1]], "_", case, "_s", gsub("-", "m", as.character(run[[3]])))
    ref(name, if (is.double(x) && !all(x == floor(x))) r_long_digits(x[idx]) else data.frame(value = x[idx]))
    ref(paste0(name, "_seed"), data.frame(value = .Random.seed))
  }
}
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
##########################################################################################
# CFA ORDINAL REVIEW (residual covariance, modification indices of other models, report shapes)
##########################################################################################
rv_items <- c(paste0("E", 1:5), paste0("N", 1:5))
rv_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))[, rv_items]
rv_two <- "E =~ E1 + E2 + E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5"
rv_cases <- list(
  rc = list(model = paste0(rv_two, "; E1 ~~ E2"), data = rv_df, args = list()),
  rc_theta = list(model = paste0(rv_two, "; E1 ~~ E2"), data = rv_df, args = list(parameterization = "theta")),
  fixed = list(model = "E =~ E1 + 0.5*E2 + E3 + E4; N =~ N1 + N2 + N3", data = rv_df, args = list()),
  theta = list(model = "E =~ E1 + E2 + E3 + E4; N =~ N1 + N2 + N3", data = rv_df, args = list(parameterization = "theta")),
  stdlv = list(model = "E =~ E1 + E2 + E3 + E4; N =~ N1 + N2 + N3", data = rv_df, args = list(std.lv = TRUE)),
  ulsmv = list(model = rv_two, data = rv_df, args = list(estimator = "ULSMV")),
  zero_based = list(model = "F =~ E1 + E2 + E3 + E4", data = data.frame(lapply(rv_df[, 1:4], function(x) x - 1)), args = list()),
  binary = list(model = "F =~ E1 + E2 + E3 + E4", data = data.frame(lapply(rv_df[, 1:4], function(x) as.integer(x > 3))), args = list()))
rv_shapes <- NULL
for (case in names(rv_cases)) {
  spec <- rv_cases[[case]]
  fit <- do.call(lavaan::cfa, c(list(spec$model, data = spec$data, ordered = TRUE), spec$args))
  rep <- report_cfa(fit)
  ref(paste0("cfa_review_", case, "_data"), spec$data)
  ref(paste0("cfa_review_", case, "_parameters"), rep$parameters)
  ref(paste0("cfa_review_", case, "_mi"), rep$modification_indices)
  ref(paste0("cfa_review_", case, "_predict"), rep$predict)
  ref(paste0("cfa_review_", case, "_fit_names"), data.frame(name = rownames(rep$fit_indices), value = rep$fit_indices$fit))
  ref(paste0("cfa_review_", case, "_std_theta"), data.frame(row = rownames(rep$standardized_estimates$theta), unclass(rep$standardized_estimates$theta), check.names = FALSE))
  rv_shapes <- rbind(rv_shapes, data.frame(case = case, parameters = nrow(rep$parameters), mi = nrow(rep$modification_indices),
                                           fit = nrow(rep$fit_indices), predict_cols = ncol(rep$predict)))
}
ref("cfa_review_shapes", rv_shapes)
##########################################################################################
# SEM LATENT MEAN OPTIMUM 2 (data far from 0, equal intercepts, a model with regressions)
##########################################################################################
sem_latmean_data <- lavaan::HolzingerSwineford1939[, paste0("x", 1:9)]
sem_latmean_base <- "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9"
sem_latmean_far <- sem_latmean_data
sem_latmean_far[] <- sem_latmean_far + 20
ref("sem_latmean_far_data", sem_latmean_far)
sem_latmean_three <- paste(sem_latmean_base, "x1 ~ 0*1; x4 ~ 0*1; x7 ~ 0*1; visual ~ 1; textual ~ 1; speed ~ 1", sep = "; ")
sem_latmean2_cases <- list(
  far = list(model = sem_latmean_three, data = "sem_latmean_far"),
  sameint = list(model = paste(sem_latmean_three, "x2 ~ a*1; x3 ~ a*1", sep = "; "), data = "sem_latmean_data")
)
for (case in names(sem_latmean2_cases)) {
  spec <- sem_latmean2_cases[[case]]
  fit <- lavaan::cfa(spec$model, data = get(spec$data))
  ref(paste0("sem_latmean2_", case, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_latmean2_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
sem_latmean_pd <- paste("ind60 =~ x1 + x2 + x3; dem60 =~ y1 + y2 + y3 + y4; dem65 =~ y5 + y6 + y7 + y8;",
                        "dem60 ~ ind60; dem65 ~ ind60 + dem60; x1 ~ 0*1; y1 ~ 0*1; y5 ~ 0*1;",
                        "ind60 ~ 1; dem60 ~ 1; dem65 ~ 1")
ref("sem_latmean_pd_data", lavaan::PoliticalDemocracy)
sem_latmean_pd_fit <- lavaan::sem(sem_latmean_pd, data = lavaan::PoliticalDemocracy)
ref("sem_latmean2_pd_parameters", lavaan::parameterEstimates(sem_latmean_pd_fit, standardized = TRUE))
fm <- lavaan::fitMeasures(sem_latmean_pd_fit)
ref("sem_latmean2_pd_fit", data.frame(measure = names(fm), value = as.numeric(fm)))
##########################################################################################
# SEM RUNAWAY OPTIMUM (lavaan's optim.attempts = 4 retry a fit whose residual variance ran away)
##########################################################################################
# BFGS from lavaan's starting values runs away (N1 ~~ N1 to -1400, chisq 902.91); lavaan's nlminb
# reaches chisq 894.53 with both latent variances negative, and with meanstructure only at its 4th
# attempt (start = "simple", optim.parscale = "standardized").
sem_runaway_data <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))
sem_runaway_model <- "E =~ E1 + a*E2 + a*E3 + E4; N =~ N1 + b*N2 + b*N3 + N4"
for (case in c("labels", "labels_ms")) {
  fit <- suppressWarnings(lavaan::cfa(sem_runaway_model, data = sem_runaway_data,
                                      meanstructure = case == "labels_ms"))
  ref(paste0("sem_runaway_", case, "_parameters"),
      lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_runaway_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
# one label on three loadings: lavaan's BFGS attempts 1-3 run away too (E1 ~~ E1 to -17), its 4th
# reaches chisq 504.81 (E ~~ E negative) in lavaan's metric (the label starts at its rows' mean)
fit <- suppressWarnings(lavaan::cfa("E =~ E1 + a*E2 + a*E3 + a*E4", data = sem_runaway_data))
ref("sem_runaway_three_parameters", lavaan::parameterEstimates(fit, standardized = TRUE))
fm <- lavaan::fitMeasures(fit)
ref("sem_runaway_three_fit", data.frame(measure = names(fm), value = as.numeric(fm)))
# no attempt is usable when the optimum itself runs away (N1 ~~ N1 far below 0): lavaan reports its
# last attempt, pwf its candidate search. std.lv = TRUE (a ridge: the N loadings and N1 ~~ N1 end
# anywhere along it), and fixed loadings with free latent means (pwf's consistent mean start)
sem_runaway_last <- list(
  stdlv = list(model = sem_runaway_model, std.lv = TRUE),
  latmeans = list(model = paste("E =~ -0.98*E1 + a*E2 + a*E3 + E4; N =~ 38*N1 + b*N2 + b*N3 + N4;",
                                "E ~~ 1*E; N ~~ 1*N; E ~ 1; N ~ 1; E1 ~ 0*1; N1 ~ 0*1"),
                  std.lv = FALSE))
for (case in names(sem_runaway_last)) {
  fit <- suppressWarnings(lavaan::cfa(sem_runaway_last[[case]]$model, data = sem_runaway_data,
                                      std.lv = sem_runaway_last[[case]]$std.lv))
  ref(paste0("sem_runaway_", case, "_parameters"),
      lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_runaway_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
##########################################################################################
# SEM FIML DF ZERO (the robust FIML measures of saturated models; the data file is fixed, not generated)
##########################################################################################
sem_fiml_df0_data <- read.csv(file.path(out_dir, "sem_fiml_df0_data.csv"))
sem_fiml_df0_models <- list(one = "visual =~ x1 + x2 + x3", mimic = "visual =~ x1 + x2 + x3; visual ~ z1",
                            path = "x1 ~ z1 + z2; x2 ~ x1")
for (case in names(sem_fiml_df0_models)) {
  for (fixed_x in c(TRUE, FALSE)) {
    fit <- lavaan::sem(sem_fiml_df0_models[[case]], data = sem_fiml_df0_data, missing = "ml", fixed.x = fixed_x)
    fm <- lavaan::fitMeasures(fit)
    ref(paste0("sem_fiml_df0_", case, "_", fixed_x, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  }
}
##########################################################################################
# FACTOR SCORES (psych::factor.scores and the scores argument of psych::fa)
##########################################################################################
# One file per case and method, long format: part ("scores", "weights", "r_scores", "R2"), row, one column per
# factor. The loadings and Phi are written too, so that pwf scores with psych's own loadings.
set.seed(1)  # psych::fa starts oblimin from random rotations
fs_items <- c(paste0("E", 1:5), paste0("N", 1:5))
fs_x <- read.csv(file.path(out_dir, "lavaan_data.csv"))[1:100, fs_items]
ref("factor_scores_data", fs_x)
fs_x_na <- fs_x
fs_x_na[cbind(c(2, 9, 17, 30, 31, 55, 80, 80), c(1, 3, 3, 6, 10, 2, 5, 7))] <- NA
ref("factor_scores_data_na", fs_x_na)
fs_orth <- suppressWarnings(psych::fa(fs_x, nfactors = 2, rotate = "varimax", fm = "minres"))
fs_obl <- suppressWarnings(psych::fa(fs_x, nfactors = 2, rotate = "oblimin", fm = "minres"))
fs_one <- suppressWarnings(psych::fa(fs_x, nfactors = 1, fm = "minres"))
ref("factor_scores_loadings_orth", data.frame(item = fs_items, unclass(fs_orth$loadings)))
ref("factor_scores_loadings_obl", data.frame(item = fs_items, unclass(fs_obl$loadings)))
ref("factor_scores_phi_obl", data.frame(unclass(fs_obl$Phi)))
fs_methods <- c("Thurstone", "regression", "tenBerge", "Anderson", "Bartlett", "Harman", "components")
fs_long <- function(res) {
  part <- function(name, m) {
    m <- as.matrix(m)
    colnames(m) <- paste0("F", seq_len(ncol(m)))
    data.frame(part = name, row = seq_len(nrow(m)), unclass(m), check.names = FALSE, row.names = NULL)
  }
  out <- list()
  if (!is.null(res$scores)) out$scores <- part("scores", res$scores)
  out$weights <- part("weights", res$weights)
  out$r_scores <- part("r_scores", res$r.scores)
  out$R2 <- part("R2", matrix(res$R2, nrow = 1))
  do.call(rbind, out)
}
# psych cannot score the method "components" from a data frame (x %*% w), so x goes in as a matrix
fs_case <- function(case, x, f, Phi = NULL, ...) {
  for (m in fs_methods) {
    res <- tryCatch(suppressWarnings(suppressMessages(psych::factor.scores(as.matrix(x), f, Phi = Phi, method = m, ...))),
                    error = function(e) NULL)
    if (!is.null(res)) ref(paste0("factor_scores_", case, "_", m), fs_long(res))
  }
}
fs_phi <- fs_obl$Phi
fs_cor <- cor(fs_x)
fs_case("orth", fs_x, unclass(fs_orth$loadings))
fs_case("obl", fs_x, unclass(fs_obl$loadings), fs_phi)
fs_case("obl_nophi", fs_x, unclass(fs_obl$loadings))
fs_case("one", fs_x, unclass(fs_one$loadings))
fs_case("na_none", fs_x_na, unclass(fs_obl$loadings), fs_phi)
fs_case("na_median", fs_x_na, unclass(fs_obl$loadings), fs_phi, missing = TRUE, impute = "median")
fs_case("na_mean", fs_x_na, unclass(fs_obl$loadings), fs_phi, missing = TRUE, impute = "mean")
fs_case("na_mean_nomissing", fs_x_na, unclass(fs_obl$loadings), fs_phi, missing = FALSE, impute = "mean")
fs_case("na_none_missing", fs_x_na, unclass(fs_obl$loadings), fs_phi, missing = TRUE, impute = "none")
fs_case("complete_median", fs_x, unclass(fs_obl$loadings), fs_phi, missing = TRUE, impute = "median")
fs_case("cor_orth", fs_cor, unclass(fs_orth$loadings))
fs_case("cor_obl", fs_cor, unclass(fs_obl$loadings), fs_phi)
fs_case("grice", fs_x, unclass(fs_obl$loadings), fs_phi, Grice = TRUE)
fs_rho <- cor(fs_x_na, use = "complete.obs")
fs_case("rho", fs_x, unclass(fs_obl$loadings), fs_phi, rho = fs_rho)
ref("factor_scores_rho", data.frame(unclass(fs_rho)))
# a singular correlation matrix: a duplicated item
fs_dup <- cbind(fs_x, E1b = fs_x$E1)
fs_dup_f <- rbind(unclass(fs_obl$loadings), unclass(fs_obl$loadings)[1, , drop = FALSE])
ref("factor_scores_dup_data", fs_dup)
ref("factor_scores_dup_loadings", data.frame(unclass(fs_dup_f)))
fs_case("singular", fs_dup, fs_dup_f, fs_phi)
# the default method of factor.scores (its vector of methods, which means tenBerge)
fs_default <- suppressWarnings(psych::factor.scores(as.matrix(fs_x), unclass(fs_obl$loadings), Phi = fs_phi))
ref("factor_scores_default", fs_long(fs_default))
# psych::fa(scores = <method>) on two data sets, as matrices (a data frame stops at scores = "components"):
# the loadings and Phi, and the weights, scores and R2.scores that fa keeps
fs_x2 <- fs_x_na[, 1:5]
fs_fa_cases <- list(
  two_obl = list(data = fs_x, args = list(nfactors = 2, rotate = "oblimin")),
  two_obl_oblique = list(data = fs_x, args = list(nfactors = 2, rotate = "oblimin", oblique.scores = TRUE)),
  two_varimax = list(data = fs_x, args = list(nfactors = 2, rotate = "varimax")),
  one_na = list(data = fs_x2, args = list(nfactors = 1, missing = TRUE)),
  one_na_mean = list(data = fs_x2, args = list(nfactors = 1, missing = TRUE, impute = "mean")),
  one_na_nomissing = list(data = fs_x2, args = list(nfactors = 1)))
for (case in names(fs_fa_cases)) {
  spec <- fs_fa_cases[[case]]
  for (m in c(fs_methods, "none")) {
    model <- tryCatch(suppressWarnings(suppressMessages(do.call(psych::fa, c(list(as.matrix(spec$data), scores = m), spec$args)))),
                      error = function(e) NULL)
    if (is.null(model)) next
    long <- list()
    part <- function(name, mat) {
      mat <- as.matrix(mat)
      colnames(mat) <- paste0("F", seq_len(ncol(mat)))
      data.frame(part = name, row = seq_len(nrow(mat)), unclass(mat), check.names = FALSE, row.names = NULL)
    }
    if (!is.null(model$scores)) long$scores <- part("scores", model$scores)
    if (!is.null(model$weights)) long$weights <- part("weights", model$weights)
    long$R2 <- part("R2", matrix(rep_len(model$R2.scores, ncol(model$loadings)), nrow = 1))
    long$loadings <- part("loadings", unclass(model$loadings))
    if (!is.null(model$Phi)) long$phi <- part("phi", unclass(model$Phi))
    ref(paste0("factor_scores_fa_", case, "_", m), do.call(rbind, long))
  }
}
ref("factor_scores_fa_data_one", fs_x2)
##########################################################################################
# SEM CONSTRAINT COMBINATIONS (simple bounds, non-simple inequalities, linear and non-linear equalities)
##########################################################################################
sem_combo_data <- lavaan::HolzingerSwineford1939[, paste0("x", 1:6)]
sem_combo_base <- "visual =~ x1 + a*x2 + b*x3; textual =~ x4 + c*x5 + e*x6; "
sem_combo_cases <- list(
  simple_active = "a < 0.5",
  simple_inactive = "a < 5",
  nonsimple_active = "a > b",
  nonsimple_inactive = "a < b + 5",
  lineq_simple_act = "a == b; a < 0.4",
  lineq_simple_inact = "a == b; a < 5",
  lineq_simple_act2 = "c == e; c > 1.2",
  nleq_simple_act = "a == b*c; e > 1.1",
  nleq_simple_inact = "a == b*c; e > 0.1",
  nleq_simple_act2 = "a == b*c; b > 0.7",
  nonsimple_simple = "b > a; e > 1.1",
  nonsimple_lineq = "b > a; c == e",
  nonsimple_nleq = "b > a; a == c*e",
  nonsimple_simple_lineq = "b > a; e > 1.1; c == e",
  two_simple = "a < 0.5; e > 1.1",
  two_simple_nleq = "a < 0.5; e > 1.1; b == c*c"
)
for (case in names(sem_combo_cases)) {
  fit <- suppressWarnings(lavaan::cfa(paste0(sem_combo_base, sem_combo_cases[[case]]), data = sem_combo_data))
  ref(paste0("sem_combo_", case, "_parameters"), lavaan::parameterEstimates(fit))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_combo_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
# the same on incomplete data and with random predictors
sem_combo_fiml_data <- read.csv(file.path(out_dir, "lavaan_fiml_data.csv"))
fit <- suppressWarnings(lavaan::cfa(paste("E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + N2 + N3 + N4 + N5;",
                                          "a == b; a < 0.1"), data = sem_combo_fiml_data, missing = "ml"))
ref("sem_combo_fiml_eq_ineq_parameters", lavaan::parameterEstimates(fit))
fm <- lavaan::fitMeasures(fit)
ref("sem_combo_fiml_eq_ineq_fit", data.frame(measure = names(fm), value = as.numeric(fm)))
##########################################################################################
# SEM CONSTRAINTS 2 (<= and >=, := and .pN. names in constraints, df and AIC next to simple bounds,
# p values on bounds, modification indices of constrained models)
##########################################################################################
# one CSV per kind, a case column; the 4 groups of variables: labelled (hb), a shared label (sh),
# unlabelled (un), and incomplete data (fiml, with missing = "ml")
sem_con2_models <- c(
  hb = "visual =~ x1 + a*x2 + b*x3; textual =~ x4 + c*x5 + e*x6; ",
  sh = "visual =~ x1 + a*x2 + a*x3; textual =~ x4 + c*x5 + e*x6; ",
  un = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; ",
  fiml = "E =~ E1 + a*E2 + b*E3 + E4 + E5; N =~ N1 + c*N2 + e*N3 + N4 + N5; "
)
sem_con2_cases <- list(
  le = c("hb", "a <= 0.5"),
  ge_ab = c("hb", "a >= b"),
  le_ge = c("hb", "a <= b; e >= 1.1"),
  def_ineq_inactive = c("hb", "ab := a*b; ab < 0.5"),
  def_eq = c("hb", "ab := a*b; ab == 0.5"),
  def_linear_eq = c("hb", "d := a - b; d == 0"),
  nleq_bound = c("hb", "a == b*c; e > 0.1"),
  two_nleq_bound = c("hb", "a == b*b; e == c*c; a < 0.5"),
  lineq_nleq_bound = c("hb", "a == b; e == c*c; a < 0.5"),
  shared_nleq_bound = c("sh", "e == c*c; a < 0.5"),
  shared_bound = c("sh", "a < 0.5"),
  pinned = c("hb", "a == b; e == c*c; e > c"),
  box_lineq = c("hb", "a == b; a < 0.5"),
  box_nonsimple = c("hb", "a == b; c > e; e > 1.1"),
  plabel_eq = c("un", ".p2. == .p3."),
  plabel_bound = c("un", ".p2. < 0.5"),
  plabel_nonsimple = c("un", ".p2. > .p3."),
  fiml_lineq_nleq = c("fiml", "e == c*c; a == b; a < 0.1"),
  fiml_nleq_bound = c("fiml", "a == b*c; e > 0.1"),
  # a simple bound needs the label on the left and a number on the right (lavaan keeps 0.5 >= a)
  bound_on_left = c("hb", "0.5 >= a"),
  bound_sqrt = c("hb", "a < sqrt(0.25)")
)
sem_con2_data <- list(hs = utils::read.csv(file.path(out_dir, "sem_constraints_data.csv")),
                      fiml = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")))
sem_con2_pe <- sem_con2_fit <- sem_con2_mi <- list()
for (case in names(sem_con2_cases)) {
  group <- sem_con2_cases[[case]][1]
  fit <- suppressWarnings(lavaan::cfa(paste0(sem_con2_models[[group]], sem_con2_cases[[case]][2]),
                                      data = sem_con2_data[[if (group == "fiml") "fiml" else "hs"]],
                                      missing = if (group == "fiml") "ml" else "listwise"))
  pe <- lavaan::parameterEstimates(fit, standardized = TRUE, remove.eq = FALSE, remove.ineq = FALSE)
  if (is.null(pe$label)) pe$label <- ""
  sem_con2_pe[[case]] <- data.frame(case = case, row = as.integer(rownames(pe)),
                                    pe[, c("lhs", "op", "rhs", "label", "est", "se", "z", "pvalue",
                                           "ci.lower", "ci.upper", "std.lv", "std.all")])
  fm <- lavaan::fitMeasures(fit)
  sem_con2_fit[[case]] <- data.frame(case = case, measure = names(fm), value = as.numeric(fm))
  mi <- suppressWarnings(lavaan::modindices(fit))
  sem_con2_mi[[case]] <- data.frame(case = case,
                                    mi[, c("lhs", "op", "rhs", "mi", "epc", "sepc.lv", "sepc.all")])
}
ref("sem_constraints2_parameters", do.call(rbind, sem_con2_pe))
ref("sem_constraints2_fit", do.call(rbind, sem_con2_fit))
ref("sem_constraints2_mi", do.call(rbind, sem_con2_mi))

##########################################################################################
# GPA ROTATIONS (target, pst, bifactor, biquartimin, varimin, cluster; psych::fa(rotate = ...); src/pwf/_gparotation.py)
##########################################################################################
# Unrotated minres loadings of two data sets (psych::bfi items 1:25 and Harman74, 2 to 4 factors), rotated with GPArotation
# and psych functions: every file gparotation_<criterion>.csv is long: case, block (loadings, th, phi, summary), row, V1..V4.
# summary: V1 = f (last row of Table), V2 = iterations, V3 = convergence, V4 = rows of Table. gparotation_input.csv holds
# the unrotated loadings, the targets and the weights; gparotation_fa_<rotate>_<n.rotations>.csv the psych::fa results.
# TargetT and TargetQ write gparotation_fa_TargetT_upper_<n>.csv and
# gparotation_fa_TargetQ_upper_<n>.csv: on Windows these names would otherwise clash with
# targetT's and targetQ's.
# psych must be attached (not only loaded): psych::bifactor and biquartimin call GPArotation with method "bimin", and
# GPArotation finds vgQ.bimin only on the search path.
suppressPackageStartupMessages(library(psych))
gp_pad <- function(m, width = 4) {
  m <- unclass(as.matrix(m)); dimnames(m) <- NULL
  out <- matrix(NA_real_, nrow(m), width); out[, seq_len(ncol(m))] <- m
  colnames(out) <- paste0("V", seq_len(width)); out
}
gp_block <- function(case, block, m) {
  if (is.null(m)) return(NULL)
  data.frame(case = case, block = block, row = seq_len(nrow(as.matrix(m))), gp_pad(m), stringsAsFactors = FALSE)
}
gp_summary <- function(case, res) {
  tab <- res$Table
  gp_block(case, "summary", matrix(c(tab[nrow(tab), 2], tab[nrow(tab), 1], as.numeric(res$convergence), nrow(tab)), 1))
}
gp_pack <- function(case, res) {
  rbind(gp_block(case, "loadings", res$loadings), gp_block(case, "th", res$Th), gp_block(case, "phi", res$Phi),
        gp_summary(case, res))
}
gp_data <- list(bfi = cor(psych::bfi[, 1:25], use = "pairwise"), har = cov2cor(datasets::Harman74.cor$cov))
gp_n <- c(bfi = 2000, har = 145)
gp_cases <- list()
gp_input <- NULL
for (ds in names(gp_data)) for (k in 2:4) {
  case <- paste0(ds, "_", k)
  u <- unclass(psych::fa(gp_data[[ds]], k, n.obs = gp_n[[ds]], rotate = "none", fm = "minres")$loadings)
  main <- max.col(abs(stats::varimax(u)$loadings), ties.method = "first")
  hit <- outer(seq_len(nrow(u)), seq_len(k), function(i, j) main[i] == j)
  tgt_part <- ifelse(hit, NA_real_, 0)
  tgt_full <- ifelse(hit, 1, 0)
  w <- ifelse(hit, 0, 1)
  set.seed(100 + k)
  start <- qr.Q(qr(matrix(rnorm(k^2), k, k)))
  gp_cases[[case]] <- list(u = u, tgt_part = tgt_part, tgt_full = tgt_full, w = w, pst_target = matrix(0, nrow(u), k), start = start)
  gp_input <- rbind(gp_input, gp_block(case, "unrotated", u), gp_block(case, "target_partial", tgt_part),
                    gp_block(case, "target_full", tgt_full), gp_block(case, "w", w), gp_block(case, "start", start))
}
ref("gparotation_input", gp_input)
gp_run <- list(
  targetT = function(g) GPArotation::targetT(g$u, Target = g$tgt_part),
  targetQ = function(g) GPArotation::targetQ(g$u, Target = g$tgt_part),
  targetT_full = function(g) GPArotation::targetT(g$u, Target = g$tgt_full),
  targetQ_full = function(g) GPArotation::targetQ(g$u, Target = g$tgt_full),
  pstT = function(g) GPArotation::pstT(g$u, W = g$w, Target = g$pst_target),
  pstQ = function(g) GPArotation::pstQ(g$u, W = g$w, Target = g$pst_target),
  bifactorT = function(g) GPArotation::bifactorT(g$u),
  bifactorQ = function(g) GPArotation::bifactorQ(g$u),
  psych_bifactor = function(g) psych::bifactor(g$u),
  psych_biquartimin = function(g) psych::biquartimin(g$u),
  psych_varimin = function(g) psych::varimin(g$u),
  gpa_varimin = function(g) GPArotation::varimin(g$u),
  psych_TargetQ = function(g) psych::TargetQ(g$u, Target = list(g$tgt_full)),
  targetT_normalize = function(g) GPArotation::targetT(g$u, Target = g$tgt_part, normalize = TRUE),
  targetQ_normalize = function(g) GPArotation::targetQ(g$u, Target = g$tgt_part, normalize = TRUE),
  bifactorQ_normalize = function(g) GPArotation::bifactorQ(g$u, normalize = TRUE),
  pstT_normalize = function(g) GPArotation::pstT(g$u, W = g$w, Target = g$pst_target, normalize = TRUE),
  targetT_start = function(g) GPArotation::targetT(g$u, Tmat = g$start, Target = g$tgt_part),
  targetQ_start = function(g) GPArotation::targetQ(g$u, Tmat = g$start, Target = g$tgt_part),
  bifactorT_start = function(g) GPArotation::bifactorT(g$u, Tmat = g$start),
  targetT_maxit = function(g) GPArotation::targetT(g$u, Target = g$tgt_part, maxit = 5, eps = 1e-12))
for (crit in names(gp_run)) {
  out <- NULL
  for (case in names(gp_cases)) {
    # psych's bimin criterion needs 3 or more factors (L[, -1] drops to a vector with 2: "non-numeric matrix extent")
    res <- tryCatch(suppressWarnings(gp_run[[crit]](gp_cases[[case]])), error = function(e) { cat("failed:", crit, case, conditionMessage(e), "\n"); NULL })
    if (!is.null(res)) out <- rbind(out, gp_pack(case, res))
  }
  ref(paste0("gparotation_", crit), out)
}
# cluster: stats::varimax, then psych::target.rot (what psych::fa does for rotate = "cluster")
out <- NULL
for (case in names(gp_cases)) {
  vm <- stats::varimax(gp_cases[[case]]$u)$loadings
  tr <- psych::target.rot(vm)
  out <- rbind(out, gp_block(case, "loadings", tr$loadings), gp_block(case, "th", tr$rotmat), gp_block(case, "phi", tr$Phi),
               gp_block(case, "keys", psych::factor2cluster(vm)))
}
ref("gparotation_cluster", out)
# psych::fa(rotate = <each>) on the same matrices: one start (n.rotations = 1) and psych's default of 20 starts
gp_fa_rotates <- c("targetT", "TargetT", "targetQ", "TargetQ", "bifactor", "biquartimin", "varimin", "cluster")
for (nrot in c(1, 20)) for (rot in gp_fa_rotates) {
  out <- NULL
  for (case in names(gp_cases)) {
    ds <- sub("_.*", "", case); k <- ncol(gp_cases[[case]]$u)
    args <- list(gp_data[[ds]], k, n.obs = gp_n[[ds]], rotate = rot, fm = "minres", n.rotations = nrot)
    if (rot %in% c("targetT", "TargetT", "targetQ")) args$Target <- gp_cases[[case]]$tgt_full
    if (rot == "TargetQ") args$Target <- list(gp_cases[[case]]$tgt_full)
    set.seed(1)
    n_warn <- 0
    junk <- utils::capture.output(type = "message", res <- withCallingHandlers(
      tryCatch(do.call(psych::fa, args), error = function(e) NULL),
      warning = function(w) { n_warn <<- n_warn + 1; invokeRestart("muffleWarning") }))
    if (is.null(res)) { cat("fa failed:", case, rot, nrot, "\n"); next }
    out <- rbind(out, gp_block(case, "loadings", res$loadings), gp_block(case, "phi", res$Phi),
                 gp_block(case, "rot_mat", res$rot.mat), gp_block(case, "structure", res$Structure),
                 gp_block(case, "communality", res$communality), gp_block(case, "uniquenesses", res$uniquenesses),
                 gp_block(case, "complexity", res$complexity), gp_block(case, "warnings", n_warn))
  }
  # "_upper" for TargetT and TargetQ: Windows ignores the case of file names
  upper <- if (rot %in% c("TargetT", "TargetQ")) "_upper"
  ref(paste0("gparotation_fa_", rot, upper, "_", nrot), out)
}
##########################################################################################
# EFA FA HOOK 2026-12-24 (psych::fa with the rotations of _gparotation.py, scores, missing,
# impute, Grice, n.rotations and Target; rwf::report_efa on such models; _efa.py's fa())
##########################################################################################
# self-contained; needs psych attached (see GPA ROTATIONS). Data: the test data (lavaan_data.csv,
# E1-E5 and N1-N5), psych::bfi rows 1-500 items 1-25, mtcars, Harman74 (a correlation matrix,
# n.obs = 145; written as efa_hook_data_*.csv), and lavaan_fiml_data.csv for missing and impute.
# efa_hook_cases.csv: one row per psych::fa call (arguments, error, warnings, method, factor
# labels); efa_hook_long.csv: case, block, row, V1..V4 (loadings, phi, rot_mat, R2, and for the
# score cases weights, scores of the first 10 cases, R2_scores, r_scores); the Targets are the
# cases target_<data>_<factors> (block target). Left out: biquartimin other than bfi
# and Harman74 with 3 factors (R is not stable on runs of more than ~100 iterations), bifactor
# and biquartimin with n.rotations = 20 and 3 or more factors (psych's random starts, not
# ported), and mtcars with 4 factors (an ultra-Heywood case: R's long runs are not stable).
suppressPackageStartupMessages(library(psych))
hk_data <- list(
  test = utils::read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5),
                                                                   paste0("N", 1:5))],
  bfi = psych::bfi[1:500, 1:25], mtcars = datasets::mtcars,
  harman = cov2cor(datasets::Harman74.cor$cov),
  fiml = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")))
for (nm in c("bfi", "mtcars", "harman")) ref(paste0("efa_hook_data_", nm), hk_data[[nm]])
hk_n_obs <- list(harman = 145)
hk_block <- function(case, name, m) {
  if (is.null(m) || length(m) == 0) return(NULL)
  if (is.null(dim(m))) m <- matrix(m, 1)
  m <- unclass(as.matrix(m))
  dimnames(m) <- NULL
  out <- matrix(NA_real_, nrow(m), 4)
  out[, seq_len(ncol(m))] <- m
  colnames(out) <- paste0("V", 1:4)
  data.frame(case = case, block = name, row = seq_len(nrow(m)), out, stringsAsFactors = FALSE)
}
# the Target: 1 where the varimax loading of the unrotated solution is largest, else 0
hk_target <- function(ds, k) {
  n_obs <- if (is.null(hk_n_obs[[ds]])) NA else hk_n_obs[[ds]]
  u <- unclass(psych::fa(hk_data[[ds]], k, n.obs = n_obs, rotate = "none")$loadings)
  main <- max.col(abs(stats::varimax(u)$loadings), ties.method = "first")
  outer(seq_len(nrow(u)), seq_len(k), function(i, j) ifelse(main[i] == j, 1, 0))
}
hk_cases <- list()
hk_add <- function(ds, k, rotate, nrot = 1, scores = "regression", oblique = FALSE,
                   missing = FALSE, impute = "none", grice = FALSE) {
  hk_cases[[length(hk_cases) + 1]] <<- list(ds = ds, k = k, rotate = rotate, nrot = nrot,
    scores = scores, oblique = oblique, missing = missing, impute = impute, grice = grice)
}
hk_rotations <- c("targetT", "TargetT", "targetQ", "TargetQ", "bifactor", "biquartimin", "varimin",
                  "cluster")
for (ds in c("test", "bfi", "mtcars", "harman")) for (k in 2:4) for (nrot in c(1, 20))
  for (rot in hk_rotations) {
    if (ds == "mtcars" && k == 4) next
    if (rot %in% c("bifactor", "biquartimin") && nrot == 20 && k > 2) next
    if (rot == "biquartimin" && k > 2 && !(ds %in% c("bfi", "harman") && k == 3)) next
    hk_add(ds, k, rot, nrot)
  }
hk_methods <- c("Thurstone", "tenBerge", "Anderson", "Bartlett", "Harman", "components", "none")
for (ds in c("test", "bfi", "mtcars", "harman")) for (sc in hk_methods)
  for (ob in c(FALSE, TRUE)) for (gr in c(FALSE, TRUE)) {
    if (ds %in% c("bfi", "mtcars") && (ob || gr)) next
    hk_add(ds, 3, "oblimin", scores = sc, oblique = ob, grice = gr)
  }
for (sc in c("regression", "tenBerge", "Bartlett", "components")) for (mi in c(FALSE, TRUE))
  for (im in c("none", "median", "mean")) {
    hk_add("fiml", 2, "oblimin", scores = sc, missing = mi, impute = im)
  }
for (ds in c("test", "harman")) for (sc in c("regression", "Anderson", "Bartlett")) {
  hk_add(ds, 1, "oblimin", 20, sc)
}
hk_long <- NULL
hk_info <- NULL
for (i in seq_along(hk_cases)) {
  cs <- hk_cases[[i]]
  case <- paste0("c", i)
  a <- list(hk_data[[cs$ds]], cs$k, rotate = cs$rotate, n.rotations = cs$nrot,
            scores = cs$scores, oblique.scores = cs$oblique, missing = cs$missing,
            impute = cs$impute, Grice = cs$grice)
  if (!is.null(hk_n_obs[[cs$ds]])) a$n.obs <- hk_n_obs[[cs$ds]]
  if (cs$rotate %in% c("targetT", "TargetT", "targetQ", "TargetQ")) {
    tgt <- hk_target(cs$ds, cs$k)
    a$Target <- if (cs$rotate == "TargetQ") list(tgt) else tgt
    tgt_case <- paste0("target_", cs$ds, "_", cs$k)
    if (!tgt_case %in% hk_long$case) hk_long <- rbind(hk_long, hk_block(tgt_case, "target", tgt))
  }
  set.seed(1)
  warns <- character(0)
  err <- NA_character_
  junk <- utils::capture.output(type = "message", res <- withCallingHandlers(
    tryCatch(do.call(psych::fa, a), error = function(e) {
      err <<- conditionMessage(e)
      NULL
    }),
    warning = function(w) {
      warns <<- c(warns, conditionMessage(w))
      invokeRestart("muffleWarning")
    }))
  hk_info <- rbind(hk_info, data.frame(case = case, ds = cs$ds, k = cs$k, rotate = cs$rotate,
    nrot = cs$nrot, scores = cs$scores, oblique = cs$oblique, missing = cs$missing,
    impute = cs$impute, grice = cs$grice, error = err,
    warnings = paste(unique(warns), collapse = " | "),
    method = if (is.null(res)) NA else res$method,
    columns = if (is.null(res)) NA else paste(colnames(res$loadings), collapse = ","),
    stringsAsFactors = FALSE))
  if (is.null(res)) next
  hk_long <- rbind(hk_long, hk_block(case, "loadings", res$loadings),
                   hk_block(case, "phi", res$Phi), hk_block(case, "rot_mat", res$rot.mat),
                   hk_block(case, "R2", res$R2))
  if (cs$scores == "regression" && cs$ds != "fiml" && cs$k > 1) next  # a rotation case
  hk_scores <- if (is.null(res$scores)) NULL else utils::head(res$scores, 10)
  hk_long <- rbind(hk_long, hk_block(case, "weights", res$weights),
                   hk_block(case, "scores", hk_scores), hk_block(case, "R2_scores", res$R2.scores),
                   hk_block(case, "r_scores", res$r.scores))
}
ref("efa_hook_cases", hk_info)
ref("efa_hook_long", hk_long)
# the call text (rwf's call_to_string(model)) with the new arguments; data df, Target tg
hk_calls <- local({
  df <- hk_data$test
  tg <- hk_target("test", 3)
  set.seed(1)
  models <- suppressWarnings(list(
    psych::fa(df, 3, rotate = "varimin", n.rotations = 1),
    psych::fa(df, 3, rotate = "targetT", Target = tg, n.rotations = 1),
    psych::fa(df, 3, rotate = "TargetQ", Target = list(tg)),
    psych::fa(df, 2, scores = "Bartlett", Grice = TRUE, missing = TRUE, impute = "mean"),
    psych::fa(df, 3, rotate = "bifactor", scores = "tenBerge", oblique.scores = TRUE,
              n.rotations = 1)))
  vapply(models, call_to_string, character(1))
})
ref("efa_hook_call_text", data.frame(case = seq_along(hk_calls), call = hk_calls))
# psych::principal's rot.mat and r.scores (pwf gave None for both until 24/12)
hk_principal <- list(test_varimax = list("test", 2, "varimax"),
                     test_promax = list("test", 3, "promax"),
                     test_oblimin = list("test", 2, "oblimin"), test_none = list("test", 2, "none"),
                     test_one = list("test", 1, "varimax"),
                     mtcars_quartimax = list("mtcars", 3, "quartimax"),
                     harman_geominQ = list("harman", 3, "geominQ"),
                     bfi_Promax = list("bfi", 4, "Promax"),
                     harman_Varimax = list("harman", 2, "Varimax"))
hk_long <- NULL
for (case in names(hk_principal)) {
  p <- hk_principal[[case]]
  res <- suppressMessages(psych::principal(hk_data[[p[[1]]]], p[[2]], rotate = p[[3]],
                                           n.obs = if (p[[1]] == "harman") 145 else NA))
  hk_long <- rbind(hk_long, hk_block(case, "rot_mat", res$rot.mat),
                   hk_block(case, "r_scores", res$r.scores))
}
ref("efa_hook_principal", hk_long)
# rwf::report_efa on such models: its keys, the call, loadings, item checks, reliability, residual
# stats, score adequacy and weights tables, and two workbooks (scores = "none" leaves no weights)
hk_reports <- local({
  df <- hk_data$test
  tg <- hk_target("test", 3)
  list(
    bifactor_tenberge = list(df = df, model = psych::fa(df, 3, rotate = "bifactor",
                                                        n.rotations = 1, scores = "tenBerge")),
    targetq_bartlett_grice = list(df = df, model = psych::fa(df, 3, rotate = "targetQ",
      Target = tg, n.rotations = 1, scores = "Bartlett", Grice = TRUE)),
    cluster_anderson = list(df = hk_data$harman, model = psych::fa(hk_data$harman, 3,
      rotate = "cluster", n.obs = 145, scores = "Anderson")),
    none = list(df = df, model = psych::fa(df, 2, scores = "none", n.rotations = 1)))
})
for (case in names(hk_reports)) {
  k <- hk_reports[[case]]
  file <- file.path(tempdir(), paste0("efa_hook_report_", case))
  set.seed(1)
  report <- suppressWarnings(report_efa(k$model, k$df, file = file))
  name <- paste0("efa_hook_report_", case)
  ref(paste0(name, "_keys"), data.frame(key = names(report),
                                        is_null = vapply(report, is.null, logical(1)),
                                        row.names = NULL))
  ref(paste0(name, "_call"), report$call)
  for (part in c("loadings", "item_checks", "reliability", "residual_stats")) {
    ref(paste0(name, "_", part), report[[part]])
  }
  if (!is.null(report$score_adequacy)) ref(paste0(name, "_score_adequacy"), report$score_adequacy)
  if (!is.null(report$weights)) ref(paste0(name, "_weights"), report$weights)
  if (case %in% c("targetq_bartlett_grice", "none")) {
    file.copy(paste0(file, ".xlsx"), file.path(out_dir, paste0(name, ".xlsx")), overwrite = TRUE)
  }
}
# targetQ without a Target and with n.rotations = 20 (the default): faRotations catches the
# failure and falls back on Promax, as with a Target; targetT, TargetT and TargetQ stop (verifier,
# 24/12). efa_hook_no_target.csv: loadings, phi, weights and R2 of the two targetQ runs, and per
# rotate value whether psych::fa stopped (block error, V1 = 1 for an error)
hk_long <- NULL
for (ds in c("test", "harman")) {
  n_obs <- if (ds == "harman") 145 else NA
  res <- suppressWarnings(psych::fa(hk_data[[ds]], 3, n.obs = n_obs, rotate = "targetQ"))
  case <- paste0(ds, "_targetQ")
  hk_long <- rbind(hk_long, hk_block(case, "loadings", res$loadings),
                   hk_block(case, "phi", res$Phi), hk_block(case, "weights", res$weights),
                   hk_block(case, "R2", res$R2))
  for (rot in c("targetT", "TargetT", "TargetQ")) {
    junk <- utils::capture.output(type = "message", failed <- inherits(try(suppressWarnings(
      psych::fa(hk_data[[ds]], 3, n.obs = n_obs, rotate = rot)), silent = TRUE), "try-error"))
    hk_long <- rbind(hk_long, hk_block(paste0(ds, "_", rot), "error", as.numeric(failed)))
  }
}
ref("efa_hook_no_target", hk_long)
# psych::fa's rot.mat for the rotations of _efa.py's own engine (one start, 3 factors):
# efa_hook_rot_mat.csv, case <data>_<rotate>, block rot_mat
hk_long <- NULL
for (ds in c("test", "harman")) for (rot in c("varimax", "Varimax", "quartimax", "bentlerT",
                                              "geominT", "equamax", "promax", "Promax", "oblimin",
                                              "quartimin", "simplimax", "geominQ", "bentlerQ")) {
  res <- suppressWarnings(psych::fa(hk_data[[ds]], 3, n.obs = if (ds == "harman") 145 else NA,
                                    rotate = rot, n.rotations = 1))
  hk_long <- rbind(hk_long, hk_block(paste0(ds, "_", rot), "rot_mat", res$rot.mat))
}
ref("efa_hook_rot_mat", hk_long)
##########################################################################################
# EFA PRINCIPAL AND MATRIX INPUT 2026-12-21 (psych::principal; psych::fa on correlation and covariance matrices; rwf's EFA functions on them)
##########################################################################################
# self-contained: the data of the EFA METHODS section (lavaan_data.csv, lavaan_fiml_data.csv). psych rotates from one
# start here (n.rotations = 1), as pwf does; principal() has no random starts. Files: principal_* and efa_matrix_*.
pm_data <- list(
  complete = utils::read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5), paste0("N", 1:5))],
  missing = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")))
set.seed(2026)
# the scores of 500 cases are stored for a few models only, and r for the covariance inputs only (to keep the files small)
pm_scores_keys <- c("principal|complete|2|varimax", "principal|complete|2|oblimin", "principal|complete|2|promax",
                    "principal|missing|2|varimax", "principal|complete|1|varimax", "principal|complete|2|oblimin|structure")
pm_value <- function(x) if (is.null(x)) NA_real_ else as.numeric(unname(x))[1]
pm_long <- function(model, key) {
  block <- function(part, x) {
    if (is.null(x)) return(NULL)
    x <- as.matrix(unclass(x))
    data.frame(model = key, part = part, row = rep(seq_len(nrow(x)), ncol(x)),
               column = rep(seq_len(ncol(x)), each = nrow(x)), value = as.vector(x))
  }
  # a statistic that psych leaves NULL is marked by present = 0 (its value is then NA)
  stat_names <- c("rms", "crms", "lower", "upper", "TLI", "CFI", "STATISTIC", "dof", "objective", "BIC", "SABIC", "EBIC",
                  "ESABIC", "fit", "fit.off", "null.chisq", "null.dof", "null.model", "n.obs", "nh", "chi", "EPVAL",
                  "PVAL", "RMSEA")
  values <- vapply(stat_names, function(nm) {
    x <- if (nm %in% c("lower", "upper")) model$RMSEA[nm] else if (nm == "RMSEA") model$RMSEA["RMSEA"] else model[[nm]]
    pm_value(x)
  }, numeric(1))
  present <- vapply(stat_names, function(nm) {
    !is.null(if (nm %in% c("lower", "upper", "RMSEA")) model$RMSEA else model[[nm]])
  }, numeric(1))
  rbind(block("loadings", model$loadings), block("Structure", model$Structure), block("Phi", model$Phi),
        block("weights", model$weights), block("Vaccounted", model$Vaccounted), block("communality", model$communality),
        block("uniquenesses", model$uniquenesses), block("complexity", model$complexity),
        block("values", model$values), block("e.values", model$e.values), block("residual", model$residual),
        block("r", if (grepl("cov", key)) model$r), block("R2", model$R2),
        block("scores", if (key %in% pm_scores_keys) model$scores), block("model", model$model),
        data.frame(model = key, part = "stats", row = seq_along(stat_names), column = 1, value = unname(values)),
        data.frame(model = key, part = "present", row = seq_along(stat_names), column = 1, value = unname(present)))
}
pm_columns <- function(model, key) {
  data.frame(model = key, columns = paste(colnames(model$loadings), collapse = ","),
             rotation = model$rotation, fm = if (is.null(model$fm)) NA else model$fm,
             method = if (is.null(model$method)) NA else model$method, factors = model$factors)
}
pm_models <- list()
pm_rows <- list()
pm_cols <- list()
pm_add <- function(key, model) {
  pm_models[[key]] <<- model
  pm_rows[[key]] <<- pm_long(model, key)
  pm_cols[[key]] <<- pm_columns(model, key)
}
# principal() on raw data: every rotation psych's principal() and pwf share, and the ones that fall back to no rotation
rotations <- c("none", "varimax", "Varimax", "quartimax", "bentlerT", "geominT", "equamax", "promax", "Promax",
               "oblimin", "quartimin", "simplimax", "geominQ", "bentlerQ", "foo")
for (nfactors in 2:3) {
  for (rotate in rotations) {
    pm_add(paste("principal", "complete", nfactors, rotate, sep = "|"),
           suppressMessages(suppressWarnings(psych::principal(pm_data$complete, nfactors = nfactors, rotate = rotate))))
  }
}
for (rotate in c("varimax", "promax", "oblimin")) {
  pm_add(paste("principal", "missing", 2, rotate, sep = "|"),
         suppressMessages(suppressWarnings(psych::principal(pm_data$missing, nfactors = 2, rotate = rotate))))
}
pm_add("principal|complete|1|varimax", psych::principal(pm_data$complete, nfactors = 1))
pm_add("principal|complete|1|oblimin", psych::principal(pm_data$complete, nfactors = 1, rotate = "oblimin"))
pm_add("principal|complete|2|varimax|noscores", psych::principal(pm_data$complete, nfactors = 2, scores = FALSE))
pm_add("principal|complete|2|oblimin|structure", psych::principal(pm_data$complete, nfactors = 2, rotate = "oblimin",
                                                                  oblique.scores = FALSE))
# a correlation matrix and a covariance matrix of the complete data, with and without n.obs
pm_cor <- stats::cor(pm_data$complete)
pm_cov <- stats::cov(pm_data$complete)
pm_cor_missing <- stats::cor(pm_data$missing, use = "pairwise")
for (rotate in c("varimax", "oblimin", "promax")) {
  pm_add(paste("principal", "cor", 2, rotate, sep = "|"), psych::principal(pm_cor, nfactors = 2, rotate = rotate))
  pm_add(paste("principal", "corN", 2, rotate, sep = "|"), psych::principal(pm_cor, nfactors = 2, rotate = rotate, n.obs = 500))
}
pm_add("principal|cov|2|varimax", psych::principal(pm_cov, nfactors = 2))
pm_add("principal|covN|2|varimax", psych::principal(pm_cov, nfactors = 2, n.obs = 500))
# psych::fa on matrices: every extraction method, with the numbers of cases, without them, and from a covariance matrix
for (fm in c("minres", "uls", "wls", "gls", "ml", "pa", "alpha", "minchi")) {
  for (nfactors in 1:2) {
    for (input in c("cor", "corN", "cov", "covN")) {
      x <- if (input %in% c("cor", "corN")) pm_cor else pm_cov
      n_obs <- if (input %in% c("corN", "covN")) 500 else NA
      model <- tryCatch(suppressMessages(suppressWarnings(psych::fa(x, nfactors = nfactors, fm = fm, rotate = "oblimin",
                                                                    n.obs = n_obs, n.rotations = 1, oblique.scores = TRUE))),
                        error = function(e) NULL)
      if (!is.null(model)) pm_add(paste("fa", input, nfactors, fm, sep = "|"), model)
    }
  }
}
pm_add("fa|corN_missing|2|ml", suppressWarnings(psych::fa(pm_cor_missing, nfactors = 2, fm = "ml", rotate = "oblimin",
                                                          n.obs = 300, n.rotations = 1)))
for (rotate in c("varimax", "promax", "none", "geominQ")) {
  pm_add(paste("fa", "corN", 2, "minres", rotate, sep = "|"),
         suppressMessages(suppressWarnings(psych::fa(pm_cor, nfactors = 2, rotate = rotate, n.obs = 500, n.rotations = 1))))
}
ref("principal_long", do.call(rbind, unname(pm_rows)))
ref("principal_columns", do.call(rbind, unname(pm_cols)))
# rwf's EFA functions on principal() models and on matrices: the tables, or the error they stop with
pm_functions <- list(
  model_loadings_default = function(m, df) model_loadings(m),
  model_loadings_cut = function(m, df) model_loadings(m, cut = 0.3, matrix_type = "all", sort = FALSE),
  item_checks_items = function(m, df) { x <- compute_item_checks(m); data.frame(item = rownames(x$items), x$items) },
  item_checks_pairs = function(m, df) compute_item_checks(m, cut = 0.4)$residual_pairs,
  item_checks_cut = function(m, df) data.frame(cut = compute_item_checks(m, cut = NULL)$cut),
  reliability = function(m, df) compute_factor_reliability(m, cut = 0.4),
  reliability_default = function(m, df) compute_factor_reliability(m),
  residual_stats = function(m, df) compute_residual_stats(m),
  parallel_default = function(m, df) { set.seed(1); compute_parallel_analysis(m, n_iter = 5)$eigenvalues[, c("number", "fa_observed", "pc_observed")] })
pm_report_parts <- c("residual_stats", "determinant_test", "bartlett_test", "kmo_test", "loadings", "correlations",
                     "fit_index", "residual_pairs", "item_checks", "communalities", "eigenvalues", "sample_size",
                     "reliability", "score_adequacy", "weights", "call")
pm_errors <- NULL
pm_keys <- NULL
pm_function_cases <- list(
  "fa_cor" = list(model = "fa|cor|2|minres", df = pm_cor), "fa_corN" = list(model = "fa|corN|2|minres", df = pm_cor),
  "fa_covN" = list(model = "fa|covN|2|ml", df = pm_cov), "fa_cov_pa" = list(model = "fa|cov|2|pa", df = pm_cov),
  "fa_corN_one" = list(model = "fa|corN|1|minres", df = pm_cor),
  "fa_corN_varimax" = list(model = "fa|corN|2|minres|varimax", df = pm_cor),
  "fa_corN_none" = list(model = "fa|corN|2|minres|none", df = pm_cor),
  "fa_corN_missing" = list(model = "fa|corN_missing|2|ml", df = pm_cor_missing),
  "principal_raw" = list(model = "principal|complete|2|varimax", df = pm_data$complete),
  "principal_raw_oblimin" = list(model = "principal|complete|2|oblimin", df = pm_data$complete),
  "principal_raw_one" = list(model = "principal|complete|1|varimax", df = pm_data$complete),
  "principal_missing" = list(model = "principal|missing|2|promax", df = pm_data$missing),
  "principal_cor" = list(model = "principal|cor|2|varimax", df = pm_cor),
  "principal_corN" = list(model = "principal|corN|2|oblimin", df = pm_cor),
  "principal_cov" = list(model = "principal|cov|2|varimax", df = pm_cov))
for (case in names(pm_function_cases)) {
  k <- pm_function_cases[[case]]
  model <- pm_models[[k$model]]
  for (fn in names(pm_functions)) {
    got <- tryCatch(suppressWarnings(pm_functions[[fn]](model, k$df)), error = function(e) e)
    if (inherits(got, "error")) {
      pm_errors <- rbind(pm_errors, data.frame(case = case, what = fn, message = conditionMessage(got)))
    } else {
      ref(paste0("efa_matrix_", case, "_", fn), data.frame(got, check.names = FALSE))
    }
  }
  withCallingHandlers({
    report <- tryCatch(report_efa(model, k$df), error = function(e) e)
  }, warning = function(w) {
    pm_errors <<- rbind(pm_errors, data.frame(case = case, what = "report_efa warning", message = conditionMessage(w)))
    invokeRestart("muffleWarning")
  })
  if (inherits(report, "error")) {
    pm_errors <- rbind(pm_errors, data.frame(case = case, what = "report_efa", message = conditionMessage(report)))
    next
  }
  pm_keys <- rbind(pm_keys, data.frame(case = case, position = seq_along(names(report)), key = names(report),
                                       is_null = vapply(report, is.null, logical(1))))
  for (part in pm_report_parts) {
    if (!is.null(report[[part]])) ref(paste0("efa_matrix_", case, "_report_", part), data.frame(report[[part]], check.names = FALSE))
  }
  ref(paste0("efa_matrix_", case, "_report_plots"), data.frame(plot = names(report$plots)))
}
ref("efa_matrix_errors", pm_errors)
ref("efa_matrix_report_keys", pm_keys)
# the call text of the call sheet: psych's match.call() deparsed, spaces removed (the data is df, as in the tests)
call_texts <- local({
  df <- pm_data$complete
  cor_matrix <- pm_cor
  call_models <- list(
    psych::fa(df, nfactors = 2),
    psych::fa(df, nfactors = 2, rotate = "varimax", fm = "ml", oblique.scores = TRUE),
    psych::fa(df, 3, fm = "pa", rotate = "promax", oblique.scores = TRUE, min.err = 1e-04, max.iter = 100),
    psych::fa(cor_matrix, nfactors = 2, n.obs = 500, fm = "ols"),
    psych::fa(df, 1),
    psych::principal(df, nfactors = 2, rotate = "promax"),
    psych::principal(cor_matrix, 2, n.obs = 500, scores = FALSE, oblique.scores = FALSE))
  vapply(call_models, call_to_string, character(1))
})
ref("efa_call_text", data.frame(case = seq_along(call_texts), call = call_texts))
# the Excel files of report_efa: sheets, comments, number formats, fills and conditional formats (the colour scales
# of the loadings and the correlations among them), compared by xlsx_summary() of tests/conftest.py. The
# random parallel analysis makes that sheet and the sheet names of the models with random starts unusable: the
# models here have one start (n.rotations = 1) or none.
cf_cases <- list(
  fa_2 = list(model = psych::fa(pm_data$complete, nfactors = 2, n.rotations = 1), df = pm_data$complete, scores = TRUE),
  fa_3_promax = list(model = psych::fa(pm_data$complete, nfactors = 3, rotate = "promax", fm = "ml"), df = pm_data$complete),
  fa_1 = list(model = psych::fa(pm_data$complete, nfactors = 1), df = pm_data$complete),
  fa_2_varimax = list(model = psych::fa(pm_data$missing, nfactors = 2, rotate = "varimax"), df = pm_data$missing),
  fa_corN = list(model = pm_models[["fa|corN|2|minres"]], df = pm_cor),
  fa_cor = list(model = pm_models[["fa|cor|2|minres"]], df = pm_cor),
  principal_raw = list(model = pm_models[["principal|complete|2|varimax"]], df = pm_data$complete, scores = TRUE),
  principal_oblimin = list(model = pm_models[["principal|complete|2|oblimin"]], df = pm_data$complete))
for (case in names(cf_cases)) {
  k <- cf_cases[[case]]
  file <- file.path(tempdir(), paste0("efa_report_", case))
  suppressWarnings(report_efa(k$model, k$df, file = file, scores = isTRUE(k$scores)))
  file.copy(paste0(file, ".xlsx"), file.path(out_dir, paste0("efa_report_", case, ".xlsx")), overwrite = TRUE)
}
# a model with a loading above 1 (a Heywood case): the value axis of plot_loadings stretches to the largest loading
heywood_model <- suppressWarnings(psych::fa(pm_data$complete, nfactors = 2, rotate = "oblimin", n.rotations = 1))
heywood_model$loadings[1, 1] <- 1.23
heywood_model$Structure[1, 1] <- 1.23
for (matrix_type in c("pattern", "structure")) {
  heywood_plot <- plot_loadings(heywood_model, matrix_type, print_plot = FALSE)$plot_barplot
  heywood_build <- ggplot2::ggplot_build(heywood_plot)
  ref(paste0("efa_heywood_axis_", matrix_type), data.frame(
    min = heywood_build$layout$panel_params[[1]]$x.range[1], max = heywood_build$layout$panel_params[[1]]$x.range[2],
    largest = max(abs(heywood_plot$data$loading))))
}
ref("efa_heywood_loadings", data.frame(model_loadings(heywood_model, cut = 0, matrix_type = "all")))
##########################################################################################
# SIMULATE DATA DEFAULTS AND simulate_cfa_fit UNDER A SEED
##########################################################################################
# lavaan::simulateData with unspecified values (loadings and variances 1, regressions 0), several groups, return.type
# "cov", and some edge models; rwf::simulate_cfa_fit under set.seed for both branches (model_sim and df). rwf runs its
# sample sizes with future.apply (future.seed = TRUE): one L'Ecuyer stream per sample size, and two draws of the
# session generator used up.
sem_simdata_extra_edge <- list(
  edge_variance = "F =~ 1*x1 + 0.8*x2 + 0.6*x3; F ~~ 2*F",
  edge_higher = "F1 =~ a1 + a2 + a3; F2 =~ b1 + b2 + b3; G =~ 0.7*F1 + 0.6*F2",
  edge_orthogonal = "F =~ x1 + x2 + x3; G =~ y1 + y2 + y3; F ~~ 0.4*G",
  edge_intercepts = "F =~ x1 + x2 + x3; x1 ~ 0.5*1; F ~ 0.2*1",
  edge_indicator_cov = "F =~ x1 + x2 + x3; x1 ~~ 0.3*x2",
  edge_latent_predictor = "F =~ x1 + x2 + x3; y ~ 0.5*F",
  # indicators in regressions and in covariances with other kinds of variables (dummies in LISREL)
  edge_indicator_on_x = "F =~ x1 + x2 + x3; x1 ~ 0.3*z",
  edge_indicator_cov_other = "F =~ x1 + x2 + x3; z ~~ 0.3*x1",
  edge_indicator_on_indicator = "F =~ 1*x1 + 0.5*x2 + 0.5*x3; x2 ~ 0.4*x3",
  edge_indicator_mixed = paste("F =~ x1 + x2 + x3 + x4; G =~ x5 + x6; x1 ~ 0.2*w; G ~ 0.3*w;",
                               "x4 ~~ 0.25*x5"),
  edge_indicator_intercept = "F =~ x1 + x2 + x3; x2 ~ 1.5*1; x2 ~ 0.3*z; z ~ 0.7*1"
)
suppressWarnings({
  ref("sem_simdata_extra_defaults_data", lavaan::simulateData("F =~ x1 + x2 + x3; G =~ y1 + y2 + y3; G ~ F",
                                                              sample.nobs = 100, seed = 11))
  groups_model <- "F =~ 1*x1 + 0.7*x2 + 0.5*x3"
  ref("sem_simdata_extra_groups_data", lavaan::simulateData(groups_model, sample.nobs = c(30, 20), seed = 5))
  ref("sem_simdata_extra_cov_data", lavaan::simulateData(groups_model, sample.nobs = 40, seed = 5, return.type = "cov"))
  for (case in names(sem_simdata_extra_edge)) {
    ref(paste0("sem_simdata_extra_", case, "_data"), lavaan::simulateData(
      sem_simdata_extra_edge[[case]], model.type = "cfa", orthogonal = case == "edge_orthogonal",
      sample.nobs = 60, seed = 9))
  }
})
# simulate_cfa_fit: the fit table, the data its plots show (remove_nc of the table: every plot is observations
# against one of its columns) and the plots' names, as R draws them
cfa_fit_model_sim <- "F =~ 1*X1 + 0.8*X2 + 0.6*X3 + 0.9*X4"
cfa_fit_model <- "F =~ X1 + X2 + X3 + X4"
cfa_fit_dump <- function(name, result) {
  ref(paste0("sem_simdata_extra_cfafit_", name), result[[1]])
  ref(paste0("sem_simdata_extra_cfafit_", name, "_plot_data"), remove_nc(
    result[[1]], remove_rows = TRUE, aggressive = FALSE, remove_cols = TRUE, remove_zero_variance = TRUE))
  ref(paste0("sem_simdata_extra_cfafit_", name, "_plot_names"), data.frame(plot = names(result[[2]])))
}
set.seed(2026)
cfa_fit_sim <- suppressWarnings(simulate_cfa_fit(model_sim = cfa_fit_model_sim, model = cfa_fit_model, minnobs = 100,
                                                 maxnobs = 300, stepping = 100))
cfa_fit_dump("sim", cfa_fit_sim)
ref("sem_simdata_extra_cfafit_sim_after", data.frame(next_runif = runif(1)))
cfa_fit_df <- suppressWarnings(lavaan::simulateData(cfa_fit_model_sim, sample.nobs = 200, seed = 3))
# 17 digits, not write.csv's 15: the signs of LAPACK's eigenvectors (and so MASS::mvrnorm's draws) flip under 1e-15 changes
ref("sem_simdata_extra_cfafit_df_input", data.frame(lapply(cfa_fit_df, function(x) sprintf("%.17g", x))))
cfa_fit_df <- utils::read.csv(file.path(out_dir, "sem_simdata_extra_cfafit_df_input.csv"))
set.seed(2026)
cfa_fit_resampled <- suppressWarnings(simulate_cfa_fit(df = cfa_fit_df, model = cfa_fit_model, minnobs = 100,
                                                       maxnobs = 300, stepping = 100))
cfa_fit_dump("df", cfa_fit_resampled)
ref("sem_simdata_extra_cfafit_df_after", data.frame(next_runif = runif(1)))
##########################################################################################
# SEM HIGHER-ORDER EXTRA MODELS (two second-order factors, a third-order chain, regressions on and of higher-order factors, mean structure; simulated data)
##########################################################################################
# population of the data: six first-order factors of three indicators (v1..v18) under two second-order factors, three
# outcome indicators (y1..y3) of a factor that depends on one of them, and an observed predictor x
sem_higher_pop <- paste(
  paste0("f", 1:6, " =~ ", 0.8, "*v", seq(1, 16, 3), " + 0.7*v", seq(2, 17, 3), " + 0.6*v", seq(3, 18, 3), collapse = "; "),
  "g1 =~ 1*f1 + 0.7*f2 + 0.6*f3; g2 =~ 1*f4 + 0.8*f5 + 0.5*f6; g1 ~~ 0.4*g1; g2 ~~ 0.5*g2; g1 ~~ 0.3*g2",
  "f1 ~~ 0.3*f1; f2 ~~ 0.3*f2; f3 ~~ 0.3*f3; f4 ~~ 0.3*f4; f5 ~~ 0.3*f5; f6 ~~ 0.3*f6",
  "w =~ 1*y1 + 0.8*y2 + 0.7*y3; w ~ 0.4*g1; w ~~ 0.5*w; x ~~ 1*x; g1 ~ 0.4*x; f2 ~ 0.3*x",
  sep = "; ")
set.seed(2026)
sem_higher_data <- lavaan::simulateData(sem_higher_pop, sample.nobs = 400, std.lv = FALSE, auto.fix.first = FALSE)
sem_higher_data <- sem_higher_data[, c(paste0("v", 1:18), paste0("y", 1:3), "x")]
ref("sem_higher_extra_data", sem_higher_data)
sem_higher_first <- paste0("f", 1:6, " =~ ", "v", seq(1, 16, 3), " + v", seq(2, 17, 3), " + v", seq(3, 18, 3), collapse = "; ")
sem_higher_extra_cases <- list(
  two = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6", sep = "; "), args = list()),
  two_stdlv = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6", sep = "; "), args = list(std.lv = TRUE)),
  two_ms = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6", sep = "; "), args = list(meanstructure = TRUE)),
  third = list(model = paste(sem_higher_first, "g1 =~ f1 + f2; g2 =~ f3 + f4; g3 =~ f5 + f6; h =~ g1 + g2 + g3", sep = "; "), args = list()),
  third_ms = list(model = paste(sem_higher_first, "g1 =~ f1 + f2; g2 =~ f3 + f4; g3 =~ f5 + f6; h =~ g1 + g2 + g3", sep = "; "), args = list(meanstructure = TRUE)),
  on_higher = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6; w =~ y1 + y2 + y3; w ~ g1", sep = "; "), args = list()),
  from_x = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6; g1 ~ x", sep = "; "), args = list()),
  first_on_x = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6; f2 ~ x", sep = "; "), args = list(meanstructure = TRUE)),
  higher_regress = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6; g2 ~ g1", sep = "; "), args = list()),
  # a higher-order factor with latent and observed indicators (the marker latent, or observed), and an indicator
  # that is also regressed on something (a dummy in lavaan's representation)
  mixed_latent_first = list(model = "f1 =~ v1 + v2 + v3; f2 =~ v4 + v5 + v6; f3 =~ v7 + v8 + v9; g =~ f1 + f2 + f3 + y1", args = list()),
  mixed_observed_first = list(model = "f1 =~ v1 + v2 + v3; f2 =~ v4 + v5 + v6; g =~ y1 + f1 + f2", args = list()),
  mixed_two_latent_observed = list(model = "f1 =~ v1 + v2 + v3; f2 =~ v4 + v5 + v6; g =~ f1 + f2 + v7", args = list()),
  indicator_on_x = list(model = "w =~ y1 + y2 + y3; y1 ~ x", args = list()),
  indicator_on_higher = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6",
                                           "w =~ y1 + y2 + y3; y1 ~ g1", sep = "; "), args = list()),
  # two first-order factors of different second-order factors regressed on x: no auto.cov.y between
  # them, and f1 ~ f4, f4 ~ f1 are modification-index candidates (only observed indicators lose ~ on
  # latent variables)
  two_first_on_x = list(model = paste(sem_higher_first, "g1 =~ f1 + f2 + f3; g2 =~ f4 + f5 + f6",
                                      "f1 ~ x; f4 ~ x", sep = "; "), args = list())
)
for (case in names(sem_higher_extra_cases)) {
  spec <- sem_higher_extra_cases[[case]]
  fit <- do.call(lavaan::sem, c(list(model = spec$model, data = sem_higher_data), spec$args))
  name <- paste0("sem_higher_extra_", case)
  ref(paste0(name, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0(name, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  rs <- lavaan::lavInspect(fit, "rsquare")
  ref(paste0(name, "_rsquare"), data.frame(variable = names(rs), r2 = as.numeric(rs)))
  ref(paste0(name, "_predict"), data.frame(unclass(lavaan::lavPredict(fit))))
  ref(paste0(name, "_modindices"), suppressWarnings(lavaan::modificationIndices(fit, sort. = FALSE)))
  long <- function(est) do.call(rbind, lapply(names(est), function(m) {
    x <- unclass(est[[m]])
    if (is.null(dim(x))) x <- matrix(x, ncol = 1, dimnames = list(names(x), "1"))
    data.frame(matrix = m, row = rep(rownames(x), ncol(x)), col = rep(colnames(x), each = nrow(x)), value = as.numeric(x))
  }))
  ref(paste0(name, "_inspect_est"), long(lavaan::lavInspect(fit, "est")))
  ref(paste0(name, "_inspect_std"), long(lavaan::lavInspect(fit, "std")))
}
##########################################################################################
# SEM HIGHER-ORDER PLOT COORDINATES (rwf::plot_cfa_gg on the higher-order model: nodes, edges and labels of the tree and circle layouts)
##########################################################################################
sem_higher_plot_model <- "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; g =~ visual + textual + speed"
sem_higher_plot_fit <- lavaan::cfa(sem_higher_plot_model, data = lavaan::HolzingerSwineford1939)
sem_higher_plot_rows <- list()
for (layout in c("tree", "circle")) for (what in c("std", "est")) {
  b <- ggplot2::ggplot_build(suppressMessages(rwf::plot_cfa_gg(sem_higher_plot_fit, what = what, layout = layout)))
  for (k in seq_along(b$data)) {
    x <- b$data[[k]]
    for (column in intersect(c("x", "y", "xend", "yend", "xmin", "xmax", "ymin", "ymax", "label"), names(x)))
      sem_higher_plot_rows[[length(sem_higher_plot_rows) + 1]] <- data.frame(layout = layout, what = what, layer = k,
        row = seq_len(nrow(x)), column = column, value = as.character(x[[column]]))
  }
}
ref("sem_higher_plot_coordinates", do.call(rbind, sem_higher_plot_rows))
##########################################################################################
# IGRAPH FRUCHTERMAN-REINGOLD LAYOUT (igraph::layout_with_fr(g, niter = 1000) after set.seed(): plain graphs and the graphs plot_cfa_gg builds)
##########################################################################################
# Coordinates with 17 significant digits, and the next runif(1) (the generator state afterwards), for 3 seeds.
fr_edges <- list(
  path6 = list(n = 6, e = rbind(c(1, 2), c(2, 3), c(3, 4), c(4, 5), c(5, 6))),
  star7 = list(n = 7, e = rbind(c(1, 2), c(1, 3), c(1, 4), c(1, 5), c(1, 6), c(1, 7))),
  disconnected = list(n = 8, e = rbind(c(1, 2), c(2, 3), c(4, 5), c(6, 7))),
  one_node = list(n = 1, e = matrix(0, 0, 2)),
  two_nodes_edge = list(n = 2, e = rbind(c(1, 2))),
  two_nodes_none = list(n = 2, e = matrix(0, 0, 2))
)
# the graph exactly as plot_cfa_gg builds it (GLM_SEM.R, "3. Compute node layout")
fr_cfa_graph <- function(model) {
  fit <- lavaan::cfa(model, data = lavaan::HolzingerSwineford1939)
  pe <- lavaan::parameterEstimates(fit, standardized = TRUE)
  latent_vars <- unique(pe$lhs[pe$op == "=~"])
  observed_vars <- unique(pe$rhs[pe$op == "=~"])
  all_nodes <- unique(c(latent_vars, observed_vars))
  node_df <- data.frame(name = all_nodes, is_lat = all_nodes %in% latent_vars, stringsAsFactors = FALSE)
  edge_list <- pe[pe$op %in% c("=~", "~"), c("lhs", "rhs"), drop = FALSE]
  edge_list <- edge_list[edge_list$lhs %in% all_nodes & edge_list$rhs %in% all_nodes, ]
  igraph::graph_from_data_frame(d = edge_list, directed = TRUE, vertices = node_df)
}
fr_cfa_models <- list(
  cfa_one_factor = "g =~ x1 + x2 + x3 + x4 + x5 + x6",
  cfa_three_factors = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9",
  cfa_residual_covariances = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; x1 ~~ x4; x2 ~~ x5; x7 ~~ x8",
  cfa_higher_order = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; g =~ visual + textual + speed",
  cfa_regression = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; textual ~ visual; speed ~ visual + textual"
)
fr_graphs <- list()
for (nm in names(fr_edges)) {
  g <- if (nrow(fr_edges[[nm]]$e)) igraph::make_graph(as.vector(t(fr_edges[[nm]]$e)), n = fr_edges[[nm]]$n, directed = TRUE) else igraph::make_empty_graph(fr_edges[[nm]]$n, directed = TRUE)
  fr_graphs[[nm]] <- g
}
for (nm in names(fr_cfa_models)) fr_graphs[[nm]] <- fr_cfa_graph(fr_cfa_models[[nm]])
fr_rows <- list(); fr_edge_rows <- list(); fr_next <- list()
for (nm in names(fr_graphs)) {
  g <- fr_graphs[[nm]]
  el <- igraph::as_edgelist(g, names = FALSE)
  fr_edge_rows[[nm]] <- if (nrow(el)) data.frame(graph = nm, n = igraph::vcount(g), edge = seq_len(nrow(el)), from = el[, 1] - 1L, to = el[, 2] - 1L) else
    data.frame(graph = nm, n = igraph::vcount(g), edge = NA_integer_, from = NA_integer_, to = NA_integer_)
  for (s in c(1, 42, 2026)) {
    set.seed(s)
    co <- igraph::layout_with_fr(g, niter = 1000)
    nx <- runif(1)
    fr_rows[[length(fr_rows) + 1]] <- data.frame(graph = nm, seed = s, vertex = seq_len(nrow(co)) - 1L,
      x = sprintf("%.17g", co[, 1]), y = sprintf("%.17g", co[, 2]), next_runif = sprintf("%.17g", nx))
  }
}
ref("igraph_fr_edges", do.call(rbind, fr_edge_rows))
ref("igraph_fr_coordinates", do.call(rbind, fr_rows))
##########################################################################################
# IGRAPH FRUCHTERMAN-REINGOLD OPTIONS (start coordinates with coinciding vertices, weights, bounds, a larger graph)
##########################################################################################
fr_opt_rows <- list()
fr_opt <- function(case, g, seed, ...) {
  set.seed(seed)
  co <- igraph::layout_with_fr(g, ...)
  fr_opt_rows[[length(fr_opt_rows) + 1]] <<- data.frame(case = case, seed = seed, vertex = seq_len(nrow(co)) - 1L,
    x = sprintf("%.17g", co[, 1]), y = sprintf("%.17g", co[, 2]), next_runif = sprintf("%.17g", runif(1)))
}
g_path5 <- igraph::make_graph(c(1, 2, 2, 3, 3, 4, 4, 5), n = 5, directed = TRUE)
g_disc5 <- igraph::make_graph(c(1, 2, 3, 4), n = 5, directed = TRUE)
# vertices 1 and 2, and 4 and 5, start on the same spot: the C code draws a jitter for the pair
same_spot <- cbind(c(0, 0, 1, 2, 2), c(0, 0, 1, 3, 3))
fr_opt("coinciding_connected", g_path5, 5, coords = same_spot, niter = 100)
fr_opt("coinciding_disconnected", g_disc5, 5, coords = same_spot, niter = 100)
fr_opt("weights", g_path5, 3, weights = c(1, 2, 0.5, 3), niter = 300)
fr_opt("bounds", g_path5, 3, minx = rep(-1, 5), maxx = rep(1, 5), miny = rep(0, 5), maxy = rep(2, 5), niter = 300)
fr_opt("start_temp_niter", g_path5, 9, niter = 37, start.temp = 2.5)
g_ring40 <- igraph::make_graph(c(rbind(1:40, c(2:40, 1)), rbind(1:10, 21:30)), n = 40, directed = TRUE)
fr_opt("ring40", g_ring40, 11, niter = 200)
ref("igraph_fr_options", do.call(rbind, fr_opt_rows))
##########################################################################################
# ONE COLUMN NAMES AND K FOLD FAILURES
##########################################################################################
# Column names rwf gives with one column (artefacts of data.frame() of a one-column matrix), and where
# k_fold / k_sample fail: the error class and its message (xgboost's time stamp and stack trace cut off)
one_col <- function(case, x) data.frame(case = case, names = paste(names(x), collapse = "|"), nrow = nrow(x), ncol = ncol(x))
set.seed(1)
one_col_rows <- list(
  one_col("generate_data_normal_1", generate_data(nrows = 10, ncols = 1)),
  one_col("generate_data_uniform_1", generate_data(nrows = 10, ncols = 1, type = "uniform")),
  one_col("generate_data_other_1", generate_data(nrows = 3, ncols = 1, type = "other")),
  one_col("generate_data_one_row_1", generate_data(nrows = 1, ncols = 1)),
  one_col("generate_data_normal_3", generate_data(nrows = 4, ncols = 3)),
  one_col("generate_data_one_row_3", generate_data(nrows = 1, ncols = 3)),
  one_col("gcm_default_1", generate_correlation_matrix(nrows = 1)),
  one_col("gcm_default_2", generate_correlation_matrix(nrows = 2)),
  one_col("gcm_matrix_1", generate_correlation_matrix(matrix(1, 1, 1), nrows = 4)),
  one_col("gcm_matrix_2", generate_correlation_matrix(matrix(c(1, .5, .5, 1), 2), nrows = 4)),
  one_col("gcm_named_1", generate_correlation_matrix(matrix(1, 1, 1, dimnames = list("q", "q")), nrows = 4)),
  one_col("gcm_named_2", generate_correlation_matrix(matrix(c(1, .5, .5, 1), 2, dimnames = list(c("a", "b"), c("a", "b"))), nrows = 4))
)
ref("one_column_names", do.call(rbind, one_col_rows))
fail_case <- function(case, expr) {
  out <- utils::capture.output(res <- try(suppressWarnings(expr), silent = TRUE))
  if (!inherits(res, "try-error")) return(data.frame(case = case, class = "none", message = "", printed_folds = sum(grepl("^Fold Cases", out))))
  cond <- attr(res, "condition")
  msg <- sub("\n.*$", "", sub("^\\[[0-9:]+\\] ", "", conditionMessage(cond)))
  data.frame(case = case, class = class(cond)[1], message = msg, printed_folds = sum(grepl("^Fold Cases", out)))
}
ins5 <- df_insurance[1:5, ]
fo2 <- charges ~ age + bmi
bad_factor <- df_insurance; bad_factor$charges <- factor(bad_factor$charges)
bad_chr <- df_insurance; bad_chr$charges <- as.character(bad_chr$charges)
fail_rows <- list()
fc <- function(case, expr) { set.seed(1); fail_rows[[length(fail_rows) + 1]] <<- fail_case(case, expr) }
fc("k_fold_empty_fold_k10", k_fold(ins5, fo2, 10))
fc("k_fold_empty_fold_k6", k_fold(ins5, fo2, 6))
fc("k_fold_one_row_k2", k_fold(df_insurance[1, ], fo2, 2))
fc("k_fold_k5_ok", k_fold(ins5, fo2, 5))
fc("k_fold_no_rows", k_fold(df_insurance[0, ], fo2, 2))
fc("k_fold_missing_variable", k_fold(df_insurance, charges ~ age + zzz, 2))
fc("k_fold_k_float", k_fold(df_insurance, fo2, 2.5))
fc("k_fold_k_na", k_fold(df_insurance, fo2, NA))
fc("k_fold_factor_outcome", k_fold(bad_factor, fo2, 3))
fc("k_fold_character_outcome", k_fold(bad_chr, fo2, 3))
fc("k_sample_empty_fold", k_sample(ins5, fo2, 10))
fc("k_sample_k0", k_sample(df_insurance, fo2, 0))
fc("k_sample_k_float", k_sample(df_insurance, fo2, 2.5))
fc("k_sample_missing_variable", k_sample(df_insurance, charges ~ age + zzz, 1))
ref("k_fold_failures", do.call(rbind, fail_rows))
##########################################################################################
# TAG_POS: OPENNLP TOKENS AND POS TAGS OF MANY VARIED TEXTS
##########################################################################################
# pwf ports OpenNLP 1.5.3 (tokenizer and tagger) and must give the same string for every text. The texts
# cover punctuation, quotes, contractions, numbers, abbreviations, hyphens, URLs and e-mails, all caps,
# accents, long texts, one word and a text with no words (an error in rwf: kept as "ERROR: <message>").
# Writes tag_pos_texts (the texts, in order), tag_pos_expected (rwf's POStagged and POStags joined by a space)
# and tag_pos_spans (word offsets of the first 40 texts, from rwf's Maxent_Word_Token_Annotator).
tp_hand <- c(
  "The generated Lorem Ipsum is therefore always free from repetition.",
  "Hello, world!", "Hello", "Hi", "a", "I", "!", "?!", "...", "--", "42", "3.14", "-7", "1,000,000", "$5.99", "50%",
  "It's a dog's life, isn't it?", "I can't believe they're gone; we've tried.", "Don't, won't, shan't, y'all'd've.",
  "She said, \"I will go,\" and left.", "He asked 'why?' and nobody answered.", "\"Quoted.\"", "'Single'", "(parenthesis) [bracket] {brace}",
  "Dr. Smith met Mr. Jones and Mrs. Brown at 5 p.m. on Jan. 5th.", "The U.S.A. and the U.K. signed it.", "e.g. this, i.e. that, etc.",
  "Prof. A. B. Carter, Ph.D., works at M.I.T.", "St. Louis, Mt. Everest, Ft. Worth.",
  "state-of-the-art well-known twenty-one co-operate", "A long-term, high-risk, low-cost plan.", "re-enter pre-war post-war anti-hero",
  "Visit http://www.example.com/page?id=5&x=y for details.", "Mail john.doe@example.org or sales@shop.co.uk today.",
  "https://github.com/user/repo.git", "www.example.com", "user@example.com", "ftp://files.example.net/file.zip",
  "THIS IS ALL CAPS AND VERY LOUD.", "NASA and NATO and the FBI are agencies.", "IBM, AT&T, and P&G reported earnings.",
  "The caf\u00e9 serves cr\u00e8me br\u00fbl\u00e9e to na\u00efve tourists.", "\u00dcber-cool \u00e0 la carte fa\u00e7ade", "Z\u00fcrich, M\u00fcnchen, K\u00f8benhavn, Krak\u00f3w",
  "\u039a\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1 \u03ba\u03cc\u03c3\u03bc\u03b5", "Caf\u00e9 \u201cquoted\u201d \u2018single\u2019 \u2014 dash \u2013 en dash \u2026 ellipsis",
  "Prices rose 3.5% in 2023, up from 2.1% in 2022.", "He was born on 12/05/1990 at 10:30.", "Call 555-1234 or (555) 123-4567 now.",
  "The year 1999 was followed by 2000; 3 of 4 agreed.", "Page 3 of 10, section 2.1.4, item (a).", "1st 2nd 3rd 4th 21st", "x = y + 2 * (z - 1)",
  "The quick brown fox jumps over the lazy dog.", "Colorless green ideas sleep furiously.", "Time flies like an arrow; fruit flies like a banana.",
  "John gave Mary a book yesterday.", "Who did you see at the party last night?", "Run!", "Stop. Go. Wait.", "Yes, no, maybe so.",
  "What a wonderful day it is today!", "Please close the door when you leave.", "If it rains, we will stay home.",
  "The cat that chased the mouse that ate the cheese was black.", "Having finished the work, he went home.",
  "They have been working on it since morning.", "She will have been waiting for hours.", "I would have gone had I known.",
  "Apple Inc. announced a new iPhone in California on Tuesday.", "Barack Obama was born in Hawaii.", "London is the capital of England.",
  "Amazon, Google, and Microsoft lead cloud computing.", "The Beatles released Abbey Road in 1969.",
  "Tabs\tand\nnewlines\nare\twhitespace.", "  leading and trailing spaces  ", "multiple    spaces   between   words", "line one\nline two\n\nline four",
  "non\u00a0breaking\u00a0spaces here", "em\u2003space and thin\u2009space", "tab\tonly", "\u00a0", "word.", "word,", ".word", ",word", "word.word", "word,word", "word;word", "a.b.c.d",
  "end.Start of next", "no-space,after,commas", "a/b and/or c", "either/or choice", "and/or", "24/7 service", "AC/DC rocks", "R&D and Q&A sessions", "rock'n'roll", "o'clock",
  "Mc Donald's and McDonald's and O'Neil and d'Artagnan", "'Twas the night before Christmas.", "the '90s and the 1990's", "dogs' bones and children's toys",
  "a_b c_d snake_case_word", "CamelCaseWord and camelCase", "#hashtag @mention", "C++ and C# and F# programming", "node.js and ASP.NET", "3D 4K 5G 2FA", "COVID-19 and H1N1",
  "H2O and CO2 and O3", "10km 5kg 3m 100m2", "10 km, 5 kg, 3 m", "$1,234.56 \u00a3200 \u20ac300 \u00a550", "+1 (555) 000-0000", "2023-12-31T23:59:59Z", "v1.2.3-beta+build.5",
  "He said: \"Don't go (please)!\" [sic]", "Wait... what?! No way!!!", "Really?? Yes!!", "A -- B - C", "foo -- bar", "first, second; third: fourth.",
  "'s", "'", "\"", "``", "''", "` ` `", "...!?", "(", ")", "()", "[]", "{}", "<>", "<b>bold</b> and <i>italic</i>", "&amp; &lt; &gt; &quot;", "&#8364; &nbsp;",
  "100 percent sure", "one two three four five six seven eight nine ten", "twenty-one thirty-two forty-three", "first second third",
  "Is this the real life? Is this just fantasy?", "To be, or not to be, that is the question.", "All that glitters is not gold.",
  "It was the best of times, it was the worst of times.", "Call me Ishmael.", "In the beginning God created the heaven and the earth.",
  "Mary had a little lamb whose fleece was white as snow.", "Four score and seven years ago our fathers brought forth on this continent a new nation.",
  "Customers who bought this item also bought these products.", "Thank you for your order #12345; it ships in 3-5 business days.",
  "The meeting is scheduled for Monday, March 3rd, at 9:00 a.m. in Room 4B.", "Re: Fwd: Meeting notes (final) - v2",
  "lowercase sentence without a period at the end", "UPPERCASE and lowercase and MiXeD cAsE", "iPhone eBay iTunes YouTube PayPal",
  "The data show that p < .05 and r = .45, N = 120.", "Mean = 3.45 (SD = 1.2), t(98) = 2.31, p = .023.", "Figure 1. Results of the study (n = 50).",
  "In 2020, 45.6% of 1,200 respondents (n = 547) agreed.", "Section 3.2 describes the method; see also [1], [2-4].", "Smith et al. (2019) found no effect.",
  "Smith & Jones, 2010; Brown, 2012", "pp. 12-15, vol. 3, no. 2", "Fig. 3 shows the U-shaped curve.", "Mr. and Mrs. Smith's house", "the 5 o'clock news",
  "Tom's, Dick's, and Harry's", "its vs it's, their vs they're", "Whose is it? Who's there?", "gonna wanna gotta lemme", "cannot", "can not", "wouldn't've", "ain't",
  "Jim's going. Jim's gone. Jim's a doctor.", "I'd go. I'd gone. He'd better.", "We'll see. Well, well.", "I'm Im Ill I'll", "1/2 cup, 3/4 teaspoon", "50-50 chance", "9-to-5 job",
  "Hello    ", "    Hello", "Hello\n", "\nHello", "Hello\n\nWorld", "A\nB\nC", "Dear Sir or Madam,\n\nI am writing to complain.\n\nYours faithfully,\nJ. Smith",
  "The words are: apple, banana, cherry.", "Items: 1) one 2) two 3) three", "a) first b) second", "Q: What? A: That.", "Name: John; Age: 30; City: Paris.",
  "J. R. R. Tolkien", "T. S. Eliot and e. e. cummings", "U.S. Army", "Washington, D.C.", "N.Y.C.", "a.m. p.m. A.D. B.C.", "Inc. Ltd. Corp. Co.", "Jr. Sr. II III",
  "vs. v. approx. est. dept. govt.", "Jan. Feb. Mar. Apr. Aug. Sept. Oct. Nov. Dec.", "Mon. Tue. Wed. Thu. Fri.", "No. 5, Nos. 6-7", "etc., etc.; et al.",
  "okay", "OK", "ok.", "Ok, so", "yeah yeah yeah", "hmm... uh-huh. um, well", "lol omg wtf", "haha!!!", ":) :( ;-) :D", "<3 xoxo", "Good morning!!! How r u?",
  "\u201cSmart quotes\u201d are \u2018different\u2019 from \"straight\" ones.", "It\u2019s Jim\u2019s book.", "Don\u2019t go.", "caf\u00e9\u2019s menu", "\u00ab guillemets \u00bb and \u201e low quotes \u201c",
  "\u0391\u03b8\u03ae\u03bd\u03b1 \u03b5\u03af\u03bd\u03b1\u03b9 \u03b7 \u03c0\u03c1\u03c9\u03c4\u03b5\u03cd\u03bf\u03c5\u03c3\u03b1.", "\u041c\u043e\u0441\u043a\u0432\u0430 \u2014 \u0441\u0442\u043e\u043b\u0438\u0446\u0430", "\u4e2d\u6587\u5b57\u7b26 and English", "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8", "\u0645\u0631\u062d\u0628\u0627 world",
  "na\u00efve r\u00e9sum\u00e9", "fa\u00e7ade", "\u00fcber", "se\u00f1or ni\u00f1o", "\u00c5ngstr\u00f6m", "\u0141\u00f3d\u017a", "\u00e6on \u0153uvre", "stra\u00dfe", "\u00bfQu\u00e9 tal? \u00a1Hola!", "\u00a9 2023 Company\u2122 \u00ae", "5 \u00b0C and 10 \u00b0F, 3 \u00d7 4 = 12, 8 \u00f7 2", "\u03b1 + \u03b2 = \u03b3", "\u2211 x\u00b2 \u2264 \u221e",
  "Mix of Ascii and \u00e9\u00e8\u00ea\u00eb and \u00fc\u00f6\u00e4 and \u00f1 in one sentence.", "\u00c9COLE \u00c9L\u00c9MENTAIRE", "\u0130stanbul \u0131 \u015f \u011f"
)
tp_stems <- c("The old man", "A small child", "Our new manager", "The committee", "Several researchers", "My best friend", "Nobody", "The Prime Minister",
              "Young students", "The company's CEO", "She", "They", "Dr. Garcia", "The 3 largest banks", "Everyone in Paris")
tp_verbs <- c("quickly finished", "has never seen", "will probably buy", "didn't expect", "is looking for", "were discussing", "can easily explain", "must have forgotten",
              "carefully read", "has been building", "suddenly noticed", "rarely visits", "might reject", "keeps repeating", "was awarded")
tp_objects <- c("the long-awaited report", "a very expensive car", "$2.5 million in 2021", "three well-known books", "this ridiculous idea", "the e-mail from john@example.com",
                "their U.S. headquarters", "an old photo of St. Louis", "50% of the budget", "the new CEO's plan", "http://example.com/a?b=c", "\"the truth\"", "Mr. Brown's invention",
                "some high-quality data", "THE FINAL ANSWER")
tp_tails <- c(".", "!", "?", ", however.", " (see Figure 2).", " on Monday.", " in 1999, 2005 and 2010.", "; it didn't matter.", " -- really.", ": a surprise.", "...", " at 5 p.m.", " today", "")
set.seed(2024)
tp_gen <- vapply(seq_len(160), function(i) {
  paste0(sample(tp_stems, 1), " ", sample(tp_verbs, 1), " ", sample(tp_objects, 1), sample(tp_tails, 1))
}, character(1))
tp_two <- vapply(seq_len(30), function(i) paste(tp_gen[i], tp_gen[i + 30]), character(1))
tp_long <- c(paste(tp_gen[1:12], collapse = " "), paste(tp_gen[13:60], collapse = " "), paste(rep(tp_hand[1:40], 4), collapse = " "),
             paste(tp_hand[c(100:140)], collapse = "\n"), strrep("word ", 400), paste(tp_gen[61:100], collapse = "\n\n"))
tp_texts <- c(tp_hand, tp_gen, tp_two, tp_long, "", " ", "\n \t")
tp_run <- function(x) {
  res <- try(tag_pos(x), silent = TRUE)
  if (inherits(res, "try-error")) return(c(POStagged = paste("ERROR:", sub("\n$", "", conditionMessage(attr(res, "condition")))), POStags = ""))
  c(POStagged = res$POStagged, POStags = paste(res$POStags, collapse = " "))
}
tp_out <- t(vapply(tp_texts, tp_run, character(2)))
stopifnot(length(tp_texts) >= 300)
ref("tag_pos_texts", data.frame(text = tp_texts))
ref("tag_pos_expected", data.frame(POStagged = unname(tp_out[, 1]), POStags = unname(tp_out[, 2])))
# the word spans (R positions, 1-based, ends included) from the word tokenizer on the whole text
tp_span_rows <- lapply(seq_len(min(40, length(tp_hand))), function(i) {
  s <- NLP::as.String(tp_hand[i])
  a <- NLP::annotate(s, openNLP::Maxent_Word_Token_Annotator(), NLP::Annotation(1L, "sentence", 1L, nchar(s)))
  w <- a[a$type == "word"]
  if (!length(w$start)) return(NULL)
  data.frame(text_id = i, start = w$start, end = w$end)
})
ref("tag_pos_spans", do.call(rbind, tp_span_rows))
##########################################################################################
# TAG_POS: CHARACTERS ABOVE U+FFFF (EMOJI) AND MORE NEW TEXTS
##########################################################################################
# Java (rJava) counts a character above U+FFFF as two units and R as one: rwf's words are shifted
# after one, words that end past the text get no tag, and sprintf() recycles the tags or stops.
# pwf copies this. Also new texts: punctuation, numbers, quotes, abbreviations, several sentences,
# empty text, "NA" and non-ASCII letters. Writes tag_pos_more (text, POStagged and POStags as in
# tag_pos_expected; errors as "ERROR: <message>").
tm_run <- function(x) {
  res <- try(tag_pos(x), silent = TRUE)
  if (inherits(res, "try-error")) {
    return(c(POStagged = paste("ERROR:", sub("\n$", "", conditionMessage(attr(res, "condition")))),
             POStags = ""))
  }
  c(POStagged = res$POStagged, POStags = paste(res$POStags, collapse = " "))
}
tm_e1 <- "\U{1F600}"; tm_e2 <- "\U{1F355}"; tm_e3 <- "\U{1F44D}"; tm_e4 <- "\U{1F389}"
tm_e5 <- "\U{1F602}"
tm_emoji <- c(tm_e1, paste0(tm_e1, tm_e1), paste(tm_e1, tm_e1), paste("Hello", tm_e1, "world"),
  paste("I love pizza", tm_e2, "so much."), paste0("a", tm_e1, "b"), paste("Great job!", tm_e3),
  paste(tm_e3, "Great job!"), paste0("Wow", tm_e4), paste0(tm_e4, "Wow"),
  paste("Smile :)", tm_e1, "and laugh", tm_e5, "."), paste0(tm_e3, "\U{1F3FD}"),
  "\U{1F468}\u200d\U{1F469}\u200d\U{1F467}", "\U{1F1EC}\U{1F1F7} Greece",
  "\U{1D400}\U{1D401}C bold math", "\U{20000} CJK B", paste0("Done.", tm_e1), paste0(tm_e1, "."),
  paste("x", tm_e1), paste(tm_e1, "x"),
  paste("The cat", tm_e1, "sat on the mat. It was happy", tm_e5, "!"),
  paste("One", tm_e1, "two", tm_e1, "three", tm_e1, "four."), paste0("It's ", tm_e1, "'s fault."),
  paste0("(", tm_e1, ")"), paste0("\"", tm_e1, "\""), paste("Price: $5", tm_e2),
  paste(tm_e1, tm_e1, tm_e1, tm_e1), paste0(tm_e1, tm_e1, tm_e1, tm_e1), paste("a b c d", tm_e1),
  paste("A", tm_e1, "B"), "\U{1F4A9}", paste0(tm_e1, "\n", tm_e1),
  paste("Dr. Smith", tm_e1, "met Mr. Jones."), paste("U.S.A.", tm_e1, "U.K."),
  paste("Line one", tm_e1, "\nLine two."), paste0(" ", tm_e1, " "),
  paste0("first ", tm_e1, "\nsecond line."), paste0(tm_e1, "\nNA"), paste0("ok\n", tm_e1, "\nfine"))
# sentences with one to three characters above U+FFFF (and two below, as controls) at random places
tm_base <- c("The quick brown fox jumps over the lazy dog.", "I can't believe it's already 5 p.m.!",
  "Dr. Who said: \"Run!\" and we ran.", "Prices rose 3.5% in 2023.",
  "She bought 2 apples, 3 pears and a melon.", "Is this real? Yes. No. Maybe.",
  "Mr. O'Neil's car (a red one) broke down.", "We'll meet at the caf\u00e9 tomorrow.")
tm_chars <- c(tm_e1, tm_e2, tm_e3, tm_e4, tm_e5, "\U{1D400}", "\U{20000}", "\U{1F1EC}\U{1F1F7}",
  "\U{1F44D}\U{1F3FD}", "\u2764", "\u263A")
set.seed(11)
tm_gen <- character(0)
for (i in 1:90) {
  b <- sample(tm_base, 1)
  for (x in sample(tm_chars, sample(1:3, 1), replace = TRUE)) {
    pos <- sample(0:nchar(b), 1)
    sep <- sample(c("", " "), 1)
    b <- paste0(substr(b, 1, pos), sep, x, sep, substr(b, pos + 1, nchar(b)))
  }
  tm_gen <- c(tm_gen, b)
}
tm_new <- c("Hello!!! Are you there???", "Wait -- what?",
  "\u201cNested 'quotes' inside\u201d, he said.", "'Quoted', \"double\", `back`",
  "He paid $3.50, \u20ac4,00 and \u00a35.", "Call 1-800-555-0199 before 9:30pm.",
  "It costs 1.000,50 EUR in Germany.", "Room 101, Floor 2B, Building C-3.",
  "Pi is about 3.14159 and e about 2.71828.", "The 1990s, '80s and the 21st century.",
  "Roman numerals: IV, IX, XL, MCMXCIX.", "Ratio 3:2 and 16:9 screens.",
  "Temperature: -5.5 degrees.", "+44 20 7946 0958",
  "Gen. Patton, Capt. Kirk, Sgt. Pepper and Lt. Dan.", "Calif. Mass. Penn. Wash.",
  "The co. was founded in 1999 by Smith et al.", "e.g., i.e., viz., cf., ibid.",
  "approx. 5 min. walk", "a.k.a. the Boss", "U.N. and E.U. officials met.",
  "First sentence. Second sentence! Third sentence? Fourth.",
  "He left. She stayed.\nThey argued.\n\nThe end.", "One.Two.Three.", "Yes!No?Maybe.",
  "Short. Very short. Shortest.", "", " ", "\t\n", "NA", "na", "N/A", "null",
  "Fran\u00e7ois et Ren\u00e9e mang\u00e8rent des cr\u00eapes.", "Gr\u00fc\u00dfe aus K\u00f6ln!",
  "\u00deetta er \u00edslenska.", "Ti\u1ebfng Vi\u1ec7t c\u00f3 d\u1ea5u.",
  "Za\u017c\u00f3\u0142\u0107 g\u0119\u015bl\u0105 ja\u017a\u0144.",
  "\u00c7ok g\u00fczel, te\u015fekk\u00fcrler.",
  paste0("\u039f \u03a3\u03c9\u03ba\u03c1\u03ac\u03c4\u03b7\u03c2 \u03ae\u03c4\u03b1\u03bd ",
         "\u03c6\u03b9\u03bb\u03cc\u03c3\u03bf\u03c6\u03bf\u03c2."),
  "cafe\u0301 with a combining accent", "zero\u200bwidth space", "soft\u00adhyphen",
  "\ufeffBOM at the start", "line\u2028separator", "CRLF line\r\nending", "C:\\Users\\me\\file.txt",
  "--verbose -v --help", "<a href='x.html'>link</a>", "key=value&other=2",
  "Supercalifragilisticexpialidocious", "antidisestablishmentarianism is long", "ALLCAPSWORD",
  "a1b2c3", "x86_64 and arm64", "Mr.", "U.S.", "etc.", "5.", "...hello", "hello...", "(hello)",
  "[1]", "#1", "@home", "50%-off", "pre-2000", "covid19", "It's", "isn't", "o'er", "'em", "y'know",
  "goin'", "rock 'n' roll", "\u2018Tis", "she\u2019ll", "Jones'", "Jones's", "I.B.M.", "A.",
  "a. b. c.", "Q.E.D.", "1.2.3", "1,2,3", "1;2;3", "1/2/3", "1-2-3", "1+2=3", "100,000.00", "0.5",
  ".5", "5.0e-3", "\u00bd \u00be \u2153", "\u2460 \u2461", "x\u00b2 + y\u00b3",
  "\u00a7 12 and \u00b6 3", "\u2122 \u00ae \u00a9", "\u2022 bullet \u2023 point",
  "\u2014em dash\u2014", "en\u2013dash", "\u2026", "\u00bfS\u00ed?", "\u00a1No!")
tm_texts <- c(tm_emoji, tm_gen, tm_new)
tm_out <- t(vapply(tm_texts, tm_run, character(2)))
ref("tag_pos_more", data.frame(text = tm_texts, POStagged = unname(tm_out[, 1]),
                               POStags = unname(tm_out[, 2])))
##########################################################################################
# RNG DEGENERATE CASES AND DURBIN-WATSON EDGE CASES (rnorm/runif/sample.int degenerate arguments; car::durbinWatsonTest on tiny and saturated fits)
##########################################################################################
# 1. rng_degenerate: value, warning, error and the next runif(1) (the draws consumed) after set.seed(5), per case.
# 2. rng_dw_degenerate: the fits listed in dwd_specs; r, dw, p, residuals and the generator state. Residuals, dw and p
#    of fits with an explanatory variable depend on the BLAS of the R that runs this (R's own noise: OpenBLAS and the
#    reference BLAS differ for about a tenth of the fits with 1 to 3 residual degrees of freedom), so the columns
#    *_refblas come from a child R run with the reference BLAS (LD_PRELOAD); pwf reproduces those bit for bit.
#    Fits with only an intercept give the same in both (column p_same_blas tells).
rd_cases <- list(
  "rnorm(3,0,0)" = quote(rnorm(3, 0, 0)), "rnorm(3,Inf,1)" = quote(rnorm(3, Inf, 1)),
  "rnorm(3,-Inf,0)" = quote(rnorm(3, -Inf, 0)), "rnorm(3,NaN,1)" = quote(rnorm(3, NaN, 1)),
  "rnorm(3,NA,1)" = quote(rnorm(3, NA, 1)), "rnorm(3,0,-1)" = quote(rnorm(3, 0, -1)),
  "rnorm(3,0,NaN)" = quote(rnorm(3, 0, NaN)), "rnorm(3,0,Inf)" = quote(rnorm(3, 0, Inf)),
  "rnorm(3,Inf,Inf)" = quote(rnorm(3, Inf, Inf)), "rnorm(0)" = quote(rnorm(0)), "rnorm(-1)" = quote(rnorm(-1)),
  "rnorm(NA_real_)" = quote(rnorm(NA_real_)), "rnorm(2.7)" = quote(rnorm(2.7)), "rnorm(0.5)" = quote(rnorm(0.5)),
  "rnorm(c(1,2,3))" = quote(rnorm(c(1, 2, 3))), "rnorm(4,c(0,1),c(0,1))" = quote(rnorm(4, c(0, 1), c(0, 1))),
  "rnorm(4,0,c(1,0,-1,1))" = quote(rnorm(4, 0, c(1, 0, -1, 1))), "rnorm(3,numeric(0))" = quote(rnorm(3, numeric(0))),
  "rnorm(3,0,numeric(0))" = quote(rnorm(3, 0, numeric(0))), "rnorm(2,c(0,1,2),1)" = quote(rnorm(2, c(0, 1, 2), 1)),
  "rnorm(Inf)" = quote(rnorm(Inf)), "rnorm(0,numeric(0))" = quote(rnorm(0, numeric(0))),
  "rnorm(3,c(Inf,0,NaN),c(1,0,1))" = quote(rnorm(3, c(Inf, 0, NaN), c(1, 0, 1))),
  "runif(3,1,1)" = quote(runif(3, 1, 1)), "runif(3,2,1)" = quote(runif(3, 2, 1)),
  "runif(3,-Inf,1)" = quote(runif(3, -Inf, 1)), "runif(3,0,Inf)" = quote(runif(3, 0, Inf)),
  "runif(3,NA,1)" = quote(runif(3, NA, 1)), "runif(0)" = quote(runif(0)),
  "runif(4,c(0,1),c(1,1))" = quote(runif(4, c(0, 1), c(1, 1))), "runif(4,c(0,5,1),c(1,1,2))" = quote(runif(4, c(0, 5, 1), c(1, 1, 2))),
  "runif(3,numeric(0),1)" = quote(runif(3, numeric(0), 1)), "runif(2.5)" = quote(runif(2.5)), "runif(-2)" = quote(runif(-2)),
  "runif(NA_real_)" = quote(runif(NA_real_)), "runif(c(5,5))" = quote(runif(c(5, 5))),
  "sample(5,0)" = quote(sample(5, 0)), "sample.int(0)" = quote(sample.int(0)), "sample.int(0,0)" = quote(sample.int(0, 0)),
  "sample.int(1,1,TRUE)" = quote(sample.int(1, 1, TRUE)), "sample.int(1,3,TRUE)" = quote(sample.int(1, 3, TRUE)),
  "sample.int(1,1)" = quote(sample.int(1, 1)), "sample.int(5,0,TRUE)" = quote(sample.int(5, 0, TRUE)),
  "sample.int(5,-1)" = quote(sample.int(5, -1)), "sample.int(5,6)" = quote(sample.int(5, 6)),
  "sample.int(5,6,TRUE)" = quote(sample.int(5, 6, TRUE)), "sample.int(-1)" = quote(sample.int(-1)),
  "sample.int(NaN)" = quote(sample.int(NaN)), "sample.int(5,NaN)" = quote(sample.int(5, NaN)),
  "sample.int(Inf)" = quote(sample.int(Inf)), "sample.int(5,Inf)" = quote(sample.int(5, Inf)),
  "sample.int(2.7,2)" = quote(sample.int(2.7, 2)), "sample.int(5,2.7)" = quote(sample.int(5, 2.7)),
  "sample.int(5,-0.5)" = quote(sample.int(5, -0.5)), "sample.int(0.5)" = quote(sample.int(0.5)),
  "sample.int(0,1,TRUE)" = quote(sample.int(0, 1, TRUE)), "sample(numeric(0))" = quote(sample(numeric(0))),
  "sample(numeric(0),1)" = quote(sample(numeric(0), 1)), "sample(0.5)" = quote(sample(0.5)),
  "sample(c('a'),1)" = quote(sample("a", 1)),
  "sample(5,3,prob=c(1,0,0,0,0))" = quote(sample(5, 3, prob = c(1, 0, 0, 0, 0))),
  "sample(3,2,prob=c(1,-1,1))" = quote(sample(3, 2, prob = c(1, -1, 1))),
  "sample(3,2,prob=c(0,0,0))" = quote(sample(3, 2, prob = c(0, 0, 0))),
  "sample(3,2,prob=c(1,NA,1))" = quote(sample(3, 2, prob = c(1, NA, 1))),
  "sample(3,2,prob=c(1,1))" = quote(sample(3, 2, prob = c(1, 1))),
  "sample(3,3,TRUE,prob=c(0,0,0))" = quote(sample(3, 3, TRUE, prob = c(0, 0, 0))),
  "sample.int(1e10,2)" = quote(sample.int(1e10, 2)), "sample.int(5e15,2)" = quote(sample.int(5e15, 2)),
  # sample.int's useHash path (do_sample2) coerces size with asInteger(), which warns out of the integer range;
  # do_sample uses asVecSize(); prob goes through asInteger() of n and size
  "sample.int(Inf,2)" = quote(sample.int(Inf, 2)), "sample.int(1e10,3e9)" = quote(sample.int(1e10, 3e9)),
  "sample.int(NaN,2,TRUE)" = quote(sample.int(NaN, 2, TRUE)), "sample.int(Inf,2,prob=1)" = quote(sample.int(Inf, 2, prob = 1)),
  "sample.int(5,TRUE)" = quote(sample.int(5, TRUE)), "sample.int(1e8,TRUE)" = quote(sample.int(1e8, TRUE)),
  "sample.int(1,1,prob=1)" = quote(sample.int(1, 1, prob = 1)), "sample.int(1,3,TRUE,prob=1)" = quote(sample.int(1, 3, TRUE, prob = 1)),
  "sample(NULL)" = quote(sample(NULL))
)
rd_rows <- list()
for (nm in names(rd_cases)) {
  set.seed(5)
  warn <- ""
  err <- ""
  val <- tryCatch(withCallingHandlers(eval(rd_cases[[nm]]), warning = function(w) { warn <<- conditionMessage(w); invokeRestart("muffleWarning") }),
                  error = function(e) { err <<- conditionMessage(e); numeric(0) })
  rd_rows[[nm]] <- data.frame(label = nm, values = paste(if (is.character(val)) val else sprintf("%.17g", val), collapse = ";"), warning = warn,
                              error = err, next_runif = sprintf("%.17g", runif(1)))
}
ref("rng_degenerate", do.call(rbind, rd_rows))
dwd_specs <- list(c(1, 0), c(2, 0), c(2, 1), c(2, 2), c(3, 0), c(3, 1), c(3, 2), c(3, 3), c(4, 0), c(4, 1), c(4, 2), c(4, 3),
                  c(5, 0), c(5, 1), c(5, 2), c(5, 3), c(5, 4), c(6, 0), c(6, 4), c(6, 5), c(8, 0), c(8, 6), c(12, 0), c(12, 9), c(15, 12))
dwd_run <- function(specs, out_file) {
  suppressPackageStartupMessages(library(car))
  set.seed(20261221)
  rows <- list()
  id <- 0
  for (sp in specs) for (rep in 1:3) {
    id <- id + 1
    n <- sp[1]; k <- sp[2]
    d <- as.data.frame(matrix(round(rnorm(n * (k + 1)), 3), n))
    names(d) <- c(if (k) paste0("x", 1:k), "y")
    f <- if (k == 0) y ~ 1 else as.formula(paste("y ~", paste0("x", 1:k, collapse = "+")))
    m <- lm(f, data = d)
    state <- .Random.seed
    set.seed(100 + id)
    r <- suppressWarnings(durbinWatsonTest(m))
    nx <- runif(1)
    assign(".Random.seed", state, envir = globalenv())
    rows[[id]] <- data.frame(id = id, n = n, k = k, df = m$df.residual, seed = 100 + id, y = paste(sprintf("%a", d$y), collapse = ";"),
      X = paste(sprintf("%a", as.vector(model.matrix(m))), collapse = ";"), resid = paste(sprintf("%a", residuals(m)), collapse = ";"),
      r = sprintf("%a", r$r), dw = sprintf("%a", r$dw), p = r$p, next_runif = sprintf("%a", nx))
  }
  utils::write.csv(do.call(rbind, rows), out_file, row.names = FALSE)
}
dwd_here <- tempfile(fileext = ".csv")
dwd_child <- tempfile(fileext = ".csv")
dwd_run(dwd_specs, dwd_here)
dwd_script <- tempfile(fileext = ".R")
writeLines(c(paste("dwd_run <-", deparse(dwd_run)[1]), deparse(dwd_run)[-1], paste0("dwd_run(", paste(deparse(dwd_specs), collapse = ""), ", commandArgs(TRUE)[1])")), dwd_script)
dwd_blas <- "/usr/lib/x86_64-linux-gnu/blas/libblas.so.3 /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3"
dwd_status <- system2(file.path(R.home("bin"), "Rscript"), c(shQuote(dwd_script), shQuote(dwd_child)),
                      env = c(paste0("LD_PRELOAD=", shQuote(dwd_blas), ""), paste0("R_LIBS=", paste(.libPaths(), collapse = ":"))))
stopifnot(dwd_status == 0, file.exists(dwd_child))
dwd_a <- utils::read.csv(dwd_here, colClasses = "character")
dwd_b <- utils::read.csv(dwd_child, colClasses = "character")
stopifnot(identical(dwd_a$X, dwd_b$X), identical(dwd_a$y, dwd_b$y))
dwd_out <- dwd_b[, c("id", "n", "k", "df", "seed", "y", "X")]
for (col in c("resid", "r", "dw", "p", "next_runif")) dwd_out[[paste0(col, "_refblas")]] <- dwd_b[[col]]
dwd_out$p_same_blas <- identical_p <- (dwd_a$p == dwd_b$p) | (is.na(dwd_a$p) & is.na(dwd_b$p))
dwd_out$resid_same_blas <- dwd_a$resid == dwd_b$resid
ref("rng_dw_degenerate", dwd_out)
##########################################################################################
# CFA ORDINAL SCALE ROWS (theta with a fixed or equal loading, categories of a factor, auto-detected ordered factors)
##########################################################################################
# In theta lavaan lists the ~*~ rows of modificationIndices too; they are NA unless a fixed or labelled loading
# makes freeing the scale informative (the rows of eq_t: x2 and x3). Data: the Holzinger-Swineford items cut into
# 4 quantile categories.
sr_hs <- lavaan::HolzingerSwineford1939[, paste0("x", 1:6)]
sr_data <- data.frame(lapply(sr_hs, function(x) as.integer(cut(x, stats::quantile(x, 0:4 / 4), include.lowest = TRUE))))
ref("cfa_scale_data", sr_data)
sr_cases <- list(
  eq_t = list(model = "F =~ x1 + a*x2 + a*x3 + x4 + x5 + x6", args = list(parameterization = "theta")),
  fix1_t = list(model = "F =~ x1 + 1*x2 + x3 + x4 + x5 + x6", args = list(parameterization = "theta")),
  fixrc_t = list(model = "F =~ x1 + 0.7*x2 + x3 + x4 + x5 + x6; x1 ~~ x3", args = list(parameterization = "theta")),
  slvfix_t = list(model = "F =~ x1 + 0.7*x2 + x3 + x4 + x5 + x6", args = list(parameterization = "theta", std.lv = TRUE)),
  eq2f_t = list(model = "visual =~ x1 + a*x2 + b*x3; textual =~ x4 + a*x5 + b*x6", args = list(parameterization = "theta")),
  fixfirst_t = list(model = "F =~ 0.8*x1 + x2 + x3 + x4 + x5 + x6", args = list(parameterization = "theta")))
for (case in names(sr_cases)) {
  spec <- sr_cases[[case]]
  fit <- suppressWarnings(do.call(lavaan::cfa, c(list(spec$model, data = sr_data, ordered = TRUE), spec$args)))
  ref(paste0("cfa_scale_", case, "_mi"), suppressWarnings(report_cfa(fit)$modification_indices))
}
# The category order of a factor: lavaan takes the order of the levels, not the sorted labels. The labels sort
# in the reverse order of their meaning, so a pwf that sorted them would get other thresholds.
sr_items <- paste0("E", 1:5)
sr_values <- read.csv(file.path(out_dir, "lavaan_data.csv"))[, sr_items]
sr_labels <- c("zz_low", "y", "x", "w", "v")
sr_text <- data.frame(lapply(sr_values, function(x) sr_labels[x]))
ref("cfa_scale_factor_data", sr_text)
sr_model <- "E =~ E1 + E2 + E3 + E4 + E5"
sr_asc <- data.frame(lapply(sr_text, function(x) factor(x, levels = sr_labels, ordered = TRUE)))
sr_rev <- data.frame(lapply(sr_text, function(x) factor(x, levels = rev(sr_labels), ordered = TRUE)))
ref("cfa_scale_factor_asc_parameters", lavaan::parameterEstimates(lavaan::cfa(sr_model, data = sr_asc), standardized = TRUE))
ref("cfa_scale_factor_asc_thresholds", data.frame(name = names(lavaan::coef(lavaan::cfa(sr_model, data = sr_asc))),
                                                  value = as.numeric(lavaan::coef(lavaan::cfa(sr_model, data = sr_asc)))))
ref("cfa_scale_factor_rev_thresholds", data.frame(name = names(lavaan::coef(lavaan::cfa(sr_model, data = sr_rev))),
                                                  value = as.numeric(lavaan::coef(lavaan::cfa(sr_model, data = sr_rev)))))
# An improper solution (x1 gets a negative residual variance): lavPredict gives NaN for every case.
sr_heywood <- suppressWarnings(lavaan::cfa("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; x1 ~~ x2", data = sr_data, ordered = TRUE))
ref("cfa_scale_heywood_predict", suppressWarnings(as.data.frame(lavaan::lavPredict(sr_heywood))))
# Factor scores of chains of residual covariances: lavaan scores three or more correlated indicators
# together by its GHK integration (fixed lattice points, no random numbers), two by their bivariate
# probability.
sr_chain_model <- "F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ x2; x2 ~~ x3"
sr_chains <- list(
  chain = list(model = sr_chain_model, args = list()),
  chain_t = list(model = sr_chain_model, args = list(parameterization = "theta")),
  chain4 = list(model = paste0(sr_chain_model, "; x3 ~~ x4"), args = list()),
  pairs = list(model = "F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ x2; x3 ~~ x4", args = list()),
  # a block whose THETA is not positive definite: lavaan warns and scores its items one by one
  npd = list(model = "F =~ x1 + x2 + x3 + x4 + x5 + x6; x1 ~~ 0.9*x2; x2 ~~ x3", args = list()))
for (case in names(sr_chains)) {
  spec <- sr_chains[[case]]
  fit <- do.call(lavaan::cfa, c(list(spec$model, data = sr_data, ordered = TRUE), spec$args))
  ref(paste0("cfa_scale_", case, "_predict"), as.data.frame(lavaan::lavPredict(fit)))
}
##########################################################################################
# GTOOLS MIXEDSORT
##########################################################################################
# gtools::mixedsort of random texts made of digits, signs, points, e and letters (numbers with a sign, decimals
# and exponents, text pieces), one row per element: the case, the input in its order and the sorted output; and
# cdf()'s MIN and MAX of text columns, which come from mixedsort. Text pieces are collated, so run this in an
# English UTF-8 locale (R sorts with ICU there; the C locale orders "+", "-" and "." differently).
set.seed(20261221)
ms_alphabet <- c(as.character(0:9), "-", ".", "e", "a", "b", "x", "+")
ms_rows <- list()
for (ms_case in 1:300) {
  ms_n <- sample(2:8, 1)
  ms_v <- unique(vapply(1:ms_n, function(i) paste(sample(ms_alphabet, sample(1:5, 1), replace = TRUE), collapse = ""), ""))
  ms_rows[[ms_case]] <- data.frame(case = ms_case, input = ms_v, sorted = gtools::mixedsort(ms_v))
}
ref("gtools_mixedsort", do.call(rbind, ms_rows))
ms_df <- data.frame(a = c("-2", "-1", "0", "1", "2", "10", "9", NA),
                    b = factor(c("x-1", "x-10", "x2", "x", "a", "B", "b", "A")),
                    c = c("2.", "2", "-.5", "1e3", "", "z", "Z", "-x"), stringsAsFactors = FALSE)
ref("gtools_mixedsort_cdf", cdf(ms_df)$check[, c("NAMES", "MIN", "MAX")])
##########################################################################################
# RNG ALPHA EDGE CASES (rwf::report_alpha through psych::alpha: 2 and 3 items, NA, reversed keys, degenerate resamples, R's errors)
##########################################################################################
# Every case runs under set.seed(seed) with options(mc.cores = 1); the data are written too (long format: case, row,
# column, value; "NA" is NA), the four result tables, the error (NA when none), the warnings in order and the
# generator state afterwards (3 runif). The last 60 cases are random small data (n 3-30, 2-6 items, 2-5 categories, NA,
# reversals, bootstrap of 1-25 draws): most have a degenerate resample or a singular correlation matrix. Three of them
# (s003, s013, s016) are left out: their correlation matrix is exactly singular and R's own answer depends on the
# BLAS (the sign of a rounding error of 1e-16). The same holds for cases with nsub <= nvar, which are not here.
rng_alphaedge_op <- options(mc.cores = 1)
rng_alphaedge_mk <- function(n, p, k = 5, rho = .6, na = 0, seed = 1) {
  set.seed(seed); z <- rnorm(n); m <- sapply(1:p, function(j) rho * z + sqrt(1 - rho^2) * rnorm(n))
  d <- as.data.frame(apply(m, 2, function(v) as.integer(cut(v, quantile(v, seq(0, 1, length = k + 1)), include.lowest = TRUE))))
  names(d) <- paste0("X", 1:p)
  if (na > 0) { set.seed(seed + 100); m <- as.matrix(d); m[sample(length(m), na)] <- NA; d <- as.data.frame(m) }
  d }
rng_alphaedge_cases <- list()
rng_alphaedge_add <- function(name, df, key = NULL, seed = 1, n.iter = 1, reverse = NULL,
                              mini = NULL, maxi = NULL, cumulative = FALSE, questions = NULL,
                              check.keys = NULL)
  rng_alphaedge_cases[[name]] <<- list(df = df, key = key, seed = seed, n.iter = n.iter,
                                       reverse = reverse, mini = mini, maxi = maxi,
                                       cumulative = cumulative, questions = questions,
                                       check.keys = check.keys)
rng_alphaedge_bin <- function(n, p, seed, na = 0) { set.seed(seed); d <- as.data.frame(matrix(rbinom(n * p, 1, .5), n, p)); names(d) <- paste0("X", 1:p); if (na) { m <- as.matrix(d); m[sample(n * p, na)] <- NA; d <- as.data.frame(m) }; d }
rng_alphaedge_big <- rng_alphaedge_mk(300, 6, k = 5, na = 120, seed = 11, rho = .4)
rng_alphaedge_d6 <- rng_alphaedge_mk(40, 6, na = 0); rng_alphaedge_d6na <- rng_alphaedge_mk(40, 6, na = 15, seed = 3)
rng_alphaedge_add("two_items", rng_alphaedge_d6[, 1:2]); rng_alphaedge_add("two_items_na", rng_alphaedge_d6na[, 1:2]); rng_alphaedge_add("two_items_cum", rng_alphaedge_d6[, 1:2], cumulative = TRUE)
rng_alphaedge_add("two_items_boot", rng_alphaedge_d6[, 1:2], n.iter = 6, seed = 5); rng_alphaedge_add("two_items_na_boot", rng_alphaedge_d6na[, 1:2], n.iter = 6, seed = 6)
rng_alphaedge_add("two_items_rev", rng_alphaedge_d6[, 1:2], reverse = list(dimension = c(1, -1)), n.iter = 3)
rng_alphaedge_add("three_items", rng_alphaedge_d6[, 1:3], n.iter = 5, seed = 2); rng_alphaedge_add("three_items_na", rng_alphaedge_d6na[, 1:3], n.iter = 5, seed = 3)
rng_alphaedge_add("three_items_na_rev", rng_alphaedge_d6na[, 1:3], reverse = list(dimension = c(-1, 1, 1)), mini = 1, maxi = 5, n.iter = 4, seed = 4)
rng_alphaedge_add("rev_empirical", rng_alphaedge_d6[, 1:4], reverse = list(dimension = c(1, -1, 1, -1)), n.iter = 3)
rng_alphaedge_add("six_two_scales", rng_alphaedge_d6na, key = list(a = c("X1", "X2"), b = c("X3", "X4", "X5"), c = "X6"), n.iter = 4, seed = 8)
rng_alphaedge_add("negative_items", transform(rng_alphaedge_d6[, 1:4], X2 = 6 - X2), n.iter = 1)
rng_alphaedge_add("questions", rng_alphaedge_d6[, 1:3], questions = list(dimension = c("q one", "q two", "q three")))
rng_alphaedge_add("const_item", transform(rng_alphaedge_d6[, 1:4], X3 = 3L), n.iter = 3, seed = 3)
rng_alphaedge_add("const_item_two", transform(rng_alphaedge_d6[, 1:3], X3 = 3L), n.iter = 1)
rng_alphaedge_add("const_two_of_three", transform(rng_alphaedge_d6[, 1:3], X2 = 2L, X3 = 3L), n.iter = 1)
rng_alphaedge_add("all_na_item", transform(rng_alphaedge_d6[, 1:4], X4 = NA_integer_), n.iter = 1)
rng_alphaedge_add("n1", rng_alphaedge_d6[1, 1:3]); rng_alphaedge_add("n2", rng_alphaedge_d6[1:2, 1:3]); rng_alphaedge_add("n3", rng_alphaedge_d6[1:3, 1:3]); rng_alphaedge_add("n3_boot", rng_alphaedge_d6[1:3, 1:3], n.iter = 6, seed = 1)
rng_alphaedge_add("n2_two_items", rng_alphaedge_d6[1:2, 1:2]); rng_alphaedge_add("n3_two_items", rng_alphaedge_d6[1:3, 1:2]); rng_alphaedge_add("n3_two_boot", rng_alphaedge_d6[1:3, 1:2], n.iter = 6)
rng_alphaedge_add("bin5x3_boot", rng_alphaedge_bin(5, 3, 1), n.iter = 30, seed = 1)
rng_alphaedge_add("bin6x4_boot", rng_alphaedge_bin(6, 4, 2), n.iter = 30, seed = 2)
rng_alphaedge_add("bin5x5_boot", rng_alphaedge_bin(5, 5, 3), n.iter = 30, seed = 3)
rng_alphaedge_add("bin4x5_boot", rng_alphaedge_bin(4, 5, 4), n.iter = 30, seed = 4)
rng_alphaedge_add("bin8x4na_boot", rng_alphaedge_bin(8, 4, 5, na = 6), n.iter = 30, seed = 5)
rng_alphaedge_add("bin5x3na_boot", rng_alphaedge_bin(5, 3, 6, na = 3), n.iter = 30, seed = 6)
rng_alphaedge_add("bin5x2_boot", rng_alphaedge_bin(5, 2, 7), n.iter = 30, seed = 7)
rng_alphaedge_add("bin6x2na_boot", rng_alphaedge_bin(6, 2, 8, na = 3), n.iter = 30, seed = 8)
rng_alphaedge_add("ord10x4_boot", rng_alphaedge_mk(10, 4, k = 3, seed = 9), n.iter = 30, seed = 9)
rng_alphaedge_add("ord8x6na_boot", rng_alphaedge_mk(8, 6, k = 3, na = 8, seed = 10), n.iter = 30, seed = 10)
rng_alphaedge_add("short_keys", rng_alphaedge_d6[, 1:4], reverse = list(dimension = 2), n.iter = 3)
rng_alphaedge_add("short_keys_two", rng_alphaedge_d6[, 1:4], reverse = list(dimension = c(2, 4)), mini = 1, maxi = 5)
rng_alphaedge_add("reverse_one_scale_only", rng_alphaedge_d6, key = list(a = c("X1", "X2", "X3"), b = c("X4", "X5", "X6")), reverse = list(a = c(1, -1, 1)), n.iter = 3)
rng_alphaedge_add("questions_short", rng_alphaedge_d6[, 1:4], questions = list(dimension = c("a", "b")))
rng_alphaedge_add("questions_other_scale", rng_alphaedge_d6[, 1:3], key = list(a = c("X1", "X2", "X3")), questions = list(zz = c("a", "b", "c")))
rng_alphaedge_add("questions_long", rng_alphaedge_d6[, 1:3], questions = list(dimension = c("a", "b", "c", "d")))
rng_alphaedge_add("questions_double", rng_alphaedge_d6[, 1:3], questions = list(dimension = c("a", "b", "c", "d", "e", "f")))
rng_alphaedge_add("missing_column", rng_alphaedge_d6[, 1:3], key = list(a = c("X1", "X2", "Z9")))
rng_alphaedge_add("big_na_boot", rng_alphaedge_big, n.iter = 50, seed = 4)
rng_alphaedge_add("big_two_scales_rev", rng_alphaedge_big, key = list(a = c("X1", "X2", "X3"), b = c("X4", "X5", "X6")), reverse = list(a = c(1, -1, 1), b = c(1, 1, -1)), mini = 1, maxi = 5, n.iter = 20, seed = 5, cumulative = TRUE)
rng_alphaedge_add("bad_and_good_scales", transform(rng_alphaedge_d6, X1 = 2L), key = list(a = c("X1", "X2", "X3", "X4"), b = c("X5", "X6")), n.iter = 4, seed = 6)
rng_alphaedge_add("one_item_scale_only", rng_alphaedge_d6, key = list(a = "X1"))
rng_alphaedge_add("nonint_values", transform(rng_alphaedge_d6[, 1:3], X1 = X1 + .5, X2 = X2 * 1.1), n.iter = 3)
rng_alphaedge_add("const_double", transform(rng_alphaedge_d6[, 1:4], X3 = 0.1), n.iter = 1)
rng_alphaedge_add("large_values", transform(rng_alphaedge_d6[, 1:3], X1 = X1 * 500L), reverse = list(dimension = c(1, 1, 1)))
rng_alphaedge_add("nsub_eq_nvar_boot", rng_alphaedge_d6[1:3, 1:3], n.iter = 5)
local({
set.seed(2026)
for (i in 1:60) {
  n <- sample(c(3:8, 10, 15, 30), 1); p <- sample(2:6, 1); k <- sample(2:5, 1)
  na <- if (runif(1) < .4) sample(1:max(1, floor(n * p / 4)), 1) else 0
  d <- if (runif(1) < .5) rng_alphaedge_mk(n, p, k = k, na = na, seed = i, rho = runif(1, .1, .9)) else { m <- matrix(sample(1:k, n * p, TRUE), n, p); d <- as.data.frame(m); names(d) <- paste0("X", 1:p); if (na) { mm <- as.matrix(d); mm[sample(length(mm), na)] <- NA; d <- as.data.frame(mm) }; d }
  rev <- if (runif(1) < .3) list(dimension = sample(c(1, -1), p, TRUE)) else NULL
  rng_alphaedge_add(sprintf("s%03d", i), d, n.iter = sample(c(1, 1, 5, 25), 1), seed = i, reverse = rev, cumulative = runif(1) < .2)
}
})
for (nm in c("s003", "s013", "s016")) rng_alphaedge_cases[[nm]] <- NULL
# 24/12: psych's check.keys (passed through rwf's ...), and more reversals, items without variance,
# NA and tiny data
rng_alphaedge_d50 <- rng_alphaedge_mk(50, 2, seed = 21)
rng_alphaedge_d60 <- rng_alphaedge_mk(60, 3, k = 4, seed = 22)
rng_alphaedge_d80 <- rng_alphaedge_mk(80, 5, seed = 23)
rng_alphaedge_d80na <- rng_alphaedge_mk(80, 5, na = 40, seed = 24)
rng_alphaedge_neg3 <- transform(rng_alphaedge_d60, X2 = 5L - X2)
rng_alphaedge_neg5 <- transform(rng_alphaedge_d80, X2 = 6L - X2, X5 = 6L - X5)
rng_alphaedge_add("ck3", rng_alphaedge_neg3, check.keys = TRUE, n.iter = 5, seed = 37)
rng_alphaedge_add("ck5_cum", rng_alphaedge_neg5, check.keys = TRUE, cumulative = TRUE, n.iter = 3,
                  seed = 38)
rng_alphaedge_add("ck5na", transform(rng_alphaedge_d80na, X1 = 6L - X1), check.keys = TRUE,
                  n.iter = 4, seed = 39)
rng_alphaedge_add("ck_noneg", rng_alphaedge_d80, check.keys = TRUE, n.iter = 3, seed = 40)
rng_alphaedge_add("ck_false", rng_alphaedge_neg5, check.keys = FALSE, n.iter = 2, seed = 41)
rng_alphaedge_add("ck_with_reverse", rng_alphaedge_neg5,
                  reverse = list(dimension = c(1, -1, 1, 1, 1)), mini = 1, maxi = 5,
                  check.keys = TRUE)
rng_alphaedge_add("ck_const", transform(rng_alphaedge_neg5, X3 = 2L), check.keys = TRUE, n.iter = 3,
                  seed = 42)
rng_alphaedge_add("ck2", transform(rng_alphaedge_d50, X2 = 6L - X2), check.keys = TRUE, n.iter = 4,
                  seed = 43)
rng_alphaedge_add("ck_two_scales", rng_alphaedge_neg5,
                  key = list(a = c("X1", "X2", "X3"), b = c("X4", "X5")), check.keys = TRUE,
                  n.iter = 3, seed = 44)
rng_alphaedge_add("ck_questions", rng_alphaedge_neg3, check.keys = TRUE,
                  questions = list(dimension = c("q1", "q2", "q3")))
rng_alphaedge_add("rev_mini_only", rng_alphaedge_d80,
                  reverse = list(dimension = c(-1, 1, 1, 1, -1)), mini = 0)
rng_alphaedge_add("rev_maxi_only", rng_alphaedge_d80,
                  reverse = list(dimension = c(-1, 1, 1, 1, -1)), maxi = 7)
rng_alphaedge_add("rev_names", rng_alphaedge_d80, reverse = list(dimension = c("X2", "X4")))
rng_alphaedge_add("const_two_of_five", transform(rng_alphaedge_d80, X1 = 1L, X5 = 5L), n.iter = 5,
                  seed = 29, cumulative = TRUE)
rng_alphaedge_add("const_with_na", transform(rng_alphaedge_d80na, X3 = ifelse(is.na(X3), NA, 3L)),
                  n.iter = 3, seed = 30)
rng_alphaedge_add("na_row", local({ d <- rng_alphaedge_d80; d[7, ] <- NA; d }), n.iter = 4,
                  seed = 31)
rng_alphaedge_add("na_mostly", local({ d <- rng_alphaedge_d80; d$X2[-c(1, 5, 9)] <- NA; d }),
                  n.iter = 4, seed = 32)
rng_alphaedge_add("n2_rev", rng_alphaedge_d60[1:2, ], reverse = list(dimension = c(1, -1, 1)),
                  mini = 1, maxi = 4)
rng_alphaedge_add("n3_five_boot", rng_alphaedge_d80[1:3, ], n.iter = 4, seed = 34)
rng_alphaedge_add("five_items_boot", rng_alphaedge_d80, n.iter = 20, seed = 101)
# square data that are symmetric: psych's isCovariance() takes them for a covariance matrix, and
# cov2cor() refuses the data frame; identical items (Q is a cancellation: the reference BLAS's dgemm
# gives 7.7e-9, OpenBLAS 0); bootstrap alphas of -Inf (R's quantile() gives -Inf, not NaN)
rng_alphaedge_add("symmetric_square", data.frame(X1 = c(1L, 1L), X2 = c(1L, 1L)),
                  reverse = list(dimension = c(1, -1)), check.keys = TRUE)
rng_alphaedge_add("symmetric_square3",
                  data.frame(X1 = c(1L, 2L, 3L), X2 = c(2L, 4L, 5L), X3 = c(3L, 5L, 6L)))
rng_alphaedge_add("identical_items",
                  data.frame(X1 = c(1L, 3L, 6L), X2 = c(1L, 3L, 6L), X3 = c(1L, 3L, 6L)),
                  check.keys = TRUE, seed = 86)
rng_alphaedge_add("boot_minus_inf_const",
                  data.frame(X1 = c(5L, 1L, 5L, 4L, 3L), X2 = 3L, X3 = c(1L, 4L, 3L, 2L, 3L)),
                  reverse = list(dimension = c(-1, -1, 1)), check.keys = TRUE, n.iter = 15,
                  seed = 113)
rng_alphaedge_add("boot_minus_inf_two", data.frame(X1 = c(2L, 3L, 4L, 1L), X2 = c(3L, 2L, 4L, 1L)),
                  check.keys = TRUE, n.iter = 4, seed = 179)
rng_alphaedge_add("boot_minus_inf_six",
                  data.frame(X1 = c(7L, 3L, 1L, 5L), X2 = c(1L, 3L, 7L, 5L),
                             X3 = c(7L, 3L, 5L, 1L), X4 = c(1L, 7L, 5L, 3L),
                             X5 = c(1L, 5L, 7L, 3L), X6 = c(7L, 3L, 5L, 1L)),
                  n.iter = 15, seed = 196)
rng_alphaedge_long <- function(case, df) {
  if (is.null(df) || !nrow(df)) return(NULL)
  do.call(rbind, lapply(names(df), function(col)
    data.frame(case = case, row = seq_len(nrow(df)), column = col, value = as.character(df[[col]]),
               stringsAsFactors = FALSE)))
}
# the arguments of each case as text: name=v1,v2;name=v1,v2 (questions: v1|v2), empty for NULL
rng_alphaedge_text <- function(x, sep = ",") {
  if (is.null(x)) return("")
  paste(names(x), vapply(x, function(v) paste(v, collapse = sep), ""), sep = "=", collapse = ";")
}
rng_alphaedge_out <- list(args = list(), data = list(), result_total = list(), result_boot = list(), result_item_statistics = list(),
                          result_dropped = list(), status = list(), warnings = list(), nextu = list())
for (nm in names(rng_alphaedge_cases)) {
  cs <- rng_alphaedge_cases[[nm]]
  warns <- character(); err <- NA_character_; val <- NULL
  set.seed(cs$seed)
  invisible(capture.output(val <- tryCatch(withCallingHandlers(hide_result(
    do.call(report_alpha, c(list(df = cs$df, key = cs$key, questions = cs$questions,
                                 reverse = cs$reverse, mini = cs$mini, maxi = cs$maxi,
                                 n.iter = cs$n.iter, cumulative = cs$cumulative),
                            if (!is.null(cs$check.keys)) list(check.keys = cs$check.keys)))),
    warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) invokeRestart("muffleMessage")),
    error = function(e) { err <<- conditionMessage(e); NULL })))
  rng_alphaedge_out$args[[nm]] <- data.frame(
    case = nm, seed = cs$seed, n_iter = cs$n.iter, cumulative = cs$cumulative,
    mini = if (is.null(cs$mini)) NA else cs$mini, maxi = if (is.null(cs$maxi)) NA else cs$maxi,
    key = rng_alphaedge_text(cs$key), reverse = rng_alphaedge_text(cs$reverse),
    questions = rng_alphaedge_text(cs$questions, "|"),
    check_keys = if (is.null(cs$check.keys)) NA else cs$check.keys,
    stringsAsFactors = FALSE)
  rng_alphaedge_out$data[[nm]] <- rng_alphaedge_long(nm, cs$df)
  for (part in c("result_total", "result_boot", "result_item_statistics", "result_dropped"))
    rng_alphaedge_out[[part]][[nm]] <- rng_alphaedge_long(nm, if (is.null(val)) NULL else val[[part]])
  rng_alphaedge_out$status[[nm]] <- data.frame(case = nm, error = err, stringsAsFactors = FALSE)
  if (length(warns)) rng_alphaedge_out$warnings[[nm]] <- data.frame(case = nm, order = seq_along(warns), text = warns,
                                                                   stringsAsFactors = FALSE)
  rng_alphaedge_out$nextu[[nm]] <- data.frame(case = nm, u = runif(3))
}
for (part in names(rng_alphaedge_out)) ref(paste0("rng_alphaedge_", part), do.call(rbind, rng_alphaedge_out[[part]]))
options(rng_alphaedge_op)
##########################################################################################
# SEM NOT POSITIVE DEFINITE (starting values lavaan does not estimate, FIML optima next to a singular Sigma)
##########################################################################################
# Starting values whose implied Sigma is not positive definite: lav_model_est() warns, does not estimate, keeps
# them, reports converged FALSE, and fitMeasures() stops. With its default optim.attempts = 4 lavaan retries with
# other starting values (start = "simple", optim.parscale = "standardized") and reports the last
# attempt's, as pwf does (the _default files); the other files come from optim.attempts = 1.
sem_pd_model <- "F =~ E1 + E2 + E3 + E4; E1 ~~ start(-5)*E1; E2 ~~ start(-5)*E2"
sem_pd_data <- list(listwise = utils::read.csv(file.path(out_dir, "lavaan_data.csv")),
                    ml = utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv")))
sem_pd_status <- list()
for (miss in names(sem_pd_data)) {
  for (attempts in c(1L, 4L)) {
    warns <- character()
    fit <- withCallingHandlers(
      lavaan::cfa(sem_pd_model, data = sem_pd_data[[miss]], missing = miss, optim.attempts = attempts),
      warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
    fit_error <- tryCatch({ lavaan::fitMeasures(fit); NA_character_ },
                          error = function(e) gsub("\\s+", " ", sub("^lavaan->[^:]*:\\s*", "", conditionMessage(e))))
    sem_pd_status[[paste(miss, attempts)]] <- data.frame(
      missing = miss, attempts = attempts, converged = lavaan::lavInspect(fit, "converged"),
      iterations = lavaan::lavInspect(fit, "iterations"), not_pd_warnings = sum(grepl("not positive definite", warns)),
      fit_error = fit_error)
    if (attempts == 1L) ref(paste0("sem_pd_start_", miss, "_parameters"), lavaan::parameterEstimates(fit))
    # the default optim.attempts = 4 reports the last attempt's start: start = "simple" times the
    # standardized parscale
    if (attempts == 4L) {
      ref(paste0("sem_pd_start_", miss, "_parameters_default"), lavaan::parameterEstimates(fit))
    }
  }
}
ref("sem_pd_start_status", do.call(rbind, sem_pd_status))
# FIML once accepted points where Sigma is not positive definite (lavaan's objective is Inf there) and ended at
# chisq -8e15: Holzinger-Swineford with 60 cells missing, three free latent means (also with the data 20 higher),
# and a small simulated two-factor model with a Heywood case.
set.seed(1)
sem_pd_hs <- as.matrix(lavaan::HolzingerSwineford1939[, paste0("x", 1:9)])
sem_pd_hs[cbind(sample(301, 60, TRUE), sample(9, 60, TRUE))] <- NA
sem_pd_hs <- as.data.frame(sem_pd_hs)
ref("sem_pd_fiml_hs_data", sem_pd_hs)
set.seed(117)
sem_pd_f <- rnorm(60)
sem_pd_g <- 0.95 * sem_pd_f + sqrt(1 - 0.95^2) * rnorm(60)
sem_pd_heywood <- data.frame(
  a1 = sem_pd_f + rnorm(60, sd = 0.05), a2 = 0.8 * sem_pd_f + rnorm(60, sd = 0.6),
  a3 = 0.7 * sem_pd_f + rnorm(60, sd = 0.7), b1 = sem_pd_g + rnorm(60, sd = 0.1),
  b2 = 0.8 * sem_pd_g + rnorm(60, sd = 0.6), b3 = 0.6 * sem_pd_g + rnorm(60, sd = 0.8))
for (j in 1:6) sem_pd_heywood[sample(60, 6), j] <- NA
ref("sem_pd_fiml_heywood_data", sem_pd_heywood)
sem_pd_latmean <- paste("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9;",
                        "x1 ~ 0*1; x4 ~ 0*1; x7 ~ 0*1; visual ~ 1; textual ~ 1; speed ~ 1")
sem_pd_fiml_cases <- list(
  latmean = list(model = sem_pd_latmean, data = sem_pd_hs),
  latmean_far = list(model = sem_pd_latmean, data = sem_pd_hs + 20),
  heywood = list(model = "F =~ a1 + a2 + a3; G =~ b1 + b2 + b3; G ~ F", data = sem_pd_heywood)
)
for (case in names(sem_pd_fiml_cases)) {
  spec <- sem_pd_fiml_cases[[case]]
  fit <- lavaan::sem(spec$model, data = spec$data, missing = "ml")
  ref(paste0("sem_pd_fiml_", case, "_parameters"), lavaan::parameterEstimates(fit, standardized = TRUE))
  fm <- lavaan::fitMeasures(fit)
  ref(paste0("sem_pd_fiml_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
}
##########################################################################################
# PLOT_CFA_GG SPRING LAYOUT (rwf::plot_cfa_gg(layout = "spring") and rwf::plot_cfa after set.seed())
##########################################################################################
# The spring layout is igraph::layout_with_fr(g, niter = 1000), which starts from random positions: after
# set.seed() the plot's layer data and the next runif() are fixed. what = "eq" on a model without labels fails
# after the layout has drawn its numbers, and plot_cfa() draws the spring plots of est, std and eq in turn.
spring_data <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))
spring_models <- list(
  one = "f1 =~ E1 + E2 + E3",
  sem = "E =~ E1 + E2 + 0.8*E3 + E4; N =~ N1 + N2 + N3 + N4; A =~ A1 + A2 + A3; A ~ E + N; E1 ~~ E2",
  labels = "E =~ E1 + E2 + a*E3 + a*E4; N =~ N1 + N2 + b*N3 + b*N4",
  residuals = "E =~ E1 + E2 + E3 + E4; N =~ N1 + N2 + N3 + N4; E1 ~~ N1; E2 ~~ E3")
spring_layer_rows <- function(p) {  # as plots_layer_rows() of the PATH DIAGRAMS section
  b <- ggplot2::ggplot_build(p)
  do.call(rbind, lapply(seq_along(b$data), function(i) {
    d <- b$data[[i]]
    data.frame(layer = i, geom = class(p$layers[[i]]$geom)[1],
               x = if (is.null(d$x)) (d$xmin + d$xmax) / 2 else d$x, y = if (is.null(d$y)) (d$ymin + d$ymax) / 2 else d$y,
               xend = if (is.null(d$xend)) NA else d$xend, yend = if (is.null(d$yend)) NA else d$yend,
               label = if (is.null(d$label)) NA else as.character(d$label))
  }))
}
spring_rows <- list()
spring_next <- list()
for (model in names(spring_models)) {
  fit <- if (model == "sem") lavaan::sem(spring_models[[model]], data = spring_data) else
    lavaan::cfa(spring_models[[model]], data = spring_data)
  for (seed in c(1, 99)) {
    for (what in c("std", "est", "eq")) {
      set.seed(seed)
      p <- tryCatch(rwf::plot_cfa_gg(fit, what = what, layout = "spring"), error = function(e) NULL)
      spring_next[[length(spring_next) + 1]] <- data.frame(model = model, seed = seed, call = what,
                                                           failed = is.null(p), u = sprintf("%.17g", runif(1)))
      if (!is.null(p))
        spring_rows[[length(spring_rows) + 1]] <- data.frame(model = model, seed = seed, what = what,
                                                             title = p$labels$title, spring_layer_rows(p))
    }
    set.seed(seed)
    invisible(suppressMessages(rwf::plot_cfa(fit)))
    spring_next[[length(spring_next) + 1]] <- data.frame(model = model, seed = seed, call = "plot_cfa", failed = NA,
                                                         u = sprintf("%.17g", runif(1)))
  }
}
ref("plot_cfa_spring_coordinates", do.call(rbind, spring_rows))
ref("plot_cfa_spring_next_runif", do.call(rbind, spring_next))
##########################################################################################
# EXCEL ROW NAME AND DATE (a row name "" and a Date column through rwf::excel_generic_format; excel_rowname_date.xlsx)
##########################################################################################
excel_rowname_date_df <- data.frame(d = as.Date(c("2020-01-01", NA, "2020-03-05")), x = c(1.5, 2, 3),
                                    row.names = c("a", "", "c"))
excel_rowname_date_wb <- openxlsx::createWorkbook()  # excel_generic_format on a sheet written with the row names
openxlsx::addWorksheet(excel_rowname_date_wb, "m")
openxlsx::writeData(excel_rowname_date_wb, sheet = "m", x = excel_rowname_date_df, colNames = TRUE, rowNames = TRUE)
excel_generic_format(excel_rowname_date_df, excel_rowname_date_wb, sheet = "m")
openxlsx::saveWorkbook(excel_rowname_date_wb, file.path(out_dir, "excel_rowname_date.xlsx"), overwrite = TRUE)
cat("wrote excel_rowname_date.xlsx\n")
##########################################################################################
# EXCEL WIDTHS AND BLANK CELLS (openxlsx's auto column widths on the first and later sheets, empty
# cells with their column's style, UTF-8 text, long numbers, dates and factors; excel_widths.xlsx)
##########################################################################################
excel_widths_df <- data.frame(
  num = c(1.5, Inf, -Inf, NA, 1 / 3, 2), whole = c(1, 2, NA, 4, 123456, 6),
  txt = c("a", NA, "", "\u03b1\u03b2\u03b3", "=~", "a long text value"),
  lg = c(TRUE, NA, FALSE, TRUE, NA, FALSE),
  dt = as.Date(c("2020-01-01", NA, "2021-06-30", "2020-01-01", "2020-01-01", "2020-01-01")),
  fac = factor(c("x", "y", NA, "x", "yy", "x")), int = c(1L, NA, 3L, 4L, 5L, 6L),
  big = c(pi * 1e6, 1e-10, 12345678901, 0.000015, -2 / 3, 1e20),
  stringsAsFactors = FALSE, row.names = c("r1", "r2", "", "r4", "r5", "a_long_row_name"))
excel_widths_wb <- openxlsx::createWorkbook()
excel_matrix(excel_widths_df, excel_widths_wb, sheet = "m")
excel_critical_value(excel_widths_df, excel_widths_wb, sheet = "c", critical = list(num = "<2"))
openxlsx::addWorksheet(excel_widths_wb, "g")
openxlsx::writeData(excel_widths_wb, sheet = "g", x = excel_widths_df, rowNames = TRUE)
excel_generic_format(excel_widths_df, excel_widths_wb, sheet = "g", title = "A title")
openxlsx::saveWorkbook(excel_widths_wb, file.path(out_dir, "excel_widths.xlsx"), overwrite = TRUE)
cat("wrote excel_widths.xlsx\n")
##########################################################################################
# PLOT ROC WITH THE DIRECTION OF predicted (rwf::plot_roc: pROC's AUC and DeLong's CI, rwf's captions)
##########################################################################################
# Since 21/12 rwf::plot_roc() sets the direction instead of pROC's "auto": predicted is the probability of the
# last class, so the plot with that class as the case has "<" and the other ">", and predictions that point the
# wrong way give an AUC below 50%. Its caption also has DeLong's 95% CI and counts only the rows with both a
# class and a prediction. The data of confusion_performance_data as they are, turned around and with missing
# values: pROC's AUC and CI in full, and rwf's captions. Needs an rwf with that plot_roc().
# plot_roc_lines: what ggplot2 draws, the points of each curve in their order (x is minus the specificity; points
# with the same specificity join as steps) and the line of chance. cut_performance_series: the color and line type
# of each series of result_confusion_performance()'s plot, in the order of its legend.
roc_reference_data <- utils::read.csv(file.path(out_dir, "confusion_performance_data.csv"))
roc_reference_missing <- roc_reference_data
roc_reference_missing$observed[c(3, 40)] <- NA
roc_reference_missing$predicted[c(5, 77, 120)] <- NA
roc_reference_variants <- list(as_is = roc_reference_data,
                               reversed = transform(roc_reference_data, predicted = 1 - predicted),
                               missing = roc_reference_missing)
roc_reference_rows <- roc_reference_lines <- list()
for (variant in names(roc_reference_variants)) {
  d <- roc_reference_variants[[variant]]
  plots <- rwf::plot_roc(observed = d$observed, predicted = d$predicted)
  for (name in names(plots)) {
    caption <- plots[[name]]$labels$caption
    stopifnot(length(caption) == 1, grepl("95% CI:", caption, fixed = TRUE))  # the plot_roc() of 21/12
    levels <- as.numeric(strsplit(name, ", ")[[1]])
    direction <- if (levels[1] > levels[2]) ">" else "<"
    roc <- pROC::roc(d$observed, d$predicted, levels = levels, direction = direction, ci = TRUE, quiet = TRUE)
    roc_reference_rows[[length(roc_reference_rows) + 1]] <- data.frame(
      variant = variant, control = levels[1], direction = direction, auc = as.numeric(roc$auc),
      ci_lower = as.numeric(roc$ci)[1], ci_upper = as.numeric(roc$ci)[3], caption = caption)
    drawn <- ggplot2::ggplot_build(plots[[name]])$data
    roc_reference_lines[[length(roc_reference_lines) + 1]] <- data.frame(
      variant = variant, plot = name, x = drawn[[1]]$x, y = drawn[[1]]$y,
      intercept = drawn[[2]]$intercept, slope = drawn[[2]]$slope)
  }
}
ref("plot_roc_auc", do.call(rbind, roc_reference_rows))
ref("plot_roc_lines", do.call(rbind, roc_reference_lines))
cut_reference <- rwf::result_confusion_performance(observed = roc_reference_data$observed,
                                                   predicted = roc_reference_data$predicted)
cut_reference <- ggplot2::get_guide_data(cut_reference$plot_performance, "colour")
ref("cut_performance_series", data.frame(series = cut_reference$.label, color = cut_reference$colour,
                                         linetype = cut_reference$linetype))
##########################################################################################
# SHROUT RELIABILITY (rwf::compute_shrout, also on the components of a model with all six effects)
##########################################################################################
# Since 21/12 rwf::compute_shrout() returns the rows r1f, r1r, rkf, rkr and rc in this order, stops when an
# argument is not one number and warns about negative variance components. Its coefficients for given components,
# and for the components that extract_components() takes from a mixlm model with all six effects of a person x
# item x time design, whose rkf, r1r, rkr and rc equal those of psych::multilevel.reliability(). pwf fits the
# same model with random_anova(). Needs an rwf with that compute_shrout().
ref("compute_shrout", compute_shrout(
  sperson = 0.5, spersonitem = 0.2, stime = 0.1, spersontime = 0.15, serror = 0.3,
  m = 4, k = 3
))
set.seed(2112)
shrout_design <- expand.grid(time = 1:4, item = 1:3, person = 1:15)
shrout_person <- rnorm(15)
shrout_person_time <- matrix(rnorm(60, sd = 0.7), nrow = 15)
shrout_person_item <- matrix(rnorm(45, sd = 0.4), nrow = 15)
shrout_design$response <- shrout_person[shrout_design$person] + 0.5 * shrout_design$time +
  0.3 * shrout_design$item + shrout_person_time[cbind(shrout_design$person, shrout_design$time)] +
  shrout_person_item[cbind(shrout_design$person, shrout_design$item)] + rnorm(nrow(shrout_design), sd = 0.5)
ref("shrout_design", shrout_design)
shrout_factors <- change_data_type(shrout_design, type = "factor")
shrout_factors$response <- shrout_design$response
shrout_model <- mixlm::lm(response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item),
  data = shrout_factors
)
shrout_components <- extract_components(shrout_model)$components
ref("compute_shrout_components", shrout_components)
shrout_vc <- stats::setNames(shrout_components$VC, shrout_components$component)
ref("compute_shrout_design", compute_shrout(
  sperson = shrout_vc[["person"]], spersonitem = shrout_vc[["person:item"]],
  stime = shrout_vc[["time"]], spersontime = shrout_vc[["time:person"]], serror = shrout_vc[["Residuals"]],
  m = 3, k = 4
))
##########################################################################################
# FACTORIAL ANOVA WITH diff, within_full AND NUMERIC COVARIATES (rwf::report_factorial_anova of 22/12)
##########################################################################################
# Since 22/12 rwf::report_factorial_anova() keeps the diff factor when it averages the data, compares only the
# factors of within and between in its post hoc tests, and keeps numeric covariates numeric, which ez fits as
# straight lines. diff and a within_full with factors that are not in within finish; the messages of the designs
# that still stop; numeric covariates, between and within, with a participant whose within covariate does not
# change and one who has the same value in two cells. Needs an rwf with that report_factorial_anova().
anova_read <- function(name) utils::read.csv(file.path(out_dir, paste0(name, ".csv")), stringsAsFactors = FALSE)
anova_run <- function(...) suppressMessages(suppressWarnings(report_factorial_anova(...)))
anova_saved <- list(mixed = anova_read("anova_mixed_data"), within = anova_read("anova_within_data"),
                    balanced = anova_read("anova_balanced_data"), onelevel = anova_read("anova_onelevel_data"))
anova_ref_tables <- function(prefix, result) {
  ref(paste0(prefix, "_omnibus"), result$omnibus)
  ref(paste0(prefix, "_effect_size"), result$omnibus_effect_size)
  ref(paste0(prefix, "_post_hoc"), result$post_hoc)
}
# the report_factorial_anova() of 22/12: a within_full with a factor that is not in within finishes
stopifnot(!inherits(try(anova_run(df = anova_saved$within, wid = "id", dv = "DV", within = "W1", within_full = "W2"),
                        silent = TRUE), "try-error"))
# diff on the factorial data, without and with a between factor
factorial_diff_data <- anova_read("factorial_data")
factorial_diff_data <- factorial_diff_data[factorial_diff_data$W2 != "F", ]
anova_ref_tables("report_factorial_anova_diff", anova_run(df = factorial_diff_data, wid = "id", dv = "DV1",
                                                          within = "W1", within_full = "W2", diff = "W2"))
anova_ref_tables("report_factorial_anova_options_diff_mixed",
                 anova_run(df = factorial_diff_data, wid = "id", dv = "DV1", within = "W1", within_full = "W2",
                           between = "B1", diff = "W2"))
# designs that stopped before 22/12
anova_finish_cases <- list(
  diff_other_within_full = list(df = "within", args = list(within = "W1", within_full = "W2", diff = "W2")),
  diff_other_within_full_reverse = list(df = "within",
                                        args = list(within = "W1", within_full = "W2", diff = "W2", reverse_diff = TRUE)),
  diff_without_within_full = list(df = "within", args = list(within = "W1", diff = "W2")),
  within_full_beyond_within = list(df = "within", args = list(within = "W1", within_full = "W2")),
  within_full_beyond_within_mixed = list(df = "mixed", args = list(within = "W", within_full = "WC", between = "B"))
)
for (case in names(anova_finish_cases)) {
  spec <- anova_finish_cases[[case]]
  anova_ref_tables(paste0("anova_finish_", case),
                   do.call(anova_run, c(list(df = anova_saved[[spec$df]], wid = "id", dv = "DV"), spec$args)))
}
# where rwf stops: the message of each case
anova_error_cases <- list(
  diff_in_within_full = list(df = "mixed", args = list(within = "WC", within_full = "W", between = "B", diff = "W")),
  diff_in_within = list(df = "mixed", args = list(within = "W", within_covariates = "WC", diff = "W")),
  diff_in_between = list(df = "mixed", args = list(within = "W", between = "B", diff = "B")),
  diff_between_covariate = list(df = "mixed", args = list(within = "W", between_covariates = "BC", diff = "BC")),
  diff_not_a_column = list(df = "mixed", args = list(within = "W", within_covariates = "WC", diff = "Q")),
  covariate_not_a_column = list(df = "mixed", args = list(within = "W", within_covariates = "Q")),
  within_full_only = list(df = "within", args = list(within_full = c("W1", "W2"))),
  covariate_only = list(df = "mixed", args = list(within_covariates = "WC")),
  type1_balanced_between = list(df = "balanced", args = list(between = c("A", "B"), type = 1)),
  type1_balanced_between_one = list(df = "balanced", args = list(between = "A", type = 1)),
  covariate_one_level = list(df = "onelevel", args = list(within = "W", within_covariates = "WC")),
  # no within factor: the difference scores are rounding noise and car::Anova.lm stops on the vanishing RSS
  diff_covariate_between_only = list(df = "mixed", args = list(between = "B", within_covariates = "WC", diff = "WC"))
)
anova_error_messages <- vapply(names(anova_error_cases), function(case) {
  spec <- anova_error_cases[[case]]
  result <- tryCatch(do.call(anova_run, c(list(df = anova_saved[[spec$df]], wid = "id", dv = "DV"), spec$args)),
                     error = function(e) e)
  if (inherits(result, "error")) conditionMessage(result) else "NO ERROR"
}, character(1))
ref("anova_error_messages", data.frame(case = names(anova_error_messages), message = unname(anova_error_messages)))
# numeric covariates: X is the same in every cell of a participant (between), Z changes from cell to cell
# (within); participant 3 has the same Z in every cell (no slope) and participant 5 the same Z in w1 and w2 (ez
# fits one point per value of a participant); BC is a factor covariate, D a two-level within factor for diff
set.seed(2612)
anova_cov <- expand.grid(id = 1:24, W = c("w1", "w2", "w3"), D = c("d1", "d2"), stringsAsFactors = FALSE)
anova_cov$B <- ifelse(anova_cov$id <= 12, "b1", "b2")
anova_cov$BC <- sample(c("c1", "c2", "c3"), 24, TRUE)[anova_cov$id]
anova_cov$X <- round(rnorm(24), 3)[anova_cov$id]
anova_cov$Z <- round(rnorm(nrow(anova_cov)), 3)
anova_cov$Z[anova_cov$id == 3] <- 0.25
anova_cov$Z[anova_cov$id == 5 & anova_cov$W == "w2"] <- anova_cov$Z[anova_cov$id == 5 & anova_cov$W == "w1"]
anova_cov$DV <- round(5 + 0.8 * anova_cov$X + 0.5 * anova_cov$Z + 0.4 * (anova_cov$W == "w2") +
  0.6 * (anova_cov$B == "b2") + 0.3 * (anova_cov$D == "d2") + rnorm(nrow(anova_cov)), 3)
ref("anova_covariate_data", anova_cov)
anova_covariate_cases <- list(
  between = list(within = "W", between = "B", between_covariates = "X"),
  within = list(within = "W", between = "B", within_covariates = "Z"),
  both = list(within = "W", between = "B", within_covariates = "Z", between_covariates = "X", type = 2),
  between_only = list(between = "B", between_covariates = "X", white.adjust = FALSE),
  numeric_and_factor = list(within = "W", between = "B", between_covariates = c("X", "BC")),
  diff = list(within = "W", between = "B", within_covariates = "Z", diff = "D")
)
for (case in names(anova_covariate_cases)) {
  anova_ref_tables(paste0("anova_covariate_", case),
                   do.call(anova_run, c(list(df = anova_cov, wid = "id", dv = "DV"), anova_covariate_cases[[case]])))
}
##########################################################################################
# R'S cov() AND cor() TO THE LAST BIT (stats/src/cov.c; pwf r_cov and corr_test's _r_cor)
##########################################################################################
# Large, ordinary, tied, small and uniform values with NAs in the first three, and a constant
# column. The input is written with 17 digits and read back, and the results in hexadecimal
# ("%a"), so the test compares bits.
set.seed(2412)
cov_n <- 120
cov_x <- data.frame(big = rnorm(cov_n, 5000, 1000), mid = rnorm(cov_n),
                    tie = round(rnorm(cov_n, 0, 2)), small = rnorm(cov_n, 0, 1e-3),
                    unif = runif(cov_n), const = 4)
for (j in 1:3) cov_x[sample(cov_n, 15), j] <- NA
ref("r_cov_input", data.frame(lapply(cov_x, function(x) ifelse(is.na(x), NA, sprintf("%.17g", x)))))
cov_x <- as.matrix(utils::read.csv(file.path(out_dir, "r_cov_input.csv")))
cov_a <- cov_x[, 1:2]
cov_b <- cov_x[, 3:6]
cov_complete <- "complete.obs"
cov_pairwise <- "pairwise.complete.obs"
# suppressWarnings: "the standard deviation is zero", the constant column
cov_cases <- suppressWarnings(list(
  cov_everything = cov(cov_x),
  cor_everything = cor(cov_x),
  cov_complete = cov(cov_x, use = cov_complete),
  cor_complete = cor(cov_x, use = cov_complete),
  cov_pairwise = cov(cov_x, use = cov_pairwise),
  cor_pairwise = cor(cov_x, use = cov_pairwise),
  cov_xy_complete = cov(cov_a, cov_b, use = cov_complete),
  cor_xy_complete = cor(cov_a, cov_b, use = cov_complete),
  cor_xy_pairwise = cor(cov_a, cov_b, use = cov_pairwise),
  kendall_complete = cor(cov_x, use = cov_complete, method = "kendall"),
  kendall_pairwise = cor(cov_x, use = cov_pairwise, method = "kendall"),
  kendall_xy_complete = cor(cov_a, cov_b, use = cov_complete, method = "kendall"),
  kendall_xy_pairwise = cor(cov_a, cov_b, use = cov_pairwise, method = "kendall"),
  spearman_complete = cor(cov_x, use = cov_complete, method = "spearman"),
  spearman_pairwise = cor(cov_x, use = cov_pairwise, method = "spearman"),
  spearman_xy_complete = cor(cov_a, cov_b, use = cov_complete, method = "spearman"),
  spearman_xy_pairwise = cor(cov_a, cov_b, use = cov_pairwise, method = "spearman")
))
ref("r_cov_results", do.call(rbind, lapply(names(cov_cases), function(case) {
  values <- cov_cases[[case]]
  data.frame(case = case, nrow = nrow(values), value = sprintf("%a", c(values)))
})))
##########################################################################################
# REPORT XGBOOST: FACTOR, TEXT AND LOGICAL COLUMNS OF VALIDATION DATA (data.matrix)
##########################################################################################
# self-contained; rwf's report_xgboost turns validation_data into numbers with data.matrix(), as
# k_fold does for training: a factor by its levels (an unused level counted), text by the sorted
# levels of factor() (R's order: a < A < b < B), a logical as 0 and 1, missing values missing.
# The model is trained on data.matrix() of the same columns and saved as xgboost JSON
set.seed(3)
dm_n <- 240
dm_data <- data.frame(
  size = factor(sample(c("small", "medium", "large"), dm_n, replace = TRUE),
                levels = c("small", "medium", "large", "huge")),
  colour = sample(c("b", "B", "a", "A", "c"), dm_n, replace = TRUE),
  flag = sample(c(TRUE, FALSE, NA), dm_n, replace = TRUE),
  x = round(stats::rnorm(dm_n), 2),
  stringsAsFactors = FALSE
)
dm_colour <- c(a = 0, A = 1, b = 2, B = 0.5, c = 1.5)
dm_data$y <- as.integer(as.integer(dm_data$size) + dm_colour[dm_data$colour] + dm_data$x +
                          ifelse(is.na(dm_data$flag), 0.5, dm_data$flag) + stats::rnorm(dm_n) > 3.5)
dm_data$colour[c(5, 17)] <- NA
dm_data$size[c(8, 230)] <- NA
dm_features <- c("size", "colour", "flag", "x")
dm_train <- dm_data[1:160, ]
dm_validation <- dm_data[161:dm_n, ]
utils::write.csv(dm_data, file.path(out_dir, "xgb_data_matrix_data.csv"), row.names = FALSE)
model <- xgboost::xgb.train(
  params = list(objective = "binary:logistic", nthread = 1, max_depth = 3, eta = 0.3),
  data = xgboost::xgb.DMatrix(data.matrix(dm_train[, dm_features]), label = dm_train$y), nrounds = 10
)
xgboost::xgb.save(model, file.path(out_dir, "xgb_data_matrix.json"))
report <- report_xgboost(model = model, validation_data = dm_validation, label = "y", file = NULL)
ref("report_xgboost_data_matrix_codes", data.frame(data.matrix(dm_validation[, dm_features])))
ref("report_xgboost_data_matrix_predicted", data.frame(observed = report$observed, predicted = report$predicted))
ref("report_xgboost_data_matrix_validation_metrics", report$result$validation_metrics)
ref("report_xgboost_data_matrix_cut_performance", report$plots$performance$cut_performance)
ref("report_xgboost_data_matrix_confusion_matrix",
    data.frame(row = rownames(report$plots$performance$confusion_matrix),
               report$plots$performance$confusion_matrix, check.names = FALSE))
ref("report_xgboost_data_matrix_feature_names", data.frame(feature = report$feature_names))
##########################################################################################
# CHECK HEYWOOD ON CONTINUOUS CFAS (lavaan's cfa, as rwf's example)
##########################################################################################
# self-contained; rwf's example screens lavaan's cfa of HolzingerSwineford1939 (no issues). The second
# data set has the covariance matrix of a three-factor model (MASS::mvrnorm(empirical = TRUE)) with a
# standardized loading of sqrt(1.28) for x1 (its residual variance negative) and factors B and C
# correlated 1.05, so the fit has a negative variance, a standardized loading above 1 and a
# correlation above 1 (lavaan warns of both)
heywood_hs <- lavaan::HolzingerSwineford1939[, paste0("x", 1:9)]
utils::write.csv(heywood_hs, file.path(out_dir, "check_heywood_hs_data.csv"), row.names = FALSE)
heywood_lambda <- matrix(0, 9, 3, dimnames = list(paste0("x", 1:9), c("A", "B", "C")))
heywood_lambda[1:3, 1] <- sqrt(c(1.28, 0.5, 0.5))
heywood_lambda[4:6, 2] <- 0.7
heywood_lambda[7:9, 3] <- 0.7
heywood_sigma <- heywood_lambda %*% matrix(c(1, 0.5, 0.5, 0.5, 1, 1.05, 0.5, 1.05, 1), 3) %*% t(heywood_lambda)
diag(heywood_sigma) <- 1
set.seed(4)
heywood_data <- as.data.frame(MASS::mvrnorm(n = 200, mu = rep(0, 9), Sigma = heywood_sigma, empirical = TRUE))
utils::write.csv(heywood_data, file.path(out_dir, "check_heywood_cfa_data.csv"), row.names = FALSE)
heywood_cases <- list(
  hs = list(model = "visual =~ x1 + x2 + x3\ntextual =~ x4 + x5 + x6\nspeed =~ x7 + x8 + x9", data = heywood_hs),
  cfa = list(model = "A =~ x1 + x2 + x3\nB =~ x4 + x5 + x6\nC =~ x7 + x8 + x9", data = heywood_data)
)
for (case in names(heywood_cases)) {
  heywood_fit <- suppressWarnings(lavaan::cfa(heywood_cases[[case]]$model, data = heywood_cases[[case]]$data))
  heywood <- check_heywood(heywood_fit, verbose = FALSE)
  ref(paste0("check_heywood_", case, "_standardized_solution"), lavaan::standardizedSolution(heywood_fit))
  ref(paste0("check_heywood_", case, "_summary"), data.frame(
    item = c("has_issues", "converged", names(heywood$issues)),
    value = c(heywood$has_issues, heywood$converged, vapply(heywood$issues, NROW, integer(1)))
  ))
  for (issue in names(heywood$issues)) {
    ref(paste0("check_heywood_", case, "_", issue),
        data.frame(row = rownames(heywood$issues[[issue]]), heywood$issues[[issue]], check.names = FALSE))
  }
}
##########################################################################################
# K FOLD: TEXT PREDICTORS IN THE XGBOOST MATRICES (data.matrix)
##########################################################################################
# self-contained; k_fold builds its xgboost matrices with data.matrix() of each training and test
# set: text by the levels R sorts in that set (a < A < b < B), a logical as 0 and 1
set.seed(5)
kf_data <- data.frame(
  colour = sample(c("b", "B", "a", "A"), 40, replace = TRUE),
  flag = sample(c(TRUE, FALSE), 40, replace = TRUE),
  x = round(stats::rnorm(40), 2),
  y = round(stats::rnorm(40), 2),
  stringsAsFactors = FALSE
)
ref("k_fold_data_matrix_data", kf_data)
set.seed(6)
kf <- k_fold(df = kf_data, model_formula = y ~ colour + flag + x, k = 4)
ref("k_fold_data_matrix_codes", do.call(rbind, lapply(c("train", "test"), function(part) {
  do.call(rbind, lapply(names(kf$f[[part]]), function(fold) {
    data.frame(part = part, fold = fold, data.matrix(kf$f[[part]][[fold]][, kf$predictors]))
  }))
})))
##########################################################################################
# K FOLD AND K SAMPLE: ONE TEXT OR FACTOR PREDICTOR (an rwf bug)
##########################################################################################
# self-contained; with one predictor train[, predictors] is a vector, which data.matrix() turns
# into a character matrix for text or a factor, so xgb.DMatrix stops (rwf has no drop = FALSE);
# one logical or numeric predictor works. A training set of one row is one text, which
# xgb.DMatrix takes as a file name (xgboost's time stamp cut off)
set.seed(7)
one_data <- data.frame(
  colour = sample(c("b", "B", "a", "A"), 30, replace = TRUE),
  size = factor(sample(c("s", "m", "l"), 30, replace = TRUE), levels = c("s", "m", "l")),
  flag = sample(c(TRUE, FALSE), 30, replace = TRUE),
  x = round(stats::rnorm(30), 2),
  y = round(stats::rnorm(30), 2),
  stringsAsFactors = FALSE
)
ref("k_fold_one_predictor_data", one_data)
one_rows <- list()
for (fn in c("k_fold", "k_sample")) {
  for (predictor in c("colour", "size", "flag", "x")) {
    set.seed(8)
    one_formula <- stats::as.formula(paste("y ~", predictor))
    one_outcome <- tryCatch({
      utils::capture.output(if (fn == "k_fold") {
        k_fold(df = one_data, model_formula = one_formula, k = 3)
      } else {
        k_sample(df = one_data, model_formula = one_formula)
      })
      "ok"
    }, error = function(e) conditionMessage(e))
    one_rows[[length(one_rows) + 1]] <- data.frame(fn = fn, predictor = predictor, outcome = one_outcome)
  }
}
set.seed(8)
one_outcome <- tryCatch({
  utils::capture.output(k_fold(df = one_data[1:2, ], model_formula = y ~ colour, k = 2))
  "ok"
}, error = function(e) sub("^\\[[0-9:]+\\] ", "", conditionMessage(e)))
one_rows[[length(one_rows) + 1]] <- data.frame(fn = "k_fold_two_rows", predictor = "colour", outcome = one_outcome)
ref("k_fold_one_predictor_outcomes", do.call(rbind, one_rows))
##########################################################################################
# DATA MATRIX: NUMBERS AND TEXT OF PANDAS' OBJECT COLUMNS (R's numeric and character columns)
##########################################################################################
# self-contained; pandas' object columns have no R type of their own: one of numbers is R's
# numeric column, whose numbers data.matrix() keeps, and one of text and numbers R's character
# column, whose numbers are as.character()'s text ("2", "10", "2.5", "TRUE"), sorted with the text
ref("data_matrix_object_columns", data.frame(data.matrix(data.frame(
  num = c(0.5, 10, NA, 2.25, -3, 1e6),
  int = c(3L, NA, 1L, 2L, 10L, 7L),
  mixed = c("2", "10", "a", "2.5", NA, "TRUE"),
  stringsAsFactors = FALSE
))))
##########################################################################################
# K FOLD AND K SAMPLE: FEATURE NAMES OF THE XGBOOST MATRICES
##########################################################################################
# self-contained; data.matrix() of two or more predictors keeps their names, so the xgboost
# matrices of k_fold and k_sample (and the models trained on them) have the predictors' names; one
# predictor is a vector, whose matrix has none
set.seed(2)
names_data <- data.frame(a = round(stats::rnorm(30), 2), b = round(stats::rnorm(30), 2),
                         flag = sample(c(TRUE, FALSE), 30, replace = TRUE))
names_data$y <- round(names_data$a + stats::rnorm(30), 2)
ref("k_fold_feature_names_data", names_data)
names_rows <- list()
for (names_formula in c("y ~ a + b", "y ~ b + flag + a", "y ~ a")) {
  set.seed(8)
  utils::capture.output(names_fold <- k_fold(df = names_data, model_formula = stats::as.formula(names_formula), k = 3))
  set.seed(8)
  utils::capture.output(names_sample <- k_sample(df = names_data, model_formula = stats::as.formula(names_formula)))
  names_matrices <- list(
    k_fold_train = names_fold$xgb$f1$train, k_fold_test = names_fold$xgb$f1$test,
    k_sample_train = names_sample$xgb[[1]]$train, k_sample_test = names_sample$xgb[[1]]$test,
    k_sample_validation = names_sample$xgb[[1]]$validation
  )
  for (names_matrix in names(names_matrices)) {
    names_columns <- colnames(names_matrices[[names_matrix]])
    names_rows[[length(names_rows) + 1]] <- data.frame(
      formula = names_formula, matrix = names_matrix,
      feature_names = if (is.null(names_columns)) "NULL" else paste(names_columns, collapse = ";")
    )
  }
}
ref("k_fold_feature_names", do.call(rbind, names_rows))
##########################################################################################
# FACTORIAL ANOVA WARNINGS, TYPE VALUES AND CALL TEXT (ez's warnings, NA, NULL and hexadecimal types)
##########################################################################################
# rwf::report_factorial_anova() on designs that are only between, only within or mixed, balanced and not, with diff,
# within_full, covariates, factors with unused levels or one level, ids repeated across the between groups, missing
# cells and a cell with no value: ez's warnings in the order R gives them, then the error, or
# the first Effect and F of the omnibus table and the first contrast and estimate of the post hoc table. Then type
# given as NA, NaN, NULL and as texts that R reads as code ("NA", "NULL", "0x3", "0x1p1", "1i") on five designs. W2N is W2
# as the numbers 10 (D) and 2 (E): R sorts its levels as numbers, so diff = "W2N" is 10 - 2. Then the text of the call
# sheet, with the arguments as given (R's match.call(): defaults given included), its file left out.
ezw_read <- function(name) utils::read.csv(file.path(out_dir, paste0(name, ".csv")), stringsAsFactors = FALSE)
ezw_fd <- ezw_read("factorial_data")
ezw_fu <- ezw_fd[!ezw_fd$id %in% c(1, 2, 14), ]
ezw_fd2 <- ezw_fd[ezw_fd$W2 != "F", ]
ezw_fd2$W2N <- ifelse(ezw_fd2$W2 == "D", 10, 2)
ezw_fu2 <- ezw_fu[ezw_fu$W2 != "F", ]
ezw_cov <- ezw_read("anova_covariate_data")
ezw_mixed <- ezw_read("anova_mixed_data")
ezw_factors <- ezw_fd
for (ezw_column in c("id", "B1", "W1")) ezw_factors[[ezw_column]] <- factor(ezw_factors[[ezw_column]])
# nonunique: participants 2, 5 and 8 of B1 "H" get the ids 1, 4 and 7 of B1 "G" (ez gives them new labels); na_cell:
# participant 3 has no DV1 in W1 "A"
ezw_nonunique <- ezw_fd
ezw_moved <- ezw_nonunique$B1 == "H" & ezw_nonunique$id <= 6
ezw_nonunique$id[ezw_moved] <- ezw_nonunique$id[ezw_moved] - 1
ezw_na_cell <- ezw_fd
ezw_na_cell$DV1[ezw_na_cell$id == 3 & ezw_na_cell$W1 == "A"] <- NA
ezw_data <- list(
  fd = ezw_fd, fu = ezw_fu, fd2 = ezw_fd2, fu2 = ezw_fu2, cov = ezw_cov, mixed = ezw_mixed,
  factors_unbalanced = ezw_factors[!ezw_factors$id %in% c(1, 2, 14), ],
  factors_dropped = ezw_factors[ezw_factors$B1 != "I" & ezw_factors$W1 != "C", ],
  nonunique = ezw_nonunique, na_cell = ezw_na_cell,
  missing_cell = ezw_fd[!(ezw_fd$id == 3 & ezw_fd$W1 == "A"), ],
  missing_between = ezw_fd[!(ezw_fd$B1 == "G" & ezw_fd$B2 == "J"), ],
  one_level_w = ezw_fd[ezw_fd$W1 == "A", ], one_level_b = ezw_fd[ezw_fd$B1 == "G", ]
)
ezw_conditions <- function(case, data, args) {
  rows <- list()
  result <- tryCatch(
    withCallingHandlers(do.call(report_factorial_anova, c(list(df = ezw_data[[data]], wid = "id"), args)),
      warning = function(w) {
        rows[[length(rows) + 1]] <<- data.frame(case = case, kind = "warning", text = conditionMessage(w), value = NA)
        invokeRestart("muffleWarning")
      },
      message = function(m) invokeRestart("muffleMessage")
    ),
    error = function(e) e
  )
  if (inherits(result, "error")) {
    rows[[length(rows) + 1]] <- data.frame(case = case, kind = "error", text = conditionMessage(result), value = NA)
  } else {
    rows[[length(rows) + 1]] <- data.frame(case = case, kind = "omnibus", text = result$omnibus$Effect[1],
                                           value = result$omnibus$F[1])
    rows[[length(rows) + 1]] <- data.frame(case = case, kind = "post_hoc", text = result$post_hoc$contrast[1],
                                           value = result$post_hoc$estimate[1])
  }
  do.call(rbind, rows)
}
ezw_cases <- list(
  between_balanced = list("fd", list(dv = "DV1", between = c("B1", "B2"))),
  between_unbalanced = list("fu", list(dv = "DV1", between = c("B1", "B2"))),
  between_unbalanced_two_dv = list("fu", list(dv = c("DV1", "DV2"), between = "B1")),
  within_on_unbalanced = list("fu", list(dv = "DV1", within = "W1")),
  mixed_unbalanced = list("fu", list(dv = "DV1", within = "W1", between = "B1")),
  mixed_unbalanced_type2 = list("fu", list(dv = "DV1", within = "W1", between = "B1", type = 2)),
  type1_unbalanced_two_between = list("fu", list(dv = "DV1", between = c("B1", "B2"), type = 1,
                                                 white.adjust = FALSE)),
  type1_unbalanced_one_between = list("fu", list(dv = "DV1", between = "B1", type = 1)),
  type1_unbalanced_mixed = list("fu", list(dv = "DV1", within = "W1", between = "B1", type = 1)),
  diff_within = list("fd2", list(dv = "DV1", within = "W1", diff = "W2")),
  diff_within_reverse = list("fd2", list(dv = "DV1", within = "W1", diff = "W2", reverse_diff = TRUE)),
  diff_within_full = list("fd2", list(dv = "DV1", within = "W1", within_full = "W2", diff = "W2")),
  diff_numeric_levels = list("fd2", list(dv = "DV1", within = "W1", diff = "W2N")),
  diff_mixed_unbalanced_two_dv = list("fu2", list(dv = c("DV1", "DV2"), within = "W1", between = "B1",
                                                  diff = "W2")),
  diff_between_only = list("fd2", list(dv = "DV1", between = "B1", diff = "W2")),
  diff_between_only_unbalanced = list("fu2", list(dv = "DV1", between = "B1", diff = "W2")),
  diff_in_within_unbalanced = list("fu2", list(dv = "DV1", within = c("W1", "W2"), between = "B1", diff = "W2")),
  within_full = list("fd", list(dv = "DV1", within = "W1", within_full = "W2")),
  within_full_same = list("fd", list(dv = "DV1", within = c("W1", "W2"), within_full = c("W1", "W2"))),
  cov_between_numeric = list("cov", list(dv = "DV", within = "W", between = "B", between_covariates = "X")),
  cov_both = list("cov", list(dv = "DV", within = "W", between = "B", within_covariates = "Z",
                              between_covariates = "X", type = 2)),
  cov_numeric_and_factor = list("cov", list(dv = "DV", within = "W", between = "B", between_covariates = c("X", "BC"))),
  cov_factor_within = list("mixed", list(dv = "DV", within = "W", within_covariates = "WC")),
  cov_diff = list("cov", list(dv = "DV", within = "W", between = "B", within_covariates = "Z", diff = "D")),
  factors_unbalanced = list("factors_unbalanced", list(dv = "DV1", between = "B1")),
  factors_dropped = list("factors_dropped", list(dv = "DV1", within = "W1", between = "B1")),
  nonunique_between = list("nonunique", list(dv = "DV1", between = "B1")),
  nonunique_mixed = list("nonunique", list(dv = c("DV1", "DV2"), within = "W1", between = "B1")),
  na_cell = list("na_cell", list(dv = "DV1", within = "W1")),
  missing_within_cell = list("missing_cell", list(dv = "DV1", within = "W1")),
  missing_within_cell_mixed = list("missing_cell", list(dv = "DV1", within = "W1", between = "B1")),
  missing_between_cell = list("missing_between", list(dv = "DV1", between = c("B1", "B2"))),
  missing_between_cell_mixed = list("missing_between", list(dv = "DV1", within = "W1", between = c("B1", "B2"))),
  one_level_within = list("one_level_w", list(dv = "DV1", within = "W1")),
  one_level_between = list("one_level_b", list(dv = "DV1", between = "B1")),
  one_level_between_mixed = list("one_level_b", list(dv = "DV1", within = "W1", between = "B1"))
)
ezw_designs <- list(
  within = list("fd", list(dv = "DV1", within = "W1")),
  between = list("fd", list(dv = "DV1", between = "B1")),
  between_unbalanced = list("fu", list(dv = "DV1", between = "B1")),
  mixed = list("fd", list(dv = "DV1", within = "W1", between = "B1")),
  mixed_unbalanced = list("fu", list(dv = "DV1", within = "W1", between = "B1"))
)
ezw_types <- list(nan_text = "NaN", na_text = "NA", nan = NaN, na = NA, na_integer_text = "NA_integer_",
                  null_text = "NULL", null = NULL, hex3 = "0x3", hex1 = "0x1", hex2_upper_l = "0X2L",
                  hexfloat2 = "0x1p1", hex_a = "0xA", hex_fraction = "0x1.8", imaginary = "1i")
for (ezw_design in names(ezw_designs)) {
  for (ezw_type in names(ezw_types)) {
    ezw_args <- ezw_designs[[ezw_design]][[2]]
    ezw_args["type"] <- list(ezw_types[[ezw_type]])
    ezw_cases[[paste0("type_", ezw_type, "_", ezw_design)]] <- list(ezw_designs[[ezw_design]][[1]], ezw_args)
  }
}
ref("report_factorial_anova_conditions", do.call(rbind, lapply(names(ezw_cases), function(case) {
  ezw_conditions(case, ezw_cases[[case]][[1]], ezw_cases[[case]][[2]])
})))
ezw_file <- file.path(tempdir(), "ezw_call")
ezw_call_text <- function(call) {
  suppressWarnings(suppressMessages(eval(call)))
  text <- openxlsx::read.xlsx(paste0(ezw_file, ".xlsx"), sheet = "call")$call
  sub("file=[^,)]*", "file=FILE", text)
}
ezw_calls <- list(
  default = quote(report_factorial_anova(df = ezw_fd, dv = "DV1", wid = "id", within = "W1", file = ezw_file)),
  type3 = quote(report_factorial_anova(df = ezw_fd, dv = "DV1", wid = "id", within = "W1", type = 3, file = ezw_file)),
  type3_integer = quote(report_factorial_anova(df = ezw_fd, dv = "DV1", wid = "id", within = "W1", type = 3L,
                                               file = ezw_file)),
  type3_text = quote(report_factorial_anova(df = ezw_fd, dv = "DV1", wid = "id", within = "W1", type = "3",
                                            file = ezw_file)),
  type2 = quote(report_factorial_anova(df = ezw_fd, dv = "DV1", wid = "id", within = "W1", type = 2, file = ezw_file)),
  defaults = quote(report_factorial_anova(df = ezw_fd, dv = "DV1", wid = "id", within = "W1", within_full = NULL,
                                          between = NULL, within_covariates = NULL, between_covariates = NULL,
                                          observed = NULL, diff = NULL, reverse_diff = FALSE, type = 3,
                                          white.adjust = TRUE, detailed = TRUE, return_aov = TRUE, file = ezw_file,
                                          post_hoc_test = TRUE)),
  order = quote(report_factorial_anova(type = 3, file = ezw_file, wid = "id", within = "W1", dv = "DV1", df = ezw_fd)),
  positional = quote(report_factorial_anova(ezw_fd, "DV1", "id", "W1", file = ezw_file)),
  observed = quote(report_factorial_anova(df = ezw_fd, dv = "DV1", wid = "id", between = "B1", observed = "B1",
                                          file = ezw_file)),
  vectors = quote(report_factorial_anova(df = ezw_fd, dv = c("DV1", "DV2"), wid = "id", within = c("W1", "W2"),
                                         type = 2, file = ezw_file))
)
ref("report_factorial_anova_call_texts",
    data.frame(case = names(ezw_calls), call = vapply(ezw_calls, ezw_call_text, character(1)), row.names = NULL))
##########################################################################################
# FACTORIAL ANOVA NA IN WITHIN_FULL CELLS, EMPTY AND INTEGER-LITERAL TYPES, ESCAPED CALL TEXT
##########################################################################################
# More rwf::report_factorial_anova() cases: a within_full cell with no value (ez's mean() keeps the NA, so the cell of
# within is NA and ez stops); diff on a factor whose levels are in another order or have one level unused; factor id,
# within and between columns with unused levels, a factor with only one level used; ids repeated in every between cell,
# also with a numeric between factor; type 1 on unbalanced data with diff. Then type given as texts that R reads as code
# on four designs: "" and " " (an empty argument: ezANOVA's default, type 2), "NA_complex_", "3.0L" (R's parser warns),
# "0x3L", "-0x3", "+3", ".3e1", "0x.8p2", "F", "0i", "null", NaN and NULL. As the section before: the warnings, then the
# error or the first and last Effect and F and the first contrast and estimate. Then call texts: type TRUE, flags given,
# diff with reverse_diff, an empty vector, within_full, a hexadecimal and an empty type, and a file path with a backslash
# and a single quote, which deparse() writes with the backslash doubled (the temporary folder written TMP).
ezv_fd <- utils::read.csv(file.path(out_dir, "factorial_data.csv"), stringsAsFactors = FALSE)
ezv_fu <- ezv_fd[!ezv_fd$id %in% c(1, 2, 14), ]
ezv_wfna <- ezv_fd
ezv_wfna$DV1[ezv_wfna$id == 3 & ezv_wfna$W1 == "A" & ezv_wfna$W2 == "D"] <- NA
ezv_catdiff <- ezv_fd[ezv_fd$W2 != "F", ]
ezv_catdiff$W2 <- factor(ezv_catdiff$W2, levels = c("E", "D"))
ezv_catdiff_unused <- ezv_fd
ezv_catdiff_unused$W2 <- factor(ezv_catdiff_unused$W2, levels = c("F", "E", "D"))
ezv_catdiff_unused <- ezv_catdiff_unused[ezv_catdiff_unused$W2 != "F", ]
ezv_three <- ezv_fd
ezv_three$id <- factor(ezv_three$id, levels = c(sort(unique(ezv_three$id)), 999))
ezv_three$W1 <- factor(ezv_three$W1, levels = c("A", "B", "C", "Z"))
ezv_three$B1 <- factor(ezv_three$B1, levels = c("G", "H", "I", "Q"))
ezv_onelevel <- ezv_fd[ezv_fd$W1 == "A", ]
ezv_onelevel$W1 <- factor(ezv_onelevel$W1, levels = c("A", "B"))
# ids 1 to 4 in every B1 x B2 cell; ids 1 to 12 in every B1 cell, B1 as the numbers 1, 2 and 10
ezv_nonunique2 <- ezv_fd
ezv_nonunique2$id <- stats::ave(ezv_nonunique2$id, ezv_nonunique2$B1, ezv_nonunique2$B2,
                                FUN = function(x) match(x, unique(x)))
ezv_nonunique_num <- ezv_fd
ezv_nonunique_num$id <- stats::ave(ezv_nonunique_num$id, ezv_nonunique_num$B1, FUN = function(x) match(x, unique(x)))
ezv_nonunique_num$B1 <- unname(c(G = 1, H = 2, I = 10)[ezv_nonunique_num$B1])
# na_within: the rows of participant 5 in W1 "A" have no W1 (unique() counts the NA, so ez refactors W1); one: one
# participant in every B1 x B2 cell, so car stops on the residual df before it reads type
ezv_na_within <- ezv_fd
ezv_na_within$W1[ezv_na_within$id == 5 & ezv_na_within$W1 == "A"] <- NA
ezv_data <- list(
  fd = ezv_fd, fu = ezv_fu, fu2 = ezv_fu[ezv_fu$W2 != "F", ], wfna = ezv_wfna, catdiff = ezv_catdiff,
  catdiff_unused = ezv_catdiff_unused, three = ezv_three, onelevel = ezv_onelevel, nonunique2 = ezv_nonunique2,
  nonunique_num = ezv_nonunique_num, na_within = ezv_na_within,
  one = ezv_fd[ezv_fd$id %in% c(1, 5, 9, 13, 17, 21, 25, 29, 33), ]
)
ezv_conditions <- function(case, data, args) {
  rows <- list()
  result <- tryCatch(
    withCallingHandlers(do.call(report_factorial_anova, c(list(df = ezv_data[[data]], wid = "id"), args)),
      warning = function(w) {
        rows[[length(rows) + 1]] <<- data.frame(case = case, kind = "warning", text = conditionMessage(w), value = NA)
        invokeRestart("muffleWarning")
      },
      message = function(m) invokeRestart("muffleMessage")
    ),
    error = function(e) e
  )
  if (inherits(result, "error")) {
    rows[[length(rows) + 1]] <- data.frame(case = case, kind = "error", text = conditionMessage(result), value = NA)
  } else {
    last <- nrow(result$omnibus)
    rows[[length(rows) + 1]] <- data.frame(case = case, kind = c("omnibus", "omnibus_last", "post_hoc"),
                                           text = c(result$omnibus$Effect[c(1, last)], result$post_hoc$contrast[1]),
                                           value = c(result$omnibus$F[c(1, last)], result$post_hoc$estimate[1]))
  }
  do.call(rbind, rows)
}
ezv_cases <- list(
  wfna_within_full = list("wfna", list(dv = "DV1", within = "W1", within_full = "W2")),
  wfna_within_full_mixed = list("wfna", list(dv = "DV1", within = "W1", within_full = "W2", between = "B1")),
  wfna_no_full = list("wfna", list(dv = "DV1", within = "W1")),
  wfna_both = list("wfna", list(dv = "DV1", within = c("W1", "W2"))),
  catdiff = list("catdiff", list(dv = "DV1", within = "W1", diff = "W2")),
  catdiff_reverse = list("catdiff", list(dv = "DV1", within = "W1", diff = "W2", reverse_diff = TRUE)),
  catdiff_unused = list("catdiff_unused", list(dv = "DV1", within = "W1", between = "B2", diff = "W2")),
  three_factors_unused = list("three", list(dv = c("DV1", "DV2"), within = "W1", between = c("B1", "B2"))),
  one_level_used = list("onelevel", list(dv = "DV1", within = c("W2", "W1"))),
  nonunique_two_between = list("nonunique2", list(dv = "DV1", within = "W1", between = c("B1", "B2"))),
  nonunique_numeric_between = list("nonunique_num", list(dv = "DV2", within = "W2", between = "B1")),
  type1_unbalanced_diff_mixed = list("fu2", list(dv = "DV1", within = "W1", between = "B1", diff = "W2", type = 1)),
  type1_unbalanced_diff_between = list("fu2", list(dv = "DV1", between = c("B1", "B2"), diff = "W2", type = 1,
                                                   white.adjust = FALSE)),
  type1_within_two = list("fd", list(dv = "DV1", within = c("W1", "W2"), type = 1)),
  na_within = list("na_within", list(dv = "DV1", within = "W1")),
  residual_df_0 = list("one", list(dv = "DV1", between = c("B1", "B2"))),
  residual_df_0_type1 = list("one", list(dv = "DV1", between = c("B1", "B2"), type = 1)),
  residual_df_0_nan = list("one", list(dv = "DV1", between = c("B1", "B2"), type = NaN)),
  residual_df_0_null = list("one", list(dv = "DV1", between = c("B1", "B2"), type = NULL)),
  residual_df_0_type4 = list("one", list(dv = "DV1", between = c("B1", "B2"), type = 4))
)
ezv_designs <- list(
  between2 = list("fd", list(dv = "DV1", between = c("B1", "B2"))),
  between2_unbalanced = list("fu", list(dv = "DV1", between = c("B1", "B2"))),
  within2 = list("fd", list(dv = "DV1", within = c("W1", "W2"))),
  mixed2_unbalanced = list("fu", list(dv = "DV1", within = "W1", between = c("B1", "B2")))
)
ezv_types <- list(empty = "", space = " ", na_complex = "NA_complex_", integer_decimal = "3.0L",
                  integer_fraction = "3.5L", hex_integer = "0x3L", minus_hex = "-0x3", plus = "+3", exponent = ".3e1",
                  hex_dot = "0x.8p2", false_text = "F", zero_i = "0i", lower_null = "null", nan = NaN, null = NULL)
for (ezv_design in names(ezv_designs)) {
  for (ezv_type in names(ezv_types)) {
    ezv_args <- ezv_designs[[ezv_design]][[2]]
    ezv_args["type"] <- list(ezv_types[[ezv_type]])
    ezv_cases[[paste0("type_", ezv_type, "_", ezv_design)]] <- list(ezv_designs[[ezv_design]][[1]], ezv_args)
  }
}
ref("report_factorial_anova_conditions_more", do.call(rbind, lapply(names(ezv_cases), function(case) {
  ezv_conditions(case, ezv_cases[[case]][[1]], ezv_cases[[case]][[2]])
})))
# the path with a backslash: a file "ezv\O'Brien" in the temporary folder on Linux, "O'Brien" in its folder ezv on
# Windows
ezv_folder <- file.path(tempdir(), "ezv")
dir.create(ezv_folder, showWarnings = FALSE)
ezv_file <- file.path(tempdir(), "ezv_call")
ezv_path <- paste0(tempdir(), "/ezv\\O'Brien")
ezv_call_text <- function(call, file = ezv_file) {
  suppressWarnings(suppressMessages(eval(call)))
  text <- openxlsx::read.xlsx(paste0(file, ".xlsx"), sheet = "call")$call
  sub(gsub(" ", "", gsub("\\", "\\\\", tempdir(), fixed = TRUE)), "TMP", sub("file=ezv_file", "file=FILE", text),
      fixed = TRUE)
}
ezv_calls <- list(
  type_true = quote(report_factorial_anova(df = ezv_fd, dv = "DV1", wid = "id", within = "W1", type = TRUE,
                                           file = ezv_file)),
  flags = quote(report_factorial_anova(df = ezv_fd, dv = "DV1", wid = "id", between = "B1", observed = "B1",
                                       white.adjust = FALSE, detailed = FALSE, return_aov = TRUE, file = ezv_file,
                                       post_hoc_test = FALSE)),
  diff_reverse = quote(report_factorial_anova(df = ezv_catdiff, dv = "DV1", wid = "id", within = "W1", diff = "W2",
                                              reverse_diff = TRUE, file = ezv_file)),
  empty_vector = quote(report_factorial_anova(df = ezv_fd, dv = "DV1", wid = "id", within = "W1",
                                              within_covariates = c(), file = ezv_file)),
  within_full = quote(report_factorial_anova(df = ezv_fd, dv = "DV1", wid = "id", within = "W1", within_full = "W2",
                                             file = ezv_file)),
  type_hex = quote(report_factorial_anova(df = ezv_fd, dv = "DV1", wid = "id", between = "B1", type = "0x2",
                                          file = ezv_file)),
  type_empty = quote(report_factorial_anova(df = ezv_fu, dv = "DV1", wid = "id", between = c("B1", "B2"), type = "",
                                            file = ezv_file))
)
ezv_texts <- vapply(ezv_calls, ezv_call_text, character(1))
# match.call() keeps the path as a text only when the call has the text itself
ezv_texts["escaped_path"] <- ezv_call_text(bquote(report_factorial_anova(df = ezv_fd, dv = "DV1", wid = "id",
                                                                         within = "W1", file = .(ezv_path))),
                                           file = ezv_path)
ref("report_factorial_anova_call_texts_more", data.frame(case = names(ezv_texts), call = unname(ezv_texts)))
##########################################################################################
# SMALL DIFFERENCES: QUASI FAMILY, WORD LENGTH TYPES, BLANK LINE OF TETRACHORIC, CHECKS OF PRINCIPAL AND PST
##########################################################################################
# rwf::report_logistic of glm(family = quasi) (AIC NA, the call's family), the column classes of
# rwf::stat_word_char, what psych::tetrachoric and polychoric print on stdout, psych::principal's
# errors for values of scores and oblique.scores, and GPArotation::pstT/pstQ's errors for W and
# Target of other shapes. Built from tests/reference/infert.csv and literal data only.
small_infert <- utils::read.csv(file.path(out_dir, "infert.csv"), stringsAsFactors = FALSE)
small_quasi <- list(
  identity = glm(case ~ education, family = quasi, data = small_infert),
  log = glm(age ~ education + parity, family = quasi(link = "log"), data = small_infert)
)
for (case in names(small_quasi)) {
  utils::capture.output(small_result <- suppressWarnings(rwf::report_logistic(model = small_quasi[[case]])))
  for (part in c("logistic_output", "model_call", "scores")) {
    ref(paste0("small_quasi_", case, "_", part), small_result[[part]])
  }
  ref(paste0("small_quasi_", case, "_coefficients"),
      data.frame(term = rownames(small_result$coefficients), small_result$coefficients, check.names = FALSE))
}
small_text <- "There are many variations of passages of Lorem Ipsum available,
but the majority have suffered alteration in some form, by injected humour,
or randomised words which don't look even slightly believable."
small_texts <- list(example = small_text, missing_and_number = c(NA, "1234"), with_missing = c(small_text, NA),
                    with_empty = c(small_text, ""), all_missing = c(NA, NA), empty = "")
ref("small_stat_word_char_classes", do.call(rbind, lapply(names(small_texts), function(case) {
  result <- suppressWarnings(rwf::stat_word_char(small_texts[[case]]))
  data.frame(case = case, column = names(result), class = vapply(result, class, ""),
             has_na = vapply(result, function(x) anyNA(x), TRUE))
})))
small_d <- data.frame(
  a = c(0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1),
  b = c(0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0),
  c = c(1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1)
)
small_p <- data.frame(
  p1 = c(1, 2, 3, 4, 2, 3, 1, 4, 3, 2, 1, 2, 3, 4, 4, 3, 2, 1, 2, 3),
  p2 = c(2, 2, 3, 4, 1, 3, 1, 3, 4, 2, 1, 1, 3, 4, 3, 3, 2, 2, 2, 4),
  p3 = c(1, 3, 2, 4, 2, 4, 1, 4, 3, 1, 2, 2, 4, 3, 4, 2, 1, 1, 3, 3)
)
small_stdout <- list(
  tetrachoric_items = quote(psych::tetrachoric(small_d)),
  tetrachoric_weight = quote(psych::tetrachoric(small_d, weight = rep(1:2, 10))),
  tetrachoric_y = quote(psych::tetrachoric(small_d[, 1:2], y = small_d[, 3, drop = FALSE])),
  tetrachoric_table = quote(psych::tetrachoric(matrix(c(10, 20, 30, 40), 2, 2))),
  tetrachoric_cells = quote(psych::tetrachoric(c(10, 20, 30, 40))),
  tetrachoric_not_dichotomous = quote(psych::tetrachoric(small_p)),
  polychoric_items = quote(psych::polychoric(small_p)),
  polychoric_dichotomous = quote(psych::polychoric(small_d)),
  polychoric_y = quote(psych::polychoric(small_p[, 1:2], y = small_p[, 3, drop = FALSE])),
  polychoric_table = quote(psych::polychoric(matrix(c(10, 20, 30, 40), 2, 2)))
)
ref("small_choric_stdout", do.call(rbind, lapply(names(small_stdout), function(case) {
  error <- ""
  out <- tryCatch(utils::capture.output(invisible(suppressWarnings(suppressMessages(eval(small_stdout[[case]]))))),
                  error = function(e) {
                    error <<- conditionMessage(e)
                    character(0)
                  })
  data.frame(case = case, lines = length(out), text = paste(out, collapse = "\n"), error = error)
})))
small_x <- small_infert[, c("age", "parity", "induced", "case", "spontaneous")]
small_values <- list("foo", "TRUE", "yes", NA, NaN, c(TRUE, FALSE), 1, 0, 2.5, logical(0), NULL)
small_labels <- c("foo", "TRUE", "yes", "NA", "NaN", "c(TRUE, FALSE)", "1", "0", "2.5", "logical(0)", "NULL")
small_error <- function(expr) tryCatch({
  force(expr)
  ""
}, error = function(e) conditionMessage(e))
ref("small_principal_errors", do.call(rbind, lapply(seq_along(small_values), function(i) {
  v <- small_values[i]  # a list of one value, so that NULL stays an argument
  data.frame(
    value = small_labels[i],
    scores_raw = small_error(do.call(psych::principal, c(list(small_x, nfactors = 2), scores = v))),
    scores_matrix = small_error(do.call(psych::principal, c(list(cor(small_x), nfactors = 2), scores = v))),
    oblique_oblimin = small_error(do.call(psych::principal, c(list(small_x, nfactors = 2, rotate = "oblimin"),
                                                              oblique.scores = v))),
    oblique_varimax = small_error(do.call(psych::principal, c(list(small_x, nfactors = 2, rotate = "varimax"),
                                                              oblique.scores = v)))
  )
})))
small_arguments <- list(
  rotate_NULL = list(rotate = NULL), rotate_NA = list(rotate = NA), rotate_two = list(rotate = c("varimax", "none")),
  rotate_foo = list(rotate = "foo"), rotate_empty = list(rotate = character(0)), nfactors_NULL = list(nfactors = NULL),
  nfactors_NA = list(nfactors = NA), nfactors_two = list(nfactors = c(2, 3)), nfactors_6 = list(nfactors = 6),
  nfactors_0 = list(nfactors = 0), nfactors_TRUE = list(nfactors = TRUE)
)
ref("small_principal_arguments", do.call(rbind, lapply(names(small_arguments), function(case) {
  data.frame(case = case, nfactors_1 = small_error(utils::capture.output(suppressMessages(
    do.call(psych::principal, c(list(small_x), utils::modifyList(list(nfactors = 1), small_arguments[[case]],
                                                                  keep.null = TRUE))))
  )), nfactors_2 = small_error(utils::capture.output(suppressMessages(
    do.call(psych::principal, c(list(small_x), utils::modifyList(list(nfactors = 2), small_arguments[[case]],
                                                                  keep.null = TRUE))))
  )))
})))
small_a <- matrix(c(.8, .7, .6, .5, .3, .4, -.5, -.6), 4, 2)
small_w <- matrix(c(0, 0, 1, 1, 1, 1, 0, 0), 4, 2)
small_pst <- list(
  w4x2_t3x2 = list(small_w, matrix(0, 3, 2)), w3x2_t3x2 = list(small_w[1:3, ], matrix(0, 3, 2)),
  w4x3_t4x3 = list(cbind(small_w, 1), matrix(0, 4, 3)), w4x2_t1x2 = list(small_w, matrix(0, 1, 2)),
  w4x2_t9 = list(small_w, rep(0, 9)), w4x2_t2 = list(small_w, c(.5, 0)), w4x2_t3 = list(small_w, c(.5, 0, .2)),
  w8_t4x2 = list(c(small_w), matrix(.1, 4, 2))
)
ref("small_pst_errors", do.call(rbind, lapply(names(small_pst), function(case) {
  g <- small_pst[[case]]
  out <- lapply(c("pstT", "pstQ"), function(f) {
    rotation <- NULL
    error <- small_error(rotation <- suppressWarnings(getExportedValue("GPArotation", f)(small_a, W = g[[1]],
                                                                                       Target = g[[2]])))
    loadings <- if (is.null(rotation)) rep(NA, 8) else sprintf("%.17g", c(unclass(rotation$loadings)))
    data.frame(case = case, rotation = f, error = error, cell = 1:8, loading = loadings)
  })
  do.call(rbind, out)
})))
##########################################################################################
# SMALL DIFFERENCES 2: N.OBS OF PRINCIPAL, FACTOR.STATS, EMPTY W OR TARGET OF PST, GLM STARTING VALUES
##########################################################################################
# psych::principal's errors ("" for none) for values of n.obs with a correlation matrix (psych::factor.stats uses
# it) and with raw data (psych replaces it by the number of rows), psych::factor.stats for small n.obs,
# GPArotation::pstT/pstQ's errors for a W or a Target of length zero, and glm()'s errors for responses that the
# starting values of gaussian() and quasi cannot use. Built from tests/reference/infert.csv and literal data only.
small2_x <- utils::read.csv(file.path(out_dir, "infert.csv"),
                            stringsAsFactors = FALSE)[, c("age", "parity", "induced", "case", "spontaneous")]
small2_error <- function(expr) tryCatch({
  force(expr)
  ""
}, error = function(e) conditionMessage(e))
small2_values <- list("100", "foo", NA_character_, c(NA, 100), c(100, NA), TRUE, NA, NaN, -3, list(100), 100L,
                      numeric(0), c("a", "b"), list(100, 200), c(100))
small2_labels <- c("100_text", "foo", "NA_character", "c(NA, 100)", "c(100, NA)", "TRUE", "NA", "NaN", "-3",
                   "list(100)", "100L", "numeric(0)", "c(a, b)", "list(100, 200)", "c(100)")
ref("small2_principal_n_obs", do.call(rbind, lapply(seq_along(small2_values), function(i) {
  v <- small2_values[i]  # a list of one value
  matrix_result <- NULL
  matrix_error <- small2_error(matrix_result <- suppressWarnings(suppressMessages(
    do.call(psych::principal, c(list(cor(small2_x), nfactors = 2), n.obs = v))
  )))
  data.frame(
    value = small2_labels[i],
    matrix = matrix_error,
    matrix_n_obs = if (is.null(matrix_result)) NA else as.numeric(matrix_result$n.obs),
    raw = small2_error(suppressWarnings(suppressMessages(
      do.call(psych::principal, c(list(small2_x, nfactors = 2), n.obs = v))
    ))),
    oblimin_foo = small2_error(suppressWarnings(suppressMessages(
      do.call(psych::principal, c(list(cor(small2_x), nfactors = 2, rotate = "oblimin", oblique.scores = "foo"),
                                  n.obs = v))
    )))
  )
})))
small2_a <- matrix(c(.8, .7, .6, .5, .3, .4, -.5, -.6), 4, 2)
small2_w <- matrix(c(0, 0, 1, 1, 1, 1, 0, 0), 4, 2)
small2_pst <- list(
  t_empty = list(small2_w, numeric(0)), w_empty = list(numeric(0), matrix(0, 4, 2)),
  both_empty = list(numeric(0), numeric(0)), w3_t_empty = list(c(1, 0, 1), numeric(0))
)
# with the warnings in order ("|" between them): vgQ.pst computes W * L - Btilde twice, for Gq and for f
ref("small2_pst_empty", do.call(rbind, lapply(names(small2_pst), function(case) {
  g <- small2_pst[[case]]
  do.call(rbind, lapply(c("pstT", "pstQ"), function(f) {
    seen <- character(0)
    error <- small2_error(withCallingHandlers(
      getExportedValue("GPArotation", f)(small2_a, W = g[[1]], Target = g[[2]]),
      warning = function(w) {
        seen <<- c(seen, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ))
    data.frame(case = case, rotation = f, error = error, warnings = paste(seen, collapse = "|"))
  }))
})))
# psych::factor.stats of the two components of the correlation matrix for small values of n.obs: its chisq is
# negative, and only STATISTIC is set to 0 (RMSEA, BIC and SABIC use the negative value); pwf's principal()
# calls the same statistics with alpha = .05
small2_loadings <- suppressMessages(psych::principal(cor(small2_x), nfactors = 2))$loadings
ref("small2_factor_stats", do.call(rbind, lapply(c(248, 5, 2, 1, 0, -3), function(v) {
  s <- suppressWarnings(psych::factor.stats(cor(small2_x), small2_loadings, n.obs = v, alpha = .05, fm = "pc"))
  data.frame(n_obs = v, STATISTIC = s$STATISTIC, PVAL = s$PVAL, CFI = s$CFI, TLI = s$TLI,
             RMSEA = s$RMSEA[["RMSEA"]], lower = s$RMSEA[["lower"]], upper = s$RMSEA[["upper"]], BIC = s$BIC,
             SABIC = s$SABIC)
})))
# glm()'s errors for responses that the starting values of gaussian() and quasi cannot use: R stops before it has
# a model for rwf::report_logistic
small2_infert <- utils::read.csv(file.path(out_dir, "infert.csv"), stringsAsFactors = FALSE)
small2_infert$zero_negative <- small2_infert$spontaneous - 1  # -1, 0 and 1
small2_infert$negative <- ifelse(small2_infert$spontaneous == 0, -1, small2_infert$spontaneous)  # -1, 1 and 2
small2_glm <- list(
  gaussian_log_zero = list("case", gaussian(link = "log")),
  gaussian_inverse_zero = list("case", gaussian(link = "inverse")),
  gaussian_log_negative = list("negative", gaussian(link = "log")),
  quasi_log_zero = list("case", quasi(link = "log")),
  quasi_log_negative = list("negative", quasi(link = "log")),
  quasi_log_zero_negative = list("zero_negative", quasi(link = "log")),
  quasi_inverse_zero = list("case", quasi(link = "inverse")),
  quasi_inverse_negative = list("negative", quasi(link = "inverse")),
  quasi_identity_zero_negative = list("zero_negative", quasi)
)
ref("small2_glm_start_errors", do.call(rbind, lapply(names(small2_glm), function(case) {
  g <- small2_glm[[case]]
  data.frame(case = case, error = small2_error(suppressWarnings(
    glm(stats::as.formula(paste(g[[1]], "~ education")), family = g[[2]], data = small2_infert)
  )))
})))
##########################################################################################
# SIMULATE DATA OPTIONS (empirical, skewness and kurtosis, ov.var, standardized, thresholds)
##########################################################################################
# lavaan::simulateData with empirical = TRUE (lav_mvrnorm's centered, rotated and scaled draws), skewness and
# kurtosis (Vale-Maurelli: Fleishman coefficients and intermediate correlations, both from nlminb), ov.var
# (lav_unstandardize_ov) and threshold lines (ordered indicators, cut after centering unless ordered.center =
# FALSE). The Fleishman coefficients come from lavaan's own inner functions, taken from the body of
# lav_data_valemaurelli1983, with whether lavaan warns ("did not converge, or it did not find the roots").
sim_options_a <- "F =~ 1*x1 + 0.8*x2 + 0.6*x3"
sim_options_b <- "y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2; y ~~ 0.8*y"
sim_options_c <- "F =~ 1*a1 + 0.7*a2 + 0.5*a3; G =~ 1*b1 + 0.6*b2; G ~ 0.4*F; a1 ~ 0.3*1; b2 ~ -0.2*1"
sim_options_d <- "F =~ 1*x1 + 0.8*x2 + 0.6*x3; x1 ~~ 0.3*x2; F ~~ 1.5*F"
sim_options_t <- "F =~ 1*x1 + 0.8*x2 + 0.6*x3 + 0.7*x4; x1 | -0.5*t1 + 0.5*t2; x2 | t1; x3 | 1*t2 + -1*t1"
sim_options_cases <- list(
  empirical_a = list(model = sim_options_a, sample.nobs = 50, seed = 1, empirical = TRUE),
  empirical_b = list(model = sim_options_b, sample.nobs = 200, seed = 2026, empirical = TRUE),
  empirical_c = list(model = sim_options_c, sample.nobs = 100, seed = 7, empirical = TRUE),
  empirical_groups = list(model = sim_options_a, sample.nobs = c(30, 20), seed = 5, empirical = TRUE),
  skew_kurt_a = list(model = sim_options_a, sample.nobs = 50, seed = 1, skewness = 1, kurtosis = 2),
  skew_kurt_c = list(model = sim_options_c, sample.nobs = 100, seed = 7, skewness = c(0, 1, 2, -1, 0.5),
                     kurtosis = c(1, 3, 8, 2, 0)),
  skew_only_b = list(model = sim_options_b, sample.nobs = 80, seed = 3, skewness = 1.5),
  kurt_only_b = list(model = sim_options_b, sample.nobs = 80, seed = 3, kurtosis = 4),
  skew_kurt_groups = list(model = sim_options_d, sample.nobs = c(40, 30), seed = 8, skewness = 0.5, kurtosis = 1),
  ov_var_a = list(model = sim_options_a, sample.nobs = 50, seed = 1, ov.var = c(4, 9, 0.25)),
  ov_var_b = list(model = sim_options_b, sample.nobs = 60, seed = 2, ov.var = c(2, 3, 0.5)),
  ov_var_c = list(model = sim_options_c, sample.nobs = 40, seed = 7, ov.var = c(1, 2, 3, 4, 5)),
  ov_var_d = list(model = sim_options_d, sample.nobs = 40, seed = 6, ov.var = c(2, 3, 4)),
  thresholds = list(model = sim_options_t, sample.nobs = 60, seed = 4),
  thresholds_uncentered = list(model = sim_options_t, sample.nobs = 60, seed = 4, ordered.center = FALSE),
  thresholds_empirical = list(model = sim_options_t, sample.nobs = 80, seed = 12, empirical = TRUE),
  thresholds_skew_kurt = list(model = sim_options_t, sample.nobs = 80, seed = 13, skewness = 1, kurtosis = 3)
)
for (case in names(sim_options_cases)) {
  sim_options_data <- suppressWarnings(do.call(lavaan::simulateData, sim_options_cases[[case]]))
  ref(paste0("sem_simdata_options_", case), sim_options_data)
}
ref("sem_simdata_options_empirical_cov", lavaan::simulateData(sim_options_c, sample.nobs = 100, seed = 3,
                                                              empirical = TRUE, return.type = "cov"))
sim_options_vm <- new.env(parent = asNamespace("lavaan"))
eval(body(lavaan:::lav_data_valemaurelli1983)[[2]], sim_options_vm)  # fleishman1978_abcd
eval(body(lavaan:::lav_data_valemaurelli1983)[[3]], sim_options_vm)  # get_icov
sim_options_grid <- expand.grid(skewness = c(0, 0.5, 1, 1.5, 2, -1), kurtosis = c(0, 1, 2, 3, 4, 8))
sim_options_grid <- do.call(rbind, lapply(seq_len(nrow(sim_options_grid)), function(i) {
  warned <- FALSE
  coefficients <- withCallingHandlers(
    sim_options_vm$fleishman1978_abcd(skewness = sim_options_grid$skewness[i],
                                      kurtosis = sim_options_grid$kurtosis[i]),
    warning = function(w) {
      warned <<- TRUE
      invokeRestart("muffleWarning")
    })
  data.frame(skewness = sim_options_grid$skewness[i], kurtosis = sim_options_grid$kurtosis[i],
             a = coefficients[1], b = coefficients[2], c = coefficients[3], d = coefficients[4], warned = warned)
}))
ref("sem_simdata_options_fleishman", sim_options_grid)
sim_options_icov <- expand.grid(first = 1:3, second = 1:3, r = c(-0.6, 0.2, 0.5, 0.8))
sim_options_coef <- rbind(sim_options_vm$fleishman1978_abcd(1, 2), sim_options_vm$fleishman1978_abcd(0, 4),
                          sim_options_vm$fleishman1978_abcd(-0.5, 1))
sim_options_icov$skewness_1 <- c(1, 0, -0.5)[sim_options_icov$first]
sim_options_icov$kurtosis_1 <- c(2, 4, 1)[sim_options_icov$first]
sim_options_icov$skewness_2 <- c(1, 0, -0.5)[sim_options_icov$second]
sim_options_icov$kurtosis_2 <- c(2, 4, 1)[sim_options_icov$second]
sim_options_icov$rho <- vapply(seq_len(nrow(sim_options_icov)), function(i) {
  one <- sim_options_coef[sim_options_icov$first[i], ]
  two <- sim_options_coef[sim_options_icov$second[i], ]
  sim_options_vm$get_icov(one[2], one[3], one[4], two[2], two[3], two[4], r = sim_options_icov$r[i])
}, numeric(1))
ref("sem_simdata_options_icov", sim_options_icov[, c("skewness_1", "kurtosis_1", "skewness_2", "kurtosis_2", "r",
                                                     "rho")])
# standardized = TRUE (unspecified loadings 0.7, the residual variances of the observed variables from a fit with
# correlation = TRUE, negative ones set to 1), ordered variables in regressions, and ov.var with thresholds (the
# delta parameterization makes x1's residual variance negative: lavaan warns that sigma is not positive
# semidefinite); with the warnings lavaan gives
sim_options_more <- list(
  standardized_chain = list(model = "y1 ~ 0.5*x; y2 ~ 0.4*y1", sample.nobs = 50, seed = 21, standardized = TRUE),
  standardized_latent = list(model = "F =~ x1 + x2; G =~ y1 + 0.5*y2; G ~ 0.6*F; z ~ 0.3*G + 0.2*F",
                             sample.nobs = 50, seed = 22, standardized = TRUE),
  standardized_user_variance = list(model = "F =~ x1 + x2 + x3; x1 ~~ 0.2*x1", sample.nobs = 50, seed = 23,
                                    standardized = TRUE),
  standardized_covariance = list(model = "y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2", sample.nobs = 50, seed = 24,
                                 standardized = TRUE),
  standardized_large = list(model = "F =~ 1.2*x1 + 0.8*x2 + x3; y ~ 1.1*F", sample.nobs = 50, seed = 25,
                            standardized = TRUE),
  # predictors and latent variables keep their variances; lavaan warns about those of outcomes and of
  # latent variables that are outcomes or indicators, and about those of observed variables
  standardized_predictor_variance = list(model = "y ~ 0.5*x + 0.3*w; x ~~ 2*x; w ~~ 0.5*x", sample.nobs = 50,
                                         seed = 28, standardized = TRUE),
  standardized_latent_variance = list(model = "F =~ x1 + x2; F ~~ 1.5*F", sample.nobs = 50, seed = 29,
                                      standardized = TRUE),
  standardized_outcome_variance = list(model = "F =~ x1 + x2; G =~ y1 + y2; G ~ 0.5*F; G ~~ 0.5*G",
                                       sample.nobs = 50, seed = 30, standardized = TRUE),
  standardized_higher = list(model = "F1 =~ a1 + a2; F2 =~ b1 + b2; H =~ 0.8*F1 + 0.6*F2; a1 ~ 0.5*1",
                             sample.nobs = 50, seed = 31, standardized = TRUE),
  # standardized, then rescaled by ov.var
  standardized_ov_var_sem = list(model = "F =~ x1 + 0.5*x2 + 0.6*x3; G =~ y1 + y2; G ~ 0.4*F; y3 ~ 0.3*G + 0.2*z",
                                 sample.nobs = 50, seed = 32, standardized = TRUE, ov.var = c(2, 3, 4, 5, 6, 7, 8)),
  standardized_ov_var_covariance = list(model = "y ~ 0.5*x1 + 0.3*x2; x1 ~~ 0.4*x2", sample.nobs = 50, seed = 33,
                                        standardized = TRUE, ov.var = c(2, 3, 0.5)),
  standardized_ov_var_indicators = list(model = "F =~ x1 + x2 + 0.5*x3; x1 ~~ 0.3*x2; x2 ~ 0.2*1",
                                        sample.nobs = 50, seed = 34, standardized = TRUE, ov.var = c(4, 2, 1)),
  # standardized with ordered variables: the delta parameterization keeps their residual variances, also a
  # negative one (x1 of standardized_large_thresholds)
  standardized_thresholds = list(model = "F =~ x1 + x2 + 0.5*x3; x1 | 0*t1 + 0.5*t2; y ~ 0.4*F; x2 | 1.5*t1",
                                 sample.nobs = 60, seed = 35, standardized = TRUE),
  standardized_large_thresholds = list(model = "F =~ 1.3*x1 + x2; x1 | 0*t1; y ~ 0.4*x1", sample.nobs = 60,
                                       seed = 36, standardized = TRUE),
  ordered_outcome = list(model = "y ~ 0.5*x; y | 0.2*t1", sample.nobs = 60, seed = 26),
  ordered_regressed_indicator = list(model = "F =~ x1 + x2 + x3; x1 ~ 0.4*z; x1 | 0*t1 + 0.8*t2",
                                     sample.nobs = 60, seed = 27),
  ordered_ov_var = list(model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3; x1 | -0.5*t1 + 0.5*t2", sample.nobs = 40,
                        seed = 3, ov.var = c(4, 9, 0.25))
)
sim_options_warnings <- character(0)
for (case in names(sim_options_more)) {
  sim_options_warned <- character(0)
  sim_options_data <- withCallingHandlers(do.call(lavaan::simulateData, sim_options_more[[case]]),
                                          warning = function(w) {
                                            sim_options_warned <<- c(sim_options_warned, conditionMessage(w))
                                            invokeRestart("muffleWarning")
                                          })
  ref(paste0("sem_simdata_options_", case), sim_options_data)
  sim_options_warnings <- c(sim_options_warnings, paste0(case, ": ", gsub("\\s+", " ", trimws(sim_options_warned))))
}
ref("sem_simdata_options_warnings", data.frame(warning = sim_options_warnings))
##########################################################################################
# SIMULATE DATA ORDERED MEANS, STANDARDIZED VARIANCES AND OV.VAR COVARIANCES
##########################################################################################
# lavaan::simulateData with ordered variables whose latent responses have a mean (a latent mean, an intercept, or
# the intercept of an ordered mediator): lav_model_mu gives an ordered variable mean 0, which shows with
# ordered.center = FALSE; thresholds of exogenous predictors and variances of ordered variables (both warn);
# standardized = TRUE with an observed variable only in covariances or intercepts, whose variance the fit with
# correlation = TRUE sets to 1; and ov.var with a covariance written observed ~~ latent, which lavaanify turns into
# latent ~~ observed, so that lav_unstandardize_ov leaves it as it is. Variables only in covariances take the order
# of the statements after lav_pt_covariance_reorder (which swaps x3 ~~ x1 into x1 ~~ x3), also the order of ov.var.
# With the warnings lavaan gives.
sim_extra_cases <- list(
  covariance_order = list(model = "x1 ~~ 0.2*x2; x3 ~~ 0.5*x1; x4 ~ 1*1; x5 ~~ 0.3*x3", sample.nobs = 20, seed = 89),
  ov_var_covariance_order = list(model = "x1 ~~ 0.2*x2; x3 ~~ 0.5*x1; x4 ~ 1*1; x5 ~~ 0.3*x3", sample.nobs = 20,
                                 seed = 90, ov.var = c(1, 2, 3, 4, 5)),
  ov_var_observed_latent = list(model = "F =~ 1*x1 + 0.8*x2; x3 ~~ 0.3*F", sample.nobs = 30, seed = 82,
                                ov.var = c(1, 2, 3)),
  ov_var_predictor_latent = list(model = "y ~ 0.5*x; x ~~ 0.4*F; F =~ 1*a + 0.7*b", sample.nobs = 30, seed = 88,
                                 ov.var = c(2, 3, 4, 5)),
  standardized_ov_var_covariance_only = list(model = "F =~ x1 + x2 + x3; z ~~ 2*z; z ~~ 0.3*x1", sample.nobs = 30,
                                             seed = 77, standardized = TRUE, ov.var = c(1, 2, 3, 4)),
  ordered_latent_mean_uncentered = list(model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3; F ~ 0.5*1; x1 | 0*t1 + 1*t2",
                                        sample.nobs = 50, seed = 44, ordered.center = FALSE),
  ordered_intercept_uncentered = list(model = "F =~ 1*x1 + 0.8*x2; x1 ~ 0.5*1; x1 | 0*t1", sample.nobs = 40,
                                      seed = 49, ordered.center = FALSE),
  ordered_mediator_uncentered = list(model = "y ~ 0.5*x + 2*1; y | 0*t1; z ~ 0.4*y", sample.nobs = 40, seed = 74,
                                     ordered.center = FALSE),
  ordered_exogenous = list(model = "y ~ 0.5*x + 0.3*w; x | 0.2*t1; w | 0*t1", sample.nobs = 60, seed = 46),
  ordered_variances = list(model = "y ~ 0.5*x + 0.3*w; x ~~ 2*x; w ~~ 0.5*w; x | 0*t1; w | 0*t1",
                           sample.nobs = 60, seed = 45),
  standardized_covariance_only = list(model = "F =~ x1 + x2 + x3; z ~~ 2*z; z ~~ 0.3*x1", sample.nobs = 30,
                                      seed = 67, standardized = TRUE),
  standardized_latent_covariance = list(model = "F =~ x1 + x2 + x3; F ~~ 0.3*z; z ~~ 2*z", sample.nobs = 30,
                                        seed = 75, standardized = TRUE),
  standardized_intercept_only = list(model = "F =~ x1 + x2 + x3; z ~ 0.5*1; z ~~ 2*z", sample.nobs = 30,
                                     seed = 76, standardized = TRUE)
)
sim_extra_warnings <- character(0)
for (case in names(sim_extra_cases)) {
  sim_extra_warned <- character(0)
  sim_extra_data <- withCallingHandlers(do.call(lavaan::simulateData, sim_extra_cases[[case]]),
                                        warning = function(w) {
                                          sim_extra_warned <<- c(sim_extra_warned, conditionMessage(w))
                                          invokeRestart("muffleWarning")
                                        })
  ref(paste0("sem_simdata_options_", case), sim_extra_data)
  sim_extra_warnings <- c(sim_extra_warnings, paste0(case, ": ", gsub("\\s+", " ", trimws(sim_extra_warned))))
}
ref("sem_simdata_options_extra_warnings", data.frame(warning = sim_extra_warnings))
# equal thresholds stop in cut()
ref("sem_simdata_options_extra_errors", data.frame(
  case = "ordered_equal_thresholds",
  error = tryCatch(lavaan::simulateData("F =~ 1*x1 + 0.8*x2; x1 | 0*t1 + 0*t2", sample.nobs = 30, seed = 48),
                   error = function(e) conditionMessage(e))
))
##########################################################################################
# SIMULATE DATA WITH GROUP-SPECIFIC VALUES
##########################################################################################
# lavaan::simulateData with several groups whose c(...) modifiers give each group its own value: of a loading, a
# regression, an intercept, a covariance and a threshold; NA (no value, so the default), start values (lavaan's
# ustart, the value simulateData uses, also next to a fixed value and with one group), labels (no value: "0.5" in
# c(a, 0.5) is a label too), one value for every group, and three groups. With standardized = TRUE lavaan gives the
# (residual) variances of every group the values of the first, with R's warning for each (a lavaan bug). The warning
# about the variances of ordered variables names them once per group. A modifier with another number of values
# stops. The data in long form (case, row, variable, value), then every warning and error of each case
sim_groups_cases <- list(
  loadings = list(model = "F =~ x1 + c(0.8, 0.5)*x2 + x3", sample.nobs = c(40, 30), seed = 11),
  structure = list(model = "F =~ x1 + x2; y ~ c(0.5, 0.2)*F; x1 ~ c(0, 1)*1; x2 ~~ c(0.3, 0.1)*y",
                   sample.nobs = c(30, 30), seed = 12),
  free = list(model = "F =~ x1 + c(NA, 0.5)*x2 + x3", sample.nobs = c(20, 20), seed = 13),
  start = list(model = "F =~ x1 + start(c(0.8, 0.5))*x2 + x3", sample.nobs = c(20, 20), seed = 14),
  start_one_group = list(model = "F =~ x1 + 0.6*start(0.8)*x2; y ~ start(0.3)*F; x1 | start(0.5)*t1",
                         sample.nobs = 30, seed = 42),
  labels = list(model = "F =~ x1 + c(a, b)*x2 + x3", sample.nobs = c(20, 20), seed = 15),
  label_number = list(model = "F =~ x1 + c(a, 0.5)*x2 + x3", sample.nobs = c(20, 20), seed = 15),
  thresholds = list(model = "F =~ x1 + x2 + x3; x1 | c(-0.5, 0.5)*t1", sample.nobs = c(30, 30), seed = 16),
  three = list(model = "F =~ x1 + c(0.8, 0.5, 0.2)*x2", sample.nobs = c(10, 10, 10), seed = 17),
  spaces = list(model = "F =~ x1 + c( 0.8 , 0.5 ) * x2", sample.nobs = c(10, 10), seed = 18),
  one_value = list(model = "F =~ x1 + c(0.8)*x2", sample.nobs = c(10, 10), seed = 24),
  one_value_one_group = list(model = "F =~ x1 + c(0.8)*x2", sample.nobs = 10, seed = 24),
  ov_var = list(model = "F =~ x1 + c(0.8, 0.5)*x2", sample.nobs = c(30, 30), seed = 20, ov.var = c(4, 9)),
  empirical = list(model = "F =~ x1 + c(0.8, 0.5)*x2", sample.nobs = c(30, 30), seed = 21, empirical = TRUE),
  skewness = list(model = "F =~ x1 + c(0.8, 0.5)*x2", sample.nobs = c(30, 30), seed = 22, skewness = 1,
                  kurtosis = 2),
  regressions = list(model = "y ~ c(0.5, NA)*x + c(NA, 0.2)*w", sample.nobs = c(10, 10), seed = 39),
  ordered_variances = list(model = "y ~ 0.5*x; x ~~ 2*x; x | 0*t1", sample.nobs = c(10, 10, 10), seed = 43),
  standardized = list(model = "F =~ x1 + c(0.6, 0.4)*x2 + x3", sample.nobs = c(30, 30), seed = 19,
                      standardized = TRUE),
  standardized_same = list(model = "F =~ x1 + x2 + x3", sample.nobs = c(20, 20), seed = 33, standardized = TRUE),
  standardized_latent = list(model = "F =~ x1 + c(0.6, 0.4)*x2; G =~ y1 + y2; G ~ c(0.5, 0.2)*F",
                             sample.nobs = c(20, 20), seed = 31, standardized = TRUE),
  standardized_predictor = list(model = "y ~ c(0.5, 0.3)*x + 0.2*w; F =~ a + b", sample.nobs = c(20, 20),
                                seed = 32, standardized = TRUE),
  standardized_latent_variance = list(model = "F =~ x1 + x2; G =~ y1 + y2; G ~ 0.5*F; G ~~ c(1, 2)*G",
                                      sample.nobs = c(20, 20), seed = 35, standardized = TRUE),
  standardized_second_group = list(model = "F =~ x1 + c(0.5, 1.2)*x2 + x3", sample.nobs = c(20, 20), seed = 36,
                                   standardized = TRUE),
  standardized_ordered = list(model = "F =~ x1 + c(0.6, 0.4)*x2 + x3; x1 | c(0, 0.5)*t1",
                              sample.nobs = c(20, 20), seed = 37, standardized = TRUE),
  standardized_ov_var = list(model = "F =~ x1 + c(0.6, 0.4)*x2", sample.nobs = c(20, 20), seed = 38,
                             standardized = TRUE, ov.var = c(4, 9)),
  standardized_mixed = list(model = "y ~ 0.5*x + 0.3*w; x ~~ 2*x; x | 0*t1; w | 0*t1; F =~ c(0.6, 0.4)*a + b",
                            sample.nobs = c(20, 20), seed = 2, standardized = TRUE),
  error_one_group = list(model = "F =~ x1 + c(0.8, 0.5)*x2", sample.nobs = 10, seed = 25),
  error_long = list(model = "F =~ x1 + c(0.8, 0.5, 0.2)*x2", sample.nobs = c(10, 10), seed = 26),
  error_intercept = list(model = "F =~ x1 + x2; x1 ~ c(0, 1, 2)*1", sample.nobs = c(10, 10), seed = 1),
  error_threshold = list(model = "F =~ x1 + x2; x1 | c(-0.5, 0.5, 1)*t1", sample.nobs = c(10, 10), seed = 1),
  error_covariance = list(model = "F =~ x1 + x2; x1 ~~ c(0.1, 0.2, 0.3)*x2", sample.nobs = c(10, 10), seed = 1),
  error_regression = list(model = "y ~ c(0.1, 0.2, 0.3)*x", sample.nobs = c(10, 10), seed = 1),
  error_start = list(model = "F =~ x1 + start(c(0.8, 0.5, 1))*x2", sample.nobs = c(10, 10), seed = 1),
  error_labels = list(model = "F =~ x1 + c(a, b, d)*x2", sample.nobs = c(10, 10), seed = 1),
  error_label_number = list(model = "F =~ x1 + c(a, 0.5, 1)*x2", sample.nobs = c(10, 10), seed = 1)
)
sim_groups_data <- list()
sim_groups_conditions <- list()
for (case in names(sim_groups_cases)) {
  sim_groups_result <- tryCatch(
    withCallingHandlers(do.call(lavaan::simulateData, sim_groups_cases[[case]]),
                        warning = function(w) {
                          sim_groups_conditions[[length(sim_groups_conditions) + 1]] <<- data.frame(
                            case = case, kind = "warning", text = gsub("\\s+", " ", trimws(conditionMessage(w)))
                          )
                          invokeRestart("muffleWarning")
                        }),
    error = function(e) e
  )
  if (inherits(sim_groups_result, "error")) {
    sim_groups_conditions[[length(sim_groups_conditions) + 1]] <- data.frame(
      case = case, kind = "error", text = gsub("\\s+", " ", trimws(conditionMessage(sim_groups_result)))
    )
  } else {
    sim_groups_data[[case]] <- data.frame(
      case = case, row = rep(seq_len(nrow(sim_groups_result)), times = ncol(sim_groups_result)),
      variable = rep(names(sim_groups_result), each = nrow(sim_groups_result)),
      value = unlist(sim_groups_result, use.names = FALSE)
    )
  }
}
ref("sem_simdata_groups_data", do.call(rbind, sim_groups_data))
ref("sem_simdata_groups_conditions", do.call(rbind, sim_groups_conditions))
ref("sem_simdata_groups_cov", do.call(rbind, lavaan::simulateData(
  "F =~ x1 + c(0.8, 0.5)*x2", sample.nobs = c(30, 20), seed = 27, return.type = "cov"
)))

##########################################################################################
# GLM FITS THAT RWF'S REPORT_LOGISTIC CANNOT REPORT
##########################################################################################
# glm.fit's QR with pivoting leaves an aliased coefficient NA, and a prior weight of 0 leaves the effects and influence
# measures short of the model frame: rwf::report_logistic stops with data.frame()'s error (after car::vif's error,
# which try() prints). The runaway quasi fit (y of -1, 1 and 2, inverse link) ends with one coefficient aliased
glm_stop_infert <- utils::read.csv(file.path(out_dir, "infert.csv"), stringsAsFactors = FALSE)
glm_stop_infert$negative <- ifelse(glm_stop_infert$spontaneous == 0, -1, glm_stop_infert$spontaneous)
glm_stop_infert$age2 <- glm_stop_infert$age * 2
glm_stop_infert$w <- 1
glm_stop_infert$w[c(3, 7)] <- 0
glm_stop_models <- list(
  quasi_inverse_negative = function() {
    glm(negative ~ education, family = quasi(link = "inverse"), data = glm_stop_infert)
  },
  aliased_binomial = function() glm(case ~ age + age2 + parity, family = binomial(), data = glm_stop_infert),
  aliased_quasipoisson = function() glm(case ~ age + age2, family = quasipoisson(), data = glm_stop_infert),
  zero_weights_binomial = function() {
    glm(case ~ age + parity, family = binomial(), data = glm_stop_infert, weights = w)
  },
  zero_weights_quasibinomial = function() {
    glm(case ~ age + parity, family = quasibinomial(), data = glm_stop_infert, weights = w)
  }
)
ref("glm_report_stops", do.call(rbind, lapply(names(glm_stop_models), function(case) {
  model <- suppressWarnings(glm_stop_models[[case]]())
  printed <- character()
  con <- textConnection("printed", "w", local = TRUE)
  old <- options(try.outFile = con)
  error <- tryCatch({
    suppressWarnings(suppressMessages(rwf::report_logistic(model)))
    ""
  }, error = function(e) conditionMessage(e))
  options(old)
  close(con)
  data.frame(case = case, error = error, printed = paste(printed, collapse = "|"), rank = model$rank,
             df_residual = model$df.residual, df_null = model$df.null)
})))
# glm.fit's step halving: in the 24th of these draws the log-binomial fit leaves (0, 1) in an iteration, so glm.fit
# halves its step ("step size truncated: out of bounds") and stops at the boundary; for the small data sets after it
# the first iteration already leaves the bounds, where glm.fit stops
set.seed(1)
for (glm_halving_i in 1:24) {
  glm_halving_x <- stats::runif(30, 0, 10)
  glm_halving_y <- stats::rbinom(30, 1, pmin(0.05 * glm_halving_x + 0.3, 1))
}
ref("glm_halving_data", data.frame(x = glm_halving_x, y = glm_halving_y))
glm_halving_data <- utils::read.csv(file.path(out_dir, "glm_halving_data.csv"))  # the 15 digits pwf reads
glm_halving_fit <- suppressWarnings(glm(y ~ x, family = binomial(link = "log"), data = glm_halving_data))
ref("glm_halving_fit", data.frame(
  term = names(coef(glm_halving_fit)), estimate = unname(coef(glm_halving_fit)), iter = glm_halving_fit$iter,
  boundary = glm_halving_fit$boundary, converged = glm_halving_fit$converged, deviance = glm_halving_fit$deviance
))
ref("glm_halving_fitted", data.frame(fitted = unname(glm_halving_fit$fitted.values)))
glm_invalid_d1 <- data.frame(x = 1:10, y = c(0, 0, 0, 1, 0, 1, 1, 1, 1, 1))
glm_invalid_d2 <- data.frame(x = 1:12, y = c(0, 1, 0, 2, 1, 3, 2, 5, 4, 6, 8, 7))
# and responses that the families' initialize refuses
glm_invalid_d3 <- data.frame(x = 1:8, y = c(0, 1, 0.5, 1.5, 0, 1, 2, 1), z = c(-1, 1, 2, 0, 3, 1, 2, 4))
glm_invalid <- list(
  binomial_log = function() glm(y ~ x, family = binomial(link = "log"), data = glm_invalid_d1),
  binomial_identity = function() glm(y ~ x, family = binomial(link = "identity"), data = glm_invalid_d1),
  poisson_identity = function() glm(y ~ x, family = poisson(link = "identity"), data = glm_invalid_d2),
  binomial_y_above_1 = function() glm(y ~ x, family = binomial(), data = glm_invalid_d3),
  quasibinomial_y_above_1 = function() glm(y ~ x, family = quasibinomial(), data = glm_invalid_d3),
  poisson_negative = function() glm(z ~ x, family = poisson(), data = glm_invalid_d3),
  quasipoisson_negative = function() glm(z ~ x, family = quasipoisson(), data = glm_invalid_d3),
  gamma_zero = function() glm(y ~ x, family = Gamma(), data = glm_invalid_d3),
  inverse_gaussian_zero = function() glm(y ~ x, family = inverse.gaussian(), data = glm_invalid_d3)
)
ref("glm_invalid_start", do.call(rbind, lapply(names(glm_invalid), function(case) {
  data.frame(case = case, error = tryCatch({
    suppressWarnings(glm_invalid[[case]]())
    ""
  }, error = function(e) conditionMessage(e)))
})))

##########################################################################################
# FACTORIAL ANOVA WITH A MISSING BETWEEN VALUE
##########################################################################################
# ez groups the data with plyr, which keeps a missing between value as a group of its own: a participant with one row
# of B1 NA gets two labels ("1 G" and "1 NA") and a missing cell; a participant whose B1 is all NA counts as a group
# in ez's balance check and passes ez's checks, and then car's Anova of the mixed design stops, while the lm of a
# between-only design leaves the participant out. Every warning, then the error or the omnibus table
ezna_fd <- utils::read.csv(file.path(out_dir, "factorial_data.csv"), stringsAsFactors = FALSE)
ezna_all <- ezna_fd
ezna_all$B1[ezna_all$id == 1] <- NA
ezna_row <- ezna_fd
ezna_row$B1[1] <- NA
ezna_between <- ezna_fd[ezna_fd$W1 == "A" & ezna_fd$W2 == "D", ]
ezna_between_all <- ezna_between
ezna_between_all$B1[ezna_between_all$id == 1] <- NA
ezna_extra <- rbind(ezna_between, transform(ezna_between[1, ], id = 99, B1 = NA))
ezna_cases <- list(
  mixed_all = list(ezna_all, list(within = "W1", between = "B1")),
  mixed_one_row = list(ezna_row, list(within = "W1", between = "B1")),
  between_all = list(ezna_between_all, list(between = c("B1", "B2"))),
  between_extra = list(ezna_extra, list(between = c("B1", "B2")))
)
ref("factorial_missing_between", do.call(rbind, lapply(names(ezna_cases), function(case) {
  rows <- list()
  result <- tryCatch(
    withCallingHandlers(
      do.call(rwf::report_factorial_anova, c(list(df = ezna_cases[[case]][[1]], dv = "DV1", wid = "id"),
                                             ezna_cases[[case]][[2]])),
      warning = function(w) {
        rows[[length(rows) + 1]] <<- data.frame(case = case, kind = "warning", text = conditionMessage(w), DFn = NA,
                                                DFd = NA, F = NA, p = NA)
        invokeRestart("muffleWarning")
      },
      message = function(m) invokeRestart("muffleMessage")
    ),
    error = function(e) e
  )
  if (inherits(result, "error")) {
    rows[[length(rows) + 1]] <- data.frame(case = case, kind = "error", text = conditionMessage(result), DFn = NA,
                                           DFd = NA, F = NA, p = NA)
  } else {
    omnibus <- result$omnibus
    rows[[length(rows) + 1]] <- data.frame(case = case, kind = "omnibus", text = omnibus$Effect, DFn = omnibus$DFn,
                                           DFd = omnibus$DFd, F = omnibus$F, p = omnibus$p)
  }
  do.call(rbind, rows)
})))
##########################################################################################
# FACTORIAL ANOVA WITH MISSING VALUES IN COVARIATES OR diff
##########################################################################################
# rwf averages every numeric column per participant and cell (na.rm = TRUE) before ez, and plyr keeps a missing
# factor value as a group of its own. ez's ANCOVA then fits lm(dv ~ covariate) on points that can still have a
# missing value: lm leaves them out, and ez's fitted() no longer fits its points (a numeric covariate is centered
# first, so one missing value leaves no point). ez fits a within-subjects covariate one participant after another, in
# R's order of the ids: id 5 before id 10. diff keeps a missing between value as a group too. Every warning, then the
# error or the omnibus table
ezcov_fd <- utils::read.csv(file.path(out_dir, "factorial_data.csv"), stringsAsFactors = FALSE)
ezcov_fd$BC <- (ezcov_fd$id %% 5) + ezcov_fd$id / 10
ezcov_fd$WC <- (seq_len(nrow(ezcov_fd)) %% 7) + 0.5
ezcov_na <- function(column, rows) {
  data <- ezcov_fd
  data[[column]][rows] <- NA
  return(data)
}
ezcov_id1 <- ezcov_fd$id == 1
ezcov_diff <- ezcov_na("B1", ezcov_id1)
ezcov_diff <- ezcov_diff[ezcov_diff$W2 != "F", ]
ezcov_order <- ezcov_na("W2", 40)
ezcov_order$DV1[ezcov_order$id == 10 & ezcov_order$W2 == "D"] <- NA
ezcov_cases <- list(
  diff_mixed = list(ezcov_diff, list(within = "W1", within_full = "W2", between = "B1", diff = "W2")),
  diff_between = list(ezcov_diff, list(within_full = c("W1", "W2"), between = "B1", diff = "W2")),
  between_factor_all = list(ezcov_na("B2", ezcov_id1), list(within = "W1", between = "B1", between_covariates = "B2")),
  between_factor_row = list(ezcov_na("B2", 1), list(within = "W1", between = "B1", between_covariates = "B2")),
  between_numeric_all = list(ezcov_na("BC", ezcov_id1), list(within = "W1", between = "B1", between_covariates = "BC")),
  between_numeric_row = list(ezcov_na("BC", 1), list(within = "W1", between = "B1", between_covariates = "BC")),
  between_dv_row = list(ezcov_na("DV1", 1), list(within = "W1", between = "B1", between_covariates = "B2")),
  within_factor_row = list(ezcov_na("W2", 1), list(within = "W1", between = "B1", within_covariates = "W2")),
  within_numeric_row = list(ezcov_na("WC", 1), list(within = "W1", between = "B1", within_covariates = "WC")),
  within_numeric_cell = list(
    ezcov_na("WC", ezcov_id1 & ezcov_fd$W1 == "A"),
    list(within = "W1", between = "B1", within_covariates = "WC")
  ),
  within_dv_row = list(ezcov_na("DV1", 1), list(within = "W1", between = "B1", within_covariates = "W2")),
  within_order = list(ezcov_order, list(within = "W1", between = "B1", within_covariates = "W2"))
)
# every warning of rwf::report_factorial_anova() on each case (its data and design), then its error or its omnibus
# table, a row each
ez_conditions <- function(cases) {
  result <- do.call(rbind, lapply(names(cases), function(case) {
    rows <- list()
    result <- tryCatch(
      withCallingHandlers(
        do.call(rwf::report_factorial_anova, c(list(df = cases[[case]][[1]], dv = "DV1", wid = "id"),
                                               cases[[case]][[2]])),
        warning = function(w) {
          rows[[length(rows) + 1]] <<- data.frame(case = case, kind = "warning", text = conditionMessage(w),
                                                  DFn = NA, DFd = NA, F = NA, p = NA)
          invokeRestart("muffleWarning")
        },
        message = function(m) invokeRestart("muffleMessage")
      ),
      error = function(e) e
    )
    if (inherits(result, "error")) {
      rows[[length(rows) + 1]] <- data.frame(case = case, kind = "error", text = conditionMessage(result),
                                             DFn = NA, DFd = NA, F = NA, p = NA)
    } else {
      omnibus <- result$omnibus
      rows[[length(rows) + 1]] <- data.frame(case = case, kind = "omnibus", text = omnibus$Effect,
                                             DFn = omnibus$DFn, DFd = omnibus$DFd, F = omnibus$F, p = omnibus$p)
    }
    return(do.call(rbind, rows))
  }))
  return(result)
}
ref("factorial_missing_covariates", ez_conditions(cases = ezcov_cases))
##########################################################################################
# FACTORIAL ANOVA WITH UNUSED COVARIATE LEVELS AND RELABELED IDS
##########################################################################################
# ez gives a factor covariate Helmert contrasts and does not refactor it, so lm() drops a level that is not in the
# data, with a warning: once for a between-subjects covariate, once per participant for a within-subjects one. Ids
# that repeat across the groups of B1 are relabeled ("1 g", "1 H"), and ez fits a within-subjects covariate one
# participant after another in R's order of the new labels (g < H < i), not in the order of their codes (H < g < i):
# "1 g", with a missing covariate value, comes before "1 H", with missing values of the dependent variable. Every
# warning, then the error or the omnibus table
ezlev_unused_between <- ezcov_fd
ezlev_unused_between$B2 <- factor(ezlev_unused_between$B2, levels = c("J", "K", "L", "M"))
ezlev_unused_within <- ezcov_fd
ezlev_unused_within$W2 <- factor(ezlev_unused_within$W2, levels = c("D", "E", "F", "M"))
ezlev_relabel <- ezcov_fd
ezlev_relabel$id <- (ezlev_relabel$id - 1) %/% 3 + 1
ezlev_relabel$B1 <- unname(c(G = "g", H = "H", I = "i")[ezlev_relabel$B1])
ezlev_order <- ezlev_relabel
ezlev_order$W2[1] <- NA
ezlev_order$DV1[ezcov_fd$id == 2 & ezcov_fd$W2 == "D"] <- NA
ezlev_design <- list(within = "W1", between = "B1")
ezlev_cases <- list(
  unused_between = list(ezlev_unused_between, c(ezlev_design, between_covariates = "B2")),
  unused_within = list(ezlev_unused_within, c(ezlev_design, within_covariates = "W2")),
  relabel = list(ezlev_relabel, c(ezlev_design, within_covariates = "W2")),
  relabel_order = list(ezlev_order, c(ezlev_design, within_covariates = "W2"))
)
ref("factorial_covariate_levels", ez_conditions(cases = ezlev_cases))
##########################################################################################
# MIXLM ANOVA WITH FIXED FACTORS, UNBALANCED DATA AND NESTING (random_anova)
##########################################################################################
# mixlm::Anova(mixlm::lm(...), type = "III"), which rwf::extract_components() reads, of a person x item x time
# design: all random, time and item fixed (unrestricted, mixlm's default, and restricted), unbalanced (rows
# dropped), with an empty person x item cell (aliased coefficients: car's model comparisons of a glm with
# contr.treatment, or contr.poly for an ordered time), persons nested in groups (own labels, where group is aliased,
# and labels repeated in each group), interactions with a random factor written without r() (mixlm's warning, and
# R's cbind() warning), the two models pwf refused before 24/12, and three-way models of a design with two
# replicates per cell. Also rwf::extract_components() and rwf::compute_shrout() of the components where all of
# them are numbers.
set.seed(2412)
mixlm_design <- expand.grid(time = 1:4, item = 1:3, person = 1:12)
mixlm_person <- rnorm(12)
mixlm_person_time <- matrix(rnorm(48, sd = 0.6), nrow = 12)
mixlm_person_item <- matrix(rnorm(36, sd = 0.4), nrow = 12)
mixlm_design$response <- mixlm_person[mixlm_design$person] + 0.4 * mixlm_design$time + 0.2 * mixlm_design$item +
  mixlm_person_time[cbind(mixlm_design$person, mixlm_design$time)] +
  mixlm_person_item[cbind(mixlm_design$person, mixlm_design$item)] + rnorm(nrow(mixlm_design), sd = 0.5)
mixlm_design$group <- ifelse(mixlm_design$person <= 6, "a", "b")
mixlm_design$member <- (mixlm_design$person - 1) %% 6 + 1
ref("mixlm_design", mixlm_design)
mixlm_factors <- mixlm_design
for (mixlm_column in c("time", "item", "person", "group", "member")) {
  mixlm_factors[[mixlm_column]] <- factor(mixlm_factors[[mixlm_column]])
}
# rows dropped (1-based) for the unbalanced designs, and the empty cell person 3 x item 2
mixlm_unbalanced <- mixlm_factors[-c(2, 7, 15, 40, 41, 77, 100, 131), ]
mixlm_empty <- mixlm_factors[!(mixlm_factors$person == "3" & mixlm_factors$item == "2"), ]
# time as an ordered factor: car's glm codes it with contr.poly, not contr.treatment
mixlm_empty_ordered <- mixlm_empty
mixlm_empty_ordered$time <- factor(mixlm_empty_ordered$time, ordered = TRUE)
# two replicates of each person x item x time cell, for models with the three-way interaction
mixlm_replicates <- expand.grid(replicate = 1:2, time = 1:3, item = 1:2, person = 1:6)
mixlm_replicates$response <- mixlm_person[mixlm_replicates$person] + 0.4 * mixlm_replicates$time +
  mixlm_person_time[cbind(mixlm_replicates$person, mixlm_replicates$time)] +
  rnorm(nrow(mixlm_replicates), sd = 0.5)
ref("mixlm_replicates", mixlm_replicates)
mixlm_three <- mixlm_replicates
for (mixlm_column in c("time", "item", "person")) {
  mixlm_three[[mixlm_column]] <- factor(mixlm_three[[mixlm_column]])
}
mixlm_three_unbalanced <- mixlm_three[-c(1, 4, 13, 30, 50, 51), ]
mixlm_six <- response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item)
mixlm_mixed <- response ~ time * r(person) + item * r(person) + time * item
mixlm_cases <- list(
  all_random = list(mixlm_six, mixlm_factors, TRUE),
  fixed = list(mixlm_mixed, mixlm_factors, TRUE),
  fixed_restricted = list(mixlm_mixed, mixlm_factors, FALSE),
  fixed_written_first = list(response ~ r(person) * time + r(person) * item, mixlm_factors, TRUE),
  unbalanced_random = list(mixlm_six, mixlm_unbalanced, TRUE),
  unbalanced_fixed = list(mixlm_mixed, mixlm_unbalanced, TRUE),
  unbalanced_fixed_restricted = list(mixlm_mixed, mixlm_unbalanced, FALSE),
  empty_random = list(mixlm_six, mixlm_empty, TRUE),
  empty_fixed = list(response ~ time * r(person) + item * r(person), mixlm_empty, TRUE),
  empty_ordered = list(mixlm_six, mixlm_empty_ordered, TRUE),
  nested_own_labels = list(response ~ group + r(person):group, mixlm_factors, TRUE),
  nested_repeated_labels = list(response ~ group / r(member) + time, mixlm_factors, TRUE),
  nested_repeated_restricted = list(response ~ group / r(member) + time, mixlm_unbalanced, FALSE),
  nested_random = list(response ~ r(group) / r(member), mixlm_unbalanced, TRUE),
  interaction_without_r = list(response ~ r(person) + time + person:time, mixlm_factors, TRUE),
  # two random terms and three random interactions: random.worker's cbind() warns too
  interactions_without_r = list(response ~ r(person) + r(item) + time + person:time + item:time + person:item,
                                mixlm_factors, TRUE),
  old_refused_fixed = list(response ~ r(person) + item, mixlm_factors, TRUE),
  old_refused_unbalanced = list(response ~ r(time) * r(person), mixlm_factors[-c(1, 7, 20), ], TRUE),
  three_random = list(response ~ r(person) * r(time) * r(item), mixlm_three, TRUE),
  three_fixed = list(response ~ r(person) * time * item, mixlm_three, TRUE),
  three_fixed_restricted = list(response ~ r(person) * time * item, mixlm_three, FALSE),
  three_one_fixed = list(response ~ r(person) * time * r(item), mixlm_three, TRUE),
  three_one_fixed_restricted = list(response ~ r(person) * time * r(item), mixlm_three, FALSE),
  three_unbalanced_fixed = list(response ~ r(person) * time * item, mixlm_three_unbalanced, TRUE),
  three_unbalanced_one_fixed = list(response ~ r(person) * time * r(item), mixlm_three_unbalanced, FALSE)
)
mixlm_rows <- list()
mixlm_shrout <- list()
for (mixlm_case in names(mixlm_cases)) {
  mixlm_spec <- mixlm_cases[[mixlm_case]]
  mixlm_warning <- character(0)
  mixlm_model <- withCallingHandlers(
    mixlm::lm(mixlm_spec[[1]], data = mixlm_spec[[2]], unrestricted = mixlm_spec[[3]]),
    warning = function(w) {
      mixlm_warning <<- c(mixlm_warning, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  )
  mixlm_message <- character(0)
  mixlm_anova <- withCallingHandlers(mixlm::Anova(mixlm_model, type = "III"), message = function(m) {
    mixlm_message <<- c(mixlm_message, conditionMessage(m))
    invokeRestart("muffleMessage")
  })
  mixlm_components <- suppressWarnings(extract_components(mixlm_model))$components
  mixlm_table <- mixlm_anova$anova
  mixlm_rows[[mixlm_case]] <- data.frame(
    case = mixlm_case, term = rownames(mixlm_table), mean_sq = mixlm_table[["Mean Sq"]],
    sum_sq = mixlm_table[["Sum Sq"]], df = mixlm_table[["Df"]], f_value = mixlm_table[["F value"]],
    p_value = mixlm_table[["Pr(>F)"]],
    f_values = if ("F values" %in% names(mixlm_table)) mixlm_table[["F values"]] else NA,
    columns = paste(names(mixlm_table), collapse = "|"),
    var_comps = mixlm_anova$var.comps, denom_df = mixlm_anova$denom.df,
    component = as.character(mixlm_components$component), vc = mixlm_components$VC,
    vc_percent = mixlm_components$vc_percent,
    warning = paste(mixlm_warning, collapse = "|"), message = paste(trimws(mixlm_message), collapse = "|")
  )
  mixlm_vc <- stats::setNames(mixlm_components$VC, mixlm_components$component)
  mixlm_needed <- c("person", "person:item", "time", "time:person", "Residuals")
  mixlm_shrout[[mixlm_case]] <- if (all(mixlm_needed %in% names(mixlm_vc))) {
    tryCatch(
      data.frame(case = mixlm_case, suppressWarnings(compute_shrout(
        sperson = mixlm_vc[["person"]], spersonitem = mixlm_vc[["person:item"]], stime = mixlm_vc[["time"]],
        spersontime = mixlm_vc[["time:person"]], serror = mixlm_vc[["Residuals"]], m = 3, k = 4
      ))[, c("measure", "result")], error = ""),
      error = function(e) data.frame(case = mixlm_case, measure = NA, result = NA, error = conditionMessage(e))
    )
  }
}
ref("mixlm_anova", do.call(rbind, mixlm_rows))
ref("mixlm_shrout", do.call(rbind, mixlm_shrout))
##########################################################################################
# MIXLM ANOVA WITH EQUAL MARGINS, A FACTOR WITH AND WITHOUT r() AND AN UNUSED LEVEL (random_anova)
##########################################################################################
# mixlm::Anova(mixlm::lm(...), type = "III") of designs whose margins are balanced while their cells are not:
# person x item counts 2 1 1 / 1 2 1 / 1 1 2 (equal person and item counts), and time (2) x item (2) x person (4)
# with 3 or 1 observations per cell (equal counts in every two-way cell). The terms are not orthogonal, so car's
# type III sums of squares are not the cell-mean effects of a balanced design. Also mixlm's random.worker when a
# factor is written with and without r(): it takes the positions of the r() terms among the terms of the formula
# without r(), so the warning names another term (time * r(person) + item * person) or R stops (item * person +
# r(person) * time); and a factor with an unused level, which model.frame drops.
set.seed(2512)
margins_rows <- list()
margins_counts <- matrix(c(2, 1, 1, 1, 2, 1, 1, 1, 2), 3)
for (margins_p in 1:3) {
  for (margins_i in 1:3) {
    for (margins_k in seq_len(margins_counts[margins_p, margins_i])) {
      margins_rows[[length(margins_rows) + 1]] <- c(margins_p, margins_i)
    }
  }
}
margins_two <- as.data.frame(do.call(rbind, margins_rows))
names(margins_two) <- c("person", "item")
margins_two$response <- rnorm(3)[margins_two$person] + 0.5 * margins_two$item + rnorm(nrow(margins_two))
ref("mixlm_margins_two", margins_two)
margins_rows <- list()
margins_sign <- list(c(1, -1), c(1, -1), c(1, -1, 1, -1))
for (margins_t in 1:2) {
  for (margins_i in 1:2) {
    for (margins_p in 1:4) {
      margins_n <- 2 + margins_sign[[1]][margins_t] * margins_sign[[2]][margins_i] * margins_sign[[3]][margins_p]
      for (margins_k in seq_len(margins_n)) {
        margins_rows[[length(margins_rows) + 1]] <- c(margins_t, margins_i, margins_p)
      }
    }
  }
}
margins_three <- as.data.frame(do.call(rbind, margins_rows))
names(margins_three) <- c("time", "item", "person")
margins_three$response <- rnorm(4)[margins_three$person] + 0.3 * margins_three$time +
  rnorm(nrow(margins_three), sd = 0.6)
ref("mixlm_margins_three", margins_three)
margins_factors <- function(d) {
  for (margins_column in setdiff(names(d), "response")) d[[margins_column]] <- factor(d[[margins_column]])
  d
}
margins_unused <- margins_factors(margins_three)
margins_unused$person <- factor(margins_unused$person, levels = c(1:4, 99))
margins_cases <- list(
  two_random = list(response ~ r(person) + r(item), margins_factors(margins_two), TRUE),
  two_fixed = list(response ~ r(person) + item, margins_factors(margins_two), TRUE),
  three_random = list(response ~ r(time) * r(person) + r(item) * r(person) + r(time) * r(item),
                      margins_factors(margins_three), TRUE),
  three_fixed_restricted = list(response ~ time * r(person) + item * r(person), margins_factors(margins_three),
                                FALSE),
  with_and_without_r = list(response ~ time * r(person) + item * person, margins_factors(margins_three), TRUE),
  with_and_without_r_error = list(response ~ item * person + r(person) * time, margins_factors(margins_three),
                                  TRUE),
  unused_level = list(response ~ r(person) * time, margins_unused, FALSE)
)
margins_result <- list()
for (margins_case in names(margins_cases)) {
  margins_spec <- margins_cases[[margins_case]]
  margins_warning <- character(0)
  margins_result[[margins_case]] <- tryCatch({
    margins_model <- withCallingHandlers(
      mixlm::lm(margins_spec[[1]], data = margins_spec[[2]], unrestricted = margins_spec[[3]]),
      warning = function(w) {
        margins_warning <<- c(margins_warning, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    )
    margins_anova <- mixlm::Anova(margins_model, type = "III")
    margins_components <- suppressWarnings(extract_components(margins_model))$components
    margins_table <- margins_anova$anova
    data.frame(
      case = margins_case, term = rownames(margins_table), mean_sq = margins_table[["Mean Sq"]],
      sum_sq = margins_table[["Sum Sq"]], df = margins_table[["Df"]], f_value = margins_table[["F value"]],
      p_value = margins_table[["Pr(>F)"]], columns = paste(names(margins_table), collapse = "|"),
      var_comps = margins_anova$var.comps, denom_df = margins_anova$denom.df,
      component = as.character(margins_components$component), vc = margins_components$VC,
      vc_percent = margins_components$vc_percent, warning = paste(margins_warning, collapse = "|"), error = ""
    )
  }, error = function(e) {
    data.frame(
      case = margins_case, term = NA, mean_sq = NA, sum_sq = NA, df = NA, f_value = NA, p_value = NA,
      columns = NA, var_comps = NA, denom_df = NA, component = NA, vc = NA, vc_percent = NA,
      warning = paste(margins_warning, collapse = "|"), error = conditionMessage(e)
    )
  })
}
ref("mixlm_margins_anova", do.call(rbind, margins_result))
##########################################################################################
# SEM MULTI-GROUP CALL (lavaan's call text of direct cfa()/sem() calls with group, group.equal, group.partial, std.lv and estimator)
##########################################################################################
# rwf's report_cfa writes str_replace_all(deparse(model@call), " ", ""); called directly (not by do.call), the call
# names the model and the data
sem_call_data <- utils::read.csv(file.path(out_dir, "sem_group_data.csv"), stringsAsFactors = FALSE)
sem_call_model <- "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9"
sem_call_fits <- list(
  estimator = lavaan::cfa(sem_call_model, data = sem_call_data, estimator = "ML"),
  partial = lavaan::cfa(sem_call_model, data = sem_call_data, group = "school", group.equal = c("loadings", "intercepts"),
                        group.partial = c("visual =~ x2", "x3 ~ 1")),
  stdlv = lavaan::sem(sem_call_model, data = sem_call_data, group = "age3", group.equal = "loadings", std.lv = TRUE,
                      estimator = "ml")
)
ref("sem_group_call", do.call(rbind, lapply(names(sem_call_fits), function(case)
  data.frame(case = case, call = gsub(" ", "", deparse(sem_call_fits[[case]]@call), fixed = TRUE))
)))
##########################################################################################
# SEM MULTI-GROUP MORE CASES (structural models, covariates with fixed.x TRUE and FALSE, labels, NA groups, keywords)
##########################################################################################
# the verifier's cases: regressions and an observed covariate with groups, fixed.x = FALSE, user labels with
# residual.covariances, three groups with NA in the group column and in an indicator, std.lv rules, and the
# group.equal keywords lavaan accepts besides the eight kinds ("none", "", "all", "thresholds", composites)
sem_more_data <- utils::read.csv(file.path(out_dir, "sem_group_data.csv"), stringsAsFactors = FALSE)
sem_more_data$age3[c(5, 17, 101)] <- NA
sem_more_data$x5[c(3, 44, 200, 250)] <- NA
sem_more_data$sexg <- ifelse(sem_more_data$sex == 1, "boy", "girl")
sem_more_two <- "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6"
sem_more_cases <- list(
  reg_fixedx = list(model = paste(sem_more_two, "; textual ~ visual + ageyr"), group = "school",
                    group.equal = c("loadings", "regressions")),
  reg_freex = list(model = paste(sem_more_two, "; textual ~ visual + ageyr"), group = "school",
                   group.equal = c("loadings", "intercepts", "residuals"), fixed.x = FALSE),
  means_lvcov = list(model = sem_more_two, group = "school", group.equal = c("loadings", "means", "lv.covariances")),
  labels_rescov = list(model = "visual =~ x1 + a*x2 + a*x3; textual =~ x4 + x5 + x6; x1 ~~ x4", group = "school",
                       group.equal = c("loadings", "residual.covariances")),
  three_na = list(model = paste(sem_more_two, "; speed =~ x7 + x8 + x9"), group = "age3",
                  group.equal = c("loadings", "intercepts", "residuals", "lv.variances"),
                  group.partial = c("x5 ~~ x5", "x7 ~ 1")),
  stdlv_scalar = list(model = sem_more_two, group = "sexg", group.equal = c("loadings", "intercepts"), std.lv = TRUE),
  stdlv_lvvar = list(model = sem_more_two, group = "school", group.equal = c("loadings", "lv.variances"), std.lv = TRUE),
  regress_lv = list(model = paste(sem_more_two, "; speed =~ x7 + x8 + x9; speed ~ visual + textual"), group = "sexg",
                    group.equal = c("loadings", "intercepts", "regressions", "lv.variances")),
  ov_reg = list(model = "visual =~ x1 + x2 + x3; x9 ~ visual + x7", group = "school",
                group.equal = c("loadings", "regressions", "intercepts", "residuals")),
  partial_reversed = list(model = "visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; x1 ~~ x4", group = "school",
                          group.equal = c("loadings", "intercepts", "residual.covariances"),
                          group.partial = c("x4 ~~ x1", "x3~1"))
)
sem_more_fits <- lapply(sem_more_cases, function(a) {
  suppressWarnings(do.call(lavaan::sem, c(list(model = a$model, data = sem_more_data), a[setdiff(names(a), "model")])))
})
ref("sem_group_more_parameters", do.call(rbind, lapply(names(sem_more_fits), function(case) {
  pe <- lavaan::parameterEstimates(sem_more_fits[[case]], standardized = TRUE)
  data.frame(case = case, pe[, c("lhs", "op", "rhs", "group", "label", "est", "se", "std.lv", "std.all")])
})))
ref("sem_group_more_fit", do.call(rbind, lapply(names(sem_more_fits), function(case) {
  fm <- lavaan::fitMeasures(sem_more_fits[[case]])
  data.frame(case = case, measure = names(fm), value = as.numeric(fm))
})))
ref("sem_group_more_groups", do.call(rbind, lapply(names(sem_more_fits), function(case) {
  fit <- sem_more_fits[[case]]
  data.frame(case = case, group = lavaan::lavInspect(fit, "group.label"), nobs = unlist(lavaan::lavInspect(fit, "nobs")),
             norig = unlist(fit@Data@norig))
})))
sem_more_keywords <- list(none = "none", empty = "", all = "all", all_loadings = c("all", "loadings"),
                          none_loadings = c("none", "loadings"), thresholds = "thresholds",
                          composite = c("loadings", "composite.loadings"), invalid = c("loadings", "loading"))
ref("sem_group_more_keywords", do.call(rbind, lapply(names(sem_more_keywords), function(case) {
  fit <- tryCatch(lavaan::cfa("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; x1 ~~ x4", data = sem_more_data,
                              group = "school", group.equal = sem_more_keywords[[case]]),
                  error = function(e) conditionMessage(e))
  if (is.character(fit)) {
    return(data.frame(case = case, npar = NA, df = NA, chisq = NA, error = trimws(gsub("\\s+", " ", fit))))
  }
  fm <- lavaan::fitMeasures(fit, c("npar", "df", "chisq"))
  data.frame(case = case, npar = fm[["npar"]], df = fm[["df"]], chisq = fm[["chisq"]], error = "")
})))
sem_more_tiny <- sem_more_data
sem_more_tiny$tiny <- c(rep("few", 5), sem_more_tiny$school[-(1:5)])
ref("sem_group_more_errors", data.frame(
  case = "tiny_group",
  error = tryCatch(lavaan::cfa(sem_more_two, data = sem_more_tiny, group = "tiny"),
                   error = function(e) trimws(gsub("\\s+", " ", conditionMessage(e))))
))
# the scalar model of a higher-order factor: lavaan frees all four latent means in groups 2..G, which
# are not identified together; lavaan fits it, inverts the information and warns
sem_more_ho <- withCallingHandlers(
  lavaan::cfa("visual =~ x1 + x2 + x3; textual =~ x4 + x5 + x6; speed =~ x7 + x8 + x9; g =~ visual + textual + speed",
              data = sem_more_data, group = "age3", group.equal = c("loadings", "intercepts")),
  warning = function(w) invokeRestart("muffleWarning")
)
ref("sem_group_more_higher_scalar_parameters", data.frame(
  lavaan::parameterEstimates(sem_more_ho, standardized = TRUE)[, c("lhs", "op", "rhs", "group", "label", "est", "se",
                                                                   "std.lv", "std.all")]
))
sem_more_ho_fit <- lavaan::fitMeasures(sem_more_ho)
ref("sem_group_more_higher_scalar_fit", data.frame(measure = names(sem_more_ho_fit), value = as.numeric(sem_more_ho_fit)))
##########################################################################################
# EFA RANDOM STARTS 2026-12-24 (psych::fa and psych::principal with n.rotations = 20 after set.seed; _efa.py's fa_rotations; principal's rotations and nfactors)
##########################################################################################
# self-contained; needs psych attached (GPArotation finds psych's vgQ.bimin on the search path).
# Data: the test data (lavaan_data.csv, E1-E5 and N1-N5), psych::bfi rows 1-500 items 1-25 and
# Harman74 (n.obs = 145), as efa_hook_data_bfi.csv and efa_hook_data_harman.csv. Each case runs
# set.seed(seed) and then psych::fa (or psych::principal) with 20 starts: faRotations draws 20
# k x k starts from rnorm, rotates from each and keeps the best by its hyperplane count.
# efa_random_starts_cases.csv: one row per call (error, number of warnings and their texts,
# number of messages, factor labels, the next rnorm(1)); efa_random_starts_long.csv: case,
# block (loadings, phi, rot_mat), row, V1..V3. The Target of the target rotations: 1 where the
# varimax loading of the unrotated solution is largest, else 0.
suppressPackageStartupMessages(library(psych))
rs_data <- list(
  test = utils::read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5), paste0("N", 1:5))],
  bfi = utils::read.csv(file.path(out_dir, "efa_hook_data_bfi.csv")),
  harman = as.matrix(utils::read.csv(file.path(out_dir, "efa_hook_data_harman.csv"))))
rownames(rs_data$harman) <- colnames(rs_data$harman)
rs_n_obs <- list(test = NA, bfi = NA, harman = 145)
rs_block <- function(case, name, m) {
  if (is.null(m) || length(m) == 0) return(NULL)
  m <- unclass(as.matrix(m))
  dimnames(m) <- NULL
  out <- matrix(NA_real_, nrow(m), 3)
  out[, seq_len(ncol(m))] <- m
  colnames(out) <- paste0("V", 1:3)
  data.frame(case = case, block = name, row = seq_len(nrow(m)), out, stringsAsFactors = FALSE)
}
rs_target <- function(ds, k) {
  u <- unclass(psych::fa(rs_data[[ds]], k, n.obs = rs_n_obs[[ds]], rotate = "none")$loadings)
  main <- max.col(abs(stats::varimax(u)$loadings), ties.method = "first")
  outer(seq_len(nrow(u)), seq_len(k), function(i, j) ifelse(main[i] == j, 1, 0))
}
rs_rotations <- c("oblimin", "quartimin", "simplimax", "geominQ", "bentlerQ", "Varimax", "quartimax",
                  "bentlerT", "geominT", "Promax", "promax", "varimax", "equamax", "bifactor",
                  "biquartimin", "varimin", "cluster", "targetT", "TargetT", "targetQ", "TargetQ")
rs_cases <- list()
rs_long <- list()
rs_run <- function(case, fun, args, seed) {
  set.seed(seed)
  warned <- character(0)
  n_message <- 0
  junk <- utils::capture.output(type = "message", model <- withCallingHandlers(
    tryCatch(do.call(fun, args), error = function(e) e),
    warning = function(w) {
      warned <<- c(warned, conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      n_message <<- n_message + 1
    }))
  after <- stats::rnorm(1)
  error <- if (inherits(model, "error")) conditionMessage(model) else NA
  rs_cases[[case]] <<- data.frame(
    case = case, error = error, n_warnings = length(warned),
    warnings = paste(unique(warned), collapse = " | "), n_messages = n_message,
    columns = if (is.na(error)) paste(colnames(model$loadings), collapse = ",") else NA,
    next_rnorm = after, stringsAsFactors = FALSE)
  if (is.na(error)) {
    rs_long[[case]] <<- rbind(rs_block(case, "loadings", model$loadings), rs_block(case, "phi", model$Phi),
                              rs_block(case, "rot_mat", model$rot.mat))
  }
}
for (ds in names(rs_data)) for (k in 2:3) {
  if (ds != "test" && k == 2) next
  target <- rs_target(ds, k)
  for (rot in rs_rotations) {
    if (rot %in% c("bifactor", "biquartimin") && k == 2) next
    for (seed in if (ds == "test") c(1, 7) else 1) {
      args <- list(rs_data[[ds]], k, n.obs = rs_n_obs[[ds]], rotate = rot, n.rotations = 20)
      if (rot %in% c("targetT", "TargetT")) args$Target <- target
      if (rot == "TargetQ") args$Target <- list(target)
      rs_run(paste("fa", ds, k, rot, seed, sep = "|"), psych::fa, args, seed)
    }
  }
}
# psych::principal with n.rotations = 20 (faRotations without psych's ..., so without a Target)
for (rot in c("oblimin", "geominQ", "Varimax", "quartimax", "Promax", "varimax", "bifactor", "biquartimin",
              "varimin", "cluster", "targetQ", "TargetQ", "foo")) {
  for (k in 2:3) {
    if (rot %in% c("bifactor", "biquartimin") && k == 2) next
    rs_run(paste("principal", "test", k, rot, 1, sep = "|"), psych::principal,
           list(rs_data$test, k, rotate = rot, n.rotations = 20), 1)
  }
}
# psych::principal with one start (its default): the rotations that take a Target (with and without
# one), those that take none (with one they stop), "TargetQ" and "target" (not rotated), and
# nfactors that are not whole numbers or are text (case principal1|test|<nfactors>|<rotate>|<with Target>)
rs_pc_target <- rs_target("test", 3)
for (rot in c("targetT", "TargetT", "targetQ", "TargetQ", "target", "cluster", "varimin", "bifactor",
              "biquartimin", "equamax", "promax", "Promax", "oblimin")) {
  for (k in 2:3) for (with_target in c(TRUE, FALSE)) {
    args <- list(rs_data$test, k, rotate = rot)
    if (with_target) args$Target <- rs_pc_target[, 1:k]
    rs_run(paste("principal1", "test", k, rot, with_target, sep = "|"), psych::principal, args, 1)
  }
}
for (nf in list(2.5, "2", "1", 2.9, "3", 0.5, 1.5)) {
  rs_run(paste("principal1", "test", nf, "varimax", FALSE, sep = "|"), psych::principal,
         list(rs_data$test, nf), 1)
}
ref("efa_random_starts_cases", do.call(rbind, unname(rs_cases)))
ref("efa_random_starts_long", do.call(rbind, unname(rs_long)))
##########################################################################################
# EFA INFERT HEYWOOD 2026-12-24 (psych::fa of cor(infert) with 2 factors: two uniquenesses on optim's bound)
##########################################################################################
# psych::fa(cor(x), 2, n.obs = 1) for five columns of infert (tests/reference/infert.csv), after set.seed(1) (fa
# draws its 20 random starts): an ultra-Heywood case, where two uniquenesses end on L-BFGS-B's lower bound of
# 0.005 and minres's gradient is not the gradient of its objective. A last-bit change of the correlation matrix
# sends optim on another path (pandas' corr() against R's cor(): objectives 5e-5 apart), so pwf's test computes
# R's cor() to the last bit (_rcompat.r_cov).
heywood_x <- utils::read.csv(file.path(out_dir, "infert.csv"),
                             stringsAsFactors = FALSE)[, c("age", "parity", "induced", "case", "spontaneous")]
set.seed(1)
heywood_model <- suppressWarnings(suppressMessages(psych::fa(cor(heywood_x), 2, n.obs = 1)))
ref("efa_infert_heywood", data.frame(objective = heywood_model$objective, TLI = heywood_model$TLI,
                                     BIC = heywood_model$BIC, next_rnorm = stats::rnorm(1)))
ref("efa_infert_heywood_loadings", data.frame(variable = rownames(heywood_model$loadings),
                                              unclass(heywood_model$loadings),
                                              uniquenesses = heywood_model$uniquenesses, check.names = FALSE))
##########################################################################################
# EFA RANDOM STARTS ERRORS 2026-12-24 (psych::fa with unknown rotations and Targets it cannot use; principal(nfactors = "abc"))
##########################################################################################
# self-contained; the test data (lavaan_data.csv, E1-E5 and N1-N5). psych::fa's faRotations (n.rotations = 20)
# draws all its starts before the loop, so an error inside the loop leaves R's random state 20 k^2 normals on:
# an unknown rotation (a message per start, then "object 'rot.mat' not found"), and a Target that the rotation
# cannot take or that has the wrong shape. With n.rotations = 1, an unknown rotation is not rotated (one message).
# The Target: 1 where the varimax loading of the unrotated solution is largest, else 0.
# efa_random_starts_errors.csv: one row per call (error, numbers of messages and warnings, factor labels, the
# next rnorm(1)); efa_random_starts_errors_loadings.csv: the loadings of fa(rotate = "foo", n.rotations = 1).
suppressPackageStartupMessages(library(psych))
se_x <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5), paste0("N", 1:5))]
se_u <- unclass(psych::fa(se_x, 3, rotate = "none")$loadings)
se_main <- max.col(abs(stats::varimax(se_u)$loadings), ties.method = "first")
se_target <- outer(seq_len(nrow(se_u)), 1:3, function(i, j) ifelse(se_main[i] == j, 1, 0))
se_cases <- list()
se_run <- function(case, fun, args, seed) {
  set.seed(seed)
  n_warning <- 0
  n_message <- 0
  junk <- utils::capture.output(type = "message", model <- withCallingHandlers(
    tryCatch(do.call(fun, args), error = function(e) e),
    warning = function(w) {
      n_warning <<- n_warning + 1
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      n_message <<- n_message + 1
    }))
  after <- stats::rnorm(1)
  error <- if (inherits(model, "error")) conditionMessage(model) else NA
  se_cases[[case]] <<- data.frame(
    case = case, error = error, n_messages = n_message, n_warnings = n_warning,
    columns = if (is.na(error)) paste(colnames(model$loadings), collapse = ",") else NA,
    next_rnorm = after, stringsAsFactors = FALSE)
  model
}
se_run("fa|foo|20", psych::fa, list(se_x, 3, rotate = "foo"), 2)
se_run("fa|Oblimin|20", psych::fa, list(se_x, 3, rotate = "Oblimin", n.rotations = 5), 2)
se_foo <- se_run("fa|foo|1", psych::fa, list(se_x, 3, rotate = "foo", n.rotations = 1), 2)
for (rot in c("cluster", "varimin", "biquartimin", "equamax", "promax")) {
  se_run(paste("fa", rot, "Target", sep = "|"), psych::fa, list(se_x, 3, rotate = rot, Target = se_target), 3)
}
se_run("fa|targetT|narrow", psych::fa, list(se_x, 3, rotate = "targetT", Target = se_target[, 1:2]), 3)
se_run("fa|TargetQ|narrow", psych::fa, list(se_x, 3, rotate = "TargetQ", Target = list(se_target[, 1:2])), 3)
se_run("fa|TargetQ|matrix", psych::fa, list(se_x, 3, rotate = "TargetQ", Target = se_target), 3)
se_run("principal|abc|1", psych::principal, list(se_x, "abc"), 3)
ref("efa_random_starts_errors", do.call(rbind, unname(se_cases)))
ref("efa_random_starts_errors_loadings", data.frame(variable = rownames(se_foo$loadings), unclass(se_foo$loadings),
                                                    check.names = FALSE))
# psych::fa(rotate = "targetQ") with random starts leaves the loadings unrotated but keeps the Phi of the loop's
# Promax: for mtcars[, 1:7] with 2 factors, det(solve(model, r)) < 0, so log() gives NaN with R's warning
# "NaNs produced", the objective is NaN and factor.stats reports no RMSEA, BIC and SABIC (NULL)
se_mtcars <- utils::read.csv(file.path(out_dir, "efa_hook_data_mtcars.csv"))[, 1:7]
set.seed(5)
se_warned <- character(0)
junk <- utils::capture.output(type = "message", se_nan <- withCallingHandlers(
  psych::fa(se_mtcars, 2, rotate = "targetQ", n.rotations = 3),
  warning = function(w) {
    se_warned <<- c(se_warned, conditionMessage(w))
    invokeRestart("muffleWarning")
  }))
ref("efa_random_starts_nan", data.frame(
  n_promax = sum(grepl("Promax was used instead", se_warned)), n_nan = sum(se_warned == "NaNs produced"),
  objective = se_nan$objective, STATISTIC = se_nan$STATISTIC, TLI = se_nan$TLI, CFI = se_nan$CFI,
  RMSEA_null = is.null(se_nan$RMSEA), BIC_null = is.null(se_nan$BIC), SABIC_null = is.null(se_nan$SABIC),
  next_rnorm = stats::rnorm(1)))
##########################################################################################
# CFA ORDINAL REGRESSIONS (regressions among latent variables with ordered indicators)
##########################################################################################
# rwf's report_cfa on lavaan's sem(ordered = TRUE) with regressions among the factors: a chain F1 -> F2 -> F3
# (delta, std.lv, theta), two predictors, two outcomes (lavaan adds their residual covariance), equal labels
# on two regressions (ULSMV) and a model with := (an indirect and a total effect).
rg_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))
rg_three <- "F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F3 =~ A1 + A2 + A3"
rg_cases <- list(
  chain = list(model = paste0(rg_three, "; F2 ~ F1; F3 ~ F2"), args = list()),
  chain_stdlv = list(model = paste0(rg_three, "; F2 ~ F1; F3 ~ F2"), args = list(std.lv = TRUE)),
  chain_theta = list(model = paste0(rg_three, "; F2 ~ F1; F3 ~ F2"), args = list(parameterization = "theta")),
  two_pred = list(model = "E =~ E1 + E2 + E3; N =~ N1 + N2 + N3; A =~ A1 + A2 + A3; A ~ E + N", args = list()),
  two_out = list(model = paste0(rg_three, "; F2 ~ F1; F3 ~ F1"),
                 args = list(std.lv = TRUE, parameterization = "theta")),
  equal = list(model = "E =~ E1 + E2 + E3; N =~ N1 + N2 + N3; A =~ A1 + A2 + A3; A ~ b*E + b*N",
               args = list(estimator = "ULSMV")),
  defined = list(model = paste0(rg_three, "; F2 ~ a*F1; F3 ~ b*F2 + c*F1; ind := a*b; tot := c + a*b"),
                 args = list())
)
rg_shapes <- NULL
for (case in names(rg_cases)) {
  spec <- rg_cases[[case]]
  fit <- do.call(lavaan::sem, c(list(spec$model, data = rg_df, ordered = TRUE), spec$args))
  rep <- report_cfa(fit)
  ref(paste0("cfa_regression_", case, "_parameters"), rep$parameters)
  ref(paste0("cfa_regression_", case, "_mi"), rep$modification_indices)
  ref(paste0("cfa_regression_", case, "_predict"), rep$predict)
  ref(paste0("cfa_regression_", case, "_fit"), data.frame(name = rownames(rep$fit_indices), value = rep$fit_indices$fit))
  ref(paste0("cfa_regression_", case, "_rsquare"), data.frame(name = rownames(rep$r_squared), value = rep$r_squared$r_squared))
  for (what in c("unstandardized_estimates", "standardized_estimates")) {
    for (matrix_name in c("beta", "psi")) {
      ref(paste0("cfa_regression_", case, "_", what, "_", matrix_name),
          data.frame(row = rownames(rep[[what]][[matrix_name]]), unclass(rep[[what]][[matrix_name]]), check.names = FALSE))
    }
  }
  rg_shapes <- rbind(rg_shapes, data.frame(case = case, parameters = nrow(rep$parameters), mi = nrow(rep$modification_indices),
                                           fit = nrow(rep$fit_indices), predict_cols = ncol(rep$predict),
                                           est_names = paste(names(rep$unstandardized_estimates), collapse = " ")))
}
ref("cfa_regression_shapes", rg_shapes)
##########################################################################################
# CFA ORDINAL SMALL FACTORS (factors with one or two indicators: lavaan's warnings, standard errors, fit measures)
##########################################################################################
# A factor with one or two indicators: lavaan warns that it cannot compute the standard errors (the information
# matrix cannot be inverted) or that the vcov is not positive definite (its numerical inverse succeeded), and
# lavaan's post-fit check warns about negative residual variances. The model of one factor with two indicators
# has df -1: the test statistic is NA. A latent covariance fixed above 1 (std.lv) gives the post-fit check's warning
# that the latent covariance matrix is not positive definite. A fixed covariance above the starting values of its
# variances (0.05 for a free latent variance, 1 for a latent response) gives lav_start_check_cov's warning before
# the fit; 0.04 does not.
sm_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))
sm_cases <- list(
  one = list(model = "F =~ E1", args = list()),
  two = list(model = "F =~ E1 + E2", args = list()),
  two_stdlv = list(model = "F =~ E1 + E2", args = list(std.lv = TRUE)),
  two_theta = list(model = "F =~ E1 + E2", args = list(parameterization = "theta")),
  two_two = list(model = "F1 =~ E1 + E2; F2 =~ N1 + N2", args = list()),
  two_three = list(model = "F1 =~ E1 + E2; F2 =~ N1 + N2 + N3", args = list()),
  notpd = list(model = "F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F1 ~~ 2*F2", args = list(std.lv = TRUE)),
  start_cov = list(model = "F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F1 ~~ 0.3*F2", args = list()),
  start_cov_small = list(model = "F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F1 ~~ 0.04*F2", args = list()),
  start_resid = list(model = "F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; E1 ~~ 1.5*E2",
                     args = list(parameterization = "theta"))
)
sm_warnings <- NULL
for (case in names(sm_cases)) {
  spec <- sm_cases[[case]]
  warned <- character(0)
  fit <- withCallingHandlers(do.call(lavaan::cfa, c(list(spec$model, data = sm_df, ordered = TRUE), spec$args)),
                             warning = function(w) {
                               warned <<- c(warned, conditionMessage(w))
                               invokeRestart("muffleWarning")
                             })
  ref(paste0("cfa_small_", case, "_parameters"), lavaan::parameterEstimates(fit))
  fm <- suppressWarnings(lavaan::fitMeasures(fit))
  ref(paste0("cfa_small_", case, "_fit"), data.frame(measure = names(fm), value = as.numeric(fm)))
  sm_warnings <- rbind(sm_warnings, data.frame(case = case, warning = if (length(warned)) gsub("\\s+", " ", trimws(warned)) else ""))
}
ref("cfa_small_warnings", sm_warnings)
# The fit measures of one factor with two indicators (df -1) for each estimator: rmsea.scaled is 0, but NA with
# the mean-adjusted test of WLSM and ULSM.
sm_estimators <- NULL
for (estimator in c("WLSMV", "ULSMV", "DWLS", "ULS", "WLSM", "ULSM")) {
  fit <- suppressWarnings(lavaan::cfa("F =~ E1 + E2", data = sm_df, ordered = TRUE, estimator = estimator))
  fm <- suppressWarnings(lavaan::fitMeasures(fit))
  sm_estimators <- rbind(sm_estimators, data.frame(estimator = estimator, measure = names(fm), value = as.numeric(fm)))
}
ref("cfa_small_two_estimators_fit", sm_estimators)
##########################################################################################
# CFA ORDINAL CALL AND TEXT LEVELS (lavaan's call keeps the arguments given at their defaults; text categories)
##########################################################################################
# lavaan's fit@call (rwf's report_cfa()$call) shows every argument given, also at its default value, in the order
# given after model, data and ordered. A text column with ordered = TRUE: R's factor() sorts its categories in
# the locale's order (a < A < b < B < c), not by code point.
cl_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))
df <- cl_df[, c("E1", "E2", "E3")]
model <- "F =~ E1 + E2 + E3"
cl_fits <- list(
  defaults = lavaan::cfa(model, data = df, ordered = TRUE, std.lv = FALSE, missing = "listwise",
                         parameterization = "delta"),
  theta = lavaan::cfa(model, data = df, ordered = TRUE, estimator = "WLSMV", std.lv = TRUE, missing = "default",
                      parameterization = "theta"),
  sem = lavaan::sem(model, data = df, ordered = TRUE, meanstructure = TRUE, fixed.x = FALSE),
  as_given = lavaan::cfa(model, data = df, ordered = c("E1", "E2", "E3"), missing = "Listwise",
                         parameterization = "Delta", estimator = "wlsmv")
)
ref("cfa_call_given", do.call(rbind, lapply(names(cl_fits), function(case) {
  data.frame(case = case, call = report_cfa(cl_fits[[case]])$call$call)
})))
text_df <- df
text_df$E1 <- c("a", "A", "b", "B", "c")[df$E1]
ref("cfa_text_levels_data", text_df)
ref("cfa_text_levels_parameters", lavaan::parameterEstimates(lavaan::cfa(model, data = text_df, ordered = TRUE)))
##########################################################################################
# CFA ORDINAL HEYWOOD REGRESSIONS, DEFINITIONS AND SINGULAR TESTS (verifier's cases)
##########################################################################################
# Regressions with negative residual variances of two factors (F3, F4): lavaan's R squared is NA above 1, and
# its cov.std divides a latent covariance by the square roots of the absolute values of the (residual) variances
# (parameters, inspect "std" and the modification indices' sepc.all). Definitions (:=) may use one given later in
# the model (lavaan sorts them); a definition that uses the label of a fixed parameter stops. A model that is not
# identified with df > 0 (a factor with one indicator; two orthogonal factors with two each): the robust test
# cannot invert the information, so the scaled statistic and the scaled and robust measures are NA, with
# lav_test_sb's warning (not for DWLS, which has the standard test only).
vh_df <- read.csv(file.path(out_dir, "lavaan_data.csv"))
vh_three <- "F1 =~ E1 + E2 + E3; F2 =~ N1 + N2 + N3; F3 =~ A1 + A2 + A3"
vh_fit <- suppressWarnings(lavaan::sem(paste0(vh_three, "; F4 =~ E4 + E5 + N4 + N5; F3 ~ F1 + F2; F4 ~ F3; E1 ~~ E2"),
                                       data = vh_df, ordered = TRUE))
vh_rep <- suppressWarnings(report_cfa(vh_fit))
ref("cfa_verify_heywood_parameters", vh_rep$parameters)
ref("cfa_verify_heywood_rsquare", data.frame(name = rownames(vh_rep$r_squared), value = vh_rep$r_squared$r_squared))
vh_psi <- vh_rep$standardized_estimates$psi
ref("cfa_verify_heywood_std_psi", data.frame(row = rownames(vh_psi), unclass(vh_psi), check.names = FALSE))
ref("cfa_verify_heywood_mi", vh_rep$modification_indices[, c("lhs", "op", "rhs", "mi", "epc", "sepc.all")])
vh_order <- lavaan::sem(paste0(vh_three, "; F2 ~ a*F1; F3 ~ b*F2 + c*F1; tot := c + ind; ind := a*b"),
                        data = vh_df, ordered = TRUE)
ref("cfa_verify_definitions_order", lavaan::parameterEstimates(vh_order, standardized = TRUE))
ref("cfa_verify_definitions_fixed", data.frame(error = tryCatch({
  lavaan::sem("F1 =~ l1*E1 + E2 + E3; F2 =~ N1 + N2 + N3; F2 ~ a*F1; d := l1*a", data = vh_df, ordered = TRUE)
  "no error"
}, error = function(e) gsub("\\s+", " ", trimws(sub("^.*?: ", "", conditionMessage(e)))))))
vh_cases <- list(
  single = list(model = "F1 =~ E1 + E2 + E3; F2 =~ N1", estimator = "WLSMV"),
  single_wlsm = list(model = "F1 =~ E1 + E2 + E3; F2 =~ N1", estimator = "WLSM"),
  single_dwls = list(model = "F1 =~ E1 + E2 + E3; F2 =~ N1", estimator = "DWLS"),
  orth_two = list(model = "F1 =~ E1 + E2; F2 =~ N1 + N2; F1 ~~ 0*F2", estimator = "ULSMV")
)
vh_warnings <- NULL
vh_fits <- NULL
for (case in names(vh_cases)) {
  warned <- character(0)
  fit <- withCallingHandlers(lavaan::cfa(vh_cases[[case]]$model, data = vh_df, ordered = TRUE,
                                         estimator = vh_cases[[case]]$estimator),
                             warning = function(w) {
                               warned <<- c(warned, conditionMessage(w))
                               invokeRestart("muffleWarning")
                             })
  vh_warnings <- rbind(vh_warnings, data.frame(case = case, warning = if (length(warned)) gsub("\\s+", " ", trimws(warned)) else ""))
  fm <- suppressWarnings(lavaan::fitMeasures(fit))
  vh_fits <- rbind(vh_fits, data.frame(case = case, measure = names(fm), value = as.numeric(fm)))
}
ref("cfa_verify_singular_warnings", vh_warnings)
ref("cfa_verify_singular_fit", vh_fits)
# lavaan's R squared follows the variance rows of the parameter table: the ones the model gives come first.
vh_r2 <- lavaan::lavInspect(lavaan::sem(paste0("F3 ~~ F3; ", vh_three, "; F2 ~ F1; F3 ~ F2; E2 ~~ 1*E2"), data = vh_df,
                                        ordered = TRUE, parameterization = "theta"), "rsquare")
ref("cfa_verify_rsquare_order", data.frame(name = names(vh_r2), value = as.numeric(vh_r2)))
##########################################################################################
# SEM MULTI-GROUP WITH GROUP-SPECIFIC MODIFIERS
##########################################################################################
# lavaan's c(...) modifiers in a multi-group cfa(): a label in each group (equal labels make the loadings equal,
# different ones do not), a value fixed in one group and free in the other (NA), equal intercepts by labels, start
# values (which change nothing), user labels next to group.equal = "loadings" (the labeled loading stays free),
# one value for every group, three groups, and c(0.6) in a fit without groups. Parameters and fit measures; a
# vector of another length stops
sem_modifier_data <- utils::read.csv(file.path(out_dir, "sem_group_data.csv"), stringsAsFactors = FALSE)
sem_modifier_two <- "textual =~ x4 + x5 + x6"
sem_modifier_cases <- list(
  labels_equal = list(model = paste("visual =~ x1 + c(a, a)*x2 + c(b, b)*x3;", sem_modifier_two), group = "school"),
  labels_differ = list(model = paste("visual =~ x1 + c(a, b)*x2 + x3;", sem_modifier_two), group = "school"),
  fixed_free = list(model = paste("visual =~ x1 + c(0.6, NA)*x2 + x3;", sem_modifier_two), group = "school"),
  intercepts = list(model = paste("visual =~ x1 + x2 + x3;", sem_modifier_two, "; x1 ~ c(i, i)*1; x4 ~ c(j, j)*1"),
                    group = "school"),
  start_values = list(model = paste("visual =~ x1 + start(c(0.5, 0.6))*x2 + x3;", sem_modifier_two),
                      group = "school"),
  labels_group_equal = list(model = paste("visual =~ x1 + c(a, b)*x2 + x3;", sem_modifier_two), group = "school",
                            group.equal = "loadings"),
  one_value = list(model = paste("visual =~ x1 + c(0.6)*x2 + x3;", sem_modifier_two), group = "school"),
  three = list(model = paste("visual =~ x1 + c(a, a, b)*x2 + x3;", sem_modifier_two), group = "age3"),
  single_group = list(model = paste("visual =~ x1 + c(0.6)*x2 + x3;", sem_modifier_two))
)
sem_modifier_fits <- lapply(sem_modifier_cases, function(a) do.call(lavaan::cfa, c(list(data = sem_modifier_data), a)))
ref("sem_group_modifiers_parameters", do.call(rbind, lapply(names(sem_modifier_fits), function(case) {
  pe <- lavaan::parameterEstimates(sem_modifier_fits[[case]], standardized = TRUE)
  if (is.null(pe$group)) {
    pe$group <- 1L
  }
  if (is.null(pe$label)) {
    pe$label <- ""
  }
  return(data.frame(case = case, pe[, c("lhs", "op", "rhs", "group", "label", "est", "se", "std.lv", "std.all")]))
})))
ref("sem_group_modifiers_fit", do.call(rbind, lapply(names(sem_modifier_fits), function(case) {
  fm <- lavaan::fitMeasures(sem_modifier_fits[[case]])
  return(data.frame(case = case, measure = names(fm), value = as.numeric(fm)))
})))
sem_modifier_errors <- list(
  long = list(model = paste("visual =~ x1 + c(a, b, d)*x2 + x3;", sem_modifier_two), group = "school"),
  single_group = list(model = paste("visual =~ x1 + c(0.6, 0.5)*x2 + x3;", sem_modifier_two))
)
ref("sem_group_modifiers_errors", do.call(rbind, lapply(names(sem_modifier_errors), function(case) {
  error <- tryCatch(do.call(lavaan::cfa, c(list(data = sem_modifier_data), sem_modifier_errors[[case]])),
                    error = function(e) conditionMessage(e))
  return(data.frame(case = case, error = trimws(gsub("\\s+", " ", error))))
})))
##########################################################################################
# CFA ORDINAL SYNTAX: ONE-GROUP MODIFIERS, RESTRICTED THRESHOLDS AND IGNORED VARIANCES
##########################################################################################
# lavaan's c(...) modifiers in an ordinal cfa() without groups: c(0.7) is the value 0.7, c(a) the label a (equal
# loadings), start(c(0.9)) a start value and c(-0.6) a fixed threshold; two values stop lavaan. Thresholds that are
# fixed, equal or constrained make fitMeasures() warn and give NA robust measures (lav_fit_catml_check), also in
# theta and with DWLS, which has no robust measures. With parameterization "delta" lavaan ignores the variances of
# ordered variables that the syntax gives, with a warning. Parameters, fit measures and the warnings of the fit
# and of fitMeasures(). Data: the cfa_scale_data of section "CFA ORDINAL SCALE ROWS"
cfa_syntax_data <- utils::read.csv(file.path(out_dir, "cfa_scale_data.csv"))
cfa_syntax_six <- "F =~ x1 + x2 + x3 + x4 + x5 + x6"
cfa_syntax_cases <- list(
  value = list(model = "F =~ x1 + c(0.7)*x2 + x3 + x4 + x5 + x6"),
  labels = list(model = "F =~ x1 + c(a)*x2 + c(a)*x3 + x4 + x5 + x6"),
  start = list(model = "F =~ x1 + start(c(0.9))*x2 + x3 + x4 + x5 + x6"),
  threshold = list(model = paste0(cfa_syntax_six, "; x1 | c(-0.6)*t1")),
  equal_thresholds = list(model = paste0(cfa_syntax_six, "; x1 | a*t1; x2 | a*t1")),
  constrained_thresholds = list(model = paste0(cfa_syntax_six, "; x1 | a*t1; x2 | b*t1; a == b")),
  theta_threshold = list(model = paste0(cfa_syntax_six, "; x1 | -0.6*t1"), parameterization = "theta"),
  dwls_threshold = list(model = paste0(cfa_syntax_six, "; x1 | -0.6*t1"), estimator = "DWLS"),
  variances = list(model = paste0(cfa_syntax_six, "; x1 ~~ NA*x1; x2 ~~ x2")),
  fixed_variance = list(model = paste0(cfa_syntax_six, "; x1 ~~ 0.5*x1"))
)
cfa_syntax_conditions <- list()
cfa_syntax_catch <- function(case, stage, expression) {
  return(withCallingHandlers(expression, warning = function(w) {
    cfa_syntax_conditions[[length(cfa_syntax_conditions) + 1]] <<- data.frame(
      case = case, stage = stage, text = trimws(gsub("\\s+", " ", conditionMessage(w)))
    )
    invokeRestart("muffleWarning")
  }))
}
cfa_syntax_fits <- lapply(names(cfa_syntax_cases), function(case) {
  return(cfa_syntax_catch(case, "fit", do.call(lavaan::cfa, c(list(data = cfa_syntax_data, ordered = TRUE),
                                                              cfa_syntax_cases[[case]]))))
})
names(cfa_syntax_fits) <- names(cfa_syntax_cases)
ref("cfa_ordinal_syntax_parameters", do.call(rbind, lapply(names(cfa_syntax_fits), function(case) {
  pe <- lavaan::parameterEstimates(cfa_syntax_fits[[case]], standardized = TRUE)
  if (is.null(pe$label)) {
    pe$label <- ""
  }
  return(data.frame(case = case, pe[, c("lhs", "op", "rhs", "label", "est", "se", "std.lv", "std.all")]))
})))
ref("cfa_ordinal_syntax_fit", do.call(rbind, lapply(names(cfa_syntax_fits), function(case) {
  fm <- cfa_syntax_catch(case, "measures", lavaan::fitMeasures(cfa_syntax_fits[[case]]))
  return(data.frame(case = case, measure = names(fm), value = as.numeric(fm)))
})))
cfa_syntax_error <- tryCatch(
  lavaan::cfa("F =~ x1 + c(0.7, 0.5)*x2 + x3 + x4 + x5 + x6", data = cfa_syntax_data, ordered = TRUE),
  error = function(e) conditionMessage(e)
)
cfa_syntax_conditions[[length(cfa_syntax_conditions) + 1]] <- data.frame(
  case = "two_values", stage = "error", text = trimws(gsub("\\s+", " ", cfa_syntax_error))
)
ref("cfa_ordinal_syntax_conditions", do.call(rbind, cfa_syntax_conditions))
##########################################################################################
# SEM SYNTAX STATEMENTS AND SINGLE-GROUP EDGE CASES
##########################################################################################
# lavaan 0.7-4's parser (parser = "open"): a statement goes on over a line break after an operator, "+", "-", "*",
# "/", "^", "?", "," or "(" and before an operator, "+", "*" or ")"; comments with # and ! that hold a ";"; several
# statements on a line; blank lines; quoted labels; and the syntax lavaan refuses, with its error. The user rows of
# lavaanify(). Fits on Holzinger-Swineford x1-x6 (sem_constraints_data): a statement continued over lines, quoted
# labels, a saturated model (chisq 0, not -7e-14), an unidentified one (no standard errors), a singular information
# with labels (MASS::ginv of the bordered information), and sample covariances that are not positive definite (four
# complete rows: lavaan stops; a fixed.x predictor that is twice another: it warns and does not fit), with the
# warnings and errors of each (without lavaan's "lavaan->function():" prefix).
syntax_edge_text <- function(condition) {
  text <- sub("^lavaan->[^:]+\\(\\):\\s*", "", conditionMessage(condition))
  return(trimws(gsub("\\s+", " ", text)))
}
syntax_edge_cases <- list(
  continued_plus = "F =~ 1*x1 + 0.8*x2 +\n 0.6*x3",
  continued_operator = "F =~\n x1 + x2\n x3 ~~ x3",
  next_plus = "F =~ x1 + x2\n + x3",
  next_star = "F =~ x1 + 0.5\n*x2",
  comment_semicolon = "F =~ x1 + x2 + x3 # a; b\nx1 ~~ x2",
  comment_bang = "F =~ x1 + x2 + x3 ! a; b\nx1 ~~ x2",
  several = "F =~ x1 + x2 + x3; x1 ~~ x2",
  blank_lines = "\n\nF =~ x1 + x2 + x3\n\n\n  x1 ~~ x2\n\n",
  quoted = "F =~ x1 + \"a#b\"*x2 + x3",
  quoted_semicolon = "F =~ x1 + 'a;b'*x2 + x3",
  label_function = "F =~ x1 + label(\"a\"\n)*x2 + equal(\"a\")*x3",
  comment_end = "F =~ x1 + x2 + x3 # end",
  comment_line = "# first\nF =~ x1 + x2 + x3",
  defined = "F =~ x1 + a*x2 + b*x3\nab :=\n a*b",
  constraint = "F =~ x1 + a*x2 + b*x3\na ==\n b",
  start_parenthesis = "F =~ x1 + start(\n0.5)*x2 + x3",
  double_semicolon = "F =~ x1 + x2 + x3;;\n;x1 ~~ x2;",
  crlf = "F =~ x1 + x2 +\r\n x3\r\nx1 ~~ x2",
  two_left = "F + G =~ x1 + x2",
  next_plus_number = "F =~ x1 + x2\n+0.6*x3",
  semicolon_after_plus = "F =~ x1 + x2 +; x3",
  dangling_plus = "F =~ x1 + x2 +",
  no_operator = "F =~ x1 + x2 + x3\nx4",
  minus_next = "F =~ x1 + x2\n- x3",
  spaced_operator = "F = ~ x1 + x2",
  two_names = "F =~ x1 x2",
  single_equal = "F = x1",
  blank_first = "\nF =~ x1 + x2\nx4"
)
syntax_edge_rows <- list()
syntax_edge_conditions <- list()
for (case in names(syntax_edge_cases)) {
  result <- tryCatch(lavaan::lavaanify(syntax_edge_cases[[case]]), error = function(e) e)
  if (inherits(result, "error")) {
    syntax_edge_conditions[[length(syntax_edge_conditions) + 1]] <- data.frame(
      case = case, kind = "error", text = syntax_edge_text(result)
    )
    next
  }
  user <- result[result$user == 1L, ]
  syntax_edge_rows[[length(syntax_edge_rows) + 1]] <- data.frame(
    case = case, lhs = user$lhs, op = user$op, rhs = user$rhs, free = as.integer(user$free > 0),
    ustart = user$ustart, label = user$label
  )
}
ref("sem_syntax_edge_rows", do.call(rbind, syntax_edge_rows))
syntax_edge_data <- utils::read.csv(file.path(out_dir, "sem_constraints_data.csv"))
syntax_edge_twice <- syntax_edge_data
syntax_edge_twice$z1 <- syntax_edge_twice$x1
syntax_edge_twice$z2 <- 2 * syntax_edge_twice$x1
syntax_edge_fits <- list(
  continued = list(
    model = "visual =~ x1 + x2 +\n x3 # a; b\ntextual =~ x4 +\n x5 + x6 ! c; d\n visual ~~ textual",
    data = syntax_edge_data
  ),
  quoted = list(model = "visual =~ x1 + \"a#b\"*x2 + 'a#b'*x3; textual =~ x4 + x5 + x6", data = syntax_edge_data),
  saturated = list(model = "f1 =~ x1 + x2 + x3", data = syntax_edge_data),
  unidentified = list(model = "f1 =~ x1 + x2", data = syntax_edge_data),
  labels_singular = list(model = "f1 =~ x1 + a*x2; f2 =~ x3 + a*x4; f1 ~~ 0*f2", data = syntax_edge_data),
  few_rows = list(model = "f1 =~ x1 + x2 + x3; f2 =~ x4 + x5 + x6", data = syntax_edge_data[1:4, ]),
  twice_x = list(model = "f2 =~ x4 + x5 + x6; f2 ~ z1 + z2", data = syntax_edge_twice, kind = "sem")
)
syntax_edge_parameters <- list()
syntax_edge_measures <- list()
for (case in names(syntax_edge_fits)) {
  spec <- syntax_edge_fits[[case]]
  fitter <- if (identical(spec$kind, "sem")) lavaan::sem else lavaan::cfa
  fit <- withCallingHandlers(
    tryCatch(fitter(spec$model, data = spec$data), error = function(e) e),
    warning = function(w) {
      syntax_edge_conditions[[length(syntax_edge_conditions) + 1]] <<- data.frame(
        case = case, kind = "warning", text = syntax_edge_text(w)
      )
      invokeRestart("muffleWarning")
    }
  )
  if (inherits(fit, "error")) {
    syntax_edge_conditions[[length(syntax_edge_conditions) + 1]] <- data.frame(
      case = case, kind = "error", text = syntax_edge_text(fit)
    )
    next
  }
  pe <- lavaan::parameterEstimates(fit)
  if (is.null(pe$label)) {
    pe$label <- ""
  }
  if (is.null(pe$se)) {
    pe$se <- NA_real_
  }
  syntax_edge_parameters[[length(syntax_edge_parameters) + 1]] <- data.frame(
    case = case, pe[, c("lhs", "op", "rhs", "label", "est", "se")],
    converged = lavaan::lavInspect(fit, "converged")
  )
  if (lavaan::lavInspect(fit, "converged")) {
    fm <- lavaan::fitMeasures(fit)
    syntax_edge_measures[[length(syntax_edge_measures) + 1]] <- data.frame(
      case = case, measure = names(fm), value = as.numeric(fm)
    )
  }
}
ref("sem_syntax_edge_parameters", do.call(rbind, syntax_edge_parameters))
ref("sem_syntax_edge_fit", do.call(rbind, syntax_edge_measures))
ref("sem_syntax_edge_conditions", do.call(rbind, syntax_edge_conditions))
# rwf's check_heywood of the unidentified fit: no issues, converged
syntax_edge_heywood <- check_heywood(
  suppressWarnings(lavaan::cfa("f1 =~ x1 + x2", data = syntax_edge_data)),
  verbose = FALSE
)
ref("sem_syntax_edge_heywood", data.frame(
  has_issues = syntax_edge_heywood$has_issues, converged = syntax_edge_heywood$converged,
  issues = length(syntax_edge_heywood$issues)
))
##########################################################################################
# SIMULATE DATA MASS AND OV.VAR LENGTH
##########################################################################################
# lavaan::simulateData(mass = TRUE) draws with MASS::mvrnorm (the eigenvectors of eigen(), whose signs are the
# LAPACK's), also with empirical = TRUE and for the normals of skewness and kurtosis (Vale-Maurelli), and with
# several groups; an ov.var longer than the number of observed variables uses its first values. The data of
# each case, under its seed.
sim_mass_cases <- list(
  normal = list(model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3; x1 ~~ 0.5*x1", sample.nobs = 30, seed = 31, mass = TRUE),
  empirical = list(model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3; x2 ~~ 0.6*x2", sample.nobs = 25, seed = 32, mass = TRUE,
                   empirical = TRUE),
  nonnormal = list(model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3", sample.nobs = 40, seed = 33, mass = TRUE,
                   skewness = 1, kurtosis = 2),
  groups = list(
    model = "F =~ 1*x1 + c(0.8, 0.5)*x2 + 0.6*x3; x1 ~~ 0.5*x1; x2 ~~ 0.7*x2", sample.nobs = c(20, 15), seed = 34,
    mass = TRUE
  ),
  ov_var_longer = list(model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3", sample.nobs = 20, seed = 35,
                       ov.var = c(4, 9, 1, 16, 25))
)
for (case in names(sim_mass_cases)) {
  spec <- sim_mass_cases[[case]]
  ref(paste0("sem_simdata_mass_", case), do.call(lavaan::simulateData, spec))
}
##########################################################################################
# SEM SYNTAX NUMBER SIGNS AND MORE SINGLE-GROUP EDGE CASES
##########################################################################################
# lavaan 0.7-4 reads the sign of a number after an operator ("x1 ~~ +0.5*x1") and the exponent sign of a number
# ("2.5E+0") as part of the number, and refuses a term of several elements without "*" ("invalid formula right hand
# side"). The user rows of lavaanify(), or its error. Fits on Holzinger-Swineford x1-x6 (sem_constraints_data): an
# unidentified model with df > 0 (two orthogonal factors of two indicators), the same with "a == b", and a FIML fit
# whose third variable is the sum of the other two (lavaan warns and does not converge). Data of simulateData(mass =
# TRUE) with one variable (no eigenvector signs), and of an ov.var longer than the observed variables with two groups
# and with standardized = TRUE.
signs_text <- function(condition) {
  text <- sub("^lavaan->[^:]+\\(\\):\\s*", "", conditionMessage(condition))
  return(trimws(gsub("\\s+", " ", text)))
}
signs_cases <- list(
  scientific = "F =~ x1 + 1e-1*x2 + 2.5E+0*x3",
  plus_after_operator = "F =~ x1 + x2 + x3\nx1 ~~ +0.5*x1",
  plus_first = "F =~ +0.5*x1 + x2",
  plus_plus = "F =~ x1 + +0.5*x2 + x3",
  exponent_start = "F =~ x1 + start(1E+0)*x2 + x3",
  exponent_constraint = "F =~ x1 + a*x2 + b*x3\na == 1e+0*b",
  next_operator = "F =~ x1 + x2\n=~ x3",
  two_operators = "F =~ x1 ~ x2",
  minus_end = "F =~ x1 + x2 -\n x3"
)
signs_rows <- list()
signs_conditions <- list()
for (case in names(signs_cases)) {
  result <- tryCatch(lavaan::lavaanify(signs_cases[[case]]), error = function(e) e)
  if (inherits(result, "error")) {
    signs_conditions[[length(signs_conditions) + 1]] <- data.frame(
      case = case, kind = "error", text = signs_text(result)
    )
    next
  }
  user <- result[result$user == 1L, ]
  signs_rows[[length(signs_rows) + 1]] <- data.frame(
    case = case, lhs = user$lhs, op = user$op, rhs = user$rhs, free = as.integer(user$free > 0),
    ustart = user$ustart, label = user$label
  )
}
ref("sem_syntax_signs_rows", do.call(rbind, signs_rows))
signs_data <- utils::read.csv(file.path(out_dir, "sem_constraints_data.csv"))
signs_sum <- signs_data
signs_sum$x1[c(1, 5, 9)] <- NA
signs_sum$x2[c(2, 7)] <- NA
signs_sum$x3 <- signs_sum$x1 + signs_sum$x2
signs_fits <- list(
  unidentified_df = list(model = "f1 =~ x1 + x2; f2 =~ x3 + x4; f1 ~~ 0*f2", data = signs_data),
  equal_singular = list(model = "f1 =~ x1 + a*x2; f2 =~ x3 + b*x4; f1 ~~ 0*f2; a == b", data = signs_data),
  fiml_sum = list(model = "f1 =~ x1 + x2 + x3", data = signs_sum, missing = "ml")
)
signs_measures <- list()
for (case in names(signs_fits)) {
  spec <- signs_fits[[case]]
  fit <- withCallingHandlers(
    lavaan::cfa(spec$model, data = spec$data, missing = if (is.null(spec$missing)) "listwise" else spec$missing),
    warning = function(w) {
      signs_conditions[[length(signs_conditions) + 1]] <<- data.frame(
        case = case, kind = "warning", text = signs_text(w)
      )
      invokeRestart("muffleWarning")
    }
  )
  signs_conditions[[length(signs_conditions) + 1]] <- data.frame(
    case = case, kind = "converged", text = as.character(lavaan::lavInspect(fit, "converged"))
  )
  if (lavaan::lavInspect(fit, "converged")) {
    fm <- suppressWarnings(lavaan::fitMeasures(fit))
    signs_measures[[length(signs_measures) + 1]] <- data.frame(
      case = case, measure = names(fm), value = as.numeric(fm)
    )
  }
}
ref("sem_syntax_signs_fit", do.call(rbind, signs_measures))
ref("sem_syntax_signs_conditions", do.call(rbind, signs_conditions))
signs_sims <- list(
  mass_one = list(model = "x1 ~~ 2*x1", sample.nobs = 10, seed = 41, mass = TRUE),
  mass_one_empirical = list(model = "x1 ~~ 2*x1", sample.nobs = 10, seed = 42, mass = TRUE, empirical = TRUE),
  mass_one_mean = list(model = "x1 ~~ 2*x1; x1 ~ 1.5*1", sample.nobs = 10, seed = 46, mass = TRUE),
  ov_var_longer_groups = list(
    model = "F =~ 1*x1 + c(0.8, 0.5)*x2 + 0.6*x3", sample.nobs = c(6, 5), seed = 45, ov.var = c(4, 9, 1, 16)
  ),
  ov_var_longer_standardized = list(
    model = "F =~ 1*x1 + 0.8*x2 + 0.6*x3", sample.nobs = 7, seed = 47, ov.var = c(4, 9, 1, 16),
    standardized = TRUE
  )
)
for (case in names(signs_sims)) {
  ref(paste0("sem_simdata_more_", case), suppressWarnings(do.call(lavaan::simulateData, signs_sims[[case]])))
}
##########################################################################################
# CFA ORDINAL HIGHER-ORDER FACTORS (a factor measured by factors, with ordered indicators)
##########################################################################################
# rwf's report_cfa on lavaan's cfa(ordered = TRUE) with a second-order factor H measured by the factors F1, F2
# and F3 (lavaan puts the loadings of H in BETA): delta and theta, std.lv, a second-order factor that predicts
# a factor, and one with a residual covariance; the warnings of each fit. Data: the Holzinger-Swineford items
# x1 to x9 cut into 4 quantile categories.
ho_hs <- lavaan::HolzingerSwineford1939[, paste0("x", 1:9)]
ho_data <- data.frame(lapply(ho_hs, function(x) {
  return(as.integer(cut(x, stats::quantile(x, 0:4 / 4), include.lowest = TRUE)))
}))
ref("cfa_higher_data", ho_data)
ho_first <- "F1 =~ x1 + x2 + x3; F2 =~ x4 + x5 + x6; F3 =~ x7 + x8 + x9"
ho_model <- paste0(ho_first, "; H =~ F1 + F2 + F3")
ho_cases <- list(
  delta = list(model = ho_model, args = list()),
  theta = list(model = ho_model, args = list(parameterization = "theta")),
  stdlv = list(model = ho_model, args = list(std.lv = TRUE)),
  stdlv_theta = list(model = ho_model, args = list(std.lv = TRUE, parameterization = "theta")),
  regression = list(model = paste0(ho_first, "; H =~ F1 + F2; F3 ~ H"), args = list()),
  residual = list(model = paste0(ho_model, "; x1 ~~ x4"), args = list())
)
ho_shapes <- NULL
ho_conditions <- NULL
for (case in names(ho_cases)) {
  spec <- ho_cases[[case]]
  fit <- withCallingHandlers(
    do.call(lavaan::cfa, c(list(spec$model, data = ho_data, ordered = TRUE), spec$args)),
    warning = function(w) {
      ho_conditions <<- rbind(ho_conditions, data.frame(case = case, text = trimws(gsub("\\s+", " ", conditionMessage(w)))))
      invokeRestart("muffleWarning")
    }
  )
  rep <- report_cfa(fit)
  ref(paste0("cfa_higher_", case, "_parameters"), rep$parameters)
  ref(paste0("cfa_higher_", case, "_mi"), rep$modification_indices)
  ref(paste0("cfa_higher_", case, "_predict"), rep$predict)
  ref(paste0("cfa_higher_", case, "_fit"), data.frame(name = rownames(rep$fit_indices), value = rep$fit_indices$fit))
  ref(paste0("cfa_higher_", case, "_rsquare"), data.frame(name = rownames(rep$r_squared), value = rep$r_squared$r_squared))
  for (what in c("unstandardized_estimates", "standardized_estimates")) {
    for (matrix_name in c("lambda", "beta", "psi")) {
      ref(
        paste0("cfa_higher_", case, "_", what, "_", matrix_name),
        data.frame(row = rownames(rep[[what]][[matrix_name]]), unclass(rep[[what]][[matrix_name]]), check.names = FALSE)
      )
    }
  }
  ho_shapes <- rbind(ho_shapes, data.frame(
    case = case, parameters = nrow(rep$parameters), mi = nrow(rep$modification_indices),
    fit = nrow(rep$fit_indices), predict_cols = ncol(rep$predict),
    est_names = paste(names(rep$unstandardized_estimates), collapse = " ")
  ))
}
ref("cfa_higher_shapes", ho_shapes)
ref("cfa_higher_conditions", if (is.null(ho_conditions)) data.frame(case = character(0), text = character(0)) else ho_conditions)
##########################################################################################
# CFA ORDINAL EQUALITY ROWS (report_cfa lists the model's == constraints)
##########################################################################################
# rwf's report_cfa calls parameterEstimates(remove.eq = FALSE): lavaan lists each == constraint of the syntax
# after the parameters and before the definitions, with est lhs - rhs, se 0 and the standardized lhs - rhs.
# Equal labels give no row. Data: the cfa_higher_data of section "CFA ORDINAL HIGHER-ORDER FACTORS".
eq_data <- utils::read.csv(file.path(out_dir, "cfa_higher_data.csv"))
eq_cases <- list(
  equal = "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6; a == b",
  labels = "F =~ x1 + a*x2 + a*x3 + x4 + x5 + x6",
  sum = "F =~ x1 + a*x2 + b*x3 + c*x4 + x5 + x6; a == b + c; d := a * b",
  constant = "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6; a == 2*b - 0.1",
  difference = "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6; a - b == 0"
)
for (case in names(eq_cases)) {
  fit <- lavaan::cfa(eq_cases[[case]], data = eq_data, ordered = TRUE)
  ref(paste0("cfa_equality_", case, "_parameters"), report_cfa(fit)$parameters)
}
##########################################################################################
# CFA ORDINAL START CHECK (lav_start_check_cov: zero variances, NaN correlations)
##########################################################################################
# lavaan's checks of the starting values of covariances before an ordinal fit: next to a variance fixed at 0 a
# free covariance starts at 0 (a warning) and a fixed one stops; variances of opposite signs give R's "NaNs
# produced" and lavaan's warning, and start at 1. The conditions of each fit (lavaan's texts without their
# "lavaan->function(): " head) and the estimates of the two proper fits. Data: the cfa_higher_data of section
# "CFA ORDINAL HIGHER-ORDER FACTORS".
sc_data <- utils::read.csv(file.path(out_dir, "cfa_higher_data.csv"))
sc_six <- "F1 =~ x1 + x2 + x3; F2 =~ x4 + x5 + x6"
sc_cases <- list(
  zero_free = list(model = paste0(sc_six, "; x1 ~~ 0*x1; x1 ~~ start(0.2)*x2"), parameterization = "theta"),
  zero_fixed = list(model = paste0(sc_six, "; x1 ~~ 0*x1; x1 ~~ 0.2*x2"), parameterization = "theta"),
  zero_lv_free = list(model = paste0(sc_six, "; F1 ~~ 0*F1; F1 ~~ start(0.1)*F2")),
  nan_lv = list(model = paste0(sc_six, "; F1 ~~ start(-0.2)*F1; F1 ~~ start(0.1)*F2")),
  nan_ov = list(model = paste0(sc_six, "; x1 ~~ start(-0.5)*x1; x1 ~~ start(0.1)*x2"), parameterization = "theta")
)
sc_conditions <- NULL
sc_text <- function(condition) {
  return(trimws(sub("^lavaan->[^:]*\\(\\): ", "", gsub("\\s+", " ", conditionMessage(condition)))))
}
for (case in names(sc_cases)) {
  fit <- tryCatch(
    withCallingHandlers(
      do.call(lavaan::cfa, c(list(data = sc_data, ordered = TRUE), sc_cases[[case]])),
      warning = function(w) {
        sc_conditions <<- rbind(sc_conditions, data.frame(case = case, type = "warning", text = sc_text(w)))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) {
      sc_conditions <<- rbind(sc_conditions, data.frame(case = case, type = "error", text = sc_text(e)))
      return(NULL)
    }
  )
  if (case %in% c("zero_lv_free", "nan_lv")) {
    ref(paste0("cfa_start_check_", case, "_parameters"), lavaan::parameterEstimates(fit))
  }
}
ref("cfa_start_check_conditions", sc_conditions)
##########################################################################################
# CFA ORDINAL DEFINITIONS IN R (R's names with dots and R's functions in :=)
##########################################################################################
# lavaan evaluates a defined parameter (:=) in R: labels with dots (a.1), R's functions (pnorm, log10, log with
# a base, sin, tanh, qnorm, plogis, log1p, ...) and ** as ^. A name that is no label, such as pi, stops. Its
# delta method takes the derivatives by a complex step when R computes every function for complex numbers and
# one definition gives a complex number: abs() gives a real modulus there, so its derivative counts as 0 (abs
# next to another definition, and in "dots"); abs() alone falls back to finite differences. rwf's report_cfa
# parameters of each model. Data: the cfa_higher_data of section "CFA ORDINAL HIGHER-ORDER FACTORS".
dr_data <- utils::read.csv(file.path(out_dir, "cfa_higher_data.csv"))
dr_base <- "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6"
dr_cases <- list(
  dots = "F =~ x1 + a.1*x2 + b.2*x3 + x4 + x5 + x6; d.1 := a.1 * b.2; e := d.1 + 1; f := a.1 ^ 2 + exp(b.2) - sqrt(abs(a.1))",
  functions = paste0(
    dr_base, "; f1 := pnorm(a); f2 := log10(b) + log2(a); f3 := sin(a) * cos(b) + tanh(a); f4 := log(a, 2);",
    " f5 := exp(-a^2); f6 := log(a, base = 10) + pnorm(b, sd = 2)"
  ),
  more = paste0(dr_base, "; g1 := atan(a) + asin(b / 2) + acos(b / 2); g2 := qnorm(b / 2) + plogis(a) + dnorm(a); g3 := log1p(a) + expm1(b) + a**2"),
  abs_alone = paste0(dr_base, "; f := abs(a)"),
  abs_next = paste0(dr_base, "; f := abs(a); g := 2 * b")
)
for (case in names(dr_cases)) {
  fit <- lavaan::cfa(dr_cases[[case]], data = dr_data, ordered = TRUE)
  ref(paste0("cfa_definitions_r_", case, "_parameters"), report_cfa(fit)$parameters)
}
dr_error <- tryCatch(lavaan::cfa(paste0(dr_base, "; p := pi * a"), data = dr_data, ordered = TRUE), error = function(e) {
  return(trimws(sub("^lavaan->[^:]*\\(\\): ", "", gsub("\\s+", " ", conditionMessage(e)))))
})
ref("cfa_definitions_r_error", data.frame(text = dr_error))
##########################################################################################
# CFA ORDINAL HIGHER-ORDER AND SMALL ITEMS, MORE CASES
##########################################################################################
# More cases of the four sections above. A factor measured by factors and by items, whose first indicator is
# a factor (H =~ F1 + F2 + x7 + x8 + x9). == rows between := rows: lavaan keeps the order of the syntax. A
# definition that comes out NaN is Inf (lavaan's def.function; R also warns "NaNs produced"). lav_start_check_cov
# changes its starting values in place: after a NaN correlation the next covariance of the same variable sees
# variances of 1, and a FIXED variance or covariance takes the new starting value (1, 0) as its value (a lavaan
# bug). The conditions of each fit (lavaan's texts without their "lavaan->function(): " head), rwf's
# report_cfa parameters and fit measures, or parameterEstimates where report_cfa stops. Data: the
# cfa_higher_data of section "CFA ORDINAL HIGHER-ORDER FACTORS".
mo_data <- utils::read.csv(file.path(out_dir, "cfa_higher_data.csv"))
mo_six <- "F1 =~ x1 + x2 + x3; F2 =~ x4 + x5 + x6"
mo_base <- "F =~ x1 + a*x2 + b*x3 + x4 + x5 + x6"
mo_cases <- list(
  mixed = paste0(mo_six, "; H =~ F1 + F2 + x7 + x8 + x9"),
  order = paste0(mo_base, "; d := a*b; a == b; e := a + b"),
  nan_definition = paste0(mo_base, "; f := sqrt(a - 2); g := f + b; h := 2 * b"),
  nan_twice = paste0(mo_six, "; F3 =~ x7 + x8 + x9; F1 ~~ start(-0.2)*F1; F1 ~~ start(0.1)*F2; F1 ~~ start(0.1)*F3"),
  nan_fixed_variance = paste0(mo_six, "; F1 ~~ -0.2*F1; F1 ~~ start(0.1)*F2"),
  nan_fixed_covariance = paste0(mo_six, "; F1 ~~ start(-0.2)*F1; F1 ~~ 0.1*F2")
)
mo_conditions <- NULL
mo_text <- function(condition) {
  return(trimws(sub("^lavaan->[^:]*\\(\\): ", "", gsub("\\s+", " ", conditionMessage(condition)))))
}
for (case in names(mo_cases)) {
  fit <- withCallingHandlers(
    lavaan::cfa(mo_cases[[case]], data = mo_data, ordered = TRUE),
    warning = function(w) {
      mo_conditions <<- rbind(mo_conditions, data.frame(case = case, text = mo_text(w)))
      invokeRestart("muffleWarning")
    }
  )
  if (case %in% c("mixed", "order", "nan_definition")) {
    rep <- suppressWarnings(report_cfa(fit))
    ref(paste0("cfa_more_", case, "_parameters"), rep$parameters)
    ref(paste0("cfa_more_", case, "_fit"), data.frame(name = rownames(rep$fit_indices), value = rep$fit_indices$fit))
  } else {
    ref(paste0("cfa_more_", case, "_parameters"), lavaan::parameterEstimates(fit))
  }
}
ref("cfa_more_conditions", mo_conditions)
##########################################################################################
# SEM MULTI-GROUP CONSTRAINTS, DEFINITIONS AND STANDARDIZED SOLUTION
##########################################################################################
# Constraints (==, <, >) and defined parameters (:=) with groups, on labels lavaan's c(...) modifiers give each group:
# parameterEstimates() with remove.eq = FALSE and remove.ineq = FALSE (the user's rows come after every group's rows,
# block and group 0, then lavaan's hidden rows of group.equal), its row numbers, fitMeasures() and
# standardizedSolution() (per group, a defined parameter from the standardized values of its labels, delta-method
# standard errors), with any warnings. Also a non-linear equality, a bound on a label of c(...) (a row, not a simple
# bound), .pN. labels, a bound on a label written alone (a simple bound; lavaan warns about the single label), fits
# without groups with definitions; rwf::report_cfa of a fit with == and := rows; the group labels of numbers (R's
# as.character) and the r_squared names of report_cfa
mgc_data <- utils::read.csv(file.path(out_dir, "sem_group_data.csv"), stringsAsFactors = FALSE)
mgc_two <- "textual =~ x4 + x5 + x6"
mgc_cases <- list(
  equal = list(model = paste("visual =~ x1 + c(a1, a2)*x2 + x3;", mgc_two, "; a1 == a2"), group = "school"),
  scaled_defined = list(
    model = paste("visual =~ x1 + c(a1, a2)*x2 + x3;", mgc_two, "; a1 == 2*a2; d := a1 - a2"), group = "school"
  ),
  defined_partial = list(
    model = paste("visual =~ x1 + c(a1, a2)*x2 + c(b1, b2)*x3;", mgc_two, "; d := a1 - a2; r := b1 / b2"),
    group = "school", group.equal = c("loadings", "intercepts"), group.partial = "x1 ~ 1"
  ),
  inequality = list(model = paste("visual =~ x1 + c(a1, a2)*x2 + x3;", mgc_two, "; a2 > a1 + 0.1"), group = "school"),
  three = list(
    model = paste("visual =~ x1 + c(a1, a2, a3)*x2 + x3;", mgc_two, "; d := (a1 + a2 + a3) / 3; a2 == a3"),
    group = "age3"
  ),
  shared_label = list(model = paste("visual =~ x1 + c(a, a)*x2 + x3;", mgc_two, "; d := 2*a"), group = "school"),
  single_group = list(model = paste("visual =~ x1 + a*x2 + b*x3;", mgc_two, "; d := a - b; e := a*b")),
  nonlinear = list(model = paste("visual =~ x1 + c(a1, a2)*x2 + x3;", mgc_two, "; a1 == a2^2"), group = "school"),
  simple_bound = list(model = paste("visual =~ x1 + c(a1, a2)*x2 + x3;", mgc_two, "; a2 < 0.5"), group = "school"),
  plabels = list(model = paste("visual =~ x1 + x2 + x3;", mgc_two, "; .p2. == .p25."), group = "school"),
  plain_bound = list(model = paste("visual =~ x1 + a*x2 + x3;", mgc_two, "; a < 0.5"), group = "school"),
  single_shared = list(model = paste("visual =~ x1 + a*x2 + a*x3;", mgc_two, "; d := 2*a"))
)
mgc_warnings <- list()
mgc_run <- function(case, what, expr) {
  value <- withCallingHandlers(expr, warning = function(w) {
    mgc_warnings[[length(mgc_warnings) + 1]] <<- data.frame(
      case = case, stage = what, text = trimws(gsub("\\s+", " ", conditionMessage(w)))
    )
    invokeRestart("muffleWarning")
  })
  return(value)
}
mgc_fits <- lapply(names(mgc_cases), function(case) {
  return(mgc_run(case, "fit", do.call(lavaan::cfa, c(list(data = mgc_data), mgc_cases[[case]]))))
})
names(mgc_fits) <- names(mgc_cases)
ref("sem_group_constraints_parameters", do.call(rbind, lapply(names(mgc_fits), function(case) {
  pe <- mgc_run(case, "parameterEstimates", lavaan::parameterEstimates(
    mgc_fits[[case]],
    standardized = TRUE, remove.eq = FALSE, remove.ineq = FALSE, rsquare = TRUE
  ))
  if (is.null(pe$group)) {
    pe$block <- 1L
    pe$group <- 1L
  }
  if (is.null(pe$label)) {
    pe$label <- ""
  }
  columns <- c("lhs", "op", "rhs", "block", "group", "label", "est", "se", "z", "pvalue", "ci.lower", "ci.upper")
  return(data.frame(case = case, row = as.integer(rownames(pe)), pe[, c(columns, "std.lv", "std.all")]))
})))
ref("sem_group_constraints_fit", do.call(rbind, lapply(names(mgc_fits), function(case) {
  fm <- lavaan::fitMeasures(mgc_fits[[case]])
  return(data.frame(case = case, measure = names(fm), value = as.numeric(fm)))
})))
ref("sem_group_constraints_standardized", do.call(rbind, lapply(names(mgc_fits), function(case) {
  ss <- mgc_run(case, "standardizedSolution", lavaan::standardizedSolution(mgc_fits[[case]]))
  if (is.null(ss$group)) {
    ss$group <- 1L
  }
  if (is.null(ss$label)) {
    ss$label <- ""
  }
  columns <- c("lhs", "op", "rhs", "group", "label", "est.std", "se", "z", "pvalue", "ci.lower", "ci.upper")
  return(data.frame(case = case, row = as.integer(rownames(ss)), ss[, columns]))
})))
mgc_report <- NULL
utils::capture.output(mgc_report <- suppressWarnings(suppressMessages(rwf::report_cfa(mgc_fits$scaled_defined))))
ref("sem_group_constraints_report_parameters", mgc_report$parameters)
ref("sem_group_constraints_report_fit_indices", data.frame(
  measure = rownames(mgc_report$fit_indices), value = as.numeric(mgc_report$fit_indices$fit)
))
ref("sem_group_constraints_report_modification_indices", mgc_report$modification_indices)
# group values that are numbers (R's as.character: 1e+05, 1e-04) and labels that make.names makes equal
mgc_labels <- mgc_data
mgc_labels$number <- ifelse(mgc_labels$school == "Pasteur", 1e5, 1e-4)
mgc_labels$text <- ifelse(mgc_labels$school == "Pasteur", "a b", "a.b")
mgc_number_fit <- lavaan::cfa(paste("visual =~ x1 + x2 + x3;", mgc_two), data = mgc_labels, group = "number")
mgc_text_fit <- lavaan::cfa(paste("visual =~ x1 + x2 + x3;", mgc_two), data = mgc_labels, group = "text")
mgc_text_report <- NULL
utils::capture.output(mgc_text_report <- suppressWarnings(suppressMessages(rwf::report_cfa(mgc_text_fit))))
ref("sem_group_constraints_labels", data.frame(
  case = c("number", "number", "text", "text"),
  value = c(lavaan::lavInspect(mgc_number_fit, "group.label"), names(mgc_text_report$r_squared))
))
ref("sem_group_constraints_warnings", if (length(mgc_warnings)) {
  do.call(rbind, mgc_warnings)
} else {
  data.frame(case = character(0), stage = character(0), text = character(0))
})
##########################################################################################
# SEM MULTI-GROUP INEQUALITIES IN REPORT_CFA AND MORE STANDARDIZED DEFINITIONS
##########################################################################################
# rwf::report_cfa lists the user's inequality rows (its parameterEstimates() has remove.ineq = FALSE), with groups and
# without; parameterEstimates(), standardizedSolution() and fitMeasures() of more constrained fits: a latent
# regression, an intercept, a bound on a variance, observed paths with fixed.x and a definition of definitions, std.lv
# with three groups, group.equal over labels of c(...), and a mediation and an order of ==, < and := without groups;
# statements that go on to the next line and comments with "<" or ";" next to the constraints of groups
mgi_data <- utils::read.csv(file.path(out_dir, "sem_group_data.csv"), stringsAsFactors = FALSE)
mgi_two <- "textual =~ x4 + x5 + x6"
mgi_cases <- list(
  regression = list(
    fun = "sem", group = "school",
    model = paste("visual =~ x1 + x2 + x3;", mgi_two, "; textual ~ c(b1, b2)*visual; b1 == b2; d := b1 * 2")
  ),
  intercepts = list(fun = "cfa", group = "school", model = "visual =~ x1 + x2 + x3; x1 ~ c(i1, i2)*1; i1 == i2 + 0.2"),
  varbound = list(fun = "cfa", group = "school", model = "visual =~ x1 + x2 + x3; x3 ~~ c(v1, v2)*x3; v1 < 0.5"),
  mediation = list(
    fun = "sem", group = "school",
    model = "x4 ~ c(a1, a2)*x1; x7 ~ c(b1, b2)*x4 + x1; ind1 := a1*b1; ind2 := a2*b2; diff := ind1 - ind2"
  ),
  stdlv3 = list(
    fun = "cfa", group = "age3", std.lv = TRUE,
    model = "visual =~ c(l1, l2, l3)*x1 + x2 + x3; l1 == l2; d := l3 - l1"
  ),
  equal_user = list(
    fun = "cfa", group = "school", group.equal = "loadings",
    model = paste("visual =~ x1 + c(a1, a2)*x2 + x3;", mgi_two, "; d := a1 - a2")
  ),
  mediation_single = list(fun = "sem", model = "x4 ~ a*x1; x7 ~ b*x4 + c*x1; ab := a*b; total := c + a*b"),
  order_single = list(
    fun = "cfa", model = paste("visual =~ x1 + a*x2 + b*x3;", mgi_two, "; a == b; d := a + 1; a > 0.1; e := a*3")
  ),
  # statements that go on to the next line, and comments with "<" or ";", next to the constraints of groups
  continued = list(
    fun = "cfa", group = "school",
    model = "visual =~ x1 + c(a1, a2)*x2 + x3 # loadings < 1\ntextual =~ x4 +\n  x5 + x6\na1 == a2"
  ),
  continued_definition = list(
    fun = "cfa", group = "school",
    model = paste0(
      "visual =~ x1 + c(a1, a2)*x2 + x3 ! a comment; with a semicolon\n",
      "textual =~ x4 + c(b1, b2)*x5 +\n  x6\nd := a1 -\n  a2; b1 == b2"
    )
  )
)
mgi_fits <- lapply(mgi_cases, function(case) {
  fun <- getExportedValue("lavaan", case$fun)
  return(do.call(fun, c(list(data = mgi_data), case[setdiff(names(case), "fun")])))
})
ref("sem_group_constraints_more_parameters", do.call(rbind, lapply(names(mgi_fits), function(case) {
  pe <- suppressWarnings(lavaan::parameterEstimates(
    mgi_fits[[case]],
    standardized = TRUE, remove.eq = FALSE, remove.ineq = FALSE, rsquare = TRUE
  ))
  if (is.null(pe$group)) {
    pe$block <- 1L
    pe$group <- 1L
  }
  if (is.null(pe$label)) {
    pe$label <- ""
  }
  columns <- c("lhs", "op", "rhs", "block", "group", "label", "est", "se", "z", "pvalue", "std.lv", "std.all")
  return(data.frame(case = case, row = as.integer(rownames(pe)), pe[, columns]))
})))
ref("sem_group_constraints_more_standardized", do.call(rbind, lapply(names(mgi_fits), function(case) {
  ss <- suppressWarnings(lavaan::standardizedSolution(mgi_fits[[case]]))
  if (is.null(ss$group)) {
    ss$group <- 1L
  }
  if (is.null(ss$label)) {
    ss$label <- ""
  }
  columns <- c("lhs", "op", "rhs", "group", "label", "est.std", "se", "z", "pvalue", "ci.lower", "ci.upper")
  return(data.frame(case = case, row = as.integer(rownames(ss)), ss[, columns]))
})))
ref("sem_group_constraints_more_fit", do.call(rbind, lapply(names(mgi_fits), function(case) {
  fm <- lavaan::fitMeasures(mgi_fits[[case]], c("npar", "df", "chisq", "cfi", "tli", "rmsea", "srmr", "aic", "bic"))
  return(data.frame(case = case, measure = names(fm), value = as.numeric(fm)))
})))
mgi_inequality <- list(
  group = lavaan::cfa(paste("visual =~ x1 + c(a1, a2)*x2 + x3;", mgi_two, "; a1 > 1.2; d := a1 / a2"),
    data = mgi_data, group = "school"
  ),
  single = lavaan::cfa(paste("visual =~ x1 + a*x2 + b*x3;", mgi_two, "; b < a - 0.3; d := a - b"), data = mgi_data)
)
ref("sem_group_constraints_inequality_report", do.call(rbind, lapply(names(mgi_inequality), function(case) {
  report <- NULL
  utils::capture.output(report <- suppressWarnings(suppressMessages(rwf::report_cfa(mgi_inequality[[case]]))))
  parameters <- report$parameters
  if (is.null(parameters$group)) {
    parameters <- cbind(parameters[, 1:3], block = 1L, group = 1L, parameters[, -(1:3)])
  }
  return(data.frame(case = case, row = as.integer(rownames(parameters)), parameters))
})))
# make.names(unique = TRUE), which names report_cfa's r_squared columns: valid names keep theirs, reserved words and
# missing values end with "." (NA comes last in R's order(), so it gets the last suffix)
mgi_names <- list(
  c("a", "a", "a.1"), c("x.1", "x", "x"), c("a b", "a.b", "a b", "a.b.1"), c("", "", "X"), c("if", "TRUE", "if."),
  c("1", "X1", "1"), c("a.b.1", "a b", "a.b"), c("x", "x.1", "x", "x.1", "x"), c("if", "if.", "NA", NA, "NA."),
  c("else", "in", "NULL", "Inf", "NaN", "NA_real_", "...", "..1", "_a", ".1a")
)
ref("sem_group_constraints_make_names", do.call(rbind, lapply(seq_along(mgi_names), function(k) {
  names <- mgi_names[[k]]
  return(data.frame(
    case = k, missing = is.na(names), name = ifelse(is.na(names), "", names), made = make.names(names, unique = TRUE)
  ))
})))
##########################################################################################
# EFA OPTIONS 2026-12-24 (psych::fa and principal: nfactors not whole or text, hyper, SMC, smooth, np.obs, n.iter, missing, use, cor; TargetQ maxit; fa.stats infinite objective)
##########################################################################################
# self-contained; needs psych attached. Data: the test data (lavaan_data.csv, E1-E5 and N1-N5;
# lavaan_fiml_data.csv for principal's missing) and, for fa.stats' branch of an infinite
# objective, efa_options_wide_data.csv (written here: 20 cases of 60 variables, two factors, so
# the determinant of the smoothed correlations underflows to 0). efa_options_cases.csv: one row
# per call (error, warnings, messages, factors as psych keeps it, the factor labels, the fit
# statistics and the hyperplane counts); efa_options_long.csv: case, block (loadings, phi, and
# principal's scores of the first 10 cases), row, V1..V4. psych::TargetQ calls GPFoblq with
# maxit = 1000; the Target of the TargetQ cases (efa_options_target.csv: 0, 1 and NA drawn after
# set.seed(92)) needs 1878 iterations, so psych warns that it did not converge.
suppressPackageStartupMessages(library(psych))
eo_data <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))[, c(paste0("E", 1:5), paste0("N", 1:5))]
set.seed(11)
eo_f1 <- stats::rnorm(20)
eo_f2 <- stats::rnorm(20)
eo_wide <- sapply(1:60, function(j) {
  if (j <= 30) 0.8 * eo_f1 + 0.6 * stats::rnorm(20) else 0.8 * eo_f2 + 0.6 * stats::rnorm(20)
})
colnames(eo_wide) <- paste0("V", 1:60)
ref("efa_options_wide_data", data.frame(eo_wide))
eo_wide <- utils::read.csv(file.path(out_dir, "efa_options_wide_data.csv"))
set.seed(92)
eo_target <- matrix(sample(c(0, 1, NA, NA), 30, replace = TRUE), 10, 3)
ref("efa_options_target", data.frame(eo_target))
eo_block <- function(case, name, m) {
  if (is.null(m) || length(m) == 0) {
    return(NULL)
  }
  m <- unclass(as.matrix(m))
  dimnames(m) <- NULL
  out <- matrix(NA_real_, nrow(m), 4)
  out[, seq_len(ncol(m))] <- m
  colnames(out) <- paste0("V", 1:4)
  return(data.frame(case = case, block = name, row = seq_len(nrow(m)), out, stringsAsFactors = FALSE))
}
eo_number <- function(x) {
  if (is.null(x) || length(x) == 0) {
    return(NA_real_)
  }
  return(as.numeric(x[1]))
}
eo_cases <- list()
eo_long <- list()
eo_run <- function(case, fun, args, seed = 1) {
  set.seed(seed)
  warned <- character(0)
  said <- character(0)
  model <- withCallingHandlers(
    tryCatch(do.call(fun, args), error = function(e) e),
    warning = function(w) {
      warned <<- c(warned, conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      said <<- c(said, conditionMessage(m))
      invokeRestart("muffleMessage")
    }
  )
  error <- if (inherits(model, "error")) conditionMessage(model) else NA
  ok <- is.na(error)
  said <- said[!grepl("^Loading required namespace", said)]
  eo_cases[[case]] <<- data.frame(
    case = case, error = error, n_warnings = length(warned),
    warnings = paste(gsub("\\s+", " ", trimws(warned)), collapse = " | "),
    messages = paste(gsub("\\s+", " ", trimws(said)), collapse = " | "),
    factors = if (ok) as.character(model$factors) else NA,
    columns = if (ok) paste(colnames(model$loadings), collapse = ",") else NA,
    dof = if (ok) eo_number(model$dof) else NA, objective = if (ok) eo_number(model$objective) else NA,
    STATISTIC = if (ok) eo_number(model$STATISTIC) else NA,
    null_model = if (ok) eo_number(model$null.model) else NA,
    null_chisq = if (ok) eo_number(model$null.chisq) else NA, TLI = if (ok) eo_number(model$TLI) else NA,
    CFI = if (ok) eo_number(model$CFI) else NA, RMSEA = if (ok) eo_number(model$RMSEA) else NA,
    BIC = if (ok) eo_number(model$BIC) else NA,
    hyperplane = if (ok && !is.null(model$hyperplane)) paste(model$hyperplane, collapse = ",") else NA,
    stringsAsFactors = FALSE
  )
  if (ok) {
    eo_long[[case]] <<- rbind(eo_block(case, "loadings", model$loadings), eo_block(case, "phi", model$Phi))
    if (identical(fun, psych::principal) && !is.null(model$scores)) {  # the first 10 cases
      eo_long[[case]] <<- rbind(eo_long[[case]], eo_block(case, "scores", model$scores[1:10, , drop = FALSE]))
    }
  }
  return(invisible(NULL))
}
# nfactors: psych's fac takes 1:nfactors columns (2.5 is 2, "2" is 2) and keeps nfactors as given
for (fm in c("minres", "ml", "pa", "uls", "alpha", "wls", "gls", "ols", "old.min")) {
  eo_run(paste0("nfactors_2.5_", fm), psych::fa, list(eo_data, nfactors = 2.5, fm = fm))
}
eo_run("nfactors_2.5_none", psych::fa, list(eo_data, nfactors = 2.5, rotate = "none"))
eo_run("nfactors_2.5_varimax", psych::fa, list(eo_data, nfactors = 2.5, rotate = "varimax"))
eo_run("nfactors_2.9_minres", psych::fa, list(eo_data, nfactors = 2.9))
eo_run("nfactors_3.5_pa", psych::fa, list(eo_data, nfactors = 3.5, fm = "pa", rotate = "varimax"))
eo_run("nfactors_text2_minres", psych::fa, list(eo_data, nfactors = "2"))
eo_run("nfactors_text2_none", psych::fa, list(eo_data, nfactors = "2", rotate = "none"))
eo_run("nfactors_text2_ml", psych::fa, list(eo_data, nfactors = "2", fm = "ml"))
eo_run("nfactors_text3_pa", psych::fa, list(eo_data, nfactors = "3", fm = "pa"))
eo_run("nfactors_text1_minres", psych::fa, list(eo_data, nfactors = "1"))
eo_run("nfactors_1.5_minres", psych::fa, list(eo_data, nfactors = 1.5))
eo_run("nfactors_0.5_minres", psych::fa, list(eo_data, nfactors = 0.5))
eo_run("nfactors_textabc_minres", psych::fa, list(eo_data, nfactors = "abc"))
eo_run("nfactors_TRUE_minres", psych::fa, list(eo_data, nfactors = TRUE))
eo_run("nfactors_0_minres", psych::fa, list(eo_data, nfactors = 0))
eo_run("nfactors_FALSE_minres", psych::fa, list(eo_data, nfactors = FALSE))
eo_run("nfactors_-1_minres", psych::fa, list(eo_data, nfactors = -1))
# hyper: the bound of faRotations' hyperplane count, and of fa's hyperplane element
for (hyper in c(0.05, 0.15, 0.3)) {
  eo_run(paste0("hyper_fa_", hyper), psych::fa, list(eo_data, nfactors = 3, hyper = hyper), seed = 2)
  eo_run(paste0("hyper_fa_one_", hyper), psych::fa, list(eo_data, nfactors = 1, hyper = hyper), seed = 2)
  eo_run(paste0("hyper_principal_", hyper), psych::principal,
         list(eo_data, nfactors = 3, rotate = "oblimin", n.rotations = 10, hyper = hyper), seed = 3)
}
# TargetQ: psych's own function, GPFoblq with maxit = 1000
eo_run("targetq_one_start", psych::fa, list(eo_data, nfactors = 3, rotate = "TargetQ", Target = list(eo_target),
                                            n.rotations = 1))
eo_run("targetq_starts", psych::fa, list(eo_data, nfactors = 3, rotate = "TargetQ", Target = list(eo_target),
                                         n.rotations = 3), seed = 4)
eo_run("targetq_gparotation", psych::fa, list(eo_data, nfactors = 3, rotate = "targetQ", Target = eo_target,
                                              n.rotations = 1))
# fa.stats: an infinite objective (the determinant of the smoothed correlations is 0)
eo_run("wide_fa_2", psych::fa, list(eo_wide, nfactors = 2))
eo_run("wide_fa_1", psych::fa, list(eo_wide, nfactors = 1))
eo_run("wide_fa_2_matrix", psych::fa, list(stats::cor(eo_wide), nfactors = 2, n.obs = 20))
eo_run("wide_principal_2", psych::principal, list(eo_wide, nfactors = 2))
# SMC: FALSE starts pa from 1s; numbers start pa, bound the uniquenesses and start ml and ols
eo_run("smc_false_pa", psych::fa, list(eo_data, nfactors = 2, fm = "pa", SMC = FALSE))
eo_run("smc_false_minres", psych::fa, list(eo_data, nfactors = 2, SMC = FALSE))
eo_run("smc_vector_pa", psych::fa, list(eo_data, nfactors = 2, fm = "pa", SMC = rep(0.5, 10)))
eo_run("smc_vector_ml", psych::fa, list(eo_data, nfactors = 2, fm = "ml", SMC = rep(0.5, 10)))
eo_run("smc_vector_ols", psych::fa, list(eo_data, nfactors = 2, fm = "ols", SMC = rep(0.4, 10)))
eo_run("smc_vector_minres", psych::fa, list(eo_data, nfactors = 2, SMC = rep(0.5, 10)))
eo_run("smc_false_text2_pa", psych::fa, list(eo_data, nfactors = "2", fm = "pa", SMC = FALSE))
# smooth = FALSE: fa.stats works from the correlations as they are
eo_run("smooth_false_minres", psych::fa, list(eo_data, nfactors = 2, smooth = FALSE))
eo_run("wide_fa_2_nosmooth", psych::fa, list(eo_wide, nfactors = 2, smooth = FALSE))
# np.obs of a correlation matrix: n.obs is the largest count, the residuals are weighted by the counts
eo_np_obs <- matrix(400, 10, 10)
eo_np_obs[1:5, 1:5] <- 450
eo_run("np_obs_minres", psych::fa, list(stats::cor(eo_data), nfactors = 2, np.obs = eo_np_obs))
eo_run("np_obs_minchi", psych::fa, list(stats::cor(eo_data), nfactors = 2, fm = "minchi", np.obs = eo_np_obs))
eo_run("np_obs_n_obs", psych::fa, list(stats::cor(eo_data), nfactors = 2, np.obs = eo_np_obs, n.obs = 300))
# n.iter: psych stops for a correlation matrix without n.obs; residuals changes nothing
eo_run("n_iter_matrix", psych::fa, list(stats::cor(eo_data), nfactors = 2, n.iter = 2))
eo_run("residuals_true", psych::fa, list(eo_data, nfactors = 2, residuals = TRUE))
# principal: missing = TRUE scores the cases with missing values after imputing them (the median, or
# the mean); residuals and method change nothing
eo_missing <- utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv"))
eo_run("principal_missing_median", psych::principal, list(eo_missing, nfactors = 2, missing = TRUE))
eo_run("principal_missing_mean", psych::principal, list(eo_missing, nfactors = 2, missing = TRUE,
                                                        impute = "mean"))
eo_run("principal_missing_false", psych::principal, list(eo_missing, nfactors = 2))
eo_run("principal_residuals", psych::principal, list(eo_data, nfactors = 2, residuals = TRUE, method = "Bartlett"))
# use and cor: R's cor() of raw data (the counts of pairs stay pairwise)
eo_run("use_complete", psych::fa, list(eo_missing, nfactors = 2, use = "complete"))
eo_run("cor_spearman", psych::fa, list(eo_missing, nfactors = 2, cor = "spearman"))
eo_run("cor_kendall", psych::fa, list(eo_data, nfactors = 2, cor = "kendall"))
eo_run("cor_kendall_complete", psych::fa, list(eo_missing, nfactors = 2, cor = "kendall", use = "complete.obs"))
ref("efa_options_cases", do.call(rbind, eo_cases))
ref("efa_options_long", do.call(rbind, eo_long))
##########################################################################################
# EFA OPTIONS CHECKS 2026-12-25 (psych::fa and principal: more nfactors texts, a singular model in fa.stats, use = "everything", other SMC, hyper, use and cor cases)
##########################################################################################
# self-contained; needs psych attached. Data: lavaan_data.csv (E1-E5, N1-N5; E1 twice for the
# singular models), lavaan_fiml_data.csv (missing values) and efa_options_wide_data.csv (20
# cases of 60 variables). efa_options_checks_cases.csv: one row per call (error, warnings,
# messages, factors as psych keeps it, the factor labels, the fit statistics and the hyperplane
# counts); efa_options_checks_long.csv: case, block (loadings, phi, and principal's scores of
# the first 10 cases), row, V1..V6. A model whose reciprocal condition number is below eps
# (principal with a variable given twice) makes fa.stats' solve() stop: psych warns and uses the
# identity matrix, so the objective is 0.
suppressPackageStartupMessages(library(psych))
ec_lavaan <- utils::read.csv(file.path(out_dir, "lavaan_data.csv"))
ec_data <- ec_lavaan[, c(paste0("E", 1:5), paste0("N", 1:5))]
ec_missing <- utils::read.csv(file.path(out_dir, "lavaan_fiml_data.csv"))
ec_wide <- utils::read.csv(file.path(out_dir, "efa_options_wide_data.csv"))
ec_two <- data.frame(E1 = ec_lavaan$E1, E1b = ec_lavaan$E1)
ec_three <- data.frame(E1 = ec_lavaan$E1, E2 = ec_lavaan$E2, E1b = ec_lavaan$E1)
ec_dup <- cbind(ec_lavaan[, paste0("E", 1:5)], E1b = ec_lavaan$E1)
ec_block <- function(case, name, m) {
  if (is.null(m) || length(m) == 0) {
    return(NULL)
  }
  m <- unclass(as.matrix(m))
  dimnames(m) <- NULL
  out <- matrix(NA_real_, nrow(m), 6)
  out[, seq_len(ncol(m))] <- m
  colnames(out) <- paste0("V", 1:6)
  return(data.frame(case = case, block = name, row = seq_len(nrow(m)), out, stringsAsFactors = FALSE))
}
ec_number <- function(x) {
  if (is.null(x) || length(x) == 0) {
    return(NA_real_)
  }
  return(as.numeric(x[1]))
}
ec_cases <- list()
ec_long <- list()
ec_run <- function(case, fun, args, seed = 1) {
  set.seed(seed)
  warned <- character(0)
  said <- character(0)
  model <- withCallingHandlers(
    tryCatch(do.call(fun, args), error = function(e) e),
    warning = function(w) {
      warned <<- c(warned, conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      said <<- c(said, conditionMessage(m))
      invokeRestart("muffleMessage")
    }
  )
  error <- if (inherits(model, "error")) conditionMessage(model) else NA
  ok <- is.na(error)
  said <- said[!grepl("^Loading required namespace", said)]
  ec_cases[[case]] <<- data.frame(
    case = case, error = error, n_warnings = length(warned),
    warnings = paste(gsub("\\s+", " ", trimws(warned)), collapse = " | "),
    messages = paste(gsub("\\s+", " ", trimws(said)), collapse = " | "),
    factors = if (ok) as.character(model$factors) else NA,
    columns = if (ok) paste(colnames(model$loadings), collapse = ",") else NA,
    dof = if (ok) ec_number(model$dof) else NA, objective = if (ok) ec_number(model$objective) else NA,
    STATISTIC = if (ok) ec_number(model$STATISTIC) else NA,
    null_model = if (ok) ec_number(model$null.model) else NA,
    null_chisq = if (ok) ec_number(model$null.chisq) else NA, TLI = if (ok) ec_number(model$TLI) else NA,
    CFI = if (ok) ec_number(model$CFI) else NA, RMSEA = if (ok) ec_number(model$RMSEA) else NA,
    BIC = if (ok) ec_number(model$BIC) else NA,
    hyperplane = if (ok && !is.null(model$hyperplane)) paste(model$hyperplane, collapse = ",") else NA,
    stringsAsFactors = FALSE
  )
  if (ok) {
    ec_long[[case]] <<- rbind(ec_block(case, "loadings", model$loadings), ec_block(case, "phi", model$Phi))
    if (identical(fun, psych::principal) && !is.null(model$scores)) {
      ec_long[[case]] <<- rbind(ec_long[[case]], ec_block(case, "scores", model$scores[1:10, , drop = FALSE]))
    }
  }
  return(invisible(NULL))
}
# nfactors: "02" > 1 is false as text, so psych names two columns "MR1" and stops
ec_run("nf_text02", psych::fa, list(ec_data, nfactors = "02"))
ec_run("nf_text02_pa", psych::fa, list(ec_data, nfactors = "02", fm = "pa"))
ec_run("nf_text2.5", psych::fa, list(ec_data, nfactors = "2.5"))
ec_run("nf_3.7_pa", psych::fa, list(ec_data, nfactors = 3.7, fm = "pa"))
ec_run("nf_text2_five", psych::fa, list(ec_data[, 1:5], nfactors = "2", fm = "pa"))
ec_run("nf_2.5_promax", psych::fa, list(ec_data, nfactors = 2.5, rotate = "promax"))
ec_run("nf_2.5_ml_bartlett", psych::fa, list(ec_data, nfactors = 2.5, fm = "ml", scores = "Bartlett"))
# TargetQ with a full Target converges well before psych's 1000 iterations
ec_target <- matrix(0, 10, 2)
ec_target[1:5, 1] <- 1
ec_target[6:10, 2] <- 1
ec_run("tq_full", psych::fa, list(ec_data, nfactors = 2, rotate = "TargetQ", Target = list(ec_target), n.rotations = 1))
ec_run("tq_full_starts", psych::fa, list(ec_data,
  nfactors = 2, rotate = "TargetQ", Target = list(ec_target),
  n.rotations = 4
), seed = 6)
# hyper
ec_run("hyper_0", psych::fa, list(ec_data, nfactors = 3, hyper = 0), seed = 5)
ec_run("hyper_0.5_two", psych::fa, list(ec_data, nfactors = 2, hyper = 0.5, rotate = "geominQ"), seed = 7)
ec_run("hyper_1_one_rot", psych::fa, list(ec_data, nfactors = 2, hyper = 1, n.rotations = 1))
ec_run("hyper_principal_one", psych::principal, list(ec_data, nfactors = 1, hyper = 0.4))
# fa.stats: a computationally singular model (a variable given twice), wide data with other methods
ec_run("singular_two_1", psych::principal, list(ec_two, nfactors = 1))
ec_run("singular_three_2_none", psych::principal, list(ec_three, nfactors = 2, rotate = "none"))
ec_run("singular_dup_5_none", psych::principal, list(ec_dup, nfactors = 5, rotate = "none"))
ec_run("singular_dup_6_none", psych::principal, list(ec_dup, nfactors = 6, rotate = "none"))
ec_run("dup_principal_2", psych::principal, list(ec_dup, nfactors = 2))
ec_run("dup_fa_pa", psych::fa, list(ec_dup, nfactors = 2, fm = "pa"))
ec_run("wide_pa_2", psych::fa, list(ec_wide[1:15, 1:30], nfactors = 2, fm = "pa"))
ec_run("wide_principal_3", psych::principal, list(ec_wide[, 1:40], nfactors = 3, rotate = "oblimin"))
ec_run("wide_fa_3_n10", psych::fa, list(ec_wide[1:10, 1:24], nfactors = 3))
# use and cor
ec_run("use_everything", psych::fa, list(ec_missing, nfactors = 2, use = "everything"))
ec_run("use_all_obs", psych::fa, list(ec_missing, nfactors = 2, use = "all.obs"))
ec_run("use_na_or_complete", psych::fa, list(ec_missing, nfactors = 2, use = "na.or.complete"))
ec_run("use_complete_ml", psych::fa, list(ec_missing, nfactors = 2, use = "complete", fm = "ml"))
ec_run("cor_kendall_pairwise", psych::fa, list(ec_missing, nfactors = 2, cor = "kendall"))
ec_run("cor_spearman_pa", psych::fa, list(ec_missing, nfactors = 3, cor = "spearman", fm = "pa"))
ec_run("use_bad", psych::fa, list(ec_missing, nfactors = 2, use = "xyz"))
# SMC
ec_run("smc_vector_alpha", psych::fa, list(ec_data, nfactors = 2, fm = "alpha", SMC = rep(0.6, 10)))
ec_run("smc_vector_wls", psych::fa, list(ec_data, nfactors = 2, fm = "wls", SMC = seq(0.3, 0.75, by = 0.05)))
ec_run("smc_vector_uls", psych::fa, list(ec_data, nfactors = 2, fm = "uls", SMC = rep(1.2, 10)))
ec_run("smc_false_ml", psych::fa, list(ec_data, nfactors = 2, fm = "ml", SMC = FALSE))
# np.obs: ignored for raw data; with fm = "ml" for a matrix
ec_np_obs <- matrix(400, 10, 10)
ec_run("np_obs_raw", psych::fa, list(ec_data, nfactors = 2, np.obs = ec_np_obs))
ec_run("np_obs_ml", psych::fa, list(stats::cor(ec_data), nfactors = 2, fm = "ml", np.obs = ec_np_obs))
ec_run("np_obs_scalar", psych::fa, list(stats::cor(ec_data), nfactors = 2, np.obs = 400))
# principal: impute other than "mean" is the median; an oblique rotation
ec_run("principal_missing_none", psych::principal, list(ec_missing, nfactors = 2, missing = TRUE, impute = "none"))
ec_run("principal_missing_oblimin", psych::principal, list(ec_missing,
  nfactors = 2, missing = TRUE,
  rotate = "oblimin"
))
ref("efa_options_checks_cases", do.call(rbind, ec_cases))
ref("efa_options_checks_long", do.call(rbind, ec_long))
# GPArotation's warnings when GPFoblq or GPForth stops at maxit: the last s, and for GPFoblq the
# DIAGNOSTIC text when a factor correlation is above .85 (a start Tmat whose columns correlate .99)
ec_unrotated <- unclass(psych::fa(ec_data, nfactors = 2, rotate = "none")$loadings)
ec_tmat <- matrix(c(1, 0, 0.99, sqrt(1 - 0.99^2)), 2, 2)
ec_gpa_warning <- function(case, expr) {
  text <- tryCatch(
    {
      expr
      NA_character_
    },
    warning = function(w) conditionMessage(w)
  )
  return(data.frame(case = case, warning = text, stringsAsFactors = FALSE))
}
ref("efa_options_checks_gpa_warnings", rbind(
  ec_gpa_warning("foblq_tmat_1", GPArotation::GPFoblq(ec_unrotated, Tmat = ec_tmat, method = "quartimin", maxit = 1)),
  ec_gpa_warning("foblq_tmat_3", GPArotation::GPFoblq(ec_unrotated, Tmat = ec_tmat, method = "quartimin", maxit = 3)),
  ec_gpa_warning("foblq_2", GPArotation::GPFoblq(ec_unrotated, method = "quartimin", maxit = 2)),
  ec_gpa_warning("forth_1", GPArotation::GPForth(ec_unrotated, method = "varimax", maxit = 1))
))
##########################################################################################
# R RANDOM DISTRIBUTIONS (rexp, rt and rbinom: tests/test_r_random.py, src/pwf/_r_random.py)
##########################################################################################
# Every case: set.seed(seed), the draws, and one uniform after them, which shows that they took as many uniforms
# as in R. The cases reach every branch of R's algorithms: gamma deviates (under rt) with shapes below 1, up to
# 3.686, up to 13.022 and above; binomial ones with expected counts below and above 30, and for a large
# size the squeezing and Stirling tests of BTPE (every 20th of 4000 draws is stored).
r_dist_cases <- list(
  rexp = function() rexp(100),
  rexp_rate = function() rexp(40, rate = c(0.1, 1, 25, Inf)),
  rt_df3 = function() rt(100, df = 3),
  rt_df = function() rt(200, df = c(0.5, 1, 2, 5, 12, 30, 300, Inf)),
  rt_tiny_df = function() rt(10, df = c(0.001, 0.01)),
  rbinom_bernoulli = function() rbinom(100, size = 1, prob = 0.5),
  rbinom_small = function() rbinom(120, size = c(5, 12, 40), prob = c(0.1, 0.3, 0.55, 0.9)),
  rbinom_btpe = function() rbinom(240, size = c(100, 250), prob = c(0.35, 0.5, 0.8)),
  rbinom_large = function() rbinom(4000, size = 5000, prob = c(0.4, 0.72))[seq(1, 4000, by = 20)],
  rbinom_edges = function() rbinom(8, size = c(0, 10), prob = c(0, 1, 0.5, 1)),
  invalid = function() {
    suppressWarnings(c(
      rexp(4, rate = c(-1, 0, NA, 2)), rt(4, df = c(0, -1, NaN, 2)),
      rbinom(5, size = c(1.5, -1, 10, 10, 10), prob = c(0.5, 0.5, -0.1, 1.1, 0.5))
    ))
  }
)
r_dist_rows <- list()
for (seed in c(1, 42, 2147483647, -7)) {
  for (case in names(r_dist_cases)) {
    set.seed(seed)
    r_dist_values <- r_dist_cases[[case]]()
    r_dist_rows[[length(r_dist_rows) + 1]] <- data.frame(
      seed = seed, case = case, value = format(c(r_dist_values, runif(1)), digits = 17, trim = TRUE)
    )
  }
}
ref("r_random_distributions", do.call(rbind, r_dist_rows))
##########################################################################################
# ANOVA EFFECT SIZES OF MODELS WITH ALIASED COEFFICIENTS (rwf::compute_aov_es: tests/test_glm_one_way_anova.py)
##########################################################################################
# A cell without observations, a factor that another one determines and R's npk, whose N:P:K is confounded with the
# blocks. summary.aov has no row for a term that adds no degrees of freedom; car::Anova compares models for Type II
# (with a note) and stops for Type III. Sum-to-zero contrasts, as C(factor, Sum) in Python.
old_contrasts <- options(contrasts = c("contr.sum", "contr.poly"))
aliased_data <- load_data("blood_pressure")
aliased_data$group <- ifelse(aliased_data$agegrp == "30-45", "young", "old")
ref("npk", datasets::npk)
aliased_models <- list(
  empty_cell = aov(bp_before ~ sex * agegrp, data = aliased_data[!(aliased_data$sex == "Male" & aliased_data$agegrp == "60+"), ]),
  determined = aov(bp_before ~ agegrp + group + sex, data = aliased_data),
  determined_first = aov(bp_before ~ group + agegrp * sex, data = aliased_data),
  confounded = aov(yield ~ block + N * P * K, data = datasets::npk)
)
for (case in names(aliased_models)) {
  for (ss in c("I", "II")) {
    ref(paste0("compute_aov_es_", case, "_", ss), rwf::compute_aov_es(aliased_models[[case]], ss = ss))
  }
  message <- tryCatch(rwf::compute_aov_es(aliased_models[[case]], ss = "III"), error = conditionMessage)
  stopifnot(identical(message, "there are aliased coefficients in the model"))
}
options(old_contrasts)
