# pwf: what is left (20/11/2026, updated 21/12)

Goal: pwf is a full rwf in Python (same functions, arguments, outputs and numbers; rwf is the original).

Where things stand: all 189 of rwf's exported functions are in pwf, and each one has a test against
rwf's own output. The suite passed on Windows on 20/11 (501 tests, with 3 skipped because they need R;
see below), and on Linux on 23/11 (701 tests, with R).
The history of the work is in `notes/handoff_*.md`.

The list below is what still differs from rwf, in a suggested order.

## 0. Handoff 21/12 (start here, at home)

On 21/12 the work machine ran many agents in parallel; at about 16:00 they were stopped because the token budget
ran out. What each one did and returned is in `notes/handoff_2026-12-21.md` (agent by agent: reports, verifier
findings, and "STOPPED" where an agent was cut off mid-run, so its edits may be partial).

1. The whole suite passes on Linux (21/12 evening: 2402 passed, 5 skipped, 2 xfailed, about 95 s with
   `-n 8 --dist loadfile`). At home: pull, make a fresh venv (`pip install -e ".[full]" pytest`, plus rpy2 for
   the IRT tests) and run it on Windows.
   Found on Windows 21/12 (not fixed): with `core.autocrlf=true`, git checks the reference CSVs out with CRLF, also
   inside quoted values that hold a newline (the warnings and errors of `rng_alphaedge_*`), and 55 alpha edge cases
   then fail. A `.gitattributes` line `tests/reference/*.csv -text` would stop it (your decision). Four pairs of
   references differ only in case (`gparotation_fa_TargetQ_1.csv` and `gparotation_fa_targetQ_1.csv`, and the same
   for TargetQ_20, TargetT_1 and TargetT_20); Windows keeps one file of each pair. Three alpha edge cases fail on
   Windows even at HEAD: `n2` and `n2_two_items` (s/n 4.5e15 where R has Inf, with two respondents) and `s006`
   (a Kaiser count of 1 where R has 2: an eigenvalue at 1).
   Also failing on Windows 21/12 evening with `-W error` (the old venv, not a fresh one; not looked into further):
   `test_sem_fiml_measures.py` (2 failed, 12 errors: `_sem.py` warns "N cases were deleted due to missing values
   in exogenous variable(s), while fixed_x = TRUE", which `-W error` turns into failures); `test_opennlp.py`
   (`test_find_model_uses_the_environment_folder_and_explains_a_failure` leaves
   `~/.cache/pwf/opennlp/en-token.bin` open: PytestUnraisableExceptionWarning); `test_rng_dwboot.py` (29 in the
   full run: exact comparisons with R that differ in the last bits, such as 2.9768200558549682 against
   2.976820055854968, and a few bootstrap values off by 0.05 to 0.07). The full run of 22/12 gave the same: 35
   failed and 12 errors, all of them these and the three alpha edge cases above.
2. SEM (`_sem.py`, `glm_sem.py`):
   - still open from the optimizer verifier (handoff file, `semfix:verify-optimizer`): ordinary fits are 3-6x
     slower since the candidate search; start it only when the first BFGS optimum looks like a Heywood case or
     did not converge. Its minor findings need lavaan's nlminb or its `rescale_data` of badly scaled data;
   - pwf stops at a worse optimum on `cfa("E =~ E1 + a*E2 + a*E3 + E4; N =~ N1 + b*N2 + b*N3 + N4",
     lavaan_data)`: chisq 902.91, with the variance of N running away to 1421. lavaan reaches 894.53 (an improper
     solution, both latent variances negative). Found 21/12 evening, not investigated;
   - the constraint verifier's findings (`semfix:verify-constraints`: `<=` and `>=`, a constraint on a `:=`
     parameter, npar and df next to simple bounds, active bounds on shared labels, NA p values on active bounds,
     modification indices of constrained models) and the FIML verifier's two minor ones are not fixed;
   - lavaan's `optim.attempts = 4` is not ported. When the first attempt fails, lavaan tries again with
     `optim.parscale = "standardized"` and `start = "simple"`; for starting values whose Sigma is not positive
     definite it then reports the last attempt's values, while pwf keeps the user's (lavaan with
     `optim.attempts = 1`, which the test compares with);
   - lavaan starting values not ported: a path model without latent variables starts from OLS regressions
     (pwf: 0), and a latent predictor with one indicator from that indicator's variance (pwf: 0.05). They only
     decide which optimum is reached, and what a fit that is not estimated reports;
   - `simulate_data` with R's random numbers and lavaan's defaults (unspecified loadings 1, observed
     regressions) and `simulate_cfa_fit` against rwf: implemented, not verified;
   - higher-order factors: implemented, one fix round, the second verification was stopped;
   - multi-group SEM: not started. Design and lavaan facts: `notes/sem_multigroup_design.md`; references
     `sem_group_*`, `sem_higher_*`, `sem_simdata_*` exist. Keep `lav_test_lrt` private (rwf has no such function).
3. EFA: round 3, stage 1 (the verified findings, `principal()`, correlation matrix input) implemented, its
   verification stopped. Stage 2 not started: `compute_parallel_analysis` exact (psych's `fa.parallel` through
   `mclapply` with L'Ecuyer streams; `_r_random` has `next_rng_stream`) and psych's 20 random rotation starts.
   Then hook `_gparotation.py` (target, bifactor, biquartimin, cluster, varimin) and `_factor_scores.py`
   (tenBerge, Anderson, Bartlett, Harman, components) into `fa()`/`principal()`: the exact change is at the end
   of the handoff file; its verifier found that it breaks `principal()`'s two `_rotate` calls and the
   nfactors = 1 / rotate = "none" path unless `rot_mat = None` is set first.
4. Categorical CFA: three verifiers finished (handoff file); the fix round was stopped.
5. Graphics: what is left is in section 3. Excel error cells (#NUM!, ""): implemented, verified once, fix round
   stopped.
6. R random numbers, follow-up: `report_alpha` (2-item scale crash, unidim and goodfit columns): verification
   stopped.
7. `tag_pos`: port of OpenNLP 1.5.3 (`_opennlp.py`, models from R's openNLPdata or downloaded once into
   ~/.cache/pwf/opennlp): implemented, first verification done, fix round stopped.
8. Help site: quartodoc + Quarto sources in `site/`, built into `docs/`; built once, its verification stopped.
   GitHub Pages for `docs/` has to be switched on in the repository settings. `docs/` is older than the
   docstrings changed since, such as `compute_shrout`'s of 21/12 (its page still says "Shrout-Fleiss
   (1979)"): rebuild it with `make site` (no freeze cache here, so every page runs). The examples of
   `random_anova` and `extract_components` (`glm_reliability.py`) use a `design` they never build, so
   their pages show a NameError: build the data as `compute_shrout`'s example does (rwf's data through
   `pwf.set_seed(1)`), name the arguments, and fit all six effects, as rwf's `TODO.md` asks for
   `extract_components()`'s example.
9. Duplicates to merge: `_sem._vmmin` and `_rcompat.r_optim_bfgs` (both R's vmmin); `_rcompat.r_mixedsort_key`
   (fixed 21/12 for signs, decimals and exponents, 300 R cases in `tests/test_rcompat_mixedsort.py`) and
   `functions_train_test._gtools_mixedorder`; the RNG helpers `_r_sample`, `_r_cov_pairwise` and
   `_r_eigen_symmetric` of `functions_generate_data.py` could move into `_r_random.py`.
10. Decisions for the user: a native IRT port (only if wanted); `fm = "minrank"` (needs an SDP solver); the
    unused `not_ported` parameter of `tests/_lavaan_checks.py`; the NLTK extra once `tag_pos` no longer needs it;
    the `graph` extra of `pyproject.toml` (networkx, pydot) and its mention in README.md: nothing in pwf imports
    them since `plot_cfa_gg(layout = "spring")` is igraph's `layout_with_fr` (21/12 evening).
11. rwf's `TODO.md` item "pwf" is out of date: update it when the EFA work above is finished.

## 0b. rwf's GLM_EFA.R work of 2026-12-20 (21/12)

Still to port (rwf `TODO.md`, item "pwf"):

- [ ] `report_efa`: help comments on every sheet, the new sheets (eigenvalues, sample size, reliability,
  score adequacy, the model settings in the call sheet), Kaiser's (1974) MSA labels, adequacy tests on
  `model$r` with the harmonic N, the green-white-purple color scales, the plots returned instead of printed,
  and the item checks with `cut` (`item_checks`, `reliability`, `parallel_analysis` in its result).
- [ ] `model_loadings`: NA instead of "" for blank loadings, and the critical loading rule of
  `compute_critical_loading` (`_efa.model_loadings` still takes the *nearest* tabled sample size; rwf takes the
  largest one the data reach: 340 cases give .30 here and .35 in rwf).
- [ ] `plot_scree`: the `correlation` argument. `plot_loadings`: the `print_plot` argument.
- [ ] Support for `principal()` models and for correlation matrices without `n.obs` (pwf's `fa()` takes
  raw data only).
- [ ] `compute_parallel_analysis`: the random eigenvalues cannot equal rwf's to the digit. pwf has no port of R's
  random numbers (Mersenne-Twister, `rnorm` by inversion, and psych's `mclapply` with L'Ecuyer streams on
  Linux), and uses numpy's global generator (`np.random.seed()` repeats a run). The eigenvalues of the data
  and the other four functions match rwf exactly (to the 3e-4 of the oblimin rotation); the random ones agree
  to 0.05 with 2000 data sets (test: `test_compute_parallel_analysis_matches_rwf`), and the suggested numbers
  of factors and components agree. A port of R's generator would close it.
- [ ] `compute_parallel_analysis` with `fm = "minrank"` or `"alpha"` (one factor) stops, as `fa()` does here
  and psych does too for alpha. `minrank` works in psych, not here.

## 1. Options rwf offers that pwf refuses (pwf raises NotImplementedError)

rwf passes these on to psych, lavaan or ez, so an R user can use them; pwf stops with a message.

- [ ] **EFA methods and rotations still refused**: `fm = "minrank"` (psych needs the Rcsdp solver for it), the
  target, bifactor, biquartimin, cluster, varimin and special rotations, and score methods other than psych's
  default `"regression"`.
- [ ] **SEM with observed predictors, still refused**: `simulate_data` with observed regressions, and
  higher-order factors.
- [ ] **Multi-group SEM** (`group =`, and the equality constraints across groups that measurement
  invariance uses).
- [ ] **Inequality and non-linear constraints** (`a > 0`, `a == b*c`). Labels, linear `==` constraints and
  `:=` definitions work since 20/11.
- [ ] **Categorical (WLSMV) CFA in the reports**
  - pwf has the engine (`_ordinal.OrdinalCFA`, which `fit_tirt` uses), but there is no public
    `cfa(..., ordered = ...)`.
  - `report_cfa`, `plot_cfa` and `plot_cfa_gg` accept only ML fits; rwf's accept any lavaan fit.
  - The ordinal engine also refuses regressions.
- [ ] **FIML fit measures**: with `missing = "ml"` the classic GFI family (`gfi_lisrel`, `agfi_lisrel`, `pgfi`)
  and lavaan's robust ("FIML corrected") CFI, TLI and RMSEA come out missing. CRMR and `gfi` match since 23/11.
  - Close to lavaan's GFI-LISREL: the per-pattern sum of the h1 expected information at the model's Sigma
    (1.3e-5 off); lavaan's FIML weight differs in a detail not found yet. The ordinal engine's GFI family, CN and MFI are missing too.
- [ ] **`report_factorial_anova(type = 4)`** (or `"4"`): R finishes on a within-only design, pwf raises
  "type must be 1, 2 or 3". rwf does not document type 4.

## 2. Stand-ins that could become exact ports

- [ ] **IRT (`report_irt`, `plot_irt_onefactor`)**
  - These still run R's mirt through rpy2, so they need R, mirt and rpy2. They match rwf exactly.
  - A native port would be a large job (mirt's EM estimation, M2, Q3, item fit). It was left out on purpose
    earlier; start only if wanted.
  - Running these tests on Windows: install rpy2 into a separate folder with `pip install --target`, set
    `PYTHONPATH` to it, set `R_HOME`, set `RPY2_CFFI_MODE=ABI`, and put R's `bin/x64` on PATH.
- [ ] `tag_pos` runs a port of OpenNLP 1.5.3 (`_opennlp.py`); its author reports rwf's output string for string
  (446 reference texts, plus 846 paragraphs / 41,000 words checked once outside the tests), but the verification
  was stopped (section 0, item 7). Open: text with a character above
  U+FFFF (emoji) raises `ValueError`, because rwf itself errors or returns shifted words there (rJava/Java count
  such a character as two, R as one). `ml_nlp._nltk()` and the `nltk` extra in pyproject.toml are now unused by
  `tag_pos`; remove them if nothing else needs NLTK.

## 3. Graphics: ggplot2's sizes at the other call sites

- [ ] `gg_point_size`, `gg_linewidth` and `gg_theme_lines` (`_rcompat.py`, measured against R on 21/12) are
  applied only in `glm_anova_plot.py` and `plot_cfa_gg`. The geom_point, geom_line and theme_bw calls of
  explore_assumptions, explore_descriptives (a mapped size), explore_time_series, functions_train_test,
  glm_correlation, glm_efa (R sizes in mm passed as points), glm_irt, glm_irt_t, glm_linear_regression,
  glm_logistic_regression, glm_reliability and ml_xgboost still draw plotnine's sizes: points up to 13% small,
  lines 17% thin.
- [ ] `plot_cfa_gg`: the left and right whitespace is wider than R's (about 6 pt at 10x4 inch, 2 pt at 7x5),
  probably from the node and label sizes, not the margin (handoff file, `graphics:verify1-r2`).

## 4. Known differences that stay (accepted, documented in the code)

- Random numbers: pwf draws R's own numbers (`src/pwf/_r_random.py`; `pwf.set_seed(s)` is `set.seed(s)`), so
  after the same seed the `generate_*` functions, `generate_missing`, `k_fold`, `k_sample`, the bootstraps of
  `report_alpha`, `compute_kruskal_wallis_test` and `compute_friedman_test`, `report_regression`'s
  Durbin-Watson bootstrap, and `plot_cfa_gg(layout = "spring")` equal rwf's. What still differs:
  - still drawn with numpy: `compute_parallel_analysis` (section 0, item 3). `simulate_data` and
    `simulate_cfa_fit` draw R's numbers since 21/12, not verified yet (section 0, item 2);
  - `simulate_correlation_from_sample` (MASS::mvrnorm) equals R only when both use the reference LAPACK, because
    the signs of the eigenvectors change the numbers (R itself changes with OpenBLAS or MKL);
  - `report_alpha` with mc.cores > 1: psych's `mclapply` streams are not ported (rwf's own example sets
    `options(mc.cores = 1)` for a reproducible run).
- `psych::fa` names its factors after random starts in R, so tests compare loadings by position.
- `psych::fa` rotates from 20 starts (the identity and 19 random ones from R's random numbers) and keeps the
  one with most loadings below .15; pwf rotates from the identity only. Usually the two give the same
  solution, but quartimax, geomin and simplimax can land on another one (seen on mtcars). rwf's result then
  changes from run to run unless a seed is set. pwf equals psych's `n.rotations = 1` to 1e-11.
- `fm = "ols"`: psych leaves the factor columns unnamed. pwf calls them X1, X2, ..., as rwf's tables show
  them. With one factor, rwf's `model_loadings` shows a long name built from its own code instead.
- psych's alpha factoring (`fm = "alpha"`) with one factor fails ("non-conformable arguments") unless the
  first eigenvalue is between 1 and 4, and then its loadings are not scaled. This is psych's `diag()` of a
  single number. pwf copies both.
- References for `fm = "wls"`, `"gls"`, `"minchi"` and `"old.min"` must come from R on the reference BLAS
  (Windows, or Linux with `LD_PRELOAD` of libblas.so.3 and liblapack.so.3). psych optimizes these with the
  ML gradient, so some fits are ill-conditioned: R on OpenBLAS moves 3.4e-4 on one of the test models.
- `report_hlr` drops the slope model when its random effects are perfectly correlated. rwf drops it when
  nlme stops at its iteration limit. The two agree on 252 of 300 test data sets.
- Diagnostic panels with tied leverages: R's last-bit noise in the QR reorders the ties.
- `plot_scatterplot` uses seaborn's jointplot instead of ggMarginal, so it has no point-count legend.
  `plot_multiplot` pastes its plots as images.
- `plot_confusion`'s x axis is at the bottom, because plotnine can't put an axis on top.
- `report_xgboost`: a Python Booster doesn't keep the training parameters and call that R keeps, so pass them.
- Excel files: only invisible cells differ.
  - R writes "" in A1 and in empty cells.
  - R writes Inf as #NUM!, where pandas writes the text "inf". This could be fixed by writing error cells.
- Console output keeps Python's print, not R's. For example, `output_separator` prints `TEXT` where R
  prints `[1] "TEXT"`. `report_cfa`'s log has pwf's own summary, not lavaan's `summary()`.
- `str_trim_df` does not copy rwf's broken cases (see section 5).

## 5. rwf bugs (fix in rwf; pwf copies them for now, so update pwf and its references afterwards)

- `report_irt`: `model_call` is the text "NULL", because `call_to_string()` gets `model@Call`.
- `report_regression(file = ...)` is very slow: over 10 minutes on 1,338 rows, from openxlsx styling.
- Durbin-Watson sheet comments use keys (r, dw, p) that match no column.
- `plot_cfa_gg(what = "eq")` fails on a model without labels, because lavaan then has no label column.
- `plot_irt_onefactor` selects items with `grep()`, so "V1" also takes V10 and V11.
- `report_regression`'s `labs(title = "")` blanks the titles of the six diagnostic panels.
- `increase_index(1, k)` returns three rows, and `cfa_icc_index(n, 1)` returns twice n indices: their
  `for (i in 2:n)` loops run twice when n is 1.
- `generate_comparisons_matrix(1)` and `rank_to_binary(x, 1)` fail, because of `1:0` loops.
- `str_split`:
  - strings that split into different numbers of parts shift the rows, with only a warning;
  - a one-part split gets the column name
    "matrix.unlist.str_split...byrow...TRUE..ncol...length.str_split..1....".
- `k_sample`:
  - folds of 1 or 2 rows fail;
  - in a fold of one row j, `sample(j)` takes rows 1..j. pwf does not copy this one.
- `report_irt`'s Q3 sheet shows #NUM! (Inf) for the last item's column minimum and maximum.
- Found in rwf on 20-21/12 (rwf `TODO.md`, "Bugs" and "Calculation errors"; pwf checked against each on 21/12):
  - copied: the p values of `report_correlation(method = "kendall")`;
    `compute_unidimensional_ability`'s overshoot and its perfect and zero scores; `report_ttests`' r; `compute_wilcoxon_effect_size` above 1; the trimmed mean of
    `compute_aggregate` (the median); the weighted kappas of `compute_proportion_accurate` (codes sorted as text;
    not copied, found 22/12: with one vector numeric and the other a factor or text, rwf pads the numbers to one
    width, " 1" against "10", so its kappas are wrong, .127 against .442 for pwf: leave pwf as it is until rwf's
    kappa fix, rwf `TODO.md`);
    `compute_residual_stats`' share of large residuals; the level order of `plot_confusion_extended`;
    `min_max_index` with NA;
  - your decision: since 22/12 `confusion` sorts its classes with `sort_labels` (functions.py), as rwf, so
    `_gtools_mixedorder`, `_gtools_mixedsort` and `_MIXEDSORT_NUMBER` in `functions_train_test.py` are unused
    (`cdf` keeps `_rcompat.r_mixedsort_key` until rwf's `cdf()` changes too). Delete them?
  - your decision: since 21/12 `report_normality_tests` has no plain Kolmogorov-Smirnov row (as in rwf), so
    `_kolmogorov_smirnov` and `_kolmogorov_limit_upper` in `explore_assumptions.py` and their two tests are
    unused. Delete them?
  - not applicable to Python: `plot_histogram`'s progress bar, the blank PDF pages of
    `plot_normality_diagnostics(file = ...)`, and `get_script_directory`'s `~+~`.
- Not copied, because rwf's result is wrong:
  - `plot_mtmm` pairs the rows of the two methods by position; pwf pairs them by subject.
  - `report_regression` stops on a weighted model and on an aliased coefficient; pwf runs. With an aliased
    coefficient statsmodels gives pseudo-inverse estimates where R's `lm` gives NA: match `lm` when rwf is fixed.
  - `str_trim_df`, which turns numbers into text and NA into "NA", drops the columns of an all-numeric data
    frame, and garbles long text.
  - `compute_item_checks()` and `report_efa()` stop on every `psych::fa(fm = "ols")` model ("arguments imply
    differing number of rows: 0, 6"), because psych leaves the factor columns of ols loadings unnamed and
    `colnames(loadings)[primary]` is NULL. pwf names them X1, X2, ... and runs (rwf `TODO.md`, 21/12).

## 6. Housekeeping

- [ ] Module docstrings: check those of the modules changed on 21/12 by the agents working in parallel
  (`glm_efa.py`, `_efa.py`, `_sem.py`, `glm_sem.py`, `_ordinal.py`, `glm_one_way_anova.py`,
  `explore_time_series.py`, `functions_statistical.py`, and any new `_supsmu.py` or `_smooth_spline.py`).
- [ ] Old names kept for compatibility:
  - `getfwp` (now `get_fwd`);
  - the module `functions_train_test_full`;
  - the Excel helpers' `writer`/`sheetname`/`comments`/`decimals` arguments (with a DeprecationWarning).
  - Decided 23/11: remove them at the first release.
- [ ] The optional CI job `irt` (R, mirt and rpy2 for the 3 IRT tests, added 21/12) has never run: after the
  next push, check that mirt installs on ubuntu-latest and that the 3 tests pass.
- [ ] No release or tag yet (`pyproject.toml` says 0.2.0).
- [ ] Speed: `ts_smoothing(type = "friedman")`'s default sweep takes 3 to 5 s at n = 500 (R: 0.2 s). supsmu's
  running sums are a Python loop, kept one point at a time so the result stays bit-identical to R's.
