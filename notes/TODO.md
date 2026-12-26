# pwf: what is left (20/11/2026, updated 24/12)

Goal: pwf is a full rwf in Python (same functions, arguments, outputs and numbers; rwf is the original).

Where things stand: all 195 of rwf's exported functions are in pwf (checked 23/12), and each one has a test
against rwf's own output. The suite passed on Linux on 24/12 evening (3513 tests) and on Windows on 25/12
night (4787 tests; see below).
The history of the work is in `notes/handoff_*.md`.

The list below is what still differs from rwf, in a suggested order.

## 24/12: start here

- CI: Tests has failed on every push since 21/12 (the last green run was on 21/12, 12:25 UTC), on 24/12 too,
  the evening the suite passed on the work machine. On 6feb3a1 (run 51759552658) the Windows job passes, and
  the three ubuntu-latest jobs (numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, statsmodels 0.15.0) fail 7 to 9
  tests each:
  - all three: `test_rcompat.py::test_r_sum_and_r_mean_follow_r` (RuntimeWarning "invalid value encountered
    in accumulate") and `test_sem_syntax_edge.py::test_sample_covariance_not_positive_definite_as_lavaan`
    (pwf warns "initial model...", lavaan "sample covariance..."; on 3.11 a LinAlgError "Singular matrix");
  - 3.12 and 3.13: `test_sem_syntax_edge.py::test_fiml_with_a_singular_covariance_warns`;
    `test_efa_options.py::test_target_q_stops_after_psychs_1000_iterations` and
    `test_efa_options_match_psych[targetq_gparotation]` (pwf warns "Convergence not obtained in GPFoblq. 2000
    iterations used", psych does not), `[targetq_starts]` and `[targetq_one_start]` (pwf `0,1,1`, psych
    `0,0,1`); `test_efa_methods.py::test_hook_matches_psych[c39]`;
  - 3.11 and 3.12 (3.13 passes): `test_cfa_ordinal_small.py::test_call_shows_the_arguments_given_as_lavaans`
    (pwf's call has `model.type="cfa"` right after `ordered=TRUE`, lavaan's `std.lv=FALSE`);
  - 3.11 only: `test_efa_engine.py::test_fa_of_r_cor_matches_psych_in_an_ultra_heywood_case` (objective),
    `test_glm_logistic_regression.py::test_report_logistic_stops_as_rwf_for_aliased_coefficients_and_zero_weights[quasi_inverse_negative]`
    (ValueError "array must not contain infs or NaNs"), and the `[s015]` case of
    `test_rng_alphaboot.py::test_report_alpha_edge_cases_match_rwf` and of its `_with_the_emulated_long_double`
    twin.

  Run the suite on the work machine to see which of these it shares. The log:
  `gh run view 51759552658 -R sedzinfo/pwf --log-failed`.
- The evening round of 24/12 is in your commit 3c9955b, but not its 64 new files, which are only on the work
  machine: `git add` them there (15 reference CSVs in `tests/reference` and 49 files of the rebuilt `docs/`).
- Suite on 24/12 evening, `~/.virtualenvs/pwf`: 3513 passed, 5 skipped, 2 xfailed, 0 failed (`-n 6 --dist
  loadfile`, 75 s). Under `-W error` 3 fail (warnings pwf gives and R does not; 0d).
- Suite on 25/12 night after the fourth round, Windows (`venv`, with the 15 references of the work machine
  copied in): 4787 passed, 32 skipped (IRT without rpy2, openNLPdata, LAPACK-dependent signs and data,
  the x87-only tests), 6 xfailed (biquartimin's random starts), 0 failed (`-n 16`, about 140 s); under `-W
  error` the same 3 fail as on Linux (checked after the second round). Not run since on Linux. The second
  round (multi-group SEM, psych's random starts, ordinal regressions, mixlm designs, glm.fit, ez's missing
  values, R's pt and pnf) and the third (ez's covariate levels and relabeled ids, lavaan's `c(...)` group
  values in `simulate_data` and in fits, the robust measures of restricted thresholds) are in your commits,
  the last 90675c9 (the help site's articles: 455b7a2). The fourth round (25/12 night: constraints,
  definitions and standardized solutions with groups; higher-order factors, `==` rows and R's definitions in
  categorical CFA; psych's `fa()` options; lavaan's statement splitter and single-group edge cases) is in
  your commit 6feb3a1. The rounds are the last sections of `notes/handoff_2026-12-24.md`.
- `docs/` was rebuilt on 24/12 evening (`make site`; Quarto is not on PATH on this machine:
  `PATH=/usr/lib/rstudio/resources/app/bin/quarto/bin:$PATH make site PYTHON=~/.virtualenvs/pwf/bin/python`).
  A full build used to run out of memory: Quarto kept each page's Jupyter kernel alive for 300 s (0.5 to 1
  GB each); `site/build.py` now renders with `--no-execute-daemon`, and the build stays under 20 GB.
  The night's changes need another `make site`: the examples of `report_xgboost`, `plot_multiplot`,
  `simulate_cfa_fit`, `check_heywood` and `report_alpha` run without their workarounds now, the xgboost
  examples name their features (age, education, ...) as rwf's do, and many docstrings changed.
- Environment: `~/.virtualenvs/pwf` was rebuilt on 24/12 (Python 3.12, `pip install -e ".[dev,docs,r]"
  pytest-xdist`; it has everything the suite needs). `venv/` lacks pytest-xdist, xgboost and spylls, so 17
  train/test and `stat_word_char` tests fail there for that reason only. The rwf in your R library is older than
  ~/GitHub/rwf (`decompose_datetime`, `str_count`, `str_split_fixed`, `dummy_arrange`): reinstall it. The
  references of 24/12 came from the current rwf, installed into a scratch library.
- The 15 areas stopped on 23/12 (catcfa, sema, semb, excel, efa, traintest, core, nlp, alpha, examples,
  graphics, ports, supsmu, parallel, mgprep): what each was doing is in `notes/handoff_2026-12-23.md`; their
  partial patches are on user-Vostro-3710 (`~/pwf_wip_2026-12-23/patches/`), not on this machine. The afternoon
  of 24/12 redid catcfa, sem, efa, alpha, excel, graphics, nlp and parallel from the current code, so take only
  ideas from those patches. traintest, core, ports, supsmu and mgprep were not redone, and examples only where
  an example failed (24/12 evening): compare a patch with the current code before applying it.
- Your decisions (24/12):
  - `report_cfa`/`simulate_cfa_fit`: draw the plots on screen as rwf does (up to 41 figures a run), or keep
    the documented difference (PDF only)?
  - Delete the unused `_model_call_string` (`glm_irt.py`)? Keep `report_irt`'s extra `m2` argument?
  - Row labels of `outlier_test`, the diagnostics and the log: pwf's 0-based index or R's case numbers from 1
    (and `vif` rows: names, or 1..k as R)?
  - `report_logistic`'s extra keys `cmatrix` and `confusion_performance`: keep (list in section 4) or drop?
  - `report_regression` runs a WLS model whose weights are all 1 (OLS numbers); rwf stops on any weights.
    Keep, or refuse every weighted model?
  - `c_bind` with a named vector (R's row names x, y, 1 would break pandas' alignment): leave as is?
  - `tetrachoric` with a 2 x 2 pandas DataFrame now gives NaN, as psych does for a data.frame (a table must be
    a numpy array): keep, though unfriendly to pandas users?
  - `min_max_index` treats any Series without a RangeIndex as a named vector: keep?
  - `decompose_datetime`: read numpy datetime64[D] values as dates (midnight UTC, like datetime.date)? And a
    missing value: since 24/12 pwf copies rwf's row (YEAR "", the other parts "  ", FULL_DATE "-  -  ",
    FULL_TIME "  :  "; section 5) where it gave NaN before. Keep that, or go back to NaN?
  - `report_xgboost`: keep copying rwf's error for a multi-class gblinear model (section 5), or fix rwf? For a
    one-feature model R's xgb.importance fails (an xgboost-R bug) and rwf shows no importance: copy that?
  - Translate R's regex dialect with one `_rcompat` helper (PCRE's ASCII-only `\w`, `\d` and `\b` with
    perl = TRUE; POSIX classes such as `[[:digit:]]`, which Python's re silently misreads)? Also: Python's re
    rejects a global inline flag inside a pattern (`(?<=(?i)Α)`), PCRE does not. Since 24/12 `str_count`
    copies base R's byte-wise step after an empty match on non-ASCII text (`str_count("αβ", "")` is 4,
    stringr gives 2; section 5): keep, or should rwf follow stringr?
  - Interaction labels in R's order (`conc:Type` for `conc + Type + Type:conc`; pwf follows patsy)?
  - `_rcompat.r_deparse_call`: break lines inside `c(...)` as R's deparse does (shared by the efa, sem,
    ordinal, strings and logistic code)? An lda prior written as an expression stays values in pwf: accept?
  - `_r_spelling`: write `C(x)` as `factor(x)` in coefficient names?
  - SEM: emit lavaan's post-fit warnings (negative variances, matrices not positive definite)? They would show
    in `compute_efa_cfa`'s "Warning in the CFA of <dim>" and on every Heywood fit. The same question for
    lavaan's "the solution seems to have run away" and "a solution has NOT been found!", for `modindices()`'
    "ignores equality constraints; use lavTestScore()", and for a Heywood case with ordered data (lavaan: not
    converged; pwf: converged, no warning). Related: when none of lavaan's 4 attempts is usable and the fit
    runs away, lavaan often reports converged FALSE and pwf converged; then rwf's `simulate_cfa_fit` stops
    ("fit measures not available") where pwf's returns a table. Mark such fits not converged?
  - Move the remaining pandas `.cov()`/`.corr()`/`np.corrcoef` stand-ins to `_rcompat.r_cov` (sites in 0c)?
    Where numpy has no x87 long double (Windows, arm64), `r_cov` emulates it and is about 50 times slower
    (10000 x 50: 5 s, against 0.1 s for the same sums in double). Tried on 24/12 night in `_fa_parallel`
    (np.corrcoef there): R's cor() changed nothing measurable, and the parallel analysis tests then took
    over 10 minutes on Windows. And `_ordinal.py`'s scaled p values to `1 - cdf`, as lavaan and `_sem.py`
    compute them?
  - `explore_descriptives._table_levels` to `_rcompat`, used by `functions_train_test._dummy_code` too?
  - Chase the last-digit gaps left in section 0c (toms708's bratio, R's QR residuals, cov.c)?
  - `describe_dataset` (pwf only; rwf has `?df_x`): keep the name?
- Your decisions (24/12 afternoon):
  - `str_split_fixed` with a named vector (a pandas Series without a RangeIndex) now returns a DataFrame with the
    names as row names, as R; other input still gives a numpy array. Is a return type that depends on the input
    acceptable?
  - `_rcompat.r_collate_key`: sort the no-break space, the em space and the ideographic space (U+00A0, U+2003,
    U+3000) as a space, as ICU does in R (`sort(c("A", "\u00a0A"))` puts "\u00a0A" first)? It changes every
    pwf sort of text that holds them; now they sort by code point.
  - `tag_pos` models: R's openNLPdata is asked first (one Rscript start per process), then
    `~/.cache/pwf/opennlp` (the same files). Look in the cache first?
  - A public `mc.cores` for `compute_parallel_analysis` (and `report_alpha`)? pwf runs psych's data sets one
    after the other, as `options(mc.cores = 1)`. R's default mc.cores 2 under L'Ecuyer-CMRG gives other numbers,
    which pwf can repeat (the private `_fa_parallel.MC_CORES`); under Mersenne-Twister they cannot be repeated.
  - Categorical CFA: copy lavaan's pbivnorm, which returns NaN for extreme residual correlations (binary, rho
    -0.96; lavaan then floors the probability at eps)? pwf's value is the true one, so its factor scores differ
    from R's there. Port `estimator = "WLS"` with ordered data (a full weight matrix where the engine now keeps a
    vector; its estimates differ from WLSMV's by up to 0.15 in the test model)?
  - `fa()`: `scores = "components"` with a DataFrame raises psych's error (`x %*% w` needs a matrix; a numpy
    array works): keep?
  - SEM: for starting values whose Sigma is not positive definite, pwf now copies lavaan's default output (4
    warnings; the estimates are start = "simple" times the standardized parscale, F =~ E2 0.683); before it gave
    the user's starting values, as lavaan with optim.attempts = 1. Keep? pwf's own steps after lavaan's 4
    attempts (intercepts at the sample means, then the old candidate search, then the lowest objective): keep,
    though they can end at a better optimum than lavaan reports? Port lavaan's `nlminb.constr` outer loop
    (augmented Lagrangian) for the one constraint mismatch left: `ab := a*b; ab > 0.5`, which lavaan treats as
    inactive (multiplier 0) and pwf as active? `simulate_cfa_fit` leaves R's generator as rwf's multi-core run
    does (with one worker R's state differs): keep?
  - `report_alpha`: `_principal_checks` decides "not positive definite" with a tolerance where R tests
    `min(eigen) < eps` (both miss about 11 of 200 singular cases): keep? The new `check_keys` argument is the
    last one, written `check_keys=TRUE` in the call sheet (pwf's naming, like `n_iter`): keep? Port
    psych::alpha's other `...` arguments (section 1)?
  - Excel: write a float NaN as #NUM!, as rwf does? pandas has one missing value, so pwf writes NaN and NA as
    empty cells, and the change would turn missing data into errors.
  - Graphics: pwf follows ggplot2 4.0.5, where point and line sizes grow with base_size (ggplot2 3.x: fixed 1.5
    and 0.5). Is ggplot2 >= 4 the target on every machine, Windows included? Correct plotnine's title, subtitle,
    caption and x-axis-title margins on every plot (section 3), not only in `plot_cfa_gg`?
- Your decisions (24/12 evening):
  - R's `message()` comes out two ways in pwf: `glm_correlation.py` shows psych's messages as Python warnings
    (since before 24/12 for "had no variance" and "some correlations are missing"; now also "A cell entry of 0
    was replaced" and the polycor/ML/std.err notes), while `_efa.py`, `_factor_scores.py` and
    `glm_reliability.py` write them as a line on stderr (three copies of `_r_message`). One convention, with
    one helper in `_rcompat`? `report_factorial_anova` gives none of car's and emmeans' messages yet (0d).
  - The Python names of psych's dotted options: `global_`, `na_rm`, `std_err`, `max_cat`, and `ML` kept;
    polytab's `tau.row`/`tau.col` as `tau_row`/`tau_col`. OK?
  - `_rcompat.r_optimize`: give R's "Inf replaced by maximum positive value" (68 times in some tetrachoric
    runs)? It would change the warnings of the other modules that use it.
  - `c_bind`: when padding makes an integer column float (R keeps integers with NA), return pandas' nullable
    Int64? No pwf function does that now (integer columns with NA become float everywhere).
  - `report_logistic` finds the weights' variable name through statsmodels' private attributes
    (`_has_var_weights`, `_var_weights_name`, with defaults) and writes "weights" when no variable holds the
    array: acceptable?
  - An lm with a column collinear only up to noise: refit the lm way (dqrdc2's kept columns) in
    `report_regression` and `lm_diagnostics`, so the influence measures match R (0c)?
  - `fa(rotate = "targetQ", n_rotations = 1)` without a usable Target now falls back on Promax with psych's
    warning (before: "needs a Target"); one line of `test_gparotation.py`'s
    `test_target_rotations_need_a_target` now expects that, and "needs a Target" is checked with targetT. OK?
  - `tag_pos`: translate Java regex syntax in a model's `alphaNumericPattern` (and refuse Python-only syntax),
    or keep Python's re with the clear error (0d)?
  - Silence the warnings pwf gives and R does not (`outlier_summary`'s numpy warnings; statsmodels'
    omni_normtest warning in `report_regression` with fewer than 8 cases), so the suite passes under `-W
    error` (0d)?
  - The candidate-search test: keep its 13-17 s std_lv case in the default suite (the latmeans case alone
    reaches both functions in about 1 s)? Compare absolute values on its E rows, so a sign flip of the
    solution does not fail it (section 0, item 2)?
  - Help site: ship the R data sets that rwf's examples use (mtcars, ChickWeight, MASS::Boston, psych::bfi,
    HolzingerSwineford1939)? Seed the examples where rwf sets none, so pages do not change at every rebuild?
    Add R's expected output to the 196 examples without it, so a doctest run of `src/` passes? Stop
    `show_undrawn_plots` drawing ggplots an example only assigns? Empty `docs/` before each build (section 6)?

## 0a. Help site (24/12 night)

- [ ] GitHub Pages is off for pwf, so the README's link <https://sedzinfo.github.io/pwf/> gives a 404: turn it
  on (Settings, Pages, "Deploy from a branch", main, `/docs`)? It needs your OK (others see it).
- [ ] Articles: the site has an Articles menu and `site/articles/` since 24/12 night (how an article is written:
  `site/README.md`, "Articles"). `GLM_HLR` is ported (its numbers are rwf's to the printed digit); rwf's other
  22 articles are left, and each needs a line in the Articles menu of `site/_quarto.yml`. Found while
  preparing them: rwf's plot functions print their plots, pwf's return them (`plot_oneway` a dict with
  `plots`), so an article shows them with `.show()`; a chunk's `fig.alt` vector becomes a `#| fig-alt:` list,
  one text per figure; `get_rdataset("CO2")` gives the Mauna Loa series, not R's CO2, and lavaan's
  HolzingerSwineford1939 is not in Rdatasets (use `articles/data/`); `plot_scatterplot` has no loess line
  (0c), so `GLM_LINEAR_REGRESSION`'s alt texts must describe pwf's plots; `GLM_IRT` needs rpy2 and R's mirt.
  The articles reach `docs/` with the next `make site`.
- [ ] The plotnine plots of the reference pages in `docs/` are half as wide as they should be (385 px for 7 in;
  Quarto gives plotnine half the fig-dpi for a retina image). `site/_prelude.py` writes them at full width
  since 24/12 night, which takes a `make site` with `--fresh` (the freeze cache keeps the old images).

## 0. Handoff 21/12 (start here, at home)

On 21/12 the work machine ran many agents in parallel; at about 16:00 they were stopped because the token budget
ran out. What each one did and returned is in `notes/handoff_2026-12-21.md` (agent by agent: reports, verifier
findings, and "STOPPED" where an agent was cut off mid-run, so its edits may be partial).

1. Windows: since 24/12 night the suite passes there (see "start here"). `.gitattributes` keeps the reference
   files byte for byte (`tests/reference/** -text`), and R's long double sums all go through `_ldouble.py`
   (`r_cov`, `_efa`, the linear regression, the kappas, the weighted tables and means). Left:
   - on Linux, `pytest --windows-longdouble` (works with `-n`) should now pass the 47 cases it failed on 24/12
     evening (29 in `test_rng_dwboot.py`, 9 `r_cov`, 5 `corr_test`, 4 `simulate_correlation_from_sample`): run
     it there once;
   - not run on Windows: the IRT tests (rpy2), the openNLPdata test, and the UTF-8 reading of Rscript's output
     with a non-ASCII user folder (0d);
   - speed where the long double is emulated (Windows, arm64): `r_cov` of 10000 x 50 takes about 5 s (the same
     sums in double: 0.1 s), and `report_alpha` with 1000 bootstrap draws on 1000 rows of 10 items about 16 s
     (Linux: about 1.3 s);
   - `_smooth_spline.py` still raises 16 to a power with `np.longdouble` (R: powl), which is a plain double on
     Windows; glibc's x87 powl cannot be copied bit for bit, and no test shows a difference.
2. SEM (`_sem.py`, `glm_sem.py`). Done on 24/12: lavaan's `optim.attempts = 4` (the candidate search runs only
   as a last resort, so ordinary fits are fast again, and the E/N model reaches lavaan's 894.53), the constraint
   verifier's findings, the h29 case, and the verification of higher-order factors, `simulate_data` and
   `simulate_cfa_fit`. Open:
   - multi-group SEM (`_sem._GroupFit` since 24/12 night; `report_cfa` and `plot_cfa` take its fits; since 25/12
     night constraints, definitions and `standardized_solution()` too): what is left is in section 7 of
     `notes/sem_multigroup_design.md` (FIML and ordered data with groups; an explicit `meanstructure = FALSE`;
     lavTestScore and lavTestWald; the last-resort start search; the order of `...` in the call text). Also,
     with or without groups: lavaan fits a definition named like a label (`a := 2*b` next to `a*x2` gives a
     `:=` row labeled a), where pwf stops ("already a label or defined twice"); lavaan stops on `.pN.` labels
     in a definition ("unknown label(s) in variable definition(s)"), where pwf fits it (`d := .p2. - .p3.`
     gives -0.329); a group column of integers with missing values is float in pandas, so its labels are
     1e+05 where R's are 100000 (a nullable Int64 column gives R's); rwf's report_cfa gives lavaan's warning
     about the standardized value of a definition with a shared label 12 times, pwf 10 times;
   - single-group fits: since 25/12 night pwf stops on a sample covariance that is not positive definite,
     falls back to MASS::ginv on an exactly singular information and gives a saturated model chisq 0, as
     lavaan. Left: lavaan's checks of the data (lav_data_full) are not ported, neither the warnings "small
     number of observations (nobs < nvar)", "some observed variables are perfectly correlated", "some observed
     variances are (at least) a factor 1000 times larger than others", "some observed variances are larger
     than 1000000" and "all observed variables are exogenous; model may not be identified", nor the errors
     "some variables have no values (only missings) or no variance" and "some variables have only 1
     observation or no finite variance"; whether the Cholesky of a numerically singular sample covariance fails
     depends on the LAPACK (with x6 = x5 R's fails and lavaan stops, numpy's succeeds and pwf fits); with df <
     0 lavaan's fitMeasures also gives R's "NaNs produced" twice (qchisq), pwf none;
   - the inverse of the information: in the constrained branch `SEMFit._vcov` lacks lavaan's preconditioning
     (z'Iz solved first, with h/d_pre) and its border (h divided by its row norms, where pwf takes
     SVD-orthonormal rows, and a 2*diag(lambda) block for `==`), so fits with nonlinear or inequality
     constraints, and nonsingular constrained fits, keep `_constrained_inverse` (the same with one constraint;
     two or more non-orthogonal constraints in a singular model could differ). FIML keeps
     `_constrained_inverse` too, without lavaan's solve()/ginv rules and warnings; with a singular EM covariance
     (x3 = x1 + x2) lavaan warns "The EM estimated variance-covariance matrix (Sigma) is (near) singular" and
     that the gradient is not (near) zero, and reports converged FALSE, where pwf reports converged True
     (chisq 2345.25 on df 0) with only its own standard-error warning. `_GroupFit` gives the single-group text
     for a sample covariance that is not positive definite (lavaan: "sample covariance matrix in group: %s is
     not positive-definite", after trying a 1e-5 ridge on fixed.x predictors with a warning), and its vcov is
     `_group_inverse`, not lavaan's solve()/ginv with "Could not compute standard errors!";
   - fits where none of lavaan's attempts is usable take about twice as long as before (12 s against 5 s on the
     runaway model with std_lv; 7 s of it is the pure-Python `r_optim_bfgs` in the candidate search);
   - lavaan's `rescale_data` of badly scaled data (x 1e4, x 1e-4) is not ported;
   - lavaan's starting values: a path model without latent variables starts from OLS regressions (pwf: 0), and
     a latent predictor with one indicator from that indicator's variance (pwf: 0.05). No case found on 24/12
     where they change the optimum; lavaan's start for a shared label (the mean of its rows) mattered and is used;
   - when no attempt is usable, lavaan reports its last attempt and pwf the lowest objective (only seen with
     std_lv on the runaway model: chisq 902.910990 in lavaan 0.7.4 on the reference BLAS against pwf's
     902.910031). Since 24/12 evening a test reaches `_candidate_search` and `_consistent_mean_start`
     (`test_unusable_attempts_end_in_the_candidate_search_as_lavaan`; its std_lv case takes 13-17 s, and with
     std_lv the sign of the solution is not identified: with a meanstructure lavaan ends at the mirror image of
     pwf's, the fit equal, so the test's E rows hold only while both take the same path);
   - unidentified and exactly singular fits (fitted since 25/12 night, with lavaan's warnings and NA standard
     errors) stop at another point of the flat ridge than lavaan's nlminb: npar, df, chisq, logl and the fit
     measures are lavaan's, the estimates and standard errors are not (`labels_singular`: a 0.594, se 0.059 in
     lavaan, 0.630 and 0.057 in pwf). The eigenvalue in the check.vcov warning is rounding noise around 0
     (lavaan -3.9e-19 "is smaller than zero", pwf 6.9e-19 "is close to zero"; the test compares the text
     before "(= ");
   - syntax: since 25/12 night one splitter, `_ordinal._lavaan_statements`, reads the statements as lavaan's
     parser does (continued lines, `#` and `!` comments, signed numbers, lavaan's "invalid formula right hand
     side"). lavaan reads and pwf refuses the start-value modifier `?` (`0.8?x2`: free, start 0.8), interaction
     terms (`y ~ x1 + x2:x3`) and a quoted label holding `+` or `*` (`"a+b"*x2`); lavaan folds Unicode
     look-alike characters before it reads (fold_confusables), pwf maps only curly quotes; these errors of
     lav_parse_handle_formule and lav_parse_check_relational are not ported: "Missing or empty left-hand
     side/right-hand side of operator", "left-hand side of the ':=' operator must be a single name.",
     "unexpected operator '%s' in a constraint or definition" (ordinal fits take `f := (a > 0) * b`), "a string
     literal can not be used in a constraint or definition", "Inf can only be used in the lower() and upper()
     modifiers", and the warning "modifier %s specified multiple times, overwritten". A statement joined from
     two lines keeps both spaces (`x2 +  x3`; the readers split on spaces, so nothing changes);
   - an ordinal fit (`fit_tirt`) has no standardized solution, so `check_heywood` there still gives std.all
     with the unstandardized p values (continuous fits have lavaan's standardizedSolution, with the `:=` rows
     since 25/12 night);
   - `simulate_data`: see section 1, and 0d.
3. EFA: stage 1 was verified on 24/12 (176 `fa` runs, 12 `principal` and 4 `report_efa` on new data),
   `compute_parallel_analysis` is exact (`_fa_parallel.py`), and `_gparotation.py` and `_factor_scores.py` are
   hooked into `fa()` (the target, bifactor, biquartimin, cluster and varimin rotations; the tenBerge,
   Anderson, Bartlett, Harman and components scores). Since 24/12 night psych's random starts are ported
   (`_efa.fa_rotations`, from R's random numbers, with psych's errors after the starts are drawn), and
   `principal()` takes psych's rotations, `Target =` and non-whole `nfactors`. Open:
   - biquartimin with random starts: R and pwf keep different starts (6 xfail tests), because its criterion is
     flat and their last bits part after 100 or more iterations; matching R needs GPFoblq to follow R's BLAS and
     LAPACK;
   - `fa()` with raw data uses pandas' corr(), not R's cor(): the infert Heywood case moves by 7e-5 with the
     last bits of the input (see the cov.c decision);
   - since 25/12 night `fa()` takes non-whole and text nfactors, `hyper`, `smc`, `smooth`, `np_obs`, `p`, `use`
     and `cor` ("cor", "spearman", "kendall") as psych's, and `principal()` `hyper`, `missing` and `impute`;
     TargetQ has psych's maxit 1000, and fa.stats its branch for an infinite objective. Left: nfactors
     between 1 and 2 (1.5: psych fits one factor and fails in its rotations, pwf raises NotImplementedError); a
     text nfactors of 1 written otherwise ("01": psych sorts it before "1" and makes factors the number of
     variables; "1.0": psych rotates one column), where pwf keeps factors as given; the other `fa()` and
     `principal()` arguments (section 1);
   - TargetQ unconverged at iteration 1000: on its flat criterion R's and pwf's paths part from rounding (f
     2e-12 apart at iteration 10, 3e-7 at 50), so the loadings at the stop can differ by 0.24 (fm = "pa" with
     an NA Target); the tests leave out the loadings of `targetq_one_start` and `targetq_starts` and mask s;
   - a model singular only by rounding: principal of E1-E5 and E1 again (5 components, varimax) has an
     eigenvalue of -5.5e-17 in R (rcond 7e-32: a warning and objective 0) and -1.6e-15 in pwf (rcond 4.4e-16,
     which R would accept: "NaNs produced" and NaN); the opposite happens with three variables;
   - `null_model` of a smoothed matrix (wide data, a variable given twice) agrees with R to about 2e-7
     relative, the rounding of the eigen decomposition in the log determinant;
   - not ported (older): fa.stats' message "The factor scoring weights matrix is probably singular" when
     prod(R2) < 0 (only rounding gets there; no R case found), and fa()'s line "Likely variables with missing
     values are ..." before its error for missing correlations (`glm_reliability._principal_checks` has it);
   - `test_glm_validity::test_efa_cfa_models`: its R reference and the test leave psych's random starts
     unseeded, so a loading near a rounding boundary can move by 0.01; the tolerance covers it, seeding both
     would remove the cause.
4. Categorical CFA: the fix round was done on 24/12 (the theta `~*~` rows of the modification indices, the order
   of Categoricals, ordered Categoricals detected, GHK factor scores for chains of residual covariances,
   DWLS/ULS/WLSM/ULSM, lavaan's edge rules of rfi, ifi and nfi), and on 24/12 night regressions among latent
   variables, `:=` definitions, lavaan's warnings for factors with 1 or 2 indicators, the call text and the
   locale order of text categories. Open:
   - since 25/12 night: higher-order factors (also with items next to factors), the `==` rows of report_cfa in
     lavaan's order, definitions read as R (dotted names, R's functions, NA standard errors, lavaan's
     complex-step Jacobian) and lav_start_check_cov's other branches;
   - not-identified models: in all six tried, lavaan's solve() goes through, with the warning "The
     variance-covariance matrix of the estimated parameters (vcov) does not appear to be positive definite!"
     and meaningless standard errors, where pwf warns "Could not compute standard errors!" and gives NaN (two
     items; two uncorrelated pairs; theta with a free `x1 ~~ x1`, as in 0d; H =~ F1 + F2 with and without
     std_lv; G =~ H1 + H2); with df 0 it is not known whether lavaan's lav_test_sb warns;
   - definitions: R warns "NaNs produced" for one that comes out NaN (twice in the fit, more in report_cfa),
     pwf does not; a function outside `_R_FUNCTIONS` (`max(a, b)`) fits but stops report_cfa with
     NotImplementedError, where lavaan computes it; `%%` and `%/%`, which lavaan's parser refuses, give a
     Python SyntaxError in parameter_estimates; lavaan's fallback Jacobian (forward differences, h =
     sqrt(eps)) is not copied, and pwf's central differences are about 1e-8 relative apart; with `e := a - c`
     under `a == b == c` R's se is NA (a negative rounding variance), pwf's 1.3e-9;
   - lav_start_check_cov: for a correlation above 1 lavaan also rescales the starting values (pwf only warns);
   - with std_lv the first higher-order loading starts at 1.0 in pwf and 0.7 in lavaan, which matters only on a
     flat ridge such as the std_lv second-order case of `test_cfa_ordinal_higher_order.py` (est compared at
     1e-3, the standard errors at lavaan's estimates);
   - a factor with variance 0 (`F1 ~~ 0*F1; F1 ~~ start(0.1)*F2; x1 ~~ start(0.1)*x4`): estimates and warnings
     match, but R's std.all of `F1 ~1` is NaN (0/0) where pwf gives 0, the modification indices differ (R 38
     rows, pwf 40; F1 ~~ F2 139.8 against 5e-20) and so do lavPredict's factor scores (by up to 4e17);
   - when lavaan's start check turns a fixed `F1 ~~ -0.2*F1` into 1 (section 5), x1's delta residual variance
     is 0: rwf's report_cfa stops in lavPredict ("(residual) variance matrix THETA contains zero elements on
     the diagonal."), pwf's goes on with numpy divide warnings; in theta (`x1 ~~ -0.5*x1; x1 ~~
     start(0.1)*x2`) the fit sits on a ridge (F1 ~~ F1 44.6, se 700): the estimates match at 3e-5, the
     modification indices do not (R 37 rows, pwf 39), because lavaan stops early;
   - in theta lavaan's nlminb stops early, so the tests allow est and se 2e-3, scores 1e-3 and MI 5e-3 relative;
   - `_given_arguments` (the call text) reads Python 3.13's bytecode; its 3.11/3.12 path is untested;
   - the older `cfa_variant_*` references no longer reproduce byte for byte (1.2e-7 relative at most).
5. Help site: quartodoc + Quarto sources in `site/`, built into `docs/`. Rebuilt on 24/12 evening from the
   merged code, every page run (`make site`): all examples run, no page has a Traceback, an error cell or a
   griffe "Failed to get" warning, and the 16 dataset pages are there. GitHub Pages for `docs/` has to be
   switched on in the repository settings. Open:
   - Quarto never deletes from `docs/`, so files of old builds stay (section 6; decision);
   - 196 docstrings show output without expected-output lines, so `pytest --doctest-modules src/` reports them
     (the site drops expected output; decision);
   - examples without a seed (rwf sets none in `plot_cfa_gg`, `report_cfa`, `simulate_cfa_fit`, `k_fold`) change
     their pages at every full rebuild (decision);
   - `show_undrawn_plots()` in `site/_prelude.py` also draws a ggplot that an example only assigns
     (`plot_duplicate_y_axis`' p1); R would not print it (decision);
   - rwf's examples use R data sets that pwf does not ship (mtcars, ChickWeight, MASS::Boston, psych::bfi,
     HolzingerSwineford1939); pwf's use df_ocean, df_co2 or df_insurance instead, and say so (decision);
   - on pages whose stderr interleaves with figures (`plot_irt_onefactor`) or whose figure count varies
     (`simulate_cfa_fit`), the figure numbers change between builds.
6. Duplicates to merge: `_rcompat.r_mixedsort_key` (fixed 21/12 for signs, decimals and exponents, 300 R cases in
   `tests/test_rcompat_mixedsort.py`) and `functions_train_test._gtools_mixedorder`; the RNG helpers `_r_sample`,
   `_r_cov_pairwise` and `_r_eigen_symmetric` of `functions_generate_data.py` could move into `_r_random.py`.
   `_sem._vmmin` is a thin wrapper of `_rcompat.r_optim_bfgs` since 24/12. R's mean() in long double is
   `_rcompat.r_mean` since 24/12 (with `r_var`, and R's sum() is `r_sum`); older copies could use them:
   `_efa._r_mean` and `glm_reliability._r_mean` (the latter drops NaN first), `glm_reliability._r_sum`,
   `glm_linear_regression._rsum` and the `total` of `functions_train_test._kappa2`.
7. Decisions for the user: a native IRT port (only if wanted); `fm = "minrank"` (needs an SDP solver); the
   unused `not_ported` parameter of `tests/_lavaan_checks.py`; the NLTK extra, `ml_nlp._nltk()` and
   `src/pwf/download_nltk_data.py`, which nothing uses since `tag_pos` is ported; the `graph` extra of
   `pyproject.toml` (networkx, pydot) and its mention in README.md: nothing in pwf imports them since
   `plot_cfa_gg(layout = "spring")` is igraph's `layout_with_fr` (21/12 evening).

## 0b. rwf's GLM_EFA.R work of 2026-12-20 (21/12)

- [ ] `compute_parallel_analysis` with `fm = "minrank"` or `"alpha"` (one factor) stops, as `fa()` does here
  and psych does too for alpha. `minrank` works in psych, not here.

## 0c. Left open by the 24/12 fixes (each confirmed in R)

- Not ported (too large for the review round): `plot_scatterplot`'s loess smoother and its standard-error
  band (stats::loess, span .75, degree 2), and the analytic band of the lm line.
- Last digits:
  - `report_ttests`: means, sds, t, d and Bartlett's K² are exact since 24/12 night; left are p up to 12
    ulp (`_rcompat.r_pt`: scipy's betainc against R's toms708), Bartlett's p up to 5 ulp (erfc against
    pgamma), an interval bound up to 19 ulp (2.3e-15 relative, where t and the quantile cancel) and
    Welch's df up to 2 ulp: R 4.6.2 on Windows computes `x^4` as ((x*x)*x)*x in double (checked bit for
    bit), 1 ulp below the rounded power at times, where Python's `**` rounds correctly (R on Linux
    uses powl: not checked);
  - `report_regression`'s residual measures are about 3e-13*sd off: statsmodels' residuals are not R's QR
    residuals (QR would give 2.5e-14);
  - toms708's `bratio` (R's pbeta) is not ported: `_rcompat.r_pt`, `r_qt`, `r_qf` and `r_pnf` (the ANOVA
    observed power, within 5e-15 of R since 24/12 night) use scipy's betainc, which is up to 9e-16 off
    where R's is exact;
  - pandas `.cov()`/`.corr()` and `np.corrcoef` where R uses cov.c (lines of 24/12 night; in `_efa.py` and
    `_sem.py` the functions since 25/12 night): `_efa._r_cor` and `_efa.principal`,
    `_factor_scores.py:141/230`, `glm_validity.py:354-384`, `glm_reliability.py:125/169/176/309`,
    `glm_efa.py:112`, `glm_lda.py:148`, `_fa_parallel.py:61` (`SEMFit.__init__` and `simulate_data` in
    `_sem.py` follow lavaan's own code);
  - `_ordinal.py`: `pvalue.scaled` and `baseline.pvalue.scaled` use `chi2.sf`, lavaan `1 - pchisq()`;
  - `random_anova`: R fits with LINPACK's QR and pwf with LAPACK's, so the sums of squares agree to about 1e-13
    relative, 7e-11 in a model-comparison SS that cancels, and 2e-9 with a response offset of 1e6 (where R itself
    moves by 7e-10).
- SEM engine: lavaan's post-fit warnings are not emitted; on `efa_cfa_data` rows 1-150 lavaan's nlminb does
  not converge for N's random-intercept model (rwf leaves Model 5 out), while pwf's optimizer does.
- Names and call texts: interaction labels follow patsy, not the formula (`Type:conc` against R's
  `conc:Type`); `_r_spelling` keeps patsy's spaces around `/` (`exp(age / 10)`, R `exp(age/10)`) and writes
  `C(education)` where R writes `factor(education)`; `r_deparse_call` does not break lines inside `c(...)`.
  `compute_aov_es`' call (`glm_one_way_anova._r_formula_call`, R's deparse since 24/12 evening): a second line
  break inside a line that already broke is indented 4 spaces where R uses 8 (formulas over about 120
  characters); numbers are not printed as deparse prints them (10.0 for 10, 1e-3 for 0.001); named arguments
  are not spaced.
- `report_logistic`: a response from outside the data is float in the model frame, where R may keep an
  integer.
- Text: R's regex dialect is not translated (see the decisions); `str_squish` uses Python's `\s`; the
  `clear_text` punctuation table is glibc's (R on Windows may differ); on Python 3.10 `str_proper` maps 40
  code points newer than Unicode 13 differently; `r_collate_key` does not model NFC/NFD ties, ĳ and ſ, or the
  combining Latin letters U+0363-036F.
- Small: `c_bind`'s padding turns integer columns into float (decision); `glm_irt_t.icc_cfa` recycles all
  its arguments at once with one warning, where R recycles and warns per operation (the `_rcompat.r_arith`
  chain of `compute_info_2pl` would fix it); `r_lm_influence` follows lm's pivoting rule (dqrdc2, tol 1e-7)
  without LINPACK's norm downdating, so a column within rounding of the tolerance could be decided
  differently (never seen). Its callers pass statsmodels' residuals: for a column collinear only up to noise
  (between pinv's rcond and 1e-7) R's lm drops it and statsmodels keeps it, so sigma, rstandard, Cook's
  distance and the outlier test differ (up to 25x; decision).
- Untested: scipy 1.12-1.14 (pyproject allows them).

## 0d. Left open on 24/12, afternoon and evening (each confirmed in R)

- `tag_pos` (`_opennlp.py`): since 24/12 evening crafted model files fail as in Java (the manifest read as
  java.util.Properties, Java's checks of its version, component, language and factory, a tag dictionary
  entry with two tokens), with the "damaged model" RuntimeError naming the file. Left: an
  `alphaNumericPattern` in Java-only regex syntax (`\p{Alnum}`, `\x{41}`) works in Java and gives that error
  in pwf, and Python-only syntax (`(?P<x>a)`) works in pwf and fails in Java (decision). A damaged file that
  is still a valid zip is not downloaded again; the message says to delete it. The UTF-8 reading of Rscript's
  output (a Windows user folder with non-ASCII letters) has not run on Windows.
- `_rcompat.r_label` writes an int beyond R's integer range as R's double since 24/12 evening, but two Python
  ints that are one double in R (2^53 and 2^53 + 1) stay two values (`compute_frequencies` gives two rows
  "9007199254740992", R one row of 2); `r_number` still writes every Python int exactly (its callers were not
  checked above 2^31).
- EFA, the optimizer: `fa(cor(bfi), 1, fm = "wls")` differs by 1.5e-5 (pwf moves with a 1e-15 change of the
  input, R does not); `fa(mtcars, 3, fm = "gls")` lands on the other of two optima for raw against matrix
  input (R flips between raw and covariance input too). Long runs where R's own noise grows: biquartimin with
  one start differs by 1e-5 to 2.4e-4 (up to 1.3e-3 in mtcars' oblique.scores weights), the Promax fallback's
  Phi by 3e-7 (3.3e-6 on Windows, and R2 by 3.4e-7 there: `test_efa_methods`' c39). An R2 at psych's .999 cap
  is 1 or .999 by the last bit (the tests accept both). For the infert Heywood case see section 0, item 3.
- `simulate_cfa_fit` leaves about 44 figures open (matplotlib warns "More than 20 figures", and the site shows
  them under the cell; see the decision on drawing its plots).
- `_rcompat.r_data_matrix` (R's data.matrix(), since 24/12 night for `report_xgboost` and `k_fold`) turns a
  datetime column into the codes of its text, where R gives days (Date) or seconds (POSIXct) since 1970; pandas
  does not tell the two apart. An all-missing object column as the only predictor of `k_fold` runs in pwf,
  while R fails in xgb.DMatrix for a character column and runs for a logical one.
- `report_factorial_anova` (ez's warnings, R's type values and the call text since 24/12 night):
  - type texts that are R expressions ("2+1", "(3)", "c(2)") are evaluated by R and are a missing object in
    pwf; R's parser warnings for hexadecimal constants with L and a fraction ("0x1.8L") are not ported; type 1
    with diff on a within covariate and one participant per between cell gives "residual sum of squares is 0"
    where car may say "residual df = 0" first (none of these run in R yet);
  - the call text writes values where R writes the expressions as typed (`df=..1`,
    `file=file.path(out,file)`), and a list of one as `within=W1` where R writes `within=c(W1)`;
  - car's "Coefficient covariances computed by hccm()" (once per dv on between-only designs) and emmeans'
    "NOTE: Results may be misleading due to involvement in interactions" are not printed (see the message
    decision); Python shows a repeated warning once per code location, R every time.
- `report_logistic` (R's quasi family since 24/12 night):
  - quasi with a variance other than "constant" cannot be asked for: a Poisson fit with scale = "X2" is read
    as quasipoisson, where R names `quasi(link = "log", variance = "mu")` "quasi" (its coefficients differ from
    quasipoisson's in the 9th digit, from other starting values);
  - `model_summary` and the log's "Model Summary" are statsmodels' summary, not R's summary.glm (no
    "Dispersion parameter ..." and "AIC: NA" lines), for every family;
  - summary.glm's warning "observations with zero weight not used for calculating dispersion" is not given
    (R gives it at summary(), car::vif's vcov() and rstandard(): 3 times before rwf stops on prior weights of
    0 with an estimated dispersion, and on a full-rank fit whose working weights underflow to 0);
  - glm.fit's warnings ("step size truncated ...", "algorithm stopped at boundary value", "fitted
    probabilities numerically 0 or 1 occurred", "non-integer #successes") come from fitting, which statsmodels
    does in pwf: `report_logistic` refits as glm.fit (`_r_glm`, its errors included) but gives none of them;
  - `_r_glm`'s `_r_pivot` takes the norms left from numpy's QR, not dqrdc2's downdated ones, so a column within
    rounding of glm.fit's tolerance (1e-11) could be kept where R drops it (never seen); a runaway fit such as
    `quasi(link = "inverse")` with y in {-1, 1, 2} reaches other magnitudes than R's (2.5e16 against 5e19),
    with the same rank and the same stop.
- `simulate_data` (lavaan's skewness, kurtosis, empirical, ov.var, standardized and thresholds since 24/12
  night): skewed or kurtotic data agree with R to about 2.5e-8, not to the last bit (lavaan's nlminb stops
  near the Fleishman root; it would need a port of nlminb); `empirical` relies on numpy's dgesdd giving R's
  singular-vector signs (true in all 124 cases on Windows, unproven on other LAPACK builds such as CI's); an
  `ov_var` shorter than the number of observed variables: lavaan makes the same data every time, from start
  values for the missing ones (x3's loading 0.7 and residual variance 1 in `F =~ 1*x1 + 0.8*x2 + 0.6*x3` with
  ov.var c(4, 9): Sigma [[8, 4.8, 1.4], [4.8, 14.76, 1.68], [1.4, 1.68, 1.49]]), where pwf raises a
  ValueError (a port needs lavaan's start values for the NA parameters); `mass = TRUE` (since 25/12 night)
  equals R's data to the last digit only where `_reference_lapack()` finds the reference LAPACK (Linux, as on
  CI): on Windows the normal draws matched up to the eigenvector signs, and the nonnormal case was skipped.
- Ordinal `cfa()` with `parameterization = "theta"` and a free residual variance of an ordered indicator
  (`x1 ~~ x1`, not identified in one group): lavaan 0.7.4 inverts its information and gives standard errors
  (x1 ~~ x1: est 2.612, se 3.746 on `cfa_scale_data`), warning only "could not invert information matrix
  needed for robust test statistic"; pwf gives NaN standard errors and warns "Could not compute standard
  errors!" too. Both give the "scale" warning of fitMeasures and NA robust measures (since 24/12 night).
- `tetrachoric` and `polychoric`: R's optimize() warning "Inf replaced by maximum positive value" (68 times
  with a constant item and `delete = FALSE`) is not given (decision).
- Warnings pwf gives and R does not, so these 3 tests fail under `-W error`, on Linux and on Windows
  (decision): `outlier_summary` with
  sd 0, all-NaN input or one non-NA value (numpy's "invalid value encountered in divide", "Mean of empty
  slice", "Degrees of freedom <= 0 for slice"); `report_regression` on fewer than 8 cases (statsmodels'
  "omni_normtest is not valid" from `fit.summary()`). `report_regression` on an aliased model also gives
  statsmodels' SingularMatrixWarning (R's lm is silent, rwf stops); its test filters it, as
  `test_rng_dwboot.py` does.

## 1. Options rwf offers that pwf refuses (pwf raises NotImplementedError)

rwf passes these on to psych, lavaan or ez, so an R user can use them; pwf stops with a message.

- [ ] **EFA methods still refused**: `fm = "minrank"` (psych needs the Rcsdp solver for it), and psych's
  placeholders `specialT` and `specialQ`. Arguments (checked against psych 2.6.9's formals, `_FA_FORMALS` and
  `_PRINCIPAL_FORMALS`): `fa()`'s `n.iter` above 1 (bootstrapped intervals), `covar`, `symmetric`, `correct`
  and `weight`, and `cor` other than "cor", "spearman" and "kendall" ("cov", "tet", "poly", "mixed", "Yule",
  ...); `principal()`'s `covar`, `use`, `cor`, `correct` and `weight`.
- [ ] **Multi-group SEM**: FIML (`missing = "ml"`) and ordered data with groups (section 7 of
  `notes/sem_multigroup_design.md`; the steps of a FIML port are in the fourth round of
  `notes/handoff_2026-12-24.md`).
- [ ] **Categorical CFA**: regressions on observed covariates (lavaan's conditional.x), ordered next to
  continuous indicators (what a port needs: the fourth round of `notes/handoff_2026-12-24.md`), inequality
  constraints (`a < 0.5` and `a > b` stop with "cannot read the model statement", so report_cfa has no `<` or
  `>` rows for ordinal fits), `estimator = "WLS"` (see the decisions), and `missing = "pairwise"` or
  `"available.cases"`.
- [ ] **`report_alpha`**: rwf passes any psych::alpha argument through `...`; pwf takes only `check_keys` (since
  24/12), so keys, impute, delete, use, warnings, n.obs, discrete, max, na.rm and title raise a TypeError (see
  the decisions).
- [ ] **FIML fit measures**: with `missing = "ml"` the classic GFI family (`gfi_lisrel`, `agfi_lisrel`, `pgfi`)
  and lavaan's robust ("FIML corrected") CFI, TLI and RMSEA come out missing. CRMR and `gfi` match since 23/11.
  - Close to lavaan's GFI-LISREL: the per-pattern sum of the h1 expected information at the model's Sigma
    (1.3e-5 off); lavaan's FIML weight differs in a detail not found yet. The ordinal engine's GFI family, CN and MFI are missing too.
- [ ] **`weight` in `report_choric_serial()` with `type = "polyserial"` or `"biserial"`**: since psych 2.6.9
  `psych::polyserial()` and `psych::biserial()` take `weight`, and rwf passes it on; pwf's `polyserial()` and
  `biserial()` take no `weight` and raise a TypeError. psych 2.6.9 does not use the weight yet (the results
  are unweighted), so port it once psych does.
- [ ] **`random_anova()`** (fixed factors, unbalanced data and nesting are ported since 24/12 night): formula
  syntax other than `+`, `*`, `/`, `:`, parentheses and `r()` (`- 1`, `+ 0`, `%in%`, `^`, numbers, backquoted
  names); mixlm::lm's REML, contrasts, weights, subset and na.action; continuous variables (mixlm stops);
  formulas without `r()` (mixlm returns car's table, pwf raises ValueError); mixlm::Anova's exp.mean.sq,
  err.terms and errors, and types I and II (rwf passes "III").

## 2. Stand-ins that could become exact ports

- [ ] **IRT (`report_irt`, `plot_irt_onefactor`)**
  - These still run R's mirt through rpy2, so they need R, mirt and rpy2. They match rwf exactly.
  - A native port would be a large job (mirt's EM estimation, M2, Q3, item fit). It was left out on purpose
    earlier; start only if wanted.
  - Running these tests on Windows: install rpy2 into a separate folder with `pip install --target`, set
    `PYTHONPATH` to it, set `R_HOME`, set `RPY2_CFFI_MODE=ABI`, and put R's `bin/x64` on PATH.

## 3. Graphics

ggplot2's point and line sizes, theme_bw's lines and colors and `plot_cfa_gg`'s whitespace match R since 24/12.

- [ ] plotnine scales the point margins of every plot's title, subtitle, caption and x-axis title by W/H
  (x1.33 at the default 6.4 x 4.8 in), so titled plots on wide figures have extra space above the panel. Only
  `plot_cfa_gg` is corrected (see the decisions).
- [ ] `plot_cfa_gg`: the title's glyphs are about 7.5% wider than R's (the font), which shows only when the
  title is wider than the panel; `p.draw()` followed by `p.save()` gives a broken layout (plotnine keeps state
  on the plot; repeated `save()` calls are fine).

## 4. Known differences that stay (accepted, documented in the code)

- Random numbers: pwf draws R's own numbers (`src/pwf/_r_random.py`; `pwf.set_seed(s)` is `set.seed(s)`), so
  after the same seed the `generate_*` functions, `generate_missing`, `k_fold`, `k_sample`, the bootstraps of
  `report_alpha`, `compute_kruskal_wallis_test` and `compute_friedman_test`, `report_regression`'s
  Durbin-Watson bootstrap, `plot_cfa_gg(layout = "spring")`, `simulate_data`, `simulate_cfa_fit` and (since
  24/12) `compute_parallel_analysis` equal rwf's. What still differs:
  - `compute_parallel_analysis` equals rwf run with `options(mc.cores = 1)`; R's default mc.cores 2 gives other
    numbers (see the decisions). With fm = "wls", "old.min" or "gls" on small samples R itself moves up to
    1.4e-3 between BLAS builds (the ML gradient on these objectives), so the tests use a tolerance;
  - `simulate_correlation_from_sample` (MASS::mvrnorm) equals R only when both use the reference LAPACK, because
    the signs of the eigenvectors change the numbers (R itself changes with OpenBLAS or MKL);
  - `report_alpha` with mc.cores > 1: psych's `mclapply` streams are not ported (rwf's own example sets
    `options(mc.cores = 1)` for a reproducible run; `_fa_parallel.parallel_values` has the stream schedule).
- `psych::fa` rotates from 20 starts (the identity and 19 random ones) and keeps the one with most loadings
  below .15, so rwf's result changes from run to run unless a seed is set. Since 24/12 night pwf draws the same
  starts from R's random numbers (`_efa.fa_rotations`): after `pwf.set_seed(s)` it keeps psych's start, labels
  included, except for biquartimin (0, item 3). Older tests still compare loadings by position.
- `fm = "ols"`: psych leaves the factor columns unnamed. pwf calls them X1, X2, ..., as rwf's tables show
  them. With one factor, rwf's `model_loadings` shows a long name built from its own code instead.
- psych's alpha factoring (`fm = "alpha"`) with one factor fails ("non-conformable arguments") in most cases,
  and when it runs its loadings are not scaled. This is psych's `diag()` of a single number. pwf copies both.
  The old note "unless the first eigenvalue is between 1 and 4" is wrong: on 24/12 it also failed with first
  eigenvalues of 1.2 to 3.6, so the condition is on another matrix.
- References for `fm = "wls"`, `"gls"`, `"minchi"` and `"old.min"` must come from R on the reference BLAS
  (Windows, or Linux with `LD_PRELOAD` of libblas.so.3 and liblapack.so.3). psych optimizes these with the
  ML gradient, so some fits are ill-conditioned: R on OpenBLAS moves 3.4e-4 on one of the test models.
- `report_hlr` drops the slope model when its random effects are perfectly correlated. rwf drops it when
  nlme stops at its iteration limit. The two agree on 252 of 300 test data sets.
- Diagnostic panels with tied leverages: R's last-bit noise in the QR reorders the ties.
- `report_alpha` on singular correlation matrices: 11 of 200 random cases differ in LAPACK's last bits (R's
  dsyevr and dgesdd against scipy's builds): the "not positive definite", "NaNs produced" and singular-model
  warnings, G6, smc's r_cor, and a Kaiser count at an eigenvalue of exactly 1. R itself changes between BLAS
  builds there.
- `targetQ` with a target of 1s and NA elsewhere does not converge in R or in pwf ("Convergence not obtained in
  GPFoblq"), and it is chaotic: R moves by 0.2 between BLAS builds after 200 iterations.
- Categorical CFA: lavaan's pbivnorm gives NaN for extreme residual correlations and lavaan floors the
  probability at eps; pwf's value is the true one, so the factor scores differ there (see the decisions).
- SEM: lavaan's nlminb stops early on some fits where pwf goes on. `eq_s20` (equal intercepts, data shifted by
  20) ends at chisq 148.44 in lavaan and at 94.40 in pwf and in R's own BFGS; non-linear equalities hold to 7e-7
  in lavaan, so estimates on a flat likelihood differ by up to 3e-4; a shared label's two loadings 3e-7 apart
  give lavaan a p value for one and NA for the other (pwf: NA for both); the se of a `:=` difference with no
  variance is NA or 0 from a 1e-18 residue; std.all can differ by 5e-6 and print differently at a rounding
  boundary.
- `decompose_datetime`: rows that don't line up (midnight values mixed with times, fractional seconds in only
  some values) and numbers or text with `format = ""` (R 4.6 then uses today's date) give shifted columns,
  errors or garbage in rwf; pwf keeps its own result (module notes).
- `plot_scatterplot` uses seaborn's jointplot instead of ggMarginal, so it has no point-count legend, and its
  point and line sizes do not follow ggplot2.
  `plot_multiplot` pastes its plots as images.
- `plot_confusion`'s x axis is at the bottom, because plotnine can't put an axis on top.
- `report_xgboost`: a Python Booster doesn't keep the training parameters and call that R keeps, so pass them.
- Excel files: A1, empty cells, Inf (#NUM!) and openxlsx's column widths match since 24/12 (openxlsx 4.2.9
  makes the columns of a workbook's first styled sheet about 17% wider; pwf copies that). What differs: a float
  NaN is an empty cell where rwf writes #NUM! (see the decisions); #NUM! is a formula cell with a cached #NUM!
  value; the widths of a later sheet with more distinct styles than all earlier sheets together are not
  modelled.
- Console output keeps Python's print, not R's. For example, `output_separator` prints `TEXT` where R
  prints `[1] "TEXT"`. `report_cfa`'s log has pwf's own summary, not lavaan's `summary()`.
- `str_trim_df` does not copy rwf's broken cases (see section 5).
- `rank3_to_triplets` returns NaN where rwf stops on NA or on a missing pattern (documented).
- `compute_wilcoxon_effect_size` does not take wilcox.test's conf.level, tol.root and digits.rank: they do not
  change the p value the effect size uses.
- `report_irt`'s `m2` argument is pwf's own (default True); see the 24/12 decisions.
- `polychoric`'s x/y form with a y that does not start at 1 (psych's bug, section 5): R's rho there depends on
  rounding residues of about 5e-17 in psych's polyBinBvn, so pwf matches tau and tauy but not rho.
- `report_choric_serial`'s call text: R shows a variable holding a scalar, `F`/`T` or an expression such as
  `0.1 + 0.2` as `..N`; pwf sees only the value and shows it.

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
- `write_txt(file = ...)`: `sink(append = TRUE)` goes to a `file()` connection that is not open, so
  each call truncates `<file>.log` and echoes only its own output; the roxygen says the log grows.
  Fix in rwf: `file(paste0(file, ".log"), open = "a")`; pwf copies the truncation for now.
- `str_split`:
  - strings that split into different numbers of parts shift the rows, with only a warning;
  - a one-part split gets the column name
    "matrix.unlist.str_split...byrow...TRUE..ncol...length.str_split..1....".
- `k_sample`:
  - folds of 1 or 2 rows fail;
  - in a fold of one row j, `sample(j)` takes rows 1..j. pwf does not copy this one.
- `report_irt`'s Q3 sheet shows #NUM! (Inf) for the last item's column minimum and maximum.
- `report_xgboost` with a multi-class gblinear model stops ("factor level [4] is duplicated": xgb.importance
  names each feature once per class); pwf raises the same error since 24/12.
- `report_logistic` stops with "arguments imply differing number of rows" on a glm with prior weights of 0
  (the effects and influence measures leave those rows out: 248 against 246) or with an aliased coefficient
  (summary()'s table has a row per estimated coefficient, coef() one per column: 3 against 4). pwf copies both
  stops (`glm_report_stops`).
- Found 24/12 (pwf copies them):
  - `str_count`: base R's gregexpr steps one byte after an empty match, so `str_count("αβ", "")` is 4 and
    `str_count("Αθήνα.Πάτρα.Χανιά", "")` is 32 (stringr counts characters: 2 for "αβ"); a lookbehind at an empty
    match inside a multi-byte character differs too. rwf's help says it counts as stringr does.
  - `str_count` and `str_split_fixed` use perl = TRUE without `(*UCP)`, so `\b`, `\w` and `\d` are ASCII-only
    (rwf already has a skipped test for it).
  - `str_split_fixed`: n in [0, 1) and n < 0 stop with cryptic messages ("argument must be coercible to
    non-negative integer", "invalid 'length' argument"); a fractional n is truncated without a warning.
  - `dummy_arrange`: `character(0)` stops ("argument is of length zero": `1:nrow(result)` runs once); "NaN"
    pieces are dropped; a piece of only tabs or newlines stops ('column name "" cannot match any column').
  - `decompose_datetime`: a missing value gives YEAR "", the other parts "  ", FULL_DATE "-  -  " and FULL_TIME
    "  :  " instead of NA; all-NA or empty input stops ("invalid 'times' argument"); rows that don't line up
    shift or fail (`c(d2, d2 + 0.5)` gives YEAR "5" and FULL_DATE "5-2026-01").
  - `tag_pos`: after a character above U+FFFF (an emoji), rJava/OpenNLP return UTF-16 offsets that NLP uses as
    R character positions, so words shift, words that end past nchar(s) get no tag, and sprintf() recycles the
    tags (`tag_pos("\U{1F600}")` gives "\U{1F600}/NN /NN") or stops ("arguments cannot be recycled to the same
    length"). 109 of the 233 texts of `tag_pos_more.csv` fail in rwf this way. Fix: convert the offsets to R's
    character positions (then update pwf and regenerate `tag_pos_more.csv`).
  - `report_alpha` stops with "'V' is not a square numeric matrix" when the data have as many respondents as
    items and are symmetric (psych's isCovariance() takes them for a covariance matrix, and cov2cor() refuses
    them). Fix: stop with a clear message when `nrow == ncol` and `isSymmetric()`.
  - `report_alpha`'s item statistics (psych::responseFrequency) give wrong proportions and a negative "miss"
    when item values differ beyond 15 significant digits (decimal items, or decimals reversed with the
    empirical min and max), because table() merges them at as.character()'s 15 digits. Fix: round the items
    first, or leave out response.freq for items that are not integers.
  - `simulate_cfa_fit` runs `future::plan(multisession, workers = parallel::detectCores())`: one R worker per
    core, also on a shared machine, and R's generator afterwards depends on the number of cores.
- Found 24/12 evening (pwf copies them):
  - `call_to_string` joins deparse()'s lines (cut at 60 characters) with toString()'s ", ", so a longer call
    gets a double comma: `report_logistic` of `glm(case ~ education + stratum, family = binomial, data =
    infert)` gives "glm(formula=case~education+stratum,family=binomial,,data=infert)".
  - `excel_confusion_matrix` on a one-row or one-column frame: `conditionalFormatting(rows = 1:(nrow(df) -
    1))` is c(1, 0), so openxlsx writes an invalid range (sqref "A0:C1"; one column "1:A3"). pwf writes no
    conditional format there (xlsxwriter cannot write row 0).
  - `report_factorial_anova` pastes `type` unquoted into the ez call it parses, so `type = "III"` fails
    ("object 'III' not found") though car accepts "III", "NA" and "NaN" stop with "missing value where
    TRUE/FALSE needed", "NULL" with "argument is of length zero" (or car's match.arg on a balanced
    between-only design), "0x3" counts as 3 and "1i" is a complex number; and ez silently uses type 3 for any
    type but 1 on a within-only design, while the sheet title shows the type given (4, 2.5).
  - psych 2.6.9, which `report_choric_serial` passes on to: `polychoric`'s x/y form sizes y's thresholds by
    x's categories and tabulates y over ymax - ymin + 1 bins, so a y that starts above 1 loses its top
    categories (last threshold Inf); `tetrachoric`'s x/y form calls tetrac without i, so any empty cell
    stops with 'argument "i" is missing, with no default'.
- Found 24/12 night (pwf copies them):
  - `k_fold` and `k_sample` call `xgb.DMatrix(data = data.matrix(train[, predictors]))` without `drop =
    FALSE`, so one text or factor predictor stops ("'data' has class 'character' and length 20 ...") and a
    one-row training set makes xgboost read the text as a file name ("URI parameter `format` is required");
    rwf `TODO.md` has the fix (`train[, predictors, drop = FALSE]`).
  - ez 4.5-0, which `report_factorial_anova` calls: two of its warnings have typos, copied word for word:
    'Covariate"DV3" is numeric and will therefore be fit to a linear effect.' (no space) and '"W1" has only
    one level."' (a stray quote). Its ANCOVA neither leaves out nor names a missing covariate value, or a cell
    whose mean of the dependent variable is missing: R stops in `temp$fitted = fitted(fit)` with "replacement
    has 35 rows, data has 36" (lm left the point out), or in lm with "0 (non-NA) cases" for a numeric
    covariate (centered with `mean()` without `na.rm`), sometimes after "contrasts dropped from factor ezCov
    due to missing levels" (`factorial_missing_covariates`).
  - psych 2.6.9: tetra.mat writes a blank line on stdout (`cat("\n")`) after every tetrachoric matrix of
    items, so `report_choric_serial(type = "tetrachoric")` prints it; `principal` takes `scores = "TRUE"` or
    `"T"` in its first test and then stops at `scores && raw` ("invalid 'x' type in 'x && y'"), and `scores =
    NA` runs for a correlation matrix.
  - lavaan 0.7-4, under `simulate_data`: skewness or kurtosis with one observed variable stops with
    "subscript out of bounds" (lav_data_valemaurelli1983's `1:(nvar - 1L)` runs j = 1, 0); `ov.var` with an
    ordered variable rescales its loading, but the delta parameterization then fixes its variance at 1, so its
    residual variance turns negative and lav_mvrnorm warns that sigma is not positive semidefinite. With
    `standardized = TRUE` and several groups, lav_data_simulate_sl gives every group the first group's
    (residual) variances of the observed variables but the exogenous predictors and of the latent outcomes
    (`lav$ustart[idx_in_lav] <- vals` keeps the first of the groups' values, with R's "number of items to
    replace is not a multiple of replacement length" for each row; `sem_simdata_groups_*`).
- Found 24/12 night by the four areas (pwf copies them):
  - psych 2.6.9's faRotations: its tie-break takes positions within the tied starts as start numbers (it keeps
    start 1 where starts 7, 12, 14, 16, 19 and 20 tie); it draws n.rotations x k^2 normals for every rotation,
    those that use no start included, and before its errors; its loop calls the oblique rotations and its last
    call the Target ones without `...`, so targetQ falls back on Promax at every start (21 warnings), and
    targetT, TargetT and targetQ are never rotated with n.rotations > 1. After a failed targetQ, fa keeps the
    unrotated loadings with the loop's Promax Phi, which can make det(solve(model, r)) negative: fa.stats
    warns "NaNs produced" and gives no RMSEA, BIC or SABIC (mtcars, Thurstone, Bechtoldt.1);
  - psych 2.6.9's principal: `rotate == "varimax" | rotate == "varimax"` (a typo) leaves "Varimax" unrotated,
    TargetQ is in neither of its lists, it calls faRotations without `...` (no Target arrives: targetT and
    TargetT stop after drawing the starts), bifactor and biquartimin stop with 2 components ("non-numeric
    matrix extent"), and a Target given to equamax, varimin, bifactor, biquartimin, cluster or promax stops
    ("unused argument");
  - mixlm 1.4.3 and car, under `random_anova`: with aliased coefficients car's lm2glm refits without
    contrasts, so the type III sums of squares come from contr.treatment, not mixlm's contr.sum, and depend on
    the baseline level; AnovaMix's coefficients are N / prod(number of levels), empty cells counted (a factor
    nested with its own labels gets twice its component), and its table then has car's "F values" column next
    to its own "F value"; p = 1 - pf() is 0 below about 1e-16; random.worker recycles in cbind() (R's
    "number of rows of result is not a multiple of vector length"), and reads the positions of the `r()` terms
    in the labels without `r()`, so a factor written with and without `r()` makes another term random or stops
    with "subscript out of bounds";
  - rwf's report_cfa on a multi-group fit: `predict` names the data columns V1..Vp and has no group column, and
    `sample_covariance` puts the groups side by side (X1..Xp, X1.1, ...) without labels. Not copied: lavaan
    0.7-4's "Unknown argument add.class" warnings, and the "Skipping ..._parameters_with_equality_constraints"
    message on a fit without labels;
  - lavaan 0.7-4: with `group.equal = c("loadings", "intercepts")` on a second-order model it frees the means of
    every latent variable in groups 2..G, which are not identified together; it fits with a vcov warning and an
    arbitrary split of the latent means.
- Found 25/12 night by the four areas (pwf copies them, unless said):
  - lavaan 0.7-4's constraints: a bound is simple only for a label written alone (lav_parse_final_operations
    looks it up in the flat table, where `c(...)` labels are not), so with groups `a2 < 0.5` on
    `c(a1, a2)*x2` stays an inequality row and the loading gets se 0, while `a < 0.5` on `a*x2` becomes a box
    bound and keeps its se (0.097); the standardized value of a definition that uses a label shared by several
    rows takes the first row's value, with a warning in parameterEstimates and standardizedSolution;
    lav_partable_check_std_def matches labels with a `\b` regex, so `d := a.1 * 2` is flagged for a shared
    label `a`; a definition may have a label's name (`a := 2*b` next to `a*x2`; not copied: pwf stops,
    section 0, item 2);
  - lavaan 0.7-4's definitions: when R can evaluate every function for complex numbers and one definition
    returns a complex value, the delta-method standard errors come from a complex step
    (lav_func_jacobian_complex), where abs() has the derivative 0 (`f := abs(a)` gets se 0 next to `g := 2*b`,
    0.131 alone); def.function ends with `out[is.na(out)] <- Inf`, so a definition that comes out NaN
    (`f := sqrt(a - 2)`), and any built on it, is reported as est Inf, z Inf and p value 0;
  - lavaan 0.7-4's lav_start_check_cov: for two variances with starting values of opposite signs (a NaN
    correlation) it sets both variances to 1 and the covariance to 0, fixed ones too, so the model changes
    silently (`F1 ~~ -0.2*F1; F1 ~~ start(0.1)*F2` is fitted with F1 ~~ F1 = 1);
  - lavaan 0.7-4's parser: a continuation line that starts with a signed number (`"F =~ x1 + x2\n+0.6*x3"`)
    is a new statement and fails ("formula without valid operator"), because `+0.6` is read as a number;
    with a space (`+ 0.6*x3`) the statement goes on. Not copied: an unclosed quote runs to the end of the line
    and becomes a variable name (`F =~ x1 + "a*x2 + x3` has an indicator `a*x2 + x3 `), where pwf stops;
  - lavaan 0.7-4's simulateData: an `ov.var` shorter than the number of observed variables gives no error or
    warning; the variables without a value get NA in lav_unstandardize_ov, and their parameters take start
    values (not copied: pwf raises a ValueError; 0d);
  - psych 2.6.9's fa compares a text nfactors as text: `"2" <= "10"` is FALSE, so `fa(r, nfactors = "2")`
    with 10 variables says "too many factors requested for this number of variables to use SMC for
    communality estimates, 1s are used instead" and pa starts from 1s; `nfactors = "02"` fits 2 factors and
    stops at `colnames(loadings) <- "MR1"` ("length of 'dimnames' [2] not equal to array extent"); `"01"`
    returns factors = the number of variables (not copied; section 0, item 3). nfactors is not checked to be
    whole: 2.5 fits 2 factors but reports 2.5 and uses it in FAfn's objective constant, and 1.5 fails in the
    rotations (pwf raises NotImplementedError);
  - psych 2.6.9's fa.stats says "The determinant of the smoothed correlation was zero" even with smooth =
    FALSE; fa() and principal() never use their `residuals` argument, nor principal() its `method` (pwf takes
    them and ignores them the same way).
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
  - `report_regression` stops on an aliased coefficient; pwf runs (both stop on weights). With an aliased
    coefficient statsmodels gives pseudo-inverse estimates where R's `lm` gives NA: match `lm` when rwf is fixed.
  - `str_trim_df`, which turns numbers into text and NA into "NA", drops the columns of an all-numeric data
    frame, and garbles long text.
  - `str_replace_all` with a one-element named vector stops (`length(pattern) > 1` sends it to the
    unnamed branch: 'argument "replacement" is missing'); pwf's one-element dict works.
  - `compute_item_checks()` and `report_efa()` stop on every `psych::fa(fm = "ols")` model ("arguments imply
    differing number of rows: 0, 6"), because psych leaves the factor columns of ols loadings unnamed and
    `colnames(loadings)[primary]` is NULL. pwf names them X1, X2, ... and runs (rwf `TODO.md`, 21/12).

## 6. Housekeeping

- [ ] Stale files in `docs/` that no build rewrites (Quarto never deletes from its output folder), kept
  (delete?): `docs/reference/proportion_accurate.html` (the old name of `compute_proportion_accurate`, linked
  from nowhere), `docs/site_libs/bootstrap/bootstrap-54506147822e3a19868e3671abd6919c.min.css` and
  `docs/site_libs/quarto-html/quarto-syntax-highlighting-2f5df379a58b258e96c21c0638c20c03.css` (used only by
  that page), and 27 old figures in `docs/reference/*_files/figure-html/`: 25 `cell-4-output-*.png` (the pages
  now use `cell-3-output-*`) and 2 of `simulate_cfa_fit` whose numbers changed. Should `site/build.py` empty
  `docs/` before the final render?
- [ ] `tests/reference/ts_smoothing_data.csv` is an empty file (0 bytes, from commit 7aa5aa5 "todo") that no
  test and no `make_reference.R` section names: delete?
- [ ] Unused since 24/12, kept (delete?): the `except NotImplementedError` fallback around `predict()` in
  `glm_sem.report_cfa` (nothing raises it since the GHK port); `glm_reliability._r_pair` (nothing calls it);
  the `score_adequacy` import in `glm_efa.py`; `tests/reference/sem_pd_start_listwise_parameters.csv` and
  `sem_pd_start_ml_parameters.csv` (no test reads them; `make_reference.R` still writes them). Since 24/12
  night ez's own checks come first in `report_factorial_anova`, so two checks of `glm_one_way_anova._Design`
  ("between-subjects factor ... varies within ..." and "every ... needs a value of ... in every
  within-subjects cell") cannot be reached, nor the fallback of `_difference_scores` without `order` (its
  only caller passes one). Since 24/12 night `_efa._rotate_start` ends with a `raise ValueError("Specified
  rotation not found: ...")` that cannot be reached (`fa_rotations` calls it only for known names; kept as a
  guard).
- [ ] Duplicates since 24/12 night: `_sem._srmr_family` and `_sem._browne_moments` repeat the single-group
  formulas of `SEMFit.fit_measures` and `SEMFit._browne_residual_statistic` (the single-group code was left as
  it was, so its results stay the same; it could call them), and `_GroupFit._group_inverse` partly repeats
  `SEMFit._constrained_inverse`.
- [ ] Old names kept for compatibility:
  - `getfwp` (now `get_fwd`);
  - the module `functions_train_test_full`;
  - the Excel helpers' `writer`/`sheetname`/`comments`/`decimals` arguments (with a DeprecationWarning).
  - Decided 23/11: remove them at the first release.
- [ ] The optional CI job `irt` (R, mirt and rpy2 for the IRT tests, added 21/12) has never run: after the
  next push, check that mirt installs on ubuntu-latest and that the tests pass (since 24/12 night the job
  checks that at least one IRT test ran, not that there are 3).
- [ ] No release or tag yet (`pyproject.toml` says 0.2.0).
- [ ] Data: pwf ships rwf's data sets and their help texts under GPL-3, but most data sets have no license
  that allows it. `admission` (nonprofit use only), `blood_pressure` (informational use only) and the BFI
  item text of `personality` (non-commercial use only) don't fit it, and the Big Five paragraphs in the
  details of `ocean` are Wikipedia's (CC BY-SA). rwf's TODO.md lists them with the options (DATA.R:
  "licenses" and "df_ocean, details"; ENVIRONMENT/DATA.R: Namibia's "NA" and the values that are not data).
  Whatever rwf decides, `src/pwf/data`, `DATASET_DOCS` and `load_dataset()` (which reads "NA" as missing,
  as R does) follow.
- [ ] Tests of optional packages: the `stat_word_char` tests skip only on FileNotFoundError, so they fail
  without spylls, and the train/test tests need xgboost. Install `.[full]` in every venv, or skip when missing.
- [ ] Speed: `ts_smoothing(type = "friedman")`'s default sweep takes 3 to 5 s at n = 500 (R: 0.2 s). supsmu's
  running sums are a Python loop, kept one point at a time so the result stays bit-identical to R's.
