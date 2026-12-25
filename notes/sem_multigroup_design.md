# Design: multi-group SEM, higher-order factors, simulate_data with observed regressions

For the agent that edits `src/pwf/_sem.py` and `src/pwf/glm_sem.py`. R is right; every number below was
checked in R 4.6.2 with lavaan 0.7.4 (the reference BLAS changes nothing above 1e-6; two runs of the reference
section are byte-identical). References: `tests/reference/sem_group_*.csv`, `sem_higher_*.csv`,
`sem_simdata_*.csv`, written by the section "SEM MULTI-GROUP, HIGHER-ORDER FACTORS AND SIMULATED DATA ..." at
the end of `make_reference.R` (run it alone with the `run_section.R` recipe of `handoff_2026-11-18.md`, argument
`"SEM MULTI-GROUP"`). Data: `sem_group_data.csv` (HolzingerSwineford1939 plus `age3`, a character column with
three age groups).

## 0. Facts about lavaan that surprised me (all in the references)

- A multi-group fit always has a mean structure (`lavInspect(fit, "options")$meanstructure` is TRUE even for the
  plain configural model, `group = "school"` alone). So df = G * (p(p+1)/2 + p) - npar. `configural_ms`
  (explicit `meanstructure = TRUE`) equals `configural`.
- Latent means: fixed at 0 in every group, except that with `"intercepts"` in `group.equal` (and not
  `"means"`) the latent means of groups 2..G are free (`scalar`, `partial`, `three_scalar`: `visual ~1` free in
  group 2). With `"means"` in `group.equal` (`full`) they stay fixed at 0 in all groups.
- Group order = order of first appearance in the data, also for a factor with other level order and for
  numbers (`10`, `2` stay in that order); labels are the values as text. Rows with NA in the group column are
  dropped (nobs per group shows it).
- The marker loading (first loading of a factor) is fixed to 1 in every group; with `group.equal = "loadings"`
  the group-2 marker is not constrained. With `std.lv = TRUE` and equal loadings lavaan frees the latent
  variances of groups 2..G (`stdlv_metric`: `visual ~~ visual` fixed 1 in group 1, free in group 2).
- Equality is lavaan's labels: the group-2 parameter gets the label `.p<id>.` of its group-1 twin (`id` = row
  number in the stacked table, groups stacked in order, fixed rows included), so `parameterEstimates()$label`
  shows `.p2.` on both groups' rows. The hidden `==` rows are not in `parameterEstimates()` (the report's
  `remove.system.eq = TRUE`). npar = free rows - number of independent `==` rows (scalar: 63 - 15 = 48).
- `lavTestLRT` sorts by df; `RMSEA` there is sqrt(max(dchisq - ddf, 0) / (ddf * N)) * sqrt(G) (checked:
  metric vs configural gives 0.049272).
- Higher-order: the first-order factors have only a residual variance (no covariances among them), the second-order
  factor `g` has a free variance, the marker of `g` is `visual`. `std.lv = TRUE` fixes the residual variances of
  the first-order factors and the variance of g to 1 (`single_stdlv`).
- pwf's `simulate_data` already differs from lavaan: an unspecified loading is 1 in lavaan (`F =~ x1 + x2 + x3`
  gives loadings 1, variances 2), 0 in pwf. See section 7.
- rwf's `report_cfa` under lavaan 0.7.4 prints "Unknown argument 'add.class' ..." warnings (lavaan dropped those
  `inspect` arguments) but the results are as expected. The `call` text lavaan 0.7.4 writes ends with
  `auto.cov.rv = TRUE`, which pwf's `_lavaan_call` does not have (not related to groups).

## 1. What lavaan does (and where to read it)

| Part | lavaan source / formula |
|---|---|
| Sample statistics | per group g: n_g, mean m_g, covariance S_g with divisor n_g (`lav_samplestats_from_data`); `ntotal` = sum n_g |
| Parameter table | `lav_partable_flat` per group, stacked; `group.equal` adds labels / `==` rows (`lav_partable_add_group_equal`-style), `group.partial` removes them for the named parameters |
| Objective | F = sum_g (n_g / N) F_g, F_g = 0.5 [log\|Sigma_g\| + tr(S_g Sigma_g^-1) - log\|S_g\| - p + (m_g - mu_g)' Sigma_g^-1 (m_g - mu_g)] (`lav_model_objective`, `lav_objective_ml`; mind the 0.5, as lavaan's fx and pwf's code have it) |
| chi-square | chisq = 2 N F; per group `fit@test[[1]]$stat.group` = 2 n_g F_g (sum = chisq, checked 164.1028) |
| Information / SE | expected information = block-diagonal sum over groups of (n_g/N) I_g in the stacked free parameters (`lav_model_information_expected`); vcov = inverse over the equality constraints, like pwf's `_constrained_inverse` |
| Baseline | independence model per group (variances and means free): chisq_g = n_g (sum log s_ii - log\|S_g\|) (checked 452.0024, 505.7667); baseline.df = G * p(p-1)/2 with a mean structure |
| logl | sum over groups of -n_g/2 (p log 2pi + log\|Sigma_g\| + tr(S_g Sigma_g^-1) + (m_g - mu_g)' Sigma_g^-1 (m_g - mu_g)); unrestricted logl the same with Sigma_g = S_g (both sums checked) |
| aic, bic, bic2 | as single group with total logl, npar, N (bic2 uses log((N+2)/24)) |
| RMSEA | `lav_fit_rmsea`: sqrt(max(chisq/N/df - 1/N, 0)) * sqrt(G) (checked 0.107371). CI: the lambda roots of the non-central chi-square as one group, then times sqrt(G) (`lav_fit_rmsea_ci`). p-values: ncp = N df h0^2 / G (`lav_fit_rmsea_closefit`, and the notclose twin) |
| SRMR family | `lav_fit_srmr_lavobject`: each of rmr, rmr_nomean, srmr_bentler, srmr_bentler_nomean, crmr, crmr_nomean, srmr_mplus, srmr_mplus_nomean is computed per group (the single-group formula of pwf, with S_g, m_g, Sigma_g, mu_g) and combined as sum_g (n_g/N) value_g; `srmr` = `srmr_bentler` (checked both srmr and srmr_mplus). Per group values are in `sem_group_*_groups.csv` |
| cfi, tli, nfi, rfi, ifi, rni, pnfi, mfi, ecvi, cn | single-group formulas on the totals (chisq, df, baseline, N = ntotal) |
| gfi family | `lav_fit_gfi_lavobject`: `gfi` uses n = ntotal and p = number of variables of group 1 with x2 = Browne's residual-based statistic (`lavTest(..., "browne.residual.nt.model")`, summed over groups, per group Gamma); `gfi_lisrel`, `agfi_lisrel`, `pgfi` come from `lav_fit_gfi_lisrel(wls_obs, wls_est, wls_v, nobs)`: the group blocks stacked, weights n_g/N, nel = length(unlist(wls_obs)) = G * moments. Not checked by me beyond reading: compare with the `gfi*`/`pgfi` rows of the `_fit.csv` files and fix by the lavaan source if they differ |
| Standardized | `lav_standardize_lv/all` per group with that group's matrices (`std.all` rows in the parameters CSV carry the group column) |
| R squared | per group (`lavInspect(fit, "rsquare")` list) |
| Factor scores | `lavPredict` per group with that group's mu_g, Sigma_g (regression method), list of matrices |
| Modification indices | same score test as single group on the stacked parameters; rows per group with columns `block`, `group`, `level` before `mi` (lavaan 0.7.4 warns that `modindices()` ignores equality constraints; compare with `_modindices.csv` before assuming the constrained information) |
| lavTestLRT | models sorted by df; Chisq diff = chisq_big - chisq_small, Df diff, p from chi-square(Df diff); RMSEA above; AIC, BIC from each fit; lavaan also runs a "nested" check and may warn (`partial` against `metric` does: not nested because only one has intercepts) |

## 2. What pwf must add (SEMFit)

1. **API.** `sem()/cfa()` get `group=None` (a column name), `group_equal=None` (list of strings),
   `group_partial=None` (list of lavaan strings such as `"visual =~ x2"`, `"x3 ~ 1"`). Not in the references and
   not needed: `group.label`, `missing="ml"` with groups, `ordered` with groups (raise NotImplementedError). Defaults of
   `meanstructure` become TRUE when `group` is given (fact 1).
2. **Data.** Split `data` by group in order of first appearance, drop NA groups, listwise per variable set as now;
   keep `self.groups` (labels), `self.n_g`, per-group `sample_mean`, `sample_cov` (divisor n_g), `self.n` = total.
   `fit.data` keeps all rows (needed by `predict`/report in group-stacked order).
3. **Parameter table.** Parse the syntax once, build lavaan's flat table for one group (existing code), then
   stack G copies: `Parameter.group` (1..G), `.plabel` = `.p<id>.`. Apply `group_equal` by key:
   `loadings` (=~ rows except fixed markers), `intercepts` (~1 of observed variables), `means` (~1 of latent
   variables), `residuals` (~~ of an observed variable with itself), `residual.covariances` (~~ between observed
   variables), `lv.variances`, `lv.covariances`, `regressions` (~ rows). A group-g (g >= 2) row that is equal gets
   `label = <group-1 twin's plabel>` and so rides on the existing shared-label machinery
   (`_setup_constraints`, `_constrained_inverse`, npar): no new constraint code. Then `group_partial` removes
   the label of the named rows in all groups >= 2 (they become free per group). Then the lavaan rules of fact 2
   and 4 (latent means of groups >= 2 free when `intercepts` is equal and `means` is not; latent variances of
   groups >= 2 free when `std_lv` and `loadings` are equal). Check against `sem_group_*_partable.csv`
   (`free`, `label`, `plabel`, `start`): compare lhs/op/rhs/group/free/label/plabel, not `id` of hidden rows.
4. **Objective and gradient.** `_discrepancy(theta)` = sum_g (n_g/N) F_g with each group's matrices built from
   that group's rows (`_all_matrices(group)`); `_gradient` the same sum (the per-group code already exists).
   Optimizer and start values per group (lavaan's starts, `start` column of the partable CSV, use each
   group's own S_g). `self.fmin` = F, `chisq` = 2 N F. `sigma`, `implied_mean`, `sample_*` become lists
   indexed by group (single group: keep the current attributes as group 0 aliases so the 1700 lines of
   downstream code keep working; the cheap route is to hold one `_Block` object per group with the current
   per-group attributes and make `SEMFit` loop over blocks).
5. **Information and SE.** Replace `_information`/`_expected_information` input by the sum over blocks of
   (n_g/N) * block information (derivatives of group-g Sigma_g/mu_g only w.r.t. group-g rows), then N times,
   then `_constrained_inverse`. FIML is out of scope.
6. **`fit_measures()`** as in the table: totals for chisq/df/baseline/logl/N, `rmsea*` with sqrt(G),
   per-group SRMR family weighted by n_g/N, Browne statistic summed over groups for gfi. Keep one function and let
   G = 1 give today's values (the tests of the single-group fits must stay green).
7. **`parameter_estimates()`**: add the `group` column right after `block` (lavaan order: `lhs op rhs block group
   label est se z pvalue ci.lower ci.upper std.lv std.all`; `block` equals `group` here; the `label` column
   exists when any label exists, which `group_equal` guarantees). Rows ordered group 1 block (as the single-group
   order), then group 2, ... Std columns per group. `exo` column as now (report_cfa adds it).
8. **`inspect("est"/"std")`**: `{group_label: {lambda, theta, psi, nu, alpha, ...}}` for G > 1 (labels as given,
   `"Grant-White"`), the current flat dict for G = 1. **`rsquare()`**: dict per group label for G > 1.
   **`predict()`**: one DataFrame per group for G > 1 (lavPredict's list). **`modification_indices()`**: stacked
   score test, extra columns `block`, `group`, `level` (all 1 for level), for the power variant the column order of
   `sem_group_report_modification_indices.csv`.
9. **`lav_test_lrt(*fits, model_names=None)`** (new, in `_sem.py`; rwf has no wrapper, so decide with the user
   whether to export it from `__init__`; the reference is lavaan's `lavTestLRT`): sort fits by df, columns
   `Df, AIC, BIC, Chisq, Chisq diff, RMSEA, Df diff, Pr(>Chisq)` as `sem_group_lrt_*.csv` (the first row has NA
   in the last four). A single fit compares with the saturated model (not referenced).
10. **`_lavaan_call`**: add `group = "school"` and `group.equal = c("loadings", "intercepts")` and
    `group.partial = c(...)` to the deparsed argument list in lavaan's order (after `data`, before
    `model.type`), as `sem_group_report_call.csv` shows.

## 3. report_cfa, plot_cfa (glm_sem.py), as rwf's

Verified on `scalar` with `rwf::report_cfa` (`sem_group_report_*.csv`):

- `r_squared`: one column per group named `r_squared.<make.names(label)>` (`r_squared.Grant.White`), rows = variables.
- `fit_indices`: one column `fit`, 50 rows (names = lavaan's `inspect(fit, "fit")`; here the multi-group totals).
- `parameters`: `parameterEstimates(..., rsquare = TRUE)`: stacked groups, plus the `r2` rows of every group
  (72 + 18 rows; `exo` column present), `label` column present.
- `unstandardized_estimates` / `standardized_estimates`: dict group label -> matrices (`lambda theta psi nu alpha`).
- `group`: DataFrame `GROUP_COLUMN, GROUPS, NGROUPS, OBSERVATIONS, ORIGINAL_OBSERVATIONS, TOTAL`, one row per
  group (empty frame for one group, as now). The Excel sheet "Groups" gets it.
- `sample_covariance`: R's `data.frame(list of matrices)`: the groups side by side, columns `X1..Xp`, `X1.1..Xp.1`
  (make.unique), p rows.
- `predict`: raw data columns `V1..Vp` then the factor scores, rows in group order (all of group 1, then group 2),
  not in the data's order (`sem_group_report_predict.csv`).
- `modification_indices` with `block/group/level`; `call` as in point 10.
- `plot_cfa_gg` has no group logic in rwf: `parameterEstimates` is stacked, so every loading edge and label is
  drawn once per group at the same coordinates (layer rows 18 = 9 loadings x 2 groups, covariance arcs 6 = 3 x 2;
  `sem_group_plot_layers.csv`). Copy that for parity (the handoff's rule). Two consequences: (a) the `"eq"` plot works
  as soon as the label column exists, so `plot_cfa` returns 9 keys for a `group_equal` fit
  (`sem_group_plot_keys.csv`) and still 6 for a fit without labels: replace the "always raise" for `"eq"` by
  "raise when the parameter table has no label column"; (b) node lists use `unique()`, so nodes stay unique.
- Higher-order `plot_cfa`: nodes = unique(lhs of =~) + unique(rhs of =~) (so visual/textual/speed appear once, as
  latent because they are in `latent_vars`); edge layers have 12 rows = 9 + 3 (`sem_higher_plot_layers.csv`); the
  tree layout roots are all latent variables.

## 4. Higher-order factors (a latent variable on the right of `=~`)

Remove the NotImplementedError in `SEMFit.__init__` and add, following lavaan's `lav_pt_vnames`:

- Variable classes: a latent variable that is the right side of a `=~` is an endogenous latent variable (lv.y):
  it gets a residual variance (psi), no covariances with other lv.y; `g` (latent, not on any right side) is lv.x:
  free variance; `auto.cov.lv.x` among lv.x only. Marker: the first indicator of each factor (also `g =~ visual`) fixed to 1
  unless `std_lv`. With `std_lv`: variances of lv.x and the *residual* variances of lv.y fixed at 1.
- `where` for a loading whose right side is latent is already `("beta", lv[rhs], lv[lhs])`; the engine's
  (I - B)^-1 algebra, `_derivatives` (`effect()`) and `_all_matrices` need no new concept. Check the `lambda`
  matrix: indicators of first-order factors only (9 x 3 + zero column for g); `beta`: 4 x 4 with
  `beta[factor, g]` (`sem_higher_single_inspect_beta.csv`); `psi` diagonal of residual variances plus g's variance.
- Standardization (`_standardized`): `total(name)` for a latent variable is the model-implied variance
  diag(C Psi C'), `residual(name)` is psi: `std.all` of `g =~ visual` is loading * sd(g)/sd(visual); of
  `visual ~~ visual` it is the residual divided by the total variance (0.238 in the reference). Everything is in
  the existing code once `lv.y` factors are treated like endogenous latent variables of a regression.
- `rsquare()`: first-order factors are outcomes, R2 = 1 - std.all of their residual variance (rows after the
  indicators). `predict()`: columns `visual textual speed g` (all latent variables of the model, in that order, as
  `sem_higher_single_predict.csv`). `inspect()`: as the single-group dict with `beta` (it already adds `beta`
  when a parameter lives there).
- npar 21, df 24 for `single` (the second order is just identified), 52 and 56 for `groups_metric` (second-order
  loadings are part of `"loadings"` in `group.equal`; the group-2 marker `g =~ visual` stays fixed at 1).
- Do not add `intercepts` + higher-order + groups to the tests: that model is not identified (lavaan warns
  about a singular vcov, so I left it out of the references).

## 5. simulate_data with observed regressions

rwf has no `simulate_data` of its own; it calls `lavaan::simulateData(model, model.type = "cfa", return.type =
"data.frame", sample.nobs = n, orthogonal = TRUE)` (in `simulate_cfa_fit`), and the docs' examples use lavaan's
function directly. pwf's `simulate_data` is the stand-in. lavaan 0.7.4's rules (`lav_data_simulate_sl`, defaults
`fixed.x = FALSE`, `std.lv = TRUE`, `auto.fix.first = FALSE`, `auto.var = TRUE`):

- Every parameter without a value in the syntax: variance (`~~` of itself, indicators', outcomes' residual
  variances, predictors' variances, latent variances) = 1; loading = 1; regression = 0 (lavaan warns "some regression
  coefficients are unspecified and will be set to zero"); every covariance and intercept = 0.
  (`F =~ x1 + x2 + x3` therefore gives loadings 1 and observed variance 2. pwf gives 0 and 1: a bug to fix.)
- Observed variables in `~` are variables of the model: the population moments are the LISREL ones with dummy
  latent variables, exactly the generalization of today's code: put every observed variable that is not an
  indicator into the latent block with lambda 1 (as `SEMFit._setup_representation`), then
  Sigma = Lambda (I-B)^-1 Psi (I-B)^-T Lambda' + Theta, mu = nu + Lambda (I-B)^-1 alpha. Intercepts (`y ~ 0.2*1`) give a
  mean (the `intercepts` case). `model.type` "cfa" vs "sem" and `orthogonal` made no difference for these
  models (`cfa_type` equals `regression`); `orthogonal` changed no implied covariance in any model tried (unspecified latent covariances are 0 either way).
- Column order = lavaan's `ov` order of the group-1 table: indicators first, then the outcomes, then the predictors (check `sem_simdata_*_data.csv` headers: `y x1 x2`, `m y x`, `a1 a2 a3 b1 b2 b3 y x`).
- Draws: `lav_mvrnorm`: `matrix(rnorm(n * p), n, p) %*% R + mu`, R the symmetric square root of Sigma from `eigen`.
  This is reproducible exactly with pwf's port of R's generators, `src/pwf/_r_random.py` (checked on all seven
  cases, max difference 1e-14): `pwf.set_seed(seed)`, then `z = pwf.get_rng().rnorm(n * p).reshape(p, n).T`
  (R fills the matrix by column) and `x = z @ R + mu`. The symmetric square root does not depend on the signs
  of the eigenvectors. Use it when `seed` is given, and document: same data as R for the same seed.

## 6. Test plan (new files, using only my CSVs)

Tolerances as `tests/test_sem_engine.py`: estimates/se/z/std `5e-5` (lavaan stops at ~1e-6), p-values `1e-3` abs,
fit measures like the existing FIML-free test (`rtol` as there; `rmsea.pvalue`, `*.ci.*` need the one-group
`_ncp_interval` fed with G).

`tests/test_sem_group.py` (parametrize over `configural metric scalar strict partial full three_scalar
stdlv_metric configural_ms`; group column `school` or `age3`, options in `make_reference.R`'s
`sem_group_cases`):
1. parameters vs `_parameters.csv` (all columns, including `group`, `label` empty vs `.p2.`-style: compare
   `label` as "equal or both empty", ids may differ);
2. partable structure vs `_partable.csv` (`lhs op rhs group free>0 label-twin pairs`, number of free rows,
   npar from fit `npar`);
3. all measures of `fit_measures()` vs `_fit.csv` (names and order, 50 rows);
4. per-group: `chisq`, `baseline_chisq`, `logl`, `unrestricted_logl`, `fx`, `nobs`, `srmr_*` vs `_groups.csv`
   (expose them as `fit.group_statistics()` or similar; the frame is for the test, name it as you like);
5. sample and implied moments per group vs `_moments.csv`; `rsquare()` vs `_rsquare.csv`;
6. modification indices (`configural`, `scalar`, `partial`) vs `_modindices.csv` with the 3e-3 relative tolerance
   of `test_sem_engine.py`; `predict()` vs `_predict.csv` (`atol=5e-5`, rows in group order, `case` = original
   row index in the group);
7. `lav_test_lrt` vs `sem_group_lrt_chain.csv`, `sem_group_lrt_partial.csv`, `sem_group_lrt_three.csv`;
8. invariants (no CSV): G = 1 equals the old single-group results; swapping the group order permutes the
   per-group blocks and changes no total; `group_equal=["loadings"]` then `group_partial` of every loading is the
   configural fit.

`tests/test_sem_report_group.py`: `report_cfa(scalar_fit)` pieces vs `sem_group_report_*.csv` (`group`,
`r_squared`, `fit_indices`, `parameters`, `sample_covariance`, `predict`, `call`, `modification_indices`, matrix names,
`est_lambda_1`, `std_nu_2`); `plot_cfa` keys vs `sem_group_plot_keys.csv` (9) and layer row counts vs
`sem_group_plot_layers.csv` (`circle_estimates`, `circle_standard_estimates`); a single-group fit still 6 keys.

`tests/test_sem_higher.py` (`single single_stdlv single_ms groups_metric groups_configural`): parameters, fit,
rsquare, predict, modindices, inspect beta/psi/lambda (`_inspect_names` lists the matrices) vs the CSVs;
`plot_cfa` layers vs `sem_higher_plot_layers.csv` (12 rows) and keys.

`tests/test_sem_simdata.py`: for each `sem_simdata_<case>`: (a) population moments from the new moment code vs
`_population.csv` to 1e-12 (cov lower triangle and means), (b) with `seed=2026` and n = 200 the frame equals
`_data.csv` to 1e-10 (with `pwf._r_random`, see section 5), (c) a sample of 200000 rows has covariance within 0.03 of
the population. The model strings and `model.type`/`orthogonal` of each case are in `sem_simdata_cases` in
`make_reference.R`; pwf's `simulate_data` ignores `model.type` (document).

## 7. Open / not covered

Since 24/12 night multi-group fits are `_sem._GroupFit` (sections 2 to 4), checked against lavaan 0.7-4 with
the `sem_group_*`, `sem_group_more_*` and `sem_higher_groups_*` references. These match: regressions with a
fixed.x covariate, `fixed.x = FALSE`, every `group.equal` keyword lavaan takes ("none", "" and "all";
"thresholds" and the composite ones change nothing for continuous data), the gfi/gfi_lisrel/pgfi formulas
for G > 1, and lavaan's `c(...)` modifiers (values, NA, start values and labels per group, where equal labels
make the parameters equal and a user label keeps a parameter out of `group.equal`; `_sem._group_syntax`,
`sem_group_modifiers_*`, since the third round of 24/12 night). `simulate_data` has lavaan's defaults (loadings
1) and observed regressions (section 5), and group values since the same round. Since 25/12 night
constraints (`==`, `<`, `>`), defined parameters (`:=`) and `standardized_solution()` take groups too (the
`sem_group_constraints_*` references: est, se and the standardized values within 5e-5 of lavaan's, the fit
measures within 1e-4; `report_cfa` lists the user's `==`, `<` and `>` rows, as rwf's remove.eq = FALSE and
remove.ineq = FALSE). Open:

- `missing = "ml"` with groups (lavaan's per-group FIML; the steps of a port are in the fourth round of
  `notes/handoff_2026-12-24.md`) and `ordered` with groups raise NotImplementedError; `conditional.x` is not
  ported for any fit.
- Constraints with groups: with a bound on a plain label (`a*x2; a < 0.5`) lavaan's optimizer stops 1.6e-7
  short of the bound in group 1 and gives a p value there (2.4e-07), where pwf puts both groups on the bound
  and gives NaN (the test says so); a definition held fixed by an active inequality (`d := a1 - a2; d > 0.5`)
  gets se NA in lavaan and 0 in pwf (rounding: without groups lavaan gives 0 too); pwf gives the single-label
  warning after the groups' blocks are built, so a group whose sample covariance is not positive definite
  stops pwf before that warning, where lavaan warns first (not checked in R). A definition named like a label
  and `.pN.` labels in definitions differ with and without groups (section 0, item 2 of `notes/TODO.md`).
- Fact 1 of section 0 holds only for lavaan's default `meanstructure = "default"`: with an explicit
  `meanstructure = FALSE` lavaan fits groups without a mean structure (metric model: npar 22, AIC 4958.415520,
  against 34 and 4982.415520 with means). pwf's `meanstructure` defaults to False, so it cannot tell the two
  apart and always fits means with groups; a "default" value would change the public default.
- `lavTestLRT` with one model (against the saturated model), `lavTestScore` and `lavTestWald` are neither
  referenced nor ported (`_lav_test_lrt` is private).
- Group fits use only lavaan's four optimizer attempts, not pwf's last-resort start search; with std.lv their
  start values differ from lavaan's (the path, not the optimum).
- A second-order model with `group.equal = c("loadings", "intercepts")` is not identified in lavaan either: it
  frees every latent mean in groups 2..G. The fit and the identified parameters match; the split of the latent
  means does not (`_GroupFit._group_inverse` takes a pseudo-inverse and warns, as lavaan does).
- The call text writes the `...` arguments in one fixed order, where lavaan keeps the user's.
