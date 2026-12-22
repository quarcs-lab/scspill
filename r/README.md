# scspillR

This directory contains the native R port of [scspill 0.3.0](../README.md)
at commit `d8518dc`. Both estimators, posterior simulation, diagnostics,
validation, Monte Carlo experiments and plots run in R. The package name
`scspillR` lets it coexist with the original `scspill` replication package.

## Install

Use R 4.1 or newer. The only runtime dependency outside the standard R
distribution is `nloptr`. From the repository root, run the following in R.

```r
if (!requireNamespace("nloptr", quietly = TRUE)) install.packages("nloptr")
install.packages("r/scspillR", repos = NULL, type = "source")
library(scspillR)
```

For a local source archive, substitute its path for `"r/scspillR"`.
The package includes its own CSVs. No Python process, shared working
directory or internet connection is needed for a fit.

## Bayesian SAR

```r
ca <- load_california()
result <- scspill(ca, m_iter = 50000, burn = 25000, step_rho = 0.01, seed = 20251022)
result$att
result$att_ci
result$rho_hat
result$rho_ci
result$spillover_panel[, "Nevada"]
diagnostics(result)
plot(result, kind = "panel")
plot(result, kind = "trace")
```

`scspill(panel, ...)` is shorthand for `SCSPILL(panel, ...)$fit()`.
Both `model$fit()` and `fit(model)` validate and use the current
`model$config`. The estimator derives `$method` and `$fit` from that
configuration when accessed.
For complete control, use a named list or build a validated configuration.
These calls use the same long panel and column names as the Python examples.

```r
sdn <- load_sudan()
cfg <- SCSPILLConfig(
  df = sdn$df, unitid = "country", time = "year", outcome = "gdp_pc",
  treat = "treated", spatial_W = sdn$spatial_W, spatial_w = sdn$spatial_w,
  covariates = sdn$covariates, m_iter = 100000, burn = 50000,
  step_rho = 0.02, seed = 20251022
)
sudan <- fit(SCSPILL(cfg))
diagnostics(sudan, which_alpha = c("Egypt, Arab Rep.", "Kenya"))
```

Use a balanced panel with one row per unit and period, at least three
pre-periods and one post-period. SAR takes one treated unit and at least
three donors. The first 1 in the treatment column sets the onset. Prefer
a matrix with row and column names for `spatial_W` and a named vector for
`spatial_w`. Omitted names of the latter get zero exposure. Unlabeled
inputs must follow sorted donor order. The package zeros the network
diagonal, scales each nonempty row to one and separately normalizes
`spatial_w`. The returned `inputs` list retains the raw and normalized weights.

The first stage fits unconstrained horseshoe weights on pre-treatment
outcomes scaled by sample standard deviation without centering. The second
stage conditions on the posterior mean of those weights. It uses the
Python factor recursion with the initial factor fixed at zero, a horseshoe
prior on covariate coefficients by default, and Metropolis adaptation
during burn-in. Covariate arrays have dimensions period by donor by
covariate. The sampler stacks the donors within each period.

For each retained pair of draws, let
\(u=\rho(I-\rho W_n)^{-1}w_n\). The treated gap and donor spillovers are

$$
\tau_t = \frac{Y_{0t} - Y_{ct}'\alpha}{1 - \alpha'u},
\qquad \delta_t = u\tau_t .
$$

The implementation falls back to the full linear system for an unstable
eigendecomposition or a small denominator. It computes pointwise donor
quantiles one donor at a time. `att` averages the draw-specific mean
post-treatment gaps. `att_ci` takes quantiles of these means.
`effects_detail$att_plugin` instead evaluates the formula at both posterior
means. `att_scm` sets rho to zero with the horseshoe mean weights.
The separate classical comparator appears in `scm_weights`.

The defaults match the Python statistical specification. Set
`beta_prior = "ridge"`, `adapt_rho = FALSE` or `propagate_alpha = FALSE`
to change the respective blocks. The last option freezes alpha only in
the effect calculation. `max_effect_draws` thins only the effect calculation.
Pairing draws in this two-stage procedure does not update the second
stage for every sampled alpha.

## Cao–Dowd

```r
cd <- scspill(load_california_cd(51))
cd$att_by_unit
cd$effects_panel[, c("CA", "NV")]
cd$effect_ci$NV
cd$pointwise_p_values[, "NV"]
cd$kappa_test[["1990"]]
no_spill <- diag(length(cd$unit_labels))[-1, , drop = FALSE]
test_hypothesis(cd, no_spill, period = 1990)
bias_bounds(cd, p = 2, alpha_bar = 0:20)
plot(cd, kind = "spillover")
```

The SAR California panel has 39 states and a 1988 onset. Cao–Dowd uses
51 or 41 units and a 1989 onset. CD supports several treated units with
a common persistent start and at least two controls. The sorted treated
labels precede the sorted controls. The headline refers to the first
treated unit. Use `att_by_unit` for multiple treatments.

Choose `per_unit` or `homogeneous` with `affected_units`, `distance_decay`
with named `unit_distances`, or `custom` with a labeled `effect_matrix`.
The rank of \((I-B)A\) must equal the column count of \(A\). The default
uses full pre-period residuals, empirical critical values and intervals
obtained by inverting squared P tests. The other options reproduce
leave-one-period-out references and the application code's signed
quantiles. The pointwise intervals do not imply an ATT interval.
Pre-treatment entries of `spillover_panel` are SCM residuals in this model.
The corresponding interval entries are missing.

```r
published <- scspill(load_california_cd(41), quantile_method = "linear",
                     ci_method = "published")
selection <- select_structure_by_kappa(published, list(
  per_unit = list(affected_units = c("AZ", "NV", "OR")),
  shared = list(spillover_structure = "homogeneous",
                affected_units = c("AZ", "NV", "OR"))
))
selection$statistics
```

`weighting = "efficient"` adds a covariance-weighted fit under
`cd$efficient` within the result. The main estimates remain
identity-weighted. The efficient fit uses a ridge of \(10^{-6}\) and warns
when there are at least as many units as pre-periods.

## Simulation and validation

```r
# Small smoke test. Increase the budget for a study.
grid <- mc_grid(Ns = 16, T0s = 20, T1 = 10, rhos = c(-0.3, 0, 0.3),
                sims_per = 3, m_iter = 200, burn = 100, seed = 73)
p <- result$inputs
pre <- seq_len(p$T0)
pp <- prior_predictive(p$Y0[pre], p$W_raw, p$w_raw, result$alpha_hat,
                       Yc_obs = p$Yc[pre, ], X = p$X[pre, , , drop = FALSE],
                       n_draws = 2000)
plot_prior_predictive(pp)
```

The simulation functions report bias as truth minus estimate. For
compatibility, `make_w()` takes zero-based indices. Parallel replications
receive explicit seeds. `geweke_test()` provides the simple appendix kernel
and the production transition. Check `passed` as well as `n_flagged`.
A test with an undefined z score cannot pass, even with zero flags.
`diagnostics()` reports the separate
single-chain Geweke statistic, initial-positive-sequence ESS, split R-hat
and MCSE. Check mixing before interpreting posterior estimates.

## Verification

The [comparison report](VALIDATION.md) records results and known differences.
Run these commands at the repository root after installing the R package.
The parity script uses the checkout's Python package and its dependencies.
The benchmark runner reads the existing JSON fixtures with `jsonlite`.

```sh
Rscript -e 'install.packages(c("testthat", "jsonlite"))'
Rscript -e 'testthat::test_local("r/scspillR")'
R CMD build r/scspillR
R CMD check scspillR_0.3.0.9000.tar.gz
uv run python r/parity.py
Rscript --vanilla r/benchmarks.R cd mlsynth
SCSPILL_NWORKERS=3 Rscript --vanilla r/benchmarks.R sar prior geweke mc
```

The source package lives under [scspillR](scspillR). Its help pages list
all statistical options. Plot calls are explicit by default to avoid
opening a device in batch jobs. Use `display_graphs = TRUE` for automatic
plots, or `plot(result, kind = "panel", save = "panel.pdf")`.
The graphics use base R and support PDF, PNG and SVG. R lists use
copy-on-modify semantics. NumPy/Numba dispatch, Python exception types,
Matplotlib styling and the Python documentation build are specific to
the Python interface.

### Sources

- [Sakaguchi and Tagawa, The Econometrics Journal](https://doi.org/10.1093/ectj/utag006)
  and their [replication package](https://doi.org/10.5281/zenodo.19066186).
- [Cao and Dowd, arXiv v3](https://arxiv.org/abs/1902.07343v3) and the
  [application and simulation fixtures](../benchmarks/reference/cao_dowd/README.md).
- [Python package data](../scspill/data) and the [MIT license](../LICENSE).
  The parity script checks all eight bundled CSVs against their Python originals.
