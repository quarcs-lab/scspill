# Numerical validation of scspillR 0.3.0.9000

The reference is Python 0.3.0 at `d8518dc` with the same updates to the
initial value of rho and the Geweke pass decision as in the R port. The
local run used macOS arm64, R 4.5.0, nloptr 2.2.1, Python 3.12.7, NumPy
2.4.6 and SciPy 1.18.0. The [instructions](README.md#verification) run
the comparison from the repository root. The built source archive passed
`R CMD check`, including examples, 237 test expectations and the PDF
reference manual.

## Regression checks

- With a one-sided prior on rho, the production chain starts inside the
  specified interval. The tests cover positive and negative intervals
  with zero either outside or on the boundary. All 150 retained draws
  stayed strictly inside each interval, including runs without burn-in.
- The Geweke report requires finite z scores for all active statistics
  to pass. Undefined statistics remain visible. The default statistics
  for omitted covariate and factor blocks are excluded.
- Both R fitting interfaces use the current settings after editing a
  model's configuration. The kappa selector rejects missing, empty or
  duplicated names for candidates and their settings.

## SAR transition and identification equations

[parity.py](parity.py) runs the NumPy kernels and records the standard
normal, uniform and unit-scale gamma innovations. [parity.R](parity.R)
recomputes every conditional in R, checks the gamma shapes, and verifies
that both samplers exhaust the same streams. No fitted parameter is
supplied to the R sampler. Each case runs 80 iterations per stage with
30 discarded, uses 23 evenly spaced draws for effects and sets the
interval level to 90%.

The errors below are maxima over the retained alpha, beta, rho and both
variance chains, the acceptance rate and final proposal step, the ATT
draws, plug-in and zero-rho ATT, and the means and interval endpoints of
the treated counterfactual and donor spillovers. The short replay tests
numerical fidelity. It cannot establish posterior convergence.

| Panel | Factors | Covariates | Beta prior | Adaptive step and paired alpha | Max absolute error |
|---|---:|---:|---|---|---:|
| Synthetic | 0 | 0 | Inactive | Off | 9.82e-16 |
| Synthetic | 1 | 1 | Ridge | On | 1.55e-15 |
| Synthetic | 2 | 3 | Horseshoe | On | 2.02e-15 |
| California | 1 | 1 | Horseshoe | On | 3.41e-8 |
| Sudan | 1 | 6 | Horseshoe | On | 1.75e-7 |

Two limitations matter for replication.

- Ordinary fits use the R random number generator. A seed reproduces a
  run within an unchanged R environment. Equal integer seeds in NumPy and
  R generate different innovations. Even with shared innovations, rounding
  differences can change a Metropolis decision in a sufficiently long chain.
- The separate classical SCM comparator uses SLSQP with a projected-gradient
  check for a false convergence report, then the Python fallback objective
  with a quadratic penalty and L-BFGS-B if necessary. On the two real
  panels, R and SciPy terminated at different fallback solutions. The
  maximum absolute difference in individual normalized `scm_weights` was
  0.306 for California and 0.190 for Sudan. This is material for a
  comparison of classical weights. The parity script reports it separately.
  Inspect `result$sar$scm_solver` for the solver selected. These weights do
  not enter either Bayesian stage, the SAR effect formulas or `att_scm`.

## Cao–Dowd estimates and inference

The following comparisons use the default empirical critical values and
P-test inversion. The pointwise check covers all units and all 12
post-treatment periods. Joint no-spillover and kappa test P values also
agreed within 1e-14 in every period.

| Units | R ATT | Absolute ATT difference | Max absolute effect difference | Max absolute pointwise P difference |
|---:|---:|---:|---:|---:|
| 51 | -9.43992 | 2.09e-5 | 1.79e-4 | 1.11e-16 |
| 41 | -10.06072 | 2.22e-4 | 3.49e-4 | 2.78e-17 |

Additional checks use the [authors' reference files](../benchmarks/reference/cao_dowd/README.md)
and the [mlsynth fixtures](../benchmarks/reference/mlsynth_cd/README.md).

- Both California specifications passed the application checks using
  linear quantiles and signed intervals. The 51-unit sensitivity break-even
  points rounded to 17.07 and 9.66.
- Across the six simulated panels, the largest absolute error in the
  direct effect was 1.78e-5. Both exposure structures' kappa statistics,
  the pre-period reference statistics and all 50 squared leave-one-out
  placebos met the 0.001 tolerance.
- Six mlsynth cases passed the 1e-4 tolerance on weights, scaled effects,
  scaled kappa statistics, sensitivity and applicable efficient estimates.
  The pointwise tests and selected structure agreed with the fixtures.

## Independent R runs

[benchmarks.R](benchmarks.R) uses the repository's reduced validation
budgets. The SAR runs use seed 20251022, one latent factor and discard
the first half of each chain. These are reproducibility checks. In
particular, the effective sample sizes for rho are low.

| Panel with covariates | Iterations per stage | ATT | 95% credible interval | Mean rho | Rho ESS | Rho MCSE |
|---|---:|---:|---|---:|---:|---:|
| California | 50,000 | -16.89 | [-23.16, -10.28] | 0.3244 | 15.7 | 0.0113 |
| Sudan | 100,000 | -30.68 | [-157.19, 93.57] | 0.4224 | 31.0 | 0.0099 |

The separate runs without covariates yielded mean rho of 0.1648 and
0.4153. The repository uses these fits as proxies for the original
replication package's covariate layout. Comparisons with the frozen rho
bands apply only to those proxies. The California proxy had split R-hat
1.197 and the Sudan proxy had Geweke z of -4.57, so the interval checks
alone are weak evidence of mixing.

The nine California observed statistics agreed within 0.005. The 10,000
prior predictive draws gave lower-tail probabilities within 0.06 of the
frozen values. The simplified joint distribution test used 250,000
independent draws and 250,000 retained transitions after 30,000 burn-in
steps. The maximum absolute z was 0.618 across nine statistics, with no
Bonferroni flags. The production transition was checked by common
innovations and a short joint simulator test.

### Monte Carlo study

The reduced design uses 16 donors, 20 pre-periods, 10 post-periods,
one covariate, no latent factors, 200 replications per cell, 2,000
iterations per stage and 1,000 discarded. Bias is truth minus estimate.
Coverage averages the pointwise indicators over periods and replications.

| True rho | SCSPILL bias | SCSPILL RMSE | Pointwise 95% coverage |
|---:|---:|---:|---:|
| -0.3 | -0.000291 | 0.00678 | 0.9590 |
| 0 | 0.000210 | 0.01021 | 0.9490 |
| 0.3 | 0.000177 | 0.01563 | 0.9565 |

All three cells passed the repository's bias, coverage and relative
RMSE checks. At both nonzero intensities, SCSPILL had the smallest RMSE,
followed by BSCM and classical SCM. The full 42-cell, 1,000-replication
study and the original multi-million-draw validation budgets were not run.
