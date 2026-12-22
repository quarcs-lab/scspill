# Run from the repository root after R CMD INSTALL r/scspillR.
# Select whole cases by passing their names as arguments. No inputs are modified.
library(scspillR)
reference <- "benchmarks/reference"
cases <- commandArgs(trailingOnly = TRUE)
if (!length(cases)) cases <- c("sar", "cd", "prior", "geweke", "mc", "mlsynth")
stopifnot(all(cases %in% c("sar", "cd", "prior", "geweke", "mc", "mlsynth")))
read_ref <- function(path) jsonlite::read_json(file.path(reference, path), simplifyVector = TRUE)

if ("mc" %in% cases) {
  grid <- mc_grid(Ns = 16, T0s = 20, T1 = 10, rhos = c(-0.3, 0, 0.3),
                  sims_per = 200, m_iter = 2000, burn = 1000, seed = 20251030,
                  n_jobs = NULL, progress = TRUE)
  print(grid)
  frozen <- load_r_mc_reference(file.path(reference, "mc_result"))
  frozen <- frozen[frozen$N == 16 & frozen$T0 == 20 & frozen$method == "SCSPILL", ]
  sp <- grid[grid$method == "SCSPILL", ]
  ratio <- sp$rmse_point / frozen$rmse_point[match(sp$rho, frozen$rho)]
  stopifnot(max(abs(sp$bias_point)) < 0.02, min(sp$cover95_point) >= 0.88,
            max(sp$cover95_point) <= 0.995, max(ratio) <= 2)
  for (r in c(-0.3, 0.3)) stopifnot(all(diff(grid$rmse_point[grid$rho == r]) < 0))
}
if ("prior" %in% cases) {
  fit <- scspill(load_california(), p_factors = 0, m_iter = 20000, burn = 10000, seed = 20251022)
  p <- fit$inputs
  pre <- seq_len(p$T0)
  pred <- prior_predictive(p$Y0[pre], p$W_raw, p$w_raw, fit$alpha_hat, Yc_obs = p$Yc[pre, ],
                           X = p$X[pre, , , drop = FALSE], rho_support = c(-0.99, 0.99),
                           n_draws = 10000, seed = 123)
  ref <- read_ref("values.json")$california
  print(cbind(observed = pred$observed, p = pred$p_values))
  stopifnot(max(abs(pred$p_values - unlist(ref$ppa_pvalues)[names(pred$p_values)])) <= 0.06,
            max(abs(pred$observed - unlist(ref$ppa_observed)[names(pred$observed)])) <= 0.005)
}
if ("cd" %in% cases) {
  for (n in c(51, 41)) {
    ref <- read_ref(sprintf("cao_dowd/results_%d.json", n))
    fit <- scspill(load_california_cd(n), quantile_method = "linear", ci_method = "published")
    print(fit)
    stopifnot(fit$cd$rank == ref$k, abs(fit$cd$condition_number - ref$cond) < 0.03,
              max(abs(fit$effects_panel[, "CA"] - ref$te)) < 0.03,
              max(abs(fit$counterfactual - ref$sp)) < 0.03,
              max(abs(fit$pointwise_p_values[, "CA"] - ref$te_pvalue)) < 1e-12)
    for (state in c("AZ", "NV", "OR")) {
      stopifnot(max(abs(fit$spillover_panel[, state] - ref[[paste0("u", state)]])) < 0.03,
                max(abs(fit$pointwise_p_values[, state] - ref[[paste0("p", state)]])) < 1e-12)
    }
    if (n == 51) {
      rejects <- vapply(fit$inputs$time_post, function(t)
        test_hypothesis(fit, diag(n)[-1, ], period = t)$reject, logical(1))
      stopifnot(all(rejects == ref$spillover_test))
    }
  }
}
if ("sar" %in% cases) {
  for (panel in list(load_california(), load_sudan())) {
    california <- panel$treated_unit == "California"
    m <- if (california) 50000 else 100000
    for (cv in list(NULL, panel$covariates)) {
      fit <- scspill(panel, m_iter = m, burn = m/2, covariates = cv,
                     step_rho = if (california) 0.01 else 0.02, seed = 20251022)
      cat("K =", length(cv), "\n")
      print(fit)
      print(fit$mcmc_summary_table["rho", ])
      ranking <- sort(colMeans(abs(fit$spillover_panel[-seq_len(fit$inputs$T0), ])), decreasing = TRUE)
      if (!length(cv)) {
        # The repository compares the legacy R intervals only to this proxy.
        ref <- read_ref("values.json")[[tolower(panel$treated_unit)]]
        stopifnot(fit$rho_hat >= ref$rho_ci[1], fit$rho_hat <= ref$rho_ci[2])
      } else {
        stopifnot(fit$acc_rho >= 0.2, fit$acc_rho <= 0.7, fit$att <= -10)
        if (california) {
          stopifnot(fit$att >= -25, names(ranking)[1] == "Nevada", ranking[1] >= 3 * ranking[2],
                    fit$alpha_hat["Nevada"] >= 0.1204, fit$alpha_hat["Nevada"] <= 0.2681)
        } else {
          stopifnot(fit$att >= -1000, setequal(names(ranking)[1:2], c("Egypt, Arab Rep.", "Kenya")))
        }
      }
    }
  }
}
if ("geweke" %in% cases) {
  report <- geweke_test(kernel = "simple", T0 = 8, N = 6, K = 1, p = 1,
    m_iid = 250000, m_mcmc = 250000, burn = 30000, a0 = 3, b0 = 1, step_rho = 0.5,
    batch_size = 8000, seed = 20251031)
  print(report$table)
  stopifnot(nrow(report$table) == 9, all(is.finite(report$table$z)),
            max(abs(report$table$z)) <= 3.5, report$n_flagged <= 1)
}
if ("mlsynth" %in% cases) {
  ref <- read_ref("mlsynth_cd/reference.json")
  synthetic <- function(panel) {
    list(method = "cd", df = as.data.frame(panel), outcome = "y", treat = "treated",
         unitid = "unit", time = "time")
  }
  for (name in names(ref$cases)) {
    case <- ref$cases[[name]]
    cfg <- if (startsWith(name, "ca")) load_california_cd(as.integer(substr(name, 3, 4))) else
      synthetic(ref$panels$synth_two_treated)
    fit <- do.call(scspill, c(list(config = cfg, ci_method = "published", quantile_method = "linear"),
                             case$options))
    units <- case$units
    scale <- max(abs(fit$inputs$Y0))
    B <- do.call(rbind, lapply(case$B[units], function(row) unlist(row[units])))
    effect_diff <- function(actual, expected) {
      max(abs(actual[, units] - do.call(cbind, expected[units]))) / scale
    }
    errors <- c(weights = max(abs(fit$scm_matrix[units, units] - B)),
      effects = effect_diff(fit$effects_panel, case$alpha),
      kappa = max(abs(vapply(fit$kappa_test, "[[", numeric(1), "statistic") -
                         case$kappa$statistic)) / scale)
    tests <- c(case$treatment_tests, case$spillover_tests)
    for (unit in names(tests)) {
      stopifnot(max(abs(fit$pointwise_p_values[, unit] - tests[[unit]]$p_value)) < 1e-12)
    }
    if (!is.null(case$sensitivity)) {
      for (key in c("w_sp", "w_pd")) {
        actual <- sort(abs(fit$cd$sensitivity[[key]]), decreasing = TRUE)
        errors[key] <- max(abs(actual - case$sensitivity[[paste0(key, "_sorted_abs")]]))
      }
    }
    if (!is.null(case$efficient)) {
      errors["efficient"] <- effect_diff(fit$cd$efficient$effects_panel, case$efficient$alpha)
    }
    cat(name, "\n")
    print(errors)
    stopifnot(max(errors) < 1e-4)
  }
  choices <- ref$selection$candidates
  fit <- scspill(synthetic(ref$panels$synth_homogeneous),
                 affected_units = choices$per_unit_3$affected_units)
  choice <- select_structure_by_kappa(fit, choices, statistic = "mean_norm")
  stopifnot(choice$best == ref$selection$best)
}
