#' @importFrom stats sd var quantile setNames fft
#' @importFrom utils head tail
#' @import graphics
#' @importFrom grDevices adjustcolor hcl.colors
NULL

fit_config <- function(cfg) {
  p <- .panel(cfg)
  sar <- cfg$method == "sar"
  pre <- seq_len(p$T0)
  if (sar) {
    model <- .with_seed(cfg$seed, .run_sar(p, cfg))
    e <- model$effects
    a <- model$alpha_posterior
    s <- model$sar_posterior
    w <- a$alpha_hat
    att_units <- setNames(e$att, p$treated_label)
    extra <- list(att_plugin = e$att_plugin, att_scm = e$att_scm, rho_hat = s$rho_hat)
    stats <- list(constraint = "unconstrained horseshoe weights (posterior mean)",
                  scm_simplex_weights = model$scm_weights, scm_solver = model$scm_solver,
                  rho_hat = s$rho_hat, acc_rho = s$acc_rho)
    specific <- list(sar = model, cd = NULL, alpha_posterior = a, sar_posterior = s,
      mcmc_summary_table = model$mcmc_summary_table, alpha_draws = a$draws, alpha_hat = w,
      rho_draws = s$rho, rho_hat = s$rho_hat, rho_ci = .quant(s$rho, cfg$ci),
      rho_ess = .ess(s$rho), acc_rho = s$acc_rho, scm_weights = model$scm_weights)
  } else {
    model <- .run_cd(p, cfg)
    e <- .cd_effects(model)
    w <- model$scm_matrix[1, as.character(p$control_labels)]
    att_units <- model$att_by_unit
    extra <- list(att_scm = e$att_scm, att_by_unit = att_units)
    stats <- list(constraint = "intercept-adjusted simplex SCM", intercept = unname(model$intercepts[1]))
    specific <- c(list(sar = NULL, cd = model, effect_matrix = p$A, scm_weights = NULL),
      model[c("effects_panel", "effect_ci", "pointwise_ci", "published_ci", "pointwise_p_values",
              "placebo_effects", "pre_residuals", "kappa_test", "scm_matrix", "intercepts")])
  }
  e$interval_label <- paste0(round(cfg$ci * 100), "% ", if (sar) "credible" else "confidence", " interval")
  gap <- p$Y0 - e$cf_mean
  denom <- mean(e$cf_mean[-pre])
  effects <- list(att = e$att, att_percent = if (denom != 0) 100 * e$att / denom else NaN,
                  additional_effects = extra)
  sst <- sum((p$Y0[pre] - mean(p$Y0[pre]))^2)
  metrics <- list(rmse_pre = sqrt(mean(gap[pre]^2)), rmse_post = sqrt(mean(gap[-pre]^2)),
                  r_squared_pre = if (sst > 0) 1 - sum(gap[pre]^2) / sst else NaN)
  weights <- list(donor_weights = w, weight_vector = unname(w),
    summary_stats = c(list(sum_of_weights = sum(w), n_donors = length(w),
      n_nonzero = sum(abs(w) > 1e-6), n_negative = sum(w < 0), max_abs_weight = max(abs(w))), stats))
  se <- if (sar && length(e$att_draws) > 1) sd(e$att_draws)
  inference <- list(method = if (sar) "bayesian_posterior" else paste0("cao_dowd_P_", cfg$reference_mode),
    confidence_level = cfg$ci, ci = e$att_ci, ci_lower = e$att_ci[1], ci_upper = e$att_ci[2],
    standard_error = se, se = se,
    details = if (sar) e else "Pointwise P tests and intervals only. No ATT confidence interval.")
  args <- if (sar) setdiff(names(.sar_defaults), c("spatial_w", "spatial_W")) else
    setdiff(names(.cd_defaults), c("unit_distances", "effect_matrix"))
  details <- list(method_name = paste0("SCSPILL/", cfg$method), is_recommended = TRUE,
                  parameters_used = cfg[c("method", "ci", args)])
  ts <- list(observed_outcome = p$Y0, counterfactual_outcome = e$cf_mean,
    estimated_gap = gap, time_periods = p$time_labels, intervention_time = p$time_post[1],
    counterfactual_lower = e$cf_lower, counterfactual_upper = e$cf_upper,
    prediction_interval_level = cfg$ci, prediction_interval_kind = e$interval_kind,
    has_prediction_interval = TRUE)
  result <- structure(c(list(method = cfg$method, inputs = p, effects_detail = e,
    method_details = details, effects = effects, fit_diagnostics = metrics, weights = weights,
    time_series = ts, inference = inference, treated_labels = p$treated_labels,
    unit_labels = p$unit_labels, att = e$att, att_by_unit = att_units, att_ci = e$att_ci,
    att_scm = e$att_scm, counterfactual = e$cf_mean, gap = gap, pre_rmse = metrics$rmse_pre,
    donor_weights = w, weight_vector = unname(w), spillover_panel = e$spill_mean,
    spillover_lower = e$spill_lower, spillover_upper = e$spill_upper,
    plot_config = cfg[c("top_n_spill", "counterfactual_color", "treated_color")]), specific),
    class = "SCSPILLResults")
  if (cfg$display_graphs || !identical(cfg$save, FALSE)) plot(result, kind = "panel", save = cfg$save)
  result
}

#' @export
print.SCSPILLResults <- function(x, ...) {
  cat("SCSPILL/", x$method, "  ", as.character(x$inputs$treated_label), "  ",
      x$inputs$T0, " pre / ", x$inputs$T1, " post\n", sep = "")
  cat("ATT =", format(x$att, digits = 6))
  if (x$method == "sar") {
    cat("  ", x$effects_detail$interval_label, " [",
        paste(format(x$att_ci, digits = 5), collapse = ", "), "]\n", sep = "")
    cat(sprintf("rho = %.5f  ESS = %.1f  acceptance = %.1f%%", x$rho_hat, x$rho_ess, 100 * x$acc_rho))
  } else {
    cat("  (pointwise inference only)\nExposure rank =", x$cd$rank)
  }
  cat("\n")
  invisible(x)
}
