# Called by parity.py. Compare every retained draw, not just aggregate estimates.
library(scspillR)
args <- commandArgs(trailingOnly = TRUE)
setwd(args[1])
read <- function(key) as.matrix(read.csv(paste0(key, ".csv"), header = FALSE))
if (args[2] == "authors") {
  expected <- c(read("estimates"))
  errors <- numeric(length(expected))
  for (i in seq_along(expected)) {
    y <- read(paste0("example", i - 1))
    labels <- sprintf("U%02d", 0:50)
    df <- expand.grid(unit = labels, time = 0:50, stringsAsFactors = FALSE)
    df$y <- c(y)
    df$treated <- as.integer(df$unit == "U00" & df$time == 50)
    cfg <- list(df = df, outcome = "y", treat = "treated", unitid = "unit", time = "time",
                method = "cd", affected_units = labels[2:14])
    res <- scspill(cfg)
    errors[i] <- abs(res$att - expected[i])
    if (i == 2) {
      for (kind in c("range", "homogeneous")) {
        x <- if (kind == "range") res else scspill(cfg, spillover_structure = "homogeneous")
        stat <- x$kappa_test[[1]]
        stopifnot(max(abs(c(stat$statistic, stat$reference_statistics) - read(kind))) < 0.001)
      }
      loo <- scspill(cfg, reference_mode = "leave_one_period_out")
      test <- test_hypothesis(loo, diag(51)[1, ])
      refs <- c(read("loo"))
      stopifnot(max(abs(test$reference_statistics - refs)) < 0.001,
                abs(test$critical_value - sort(refs)[48]) < 0.001,
                test$p_value == mean(refs >= test$statistic))
    }
  }
  cat(sprintf("CD authors' six examples: max |effect diff| %.3g\n", max(errors)))
  stopifnot(max(errors) < 0.001)
} else if (length(args) == 2) {
  n <- as.integer(args[2])
  fit <- scspill(load_california_cd(n))
  compare <- function(key) {
    ref <- as.matrix(read.csv(paste0(key, ".csv"), row.names = 1, check.names = FALSE))
    stopifnot(identical(dimnames(ref), dimnames(fit[[key]])))
    max(abs(fit[[key]] - ref))
  }
  errors <- vapply(c("effects_panel", "pointwise_p_values", "placebo_effects", "scm_matrix"),
                   compare, numeric(1))
  joint <- vapply(fit$inputs$time_post, function(t)
    test_hypothesis(fit, diag(n)[-1, ], period = t)$p_value, numeric(1))
  diff <- abs(fit$att - read("att")[1])
  cat(sprintf("CD %d: |ATT diff| %.3g, max |effect diff| %.3g, max |P diff| %.3g\n",
              n, diff, errors[1], errors[2]))
  print(errors)
  stopifnot(diff < 0.001, errors[1] < 0.005, errors[2] < 1e-14, errors[3] < 0.005,
            errors[4] < 0.001, max(abs(joint - read("joint"))) < 1e-14,
            max(abs(vapply(fit$kappa_test, "[[", numeric(1), "p_value") - read("kappa"))) < 1e-14)
} else {
  p <- as.integer(args[2])
  k <- as.integer(args[3])
  propagate <- as.logical(args[5])
  case <- args[6]
  panel <- switch(case,
    California = load_california(), Sudan = load_sudan(),
    synthetic = list(df = read.csv("panel.csv"), unitid = "unit", time = "time",
      treat = "treated", outcome = "y", spatial_w = c(read("exposure")),
      spatial_W = unname(read("network")), covariates = if (k) paste0("x", seq_len(k) - 1)))
  cfg <- SCSPILLConfig(panel, m_iter = 80, burn = 30,
    p_factors = p, adapt_rho = propagate, propagate_alpha = propagate,
    beta_prior = args[4], ci = 0.9, max_effect_draws = 23)
  stream <- function(key) {
    values <- c(read(key))
    i <- 0
    function(n) {
      if (n == 0) return(i == length(values))
      ix <- i + seq_len(n)
      i <<- i + n
      stopifnot(i <= length(values))
      values[ix]
    }
  }
  z <- stream("z")
  g <- stream("g")
  u <- stream("u")
  sh <- stream("shape")
  rng <- list(normal = z, uniform = u, gamma = function(n, shape) {
    stopifnot(all(sh(n) == shape))
    g(n)
  })
  res <- scspillR:::.run_sar(scspillR:::.panel(cfg), cfg, rng)
  stopifnot(g(0), u(0), z(0), sh(0))
  a <- res$alpha_posterior
  s <- res$sar_posterior
  e <- res$effects
  arrays <- list(alpha = a$draws, s1 = a$sigma2, rho = s$rho, s2 = s$sigma2,
    att = e$att_draws, cf = e$cf_mean, lower = e$cf_lower, upper = e$cf_upper,
    spill = e$spill_mean, lo = e$spill_lower, hi = e$spill_upper,
    summary = c(s$acc_rho, s$step_rho_final, e$att_ci, e$att_plugin, e$att_scm))
  if (k) arrays$beta <- s$beta
  errors <- vapply(names(arrays), function(key) {
    expected <- read(key)
    actual <- as.matrix(arrays[[key]])
    stopifnot(identical(dim(expected), dim(actual)))
    max(abs(actual - expected))
  }, numeric(1))
  cat(sprintf("SAR %s p=%d K=%d %s: max absolute error %.3g\n", case, p, k, args[4], max(errors)))
  cat(sprintf("  Separate classical SCM comparator: max weight difference %.3g\n",
              max(abs(res$scm_weights - c(read("scm"))))))
  if (case == "synthetic") {
    stopifnot(max(errors) < 1e-8, max(abs(res$scm_weights - c(read("scm")))) < 1e-5)
  } else {
    print(errors)
    stopifnot(max(errors) < 1e-4)
  }
}
