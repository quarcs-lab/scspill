test_that("lattice, zero-based treatment indices and grid summaries match the design", {
  expect_equal(rowSums(rook_W(2, 3)), c(2, 3, 2, 2, 3, 2))
  expect_equal(make_w(6, c(0, 5)), c(1, 0, 0, 0, 0, 1))
  expect_error(paper_alpha(8))
  expect_error(mc_grid(Ns = 12), "perfect square")
  expect_error(summarize_many(list()), "No simulations")
  args <- list(grid = c(4, 4), T0 = 20, T1 = 4, rho = 0.3, sigma2 = 0.1, K = 1, beta = 1)
  res <- run_many_sim(2, args, seeds = 1:2, m_iter = 50, burn = 20, keep_full = TRUE)
  expect_identical(res[[1]], run_one_sim(dgp_args = args, m_iter = 50, burn = 20, keep_full = TRUE, seed = 1))
  expect_equal(dim(res[[1]]$draws$alpha_bscm), c(30, 16))
  expect_equal(res[[1]]$metrics$bias_ate[3], mean(res[[1]]$truth$tau_post - res[[1]]$per_time$scspill))
  out <- summarize_many(res)
  expect_equal(out$method, c("SCM", "BSCM", "SCSPILL"))
  expect_equal(out$rmse_point, sqrt((res[[1]]$metrics$mse_point + res[[2]]$metrics$mse_point) / 2))
  grid <- mc_grid(16, 12, 1, c(-0.3, 0.3), sims_per = 2, m_iter = 30, burn = 20, seed = 123)
  expect_equal(dim(grid), c(6, 8))
  expect_true(all(is.na(grid$cover95_point[grid$method == "SCM"])))
})

test_that("observed prior checks reproduce frozen California statistics", {
  p <- .panel(SCSPILLConfig(load_california()))
  stats <- ppc_stats(p$Yc[1:18, ], p$Y0[1:18], p$Wn, p$wn)
  expected <- c(131.500, 6.984, 17844.720, 0.945, 0.894, 0.810, 0.625, -0.396, -0.943)
  expect_lt(max(abs(stats - expected)), 0.005)
  expect_equal(unname(ppc_stats(p$Yc[1:2, ], p$Y0[1:2], p$Wn, p$wn)["ac2"]), 0)
})

test_that("prior checks and both Geweke kernels use explicit inputs", {
  p <- .panel(SCSPILLConfig(sar_args()))
  alpha <- rep(0.1, p$N)
  pred <- prior_predictive(p$Y0, p$Wn, p$wn, alpha, Yc_obs = p$Yc, X = p$X, n_draws = 25)
  expect_equal(dim(pred$stats), c(25, 9))
  expect_equal(unname(pred$p_values[1]), mean(pred$stats$yc_mean <= pred$observed[1]))
  grid <- data.frame(a0 = 2:3, b0 = 1, rho_lo = -0.4, rho_hi = 0.4, step_rho = 0.05)
  expect_equal(batch_means_variance(c(1:8, NA, Inf), 2), var(c(1.5, 3.5, 5.5, 7.5))/4)
  for (kernel in c("simple", "production")) {
    runs <- prior_sensitivity(p$Yc, p$Wn, p$wn, alpha, grid, p$X, 1, m_burn = 10,
                              m_keep = 15, thin = 2, kernel = kernel)
    expect_equal(dim(runs$table), c(6, 11))
    expect_length(runs$runs[[1]]$rho_draws, 15)
    expect_true(all(abs(runs$runs[[1]]$rho_draws) <= 0.4))
    rep <- geweke_test(kernel, T0 = 6, N = 4, K = 1, p = 1,
                       m_iid = 40, m_mcmc = 40, burn = 10, seed = 34)
    expect_equal(nrow(rep$table), if (kernel == "simple") 9 else 13)
    expect_equal(rep$n_flagged, sum(abs(rep$table$z) > rep$z_crit))
  }
})

test_that("production prior sensitivity respects open one-sided supports from the first draw", {
  p <- .panel(SCSPILLConfig(sar_args()))
  a <- rep(0.1, p$N)
  grid <- data.frame(a0 = 1, b0 = 1, step_rho = 0.02,
                     rho_lo = c(0.5, -0.7, 0, -0.8), rho_hi = c(0.8, -0.5, 0.8, 0))
  fits <- prior_sensitivity(p$Yc, p$Wn, p$wn, a, grid, m_burn = 0, m_keep = 150,
                            base_seed = 23, kernel = "production")
  for (i in seq_len(nrow(grid))) {
    rho <- fits$runs[[i]]$rho_draws
    expect_true(all(grid$rho_lo[i] < rho & rho < grid$rho_hi[i]))
    expect_gt(diff(range(rho)), 0)
  }
  expect_error(run_posterior_mcmc(p$Yc, p$Wn, p$wn, a, kernel = "production",
    rho_support = c(1, 1 + .Machine$double.eps), m_burn = 0, m_keep = 2), "rho_support")
})

test_that("Geweke requires nonempty, finite z scores to pass", {
  path <- tempfile(fileext = ".pdf")
  on.exit(unlink(path), add = TRUE)
  for (g in list(function(...) c(constant = 0), function(...) c(missing = NaN),
                 function(s, ...) c(rho = s$rho, constant = 0),
                 function(s, ...) c(rho = s$rho, missing = NaN))) {
    report <- geweke_test(T0 = 4, N = 4, K = 0, p = 0, m_iid = 30, m_mcmc = 30,
                          burn = 2, seed = 5, g_fn = g)
    expect_false(report$passed)
    expect_true(any(!is.finite(report$table$z)))
    expect_silent(plot_geweke(report, save = path))
    expect_equal(report$n_flagged, sum(abs(report$table$z) > report$z_crit, na.rm = TRUE))
  }
  no_factors <- geweke_test(T0 = 4, N = 4, K = 0, p = 0, m_iid = 30, m_mcmc = 30,
                            burn = 2, seed = 5)
  expect_false(any(c("beta_mean", "Eta_mean", "Gamma_mean") %in% no_factors$table$g))
  expect_equal(no_factors$passed, all(abs(no_factors$table$z) <= no_factors$z_crit))
})

test_that("all model and validation plot types write nonempty PDFs", {
  path <- tempfile(fileext = ".pdf")
  on.exit(unlink(path), add = TRUE)
  sar <- scspill(sar_args())
  cd <- scspill(cd_args(), affected_units = "B")
  for (x in list(sar, cd)) {
    specific <- if (x$method == "cd") c("spillover", "kappa", "sensitivity") else c("rho", "trace")
    for (kind in c("auto", "panel", "full", "gap", "effect", "weights", "spill_top", specific)) {
      plot(x, kind, save = path)
      expect_gt(file.size(path), 100)
    }
  }
  p <- sar$inputs
  pred <- prior_predictive(p$Y0, p$Wn, p$wn, sar$alpha_hat, Yc_obs = p$Yc, n_draws = 20)
  plot_prior_predictive(pred, save = path)
  expect_gt(file.size(path), 100)
  plot_geweke(geweke_test(m_iid = 30, m_mcmc = 30, burn = 10, seed = 1), save = path)
  expect_gt(file.size(path), 100)
})
