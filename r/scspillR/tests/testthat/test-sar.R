test_that("SAR paths satisfy the identification equations with planted truth", {
  d <- scspill_sim_dgp(20, 6, 16, rook_W(4, 4), make_w(16), -0.35, 0.1,
                       paper_alpha(16), 2, c(1, -2), seed = 34, keep_internals = TRUE)
  a <- d$truth$alpha
  expect_equal(drop(d$Yc_pre %*% a), d$Y0_pre)
  cf <- treated_counterfactual(d$Y0_post, d$Yc_post, d$Wn, d$wn, a, -0.35)
  expect_equal(cf, d$truth$y0_cf_post)
  expect_equal(d$Y0_post - cf, d$truth$tau_post)
  expect_equal(spillover_effects(d$Y0_post, d$Yc_post, d$Wn, d$wn, a, 0),
               matrix(0, 6, 16))
  expect_equal(treated_counterfactual(d$Y0_post, d$Yc_post, d$Wn, d$wn, a, 0),
               drop(d$Yc_post %*% a))
})

test_that("posterior effects agree with direct solves, including a defective network", {
  p <- .panel(SCSPILLConfig(sar_args()))
  a <- matrix(sin(1:40), 8) / 5
  r <- seq(-0.4, 0.3, length.out = 8)
  expect_error(.posterior_effects(p, a[-1, ], r, colMeans(a), mean(r)), "counts")
  for (defective in c(FALSE, TRUE)) {
    if (defective) p$Wn <- 1 * (col(p$Wn) - row(p$Wn) == 1)
    for (propagate in c(TRUE, FALSE)) {
      out <- .posterior_effects(p, a, r, colMeans(a), mean(r), propagate_alpha = propagate,
                                max_draws = 4)
      idx <- c(1, 3, 6, 8)
      gaps <- sapply(idx, function(i) p$Y0 - treated_counterfactual(p$Y0, p$Yc, p$Wn,
        p$wn, if (propagate) a[i, ] else colMeans(a), r[i]))
      expect_equal(unname(out$att_draws), unname(colMeans(gaps[13:16, ])), tolerance = 1e-10)
      expect_equal(unname(out$cf_mean), unname(p$Y0 - rowMeans(gaps)), tolerance = 1e-10)
    }
  }
})

test_that("SAR returns both stages and local seeded runs are reproducible", {
  set.seed(813)
  saved <- .Random.seed
  cfg <- SCSPILLConfig(sar_args(), p_factors = 2, max_effect_draws = 17)
  res <- SCSPILL(cfg)$fit()
  expect_identical(.Random.seed, saved)
  expect_equal(fit(SCSPILL(cfg))$rho_draws, res$rho_draws)
  expect_equal(dim(res$alpha_draws), c(70, 5))
  expect_equal(dim(res$sar_posterior$beta), c(70, 1))
  expect_true(all(abs(res$rho_draws) < 0.95))
  expect_equal(res$effects_detail$n_draws_used, 17)
  expect_equal(res$att, mean(tail(res$gap, 4)))
  expect_equal(res$att_ci, .quant(res$effects_detail$att_draws, 0.95))
  expect_equal(res$alpha_hat, colMeans(res$alpha_draws))
  expect_equal(sum(res$scm_weights), 1)
  expect_equal(res$pre_rmse, sqrt(mean(res$gap[1:12]^2)))
  expect_equal(rownames(diagnostics(res, which_alpha = "E")), c("rho", "sigma2", "alpha[E]", "beta[x]"))
  expect_error(diagnostics(res, which_beta = "bad"), "covariate")
  expect_true(res$rho_ess >= 1 && res$rho_ess <= 70)
})

test_that("both fit interfaces use the current config and preserve independent copies", {
  model <- SCSPILL(sar_args())
  original <- model
  model$config$m_iter <- 120
  expect_length(original$fit()$rho_draws, 70)
  expect_length(model$fit()$rho_draws, 90)
  expect_identical(model$fit()$rho_draws, fit(model)$rho_draws)
  model$config$burn <- 120
  expect_error(model$fit(), "burn")
  expect_error(fit(model), "burn")
  model$config <- SCSPILLConfig(cd_args())
  expect_identical(model$method, "cd")
  expect_identical(model$fit()$att, fit(model)$att)
})

test_that("only pre-periods enter sampling and the constant-step option is honored", {
  cfg <- sar_args()
  cfg$p_factors <- 0
  cfg$adapt_rho <- FALSE
  cfg$beta_prior <- "ridge"
  a <- scspill(cfg)
  cfg$df$y[cfg$df$time > 12] <- 999
  b <- scspill(cfg)
  expect_equal(a$alpha_draws, b$alpha_draws)
  expect_equal(a$rho_draws, b$rho_draws)
  expect_false(isTRUE(all.equal(a$att, b$att)))
  expect_equal(a$sar_posterior$step_rho_final, 0.05)
  out <- scspill(cfg, covariates = NULL, m_iter = 10, burn = 9)
  expect_null(out$sar_posterior$beta)
  expect_equal(out$rho_ess, 1)
  expect_equal(out$att_ci, rep(out$att, 2))
})

test_that("real case-study fits use all covariates and nontrivial SCM weights", {
  for (panel in list(load_california(), load_sudan())) {
    res <- scspill(panel, m_iter = 50, burn = 25, seed = 1)
    expect_true(all(is.finite(res$rho_draws)))
    expect_equal(ncol(res$sar_posterior$beta), length(panel$covariates))
    expect_equal(colnames(res$spillover_panel), names(panel$spatial_w))
    expect_gt(sd(res$scm_weights), 0.001)
  }
})

test_that("end-to-end SAR recovers both signs on planted panels with numeric IDs", {
  for (r in c(-0.4, 0.4)) {
    d <- scspill_sim_dgp(40, 8, 16, rook_W(4, 4), make_w(16), r, 0.1,
                         paper_alpha(16), K = 1, beta = 1, seed = 32)
    df <- expand.grid(period = 1:48, id = 0:16)
    df$y <- c(d$Y0_pre, d$Y0_post, rbind(d$Yc_pre, d$Yc_post))
    df$x <- c(numeric(48), rbind(d$X_pre[, , 1], d$X_post[, , 1]))
    df$tr <- as.integer(df$period > 40 & df$id == 0)
    x <- scspill(df = df, unitid = "id", time = "period", outcome = "y", treat = "tr",
                 spatial_w = d$wn, spatial_W = d$Wn, covariates = "x", p_factors = 0,
                 m_iter = 1000, burn = 500, seed = 21)
    expect_lt(abs(x$rho_hat - r), 0.06)
    expect_lt(max(abs(x$alpha_hat - d$truth$alpha)), 0.001)
    expect_lt(abs(x$att - mean(d$truth$tau_post)), 0.04)
  }
})
