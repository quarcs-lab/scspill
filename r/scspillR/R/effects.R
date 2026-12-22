.robust_solve <- function(A, B) {
  for (jitter in c(0, 10^(-12:-7))) {
    out <- tryCatch(solve(A + diag(jitter, nrow(A)), B, tol = 0), error = function(e) NULL)
    if (!is.null(out)) return(out)
  }
  .pinv(A) %*% B
}

.pinv <- function(A, tol = 1e-15) {
  f <- svd(A)
  keep <- f$d > max(f$d) * tol
  f$v[, keep, drop = FALSE] %*% (t(f$u[, keep, drop = FALSE]) / f$d[keep])
}

#' Evaluate the SAR identification equations at fixed parameters
#' @param Y0 Observed treated outcomes.
#' @param Yc Observed control outcomes, periods by donors.
#' @param Wn,wn Normalized donor network and treated exposure vector.
#' @param alpha Synthetic weights in the same order as Yc columns.
#' @param rho Spillover intensity.
#' @return A periods by donors matrix of control counterfactuals or
#'   spillovers, or the treated counterfactual vector.
#' @export
counterfactual_controls <- function(Y0, Yc, Wn, wn, alpha, rho) {
  Yc <- as.matrix(Yc)
  n <- ncol(Yc)
  .check(length(Y0) == nrow(Yc) && length(wn) == n && length(alpha) == n &&
           is.matrix(Wn) && all(dim(Wn) == n) && length(rho) == 1, "Incompatible SAR inputs.")
  B <- diag(n) - rho * Wn
  t(.robust_solve(B - rho * tcrossprod(wn, alpha),
                  B %*% t(Yc) - rho * tcrossprod(wn, Y0)))
}

#' @rdname counterfactual_controls
#' @export
treated_counterfactual <- function(Y0, Yc, Wn, wn, alpha, rho) {
  drop(counterfactual_controls(Y0, Yc, Wn, wn, alpha, rho) %*% alpha)
}

#' @rdname counterfactual_controls
#' @export
spillover_effects <- function(Y0, Yc, Wn, wn, alpha, rho) {
  Yc - counterfactual_controls(Y0, Yc, Wn, wn, alpha, rho)
}

.probs <- function(ci) c((1 - ci)/2, 1 - (1 - ci)/2)
.quant <- function(x, ci) quantile(x, .probs(ci), names = FALSE)

# Sherman-Morrison: u = rho (I-rho W)^(-1) w. The direct effect is
# (Y0 - Yc alpha)/(1 - alpha'u), and donor j receives u_j times that
# effect. Summarize one donor at a time to avoid an M x T x N draw cube.
.effect_draws <- function(Y0, Yc, Wn, wn, a, rho) {
  M <- length(rho)
  eig <- eigen(Wn)
  P <- eig$vectors
  lambda <- eig$values
  # Ill-conditioned eigensystems and near-poles use the full linear system.
  ok <- isTRUE(kappa(P, exact = TRUE) < 1e8)
  bad <- rep(!ok, M)
  u <- matrix(0, M, ncol(Yc))
  if (ok) {
    den <- 1 - outer(lambda, rho)
    bad <- colSums(Mod(den) < 1e-10) > 0
    den[, bad] <- 1
    u <- t(Re(P %*% (drop(solve(P, wn)) / den))) * rho
  }
  divisor <- 1 - rowSums(a * u)
  bad <- which(bad | abs(divisor) < 1e-10)
  divisor[bad] <- 1
  gap <- (matrix(Y0, M, nrow(Yc), byrow = TRUE) - tcrossprod(a, Yc)) / divisor
  fallback <- vector("list", length(bad))
  for (i in seq_along(bad)) {
    m <- bad[i]
    C <- counterfactual_controls(Y0, Yc, Wn, wn, a[m, ], rho[m])
    gap[m, ] <- Y0 - drop(C %*% a[m, ])
    fallback[[i]] <- Yc - C
  }
  list(gap = gap, u = u, bad = bad, fallback = fallback)
}

.posterior_effects <- function(panel, alpha_draws, rho_draws, alpha_hat, rho_hat,
                               ci = 0.95, propagate_alpha = TRUE, max_draws = NULL) {
  p <- panel
  if (propagate_alpha) .check(nrow(alpha_draws) == length(rho_draws), "Draw counts differ.")
  idx <- seq_along(rho_draws)
  if (!is.null(max_draws) && max_draws < length(idx)) {
    idx <- 1 + round(seq(0, length(idx) - 1, length.out = max_draws))
  }
  M <- length(idx)
  a <- if (propagate_alpha) alpha_draws[idx, , drop = FALSE] else
    matrix(alpha_hat, M, p$N, byrow = TRUE)
  draws <- .effect_draws(p$Y0, p$Yc, p$Wn, p$wn, a, rho_draws[idx])
  gap <- draws$gap
  post <- (p$T0 + 1):p$T
  att <- rowMeans(gap[, post, drop = FALSE])
  cf <- matrix(p$Y0, M, p$T, byrow = TRUE) - gap
  bounds <- apply(cf, 2, .quant, ci = ci)
  plugin <- treated_counterfactual(p$Y0, p$Yc, p$Wn, p$wn, alpha_hat, rho_hat)
  mid <- lo <- hi <- p$Yc
  for (j in seq_len(p$N)) {
    spills <- gap * draws$u[, j]
    for (i in seq_along(draws$bad)) spills[draws$bad[i], ] <- draws$fallback[[i]][, j]
    mid[, j] <- colMeans(spills)
    interval <- apply(spills, 2, .quant, ci = ci)
    lo[, j] <- interval[1, ]
    hi[, j] <- interval[2, ]
  }
  list(att = mean(att), att_ci = .quant(att, ci), att_draws = att,
       att_plugin = mean((p$Y0 - plugin)[post]),
       att_scm = mean((p$Y0 - drop(p$Yc %*% alpha_hat))[post]),
       cf_mean = colMeans(cf), cf_lower = bounds[1, ], cf_upper = bounds[2, ],
       spill_mean = mid, spill_lower = lo, spill_upper = hi, ci_level = ci,
       interval_kind = "bayesian", propagate_alpha = propagate_alpha, n_draws_used = M)
}

.run_sar <- function(p, cfg, rng = .rng) {
  pre <- seq_len(p$T0)
  Y <- p$Yc[pre, , drop = FALSE]
  X <- if (p$K) p$X[pre, , , drop = FALSE]
  if (cfg$verbose) message("Step 1: horseshoe weights")
  a <- .alpha(p$Y0[pre], Y, cfg$m_iter, cfg$burn, rng)
  if (cfg$verbose) message("Step 2: SAR conditional on mean weights")
  d <- .sar_data(Y, a$alpha_hat, p$wn, p$Wn, X, cfg$p_factors, cfg$step_rho,
                 cfg$a0, cfg$b0, cfg$beta_prior)
  s <- .sar_chain(d, cfg$m_iter, cfg$burn, cfg$adapt_rho, cfg$target_accept_rho, rng)
  if (p$K) colnames(s$beta) <- p$covariate_names
  if (cfg$verbose) message("Evaluating posterior effects")
  e <- .posterior_effects(p, a$draws, s$rho, a$alpha_hat, s$rho_hat,
                          cfg$ci, cfg$propagate_alpha, cfg$max_effect_draws)
  baseline <- .simplex(p$Y0[pre], Y)
  w <- setNames(baseline$w, p$control_labels)
  tab <- .diagnostics(a, s, which_beta = character())
  list(inputs = p, alpha_posterior = a, sar_posterior = s, effects = e,
       scm_weights = w, scm_solver = baseline$solver, mcmc_summary_table = tab)
}
