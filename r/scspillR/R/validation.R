#' SAR prior predictive checks and prior sensitivity
#'
#' The simple kernel uses independent standard normal factors, loadings and
#' beta. The production kernel uses the same transition as the main fit with
#' adaptation off. The simple kernel intersects the requested support with
#' the stability interval computed from Wn + wn alpha'.
#' @param Yc,Yc_obs Pre-treatment control outcomes (T0 by N).
#' @param Y0_pre Treated unit pre-treatment outcomes.
#' @param spatial_W,spatial_w Raw network and exposure weights in column order.
#' @param alpha Fixed synthetic control weights.
#' @param Wn,wn Normalized weights.
#' @param X Optional T0 by N by K covariate array.
#' @param p Factor count.
#' @param a0,b0 Inverse gamma shape and scale.
#' @param rho_support Optional finite lower and upper bounds for rho. The
#'   production posterior chain starts at zero if strictly inside the interval
#'   and at the midpoint otherwise.
#' @param step_rho Proposal standard deviation.
#' @param n_draws Number of prior predictive draws.
#' @param seed,base_seed Seed for a single run or the first grid row.
#' @param m_burn,m_keep,thin Burn-in, retained draws and thinning interval.
#' @param kernel Either "simple" or "production".
#' @param grid Data frame with a0, b0, rho_lo, rho_hi and step_rho columns.
#' @return ppc_stats() returns nine named statistics. prior_predictive()
#'   returns simulated statistics, observed statistics and lower-tail
#'   probabilities. run_posterior_mcmc() returns a summary table and draws.
#'   prior_sensitivity() returns a combined table and individual runs.
#' @export
ppc_stats <- function(Yc, Y0_pre, Wn, wn) {
  # Autocorrelations use cross-sectional demeaning at each date.
  centered <- Yc - rowMeans(Yc)
  ac <- function(lag) {
    i <- seq_len(max(0, nrow(Yc) - lag))
    num <- colSums(centered[i, , drop = FALSE] * centered[i + lag, , drop = FALSE])
    mean(num / colSums(centered^2), na.rm = TRUE)
  }
  z <- scale(Yc)
  sv <- svd(sweep(Yc, 2, colMeans(Yc)), nu = 0, nv = 0)$d
  c(yc_mean = mean(Yc), log_yc_var = log(var(c(Yc)) + 1e-12),
    spatial_quadratic = mean((Yc %*% Wn) * Yc),
    corr_y0_wyc = .safe_cor(Y0_pre, drop(Yc %*% wn)),
    ac1 = ac(1), ac2 = ac(2), pve_pc1 = if (min(dim(Yc)) > 1) sv[1]^2 / sum(sv^2) else NaN,
    avg_skewness = mean(colMeans(z^3), na.rm = TRUE),
    avg_kurtosis = mean(colMeans(z^4), na.rm = TRUE) - 3)
}

.safe_cor <- function(x, y) {
  if (isTRUE(sd(x) > 0 && sd(y) > 0)) stats::cor(x, y) else NaN
}

.validation_data <- function(Yc, W, w, alpha, X, p, step, a0, b0, support,
                             kernel, stable = FALSE, beta_prior = "horseshoe") {
  .check(kernel %in% c("simple", "production"), "Unknown kernel.")
  .count(p)
  .positive(a0, "a0")
  .positive(b0, "b0")
  .positive(step, "step_rho")
  .check(length(w) == ncol(Yc) && all(is.finite(w)) && all(w >= 0) && sum(w) > 0, "Invalid spatial_w.")
  Wn <- .row_normalize(as.matrix(W))
  wn <- as.numeric(w) / sum(w)
  if (kernel == "simple" || stable) {
    ev <- eigen(Wn + tcrossprod(wn, alpha), only.values = TRUE)$values
    bound <- 0.95 / max(1e-12, Mod(ev))
    support <- if (is.null(support)) c(-bound, bound) else
      c(max(-bound, support[1]), min(bound, support[2]))
  }
  d <- .sar_data(Yc, alpha, wn, Wn, X, p, step, a0, b0, beta_prior, support)
  c(d, list(Wn = Wn, wn = wn, kernel = kernel))
}

.prior_state <- function(d) {
  s <- .initial_state(d)
  s$rho <- stats::runif(1, d$rho_support[1], d$rho_support[2])
  s$s2 <- .ig(d$a0, d$b0, clip = d$kernel == "production")
  if (d$kernel == "simple") {
    s$beta <- stats::rnorm(d$K)
    s$Eta[] <- stats::rnorm(d$N * d$p)
    s$Gamma[] <- stats::rnorm(d$p * d$T0)
    return(s)
  }
  if (d$p) {
    s$phi_g <- stats::runif(1, -1, 1)
    s$nu_s2_g <- .ig(0.5, 0.01)
    s$s2_g <- .ig(0.5, 1 / s$nu_s2_g)
    s$nu_omega <- .ig(0.5, rep(0.01, d$p))
    s$omega <- .ig(0.5, 1 / s$nu_omega)
    s$nu_s2_eta <- .ig(0.5, 0.01)
    s$s2_eta <- .ig(0.5, 1 / s$nu_s2_eta)
    s$Eta[] <- stats::rnorm(d$N * d$p, sd = rep(sqrt(s$s2_eta * s$omega), each = d$N))
    g <- numeric(d$p)
    for (i in seq_len(d$T0)) {
      g <- s$phi_g * g + stats::rnorm(d$p, sd = sqrt(s$s2_g))
      s$Gamma[, i] <- g
    }
  }
  if (d$K && d$beta_prior == "horseshoe") {
    s$nu_psi <- .ig(0.5, 0.01)
    s$psi2 <- .ig(0.5, 1 / s$nu_psi)
    s$nu_kappa <- .ig(0.5, rep(1 / s$psi2, d$K))
    s$kappa2 <- .ig(0.5, 1 / s$nu_kappa)
    s$beta <- stats::rnorm(d$K, sd = sqrt(s$kappa2))
  } else if (d$K) s$beta <- stats::rnorm(d$K, sd = 1000)
  s
}

.forward <- function(T0, A, rho, sigma2, mu) {
  N <- nrow(A)
  M <- diag(N) - rho * A
  rhs <- mu + matrix(stats::rnorm(N * T0, sd = sqrt(max(1e-12, sigma2))), N, T0)
  t(tryCatch(solve(M, rhs), error = function(e)
    solve(crossprod(M) + diag(1e-10, N), crossprod(M, rhs))))
}

.sim_state <- function(d, s) {
  mu <- s$Eta %*% s$Gamma
  if (d$K) mu <- mu + t(.xbeta(d, s$beta))
  .forward(d$T0, d$A, s$rho, s$s2, mu)
}

.simple_transition <- function(s, d) {
  MY <- d$Yc - s$rho * d$AYc
  s2 <- .clip(s$s2)
  xb <- if (d$K) .xbeta(d, s$beta) else 0
  draw <- function(V, rhs) {
    L <- t(chol(.sym(V) + diag(1e-12, nrow(V))))
    V %*% (rhs / s2) + L %*% matrix(stats::rnorm(length(rhs)), nrow(V))
  }
  if (d$p) {
    Y <- MY - xb
    V <- .inv(crossprod(s$Eta) / s2 + diag(d$p))
    s$Gamma <- draw(V, crossprod(s$Eta, t(Y)))
    U <- .inv(tcrossprod(s$Gamma) / s2 + diag(d$p))
    s$Eta <- t(draw(U, s$Gamma %*% Y))
  }
  fac <- t(s$Eta %*% s$Gamma)
  if (d$K) {
    V <- .inv(d$XtX / s2 + diag(d$K))
    s$beta <- c(draw(V, crossprod(d$X2, as.vector(t(MY - fac)))))
    xb <- .xbeta(d, s$beta)
  }
  resid <- MY - xb - fac
  s$s2 <- .ig(d$a0 + length(resid)/2, d$b0 + sum(resid^2)/2, clip = FALSE)
  ll <- function(r) {
    if (r < d$rho_support[1] || r > d$rho_support[2]) return(-Inf)
    mag <- Mod(1 - r * d$evA)
    if (min(mag) <= 1e-18) return(-Inf)
    d$T0 * sum(log(mag)) - sum((resid + (s$rho - r) * d$AYc)^2) / (2 * .clip(s$s2))
  }
  prop <- s$rho + d$step_rho * stats::rnorm(1)
  s$accepted <- log(stats::runif(1)) < ll(prop) - ll(s$rho)
  if (s$accepted) s$rho <- prop
  s
}

#' @rdname ppc_stats
#' @export
prior_predictive <- function(Y0_pre, spatial_W, spatial_w, alpha, Yc_obs = NULL,
                             X = NULL, p = 0, a0 = 3, b0 = 1, rho_support = NULL,
                             n_draws = 2000, seed = 123) {
  .count(n_draws, 1)
  Y <- matrix(0, length(Y0_pre), length(alpha))
  d <- .validation_data(Y, spatial_W, spatial_w, alpha, X, p, 0.05, a0, b0, rho_support, "simple")
  stats <- .with_seed(seed, t(replicate(n_draws, {
    s <- .prior_state(d)
    ppc_stats(.sim_state(d, s), Y0_pre, d$Wn, d$wn)
  })))
  obs <- pv <- NULL
  if (!is.null(Yc_obs)) {
    .check(identical(dim(Yc_obs), dim(Y)), "Incorrect Yc_obs shape.")
    obs <- ppc_stats(Yc_obs, Y0_pre, d$Wn, d$wn)
    pv <- vapply(names(obs), function(key) {
      sim <- stats[, key]
      if (is.finite(obs[key])) mean(sim[is.finite(sim)] <= obs[key]) else NaN
    }, numeric(1))
  }
  list(stats = as.data.frame(stats), observed = obs, p_values = pv)
}

#' @rdname ppc_stats
#' @export
run_posterior_mcmc <- function(Yc_obs, spatial_W, spatial_w, alpha, X = NULL, p = 0,
                               a0 = 1, b0 = 1, rho_support = NULL, step_rho = 0.05,
                               m_burn = 5000, m_keep = 20000, thin = 1, seed = 123,
                               kernel = "simple") {
  .count(m_burn)
  .count(m_keep, 1)
  .count(thin, 1)
  d <- .validation_data(Yc_obs, spatial_W, spatial_w, alpha, X, p, step_rho, a0, b0,
                        rho_support, kernel)
  iters <- m_burn + m_keep * thin
  .with_seed(seed, {
    if (kernel == "production") {
      post <- .sar_chain(d, iters, m_burn, adapt = FALSE)
      keep <- 1 + (seq_len(m_keep) - 1) * thin
      draws <- cbind(rho = post$rho, sigma2 = post$sigma2, post$beta)[keep, , drop = FALSE]
      acc <- post$acc_rho
    } else {
      s <- .prior_state(d)
      s$Eta[] <- s$Gamma[] <- 0
      draws <- matrix(0, m_keep, 2 + d$K)
      moved <- 0
      for (i in seq_len(iters)) {
        s <- .simple_transition(s, d)
        if (i <= m_burn) next
        moved <- moved + s$accepted
        if ((i - m_burn) %% thin == 0) {
          draws[(i - m_burn)/thin, ] <- c(s$rho, s$s2, s$beta)
        }
      }
      acc <- moved / (m_keep * thin)
    }
    colnames(draws) <- c("rho", "sigma2", if (d$K) sprintf("beta[%d]", seq_len(d$K)))
    tab <- .mcmc_summary(as.list(as.data.frame(draws)))
    list(table = data.frame(parameter = rownames(tab), tab[c("mean", "sd", "q025", "q975")],
                            row.names = NULL),
         rho_draws = draws[, 1], sigma2_draws = draws[, 2],
         meta = list(kernel = kernel, m_burn = m_burn, m_keep = m_keep, thin = thin,
                     a0 = a0, b0 = b0, rho_support = rho_support, step_rho = step_rho,
                     seed = seed, accept_rate = acc))
  })
}

#' @rdname ppc_stats
#' @export
prior_sensitivity <- function(Yc_obs, spatial_W, spatial_w, alpha, grid, X = NULL, p = 0,
                              m_burn = 5000, m_keep = 20000, thin = 1, base_seed = 1000,
                              kernel = "simple") {
  keys <- c("step_rho", "rho_hi", "rho_lo", "b0", "a0")
  .check(is.data.frame(grid) && nrow(grid) > 0 && all(keys %in% names(grid)),
         "Missing prior grid columns.")
  runs <- lapply(seq_len(nrow(grid)), function(i) {
    row <- grid[i, ]
    run_posterior_mcmc(Yc_obs, spatial_W, spatial_w, alpha, X, p, row$a0, row$b0,
                       c(row$rho_lo, row$rho_hi), row$step_rho, m_burn, m_keep, thin,
                       base_seed + i - 1, kernel)
  })
  table <- do.call(rbind, lapply(seq_along(runs), function(i)
    data.frame(grid_row = i - 1, grid[rep(i, nrow(runs[[i]]$table)), keys],
               runs[[i]]$table, row.names = NULL)))
  list(table = table, runs = runs)
}
