#' Simulate the pre-treatment SAR equations
#' @param T0 Pre-period count.
#' @param Wn,wn Normalized spatial weights.
#' @param alpha,rho,sigma2 Synthetic weights, intensity and innovation variance.
#' @param X,beta Optional covariate array and coefficients.
#' @param Eta,Gamma Optional N by p loadings and p by T0 factors.
#' @return A T0 by N matrix of donor outcomes.
#' @export
simulate_yc_forward <- function(T0, Wn, wn, alpha, rho, sigma2, X = NULL,
                                beta = NULL, Eta = NULL, Gamma = NULL) {
  N <- nrow(Wn)
  mu <- matrix(0, N, T0)
  if (length(beta)) {
    .check(length(dim(X)) == 3 && all(dim(X) == c(T0, N, length(beta))), "Incompatible X.")
    mu <- t(matrix(matrix(X, T0 * N) %*% beta, T0))
  }
  if (length(Eta)) mu <- mu + Eta %*% Gamma
  .forward(T0, Wn + tcrossprod(wn, alpha), rho, sigma2, mu)
}

#' Geweke joint distribution test of the SAR sampler
#'
#' Compares marginal-conditional joint simulations against the successive
#' conditional simulator. Both use the stability interval based on
#' Wn + wn alpha'. Short chains and heavy-tailed moments can make z scores
#' unreliable. This is distinct from the single-chain Geweke diagnostic.
#' @param kernel "simple" or "production".
#' @param T0,N,K,p Periods, controls, covariates and latent factors.
#' @param spatial_W,spatial_w Spatial weights. Defaults to a chain graph and
#'   exposure of the first donor.
#' @param alpha,X,y0_pre Fixed synthetic weights, covariate array and treated
#'   path. Generated if omitted.
#' @param m_iid,m_mcmc,burn Independent simulations, retained transitions and burn-in.
#' @param a0,b0,step_rho,rho_support,beta_prior SAR prior and proposal settings.
#' @param g_fn Function with the arguments of default_g_fn returning a
#'   consistently named numeric vector of statistics.
#' @param batch_size Batch length for the MCMC variance estimate.
#' @param alpha_level,bonferroni Test size and multiplicity correction.
#' @param seed,verbose Optional seed and progress messages.
#' @param x Numeric series.
#' @param summary List with rho, sigma2, beta, Eta and Gamma.
#' @param Yc,Y0_pre Simulated donor outcomes and fixed treated path.
#' @param Wn,wn Normalized weights.
#' @return A report with table, threshold, flag count and passed indicator.
#'   Passing requires a nonempty table with finite z scores and no flags.
#'   Only finite scores beyond the threshold count towards n_flagged.
#'   batch_means_variance() returns an estimated variance of the mean.
#'   default_g_fn() returns the vector of test statistics.
#' @export
batch_means_variance <- function(x, batch_size = NULL) {
  x <- x[is.finite(x)]
  n <- length(x)
  if (is.null(batch_size)) batch_size <- max(2, floor(sqrt(n)))
  .count(batch_size, 1)
  a <- n %/% batch_size
  if (a < 2) return(if (n > 1) var(x)/n else NaN)
  var(colMeans(matrix(x[seq_len(a * batch_size)], batch_size))) / a
}

#' @rdname batch_means_variance
#' @export
default_g_fn <- function(summary, Yc, Y0_pre, Wn, wn) {
  avg <- function(x) if (length(x)) mean(x) else NaN
  c(rho = summary$rho, log_sigma2 = log(max(summary$sigma2, 1e-12)),
    yc_mean = mean(Yc), log_yc_var = log(max(var(c(Yc)), 1e-12)),
    spatial_quadratic = mean((Yc %*% Wn) * Yc),
    corr_y0_wyc = .safe_cor(Y0_pre, drop(Yc %*% wn)), beta_mean = avg(summary$beta),
    Eta_mean = avg(summary$Eta), Gamma_mean = avg(summary$Gamma))
}

.joint_stats <- function(n, d, g, burn = NULL) {
  iid <- is.null(burn)
  if (iid) burn <- 0 else s <- .prior_state(d)
  for (i in seq_len(n + burn)) {
    if (iid) s <- .prior_state(d)
    Y <- .sim_state(d, s)
    if (!iid) {
      d$Yc <- Y
      d$AYc <- tcrossprod(Y, d$A)
      s <- if (d$kernel == "simple") .simple_transition(s, d) else .sweep(s, d, d$step_rho)
    }
    if (i <= burn) next
    values <- g(s, Y)
    if (i == burn + 1) {
      .check(is.numeric(values) && length(names(values)) > 0 && !anyDuplicated(names(values)),
             "g_fn must return a named numeric vector.")
      out <- matrix(0, n, length(values), dimnames = list(NULL, names(values)))
    }
    .check(identical(names(values), colnames(out)), "g_fn changed statistics.")
    out[i - burn, ] <- values
  }
  out
}

#' @rdname batch_means_variance
#' @export
geweke_test <- function(kernel = "simple", T0 = 15, N = 8, K = 2, p = 1,
                        spatial_W = NULL, spatial_w = NULL, alpha = NULL, X = NULL,
                        y0_pre = NULL, m_iid = 20000, m_mcmc = 20000, burn = 5000,
                        a0 = 1, b0 = 1, step_rho = 0.05, rho_support = NULL,
                        beta_prior = "horseshoe", g_fn = default_g_fn,
                        batch_size = NULL, alpha_level = 0.05, bonferroni = TRUE,
                        seed = NULL, verbose = FALSE) {
  .count(m_iid, 2)
  .count(m_mcmc, 2)
  .count(burn)
  .positive(alpha_level, "alpha_level", 1)
  .with_seed(seed, {
    if (is.null(spatial_W)) spatial_W <- rook_W(1, N)
    if (is.null(spatial_w)) spatial_w <- make_w(N, 0)
    if (is.null(alpha)) alpha <- 0.4 * stats::rnorm(N)
    if (is.null(X) && K) X <- array(stats::rnorm(T0 * N * K), c(T0, N, K))
    .check(if (K) identical(dim(X), as.integer(c(T0, N, K))) else !length(X), "Incompatible X.")
    d <- .validation_data(matrix(0, T0, N), spatial_W, spatial_w, alpha, X, p,
                          step_rho, a0, b0, rho_support, kernel, TRUE, beta_prior)
    if (is.null(y0_pre)) y0_pre <- stats::rnorm(T0)
    g <- function(s, Y) {
      state <- list(rho = s$rho, sigma2 = s$s2, beta = s$beta, Eta = s$Eta, Gamma = s$Gamma)
      out <- unlist(g_fn(state, Y, y0_pre, d$Wn, d$wn))
      if (kernel == "production" && p) {
        out <- c(out, phi_g = s$phi_g, log_s2_g = log(s$s2_g), log_s2_eta = log(s$s2_eta))
      }
      if (kernel == "production" && K && beta_prior == "horseshoe") {
        out <- c(out, log_psi2 = log(s$psi2))
      }
      out
    }
    if (verbose) message("Marginal-conditional simulations")
    iid <- .joint_stats(m_iid, d, g)
    if (verbose) message("Successive-conditional simulations")
    chain <- .joint_stats(m_mcmc, d, g, burn)
    .check(identical(colnames(iid), colnames(chain)), "g_fn changed statistics.")
    if (identical(g_fn, default_g_fn)) {
      inactive <- c(if (!K) "beta_mean", if (!p) c("Eta_mean", "Gamma_mean"))
      keep <- !colnames(iid) %in% inactive
      iid <- iid[, keep, drop = FALSE]
      chain <- chain[, keep, drop = FALSE]
    }
    if (is.null(batch_size)) batch_size <- max(2, floor(sqrt(m_mcmc)))
    mi <- colMeans(iid, na.rm = TRUE)
    mc <- colMeans(chain, na.rm = TRUE)
    si <- sqrt(apply(iid, 2, var, na.rm = TRUE) / colSums(!is.na(iid)))
    sc <- sqrt(apply(chain, 2, batch_means_variance, batch_size = batch_size))
    z <- (mi - mc) / sqrt(si^2 + sc^2)
    table <- data.frame(g = names(mi), mean_iid = mi, mean_mcmc = mc, se_iid = si,
                        se_mcmc = sc, z = z, pval = 2 * stats::pnorm(-abs(z)), row.names = NULL)
    finite <- z[is.finite(z)]
    tests <- if (bonferroni) max(1, length(finite)) else 1
    z_crit <- stats::qnorm(1 - alpha_level / (2 * tests))
    n_flagged <- sum(abs(finite) > z_crit)
    list(table = table, kernel = kernel, m_iid = m_iid, m_mcmc = m_mcmc, burn = burn,
         batch_size = batch_size, rho_support = d$rho_support, z_crit = z_crit,
         n_flagged = n_flagged,
         passed = length(z) > 0 && length(finite) == length(z) && n_flagged == 0)
  })
}
