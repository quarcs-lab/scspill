.ess <- function(x) {
  n <- length(x)
  x <- x - mean(x)
  if (n < 4 || sum(x^2) <= 0) return(n)
  f <- fft(c(x, numeric(2^ceiling(log2(2 * n)) - n)))
  ac <- Re(fft(f * Conj(f), inverse = TRUE))
  lag <- seq(1, n - 2, 2)
  pairs <- (ac[lag + 1] + ac[lag + 2]) / ac[1]
  n / (1 + 2 * sum(pairs[cumprod(pairs > 0) == 1]))
}

.rhat <- function(x) {
  n <- floor(length(x)/2)
  if (n < 2) return(NaN)
  halves <- matrix(x[seq_len(2 * n)], n, 2)
  W <- mean(apply(halves, 2, var))
  if (W <= 0) return(NaN)
  sqrt((n - 1)/n + var(colMeans(halves)) / W)
}

.geweke_z <- function(x) {
  n <- length(x)
  a <- head(x, floor(n * 0.1))
  b <- tail(x, floor(n * 0.5))
  if (length(a) < 5) return(NaN)
  den <- sqrt(var(a) / .ess(a) + var(b) / .ess(b))
  if (den > 0) (mean(a) - mean(b)) / den else NaN
}

.mcmc_summary <- function(chains) {
  as.data.frame(do.call(rbind, lapply(chains, function(x) {
    ess <- .ess(x)
    qs <- quantile(x, c(0.025, 0.5, 0.975), names = FALSE)
    c(mean = mean(x), sd = sd(x), q025 = qs[1], q50 = qs[2], q975 = qs[3],
      ess = ess, rhat_split = .rhat(x), mcse = sd(x) / sqrt(ess), geweke_z = .geweke_z(x))
  })))
}

.diagnostics <- function(a, s, which_alpha = NULL, top_n_alpha = 6,
                         which_beta = NULL, top_n_beta = 6) {
  chains <- list(rho = s$rho, sigma2 = s$sigma2)
  if (is.null(which_alpha)) {
    which_alpha <- head(names(sort(abs(a$alpha_hat), decreasing = TRUE)), top_n_alpha)
  }
  for (label in as.character(which_alpha)) {
    .check(label %in% colnames(a$draws), "Unknown donor label: ", label)
    chains[[paste0("alpha[", label, "]")]] <- a$draws[, label]
  }
  if (is.null(which_beta)) which_beta <- head(colnames(s$beta), top_n_beta)
  for (label in which_beta) {
    .check(label %in% colnames(s$beta), "Unknown covariate: ", label)
    chains[[paste0("beta[", label, "]")]] <- s$beta[, label]
  }
  .mcmc_summary(chains)
}

#' Summarize retained SAR draws
#' @param result Fitted SAR result.
#' @param which_alpha,which_beta Donor or covariate names to include.
#' @param top_n_alpha,top_n_beta Default numbers of weights (by absolute
#'   posterior mean) and coefficients (in column order).
#' @return A data frame with posterior summaries, initial-positive-sequence
#'   ESS, single-chain split R-hat, MCSE and Geweke z.
#' @export
diagnostics <- function(result, which_alpha = NULL, top_n_alpha = 6,
                        which_beta = NULL, top_n_beta = 6) {
  .check(result$method == "sar", "diagnostics requires a SAR result.")
  .diagnostics(result$alpha_posterior, result$sar_posterior, which_alpha, top_n_alpha,
               which_beta, top_n_beta)
}
