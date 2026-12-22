#' Simulate a panel with spatial spillovers
#' @param nrow,ncol Rook lattice dimensions in row-major order.
#' @param normalize Row-normalize the rook adjacency matrix.
#' @param N Number of donors.
#' @param treated Zero-based donor indices linked to treatment, as in Python.
#' @param T0,T1 Pre- and post-period counts.
#' @param W,w Network and exposure weights, normalized internally.
#' @param rho,sigma2 Spillover intensity and innovation variance.
#' @param alpha Planted synthetic weights.
#' @param K,beta Number of covariates and corresponding coefficients.
#' @param seed Optional integer seed.
#' @param mu_tau,sd_tau Mean and standard deviation of post-period effects.
#' @param keep_internals Retain the innovations.
#' @return rook_W() returns a matrix, make_w() and paper_alpha() return
#'   vectors. scspill_sim_dgp() returns observed outcomes, covariates, weights
#'   and truth including post-period counterfactuals and direct effects.
#' @export
rook_W <- function(nrow, ncol, normalize = FALSE) {
  .count(nrow, 1)
  .count(ncol, 1)
  i <- seq_len(nrow * ncol) - 1L
  W <- 1 * (abs(outer(i %/% ncol, i %/% ncol, "-")) +
            abs(outer(i %% ncol, i %% ncol, "-")) == 1)
  if (normalize) .row_normalize(W) else W
}

#' @rdname rook_W
#' @export
make_w <- function(N, treated = 0:3) {
  .count(N, 1)
  .check(all(treated %in% (seq_len(N) - 1)), "treated requires zero-based indices in [0, N).")
  as.numeric((seq_len(N) - 1) %in% treated)
}

#' @rdname rook_W
#' @export
paper_alpha <- function(N) {
  .count(N, 10)
  c(0.5, -0.2, 0.4, 0.4, rep(0.1/6, 6), numeric(N - 10))
}

#' @rdname rook_W
#' @export
scspill_sim_dgp <- function(T0, T1, N, W, w, rho, sigma2, alpha, K = 0, beta = NULL,
                            seed = NULL, mu_tau = 1, sd_tau = 1, keep_internals = FALSE) {
  .count(T0, 1)
  .count(T1, 1)
  .count(N, 1)
  .count(K)
  .check(is.matrix(W) && all(dim(W) == N) && length(w) == N && length(alpha) == N,
         "Check W, w and alpha dimensions.")
  .check(!K || length(beta) == K, "Provide K coefficients in beta.")
  if (!K) beta <- numeric()
  Wn <- .row_normalize(W)
  wn <- if (sum(w) > 1e-12) w / sum(w) else w
  B <- diag(N) - rho * Wn
  A <- B - rho * tcrossprod(wn, alpha)
  .check(rcond(A) >= 1e-10 && rcond(B) >= 1e-10, "SAR system is near singular.")
  .with_seed(seed, {
    TT <- T0 + T1
    pre <- seq_len(T0)
    post <- T0 + seq_len(T1)
    X <- array(stats::rnorm(TT * N * K), c(TT, N, K))
    err <- matrix(stats::rnorm(TT * N, sd = sqrt(max(sigma2, 1e-12))), TT)
    rhs <- err
    if (K) rhs <- rhs + matrix(matrix(X, TT * N, K) %*% beta, TT)
    Yc0 <- t(solve(A, t(rhs)))
    Y00 <- drop(Yc0 %*% alpha)
    tau <- stats::rnorm(T1, mu_tau, sd_tau)
    Y01 <- Y00[post] + tau
    Yc1 <- t(solve(B, t(rhs[post, , drop = FALSE]) + rho * tcrossprod(wn, Y01)))
    list(T0 = T0, T1 = T1, N = N, K = K, Y0_pre = Y00[pre], Y0_post = Y01,
         Yc_pre = Yc0[pre, , drop = FALSE], Yc_post = Yc1,
         X_pre = if (K) X[pre, , , drop = FALSE], X_post = if (K) X[post, , , drop = FALSE],
         Wn = Wn, wn = wn, errors = if (keep_internals) err,
         truth = list(rho = rho, sigma2 = sigma2, alpha = alpha, beta = beta,
                      tau_post = Y01 - Y00[post], y0_cf_post = Y00[post]))
  })
}

.resolve_dgp <- function(args, seed) {
  .check(is.list(args) && length(args) > 0, "Supply dgp or dgp_args.")
  if (is.null(args$W)) {
    .check(length(args$grid) == 2, "Supply W or grid.")
    args$W <- rook_W(args$grid[1], args$grid[2])
  }
  args$grid <- NULL
  if (is.null(args$N)) args$N <- nrow(args$W)
  if (is.null(args$w)) args$w <- make_w(args$N, if (is.null(args$treated)) 0:3 else args$treated)
  args$treated <- NULL
  if (is.null(args$alpha)) args$alpha <- paper_alpha(args$N)
  args$seed <- seed
  do.call(scspill_sim_dgp, args)
}

.sim_metrics <- function(te, truth, method, intervals = NULL, ate = NULL) {
  error <- truth - te
  ca <- cp <- NA_real_
  if (!is.null(ate)) {
    b <- .quant(ate, 0.95)
    ca <- as.numeric(b[1] <= mean(truth) && mean(truth) <= b[2])
    cp <- mean(intervals[1, ] <= truth & truth <= intervals[2, ])
  }
  data.frame(bias_ate = mean(error), mse_ate = mean(error)^2, bias_point = mean(error),
             mse_point = mean(error^2), cover95_ate = ca, cover95_point = cp, method = method)
}

#' Monte Carlo comparison of SCM, BSCM and SCSPILL
#'
#' Bias is truth minus estimate. The SAR step uses zero factors and a fixed
#' proposal as in the Python simulation design. Grid defaults are large.
#' @param dgp A simulated panel from scspill_sim_dgp().
#' @param dgp_args Arguments for scspill_sim_dgp(), optionally with grid
#'   and treated instead of W and w. Planted weights default to paper_alpha().
#' @param m_iter,burn,step_rho,a0,b0 Sampler settings.
#' @param seed Master seed.
#' @param keep_full Retain truth, draws and period-level results.
#' @param backend "auto" or "R".
#' @param n_sims Number of replications.
#' @param seeds Optional vector of n_sims integer seeds.
#' @param n_jobs Number of workers. NULL reads SCSPILL_NWORKERS.
#' @param ... Other run_one_sim() options.
#' @param results List returned by run_many_sim().
#' @param Ns,T0s,T1,rhos Grid dimensions, post-period count and intensities.
#' @param sims_per Replications per grid cell.
#' @param K,beta,sigma2,treated DGP settings as in scspill_sim_dgp() and make_w().
#' @param progress Print progress per cell.
#' @param directory Directory with the original mc_study_*.csv files.
#' @return A single list with metrics, a list of replications, or a summary
#'   data frame for summarize_many(), mc_grid() and load_r_mc_reference().
#' @export
run_one_sim <- function(dgp = NULL, dgp_args = NULL, m_iter = 2000, burn = 1000,
                        step_rho = 0.02, a0 = 1, b0 = 1, seed = NULL,
                        keep_full = FALSE, backend = "auto") {
  .check(backend %in% c("auto", "R"), "Unsupported backend.")
  .count(m_iter, 1)
  .count(burn)
  .check(m_iter > burn, "burn must be less than m_iter.")
  seeds <- .with_seed(seed, sample.int(.Machine$integer.max, 2))
  if (is.null(dgp)) dgp <- .resolve_dgp(dgp_args, seeds[1])
  x <- dgp
  n <- x$N
  scm <- .simplex(c(x$Y0_pre, numeric(n)), rbind(x$Yc_pre, diag(1e-4, n)))$w
  te_scm <- x$Y0_post - drop(x$Yc_post %*% scm)
  .with_seed(seeds[2], {
    a <- .alpha(x$Y0_pre, x$Yc_pre, m_iter, burn)
    bscm <- x$Y0_post - tcrossprod(x$Yc_post, a$draws)
    d <- .sar_data(x$Yc_pre, a$alpha_hat, x$wn, x$Wn, x$X_pre, 0, step_rho, a0, b0)
    s <- .sar_chain(d, m_iter, burn, adapt = FALSE)
    # Only the treated path enters the Monte Carlo scores.
    gap <- .effect_draws(x$Y0_post, x$Yc_post, x$Wn, x$wn, a$draws, s$rho)$gap
    ate <- rowMeans(gap)
    truth <- x$truth$tau_post
    te_b <- rowMeans(bscm)
    te_s <- colMeans(gap)
    bci <- matrix(apply(bscm, 1, .quant, ci = 0.95), 2)
    sci <- matrix(apply(gap, 2, .quant, ci = 0.95), 2)
    metrics <- rbind(.sim_metrics(te_scm, truth, "SCM"),
                     .sim_metrics(te_b, truth, "BSCM", bci, colMeans(bscm)),
                     .sim_metrics(te_s, truth, "SCSPILL", sci, ate))
    list(metrics = metrics, truth = if (keep_full) x$truth,
         draws = if (keep_full) list(alpha_bscm = a$draws, rho = s$rho,
           ate = list(bscm = colMeans(bscm), scspill = ate)),
         per_time = if (keep_full) list(true = truth, scm = te_scm, bscm = te_b, scspill = te_s,
           ci = list(bscm = list(lower = bci[1, ], upper = bci[2, ]),
                     scspill = list(lower = sci[1, ], upper = sci[2, ]))))
  })
}

#' @rdname run_one_sim
#' @export
run_many_sim <- function(n_sims, dgp_args, seeds = NULL, n_jobs = 1, keep_full = FALSE, ...) {
  .count(n_sims, 1)
  if (is.null(seeds)) seeds <- sample.int(.Machine$integer.max, n_sims)
  if (is.null(n_jobs)) n_jobs <- as.integer(Sys.getenv("SCSPILL_NWORKERS", "1"))
  .check(length(seeds) == n_sims, "Need one seed per replication.")
  args <- list(dgp_args = dgp_args, keep_full = keep_full, ...)
  worker <- function(s, args) do.call(run_one_sim, c(list(seed = s), args))
  if (n_jobs <= 1) return(lapply(seeds, worker, args = args))
  if (.Platform$OS.type == "unix" && !interactive()) {
    result <- parallel::mclapply(seeds, worker, args = args, mc.cores = min(n_sims, n_jobs),
                                 mc.set.seed = FALSE)
    .check(all(vapply(result, is.list, logical(1))), "A simulation worker failed.")
    return(result)
  }
  pool <- parallel::makeCluster(min(n_sims, n_jobs))
  on.exit(parallel::stopCluster(pool))
  parallel::parLapply(pool, seeds, worker, args = args)
}

#' @rdname run_one_sim
#' @export
summarize_many <- function(results) {
  .check(length(results) > 0, "No simulations to summarize.")
  x <- do.call(rbind, lapply(results, "[[", "metrics"))
  do.call(rbind, lapply(c("SCM", "BSCM", "SCSPILL"), function(method) {
    cols <- x[x$method == method, setdiff(names(x), "method"), drop = FALSE]
    avg <- colMeans(cols, na.rm = TRUE)
    sds <- vapply(cols, sd, numeric(1), na.rm = TRUE)
    names(sds) <- paste0(names(sds), "_sd")
    data.frame(method = method, as.list(avg), as.list(sds), rmse_ate = sqrt(avg[["mse_ate"]]),
               rmse_point = sqrt(avg[["mse_point"]]), n_sims = nrow(cols))
  }))
}

#' @rdname run_one_sim
#' @export
mc_grid <- function(Ns = c(16, 36, 64), T0s = c(20, 50), T1 = 10,
                    rhos = c(-0.8, -0.3, -0.1, 0, 0.1, 0.3, 0.8),
                    sims_per = 1000, K = 1, beta = 1, sigma2 = 0.1, treated = 0:3,
                    m_iter = 6000, burn = 1000, step_rho = 0.05, n_jobs = 1,
                    seed = NULL, backend = "auto", progress = FALSE) {
  .check(all(sqrt(Ns) %% 1 == 0), "Each N must be a perfect square.")
  grid <- expand.grid(rho = rhos, T0 = T0s, N = Ns)
  seeds <- .with_seed(seed, matrix(sample.int(.Machine$integer.max, sims_per * nrow(grid)), sims_per))
  do.call(rbind, lapply(seq_len(nrow(grid)), function(i) {
    row <- grid[i, ]
    args <- list(grid = rep(sqrt(row$N), 2), treated = treated, T0 = row$T0, T1 = T1,
                 rho = row$rho, sigma2 = sigma2, K = K, beta = beta)
    runs <- run_many_sim(sims_per, args, seeds[, i], n_jobs, m_iter = m_iter, burn = burn,
                         step_rho = step_rho, backend = backend)
    if (progress) message("Finished grid cell ", i, " of ", nrow(grid))
    data.frame(N = row$N, T0 = row$T0, T1 = T1, rho = row$rho,
      summarize_many(runs)[c("method", "bias_point", "rmse_point", "cover95_point")])
  }))
}

#' @rdname run_one_sim
#' @export
load_r_mc_reference <- function(directory) {
  files <- list.files(directory, pattern = "^mc_study_.*[.]csv$", full.names = TRUE)
  .check(length(files) > 0, "No mc_study_*.csv files found.")
  x <- do.call(rbind, lapply(files, utils::read.csv))
  x$method[x$method == "Proposed"] <- "SCSPILL"
  x
}
