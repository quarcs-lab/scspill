# Keep explicit seeds local. Without a seed, respect the caller's RNG stream.
.with_seed <- function(seed, expr) {
  if (is.null(seed)) return(force(expr))
  old <- get0(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  on.exit({
    if (is.null(old)) rm(".Random.seed", envir = .GlobalEnv)
    else assign(".Random.seed", old, envir = .GlobalEnv)
  })
  set.seed(seed)
  force(expr)
}

# A unit-scale gamma stream permits replay of the NumPy innovations in tests.
.rng <- list(normal = stats::rnorm, uniform = stats::runif, gamma = stats::rgamma)
.clip <- function(x) pmin(pmax(x, 1e-12), 1e12)
.ig <- function(shape, scale, rng = .rng, clip = TRUE) {
  x <- pmax(scale, 1e-300) / rng$gamma(length(scale), shape)
  if (clip) .clip(x) else x
}
.sym <- function(A) (A + t(A)) / 2
.inv <- function(A) solve(.sym(A), tol = 0)
.chol <- function(A) t(chol(.sym(A) + diag(1e-10, nrow(A))))

# Makalic-Schmidt local scales and global scale, shared by alpha and beta.
.hs_scales <- function(b, nu, tau2, nu_tau, prior_rate, rng) {
  local <- .ig(1, b^2 / 2 + 1 / nu, rng)
  nu <- .ig(1, 1 / local + 1 / tau2, rng)
  tau2 <- .ig((length(b) + 1) / 2, 1 / nu_tau + sum(1 / nu), rng)
  nu_tau <- .ig(1, 1 / tau2 + prior_rate, rng)
  list(local = local, nu = nu, tau2 = tau2, nu_tau = nu_tau)
}

.alpha <- function(y, X, iters, burn, rng = .rng) {
  n <- ncol(X)
  .check(nrow(X) == length(y) && length(y) >= 3, "Need at least three matching pre-periods.")
  # Standard deviations with denominator T0 - 1. No centering.
  sy <- max(sd(y), 1e-8)
  sx <- pmax(apply(X, 2, sd), 1e-8)
  y <- y / sy
  X <- sweep(X, 2, sx, "/")
  gram <- crossprod(X)
  score <- crossprod(X, y)
  hs <- list(local = rep(1, n), nu = rep(1, n), tau2 = 1, nu_tau = 1)
  s2 <- var(y)
  if (!is.finite(s2) || s2 <= 0) s2 <- 1
  nu_s <- 1
  draws <- matrix(0, iters - burn, n, dimnames = list(NULL, colnames(X)))
  sigma2 <- numeric(iters - burn)
  for (i in seq_len(iters)) {
    D <- gram
    diag(D) <- diag(D) + .clip(s2) / hs$local
    V <- .sym(solve(D, tol = 0))
    b <- drop(V %*% score + .chol(.clip(s2) * V) %*% rng$normal(n))
    hs <- .hs_scales(b, hs$nu, hs$tau2, hs$nu_tau, 1 / s2, rng)
    sse <- sum((y - X %*% b)^2)
    s2 <- .ig(1 + length(y)/2, 1 / hs$nu_tau + 1 / nu_s + sse / 2, rng)
    nu_s <- .ig(1, 1 / s2 + 0.01, rng)
    if (i > burn) {
      draws[i - burn, ] <- b
      sigma2[i - burn] <- s2
    }
  }
  draws <- sweep(draws, 2, sy / sx, "*")
  list(draws = draws, alpha_hat = colMeans(draws), sigma2 = sigma2, iters = iters, burn = burn)
}

.sar_data <- function(Yc, alpha, w, W, X = NULL, p = 1, step_rho = 0.05,
                      a0 = 1, b0 = 1, beta_prior = "horseshoe", rho_support = NULL) {
  n <- ncol(Yc)
  T0 <- nrow(Yc)
  .check(length(alpha) == n && length(w) == n && all(dim(W) == n), "Spatial dimension mismatch.")
  A <- W + tcrossprod(w, alpha)
  if (is.null(rho_support)) {
    bound <- 0.95 / max(1, Mod(eigen(W, only.values = TRUE)$values))
    rho_support <- c(-bound, bound)
  }
  .check(is.numeric(rho_support) && length(rho_support) == 2 && all(is.finite(rho_support)) &&
         rho_support[1] < rho_support[2], "Invalid rho_support.")
  rho_init <- if (rho_support[1] < 0 && rho_support[2] > 0) 0 else mean(rho_support)
  .check(rho_support[1] < rho_init && rho_init < rho_support[2],
         "rho_support has no representable interior point.")
  K <- if (is.null(X)) 0L else dim(X)[3]
  if (K) .check(all(dim(X)[1:2] == dim(Yc)), "X must have dimensions T0 x N x K.")
  # Stack all donors in each period before moving to the next period.
  X2 <- if (K) matrix(aperm(X, c(2, 1, 3)), n * T0, K) else matrix(0, n * T0, 0)
  list(Yc = Yc, AYc = tcrossprod(Yc, A), A = A,
       evA = eigen(A, only.values = TRUE)$values, X2 = X2, XtX = crossprod(X2),
       K = K, p = p, T0 = T0, N = n, rho_support = rho_support, rho_init = rho_init, a0 = a0,
       b0 = b0, beta_prior = beta_prior, step_rho = step_rho)
}

.initial_state <- function(d) {
  list(rho = d$rho_init, s2 = 1, beta = numeric(d$K), Eta = matrix(0, d$N, d$p),
       Gamma = matrix(0, d$p, d$T0), phi_g = 0, s2_g = 1, nu_s2_g = 1,
       omega = rep(1, d$p), nu_omega = rep(1, d$p), s2_eta = 1, nu_s2_eta = 1,
       kappa2 = rep(1, d$K), nu_kappa = rep(1, d$K), psi2 = 1, nu_psi = 1)
}

# gamma_0 is fixed at zero. Scalar recursion avoids many tiny LAPACK calls.
.ffbs <- function(Y, H, s2, phi, s2_g, rng) {
  T0 <- nrow(Y)
  p <- ncol(H)
  info <- crossprod(H) / s2
  score <- crossprod(H, t(Y)) / s2
  G <- matrix(0, p, T0)
  if (p == 1L) {
    m <- v <- pred <- numeric(T0)
    last_m <- last_v <- 0
    for (i in seq_len(T0)) {
      pred[i] <- phi^2 * last_v + s2_g
      last_v <- v[i] <- 1 / (1 / pred[i] + info[1])
      last_m <- m[i] <- v[i] * (phi * last_m / pred[i] + score[i])
    }
    z <- rng$normal(T0)
    G[T0] <- m[T0] + sqrt(v[T0] + 1e-10) * z[1]
    for (i in rev(seq_len(T0 - 1))) {
      J <- v[i] * phi / pred[i + 1]
      G[i] <- m[i] + J * (G[i + 1] - phi * m[i]) +
        sqrt(v[i] - phi * J * v[i] + 1e-10) * z[T0 - i + 1]
    }
  } else {
    m <- G
    V <- Pi <- vector("list", T0)
    last_m <- numeric(p)
    last_V <- matrix(0, p, p)
    for (i in seq_len(T0)) {
      Pi[[i]] <- .inv(phi^2 * last_V + diag(s2_g, p))
      last_V <- V[[i]] <- .inv(Pi[[i]] + info)
      last_m <- last_V %*% (Pi[[i]] %*% (phi * last_m) + score[, i])
      m[, i] <- last_m
    }
    G[, T0] <- m[, T0] + .chol(V[[T0]]) %*% rng$normal(p)
    for (i in rev(seq_len(T0 - 1))) {
      J <- (phi * V[[i]]) %*% Pi[[i + 1]]
      ms <- m[, i] + J %*% (G[, i + 1] - phi * m[, i])
      G[, i] <- ms + .chol(V[[i]] - phi * J %*% V[[i]]) %*% rng$normal(p)
    }
  }
  G
}

.trunc_phi <- function(mu, sig, rng) {
  for (attempt in seq_len(100)) {
    x <- mu + sig * rng$normal(1)
    if (abs(x) <= 1) return(x)
  }
  # Invert the smaller tail in log space if the acceptance rate is tiny.
  m <- abs(mu)
  a <- stats::pnorm(-1, m, sig, log.p = TRUE)
  b <- stats::pnorm(1, m, sig, log.p = TRUE)
  x <- stats::qnorm(b + log1p(-rng$uniform(1) * (-expm1(a - b))), m, sig, log.p = TRUE)
  if (mu < 0) -x else x
}

.factors <- function(s, d, Y, rng) {
  p <- d$p
  n <- d$N
  s2 <- .clip(s$s2)
  G <- .ffbs(Y, s$Eta, s2, s$phi_g, s$s2_g, rng)
  lag <- G[, -d$T0, drop = FALSE]
  den <- sum(lag^2)
  s$phi_g <- if (den > 0) {
    .trunc_phi(sum(lag * G[, -1, drop = FALSE]) / den, sqrt(s$s2_g / den), rng)
  } else .trunc_phi(0, 1, rng)
  innovation <- G - s$phi_g * cbind(0, lag)
  s$s2_g <- .ig((1 + p * d$T0)/2, sum(innovation^2)/2 + 1 / s$nu_s2_g, rng)
  s$nu_s2_g <- .ig(1, 1 / s$s2_g + 0.01, rng)
  # eta_i | omega ~ N(0, s2_eta diag(omega)).
  V <- .inv(tcrossprod(G) / s2 + diag(1 / s$omega, p) / s$s2_eta)
  Z <- matrix(rng$normal(p * n), p, n, byrow = TRUE)
  s$Eta <- t(V %*% ((G %*% Y) / s2) + .chol(V) %*% Z)
  ss <- colSums(s$Eta^2)
  s$s2_eta <- .ig((1 + p * n)/2, sum(ss / s$omega)/2 + 1 / s$nu_s2_eta, rng)
  s$nu_s2_eta <- .ig(1, 1 / s$s2_eta + 0.01, rng)
  for (j in seq_len(p)) {
    s$omega[j] <- .ig((n + 1)/2, 1 / s$nu_omega[j] + ss[j] / (2 * s$s2_eta), rng)
    s$nu_omega[j] <- .ig(1, 0.01 + 1 / s$omega[j], rng)
  }
  s$Gamma <- G
  s
}

.rho_loglik <- function(r, d, c0, c1, c2, s2) {
  if (r <= d$rho_support[1] || r >= d$rho_support[2]) return(-Inf)
  ld <- sum(log(Mod(1 - r * d$evA)))
  if (!is.finite(ld)) return(-Inf)
  d$T0 * ld - d$N * d$T0 * log(s2)/2 - (c0 - 2 * r * c1 + r^2 * c2) / (2 * s2)
}

.xbeta <- function(d, b) matrix(d$X2 %*% b, d$T0, d$N, byrow = TRUE)

# The production Geweke simulator calls this very same transition.
.sweep <- function(s, d, step, rng = .rng) {
  s2 <- .clip(s$s2)
  adjusted <- d$Yc - s$rho * d$AYc
  EG <- Xb <- 0
  if (d$p) {
    if (d$K) Xb <- .xbeta(d, s$beta)
    s <- .factors(s, d, adjusted - Xb, rng)
    EG <- t(s$Eta %*% s$Gamma)
  }
  if (d$K) {
    hs <- d$beta_prior == "horseshoe"
    D <- d$XtX
    diag(D) <- diag(D) + s2 * (if (hs) 1 / s$kappa2 else 1e-6)
    V <- .sym(.inv(D))
    score <- crossprod(d$X2, as.vector(t(adjusted - EG)))
    s$beta <- drop(V %*% score + .chol(s2 * V) %*% rng$normal(d$K))
    if (hs) {
      scales <- .hs_scales(s$beta, s$nu_kappa, s$psi2, s$nu_psi, 0.01, rng)
      s$kappa2 <- scales$local
      s$nu_kappa <- scales$nu
      s$psi2 <- scales$tau2
      s$nu_psi <- scales$nu_tau
    }
    Xb <- .xbeta(d, s$beta)
  }
  R <- d$Yc - Xb - EG
  ss <- sum((R - s$rho * d$AYc)^2)
  s$s2 <- .ig(d$a0 + d$T0 * d$N / 2, d$b0 + ss/2, rng, clip = FALSE)
  c0 <- sum(R^2)
  c1 <- sum(R * d$AYc)
  c2 <- sum(d$AYc^2)
  ll <- function(r) .rho_loglik(r, d, c0, c1, c2, s$s2)
  prop <- s$rho + step * rng$normal(1)
  loga <- ll(prop) - ll(s$rho)
  s$accepted <- isTRUE(log(rng$uniform(1)) < loga)
  if (s$accepted) s$rho <- prop
  s$a_prob <- if (is.finite(loga)) exp(min(0, loga)) else 0
  s
}

.sar_chain <- function(d, iters, burn, adapt = TRUE, target = 0.44, rng = .rng) {
  s <- .initial_state(d)
  log_step <- log(d$step_rho)
  M <- iters - burn
  rho <- sigma2 <- numeric(M)
  beta <- if (d$K) matrix(0, M, d$K)
  acc <- 0
  for (i in seq_len(iters)) {
    s <- .sweep(s, d, exp(log_step), rng)
    if (i <= burn && adapt) {
      log_step <- min(0, max(log(1e-6), log_step + i^(-0.6) * (s$a_prob - target)))
    }
    if (i > burn) {
      rho[i - burn] <- s$rho
      sigma2[i - burn] <- s$s2
      if (d$K) beta[i - burn, ] <- s$beta
      acc <- acc + s$accepted
    }
  }
  list(rho = rho, sigma2 = sigma2, beta = beta, rho_hat = mean(rho), acc_rho = acc/M,
       step_rho_final = exp(log_step), rho_bound = max(abs(d$rho_support)),
       beta_prior = d$beta_prior, p_factors = d$p, iters = iters, burn = burn)
}
