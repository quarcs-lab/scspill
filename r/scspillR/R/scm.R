# Euclidean projection onto the probability simplex.
.project <- function(x) {
  u <- sort(x, decreasing = TRUE)
  thresholds <- (cumsum(u) - 1) / seq_along(u)
  z <- pmax(x - thresholds[max(which(u > thresholds))], 0)
  z / sum(z)
}

.fista <- function(y, X) {
  n <- ncol(X)
  w <- z <- rep(1 / n, n)
  L <- max(norm(X, "2")^2, .Machine$double.eps)
  step <- function(v) .project(v - drop(crossprod(X, X %*% v - y)) / L)
  prev <- Inf
  m <- 1
  for (i in seq_len(50000)) {
    v <- step(z)
    loss <- sum((X %*% v - y)^2)
    if (loss > prev + 1e-13) {
      m <- 1
      v <- step(w)
      loss <- sum((X %*% v - y)^2)
    }
    if (max(abs(v - step(v))) <= 1e-9) return(v)
    next_m <- (1 + sqrt(1 + 4 * m^2)) / 2
    z <- v + ((m - 1) / next_m) * (v - w)
    w <- v
    m <- next_m
    prev <- loss
  }
  stop("Simplex SCM failed to converge.", call. = FALSE)
}

.simplex <- function(y, X, intercept = FALSE, maxiter = 1000, ftol = 1e-12) {
  n <- ncol(X)
  if (n == 1) return(list(a = if (intercept) mean(y - X) else 0, w = 1, solver = "one donor"))
  ym <- if (intercept) mean(y) else 0
  xm <- if (intercept) colMeans(X) else numeric(n)
  y <- y - ym
  X <- sweep(X, 2, xm)
  scale <- if (intercept) max(1, sqrt(mean(y^2))) else 1
  xs <- X / scale
  ys <- y / scale
  objective <- function(w) {
    r <- drop(xs %*% w) - ys
    list(objective = sum(r^2), gradient = 2 * drop(crossprod(xs, r)))
  }
  eq <- function(w) list(constraints = sum(w) - 1, jacobian = matrix(1, 1, n))
  opt <- nloptr::nloptr(rep(1/n, n), eval_f = objective, eval_g_eq = eq,
    lb = numeric(n), ub = rep(if (intercept) Inf else 1, n),
    opts = list(algorithm = "NLOPT_LD_SLSQP", ftol_abs = ftol, maxeval = maxiter))
  w <- pmax(opt$solution, 0)
  failed <- opt$status <= 0 || opt$status >= 5 || !all(is.finite(w)) || abs(sum(w) - 1) > 1e-4
  # On poorly scaled panels NLopt can report FTOL at the initial uniform
  # vector. Verify stationarity using a projected gradient step before
  # accepting a solution. Both fallbacks follow the Python estimator.
  if (!failed) {
    L <- max(2 * norm(xs, "2")^2, .Machine$double.eps)
    error <- max(abs(w - .project(w - objective(w)$gradient / L)))
    failed <- error > max(1e-6, sqrt(ftol))
  }
  solver <- "SLSQP"
  if (failed) {
    if (intercept) {
      solver <- "FISTA"
      w <- .fista(y, X)
    } else {
      solver <- "penalized L-BFGS-B"
      fit <- stats::optim(rep(1/n, n),
        function(w) objective(w)$objective + 1000 * (sum(w) - 1)^2,
        function(w) objective(w)$gradient + 2000 * (sum(w) - 1),
        method = "L-BFGS-B", lower = 0, upper = 1,
        control = list(maxit = 2000, lmm = 10, pgtol = 1e-5))
      .check(fit$convergence == 0 && sum(fit$par) > 0, "Classical SCM failed.")
      w <- fit$par
    }
  }
  w <- w / sum(w)
  list(a = ym - sum(xm * w), w = w, solver = solver)
}

.all_scm <- function(Y, cfg) {
  n <- nrow(Y)
  a <- setNames(numeric(n), rownames(Y))
  solvers <- setNames(character(n), rownames(Y))
  B <- matrix(0, n, n, dimnames = list(names(a), names(a)))
  for (i in seq_len(n)) {
    ans <- .simplex(Y[i, ], t(Y[-i, , drop = FALSE]), TRUE, cfg$scm_maxiter, cfg$scm_ftol)
    a[i] <- ans$a
    B[i, -i] <- ans$w
    solvers[i] <- ans$solver
  }
  list(a = a, B = B, solvers = solvers)
}
