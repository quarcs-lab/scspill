.operator <- function(B, A, weight = NULL) {
  RA <- (diag(nrow(B)) - B) %*% A
  sv <- svd(RA)
  rank <- sum(sv$d > max(dim(RA)) * .Machine$double.eps * sv$d[1])
  .check(rank == ncol(A), "Cao-Dowd effects unidentified: rank((I-B)A) = ",
         rank, " < ", ncol(A), ".")
  if (is.null(weight)) {
    map <- sv$v %*% (t(sv$u) / sv$d)
    condition <- (max(sv$d) / min(sv$d))^2
  } else {
    rhs <- crossprod(RA, weight)
    gram <- rhs %*% RA
    map <- solve(gram, rhs)
    condition <- kappa(gram, exact = TRUE)
  }
  dimnames(map) <- list(colnames(A), rownames(A))
  list(gamma = map, unit = A %*% map, projector = RA %*% map,
       rank = rank, condition_number = condition)
}

.critical <- function(x, level, method) {
  .check(method %in% c("empirical", "linear"), "Unknown quantile method.")
  if (method == "empirical") sort(x)[max(1, ceiling(length(x) * level))] |> unname()
  else quantile(x, level, names = FALSE)
}

.p_test <- function(statistic, refs, level, method) {
  cv <- .critical(refs, level, method)
  list(statistic = as.numeric(statistic), critical_value = cv, p_value = mean(refs >= statistic),
       reject = unname(statistic > cv), reference_statistics = refs)
}

.reference <- function(p, cfg, op, residuals) {
  I <- diag(nrow(p$A))
  if (cfg$reference_mode == "full") {
    return(list(placebo = op$unit %*% residuals, kappa = (I - op$projector) %*% residuals))
  }
  Y <- p$Y_units[, seq_len(p$T0)]
  placebo <- kap <- Y
  for (i in seq_len(p$T0)) {
    fold <- .all_scm(Y[, -i], cfg)
    fold_op <- .operator(fold$B, p$A)
    r <- (I - fold$B) %*% Y[, i] - fold$a
    placebo[, i] <- fold_op$unit %*% r
    kap[, i] <- (I - fold_op$projector) %*% r
  }
  list(placebo = placebo, kappa = kap)
}

.sensitivity <- function(p, cfg, B, op) {
  if (!length(p$clean_labels)) return(NULL)
  keep <- match(p$clean_labels, p$unit_labels)
  Q <- op$unit %*% (diag(nrow(B)) - B) - diag(nrow(B))
  pre <- seq_len(p$T0)
  pd <- .simplex(p$Y0[pre], t(p$Y_units[keep, pre, drop = FALSE]), TRUE,
                 cfg$scm_maxiter, cfg$scm_ftol)
  list(treated_label = p$treated_label, clean_labels = p$clean_labels,
       n_clean = length(keep), w_sp = setNames(Q[1, keep], p$clean_labels),
       w_pd = setNames(pd$w, p$clean_labels), a_pd = pd$a)
}

.efficient <- function(p, B, pre, post) {
  if (nrow(B) >= p$T0) warning("Residual covariance is singular without ridge; efficient estimates may be unreliable.")
  omega <- tcrossprod(pre) / p$T0 + diag(1e-6, nrow(B))
  weight <- solve(omega)
  op <- .operator(B, p$A, weight)
  alpha <- op$unit %*% post
  list(omega_hat = omega, weight_matrix = weight, ridge = 1e-6,
       gamma = t(op$gamma %*% post), effects_panel = t(alpha),
       condition_number = op$condition_number,
       att_by_unit = rowMeans(alpha[seq_len(p$n_treated), , drop = FALSE]))
}

.run_cd <- function(p, cfg) {
  pre <- seq_len(p$T0)
  tr <- seq_len(p$n_treated)
  Y <- p$Y_units
  scm <- .all_scm(Y[, pre], cfg)
  B <- scm$B
  I <- diag(nrow(B))
  op <- .operator(B, p$A)
  residuals <- (I - B) %*% Y - scm$a
  post <- residuals[, -pre, drop = FALSE]
  r <- residuals[, pre]
  alpha <- op$unit %*% post
  reference <- .reference(p, cfg, op, r)
  placebo <- reference$placebo
  pv <- alpha
  pointwise <- published <- setNames(vector("list", nrow(Y)), p$unit_labels)
  for (j in seq_len(nrow(Y))) {
    errors <- placebo[j, ]
    critical <- sqrt(.critical(errors^2, cfg$ci, cfg$quantile_method))
    signed <- .quant(errors, cfg$ci)
    pointwise[[j]] <- data.frame(lower = alpha[j, ] - critical, upper = alpha[j, ] + critical,
                                  row.names = as.character(p$time_post))
    published[[j]] <- data.frame(lower = alpha[j, ] + signed[1], upper = alpha[j, ] + signed[2],
                                 row.names = as.character(p$time_post))
    pv[j, ] <- colMeans(outer(errors^2, alpha[j, ]^2, ">="))
  }
  k_refs <- sqrt(colSums(reference$kappa^2))
  stats <- sqrt(colSums(((I - op$projector) %*% post)^2))
  tests <- lapply(stats, .p_test, refs = k_refs, level = cfg$ci, method = cfg$quantile_method)
  paths <- B[tr, , drop = FALSE] %*% Y + scm$a[tr]
  list(inputs = p, intercepts = scm$a, scm_matrix = B, scm_solver = scm$solvers,
       gamma = t(op$gamma %*% post),
       effects_panel = t(alpha), pre_residuals = t(r), placebo_effects = t(placebo),
       pointwise_p_values = t(pv), pointwise_ci = pointwise, published_ci = published,
       effect_ci = if (cfg$ci_method == "published") published else pointwise,
       kappa_test = tests, rank = op$rank, condition_number = op$condition_number,
       scm_paths = t(paths), att_by_unit = rowMeans(alpha[tr, , drop = FALSE]),
       att_scm_by_unit = rowMeans(post[tr, , drop = FALSE]), reference_mode = cfg$reference_mode,
       quantile_method = cfg$quantile_method, ci_method = cfg$ci_method, ci_level = cfg$ci,
       weighting = cfg$weighting, efficient = if (cfg$weighting == "efficient") .efficient(p, B, r, post),
       sensitivity = .sensitivity(p, cfg, B, op))
}

.cd_effects <- function(cd) {
  p <- cd$inputs
  pre <- seq_len(p$T0)
  ctrl <- as.character(p$control_labels)
  ci <- cd$effect_ci
  band <- function(which) {
    z <- p$Yc
    z[pre, ] <- NA_real_
    z[-pre, ] <- do.call(cbind, lapply(ci[ctrl], "[[", which))
    z
  }
  list(att = unname(cd$att_by_unit[1]), att_ci = NULL,
       cf_mean = c(cd$scm_paths[pre, 1], p$Y0[-pre] - cd$effects_panel[, 1]),
       cf_lower = c(rep(NA_real_, p$T0), p$Y0[-pre] - ci[[1]]$upper),
       cf_upper = c(rep(NA_real_, p$T0), p$Y0[-pre] - ci[[1]]$lower),
       spill_mean = rbind(cd$pre_residuals[, ctrl, drop = FALSE], cd$effects_panel[, ctrl, drop = FALSE]),
       spill_lower = band("lower"), spill_upper = band("upper"), ci_level = cd$ci_level,
       interval_kind = paste0("cd_", cd$ci_method), att_scm = unname(cd$att_scm_by_unit[1]))
}

#' Test a linear restriction on the Cao-Dowd effect vector
#' @param result Fitted CD result.
#' @param C Contrast vector or matrix with one column per unit. Named columns
#'   are aligned by unit name.
#' @param d Null value, scalar or one per row of C. Defaults to zero.
#' @param period Post-treatment time label. Defaults to first post-period.
#' @param weight Positive definite matrix, "inverse_covariance", or NULL (identity).
#' @param quantile_method Override the fit's critical value rule.
#' @return A list with statistic, critical_value, p_value, reject and reference_statistics.
#' @export
test_hypothesis <- function(result, C, d = NULL, period = NULL, weight = NULL, quantile_method = NULL) {
  cd <- result$cd
  .check(!is.null(cd), "test_hypothesis requires a CD result.")
  if (is.null(period)) period <- cd$inputs$time_post[1]
  i <- match(period, cd$inputs$time_post)
  .check(length(i) == 1 && !is.na(i), "Unknown post-treatment period.")
  units <- as.character(result$unit_labels)
  C <- if (is.null(dim(C))) t(C) else as.matrix(C)
  .check(is.numeric(C) && nrow(C) > 0 && ncol(C) == length(units) &&
           all(is.finite(C)), "C needs one finite column per unit.")
  if (!is.null(colnames(C))) {
    .check(setequal(colnames(C), units), "C labels must match units.")
    C <- C[, units, drop = FALSE]
  }
  q <- nrow(C)
  if (is.null(d)) d <- 0
  .check(length(d) %in% c(1, q) && is.numeric(d) && all(is.finite(d)), "Invalid d.")
  pre <- C %*% t(cd$placebo_effects)
  if (is.null(weight)) weight <- diag(q)
  if (is.character(weight)) {
    .check(identical(weight, "inverse_covariance") && ncol(pre) > q,
           "Inverse covariance needs more pre-periods than contrasts.")
    weight <- solve(tcrossprod(pre) / ncol(pre))
  }
  W <- as.matrix(weight)
  .check(is.numeric(W) && all(dim(W) == q) && all(is.finite(W)) &&
           isSymmetric(unname(W)) && min(eigen(W, symmetric = TRUE, only.values = TRUE)$values) > 0,
         "weight must be a symmetric positive definite matrix.")
  z <- C %*% cd$effects_panel[i, ] - as.numeric(d)
  if (is.null(quantile_method)) quantile_method <- cd$quantile_method
  .p_test(sum(z * (W %*% z)), colSums(pre * (W %*% pre)), cd$ci_level, quantile_method)
}

#' Compare candidate exposure structures using kappa
#' @param result Fitted CD result.
#' @param candidates Uniquely named list of labeled exposure matrices or
#'   lists of exposure settings. Each setting must have a unique name.
#'   An empty list specifies only direct effects.
#' @param statistic "v3" for the norm of the sum scaled by sqrt(T1), or
#'   "mean_norm" for the average of period norms.
#' @return The statistics, best candidate name, rule and matrices.
#' @export
select_structure_by_kappa <- function(result, candidates, statistic = "v3") {
  .check(!is.null(result$cd) && is.list(candidates) && !is.data.frame(candidates) &&
           length(candidates) > 0 && .has_unique_names(candidates),
         "Provide a CD result and uniquely named candidates.")
  .check(statistic %in% c("v3", "mean_norm"), "Unknown statistic.")
  p <- result$inputs
  B <- result$scm_matrix
  I <- diag(nrow(B))
  post <- (I - B) %*% p$Y_units[, -seq_len(p$T0), drop = FALSE] - result$intercepts
  matrices <- lapply(candidates, function(x) {
    if (is.matrix(x) || is.data.frame(x)) x <- list(spillover_structure = "custom", effect_matrix = x)
    .check(is.list(x) && (!length(x) || .has_unique_names(x)) &&
             all(names(x) %in% c("spillover_structure", "affected_units",
                                  "unit_distances", "effect_matrix")),
           "Invalid candidate. Use unique names for all exposure settings.")
    .exposure(p$unit_labels, p$treated_labels, x)
  })
  stats <- vapply(matrices, function(A) {
    u <- (I - .operator(B, A)$projector) %*% post
    if (statistic == "v3") sqrt(sum(rowSums(u)^2) / ncol(u)) else mean(sqrt(colSums(u^2)))
  }, numeric(1))
  list(statistics = stats, best = names(stats)[which.min(stats)], statistic = statistic, matrices = matrices)
}

#' Worst-case bias from missed spillovers
#' @param result Fitted CD result with at least one clean donor.
#' @param p Number of potentially contaminated clean donors.
#' @param alpha_bar Grid of upper bounds for their absolute spillovers.
#' @return The two slopes, or a data frame of bounds by estimator.
#' @export
sensitivity_coefficients <- function(result, p) {
  s <- result$cd$sensitivity
  .count(p, 1)
  .check(!is.null(s) && p <= s$n_clean, "Not enough clean donors for this sensitivity analysis.")
  slope <- function(w) sum(head(sort(abs(w), decreasing = TRUE), p))
  c(spillover_aware = slope(s$w_sp), pure_donor = slope(s$w_pd))
}

#' @rdname sensitivity_coefficients
#' @export
bias_bounds <- function(result, p, alpha_bar) {
  b <- sensitivity_coefficients(result, p)
  data.frame(alpha_bar = alpha_bar, spillover_aware = b[[1]] * alpha_bar,
             pure_donor = b[[2]] * alpha_bar)
}
