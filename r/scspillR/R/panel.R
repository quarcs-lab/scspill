.sorted <- function(x) {
  if (is.factor(x)) x <- as.character(x)
  # The radix method rejects non-ASCII strings without a declared encoding,
  # which is how read.csv() returns them.
  if (is.character(x)) x <- enc2utf8(x)
  sort(unique(x), method = "radix")
}

.panel <- function(cfg) {
  df <- cfg$df
  id <- df[[cfg$unitid]]
  tm <- df[[cfg$time]]
  tr <- df[[cfg$treat]]
  y <- df[[cfg$outcome]]
  .check(!anyNA(id) && !anyNA(tm), "Missing unit or time label.")
  .check(is.numeric(y) && all(is.finite(y)), "Outcome must be finite.")
  .check(!anyNA(tr) && all(tr %in% 0:1), "Treatment indicator must be 0/1.")
  .check(!anyDuplicated(df[c(cfg$unitid, cfg$time)]), "Duplicate unit-period rows.")
  times <- .sorted(tm)
  treated <- .sorted(id[tr == 1])
  control <- .sorted(id[!id %in% treated])
  sar <- cfg$method == "sar"
  .check(length(treated) > 0 && (!sar || length(treated) == 1),
         "Need at least one treated unit (exactly one for SAR).")
  .check(length(control) >= if (sar) 3 else 2, "Too few controls.")
  units <- c(treated, control)
  Tn <- length(times)
  .check(nrow(df) == Tn * length(units), "Unbalanced panel.")
  index <- order(match(id, units), match(tm, times))
  wide <- function(x) matrix(x[index], Tn, dimnames = list(as.character(times), as.character(units)))
  ti <- seq_along(treated)
  D <- wide(tr)[, ti, drop = FALSE]
  starts <- apply(D, 2, function(x) which(x == 1)[1])
  .check(length(unique(starts)) == 1, "Treated units must have a common start.")
  T0 <- unname(starts[1]) - 1L
  .check(T0 >= 3, "Need at least 3 pre-treatment periods.")
  .check(sar || all(D[-seq_len(T0), ] == 1), "Treatment must stay on once it starts.")
  Y <- wide(y)
  Yc <- Y[, -ti, drop = FALSE]
  K <- length(cfg$covariates)
  X <- NULL
  if (K) {
    X <- array(0, c(Tn, length(control), K), c(dimnames(Yc), list(cfg$covariates)))
    for (k in seq_len(K)) {
      v <- df[[cfg$covariates[k]]]
      .check(is.numeric(v), "Covariates must be numeric.")
      X[, , k] <- wide(v)[, -ti]
    }
    .check(all(is.finite(X)), "Missing or non-finite covariates for a control.")
  }
  panel <- list(Y0 = Y[, 1], Yc = Yc, Yt = Y[, ti, drop = FALSE], X = X,
    N = length(control), T = Tn, T0 = T0, T1 = Tn - T0, K = K,
    unit_labels = units, control_labels = control, treated_labels = treated,
    treated_label = treated[1], n_treated = length(ti), time_labels = times,
    time_pre = times[seq_len(T0)], time_post = times[-seq_len(T0)],
    covariate_names = cfg$covariates)
  if (sar) return(c(panel, .spatial(cfg$spatial_w, cfg$spatial_W, control)))
  A <- .exposure(units, treated, cfg)
  exposed <- rowSums(A[-ti, , drop = FALSE] != 0) != 0
  c(panel, list(Y_units = t(Y), A = A, spillover_structure = cfg$spillover_structure,
    affected_labels = control[exposed], clean_labels = control[!exposed]))
}

.row_normalize <- function(W) {
  diag(W) <- 0
  s <- rowSums(W)
  s[s <= 1e-12] <- 1
  W / s
}

.spatial <- function(w, W, donors) {
  labels <- as.character(donors)
  n <- length(labels)
  if (is.data.frame(w)) {
    keys <- if (ncol(w) > 1) w[[1]] else rownames(w)
    w <- setNames(w[[ncol(w)]], keys)
    .check(!anyDuplicated(names(w)) && all(labels %in% names(w)),
           "Missing or duplicate spatial_w labels.")
    # As in Python, a table may list other units. A named vector may not.
    w <- w[labels]
  }
  if (is.list(w)) w <- unlist(w)
  if (!is.null(names(w))) {
    .check(!anyDuplicated(names(w)) && all(names(w) %in% labels), "Unknown or duplicate spatial_w labels.")
    full <- setNames(numeric(n), labels)
    full[names(w)] <- w
    w <- full
  }
  .check(is.numeric(w) && length(w) == n && all(is.finite(w)) && all(w >= 0) &&
           any(w > 0), "Invalid spatial_w. Need non-negative finite weights with positive sum.")
  w <- setNames(as.numeric(w), labels)
  if (is.data.frame(W) && ncol(W) == n + 1) {
    rownames(W) <- W[[1]]
    W <- W[-1]
  }
  W <- as.matrix(W)
  if (!is.null(dimnames(W))) {
    for (axis in dimnames(W)) {
      .check(!anyDuplicated(axis) && all(labels %in% axis), "Missing or duplicate spatial_W labels.")
    }
    W <- W[labels, labels, drop = FALSE]
  }
  .check(is.numeric(W) && all(dim(W) == n) && all(is.finite(W)) && all(W >= 0),
         "Invalid spatial_W. Need an N x N non-negative finite matrix.")
  dimnames(W) <- list(labels, labels)
  list(W_raw = W, w_raw = w, wn = w / sum(w), Wn = .row_normalize(W))
}

.exposure <- function(units, treated, cfg) {
  ids <- as.character(units)
  tr <- as.character(treated)
  donors <- setdiff(ids, tr)
  .check(length(tr) > 0 && !anyNA(tr), "Missing treatment or no treated unit.")
  kind <- cfg[["spillover_structure"]]
  if (is.null(kind)) kind <- "per_unit"
  .check(kind %in% c("per_unit", "homogeneous", "distance_decay", "custom"), "Unknown spillover_structure.")
  A <- cfg[["effect_matrix"]]
  d <- cfg[["unit_distances"]]
  affected <- as.character(cfg[["affected_units"]])
  .check(!anyDuplicated(affected) && all(affected %in% donors),
         "affected_units must be unique control labels.")
  .check(!kind %in% c("custom", "distance_decay") || is.null(cfg[["affected_units"]]),
         "Remove affected_units when using distances or a custom matrix.")
  .check((kind == "custom") == !is.null(A), "effect_matrix is required only for custom.")
  .check((kind == "distance_decay") == !is.null(d), "unit_distances is required only for distance_decay.")
  if (kind == "custom") {
    A <- as.matrix(A)
    .check(!anyDuplicated(rownames(A)) && setequal(rownames(A), ids) &&
             ncol(A) > 0 && !is.null(colnames(A)) && !anyDuplicated(colnames(A)) &&
             is.numeric(A) && all(is.finite(A)), "Invalid labeled effect_matrix.")
    for (label in tr) {
      j <- which(A[label, ] != 0)
      .check(length(j) == 1 && A[label, j] == 1 && sum(A[, j] != 0) == 1,
             "Each treated unit needs its own direct-effect indicator.")
    }
    return(A[ids, , drop = FALSE])
  }
  indicators <- if (kind == "per_unit") c(tr, affected) else tr
  A <- diag(length(ids))[, match(indicators, ids), drop = FALSE]
  dimnames(A) <- list(ids, indicators)
  if (kind == "per_unit") return(A)
  shared <- setNames(numeric(length(ids)), ids)
  if (kind == "homogeneous") {
    .check(length(affected) > 0, "Homogeneous exposure requires affected_units.")
    shared[affected] <- 1
  } else {
    d <- unlist(d)
    .check(is.numeric(d) && !is.null(names(d)) && !anyDuplicated(names(d)) &&
           all(names(d) %in% donors) && all(is.finite(d)) && all(d >= 0) &&
           any(exp(-d) > 0), "Invalid named unit_distances.")
    shared[names(d)] <- exp(-d)
  }
  label <- "spillover"
  while (label %in% tr) label <- paste0(label, "_")
  cbind(A, matrix(shared, dimnames = list(ids, label)))
}
