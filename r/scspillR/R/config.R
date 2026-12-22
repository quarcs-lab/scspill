.check <- function(condition, ...) {
  if (!isTRUE(condition)) stop(..., call. = FALSE)
}

.has_unique_names <- function(x) {
  keys <- names(x)
  !is.null(keys) && !anyNA(keys) && all(nzchar(trimws(keys))) && !anyDuplicated(keys)
}

.count <- function(x, minimum = 0, name = deparse(substitute(x))) {
  .check(is.numeric(x) && length(x) == 1L && is.finite(x) && x == floor(x) &&
         x >= minimum && x <= .Machine$integer.max, name, " must be an integer >= ", minimum, ".")
}

.positive <- function(x, name, upper = Inf) {
  .check(is.numeric(x) && length(x) == 1L && is.finite(x) && x > 0 && x < upper,
         name, " must be strictly between 0 and ", upper, ".")
}

.sar_defaults <- list(spatial_w = NULL, spatial_W = NULL, covariates = NULL,
  p_factors = 1, m_iter = 2000, burn = 1000, step_rho = 0.05, adapt_rho = TRUE,
  target_accept_rho = 0.44, beta_prior = "horseshoe", propagate_alpha = TRUE,
  a0 = 1, b0 = 1, seed = NULL, max_effect_draws = NULL, backend = "auto")

.cd_defaults <- list(affected_units = NULL, spillover_structure = "per_unit",
  effect_matrix = NULL, unit_distances = NULL, weighting = "identity",
  reference_mode = "full", quantile_method = "empirical", ci_method = "inversion",
  scm_maxiter = 3000, scm_ftol = 1e-12)

#' Fit a synthetic control model with spillovers
#'
#' @param config A SpillPanel, a named list, or an SCSPILLConfig.
#' @param ... Named configuration fields, overriding config. Required fields
#'   are df (balanced long panel), outcome, treat (binary), unitid and time
#'   (column names). Common options include method ("sar" or "cd"), ci
#'   (0.95), display_graphs (FALSE), save (file path), top_n_spill and verbose.
#' @param object An estimator created by SCSPILL.
#' @details
#' Both `fit(model)` and `model$fit()` validate and use the current
#' `model$config`. Editing a copy of a model leaves the original unchanged.
#'
#' SAR requires spatial_w and spatial_W aligned to the sorted donors by
#' name or position. Options include covariates, p_factors (1), m_iter
#' (2000), burn (1000), step_rho (0.05), adapt_rho (TRUE), target_accept_rho
#' (0.44), beta_prior ("horseshoe" or "ridge"), propagate_alpha (TRUE),
#' a0, b0 (both 1), max_effect_draws, seed and backend ("auto" or "R").
#'
#' CD accepts affected_units, spillover_structure ("per_unit", "homogeneous",
#' "distance_decay" or "custom"), unit_distances, effect_matrix, weighting
#' ("identity" or "efficient"), reference_mode ("full" or "leave_one_period_out"),
#' quantile_method ("empirical" or "linear"), ci_method ("inversion" or
#' "published"), scm_maxiter (3000) and scm_ftol (1e-12).
#' @return scspill() and fit() return an SCSPILLResults list including att,
#'   counterfactual, gap, spillover_panel, inputs, and a sar or cd fit.
#'   SCSPILLConfig() returns validated settings and SCSPILL() an estimator.
#' @examples
#' result <- scspill(load_california_cd(41))
#' result$att
#' result$effect_ci$NV
#' # Small budget for illustration only
#' model <- SCSPILL(load_california(), m_iter = 40, burn = 20, seed = 42)
#' fit(model)$rho_hat
#' @export
SCSPILLConfig <- function(config = list(), ...) {
  overrides <- list(...)
  if (inherits(config, "SpillPanel")) {
    config <- config_kwargs(config, overrides[["method"]])
    # Explicit custom/distance exposure replaces a bundled list of exposed units.
    if (isTRUE(overrides[["spillover_structure"]] %in% c("custom", "distance_decay"))) {
      config$affected_units <- NULL
    }
  }
  .check(is.list(config) && !is.data.frame(config), "config must be a named list.")
  defaults <- c(list(df = NULL, outcome = NULL, treat = NULL, unitid = NULL, time = NULL,
    method = "sar", ci = 0.95, verbose = FALSE, display_graphs = FALSE, save = FALSE,
    top_n_spill = 8, treated_color = "black", counterfactual_color = "#C14B30"),
    .sar_defaults, .cd_defaults)
  cfg <- defaults
  for (x in list(config, overrides)) {
    .check(!length(x) || .has_unique_names(x), "All configuration arguments must be uniquely named.")
    unknown <- setdiff(names(x), names(defaults))
    .check(!length(unknown), "Unknown configuration fields: ", paste(unknown, collapse = ", "))
    cfg[names(x)] <- x
  }
  .check(cfg$method %in% c("sar", "cd"), "method must be sar or cd.")
  sar <- cfg$method == "sar"
  inactive <- if (sar) .cd_defaults else .sar_defaults
  for (key in names(inactive)) {
    val <- cfg[[key]]
    .check(identical(val, inactive[[key]]) || (!length(val) && is.null(inactive[[key]])) ||
      (is.numeric(val) && is.numeric(inactive[[key]]) && isTRUE(val == inactive[[key]])),
      key, " is not applicable to method=", cfg$method, ".")
  }
  .check(is.data.frame(cfg$df) && nrow(cfg$df) > 0 && !anyDuplicated(names(cfg$df)),
         "df must be a nonempty data frame with unique column names.")
  for (key in c("unitid", "time", "treat", "outcome")) {
    .check(is.character(cfg[[key]]) && isTRUE(cfg[[key]] %in% names(cfg$df)),
           key, " must name a column in df.")
  }
  for (key in c("adapt_rho", "propagate_alpha", "display_graphs", "verbose")) {
    .check(isTRUE(cfg[[key]]) || isFALSE(cfg[[key]]), key, " must be logical.")
  }
  .positive(cfg$ci, "ci", 1)
  .count(cfg$top_n_spill, 1)
  if (sar) {
    .check(!is.null(cfg$spatial_w) && !is.null(cfg$spatial_W), "SAR requires spatial_w and spatial_W.")
    .check(all(cfg$covariates %in% names(cfg$df)), "Unknown covariate.")
    .count(cfg$p_factors)
    .count(cfg$m_iter, 10)
    .count(cfg$burn)
    .check(cfg$burn < cfg$m_iter, "burn must be less than m_iter.")
    if (!is.null(cfg$seed)) .count(cfg$seed)
    if (!is.null(cfg$max_effect_draws)) .count(cfg$max_effect_draws, 1)
    for (key in c("step_rho", "a0", "b0")) .positive(cfg[[key]], key)
    .positive(cfg$target_accept_rho, "target_accept_rho", 1)
    .check(cfg$beta_prior %in% c("horseshoe", "ridge"), "Invalid beta_prior.")
    .check(cfg$backend %in% c("R", "auto"), "Use the native R backend ('R' or 'auto').")
  } else {
    .count(cfg$scm_maxiter, 1)
    .positive(cfg$scm_ftol, "scm_ftol")
    .check(cfg$weighting %in% c("identity", "efficient"), "Invalid weighting.")
    .check(cfg$reference_mode %in% c("full", "leave_one_period_out"), "Invalid reference_mode.")
    .check(cfg$quantile_method %in% c("empirical", "linear"), "Invalid quantile_method.")
    .check(cfg$ci_method %in% c("inversion", "published"), "Invalid ci_method.")
    ids <- cfg$df[[cfg$unitid]]
    .exposure(unique(ids), unique(ids[cfg$df[[cfg$treat]] == 1]), cfg)
  }
  structure(cfg, class = "SCSPILLConfig")
}

#' @rdname SCSPILLConfig
#' @export
SCSPILL <- function(config = list(), ...) {
  structure(list(config = SCSPILLConfig(config, ...)), class = "SCSPILL")
}

#' @export
`$.SCSPILL` <- function(x, name) {
  switch(name,
    fit = function() fit(x),
    method = x[["config"]]$method,
    x[[name]])
}

#' @rdname SCSPILLConfig
#' @export
fit <- function(object) {
  .check(inherits(object, "SCSPILL"), "Expected an SCSPILL estimator.")
  scspill(object$config)
}

#' @rdname SCSPILLConfig
#' @export
scspill <- function(config = list(), ...) fit_config(SCSPILLConfig(config, ...))
