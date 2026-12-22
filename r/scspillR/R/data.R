.read_data <- function(file) {
  path <- system.file("extdata", file, package = "scspillR", mustWork = TRUE)
  utils::read.csv(path, check.names = FALSE, fileEncoding = "UTF-8-BOM")
}

.sar_panel <- function(name, unitid, outcome, covariates, treated, start, column_map = NULL) {
  df <- .read_data(paste0(name, "_panel.csv"))
  if (length(column_map)) names(df)[match(names(column_map), names(df))] <- column_map
  df$treated <- as.integer(df[[unitid]] == treated & df$year >= start)
  donors <- sort(setdiff(df[[unitid]], treated), method = "radix")
  w <- .read_data(paste0(name, "_w_vector.csv"))
  W <- .read_data(paste0(name, "_W_matrix.csv"))
  rownames(W) <- W[[1]]
  structure(list(df = df, outcome = outcome, unitid = unitid, time = "year",
    treat = "treated", covariates = covariates, treated_unit = treated,
    treatment_time = start, column_map = column_map, has_spatial_weights = TRUE,
    spatial_w = setNames(w[[2]], w[[1]])[donors],
    spatial_W = as.matrix(W[donors, donors])), class = "SpillPanel")
}

#' Load a case study and construct estimator arguments
#'
#' California SAR uses 1988 and 39 states. The Cao-Dowd specifications
#' use 1989 and 51 or 41 units. Sudan uses 2011 and six covariates.
#' @param raw_names Keep the original WDI headers in the Sudan panel.
#' @param specification Number of units (51 or 41) in the Cao-Dowd panel.
#' @param panel A SpillPanel.
#' @param method Optional method override. A panel without spatial
#'   weights can only be used with `"cd"`.
#' @return A SpillPanel list with a long data frame and its metadata.
#'   `config_kwargs()` returns just the named arguments for fitting.
#' @examples
#' panel <- load_california()
#' config_kwargs(panel)$covariates
#' @export
load_california <- function() {
  .sar_panel("california", "state", "cigsale", "retprice", "California", 1988)
}

#' @rdname load_california
#' @export
load_sudan <- function(raw_names = FALSE) {
  raw <- c("GDP.per.capita..constant.2015.US..", "Exports.of.goods.and.services....of.GDP.",
    "Merchandise.trade....of.GDP.", "Trade....of.GDP.",
    "Access.to.clean.fuels.and.technologies.for.cooking....of.population.",
    "Inflation..consumer.prices..annual...", "Net.migration")
  simple <- c("gdp_pc", "exports_gdp_share", "merchandise_trade_gdp_share",
              "trade_gdp_share", "clean_fuels_access", "inflation", "net_migration")
  cols <- if (raw_names) raw else simple
  .sar_panel("sudan", "country", cols[1], cols[-1], "Sudan", 2011,
             if (!raw_names) setNames(simple, raw))
}

#' @rdname load_california
#' @export
load_california_cd <- function(specification = 51) {
  .check(specification %in% c(51, 41), "specification must be 51 or 41.")
  df <- .read_data("cao_dowd/cigs_consumption.csv")
  flags <- .read_data("cao_dowd/state_list.csv")
  policy <- flags$state[flags$missing12 == 1]
  neighbors <- flags$state[flags$neighbor == 1]
  if (specification == 41) df <- df[!df$state %in% setdiff(policy, neighbors), ]
  df$treated <- as.integer(df$state == "CA" & df$year >= 1989)
  affected <- if (specification == 41) neighbors else union(policy, neighbors)
  structure(list(df = df, outcome = "cigs", unitid = "state", time = "year",
    treat = "treated", treated_unit = "CA", treatment_time = 1989,
    affected_units = sort(affected, method = "radix"), has_spatial_weights = FALSE),
    class = "SpillPanel")
}

#' @rdname load_california
#' @export
config_kwargs <- function(panel, method = NULL) {
  if (is.null(method)) method <- if (panel$has_spatial_weights) "sar" else "cd"
  .check(method %in% c("sar", "cd"), "Unknown method.")
  args <- panel[c("df", "outcome", "unitid", "time", "treat")]
  if (method == "sar") {
    .check(panel$has_spatial_weights, "This panel has no spatial weights.")
    c(args, panel[c("spatial_w", "spatial_W", "covariates")])
  } else {
    c(args, list(method = method, affected_units = panel$affected_units))
  }
}
