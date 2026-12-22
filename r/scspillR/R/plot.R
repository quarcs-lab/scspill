.device <- function(save, width, height) {
  if (is.null(save) || isFALSE(save)) return(FALSE)
  if (isTRUE(save)) save <- "scspill.pdf"
  .check(is.character(save) && length(save) == 1, "save must be a path.")
  switch(tolower(tools::file_ext(save)),
    pdf = grDevices::pdf(save, width = width, height = height),
    png = grDevices::png(save, width = width, height = height, units = "in", res = 144),
    svg = grDevices::svg(save, width = width, height = height),
    stop("Use a PDF, PNG or SVG filename."))
  TRUE
}

.axes <- function(t, ylim, main, ylab = "", xlab = "Time") {
  idx <- seq_along(t)
  plot(idx, rep(0, length(idx)), type = "n", xaxt = "n", bty = "l", las = 1,
       xlab = xlab, ylab = ylab, ylim = range(ylim, finite = TRUE), main = main)
  ticks <- unique(round(seq(1, length(t), length.out = min(6, length(t)))))
  axis(1, at = ticks, labels = as.character(t[ticks]))
  abline(h = axTicks(2), col = "#E6EBED", lwd = 0.6)
}

.band <- function(lo, hi, color) {
  ix <- which(is.finite(lo) & is.finite(hi))
  if (length(ix) == 1) segments(ix, lo[ix], ix, hi[ix], col = color)
  if (length(ix) > 1) polygon(c(ix, rev(ix)), c(lo[ix], rev(hi[ix])),
                              col = adjustcolor(color, 0.18), border = NA)
}

#' Plot a spillover model
#' @param x A fitted SCSPILLResults list.
#' @param kind "auto", "counterfactual", "full", "gap", "effect", "panel",
#'   "spill_top" or "weights". SAR also supports "rho" and "trace".
#'   CD supports "spillover", "kappa" and "sensitivity".
#' @param top_n Number of donors in ranked plots.
#' @param save Optional PDF, PNG or SVG filename.
#' @param ... Reserved for S3 compatibility.
#' @return The input object, invisibly.
#' @export
plot.SCSPILLResults <- function(x, kind = "auto", top_n = x$plot_config$top_n_spill,
                                save = NULL, ...) {
  .count(top_n, 1)
  sar <- x$method == "sar"
  choices <- c("auto", "counterfactual", "gap", "panel", "full", "effect", "weights", "spill_top",
               if (sar) c("rho", "trace") else c("spillover", "kappa", "sensitivity"))
  .check(kind %in% choices, "Unknown plot kind for ", x$method, ".")
  p <- x$inputs
  e <- x$effects_detail
  t <- p$time_labels
  post <- (p$T0 + 1):p$T
  ranking <- colMeans(abs(e$spill_mean[post, , drop = FALSE]))
  top <- head(names(sort(ranking, decreasing = TRUE)), top_n)
  blue <- "#126A83"
  red <- x$plot_config$counterfactual_color[1]
  ink <- x$plot_config$treated_color
  grid <- kind %in% c("spillover", "spill_top")
  labels <- if (kind == "spillover") as.character(c(p$treated_labels, p$affected_labels)) else top
  nc <- if (grid) min(length(labels), 4) else 1
  nr <- if (grid) ceiling(length(labels)/nc) else if (kind == "panel") 3 else 1
  file <- .device(save, if (grid) 3.6 * nc else 8, if (nr == 1) 5 else nr * 3.2)
  if (file) on.exit(grDevices::dev.off())
  old <- par(no.readonly = TRUE)
  on.exit(par(old), add = TRUE, after = FALSE)
  par(mfrow = c(nr, nc), mar = c(3.1, 4.6, 2.5, 1.1), mgp = c(2.1, 0.65, 0), las = 1)
  onset <- function() abline(v = p$T0 + 1, lty = 3, col = "#52646E")
  if (kind %in% c("auto", "counterfactual", "panel", "full")) {
    .axes(t, c(p$Y0, e$cf_mean, e$cf_lower, e$cf_upper), "Observed and synthetic outcomes")
    .band(e$cf_lower, e$cf_upper, red)
    onset()
    lines(p$Y0, col = ink, lwd = 2)
    lines(e$cf_mean, col = red, lwd = 2, lty = 2)
    legend("topright", c(as.character(p$treated_label), "Synthetic", e$interval_label),
           col = c(ink, red, adjustcolor(red, 0.25)), lty = c(1, 2, 1), lwd = c(2, 2, 6),
           bty = "n", cex = 0.8)
  }
  if (kind %in% c("gap", "effect", "panel")) {
    lo <- p$Y0 - e$cf_upper
    hi <- p$Y0 - e$cf_lower
    .axes(t, c(0, x$gap, lo, hi), paste("Direct effect on", p$treated_label))
    .band(lo, hi, blue)
    onset()
    abline(h = 0, col = "gray50")
    lines(x$gap, col = blue, lwd = 2)
  }
  if (kind == "panel") {
    mat <- e$spill_mean[, top, drop = FALSE]
    colors <- hcl.colors(length(top), "Dark 3")
    limits <- range(0, mat)
    .axes(t, c(limits, limits[2] + 0.35 * diff(limits)),
          "Spillovers ranked by mean absolute post-treatment effect")
    onset()
    matlines(mat, col = colors, lty = 1, lwd = 1.6)
    legend("topleft", top, col = colors, lty = 1, lwd = 2, bty = "n", ncol = 2, cex = 0.75)
  }
  if (grid) for (label in labels) {
    if (kind == "spillover") {
      y <- x$effects_panel[, label]
      lo <- x$effect_ci[[label]]$lower
      hi <- x$effect_ci[[label]]$upper
      .axes(p$time_post, c(0, y, lo, hi), paste(label, if (label %in% p$treated_labels) "direct" else "spillover"))
    } else {
      y <- e$spill_mean[, label]
      lo <- e$spill_lower[, label]
      hi <- e$spill_upper[, label]
      .axes(t, c(0, y, lo, hi), label)
      onset()
    }
    .band(lo, hi, blue)
    abline(h = 0, col = "gray50")
    lines(y, type = if (length(y) > 1) "l" else "p", col = blue, lwd = 1.6)
  }
  if (kind == "weights") {
    w <- x$donor_weights
    w <- w[rev(head(order(-abs(w)), max(10, top_n)))]
    comp <- if (sar) x$scm_weights else x$cd$sensitivity$w_pd
    marks <- comp[names(w)]
    marks[is.na(marks)] <- 0
    par(mar = c(3.5, 10, 3, 1))
    bar <- barplot(w, horiz = TRUE, col = blue, border = NA, xlim = range(0, w, marks),
                   main = "Donor weights", cex.names = 0.8)
    if (length(marks)) {
      points(marks, bar, pch = 16, col = red)
      legend("bottomright", if (sar) "Classical SCM" else "Pure-donor SCM", col = red, pch = 16, bty = "n")
    }
  }
  if (kind == "rho") {
    hist(x$rho_draws, breaks = 40, probability = TRUE, col = blue, border = "white",
         main = "Spillover intensity", xlab = expression(rho))
    abline(v = c(x$rho_hat, x$rho_ci), lty = c(2, 3, 3), lwd = 2)
  }
  if (kind == "trace") {
    plot(x$rho_draws, type = "l", col = blue, xlab = "Draw", ylab = expression(rho),
         main = sprintf("Acceptance %.1f%%   ESS %.1f", 100 * x$acc_rho, x$rho_ess))
    abline(h = x$rho_hat, lty = 2)
  }
  if (kind == "kappa") {
    tests <- x$kappa_test
    y <- vapply(tests, "[[", numeric(1), "statistic")
    ref <- tests[[1]]$reference_statistics
    cv <- tests[[1]]$critical_value
    .axes(p$time_post, c(ref, y), "Exposure specification test", expression(kappa[A]))
    rect(0, min(ref), length(y) + 1, max(ref), col = adjustcolor(blue, 0.10), border = NA)
    abline(h = cv, col = red, lty = 2)
    lines(y, col = blue)
    points(y, pch = 16, col = ifelse(y > cv, red, blue))
    legend("topright", "Critical value", col = red, lty = 2, bty = "n")
  }
  if (kind == "sensitivity") {
    .check(!is.null(x$cd$sensitivity), "Sensitivity requires clean controls.")
    count <- min(2, x$cd$sensitivity$n_clean)
    grid <- seq(0, max(abs(x$effects_panel[, 1])), length.out = 50)
    vals <- do.call(cbind, lapply(seq_len(count), function(i) as.matrix(bias_bounds(x, i, grid)[, -1])))
    matplot(grid, vals, type = "l", col = c(blue, red), lty = rep(seq_len(count), each = 2),
            lwd = 2, xlab = "Largest missed spillover", ylab = "Worst-case absolute bias",
            main = "Sensitivity to missed spillovers")
    legend("topleft", paste(rep(c("Spillover-aware", "Pure donor"), count),
      rep(seq_len(count), each = 2), "missed"), col = c(blue, red), lty = rep(seq_len(count), each = 2),
      lwd = 2, bty = "n")
  }
  invisible(x)
}

#' Plot SAR validation results
#' @param result Output of prior_predictive().
#' @param report Output of geweke_test().
#' @param save Optional PDF, PNG or SVG filename.
#' @return The input, invisibly.
#' @export
plot_prior_predictive <- function(result, save = NULL) {
  if (.device(save, 11, 8)) on.exit(grDevices::dev.off())
  old <- par(mfrow = c(3, 3), mar = c(3, 3, 2, 1))
  on.exit(par(old), add = TRUE, after = FALSE)
  for (key in names(result$stats)) {
    v <- result$stats[[key]]
    v <- v[is.finite(v)]
    obs <- result$observed[key]
    title <- if (length(obs)) sprintf("%s (p = %.3f)", key, result$p_values[key]) else key
    if (!length(v)) { plot.new(); title(main = title); next }
    hist(v, main = title, xlab = "", ylab = "", col = "#126A83", border = "white",
         xlim = range(c(v, obs), finite = TRUE), breaks = min(100, max(1, grDevices::nclass.FD(v))))
    if (isTRUE(is.finite(obs))) abline(v = obs, col = "#C14B30", lwd = 2)
  }
  invisible(result)
}

#' @rdname plot_prior_predictive
#' @export
plot_geweke <- function(report, save = NULL) {
  if (.device(save, 8, 6)) on.exit(grDevices::dev.off())
  old <- par(mar = c(4, 10, 3, 1))
  on.exit(par(old), add = TRUE, after = FALSE)
  tab <- report$table
  y <- rev(seq_len(nrow(tab)))
  z <- report$z_crit
  plot(tab$z, y, type = "n", yaxt = "n", xlab = "z", ylab = "", xlim = range(-z, z, tab$z, finite = TRUE),
       main = paste("Geweke joint distribution test,", report$kernel))
  rect(-z, 0, z, length(y) + 1, col = "#DFEEF2", border = NA)
  abline(v = 0, col = "gray50")
  labels <- ifelse(is.finite(tab$z), tab$g, paste(tab$g, "(undefined)"))
  axis(2, at = y, labels = labels, las = 1, cex.axis = 0.8)
  points(tab$z, y, col = ifelse(abs(tab$z) > z, "#C14B30", "#126A83"), pch = 16)
  invisible(report)
}
