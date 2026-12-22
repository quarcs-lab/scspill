test_that("bundled cases keep their distinct dates and exposure sets", {
  ca <- .panel(SCSPILLConfig(load_california()))
  expect_equal(c(ca$T0, ca$T1, ca$N, ca$K), c(18, 13, 38, 1))
  expect_equal(names(which(ca$wn > 0)), "Nevada")
  sd <- .panel(SCSPILLConfig(load_sudan()))
  raw <- .panel(SCSPILLConfig(load_sudan(TRUE)))
  expect_equal(c(sd$T0, sd$T1, sd$N, sd$K), c(11, 5, 33, 6))
  expect_equal(unname(raw$X), unname(sd$X))
  expect_equal(raw$Y0, sd$Y0)
  for (n in c(51, 41)) {
    cd <- .panel(SCSPILLConfig(load_california_cd(n)))
    expect_equal(c(cd$T0, cd$N + 1, cd$time_post[1]), c(19, n, 1989))
    expect_true(all(c("AZ", "OR", "NV") %in% cd$affected_labels))
  }
  expect_error(load_california_cd(50), "51 or 41")
  expect_error(config_kwargs(load_california_cd(), "sar"), "no spatial")
})

test_that("label alignment is independent of input and matrix order", {
  cfg <- sar_args()
  p <- .panel(SCSPILLConfig(cfg))
  cfg$spatial_W <- cfg$spatial_W[5:1, c(3:5, 1:2)]
  cfg$df <- cfg$df[nrow(cfg$df):1, ]
  cfg$spatial_w <- rev(cfg$spatial_w)
  expect_identical(.panel(SCSPILLConfig(cfg)), p)
  expect_equal(unname(p$wn), c(0, 1/3, 0, 0, 2/3))
  expect_equal(unname(rowSums(p$Wn)), rep(1, 5))
  expect_equal(p$X[1, 2, 1], cfg$df$x[cfg$df$time == 1 & cfg$df$id == "B"])
  expect_error(scspill(cfg, spatial_w = c(A = -1)), "spatial_w")
  expect_error(scspill(cfg, spatial_w = c(wrong = 1)), "spatial_w")
  expect_error(scspill(cfg, spatial_W = cfg$spatial_W[-1, ]), "spatial_W")
  expect_error(scspill(cfg, spatial_W = matrix(1, 4, 4)), "spatial_W")
})

test_that("a spatial_w table may list extra units but not omit or repeat donors", {
  cfg <- sar_args()
  tab <- data.frame(unit = c("T", "E", "D", "C", "B", "A"), weight = c(9, 2, 0, 0, 1, 0))
  expect_identical(.panel(SCSPILLConfig(cfg, spatial_w = tab)), .panel(SCSPILLConfig(cfg)))
  expect_error(scspill(cfg, spatial_w = tab[-2, ]), "spatial_w")
  expect_error(scspill(cfg, spatial_w = rbind(tab, tab[2, ])), "spatial_w")
})

test_that("non-ASCII labels read from a file keep code point order in both models", {
  skip_if_not(l10n_info()[["UTF-8"]])
  # Kyoto, Osaka and Tokyo in Japanese, in code point order.
  jp <- c("\u4eac\u90fd", "\u5927\u962a", "\u6771\u4eac")
  df <- small_panel()$df
  df$id <- c(T = "T", A = jp[3], B = jp[1], C = "Z", D = jp[2], E = "a")[df$id]
  path <- tempfile(fileext = ".csv")
  on.exit(unlink(path))
  lines <- c(paste(names(df), collapse = ","), do.call(paste, c(df, sep = ",")))
  writeLines(enc2utf8(lines), path, useBytes = TRUE)
  df <- utils::read.csv(path)
  donors <- c("Z", "a", jp)
  cd <- scspill(df = df, outcome = "y", unitid = "id", time = "time", treat = "tr",
                method = "cd", affected_units = jp[1])
  expect_equal(cd$unit_labels, c("T", donors))
  expect_equal(cd$inputs$affected_labels, jp[1])
  W <- rook_W(1, 5)
  dimnames(W) <- list(donors, donors)
  sar <- scspill(df = df, outcome = "y", unitid = "id", time = "time", treat = "tr",
                 spatial_w = setNames(1, jp[2]), spatial_W = W, m_iter = 20, burn = 10, seed = 1)
  expect_equal(names(which(sar$inputs$wn > 0)), jp[2])
  expect_equal(colnames(sar$spillover_panel), donors)
})

test_that("invalid configuration and panel cells are rejected", {
  cfg <- sar_args()
  expect_error(SCSPILLConfig(cfg, invalid = 1), "Unknown")
  expect_error(SCSPILLConfig(cfg, burn = 100), "burn")
  expect_error(SCSPILLConfig(cfg, ci = 1), "ci")
  expect_error(SCSPILLConfig(cfg, affected_units = "A"), "applicable")
  expect_error(SCSPILLConfig(cd_args(), seed = 2), "applicable")
  expect_error(scspill(cfg, df = cfg$df[-1, ]), "Unbalanced")
  expect_error(scspill(cfg, df = rbind(cfg$df, cfg$df[1, ])), "Duplicate")
  for (val in c(2, NA)) {
    bad <- cfg$df
    bad$tr[1] <- val
    expect_error(scspill(cfg, df = bad), "0/1")
  }
  bad <- cfg$df
  bad$x[bad$id == "B"] <- NA_real_
  expect_error(scspill(cfg, df = bad), "covariates")
})
