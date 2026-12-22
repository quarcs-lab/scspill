test_that("Prop 99 matches both Python specifications and the v3 sensitivity thresholds", {
  for (n in c(51, 41)) {
    res <- scspill(load_california_cd(n))
    expect_lt(abs(res$att - if (n == 51) -9.43994207393 else -10.0609401651), 0.001)
    expect_equal(res$att, mean(res$effects_panel[, "CA"]))
    expect_equal(res$cd$rank, if (n == 51) 14 else 4)
    expect_equal(unname(rowSums(res$scm_matrix)), rep(1, n))
    expect_equal(unname(diag(res$scm_matrix)), numeric(n))
    expect_true(all(res$scm_matrix >= 0))
    expect_null(res$att_ci)
    expect_true(all(is.na(res$time_series$counterfactual_lower[1:19])))
    expect_identical(res$effect_ci, res$pointwise_ci)
    expect_equal(unname(res$time_series$counterfactual_lower[20:31]),
                 unname(res$inputs$Y0[20:31] - res$effect_ci$CA$upper))
    test <- test_hypothesis(res, diag(n)[-1, ], period = 1990)
    expect_equal(test$critical_value, max(test$reference_statistics))
    expect_equal(test$p_value, mean(test$reference_statistics >= test$statistic))
    if (n == 51) {
      expect_true(all(res$effect_ci$CA$upper[1:2] >= 0))
      slopes <- vapply(1:2, function(i) sensitivity_coefficients(res, i)[1], numeric(1))
      expect_equal(round(max(res$effects_panel[, "CA"]) / slopes, 2), c(17.07, 9.66))
      expect_equal(bias_bounds(res, 2, 0:3)$spillover_aware, slopes[2] * 0:3)
    }
  }
})

test_that("exposure structures agree where they should and enforce rank", {
  cfg <- cd_args()
  common <- scspill(cfg, affected_units = c("B", "C"), spillover_structure = "homogeneous")
  decay <- scspill(cfg, unit_distances = c(B = 0, C = 0), spillover_structure = "distance_decay")
  custom <- scspill(cfg, effect_matrix = common$effect_matrix[6:1, ], spillover_structure = "custom")
  expect_equal(common$effects_panel, decay$effects_panel)
  expect_equal(common$effects_panel, custom$effects_panel)
  expect_equal(common$effects_panel[, "B"], common$effects_panel[, "C"])
  diff <- scspill(cfg, unit_distances = c(B = 0, C = log(2)), spillover_structure = "distance_decay")
  expect_equal(diff$effects_panel[, "B"], 2 * diff$effects_panel[, "C"])
  expect_error(scspill(cfg, affected_units = LETTERS[1:5]), "unidentified")
  expect_error(scspill(cfg, affected_units = "T"), "control")
  expect_error(scspill(cfg, spillover_structure = "custom", effect_matrix = unname(common$effect_matrix)),
               "effect_matrix")
  candidates <- list(shared = common$effect_matrix, free = list(affected_units = c("C", "B")))
  selection <- select_structure_by_kappa(common, candidates)
  expect_equal(selection$best, "free")
  expect_equal(names(selection$statistics), names(candidates))
})

test_that("kappa rejects ambiguous candidate names and exposure settings", {
  res <- scspill(cd_args())
  valid <- list(affected_units = c("A", "B"))
  for (labels in list(NULL, c("", "b"), c("a", NA_character_), c("a", "a"))) {
    expect_error(select_structure_by_kappa(res, setNames(list(valid, valid), labels)), "candidates")
  }
  for (bad in list(list(c("A", "B")), list(affected_units = "A", "B"),
                   list(affected_units = "A", affected_units = "B"), list(affected = "A"),
                   setNames(list("A"), NA_character_))) {
    expect_error(select_structure_by_kappa(res, list(test = bad)), "candidate")
  }
  choice <- select_structure_by_kappa(res, list(direct = list(), exposed = valid))
  expect_identical(colnames(choice$matrices$direct), "T")
  expect_identical(colnames(choice$matrices$exposed), c("T", "A", "B"))
})

test_that("contrasts, LOO and efficient fit preserve the identity-weighted headline", {
  cfg <- cd_args()
  cfg$affected_units <- "C"
  res <- scspill(cfg, weighting = "efficient", reference_mode = "leave_one_period_out",
                 ci_method = "published", quantile_method = "linear")
  plain <- scspill(cfg)
  expect_equal(res$att, plain$att)
  expect_identical(res$published_ci, res$effect_ci)
  expect_false(isTRUE(all.equal(res$placebo_effects, plain$placebo_effects)))
  expect_equal(dim(res$cd$efficient$effects_panel), dim(res$effects_panel))
  C <- setNames(c(1, numeric(5)), res$unit_labels)
  observed <- test_hypothesis(res, rev(C), period = 14)
  expect_equal(observed$p_value, unname(res$pointwise_p_values["14", "T"]))
  expect_equal(observed$critical_value, unname(quantile(observed$reference_statistics, 0.95)))
  w <- test_hypothesis(res, C, d = 1, weight = "inverse_covariance")
  expect_equal(w$statistic, unname((res$effects_panel[1, 1] - 1)^2 / mean(res$placebo_effects[, 1]^2)))
  expect_error(test_hypothesis(res, C, period = 1), "period")
  expect_error(test_hypothesis(res, C, weight = -1), "positive definite")
  expect_error(test_hypothesis(res, C[-1]), "one finite column")
  expect_error(test_hypothesis(res, diag(6)[1:2, ], d = 1:3), "Invalid d")
})

test_that("multiple treatments must persist from a common start", {
  cfg <- cd_args()
  cfg$df$tr[cfg$df$id == "C" & cfg$df$time >= 13] <- 1
  fit <- scspill(cfg)
  expect_equal(fit$treated_labels, c("C", "T"))
  expect_equal(fit$att_by_unit, colMeans(fit$effects_panel[, 1:2]))
  expect_equal(fit$att, fit$att_by_unit[["C"]])
  cfg$df$tr[cfg$df$id == "C" & cfg$df$time == 15] <- 0
  expect_error(scspill(cfg), "stay on")
  cfg$df$tr[cfg$df$id == "C" & cfg$df$time == 13] <- 0
  expect_error(scspill(cfg), "common start")
})

test_that("simplex fallback recovers the intercept-adjusted minimum", {
  cfg <- cd_args()
  plain <- scspill(cfg)
  fallback <- scspill(cfg, scm_maxiter = 1)
  expect_equal(colSums(fallback$pre_residuals^2), colSums(plain$pre_residuals^2), tolerance = 1e-6)
})

test_that("distance overrides replace bundled per-unit assumptions", {
  cfg <- SCSPILLConfig(load_california_cd(), spillover_structure = "distance_decay",
                       unit_distances = c(AZ = 1, NV = 0.5))
  expect_null(cfg$affected_units)
  expect_equal(.panel(cfg)$affected_labels, c("AZ", "NV"))
})

test_that("one post period keeps matrix dimensions and time labels", {
  cfg <- cd_args()
  cfg$df <- cfg$df[cfg$df$time <= 13, ]
  res <- scspill(cfg, affected_units = "B")
  expect_equal(dim(res$effects_panel), c(1, 6))
  expect_equal(rownames(res$effect_ci$T), "13")
  expect_equal(names(res$kappa_test), "13")
  expect_equal(test_hypothesis(res, diag(6)[1, ])$p_value, unname(res$pointwise_p_values[1, 1]))
})
