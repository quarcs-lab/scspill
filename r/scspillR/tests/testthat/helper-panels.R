small_panel <- function() {
  df <- expand.grid(time = 1:16, id = c("T", "A", "B", "C", "D", "E"), stringsAsFactors = FALSE)
  df$tr <- as.integer(df$id == "T" & df$time > 12)
  df$y <- .with_seed(54, stats::rnorm(nrow(df))) + df$tr
  df$x <- seq_len(nrow(df))/50
  list(df = df, outcome = "y", unitid = "id", time = "time", treat = "tr")
}

sar_args <- function() {
  labels <- LETTERS[1:5]
  W <- rook_W(1, 5)
  dimnames(W) <- list(labels, labels)
  c(small_panel(), list(spatial_w = c(B = 1, E = 2), spatial_W = W, covariates = "x",
                        seed = 23, m_iter = 100, burn = 30))
}

cd_args <- function() c(small_panel(), list(method = "cd"))
