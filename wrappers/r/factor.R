# Zero-dependency R wrapper around the pure-Rust `factor-cli` binary.
#
# Marshals R matrices, data.frames, and data.tables to temporary CSV files via
# `data.table::fwrite` (falling back to `utils::write.csv` if `data.table` is
# unavailable), calls `factor-cli --json --full`, and parses the JSON payload
# into tidy R lists, matrices, and data.frames (using `jsonlite` when installed
# or the embedded pure base-R RFC-8259 JSON parser otherwise).
#
# Usage:
#   source("wrappers/r/factor.R")
#   res <- factor_pca(returns_mat, k = 5)
#   res <- factor_ipca(panel_df, k = 5, include_alpha = TRUE)
#   res <- factor_three_pass(returns_mat, factors_mat, k = 5)
#   res <- factor_hlz(c(MKT = 4.2, SMB = 2.1, HML = 3.5), alpha = 0.05)
#   res <- factor_sharpe(bench_mat, test_mat)

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

find_factor_cli <- function(binary = NULL) {
  exe <- if (.Platform$OS.type == "windows") "factor-cli.exe" else "factor-cli"

  is_exec <- function(p) {
    is.character(p) && length(p) == 1L && nzchar(p) &&
      file.exists(p) && !dir.exists(p)
  }

  if (!is.null(binary)) {
    p <- normalizePath(path.expand(binary), mustWork = FALSE)
    if (is_exec(p)) return(p)
    stop("Specified factor-cli binary not found: ", binary, call. = FALSE)
  }

  env_bin <- Sys.getenv("FACTOR_CLI_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- normalizePath(path.expand(env_bin), mustWork = FALSE)
    if (is_exec(p)) return(p)
    stop("FACTOR_CLI_BIN does not point to an existing binary: ", env_bin, call. = FALSE)
  }

  candidates <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    candidates <- c(
      candidates,
      file.path(cargo_target, "release", exe),
      file.path(cargo_target, "debug", exe)
    )
  }

  # Resolve repository root if sourced from wrappers/r/factor.R or repo root.
  cwd <- normalizePath(getwd(), mustWork = FALSE)
  roots <- unique(c(
    cwd,
    dirname(cwd),
    dirname(dirname(cwd))
  ))
  for (r in roots) {
    candidates <- c(
      candidates,
      file.path(r, "target", "release", exe),
      file.path(r, "target", "debug", exe)
    )
  }

  for (cand in unique(candidates)) {
    if (is_exec(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  on_path <- unname(Sys.which(exe))
  if (is_exec(on_path)) return(on_path)
  on_path2 <- unname(Sys.which("factor-cli"))
  if (is_exec(on_path2)) return(on_path2)

  stop(
    "Could not locate `factor-cli` binary. Build it with ",
    "`cargo build --release --bin factor-cli` or set `FACTOR_CLI_BIN`.",
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Fast CSV writer (prefers data.table::fwrite)
# ---------------------------------------------------------------------------

.factor_write_csv <- function(df, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(
      df,
      file = path,
      na = "",
      scipen = 0L,
      quote = "auto",
      showProgress = FALSE
    )
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, na = "", quote = FALSE)
  }
  invisible(path)
}

.factor_write_wide_csv <- function(mat, path, row_prefix = "ASSET",
                                   id_header = "asset_id", allow_1d = FALSE) {
  if (is.null(dim(mat)) && allow_1d) {
    v <- as.numeric(mat)
    mat <- matrix(v, nrow = 1L, ncol = length(v))
    if (!is.null(names(v))) colnames(mat) <- names(v)
  } else {
    mat <- as.matrix(mat)
    storage.mode(mat) <- "double"
  }
  if (length(dim(mat)) != 2L || nrow(mat) == 0L || ncol(mat) == 0L) {
    stop("Input matrix must be a non-empty 2D numeric matrix.", call. = FALSE)
  }
  if (any(is.infinite(mat))) {
    stop("Input matrix contains non-finite (+/-Inf) entries.", call. = FALSE)
  }
  r_names <- rownames(mat)
  if (is.null(r_names) || any(!nzchar(r_names))) {
    r_names <- sprintf("%s_%04d", row_prefix, seq_len(nrow(mat)))
  }
  c_names <- colnames(mat)
  if (is.null(c_names) || any(!nzchar(c_names))) {
    c_names <- sprintf("T%04d", seq_len(ncol(mat)))
  }

  df <- as.data.frame(mat, stringsAsFactors = FALSE, check.names = FALSE)
  names(df) <- c_names
  df <- cbind(stats::setNames(data.frame(r_names, stringsAsFactors = FALSE), id_header), df)
  .factor_write_csv(df, path)
}

.factor_write_long_panel_csv <- function(returns, characteristics, path) {
  r <- as.matrix(returns)
  storage.mode(r) <- "double"
  d <- dim(characteristics)
  if (length(d) != 3L) {
    stop("`characteristics` must be a 3D array of dimensions (T, N, L).", call. = FALSE)
  }
  n_assets <- nrow(r)
  n_periods <- ncol(r)
  if (d[1L] != n_periods || d[2L] != n_assets) {
    stop(
      sprintf(
        "`characteristics` dim (%d, %d, %d) incompatible with `returns` (%d, %d); expected (T, N, L).",
        d[1L], d[2L], d[3L], n_assets, n_periods
      ),
      call. = FALSE
    )
  }
  n_chars <- d[3L]
  a_ids <- rownames(r)
  if (is.null(a_ids)) a_ids <- sprintf("ASSET_%04d", seq_len(n_assets))
  p_ids <- colnames(r)
  if (is.null(p_ids)) p_ids <- sprintf("P%04d", seq_len(n_periods))
  dn <- dimnames(characteristics)
  c_names <- if (!is.null(dn) && !is.null(dn[[3L]])) dn[[3L]] else sprintf("CHAR_%02d", seq_len(n_chars))

  # Construct long table in (asset, period) order without nested R loops.
  asset_col <- rep(a_ids, each = n_periods)
  period_col <- rep(p_ids, times = n_assets)
  ret_col <- as.numeric(t(r))

  cols <- list(asset_id = asset_col, period = period_col, ret = ret_col)
  for (l in seq_len(n_chars)) {
    # characteristics[, , l] is T x N; as.numeric() stacks column-by-column = asset-major, period-minor.
    cols[[c_names[l]]] <- as.numeric(characteristics[, , l, drop = FALSE])
  }
  df <- as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
  .factor_write_csv(df, path)
}

# ---------------------------------------------------------------------------
# Zero-dependency RFC-8259 JSON parser (uses jsonlite if installed, else base R)
# ---------------------------------------------------------------------------

.factor_parse_json_base <- function(txt) {
  chars <- strsplit(txt, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  is_ws <- chars %in% c(" ", "\t", "\r", "\n")
  is_num <- chars %in% c(
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "e", "E", ".", "+", "-"
  )
  pos <- 1L

  skip_ws <- function() {
    while (pos <= n && is_ws[pos]) {
      pos <<- pos + 1L
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L # consume opening '"'
    out <- character(0L)
    start <- pos
    while (pos <= n) {
      ch <- chars[pos]
      if (ch == "\"") {
        if (pos > start) out <- c(out, paste(chars[start:(pos - 1L)], collapse = ""))
        pos <<- pos + 1L
        return(paste(out, collapse = ""))
      }
      if (ch == "\\") {
        if (pos > start) out <- c(out, paste(chars[start:(pos - 1L)], collapse = ""))
        pos <<- pos + 1L
        esc <- chars[pos]
        rep_ch <- switch(
          esc,
          "\"" = "\"",
          "\\" = "\\",
          "/" = "/",
          "b" = "\b",
          "f" = "\f",
          "n" = "\n",
          "r" = "\r",
          "t" = "\t",
          "u" = {
            hex <- paste(chars[(pos + 1L):(pos + 4L)], collapse = "")
            pos <<- pos + 4L
            intToUtf8(strtoi(hex, 16L))
          },
          esc
        )
        out <- c(out, rep_ch)
        pos <<- pos + 1L
        start <- pos
      } else {
        pos <<- pos + 1L
      }
    }
    stop("Unterminated JSON string.", call. = FALSE)
  }

  parse_number <- function() {
    start <- pos
    while (pos <= n && is_num[pos]) {
      pos <<- pos + 1L
    }
    raw <- paste(chars[start:(pos - 1L)], collapse = "")
    as.numeric(raw)
  }

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    skip_ws()
    items <- list()
    if (pos <= n && chars[pos] == "]") {
      pos <<- pos + 1L
      return(items)
    }
    idx <- 1L
    repeat {
      skip_ws()
      items[[idx]] <- parse_value()
      idx <- idx + 1L
      skip_ws()
      if (pos <= n && chars[pos] == ",") {
        pos <<- pos + 1L
      } else if (pos <= n && chars[pos] == "]") {
        pos <<- pos + 1L
        break
      } else {
        stop("Malformed JSON array at position ", pos, call. = FALSE)
      }
    }
    items
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    skip_ws()
    obj <- list()
    if (pos <= n && chars[pos] == "}") {
      pos <<- pos + 1L
      return(obj)
    }
    repeat {
      skip_ws()
      key <- parse_string()
      skip_ws()
      if (pos > n || chars[pos] != ":") {
        stop("Expected ':' in JSON object at position ", pos, call. = FALSE)
      }
      pos <<- pos + 1L
      skip_ws()
      obj[[key]] <- parse_value()
      skip_ws()
      if (pos <= n && chars[pos] == ",") {
        pos <<- pos + 1L
      } else if (pos <= n && chars[pos] == "}") {
        pos <<- pos + 1L
        break
      } else {
        stop("Malformed JSON object at position ", pos, call. = FALSE)
      }
    }
    obj
  }

  parse_value <- function() {
    skip_ws()
    if (pos > n) stop("Unexpected end of JSON input.", call. = FALSE)
    ch <- chars[pos]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t") {
      pos <<- pos + 4L
      return(TRUE)
    }
    if (ch == "f") {
      pos <<- pos + 5L
      return(FALSE)
    }
    if (ch == "n") {
      pos <<- pos + 4L
      return(NULL)
    }
    parse_number()
  }

  parse_value()
}

.factor_read_json <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(path, simplifyVector = FALSE))
  }
  txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .factor_parse_json_base(txt)
}

# ---------------------------------------------------------------------------
# Tidy R coercions (consistent whether parsed via jsonlite or base R)
# ---------------------------------------------------------------------------

.as_num_vec <- function(x) {
  if (is.null(x)) return(NULL)
  vapply(x, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1L))
}

.as_int_vec <- function(x) {
  if (is.null(x)) return(NULL)
  vapply(x, function(v) if (is.null(v)) NA_integer_ else as.integer(v), integer(1L))
}

.as_num_mat <- function(x) {
  if (is.null(x) || length(x) == 0L) return(NULL)
  rows <- lapply(x, .as_num_vec)
  do.call(rbind, rows)
}

.as_records_df <- function(records) {
  if (is.null(records) || length(records) == 0L) {
    return(data.frame(stringsAsFactors = FALSE))
  }
  keys <- names(records[[1L]])
  cols <- list()
  for (k in keys) {
    vals <- lapply(records, function(r) r[[k]])
    # Skip nested vectors like `eta` (extracted separately as a matrix).
    if (any(vapply(vals, function(v) is.list(v) || length(v) > 1L, logical(1L)))) {
      next
    }
    non_null <- Filter(Negate(is.null), vals)
    if (length(non_null) == 0L) {
      cols[[k]] <- rep(NA_real_, length(vals))
    } else if (is.character(non_null[[1L]])) {
      cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA_character_ else as.character(v), character(1L))
    } else if (is.logical(non_null[[1L]])) {
      cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA else isTRUE(v), logical(1L))
    } else {
      cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1L))
    }
  }
  as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
}

# ---------------------------------------------------------------------------
# Subprocess invocation
# ---------------------------------------------------------------------------

.factor_exec <- function(args, threads = NULL, binary = NULL) {
  bin <- find_factor_cli(binary)
  tmp_dir <- tempfile("factor_r_out_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  out_json <- file.path(tmp_dir, "out.json")
  full_args <- as.character(args)
  if (!is.null(threads)) {
    full_args <- c(full_args, "--threads", as.character(as.integer(threads)))
  }
  full_args <- c(full_args, "--output", out_json)

  err_out <- suppressWarnings(
    system2(bin, args = full_args, stdout = FALSE, stderr = TRUE)
  )
  status <- attr(err_out, "status")
  if (!is.null(status) && status != 0L) {
    stop(
      sprintf(
        "factor-cli exited with status %d: %s",
        status,
        paste(err_out, collapse = "\n")
      ),
      call. = FALSE
    )
  }
  if (!file.exists(out_json)) {
    stop("factor-cli did not write expected JSON output.", call. = FALSE)
  }
  .factor_read_json(out_json)
}

# ---------------------------------------------------------------------------
# Payload tidy converters
# ---------------------------------------------------------------------------

.tidy_pca <- function(raw) {
  out <- list(
    n_assets = as.integer(raw$n_assets),
    n_periods = as.integer(raw$n_periods),
    k = as.integer(raw$k),
    dual_form = as.character(raw$dual_form),
    eigenvalues = .as_num_vec(raw$eigenvalues),
    explained_variance_ratio = .as_num_vec(raw$explained_variance_ratio),
    cumulative_variance_ratio = .as_num_vec(raw$cumulative_variance_ratio),
    total_r2 = as.numeric(raw$total_r2),
    sigma_sq_hat = as.numeric(raw$sigma_sq_hat)
  )
  if (!is.null(raw$loadings)) {
    out$loadings <- .as_num_mat(raw$loadings)
    colnames(out$loadings) <- sprintf("F%d", seq_len(ncol(out$loadings)))
  }
  if (!is.null(raw$factors)) {
    out$factors <- .as_num_mat(raw$factors)
    rownames(out$factors) <- sprintf("F%d", seq_len(nrow(out$factors)))
  }
  if (!is.null(raw$asset_r2)) {
    out$asset_r2 <- .as_num_vec(raw$asset_r2)
  }
  if (!is.null(raw$information_criteria)) {
    ic <- raw$information_criteria
    optima <- c(
      ic1 = as.integer(ic$k_opt_ic1),
      ic2 = as.integer(ic$k_opt_ic2),
      ic3 = as.integer(ic$k_opt_ic3),
      er = as.integer(ic$k_opt_er),
      gr = as.integer(ic$k_opt_gr)
    )
    ic_obj <- list(k_max = as.integer(ic$k_max), optima = optima)
    if (!is.null(ic$ic_p1)) {
      k_max <- as.integer(ic$k_max)
      # mse_by_k, ic_p1..3, and pc_p1..3 are indexed k = 0..k_max (length k_max + 1),
      # whereas er_ratio and gr_ratio are defined for k = 1..k_max (length k_max).
      er <- .as_num_vec(ic$er_ratio)
      gr <- .as_num_vec(ic$gr_ratio)
      ic_obj$table <- data.frame(
        k = 0L:k_max,
        mse = .as_num_vec(ic$mse_by_k),
        ic_p1 = .as_num_vec(ic$ic_p1),
        ic_p2 = .as_num_vec(ic$ic_p2),
        ic_p3 = .as_num_vec(ic$ic_p3),
        pc_p1 = .as_num_vec(ic$pc_p1),
        pc_p2 = .as_num_vec(ic$pc_p2),
        pc_p3 = .as_num_vec(ic$pc_p3),
        er_ratio = if (length(er) == k_max) c(NA_real_, er) else er,
        gr_ratio = if (length(gr) == k_max) c(NA_real_, gr) else gr,
        stringsAsFactors = FALSE
      )
    }
    out$information_criteria <- ic_obj
  }
  structure(out, class = c("factor_pca", "list"))
}

.tidy_ipca <- function(raw) {
  out <- list(
    converged = isTRUE(raw$converged),
    iterations = as.integer(raw$iterations),
    final_diff = as.numeric(raw$final_diff),
    total_r2 = as.numeric(raw$total_r2),
    predictive_r2 = as.numeric(raw$predictive_r2),
    managed_total_r2 = as.numeric(raw$managed_total_r2),
    managed_predictive_r2 = as.numeric(raw$managed_predictive_r2),
    factor_means = .as_num_vec(raw$factor_means),
    initial_objective = as.numeric(raw$initial_objective),
    final_objective = as.numeric(raw$final_objective)
  )
  if (!is.null(raw$gamma_beta)) {
    out$gamma_beta <- .as_num_mat(raw$gamma_beta)
    colnames(out$gamma_beta) <- sprintf("F%d", seq_len(ncol(out$gamma_beta)))
  }
  out$gamma_alpha <- if (is.null(raw$gamma_alpha)) NULL else .as_num_vec(raw$gamma_alpha)
  if (!is.null(raw$factor_cov)) {
    out$factor_cov <- .as_num_mat(raw$factor_cov)
  }
  if (!is.null(raw$factors)) {
    out$factors <- .as_num_mat(raw$factors)
    rownames(out$factors) <- sprintf("F%d", seq_len(nrow(out$factors)))
  }
  structure(out, class = c("factor_ipca", "list"))
}

.tidy_three_pass <- function(raw) {
  diag_df <- .as_records_df(raw$diagnostics)
  rp <- .as_num_vec(raw$risk_premia)
  if (nrow(diag_df) == length(rp) && "name" %in% names(diag_df)) {
    names(rp) <- diag_df$name
  }
  out <- list(
    n_factors = as.integer(raw$n_factors),
    latent_risk_premia = .as_num_vec(raw$latent_risk_premia),
    zero_beta_rate = if (is.null(raw$zero_beta_rate)) NULL else as.numeric(raw$zero_beta_rate),
    risk_premia = rp,
    cross_sectional_r2 = as.numeric(raw$cross_sectional_r2),
    pca_total_r2 = as.numeric(raw$pca_total_r2),
    diagnostics = diag_df
  )
  if (!is.null(raw$diagnostics) && length(raw$diagnostics) > 0L && !is.null(raw$diagnostics[[1L]]$eta)) {
    out$eta <- do.call(rbind, lapply(raw$diagnostics, function(d) .as_num_vec(d$eta)))
    rownames(out$eta) <- diag_df$name
    colnames(out$eta) <- sprintf("V%d", seq_len(ncol(out$eta)))
  }
  if (!is.null(raw$cov_iid)) {
    out$cov_iid <- .as_num_mat(raw$cov_iid)
    rownames(out$cov_iid) <- diag_df$name
    colnames(out$cov_iid) <- diag_df$name
  }
  if (!is.null(raw$cov_hac)) {
    out$cov_hac <- .as_num_mat(raw$cov_hac)
    rownames(out$cov_hac) <- diag_df$name
    colnames(out$cov_hac) <- diag_df$name
  }
  structure(out, class = c("factor_three_pass", "list"))
}

.tidy_hlz <- function(raw) {
  hurdles <- vapply(raw$hurdles, as.numeric, numeric(1L))
  out <- list(
    m_effective = as.integer(raw$m_effective),
    alpha = as.numeric(raw$alpha),
    c_m = as.numeric(raw$c_m),
    n_rejected_raw = as.integer(raw$n_rejected_raw),
    n_rejected_bonferroni = as.integer(raw$n_rejected_bonferroni),
    n_rejected_holm = as.integer(raw$n_rejected_holm),
    n_rejected_bh = as.integer(raw$n_rejected_bh),
    n_rejected_bhy = as.integer(raw$n_rejected_bhy),
    hurdles = hurdles
  )
  if (!is.null(raw$tests)) {
    out$tests <- .as_records_df(raw$tests)
  }
  structure(out, class = c("factor_hlz", "list"))
}

.tidy_sharpe <- function(raw) {
  out <- list(
    estimator = as.character(raw$estimator),
    k1 = as.integer(raw$k1),
    k2 = as.integer(raw$k2),
    t_obs = as.integer(raw$t_obs),
    sh2_benchmark = as.numeric(raw$sh2_benchmark),
    sh2_combined = as.numeric(raw$sh2_combined),
    delta_sh2 = as.numeric(raw$delta_sh2),
    grs_f_stat = as.numeric(raw$grs_f_stat),
    p_value = as.numeric(raw$p_value),
    wald_chi2_stat = as.numeric(raw$wald_chi2_stat),
    wald_chi2_pvalue = as.numeric(raw$wald_chi2_pvalue)
  )
  if (!is.null(raw$df1)) out$df1 <- as.integer(raw$df1)
  if (!is.null(raw$df2)) out$df2 <- as.integer(raw$df2)
  if (!is.null(raw$alphas)) {
    out$alphas <- .as_num_vec(raw$alphas)
    out$alpha_se_ols <- .as_num_vec(raw$alpha_se_ols)
    out$alpha_t_ols <- .as_num_vec(raw$alpha_t_ols)
    out$betas <- .as_num_mat(raw$betas)
    out$alpha_table <- data.frame(
      factor = sprintf("TEST_%02d", seq_along(out$alphas)),
      alpha = out$alphas,
      se_ols = out$alpha_se_ols,
      t_ols = out$alpha_t_ols,
      stringsAsFactors = FALSE
    )
  }
  out$summary <- data.frame(
    k1 = out$k1,
    k2 = out$k2,
    t_obs = out$t_obs,
    sh2_benchmark = out$sh2_benchmark,
    sh2_combined = out$sh2_combined,
    delta_sh2 = out$delta_sh2,
    grs_f_stat = out$grs_f_stat,
    p_value = out$p_value,
    wald_chi2_stat = out$wald_chi2_stat,
    wald_chi2_pvalue = out$wald_chi2_pvalue,
    stringsAsFactors = FALSE
  )
  structure(out, class = c("factor_sharpe", "list"))
}

# ---------------------------------------------------------------------------
# Public R Wrapper Functions
# ---------------------------------------------------------------------------

factor_info <- function(binary = NULL) {
  bin <- find_factor_cli(binary)
  out <- system2(bin, args = "info", stdout = TRUE, stderr = TRUE)
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    stop("factor-cli info failed: ", paste(out, collapse = "\n"), call. = FALSE)
  }
  txt <- paste(out, collapse = "\n")
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    jsonlite::fromJSON(txt, simplifyVector = TRUE)
  } else {
    .factor_parse_json_base(txt)
  }
}

factor_pca <- function(returns, k = 5L, k_max = NULL, demean = "none",
                       solver = "auto", full = TRUE, threads = NULL,
                       binary = NULL) {
  tmp_dir <- tempfile("factor_r_pca_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  if (is.character(returns) && length(returns) == 1L) {
    in_path <- returns
  } else if (is.data.frame(returns)) {
    in_path <- file.path(tmp_dir, "returns.csv")
    .factor_write_csv(returns, in_path)
  } else {
    in_path <- file.path(tmp_dir, "returns.csv")
    .factor_write_wide_csv(returns, in_path, row_prefix = "ASSET", id_header = "asset_id")
  }

  args <- c(
    "pca", "--input", in_path,
    "-k", as.character(as.integer(k)),
    "--demean", as.character(demean),
    "--solver", as.character(solver),
    "--json"
  )
  if (!is.null(k_max)) args <- c(args, "--k-max", as.character(as.integer(k_max)))
  if (isTRUE(full)) args <- c(args, "--full")

  .tidy_pca(.factor_exec(args, threads = threads, binary = binary))
}

factor_ipca <- function(data, characteristics = NULL, k = 5L,
                        include_alpha = FALSE, full = TRUE,
                        threads = NULL, binary = NULL) {
  tmp_dir <- tempfile("factor_r_ipca_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  if (is.null(characteristics) && is.character(data) && length(data) == 1L) {
    in_path <- data
  } else if (is.null(characteristics) && is.data.frame(data)) {
    in_path <- file.path(tmp_dir, "panel.csv")
    .factor_write_csv(data, in_path)
  } else {
    if (is.null(characteristics)) {
      stop(
        "Provide a long-panel CSV/data.frame (asset_id, period, ret, chars...) ",
        "or both `data` (N x T returns) and `characteristics` (T x N x L array).",
        call. = FALSE
      )
    }
    in_path <- file.path(tmp_dir, "panel.csv")
    .factor_write_long_panel_csv(data, characteristics, in_path)
  }

  args <- c("ipca", "--input", in_path, "-k", as.character(as.integer(k)), "--json")
  if (isTRUE(include_alpha)) args <- c(args, "--include-alpha")
  if (isTRUE(full)) args <- c(args, "--full")

  .tidy_ipca(.factor_exec(args, threads = threads, binary = binary))
}

factor_three_pass <- function(returns, factors, k = 5L, zero_beta = FALSE,
                              solver = "auto", full = TRUE, threads = NULL,
                              binary = NULL) {
  tmp_dir <- tempfile("factor_r_3pass_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  if (is.character(returns) && length(returns) == 1L) {
    ret_path <- returns
  } else if (is.data.frame(returns)) {
    ret_path <- file.path(tmp_dir, "returns.csv")
    .factor_write_csv(returns, ret_path)
  } else {
    ret_path <- file.path(tmp_dir, "returns.csv")
    .factor_write_wide_csv(returns, ret_path, row_prefix = "ASSET", id_header = "asset_id")
  }

  if (is.character(factors) && length(factors) == 1L) {
    fac_path <- factors
  } else if (is.data.frame(factors)) {
    fac_path <- file.path(tmp_dir, "factors.csv")
    .factor_write_csv(factors, fac_path)
  } else {
    fac_path <- file.path(tmp_dir, "factors.csv")
    .factor_write_wide_csv(
      factors, fac_path,
      row_prefix = "FACTOR", id_header = "factor_name", allow_1d = TRUE
    )
  }

  args <- c(
    "three-pass",
    "--returns", ret_path,
    "--factors", fac_path,
    "-k", as.character(as.integer(k)),
    "--solver", as.character(solver),
    "--json"
  )
  if (isTRUE(zero_beta)) args <- c(args, "--zero-beta")
  if (isTRUE(full)) args <- c(args, "--full")

  .tidy_three_pass(.factor_exec(args, threads = threads, binary = binary))
}

factor_hlz <- function(t_stats, names = NULL, df = NULL, alpha = 0.05,
                       full = TRUE, threads = NULL, binary = NULL) {
  tmp_dir <- tempfile("factor_r_hlz_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  if (is.character(t_stats) && length(t_stats) == 1L) {
    in_path <- t_stats
  } else if (is.data.frame(t_stats)) {
    in_path <- file.path(tmp_dir, "zoo.csv")
    .factor_write_csv(t_stats, in_path)
  } else {
    tv <- as.numeric(t_stats)
    if (length(tv) == 0L || any(!is.finite(tv))) {
      stop("`t_stats` must be a non-empty vector of finite numbers.", call. = FALSE)
    }
    fnames <- if (!is.null(names)) {
      as.character(names)
    } else if (!is.null(base::names(t_stats))) {
      as.character(base::names(t_stats))
    } else {
      sprintf("FACTOR_%04d", seq_along(tv))
    }
    tbl <- data.frame(factor_name = fnames, t_stat = tv, stringsAsFactors = FALSE)
    if (!is.null(df)) {
      dfv <- as.numeric(df)
      if (length(dfv) == 1L) dfv <- rep(dfv, length(tv))
      tbl$df <- dfv
    }
    in_path <- file.path(tmp_dir, "zoo.csv")
    .factor_write_csv(tbl, in_path)
  }

  args <- c(
    "hlz",
    "--input", in_path,
    "--alpha", sprintf("%.17g", as.numeric(alpha)),
    "--json"
  )
  if (isTRUE(full)) args <- c(args, "--full")

  .tidy_hlz(.factor_exec(args, threads = threads, binary = binary))
}

factor_sharpe <- function(benchmark, test_factors, full = TRUE,
                          threads = NULL, binary = NULL) {
  tmp_dir <- tempfile("factor_r_sharpe_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  if (is.character(benchmark) && length(benchmark) == 1L) {
    bench_path <- benchmark
  } else if (is.data.frame(benchmark)) {
    bench_path <- file.path(tmp_dir, "benchmark.csv")
    .factor_write_csv(benchmark, bench_path)
  } else {
    bench_path <- file.path(tmp_dir, "benchmark.csv")
    .factor_write_wide_csv(
      benchmark, bench_path,
      row_prefix = "BENCH", id_header = "factor_name", allow_1d = TRUE
    )
  }

  if (is.character(test_factors) && length(test_factors) == 1L) {
    fac_path <- test_factors
  } else if (is.data.frame(test_factors)) {
    fac_path <- file.path(tmp_dir, "factors.csv")
    .factor_write_csv(test_factors, fac_path)
  } else {
    fac_path <- file.path(tmp_dir, "factors.csv")
    .factor_write_wide_csv(
      test_factors, fac_path,
      row_prefix = "TEST", id_header = "factor_name", allow_1d = TRUE
    )
  }

  args <- c(
    "sharpe",
    "--benchmark", bench_path,
    "--factors", fac_path,
    "--json"
  )
  if (isTRUE(full)) args <- c(args, "--full")

  .tidy_sharpe(.factor_exec(args, threads = threads, binary = binary))
}

factor_estimate <- function(input, factors = NULL, k = NULL, k_max = NULL,
                            alpha = NULL, demean = "none", solver = "auto",
                            zero_beta = FALSE, full = FALSE,
                            threads = NULL, binary = NULL) {
  tmp_dir <- tempfile("factor_r_est_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  if (is.character(input) && length(input) == 1L) {
    in_path <- input
  } else if (is.data.frame(input)) {
    in_path <- file.path(tmp_dir, "input.csv")
    .factor_write_csv(input, in_path)
  } else {
    in_path <- file.path(tmp_dir, "input.csv")
    .factor_write_wide_csv(input, in_path)
  }

  args <- c(
    "estimate",
    "--input", in_path,
    "--demean", as.character(demean),
    "--solver", as.character(solver)
  )
  if (!is.null(factors)) {
    if (is.character(factors) && length(factors) == 1L) {
      fac_path <- factors
    } else {
      fac_path <- file.path(tmp_dir, "factors.csv")
      .factor_write_wide_csv(
        factors, fac_path,
        row_prefix = "FACTOR", id_header = "factor_name", allow_1d = TRUE
      )
    }
    args <- c(args, "--factors", fac_path)
  }
  if (!is.null(k)) args <- c(args, "-k", as.character(as.integer(k)))
  if (!is.null(k_max)) args <- c(args, "--k-max", as.character(as.integer(k_max)))
  if (!is.null(alpha)) args <- c(args, "--alpha", sprintf("%.17g", as.numeric(alpha)))
  if (isTRUE(zero_beta)) args <- c(args, "--zero-beta")
  if (isTRUE(full)) args <- c(args, "--full")

  raw <- .factor_exec(args, threads = threads, binary = binary)
  est <- raw$estimates
  if (!is.null(est$pca)) est$pca <- .tidy_pca(est$pca)
  if (!is.null(est$ipca_restricted)) est$ipca_restricted <- .tidy_ipca(est$ipca_restricted)
  if (!is.null(est$ipca_unrestricted)) est$ipca_unrestricted <- .tidy_ipca(est$ipca_unrestricted)
  if (!is.null(est$three_pass)) est$three_pass <- .tidy_three_pass(est$three_pass)
  if (!is.null(est$hlz)) est$hlz <- .tidy_hlz(est$hlz)
  if (!is.null(est$hlz_asset_means)) est$hlz_asset_means <- .tidy_hlz(est$hlz_asset_means)
  raw$estimates <- est
  raw
}

factor_run <- function(estimator, ...) {
  switch(
    tolower(as.character(estimator)),
    "pca" = factor_pca(...),
    "ipca" = factor_ipca(...),
    "three-pass" = ,
    "three_pass" = ,
    "threepass" = factor_three_pass(...),
    "hlz" = factor_hlz(...),
    "sharpe" = factor_sharpe(...),
    "estimate" = factor_estimate(...),
    "info" = factor_info(...),
    stop("Unknown estimator: ", estimator, call. = FALSE)
  )
}

# ---------------------------------------------------------------------------
# Concise S3 print methods
# ---------------------------------------------------------------------------

print.factor_pca <- function(x, ...) {
  cat(sprintf(
    "Connor-Korajczyk PCA (N=%d, T=%d, K=%d, dual=%s)\n  Total R^2 = %.4f | Residual Var = %.4e\n",
    x$n_assets, x$n_periods, x$k, x$dual_form, x$total_r2, x$sigma_sq_hat
  ))
  if (!is.null(x$information_criteria)) {
    op <- x$information_criteria$optima
    cat(sprintf(
      "  IC selection: ICp1=%d, ICp2=%d, ICp3=%d, ER=%d, GR=%d\n",
      op[["ic1"]], op[["ic2"]], op[["ic3"]], op[["er"]], op[["gr"]]
    ))
  }
  invisible(x)
}

print.factor_ipca <- function(x, ...) {
  cat(sprintf(
    "Kelly-Pruitt-Su IPCA (converged=%s in %d iters)\n  Panel R^2: total=%.4f, pred=%.4f | Managed R^2: total=%.4f, pred=%.4f\n",
    x$converged, x$iterations, x$total_r2, x$predictive_r2,
    x$managed_total_r2, x$managed_predictive_r2
  ))
  invisible(x)
}

print.factor_three_pass <- function(x, ...) {
  cat(sprintf(
    "Giglio-Xiu 3-Pass (K=%d, R^2_CS=%.4f, PCA R^2=%.4f)\n",
    x$n_factors, x$cross_sectional_r2, x$pca_total_r2
  ))
  print(x$diagnostics[, intersect(
    c("name", "risk_premium", "std_error_hac", "t_stat_hac", "p_value_hac", "r_squared", "is_weak_warning"),
    names(x$diagnostics)
  ), drop = FALSE], row.names = FALSE)
  invisible(x)
}

print.factor_hlz <- function(x, ...) {
  cat(sprintf(
    "Harvey-Liu-Zhu Multiple Testing (M=%d, alpha=%.3f, c(M)=%.4f)\n  Rejections: raw=%d, Bonf=%d, Holm=%d, BH=%d, BHY=%d | BHY t-hurdle=%.3f\n",
    x$m_effective, x$alpha, x$c_m, x$n_rejected_raw, x$n_rejected_bonferroni,
    x$n_rejected_holm, x$n_rejected_bh, x$n_rejected_bhy,
    x$hurdles[["bhy_first_t_hurdle"]]
  ))
  invisible(x)
}

print.factor_sharpe <- function(x, ...) {
  cat(sprintf(
    "Barillas-Shanken / GRS Spanning Test (K1=%d, K2=%d, T=%d)\n  Sh^2(bench)=%.4f | Sh^2(comb)=%.4f | Delta=%.4f | GRS F=%.4f (p=%.4e)\n",
    x$k1, x$k2, x$t_obs, x$sh2_benchmark, x$sh2_combined, x$delta_sh2,
    x$grs_f_stat, x$p_value
  ))
  invisible(x)
}
