#!/usr/bin/env Rscript
# Independent R reference oracle and benchmark for factor-rs.
#
# Implements (using only base, stats, utils, and data.table):
#   1. Connor-Korajczyk (1986) asymptotic PCA + Bai-Ng (2002) & Ahn-Horenstein (2013)
#   2. Kelly-Pruitt-Su (2019) Instrumented PCA (IPCA) via ALS (restricted & unrestricted)
#   3. Giglio-Xiu (2021) 3-Pass omitted-factor-robust risk premia estimator
#   4. Harvey-Liu-Zhu (2016) Bonferroni / Holm / BH / BHY multiple testing & t-hurdles
#   5. Barillas-Shanken (2017) squared Sharpe, GRS spanning, HAC spanning & BKRS (2020)
#
# Reads benchmarks/data/parity.csv (+ parity_factors.csv) and
# benchmarks/data/scale.csv (+ scale_factors.csv), plus optional standalone
# parity_zoo.csv, scale_zoo.csv, and real_acm_term_premia.csv when present.
# Writes valid JSON to benchmarks/r_results.json using base R formatting only.

HAS_DT <- requireNamespace("data.table", quietly = TRUE)

# ---------------------------------------------------------------------------
# Path resolution (works whether invoked from repo root or benchmarks/)
# ---------------------------------------------------------------------------
get_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    raw_file <- gsub("~\\+~", " ", sub("^--file=", "", file_arg[1L]))
    script_path <- normalizePath(raw_file, mustWork = FALSE)
    script_dir <- dirname(script_path)
    if (basename(script_dir) == "benchmarks") {
      return(dirname(script_dir))
    }
    return(script_dir)
  }
  cwd <- normalizePath(getwd(), mustWork = FALSE)
  if (basename(cwd) == "benchmarks") {
    return(dirname(cwd))
  }
  cwd
}

REPO_ROOT <- get_repo_root()
DATA_DIR <- file.path(REPO_ROOT, "benchmarks", "data")
OUT_PATH <- file.path(REPO_ROOT, "benchmarks", "r_results.json")

# ---------------------------------------------------------------------------
# Minimal zero-dependency JSON serializer (base R only, IEEE-754 f64 roundtrip)
# ---------------------------------------------------------------------------
j_escape_str <- function(s) {
  if (is.null(s) || length(s) == 0L || is.na(s[1L])) return("null")
  s <- as.character(s[1L])
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

j_num <- function(x) {
  if (is.null(x) || length(x) == 0L) return("null")
  val <- as.numeric(x[1L])
  if (is.na(val) || !is.finite(val)) return("null")
  if (val == 0.0) val <- 0.0
  sprintf("%.17g", val)
}

j_int <- function(x) {
  if (is.null(x) || length(x) == 0L) return("null")
  val <- as.numeric(x[1L])
  if (is.na(val) || !is.finite(val)) return("null")
  sprintf("%.0f", round(val))
}

j_bool <- function(x) {
  if (is.null(x) || length(x) == 0L || is.na(x[1L])) return("null")
  if (isTRUE(as.logical(x[1L]))) "true" else "false"
}

j_num_vec <- function(v) {
  if (is.null(v)) return("null")
  vn <- as.numeric(v)
  if (length(vn) == 0L) return("[]")
  bad <- is.na(vn) | !is.finite(vn)
  vn[!bad & vn == 0.0] <- 0.0
  s <- sprintf("%.17g", vn)
  s[bad] <- "null"
  paste0("[", paste(s, collapse = ","), "]")
}

j_num_mat <- function(m) {
  if (is.null(m)) return("null")
  m <- as.matrix(m)
  nr <- nrow(m)
  if (nr == 0L) return("[]")
  rows <- character(nr)
  for (i in seq_len(nr)) {
    rows[i] <- j_num_vec(m[i, ])
  }
  paste0("[", paste(rows, collapse = ","), "]")
}

j_arr <- function(elems) {
  if (length(elems) == 0L) return("[]")
  paste0("[", paste(elems, collapse = ","), "]")
}

j_obj <- function(fields) {
  if (length(fields) == 0L) return("{}")
  keys <- vapply(names(fields), j_escape_str, character(1L), USE.NAMES = FALSE)
  vals <- vapply(fields, as.character, character(1L), USE.NAMES = FALSE)
  paste0("{", paste0(keys, ":", vals, collapse = ","), "}")
}

# ---------------------------------------------------------------------------
# Numerical helpers matching docs/MATH_SPEC.md and benchmarks/bench_python.py
# ---------------------------------------------------------------------------
sign_normalize_columns <- function(q) {
  q_out <- q
  nc <- ncol(q_out)
  if (nc == 0L) return(q_out)
  for (col in seq_len(nc)) {
    abs_col <- abs(q_out[, col])
    max_abs <- max(abs_col)
    idx <- which(abs_col >= max_abs - 1e-12)[1L]
    if (q_out[idx, col] < 0.0) {
      q_out[, col] <- -q_out[, col]
    }
  }
  q_out
}

newey_west_default_lags <- function(t_obs) {
  if (t_obs <= 1L) return(0L)
  min(as.integer(floor(4.0 * ((t_obs / 100.0)^(2.0 / 9.0)))), t_obs - 1L)
}

newey_west_cov <- function(psi, demean = FALSE, max_lags = NULL) {
  t_obs <- ncol(psi)
  work <- if (demean) sweep(psi, 1L, rowMeans(psi), "-") else psi
  lags <- if (is.null(max_lags)) newey_west_default_lags(t_obs) else min(as.integer(max_lags), t_obs - 1L)
  inv_t <- 1.0 / as.numeric(t_obs)
  omega <- tcrossprod(work) * inv_t
  if (lags >= 1L) {
    for (lag in seq_len(lags)) {
      weight <- 1.0 - as.numeric(lag) / as.numeric(lags + 1L)
      gamma_l <- tcrossprod(
        work[, (lag + 1L):t_obs, drop = FALSE],
        work[, seq_len(t_obs - lag), drop = FALSE]
      ) * inv_t
      omega <- omega + weight * (gamma_l + t(gamma_l))
    }
  }
  0.5 * (omega + t(omega))
}

chol_solve_spd <- function(a_mat, rhs) {
  a_sym <- 0.5 * (a_mat + t(a_mat))
  tryCatch({
    r_chol <- chol(a_sym)
    y_tmp <- forwardsolve(r_chol, rhs, upper.tri = TRUE, transpose = TRUE)
    backsolve(r_chol, y_tmp)
  }, error = function(e) {
    solve(a_sym, rhs)
  })
}

harmonic_number_neumaier <- function(m) {
  s <- 0.0
  c_comp <- 0.0
  for (j in seq.int(from = as.integer(m), to = 1L, by = -1L)) {
    x <- 1.0 / as.numeric(j)
    t_sum <- s + x
    if (abs(s) >= abs(x)) {
      c_comp <- c_comp + ((s - t_sum) + x)
    } else {
      c_comp <- c_comp + ((x - t_sum) + s)
    }
    s <- t_sum
  }
  s + c_comp
}

# ---------------------------------------------------------------------------
# Data loaders (data.table::fread with base utils::read.csv fallback)
# ---------------------------------------------------------------------------
read_csv_df <- function(path) {
  if (HAS_DT) {
    data.table::fread(path, data.table = FALSE, check.names = FALSE, showProgress = FALSE)
  } else {
    utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  }
}

load_long_panel <- function(path) {
  if (HAS_DT) {
    dt <- data.table::fread(path, data.table = TRUE, check.names = FALSE, showProgress = FALSE)
    char_cols <- setdiff(names(dt), c("asset_id", "period", "ret"))
    # Strict C-locale radix ordering matching pandas sort_values.
    data.table::setorderv(dt, c("period", "asset_id"))
    n_assets <- data.table::uniqueN(dt[["asset_id"]])
    n_periods <- data.table::uniqueN(dt[["period"]])
    z_flat <- as.matrix(dt[, char_cols, with = FALSE])
  } else {
    dt <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    char_cols <- setdiff(names(dt), c("asset_id", "period", "ret"))
    ord <- order(as.character(dt[["period"]]), as.character(dt[["asset_id"]]), method = "radix")
    dt <- dt[ord, , drop = FALSE]
    n_assets <- length(unique(dt[["asset_id"]]))
    n_periods <- length(unique(dt[["period"]]))
    z_flat <- as.matrix(dt[, char_cols, drop = FALSE])
  }

  n_chars <- length(char_cols)
  n_rows <- nrow(dt)
  if (n_rows != n_assets * n_periods) {
    stop(sprintf("Unbalanced panel in %s: rows=%d, N=%d, T=%d", path, n_rows, n_assets, n_periods))
  }

  asset_ids <- as.character(dt[["asset_id"]][seq_len(n_assets)])
  periods <- as.character(dt[["period"]][seq.int(1L, n_rows, by = n_assets)])

  # Column-major reshape: each column t holds assets 1..N for period t.
  returns <- matrix(as.numeric(dt[["ret"]]), nrow = n_assets, ncol = n_periods)
  storage.mode(z_flat) <- "double"
  dimnames(z_flat) <- NULL

  list(
    returns = returns,
    z_flat = z_flat,
    n_assets = n_assets,
    n_periods = n_periods,
    n_chars = n_chars,
    n_rows = n_rows,
    asset_ids = asset_ids,
    periods = periods,
    char_cols = char_cols
  )
}

load_wide_matrix <- function(path) {
  dt <- read_csv_df(path)
  skip <- 0L
  while (skip < ncol(dt)) {
    if (is.numeric(dt[[skip + 1L]])) break
    skip <- skip + 1L
  }
  row_ids <- if (skip > 0L) as.character(dt[[1L]]) else paste0("ROW_", seq_len(nrow(dt)))
  col_ids <- as.character(names(dt)[(skip + 1L):ncol(dt)])
  mat <- as.matrix(dt[, (skip + 1L):ncol(dt), drop = FALSE])
  storage.mode(mat) <- "double"
  dimnames(mat) <- NULL
  list(mat = mat, row_ids = row_ids, col_ids = col_ids)
}

load_hlz_csv <- function(path) {
  dt <- read_csv_df(path)
  list(names = as.character(dt[[1L]]), t_stats = as.numeric(dt[[2L]]))
}

# ---------------------------------------------------------------------------
# 1. Connor-Korajczyk (1986) Asymptotic PCA + Bai-Ng / Ahn-Horenstein IC
# ---------------------------------------------------------------------------
asymptotic_pca <- function(returns, k, demean = "none", k_max_ic = NULL) {
  n_assets <- nrow(returns)
  n_periods <- ncol(returns)
  k <- as.integer(k)

  if (demean == "none") {
    r_tilde <- returns
  } else if (demean == "ts") {
    r_tilde <- sweep(returns, 1L, rowMeans(returns), "-")
  } else if (demean == "cs") {
    r_tilde <- sweep(returns, 2L, colMeans(returns), "-")
  } else if (demean == "double") {
    r_tilde <- sweep(sweep(returns, 1L, rowMeans(returns), "-"), 2L, colMeans(returns), "-") + mean(returns)
  } else {
    stop(sprintf("Unknown demean mode: %s", demean))
  }

  nt <- as.numeric(n_assets) * as.numeric(n_periods)
  tss <- sum(r_tilde * r_tilde)
  total_var <- tss / nt

  if (n_periods <= n_assets) {
    dual_form <- "small_t"
    omega <- crossprod(r_tilde) / nt
    omega <- 0.5 * (omega + t(omega))
    eg <- eigen(omega, symmetric = TRUE)
    evals <- as.numeric(eg$values)
    evecs <- sign_normalize_columns(eg$vectors)
    evals[evals < 0.0 & evals > -1e-12] <- 0.0
    u_k <- evecs[, seq_len(k), drop = FALSE]
    sqrt_t <- sqrt(as.numeric(n_periods))
    factors <- sqrt_t * t(u_k)
    loadings <- (r_tilde %*% u_k) / sqrt_t
  } else {
    dual_form <- "small_n"
    omega <- tcrossprod(r_tilde) / nt
    omega <- 0.5 * (omega + t(omega))
    eg <- eigen(omega, symmetric = TRUE)
    evals <- as.numeric(eg$values)
    evecs <- sign_normalize_columns(eg$vectors)
    evals[evals < 0.0 & evals > -1e-12] <- 0.0
    v_k <- evecs[, seq_len(k), drop = FALSE]
    sqrt_n <- sqrt(as.numeric(n_assets))
    s_vals <- sqrt(evals[seq_len(k)])
    loadings <- sweep(sqrt_n * v_k, 2L, s_vals, "*")
    factors <- sweep(crossprod(v_k, r_tilde) / sqrt_n, 1L, s_vals, "/")
  }

  top_evals <- evals[seq_len(k)]
  evr <- if (total_var > 0.0) pmin(pmax(top_evals / total_var, 0.0), 1.0) else numeric(k)
  cvr <- pmin(cumsum(evr), 1.0)

  resid <- r_tilde - loadings %*% factors
  rss <- sum(resid * resid)
  total_r2 <- if (tss > 0.0) 1.0 - rss / tss else 0.0
  sigma_sq_hat <- rss / nt

  tss_i <- rowSums(r_tilde * r_tilde)
  rss_i <- rowSums(resid * resid)
  asset_r2 <- ifelse(tss_i > 0.0, 1.0 - rss_i / tss_i, 0.0)

  ic_json <- NULL
  if (!is.null(k_max_ic)) {
    k_max_ic <- as.integer(k_max_ic)
    v_all <- numeric(k_max_ic + 2L)
    rem <- total_var
    v_all[1L] <- max(rem, 1e-300)
    for (idx in seq_len(k_max_ic + 1L)) {
      rem <- max(rem - max(evals[idx], 0.0), 1e-300)
      v_all[idx + 1L] <- rem
    }
    mse_by_k <- v_all[seq_len(k_max_ic + 1L)]
    sigma_sq <- mse_by_k[k_max_ic + 1L]

    nf <- as.numeric(n_assets)
    tf <- as.numeric(n_periods)
    c_nt_sq <- min(nf, tf)
    g1 <- ((nf + tf) / (nf * tf)) * log((nf * tf) / (nf + tf))
    g2 <- ((nf + tf) / (nf * tf)) * log(c_nt_sq)
    g3 <- log(c_nt_sq) / c_nt_sq
    ks <- as.numeric(0L:k_max_ic)
    ln_v <- log(mse_by_k)

    ic_p1 <- ln_v + ks * g1
    ic_p2 <- ln_v + ks * g2
    ic_p3 <- ln_v + ks * g3
    pc_p1 <- mse_by_k + ks * sigma_sq * g1
    pc_p2 <- mse_by_k + ks * sigma_sq * g2
    pc_p3 <- mse_by_k + ks * sigma_sq * g3

    mu_k <- pmax(evals[seq_len(k_max_ic)], 0.0)
    mu_next <- pmax(evals[2L:(k_max_ic + 1L)], 1e-300)
    er_ratio <- mu_k / mu_next
    num <- log(1.0 + mu_k / v_all[2L:(k_max_ic + 1L)])
    den <- pmax(log(1.0 + pmax(evals[2L:(k_max_ic + 1L)], 0.0) / v_all[3L:(k_max_ic + 2L)]), 1e-300)
    gr_ratio <- num / den

    ic_json <- j_obj(list(
      k_max = j_int(k_max_ic),
      k_opt_ic1 = j_int(which.min(ic_p1) - 1L),
      k_opt_ic2 = j_int(which.min(ic_p2) - 1L),
      k_opt_ic3 = j_int(which.min(ic_p3) - 1L),
      k_opt_er = j_int(which.max(er_ratio)),
      k_opt_gr = j_int(which.max(gr_ratio)),
      mse_by_k = j_num_vec(mse_by_k),
      ic_p1 = j_num_vec(ic_p1),
      ic_p2 = j_num_vec(ic_p2),
      ic_p3 = j_num_vec(ic_p3),
      pc_p1 = j_num_vec(pc_p1),
      pc_p2 = j_num_vec(pc_p2),
      pc_p3 = j_num_vec(pc_p3),
      er_ratio = j_num_vec(er_ratio),
      gr_ratio = j_num_vec(gr_ratio)
    ))
  }

  fields <- list(
    n_assets = j_int(n_assets),
    n_periods = j_int(n_periods),
    k = j_int(k),
    dual_form = j_escape_str(dual_form),
    eigenvalues = j_num_vec(top_evals),
    explained_variance_ratio = j_num_vec(evr),
    cumulative_variance_ratio = j_num_vec(cvr),
    total_r2 = j_num(total_r2),
    sigma_sq_hat = j_num(sigma_sq_hat),
    loadings = j_num_mat(loadings),
    factors = j_num_mat(factors),
    asset_r2 = j_num_vec(asset_r2)
  )
  if (!is.null(ic_json)) {
    fields$information_criteria <- ic_json
  }

  list(
    json = j_obj(fields),
    factors = factors,
    loadings = loadings,
    total_r2 = total_r2,
    all_eigenvalues = evals
  )
}

pca_factor_premia_inference <- function(factors) {
  k <- nrow(factors)
  t_obs <- ncol(factors)
  omega_hac <- newey_west_cov(factors, demean = TRUE)
  means <- rowMeans(factors)
  sds <- apply(factors, 1L, stats::sd)
  se_iid <- sds / sqrt(as.numeric(t_obs))
  se_hac <- sqrt(pmax(diag(omega_hac), 0.0) / as.numeric(t_obs))

  items <- character(k)
  for (j in seq_len(k)) {
    if (se_iid[j] > 1e-15) {
      t_iid <- means[j] / se_iid[j]
      p_iid <- 2.0 * stats::pt(abs(t_iid), df = t_obs - 1L, lower.tail = FALSE)
    } else {
      t_iid <- 0.0
      p_iid <- 1.0
    }
    if (se_hac[j] > 1e-15) {
      t_hac <- means[j] / se_hac[j]
      p_hac <- 2.0 * stats::pnorm(abs(t_hac), lower.tail = FALSE)
    } else {
      t_hac <- 0.0
      p_hac <- 1.0
    }
    items[j] <- j_obj(list(
      factor_index = j_int(j - 1L),
      mean = j_num(means[j]),
      se_iid = j_num(se_iid[j]),
      se_hac = j_num(se_hac[j]),
      t_stat_iid = j_num(t_iid),
      t_stat_hac = j_num(t_hac),
      p_value_iid = j_num(p_iid),
      p_value_hac = j_num(p_hac)
    ))
  }
  j_arr(items)
}

# ---------------------------------------------------------------------------
# 2. Kelly-Pruitt-Su (2019) Instrumented PCA (IPCA) via ALS
# ---------------------------------------------------------------------------
build_managed_portfolios <- function(returns, z_flat, n_assets, n_periods, n_chars) {
  inv_n <- 1.0 / as.numeric(n_assets)
  x_t <- matrix(0.0, nrow = n_periods, ncol = n_chars)
  w_flat <- matrix(0.0, nrow = n_periods, ncol = n_chars * n_chars)
  w_list <- vector("list", n_periods)

  for (t_idx in seq_len(n_periods)) {
    row_start <- (t_idx - 1L) * n_assets + 1L
    row_end <- t_idx * n_assets
    z_t <- z_flat[row_start:row_end, , drop = FALSE]
    r_t <- returns[, t_idx]
    x_t[t_idx, ] <- as.numeric(crossprod(z_t, r_t)) * inv_n
    w_t <- crossprod(z_t) * inv_n
    w_t <- 0.5 * (w_t + t(w_t))
    w_list[[t_idx]] <- w_t
    w_flat[t_idx, ] <- as.numeric(w_t)
  }

  n_counts <- rep(as.numeric(n_assets), n_periods)
  total_ss <- sum(returns * returns)

  list(
    x_t = x_t,
    w_flat = w_flat,
    w_list = w_list,
    n_counts = n_counts,
    total_ss = total_ss,
    t_obs = n_periods,
    n_chars = n_chars
  )
}

ipca_canonical_normalize <- function(gamma_beta, gamma_alpha, factors, prev_gb = NULL) {
  t_obs <- ncol(factors)
  k <- ncol(gamma_beta)

  # Unpivoted reduced QR: gamma_beta = Q %*% R1.
  qobj <- qr(gamma_beta)
  gb <- qr.Q(qobj, complete = FALSE)
  r_piv <- qr.R(qobj, complete = FALSE)
  r1 <- matrix(0.0, nrow = nrow(r_piv), ncol = ncol(r_piv))
  r1[, qobj$pivot] <- r_piv
  f_mat <- r1 %*% factors

  if (!is.null(gamma_alpha)) {
    delta <- as.numeric(crossprod(gb, gamma_alpha))
    ga <- gamma_alpha - as.numeric(gb %*% delta)
    f_mat <- sweep(f_mat, 1L, delta, "+")
  } else {
    ga <- NULL
  }

  m_f <- tcrossprod(f_mat) / as.numeric(t_obs)
  m_f <- 0.5 * (m_f + t(m_f))
  eg <- eigen(m_f, symmetric = TRUE)
  u_mat <- sign_normalize_columns(eg$vectors)
  gb <- gb %*% u_mat
  f_mat <- crossprod(u_mat, f_mat)

  means <- rowMeans(f_mat)
  for (j in seq_len(k)) {
    if (!is.null(prev_gb)) {
      if (abs(means[j]) <= 1e-6) {
        flip <- sum(gb[, j] * prev_gb[, j]) < 0.0
      } else {
        flip <- means[j] < 0.0
      }
    } else {
      if (means[j] < -1e-14) {
        flip <- TRUE
      } else if (abs(means[j]) <= 1e-14) {
        abs_col <- abs(gb[, j])
        best_r <- which(abs_col >= max(abs_col) - 1e-12)[1L]
        flip <- gb[best_r, j] < 0.0
      } else {
        flip <- FALSE
      }
    }
    if (flip) {
      gb[, j] <- -gb[, j]
      f_mat[j, ] <- -f_mat[j, ]
    }
  }

  list(gamma_beta = gb, gamma_alpha = ga, factors = f_mat)
}

ipca_update_factors <- function(managed, gamma_beta, gamma_alpha) {
  t_obs <- managed$t_obs
  k <- ncol(gamma_beta)
  x_t <- managed$x_t
  w_list <- managed$w_list
  factors <- matrix(0.0, nrow = k, ncol = t_obs)

  has_alpha <- !is.null(gamma_alpha)
  for (t_idx in seq_len(t_obs)) {
    w_t <- w_list[[t_idx]]
    w_gb <- w_t %*% gamma_beta
    h_mat <- crossprod(gamma_beta, w_gb)
    rhs_l <- if (has_alpha) x_t[t_idx, ] - as.numeric(w_t %*% gamma_alpha) else x_t[t_idx, ]
    b_vec <- as.numeric(crossprod(gamma_beta, rhs_l))
    factors[, t_idx] <- chol_solve_spd(h_mat, b_vec)
  }
  factors
}

ipca_objective <- function(managed, gamma_beta, gamma_alpha, factors) {
  theta <- t(gamma_beta %*% factors)
  if (!is.null(gamma_alpha)) {
    theta <- sweep(theta, 2L, gamma_alpha, "+")
  }
  t_obs <- managed$t_obs
  x_t <- managed$x_t
  w_list <- managed$w_list
  n_counts <- managed$n_counts
  acc <- 0.0
  for (t_idx in seq_len(t_obs)) {
    th <- theta[t_idx, ]
    wt <- w_list[[t_idx]]
    w_th <- as.numeric(wt %*% th)
    quad <- sum(th * w_th)
    lin <- sum(th * x_t[t_idx, ])
    acc <- acc + n_counts[t_idx] * (quad - 2.0 * lin)
  }
  max(0.0, managed$total_ss + acc)
}

fit_ipca_managed <- function(managed, k, include_alpha = FALSE, max_iter = 2000L, tol = 1e-10) {
  t_obs <- managed$t_obs
  n_chars <- managed$n_chars
  x_t <- managed$x_t
  w_flat <- managed$w_flat
  w_list <- managed$w_list
  n_counts <- managed$n_counts
  total_ss <- managed$total_ss
  k <- as.integer(k)
  p <- if (include_alpha) k + 1L else k

  # Initialization: top-K eigenvectors of (1/T) X' X.
  g_x <- crossprod(x_t) / as.numeric(t_obs)
  g_x <- 0.5 * (g_x + t(g_x))
  eg_x <- eigen(g_x, symmetric = TRUE)
  q_init <- sign_normalize_columns(eg_x$vectors)
  gamma_beta <- q_init[, seq_len(k), drop = FALSE]
  gamma_alpha <- if (include_alpha) numeric(n_chars) else NULL

  factors <- ipca_update_factors(managed, gamma_beta, gamma_alpha)
  normed <- ipca_canonical_normalize(gamma_beta, gamma_alpha, factors, prev_gb = NULL)
  gamma_beta <- normed$gamma_beta
  gamma_alpha <- normed$gamma_alpha
  factors <- normed$factors

  init_obj <- ipca_objective(managed, gamma_beta, gamma_alpha, factors)

  ones_row <- matrix(1.0, nrow = 1L, ncol = t_obs)
  converged <- FALSE
  iters <- 0L
  final_diff <- Inf
  p_l <- p * n_chars

  for (it in seq_len(as.integer(max_iter))) {
    prev_gb <- gamma_beta
    prev_ga <- gamma_alpha
    prev_f <- factors

    # Step B: Kronecker normal equations via BLAS GEMM.
    f_tilde <- if (include_alpha) rbind(factors, ones_row) else factors
    nf_tilde <- sweep(f_tilde, 2L, n_counts, "*")
    rhs <- as.numeric(t(nf_tilde %*% x_t))

    a_mat <- matrix(0.0, nrow = p_l, ncol = p_l)
    for (a_idx in seq_len(p)) {
      rows_a <- ((a_idx - 1L) * n_chars + 1L):(a_idx * n_chars)
      nf_a <- nf_tilde[a_idx, ]
      for (b_idx in a_idx:p) {
        cols_b <- ((b_idx - 1L) * n_chars + 1L):(b_idx * n_chars)
        wts <- nf_a * f_tilde[b_idx, ]
        blk <- matrix(as.numeric(wts %*% w_flat), nrow = n_chars, ncol = n_chars)
        a_mat[rows_a, cols_b] <- blk
        if (b_idx != a_idx) {
          a_mat[cols_b, rows_a] <- blk
        }
      }
    }

    gamma_vec <- chol_solve_spd(a_mat, rhs)
    gamma_cols <- matrix(gamma_vec, nrow = n_chars, ncol = p)
    gamma_beta <- gamma_cols[, seq_len(k), drop = FALSE]
    gamma_alpha <- if (include_alpha) as.numeric(gamma_cols[, p]) else NULL

    # Step A: Factor updates.
    factors <- ipca_update_factors(managed, gamma_beta, gamma_alpha)

    # Canonical normalization.
    normed <- ipca_canonical_normalize(gamma_beta, gamma_alpha, factors, prev_gb = prev_gb)
    gamma_beta <- normed$gamma_beta
    gamma_alpha <- normed$gamma_alpha
    factors <- normed$factors

    diff <- max(max(abs(gamma_beta - prev_gb)), max(abs(factors - prev_f)))
    if (include_alpha && !is.null(gamma_alpha) && !is.null(prev_ga)) {
      diff <- max(diff, max(abs(gamma_alpha - prev_ga)))
    }

    final_diff <- diff
    iters <- it
    if (diff < tol) {
      converged <- TRUE
      break
    }
  }

  normed <- ipca_canonical_normalize(gamma_beta, gamma_alpha, factors, prev_gb = NULL)
  gamma_beta <- normed$gamma_beta
  gamma_alpha <- normed$gamma_alpha
  factors <- normed$factors
  final_obj <- ipca_objective(managed, gamma_beta, gamma_alpha, factors)

  factor_means <- rowMeans(factors)
  factor_cov <- stats::cov(t(factors))
  if (!is.matrix(factor_cov)) {
    factor_cov <- matrix(as.numeric(factor_cov), nrow = 1L, ncol = 1L)
  }

  theta_tot <- t(gamma_beta %*% factors)
  theta_pred_vec <- as.numeric(gamma_beta %*% factor_means)
  if (!is.null(gamma_alpha)) {
    theta_tot <- sweep(theta_tot, 2L, gamma_alpha, "+")
    theta_pred_vec <- theta_pred_vec + gamma_alpha
  }

  wx_tot <- matrix(0.0, nrow = t_obs, ncol = n_chars)
  wx_pred <- matrix(0.0, nrow = t_obs, ncol = n_chars)
  tot_acc <- 0.0
  pred_acc <- 0.0
  for (t_idx in seq_len(t_obs)) {
    wt <- w_list[[t_idx]]
    th_t <- theta_tot[t_idx, ]
    xt_v <- x_t[t_idx, ]
    wxt <- as.numeric(wt %*% th_t)
    wxp <- as.numeric(wt %*% theta_pred_vec)
    wx_tot[t_idx, ] <- wxt
    wx_pred[t_idx, ] <- wxp
    tot_acc <- tot_acc + n_counts[t_idx] * (sum(th_t * wxt) - 2.0 * sum(th_t * xt_v))
    pred_acc <- pred_acc + n_counts[t_idx] * (sum(theta_pred_vec * wxp) - 2.0 * sum(theta_pred_vec * xt_v))
  }

  panel_rss <- total_ss + tot_acc
  panel_pred_rss <- total_ss + pred_acc
  total_r2 <- 1.0 - panel_rss / total_ss
  predictive_r2 <- 1.0 - panel_pred_rss / total_ss

  m_tss <- sum(x_t * x_t)
  managed_total_r2 <- 1.0 - sum((x_t - wx_tot)^2) / m_tss
  managed_predictive_r2 <- 1.0 - sum((x_t - wx_pred)^2) / m_tss

  json_str <- j_obj(list(
    converged = j_bool(converged),
    iterations = j_int(iters),
    final_diff = j_num(final_diff),
    total_r2 = j_num(total_r2),
    predictive_r2 = j_num(predictive_r2),
    managed_total_r2 = j_num(managed_total_r2),
    managed_predictive_r2 = j_num(managed_predictive_r2),
    factor_means = j_num_vec(factor_means),
    initial_objective = j_num(init_obj),
    final_objective = j_num(final_obj),
    gamma_beta = j_num_mat(gamma_beta),
    gamma_alpha = if (is.null(gamma_alpha)) "null" else j_num_vec(gamma_alpha),
    factor_cov = j_num_mat(factor_cov)
  ))

  list(json = json_str, factors = factors)
}

# ---------------------------------------------------------------------------
# 3. Giglio-Xiu (2021, JPE) 3-Pass Omitted-Factor-Robust Estimator
# ---------------------------------------------------------------------------
giglio_xiu_three_pass <- function(returns, candidates, candidate_names, k, include_zero_beta = FALSE) {
  n_assets <- nrow(returns)
  n_periods <- ncol(returns)
  n_cand <- nrow(candidates)
  k <- as.integer(k)

  r_bar <- rowMeans(returns)
  g_bar <- sweep(candidates, 1L, rowMeans(candidates), "-")
  g_tss <- rowSums(g_bar * g_bar)

  # Pass 1: PCA on time-demeaned test returns.
  pca_res <- asymptotic_pca(returns, k, demean = "ts", k_max_ic = NULL)
  v_hat <- pca_res$factors
  beta_hat <- pca_res$loadings

  # Pass 2: Cross-sectional regression.
  if (include_zero_beta) {
    x_cs <- cbind(1.0, beta_hat)
    coef <- as.numeric(qr.solve(x_cs, r_bar))
    gamma0 <- coef[1L]
    gamma <- coef[-1L]
    alpha_n <- r_bar - as.numeric(x_cs %*% coef)
    r2_cs <- 1.0 - sum(alpha_n^2) / sum((r_bar - mean(r_bar))^2)
  } else {
    gamma <- as.numeric(qr.solve(beta_hat, r_bar))
    gamma0 <- NULL
    alpha_n <- r_bar - as.numeric(beta_hat %*% gamma)
    r2_cs <- 1.0 - sum(alpha_n^2) / sum(r_bar^2)
  }

  # Pass 3: Project demeaned candidate factors onto latent factors.
  inv_t <- 1.0 / as.numeric(n_periods)
  eta <- tcrossprod(g_bar, v_hat) * inv_t
  g_denoised <- eta %*% v_hat
  z_hat <- g_bar - g_denoised
  risk_premia <- as.numeric(eta %*% gamma)

  gamma_sq <- sum(gamma * gamma)
  sigma_z <- tcrossprod(z_hat) * inv_t
  cov_iid <- (tcrossprod(eta) + gamma_sq * sigma_z) * inv_t
  cov_iid <- 0.5 * (cov_iid + t(cov_iid))

  # Influence function psi_t = eta v_t + z_t (gamma' v_t).
  s_t <- as.numeric(crossprod(gamma, v_hat))
  psi <- g_denoised + sweep(z_hat, 2L, s_t, "*")
  cov_hac <- newey_west_cov(psi, demean = FALSE) * inv_t

  df1 <- as.numeric(k)
  df2 <- as.numeric(n_periods - k - 1L)
  diag_items <- character(n_cand)
  for (d_idx in seq_len(n_cand)) {
    se_iid <- sqrt(max(cov_iid[d_idx, d_idx], 0.0))
    se_hac <- sqrt(max(cov_hac[d_idx, d_idx], 0.0))
    lam <- risk_premia[d_idx]
    if (se_iid > 1e-15) {
      t_iid <- lam / se_iid
      p_iid <- 2.0 * stats::pnorm(abs(t_iid), lower.tail = FALSE)
    } else {
      t_iid <- 0.0
      p_iid <- 1.0
    }
    if (se_hac > 1e-15) {
      t_hac <- lam / se_hac
      p_hac <- 2.0 * stats::pnorm(abs(t_hac), lower.tail = FALSE)
    } else {
      t_hac <- 0.0
      p_hac <- 1.0
    }

    rss_g <- sum(z_hat[d_idx, ]^2)
    r2_g <- if (g_tss[d_idx] > 0.0) max(0.0, min(1.0, 1.0 - rss_g / g_tss[d_idx])) else 0.0
    if (1.0 - r2_g <= 1e-15) {
      weak_f <- 1e15
      weak_p <- 0.0
    } else {
      weak_f <- (r2_g / df1) / ((1.0 - r2_g) / df2)
      weak_p <- stats::pf(weak_f, df1 = df1, df2 = df2, lower.tail = FALSE)
    }
    is_weak <- isTRUE(r2_g < 0.05 || weak_p > 0.05)

    diag_items[d_idx] <- j_obj(list(
      name = j_escape_str(candidate_names[d_idx]),
      risk_premium = j_num(lam),
      std_error_iid = j_num(se_iid),
      std_error_hac = j_num(se_hac),
      t_stat_iid = j_num(t_iid),
      t_stat_hac = j_num(t_hac),
      p_value_iid = j_num(p_iid),
      p_value_hac = j_num(p_hac),
      eta = j_num_vec(eta[d_idx, ]),
      r_squared = j_num(r2_g),
      weak_f_stat = j_num(weak_f),
      weak_f_pvalue = j_num(weak_p),
      is_weak_warning = j_bool(is_weak),
      measurement_error_var = j_num(sigma_z[d_idx, d_idx])
    ))
  }

  j_obj(list(
    n_factors = j_int(k),
    latent_risk_premia = j_num_vec(gamma),
    zero_beta_rate = if (is.null(gamma0)) "null" else j_num(gamma0),
    risk_premia = j_num_vec(risk_premia),
    cross_sectional_r2 = j_num(r2_cs),
    pca_total_r2 = j_num(pca_res$total_r2),
    diagnostics = j_arr(diag_items),
    cov_iid = j_num_mat(cov_iid),
    cov_hac = j_num_mat(cov_hac)
  ))
}

# ---------------------------------------------------------------------------
# 4. Harvey-Liu-Zhu (2016, RFS) Multiple Testing
# ---------------------------------------------------------------------------
evaluate_hlz <- function(names_vec, t_stats, alpha = 0.05) {
  m <- length(t_stats)
  c_m <- harmonic_number_neumaier(m)
  abs_t <- abs(t_stats)
  raw_p <- pmin(pmax(2.0 * stats::pnorm(abs_t, lower.tail = FALSE), 0.0), 1.0)

  # Deterministic ordering: ascending raw_p, descending |t|, ascending original index.
  ord <- order(raw_p, -abs_t, seq_len(m))
  p_sorted <- raw_p[ord]
  ranks <- as.numeric(seq_len(m))
  mf <- as.numeric(m)

  p_bonf_s <- pmin(1.0, mf * p_sorted)
  p_holm_s <- pmin(1.0, cummax((mf - ranks + 1.0) * p_sorted))
  p_bh_s <- pmin(1.0, rev(cummin(rev((mf / ranks) * p_sorted))))
  p_bhy_s <- pmin(1.0, rev(cummin(rev(((mf * c_m) / ranks) * p_sorted))))

  rank_of <- integer(m)
  p_bonf <- numeric(m)
  p_holm <- numeric(m)
  p_bh <- numeric(m)
  p_bhy <- numeric(m)
  rank_of[ord] <- seq_len(m)
  p_bonf[ord] <- p_bonf_s
  p_holm[ord] <- p_holm_s
  p_bh[ord] <- p_bh_s
  p_bhy[ord] <- p_bhy_s

  crit_t <- function(p_cut) {
    q <- 0.5 * p_cut
    if (q >= 0.5) 0.0 else stats::qnorm(q, lower.tail = FALSE)
  }

  bhy_rej <- p_bhy <= alpha
  bhy_first_t <- crit_t(alpha / (mf * c_m))
  emp_bhy_t <- if (any(bhy_rej)) min(abs_t[bhy_rej]) else bhy_first_t
  median_rank <- (m + 1L) %/% 2L

  test_items <- character(m)
  for (i in seq_len(m)) {
    test_items[i] <- j_obj(list(
      name = j_escape_str(names_vec[i]),
      original_index = j_int(i - 1L),
      rank = j_int(rank_of[i]),
      t_stat = j_num(t_stats[i]),
      raw_p_value = j_num(raw_p[i]),
      p_bonferroni = j_num(p_bonf[i]),
      p_holm = j_num(p_holm[i]),
      p_bh = j_num(p_bh[i]),
      p_bhy = j_num(p_bhy[i]),
      reject_bonferroni = j_bool(p_bonf[i] <= alpha),
      reject_holm = j_bool(p_holm[i] <= alpha),
      reject_bh = j_bool(p_bh[i] <= alpha),
      reject_bhy = j_bool(bhy_rej[i])
    ))
  }

  hurdles_json <- j_obj(list(
    single_test_t_hurdle = j_num(crit_t(alpha)),
    bonferroni_p_cutoff = j_num(alpha / mf),
    bonferroni_t_hurdle = j_num(crit_t(alpha / mf)),
    holm_min_t_hurdle = j_num(crit_t(alpha)),
    bh_first_t_hurdle = j_num(crit_t(alpha / mf)),
    bhy_first_t_hurdle = j_num(bhy_first_t),
    bhy_median_t_hurdle = j_num(crit_t((as.numeric(median_rank) * alpha) / (mf * c_m))),
    bhy_last_t_hurdle = j_num(crit_t(alpha / c_m)),
    empirical_bhy_t_hurdle = j_num(emp_bhy_t)
  ))

  j_obj(list(
    m_effective = j_int(m),
    alpha = j_num(alpha),
    c_m = j_num(c_m),
    n_rejected_raw = j_int(sum(raw_p <= alpha)),
    n_rejected_bonferroni = j_int(sum(p_bonf <= alpha)),
    n_rejected_holm = j_int(sum(p_holm <= alpha)),
    n_rejected_bh = j_int(sum(p_bh <= alpha)),
    n_rejected_bhy = j_int(sum(bhy_rej)),
    hurdles = hurdles_json,
    tests = j_arr(test_items)
  ))
}

asset_mean_t_stats <- function(returns, asset_ids) {
  t_obs <- ncol(returns)
  means <- rowMeans(returns)
  sds <- apply(returns, 1L, stats::sd)
  se <- sds / sqrt(as.numeric(t_obs))
  t_stats <- ifelse(se > 1e-15, means / se, 0.0)
  list(names = asset_ids, t_stats = t_stats)
}

# ---------------------------------------------------------------------------
# 5. Barillas-Shanken (2017) Squared Sharpe, GRS Spanning, HAC & BKRS (2020)
# ---------------------------------------------------------------------------
squared_sharpe_raw <- function(factors) {
  t_obs <- ncol(factors)
  means <- rowMeans(factors)
  centered <- sweep(factors, 1L, means, "-")
  cov_mle <- tcrossprod(centered) / as.numeric(t_obs)
  cov_mle <- 0.5 * (cov_mle + t(cov_mle))
  raw_w <- chol_solve_spd(cov_mle, means)
  sh2 <- max(0.0, sum(means * raw_w))
  list(sh2 = sh2, raw_w = raw_w, means = means, cov_mle = cov_mle)
}

sharpe_suite <- function(factors, annualization = 12.0) {
  k <- nrow(factors)
  t_obs <- ncol(factors)
  sq <- squared_sharpe_raw(factors)
  sh2 <- sq$sh2
  raw_w <- sq$raw_w
  means <- sq$means
  cov_mle <- sq$cov_mle

  sh2_unbiased <- if (t_obs > k + 2L) {
    ((as.numeric(t_obs - k - 2L)) / as.numeric(t_obs)) * sh2 - (as.numeric(k) / as.numeric(t_obs))
  } else {
    NULL
  }
  w_sum <- sum(raw_w)
  tangency <- if (abs(w_sum) > 1e-14) raw_w / w_sum else raw_w

  fields <- list(
    squared_sharpe = j_obj(list(
      k_factors = j_int(k),
      t_obs = j_int(t_obs),
      sh2_sample = j_num(sh2),
      sh2_unbiased = if (is.null(sh2_unbiased)) "null" else j_num(sh2_unbiased),
      sharpe_sample = j_num(sqrt(sh2)),
      sharpe_annualized = j_num(sqrt(annualization * sh2)),
      tangency_weights = j_num_vec(tangency),
      mean_returns = j_num_vec(means),
      cov_mle = j_num_mat(cov_mle)
    ))
  )

  if (k >= 2L && t_obs > k + 1L) {
    k1 <- max(1L, k %/% 2L)
    k2 <- k - k1
    f1 <- factors[seq_len(k1), , drop = FALSE]
    f2 <- factors[(k1 + 1L):k, , drop = FALSE]

    sq1 <- squared_sharpe_raw(f1)
    sq2 <- squared_sharpe_raw(f2)
    sh2_b <- sq1$sh2
    w1 <- sq1$raw_w
    m1 <- sq1$means
    sh2_a <- sq2$sh2
    wa <- sq2$raw_w
    ma <- sq2$means

    # Spanning OLS: F2' = [1, F1'] [alpha'; B'] + E'.
    x_mat <- cbind(1.0, t(f1))
    coef <- qr.solve(x_mat, t(f2))
    if (!is.matrix(coef)) {
      coef <- matrix(coef, ncol = k2)
    }
    alphas <- as.numeric(coef[1L, ])
    betas <- t(coef[-1L, , drop = FALSE])
    resid <- t(t(f2) - x_mat %*% coef)
    sigma_e <- tcrossprod(resid) / as.numeric(t_obs)
    sigma_e <- 0.5 * (sigma_e + t(sigma_e))

    inv_e_alpha <- chol_solve_spd(sigma_e, alphas)
    delta_sh2 <- max(0.0, sum(alphas * inv_e_alpha))
    sh2_comb <- sh2_b + delta_sh2

    se_mult <- (1.0 + sh2_b) / as.numeric(t_obs - k1 - 1L)
    alpha_se_ols <- sqrt(pmax(diag(sigma_e) * se_mult, 0.0))
    alpha_t_ols <- ifelse(alpha_se_ols > 1e-15, alphas / alpha_se_ols, 0.0)

    df1 <- k2
    df2 <- t_obs - k1 - k2
    grs_f <- (as.numeric(df2) / as.numeric(df1)) * (delta_sh2 / (1.0 + sh2_b))
    grs_p <- stats::pf(grs_f, df1 = as.numeric(df1), df2 = as.numeric(df2), lower.tail = FALSE)
    wald_stat <- as.numeric(t_obs) * (delta_sh2 / (1.0 + sh2_b))
    wald_p <- stats::pchisq(wald_stat, df = as.numeric(df1), lower.tail = FALSE)

    fields$spanning_test <- j_obj(list(
      k1 = j_int(k1),
      k2 = j_int(k2),
      sh2_benchmark = j_num(sh2_b),
      sh2_combined = j_num(sh2_comb),
      delta_sh2 = j_num(delta_sh2),
      grs_f_stat = j_num(grs_f),
      df1 = j_int(df1),
      df2 = j_int(df2),
      p_value = j_num(grs_p),
      wald_chi2_stat = j_num(wald_stat),
      wald_chi2_pvalue = j_num(wald_p),
      alphas = j_num_vec(alphas),
      alpha_se_ols = j_num_vec(alpha_se_ols),
      alpha_t_ols = j_num_vec(alpha_t_ols),
      betas = j_num_mat(betas)
    ))

    # HAC spanning test: psi_{alpha,t} = (1 - w1' (f1_t - m1)) * eps_t.
    u1 <- as.numeric(crossprod(w1, sweep(f1, 1L, m1, "-")))
    psi_a <- sweep(resid, 2L, 1.0 - u1, "*")
    alpha_cov_hac <- newey_west_cov(psi_a, demean = FALSE) / as.numeric(t_obs)
    alpha_se_hac <- sqrt(pmax(diag(alpha_cov_hac), 0.0))
    alpha_t_hac <- ifelse(alpha_se_hac > 1e-15, alphas / alpha_se_hac, 0.0)
    alpha_p_hac <- ifelse(alpha_se_hac > 1e-15, 2.0 * stats::pnorm(abs(alpha_t_hac), lower.tail = FALSE), 1.0)
    wald_hac <- max(0.0, sum(alphas * chol_solve_spd(alpha_cov_hac, alphas)))
    wald_hac_p <- stats::pchisq(wald_hac, df = as.numeric(df1), lower.tail = FALSE)

    fields$hac_spanning_test <- j_obj(list(
      alpha_se_hac = j_num_vec(alpha_se_hac),
      alpha_t_hac = j_num_vec(alpha_t_hac),
      alpha_p_hac = j_num_vec(alpha_p_hac),
      wald_hac_stat = j_num(wald_hac),
      wald_hac_pvalue = j_num(wald_hac_p)
    ))

    # BKRS (2020) non-nested comparison: ModelA = F1, ModelB = F2.
    ua <- u1
    ub <- as.numeric(crossprod(wa, sweep(f2, 1L, ma, "-")))
    diff_sh2 <- sh2_b - sh2_a
    d_series <- (2.0 * ua - ua * ua + sh2_b) - (2.0 * ub - ub * ub + sh2_a)
    v_iid <- mean(d_series * d_series)
    v_hac <- max(0.0, newey_west_cov(matrix(d_series, nrow = 1L), demean = FALSE)[1L, 1L])
    se_iid <- sqrt(v_iid / as.numeric(t_obs))
    se_hac <- sqrt(v_hac / as.numeric(t_obs))
    if (se_iid > 1e-15) {
      z_iid <- diff_sh2 / se_iid
      p_iid <- 2.0 * stats::pnorm(abs(z_iid), lower.tail = FALSE)
    } else {
      z_iid <- 0.0
      p_iid <- 1.0
    }
    if (se_hac > 1e-15) {
      z_hac <- diff_sh2 / se_hac
      p_hac <- 2.0 * stats::pnorm(abs(z_hac), lower.tail = FALSE)
    } else {
      z_hac <- 0.0
      p_hac <- 1.0
    }

    fields$non_nested_comparison <- j_obj(list(
      sh2_a = j_num(sh2_b),
      sh2_b = j_num(sh2_a),
      diff_sh2 = j_num(diff_sh2),
      se_diff_iid = j_num(se_iid),
      se_diff_hac = j_num(se_hac),
      z_stat_iid = j_num(z_iid),
      z_stat_hac = j_num(z_hac),
      p_value_iid = j_num(p_iid),
      p_value_hac = j_num(p_hac),
      is_degenerate_nested = j_bool(v_iid <= 1e-14)
    ))
  }

  j_obj(fields)
}

# ---------------------------------------------------------------------------
# Full pipeline runner
# ---------------------------------------------------------------------------
run_long_pipeline <- function(panel, cand_obj, k = 5L, alpha = 0.05) {
  k_max_ic <- min(8L, min(panel$n_assets, panel$n_periods) - 1L)
  st <- list()

  t0 <- proc.time()[["elapsed"]]
  pca_res <- asymptotic_pca(panel$returns, k, demean = "none", k_max_ic = k_max_ic)
  st$pca_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  managed <- build_managed_portfolios(
    panel$returns, panel$z_flat, panel$n_assets, panel$n_periods, panel$n_chars
  )
  st$managed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  ipca_r <- fit_ipca_managed(managed, k, include_alpha = FALSE)
  st$ipca_restricted_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  ipca_u <- fit_ipca_managed(managed, k, include_alpha = TRUE)
  st$ipca_unrestricted_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  premia_json <- pca_factor_premia_inference(pca_res$factors)
  st$premia_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  sharpe_json <- sharpe_suite(ipca_r$factors)
  st$sharpe_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  ht <- asset_mean_t_stats(panel$returns, panel$asset_ids)
  hlz_json <- evaluate_hlz(ht$names, ht$t_stats, alpha = alpha)
  st$hlz_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  gx_json <- giglio_xiu_three_pass(
    panel$returns, cand_obj$mat, cand_obj$row_ids, k, include_zero_beta = FALSE
  )
  st$three_pass_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  results_json <- j_obj(list(
    n_characteristics = j_int(panel$n_chars),
    pca = pca_res$json,
    ipca_restricted = ipca_r$json,
    ipca_unrestricted = ipca_u$json,
    premia_inference = premia_json,
    sharpe = sharpe_json,
    hlz_asset_means = hlz_json,
    three_pass = gx_json
  ))

  list(json = results_json, stages_ms = st)
}

run_zoo_benchmark <- function(name, path) {
  t0 <- proc.time()[["elapsed"]]
  z <- load_hlz_csv(path)
  hlz_json <- evaluate_hlz(z$names, z$t_stats, alpha = 0.05)
  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  j_obj(list(
    dataset = j_escape_str(name),
    m = j_int(length(z$names)),
    elapsed_ms = j_num(elapsed_ms),
    hlz = hlz_json
  ))
}

run_real_acm_benchmark <- function(path, k = 3L, k_max_ic = 3L) {
  t0 <- proc.time()[["elapsed"]]
  w <- load_wide_matrix(path)
  load_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
  returns <- w$mat
  asset_ids <- w$row_ids

  t1 <- proc.time()[["elapsed"]]
  pca_res <- asymptotic_pca(returns, k, demean = "none", k_max_ic = k_max_ic)
  premia_json <- pca_factor_premia_inference(pca_res$factors)
  sharpe_json <- sharpe_suite(pca_res$factors)
  ht <- asset_mean_t_stats(returns, asset_ids)
  hlz_json <- evaluate_hlz(ht$names, ht$t_stats, alpha = 0.05)
  compute_ms <- (proc.time()[["elapsed"]] - t1) * 1000.0

  omega_full <- tcrossprod(returns) / as.numeric(length(returns))
  omega_full <- 0.5 * (omega_full + t(omega_full))
  full_evals <- as.numeric(eigen(omega_full, symmetric = TRUE, only.values = TRUE)$values)

  j_obj(list(
    dataset = j_escape_str("real_acm_term_premia"),
    n_assets = j_int(nrow(returns)),
    n_periods = j_int(ncol(returns)),
    k = j_int(k),
    k_max_ic = j_int(k_max_ic),
    full_eigenvalues = j_num_vec(full_evals),
    load_ms = j_num(load_ms),
    compute_ms = j_num(compute_ms),
    results = j_obj(list(
      pca = pca_res$json,
      premia_inference = premia_json,
      sharpe = sharpe_json,
      hlz_asset_means = hlz_json
    ))
  ))
}

# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
main <- function() {
  script_t0 <- proc.time()[["elapsed"]]

  parity_path <- file.path(DATA_DIR, "parity.csv")
  parity_fac_path <- file.path(DATA_DIR, "parity_factors.csv")
  scale_path <- file.path(DATA_DIR, "scale.csv")
  scale_fac_path <- file.path(DATA_DIR, "scale_factors.csv")

  if (!file.exists(parity_path) || !file.exists(scale_path)) {
    stop(sprintf("Missing benchmark datasets in %s; run generate_data.py first.", DATA_DIR))
  }
  if (!file.exists(parity_fac_path) || !file.exists(scale_fac_path)) {
    stop(sprintf("Missing factor candidate CSVs in %s; run generate_data.py first.", DATA_DIR))
  }

  # 1. Parity dataset (1 cold run + 3 warm runs, matching Rust & Python).
  t_load_p <- proc.time()[["elapsed"]]
  parity_panel <- load_long_panel(parity_path)
  parity_cand <- load_wide_matrix(parity_fac_path)
  parity_load_ms <- (proc.time()[["elapsed"]] - t_load_p) * 1000.0

  t_p_cold <- proc.time()[["elapsed"]]
  parity_out <- run_long_pipeline(parity_panel, parity_cand, k = 5L, alpha = 0.05)
  parity_cold_compute_ms <- (proc.time()[["elapsed"]] - t_p_cold) * 1000.0

  parity_runs_ms <- numeric(0L)
  parity_stage_lists <- list()
  for (run_idx in seq_len(3L)) {
    t_p <- proc.time()[["elapsed"]]
    parity_out <- run_long_pipeline(parity_panel, parity_cand, k = 5L, alpha = 0.05)
    run_ms <- (proc.time()[["elapsed"]] - t_p) * 1000.0
    parity_runs_ms <- c(parity_runs_ms, run_ms)
    for (sk in names(parity_out$stages_ms)) {
      parity_stage_lists[[sk]] <- c(parity_stage_lists[[sk]], parity_out$stages_ms[[sk]])
    }
  }
  parity_ms <- stats::median(parity_runs_ms)
  parity_stage_json <- j_obj(lapply(parity_stage_lists, function(v) j_num(stats::median(v))))

  # 2. Scale dataset (1 cold run + up to 3 warm iterations, capped safely <60s total).
  t_load_s <- proc.time()[["elapsed"]]
  scale_panel <- load_long_panel(scale_path)
  scale_cand <- load_wide_matrix(scale_fac_path)
  scale_load_ms <- (proc.time()[["elapsed"]] - t_load_s) * 1000.0

  t_s_cold <- proc.time()[["elapsed"]]
  scale_out <- run_long_pipeline(scale_panel, scale_cand, k = 5L, alpha = 0.05)
  scale_cold_compute_ms <- (proc.time()[["elapsed"]] - t_s_cold) * 1000.0

  scale_runs_ms <- numeric(0L)
  scale_stage_lists <- list()
  for (run_idx in seq_len(3L)) {
    total_elapsed_s <- proc.time()[["elapsed"]] - script_t0
    if (run_idx > 1L && (scale_runs_ms[length(scale_runs_ms)] > 15000.0 || total_elapsed_s > 45.0)) {
      break
    }
    t_s <- proc.time()[["elapsed"]]
    scale_out <- run_long_pipeline(scale_panel, scale_cand, k = 5L, alpha = 0.05)
    run_ms <- (proc.time()[["elapsed"]] - t_s) * 1000.0
    scale_runs_ms <- c(scale_runs_ms, run_ms)
    for (sk in names(scale_out$stages_ms)) {
      scale_stage_lists[[sk]] <- c(scale_stage_lists[[sk]], scale_out$stages_ms[[sk]])
    }
    if (run_ms > 15000.0 || (proc.time()[["elapsed"]] - script_t0) > 45.0) {
      break
    }
  }
  scale_ms_median <- stats::median(scale_runs_ms)
  scale_stage_medians_json <- j_obj(lapply(scale_stage_lists, function(v) j_num(stats::median(v))))

  # 3. Optional auxiliary benchmarks (zoo + real ACM).
  pz_path <- file.path(DATA_DIR, "parity_zoo.csv")
  sz_path <- file.path(DATA_DIR, "scale_zoo.csv")
  acm_path <- file.path(DATA_DIR, "real_acm_term_premia.csv")

  top_fields <- list(
    engine = j_escape_str("R"),
    r_version = j_escape_str(R.version.string),
    parity_metrics = parity_out$json,
    scale_metrics = scale_out$json,
    parity_ms = j_num(parity_ms),
    parity_cold_compute_ms = j_num(parity_cold_compute_ms),
    parity_runs_ms = j_num_vec(parity_runs_ms),
    parity_load_ms = j_num(parity_load_ms),
    parity_stage_ms = parity_stage_json,
    scale_ms_median = j_num(scale_ms_median),
    scale_cold_compute_ms = j_num(scale_cold_compute_ms),
    scale_runs_ms = j_num_vec(scale_runs_ms),
    scale_load_ms = j_num(scale_load_ms),
    scale_stage_medians_ms = scale_stage_medians_json,
    scale_n = j_int(scale_panel$n_rows),
    scale_n_assets = j_int(scale_panel$n_assets),
    scale_n_periods = j_int(scale_panel$n_periods),
    scale_n_chars = j_int(scale_panel$n_chars)
  )

  if (file.exists(pz_path)) {
    top_fields$parity_zoo <- run_zoo_benchmark("parity_zoo", pz_path)
  }
  if (file.exists(sz_path)) {
    top_fields$scale_zoo <- run_zoo_benchmark("scale_zoo", sz_path)
  }
  if (file.exists(acm_path)) {
    top_fields$real_acm <- run_real_acm_benchmark(acm_path, k = 3L, k_max_ic = 3L)
  }

  dir.create(dirname(OUT_PATH), recursive = TRUE, showWarnings = FALSE)
  payload <- paste0(j_obj(top_fields), "\n")
  tmp_out <- paste0(OUT_PATH, ".tmp.", Sys.getpid())
  writeLines(payload, con = tmp_out, sep = "", useBytes = TRUE)
  if (!suppressWarnings(file.rename(tmp_out, OUT_PATH))) {
    file.copy(tmp_out, OUT_PATH, overwrite = TRUE)
    unlink(tmp_out)
  }

  summary_json <- j_obj(list(
    status = j_escape_str("ok"),
    output = j_escape_str(OUT_PATH),
    r_version = j_escape_str(R.version.string),
    parity_load_ms = j_num(parity_load_ms),
    parity_ms = j_num(parity_ms),
    scale_load_ms = j_num(scale_load_ms),
    scale_ms_median = j_num(scale_ms_median),
    scale_runs_ms = j_num_vec(scale_runs_ms),
    scale_n = j_int(scale_panel$n_rows)
  ))
  cat(summary_json, "\n", sep = "")
}

main()
