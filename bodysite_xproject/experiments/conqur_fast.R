# SPDX-License-Identifier: GPL-3.0-only
#
# Adapted from ConQuR 2.0 by Wodan Ling and Michael C. Wu, licensed under GPL-3.0.
#   Source: https://github.com/wdl2459/ConQuR, commit c7a88794efd4ecfe4d96988dceeec3b410222e48,
#   files R/ConQuR_help_functions.R (proposed.method.fast, ConQuR_each) and R/ConQuR_main_tune.R (ConQuR).
#   Paper: Ling et al. 2022, Nature Communications (PMC9477887).
# Modified on 2026-12-24 for this project: the per-sample loops are replaced by matrix operations, and only
# the package's default options are covered (standard logistic and quantile regression, interplt = FALSE).
# This file is distributed under the same licence, GPL-3.0, without any warranty.
# Licence text: https://www.gnu.org/licenses/gpl-3.0.html
#
# Vectorised equivalent of ConQuR:::proposed.method.fast (interplt = FALSE) + the matching loop of ConQuR_each.
cqf_fast <- function(p, B, Xq, taus) {            # p: P(y>0); B: coef (p+1) x taus; Xq: design without intercept
  nt <- length(taus); n <- length(p)
  fitted <- cbind(1, Xq) %*% as.matrix(B)
  Tm <- matrix(taus, n, nt, byrow = TRUE); pos <- Tm > (1 - p)
  s <- (Tm - 1 + p) / p; w <- which(pos); sv <- s[w]
  k <- findInterval(sv, taus); lo <- pmax(k, 1L); hi <- pmin(k + 1L, nt)
  loc <- ifelse(abs(taus[lo] - sv) <= abs(taus[hi] - sv), lo, hi)
  q <- matrix(0, n, nt); rows <- ((w - 1L) %% n) + 1L
  v <- fitted[cbind(rows, loc)]; v[sv <= 0] <- 0
  q[w] <- ceiling(v - 1); q
}
match_fast <- function(y, q, qc) {
  eq <- q == y; ne <- rowSums(eq); out <- round(rowSums(qc * eq) / ne)
  m <- which(ne == 0)
  if (length(m)) { lt <- q[m, , drop = FALSE] < y[m]; last <- max.col(lt * 1, ties.method = "last"); last[rowSums(lt) == 0] <- 1L; out[m] <- qc[cbind(m, last)] }
  out
}
conqur_each_fast <- function(y, X, Xs, Xc, Xsc, taus = seq(0.005, 0.995, by = 0.005), chunk = 2000L, times = NULL) {
  sy <- 1 * (y > 0); if (sum(sy) <= 1) return(y)
  lf <- glm(sy ~ ., family = "binomial", data = X)
  idx <- which(y > 0); ys <- y[idx]; ds <- X[idx, ]
  del <- which(vapply(ds, function(v) is.factor(v) && sum(table(v) > 0) == 1, TRUE)); if (length(del)) ds <- ds[, -del, drop = FALSE]
  if (ncol(model.matrix(~., ds)) >= length(idx)) return(y)
  fit <- tryCatch({ ys <- quantreg::dither(ys, type = "right", value = 1); quantreg::rq(ys ~ ., data = ds, tau = taus) }, error = function(e) NULL)
  if (is.null(fit)) return(y)
  cf <- as.matrix(fit$coefficients); B <- cf[match(c("(Intercept)", colnames(Xs)), rownames(cf)), , drop = FALSE]; B[is.na(B)] <- 0
  p <- predict(lf, newdata = X, type = "response"); pc <- predict(lf, newdata = Xc, type = "response")
  out <- numeric(length(y))
  for (a in seq(1, length(y), by = chunk)) { i <- a:min(a + chunk - 1, length(y))
    out[i] <- match_fast(y[i], cqf_fast(p[i], B, Xs[i, , drop = FALSE], taus), cqf_fast(pc[i], B, Xsc[i, , drop = FALSE], taus)) }
  out[out < 0] <- 0; out
}
design <- function(cov, batch, ref) { batchid <- relevel(batch, ref = ref); X <- data.frame(cov, batchid); Xs <- model.matrix(~., X)[, -1]
  Xc <- X; Xc$batchid <- factor(rep(ref, nrow(X))); Xsc <- Xs; Xsc[, grep("batchid", colnames(Xs))] <- 0; list(X = X, Xs = Xs, Xc = Xc, Xsc = Xsc) }
