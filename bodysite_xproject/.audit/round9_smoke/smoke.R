suppressWarnings(suppressPackageStartupMessages({.libPaths("C:/Users/vinic/R/library"); library(ConQuR); library(doParallel); library(MMUPHin)}))
data(Sample_Data)
tax <- as.matrix(Sample_Data[, 1:100]); b <- factor(Sample_Data$batchid); n <- nrow(tax)
tax <- tax[, colSums(tax > 0) > 5][, 1:12]; ld <- data.frame(logdepth = log10(rowSums(as.matrix(Sample_Data[, 1:100])) + 1))
cat("samples", n, "taxa", ncol(tax), "batches", table(b), "\n")
try1 <- function(tag, cov) { t0 <- Sys.time(); r <- tryCatch({set.seed(0); ConQuR(tax, b, cov, batch_ref = "0", num_core = 1)}, error = function(e) e)
  if (inherits(r, "error")) cat(tag, "ERROR:", conditionMessage(r), "\n") else cat(tag, "ok dim", dim(r), "NA", sum(is.na(r)), "ref rows unchanged", all(r[b == "0", ] == tax[b == "0", ]), "changed share", mean(r != tax), "zero->pos", sum(tax == 0 & r > 0), "pos->zero", sum(tax > 0 & r == 0), format(Sys.time() - t0), "\n"); invisible(r)}
try1("ConQuR none    ", data.frame(row.names = seq_len(n)))
try1("ConQuR constant", data.frame(k = rep(1, n)))
a <- try1("ConQuR logdepth", ld); bb <- try1("ConQuR logdepth again", ld); cat("same with same seed", identical(a, bb), "\n")
m <- data.frame(b = b, row.names = paste0("s", seq_len(n))); ft <- t(tax); colnames(ft) <- rownames(m)
r <- adjust_batch(feature_abd = ft, batch = "b", data = m, control = list(verbose = FALSE, diagnostic_plot = NULL))$feature_abd_adj
cat("MMUPHin none ok dim", dim(r), "zeros kept", all((ft == 0) <= (r == 0)), "integer", all(r == round(r)), "changed share", mean(r != ft), "NA", sum(is.na(r)), "\n")
