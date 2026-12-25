.libPaths("C:/Users/vinic/R/library"); suppressPackageStartupMessages(library(MMUPHin))
d <- read.csv("comp6.csv", check.names = FALSE); M <- t(as.matrix(d[, 4:9])); set.seed(0)
# timing only: 6 real genera repeated with permuted samples to reach a realistic feature count
k <- as.integer(commandArgs(TRUE)[1]); bn <- commandArgs(TRUE)[2]
F <- do.call(rbind, lapply(seq_len(k), function(r) M[, sample(ncol(M))])); rownames(F) <- paste0("g", seq_len(nrow(F))); colnames(F) <- paste0("s", seq_len(ncol(F)))
F <- F[, colSums(F) > 0]; md <- data.frame(b = factor(d[[bn]][seq_len(ncol(F))]), row.names = colnames(F))
t <- system.time(r <- tryCatch(adjust_batch(F, batch = "b", data = md, control = list(verbose = FALSE, diagnostic_plot = NULL)), error = function(e) e))["elapsed"]
cat(bn, "features", nrow(F), "samples", ncol(F), "batches", nlevels(md$b), "sec", round(t, 1), if (inherits(r, "error")) conditionMessage(r) else "ok", "\n")
