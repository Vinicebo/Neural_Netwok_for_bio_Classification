suppressWarnings(suppressPackageStartupMessages({.libPaths("C:/Users/vinic/R/library"); library(ConQuR); library(doParallel)})); source("fast.R")
j <- as.integer(commandArgs(TRUE)[1]); d <- read.csv("comp6.csv", check.names = FALSE); y <- d[[3 + j]]; nm <- names(d)[3 + j]
el <- function(e) unname(system.time(e)["elapsed"]); cov <- data.frame(logdepth = d$logdepth); b <- factor(d$inst); D <- design(cov, b, "MiSeq")
tg <- el(suppressWarnings(glm(sy ~ ., family = "binomial", data = cbind(D$X, sy = 1 * (y > 0)))))
i <- y > 0; ys <- quantreg::dither(y[i], type = "right", value = 1); ds <- D$X[i, ]
t3 <- el(suppressWarnings(tryCatch(quantreg::rq(ys ~ ., data = ds, tau = c(.1, .5, .9)), error = function(e) cat("rq err", conditionMessage(e), "\n"))))
set.seed(1); s <- sort(c(sample(which(b == "MiSeq"), 200), sample(which(b != "MiSeq"), 400)))
cs <- cov[s, , drop = FALSE]; bs <- factor(b[s]); Ds <- design(cs, bs, "MiSeq"); tt <- matrix(y[s], ncol = 1)
set.seed(0); to <- el(o <- suppressWarnings(ConQuR(tt, bs, cs, batch_ref = "MiSeq", num_core = 1))); set.seed(0); tf <- el(f <- suppressWarnings(conqur_each_fast(y[s], Ds$X, Ds$Xs, Ds$Xc, Ds$Xsc)))
cat(sprintf("%s npos=%d glm=%.1fs rq=%.2fs/tau (x199=%.0fs) | n=600: package %.1fs fast %.1fs identical=%s changed=%.3f\n", nm, sum(i), tg, t3 / 3, t3 / 3 * 199, to, tf, all(o[, 1] == f), mean(f != y[s])))
