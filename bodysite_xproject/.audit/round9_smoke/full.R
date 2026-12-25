suppressWarnings(suppressPackageStartupMessages({.libPaths("C:/Users/vinic/R/library"); library(ConQuR); library(doParallel)})); source("fast.R"); options(warn=-1)
j <- as.integer(commandArgs(TRUE)[1]); d <- read.csv("comp6.csv", check.names = FALSE); y <- d[[3+j]]; D <- design(data.frame(logdepth = d$logdepth), factor(d$inst), "MiSeq")
set.seed(0); t <- system.time(o <- conqur_each_fast(y, D$X, D$Xs, D$Xc, D$Xsc))["elapsed"]
nm <- d$inst != "MiSeq"; cat(sprintf("FULL %s total %.0fs mem %.0f MB | changed MiSeq %.3f other %.3f | presence other before %.3f after %.3f, MiSeq %.3f\n", names(d)[3+j], t, sum(gc()[,6]), mean((o!=y)[!nm]), mean((o!=y)[nm]), mean(y[nm]>0), mean(o[nm]>0), mean(y[!nm]>0)))
