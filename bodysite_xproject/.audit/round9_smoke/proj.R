suppressWarnings(suppressPackageStartupMessages({.libPaths("C:/Users/vinic/R/library"); library(ConQuR); library(doParallel)})); source("fast.R"); options(warn=-1)
d <- read.csv("comp6.csv", check.names = FALSE); j <- as.integer(commandArgs(TRUE)[1]); y <- d[[3+j]]; X <- data.frame(logdepth = d$logdepth, b = factor(d$project)); i <- y > 0
if (commandArgs(TRUE)[2] == "glm") t <- system.time(glm(sy ~ ., family = "binomial", data = cbind(X, sy = 1*i)))["elapsed"] else { ys <- quantreg::dither(y[i], type="right", value=1); ds <- droplevels(X[i,]); t <- system.time(r <- tryCatch(quantreg::rq(ys ~ ., data = ds, tau = 0.5), error=function(e) cat("ERR", conditionMessage(e), "")))["elapsed"] }
cat("PROJECT", names(d)[3+j], commandArgs(TRUE)[2], round(t,1), "s, batches", nlevels(X$b), "\n")
