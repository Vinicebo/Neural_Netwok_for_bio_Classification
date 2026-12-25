lib <- "C:/Users/vinic/R/library"; .libPaths(lib)
options(timeout = 300, install.packages.check.source = "no")
b <- "https://bioconductor.org/packages/3.24"
options(repos = c(CRAN = "https://cloud.r-project.org", BioCsoft = paste0(b, "/bioc"), BioCann = paste0(b, "/data/annotation")))
deps <- c("quantreg","cqrReg","glmnet","dplyr","doParallel","gplots","vegan","ade4","compositions","randomForest","ROCR","ape","GUniFrac","fastDummies","Matrix")
install.packages(c("MMUPHin", deps), lib = lib, type = "win.binary", quiet = TRUE)
src <- commandArgs(TRUE)[1]
install.packages(src, lib = lib, repos = NULL, type = "source", INSTALL_opts = c("--no-docs", "--no-test-load"))
for (p in c("MMUPHin", "ConQuR", deps)) cat(p, tryCatch({loadNamespace(p); as.character(packageVersion(p))}, error = function(e) paste("FAILED:", conditionMessage(e))), "\n")
cat("n packages", nrow(installed.packages(lib)), "\n")
