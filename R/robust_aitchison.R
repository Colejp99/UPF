# Robust Aitchison distance on unrarefied counts (Martino et al. 2019): Euclidean distance between
# robust centred log-ratio (rclr) profiles, in which the log-ratio of each sample is centred on the
# mean log of its non-zero features and zero counts are left at zero.
# vegan >= 2.6-6 instead completes the zero cells by OptSpace matrix completion when
# vegdist(method = "robust.aitchison") is called with default arguments; set impute = "true" to use that.
# Usage: Rscript robust_aitchison.R counts.csv (samples x features) dist.csv [impute: true|false]
suppressPackageStartupMessages(library(vegan))
args <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
impute <- length(args) >= 3 && tolower(args[3]) == "true"
x <- x[, colSums(x) > 0, drop = FALSE]
if (impute) {
  d <- as.matrix(vegdist(x, method = "robust.aitchison"))
} else {
  lx <- log(x)
  lx[!is.finite(lx)] <- NA
  r <- lx - rowMeans(lx, na.rm = TRUE)
  r[is.na(r)] <- 0
  d <- as.matrix(dist(r))
}
write.csv(d, args[2])
