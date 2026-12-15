# Mantel test (Spearman) and Procrustes (PROTEST, 5 PCoA axes) between two distance matrices.
# Usage: Rscript mantel_protest.R d1.csv d2.csv permutations seed out.csv
suppressPackageStartupMessages(library(vegan))
args <- commandArgs(trailingOnly = TRUE)
D1 <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
D2 <- as.matrix(read.csv(args[2], row.names = 1, check.names = FALSE))
perm <- as.integer(args[3]); seed <- as.integer(args[4])
ids <- intersect(rownames(D1), rownames(D2))
d1 <- as.dist(D1[ids, ids]); d2 <- as.dist(D2[ids, ids])
set.seed(seed); mt <- mantel(d1, d2, method = "spearman", permutations = perm)
p1 <- cmdscale(d1, k = 5); p2 <- cmdscale(d2, k = 5)
set.seed(seed); pr <- protest(p1, p2, permutations = perm)
write.csv(data.frame(n = length(ids), mantel_r = mt$statistic, mantel_p = mt$signif,
                     protest_r = pr$t0, protest_p = pr$signif), args[5], row.names = FALSE)
