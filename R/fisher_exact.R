# Fisher-Freeman-Halton exact test for an r x c contingency table.
# Usage: Rscript fisher_exact.R table.csv out.txt
args <- commandArgs(trailingOnly = TRUE)
tab <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
p <- fisher.test(tab, workspace = 2e8)$p.value
writeLines(format(p, digits = 15), args[2])
