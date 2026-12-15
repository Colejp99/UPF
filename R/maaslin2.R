# MaAsLin2 (1.18.0) cross-check for continuous UPF intake (and per-SD nutrients).
# Usage: Rscript maaslin2.R counts.csv meta.csv out_dir prevalence
# Two normalizations: TSS + LOG and CLR + NONE; linear models adjusted for age and sex.
suppressPackageStartupMessages(library(Maaslin2))
args <- commandArgs(trailingOnly = TRUE)
counts <- read.csv(args[1], row.names = 1, check.names = FALSE)   # features x samples
meta <- read.csv(args[2], row.names = 1, check.names = FALSE)
outdir <- args[3]; prv <- as.numeric(args[4])
ids <- intersect(colnames(counts), rownames(meta))
dat <- t(counts[, ids]); meta <- meta[ids, , drop = FALSE]
exposures <- c(intersect("upf10", names(meta)), grep("_z$", names(meta), value = TRUE))
for (ex in exposures) for (nm in list(c("TSS", "LOG"), c("CLR", "NONE"))) {
  keep <- complete.cases(meta[, c(ex, "age", "female")])
  od <- file.path(outdir, paste0(ex, "_", nm[1]))
  fit <- Maaslin2(input_data = dat[keep, , drop = FALSE], input_metadata = meta[keep, , drop = FALSE],
                  output = od, fixed_effects = c(ex, "age", "female"),
                  normalization = nm[1], transform = nm[2], analysis_method = "LM",
                  min_prevalence = prv, min_abundance = 0, correction = "BH", standardize = FALSE,
                  plot_heatmap = FALSE, plot_scatter = FALSE, cores = 1)
  res <- fit$results
  res$norm <- nm[1]
  res <- res[res$metadata == ex, ]
  res$qval_exposure <- p.adjust(res$pval, "BH")   # BH within the exposure term only
  write.csv(res, paste0(od, "_results.csv"), row.names = FALSE)
}
