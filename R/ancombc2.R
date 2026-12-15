# ANCOM-BC2 (ANCOMBC 2.4.0) differential abundance for one site.
# Usage: Rscript ancombc2.R counts.csv meta.csv out_prefix prevalence seed [mode]
#   mode = all (default) or z_only (only the per-SD exposure models, e.g. the WHO oral-health score)
#   counts.csv : features (genera or fungal ASVs) x samples, raw counts
#   meta.csv   : samples x [upf10, age, female, BMI, Q (Q1-Q4), HL (Low/High), and any per-SD nutrients]
# Models (all adjusted for age and sex):
#   continuous     : upf10 + age + female                       (primary)
#   continuous_bmi : upf10 + age + female + BMI
#   quartile       : Q + age + female (global test, Dunnett contrasts vs Q1 and all pairwise contrasts;
#                    Dunnett and pairwise are separate mdFDR testing families)
#   highlow        : HL + age + female
#   nutrient_<x>   : <x>_z + age + female for each column ending in _z
suppressPackageStartupMessages({
  library(ANCOMBC); library(TreeSummarizedExperiment); library(S4Vectors)
})
args <- commandArgs(trailingOnly = TRUE)
counts <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
meta <- read.csv(args[2], row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
prefix <- args[3]; prv <- as.numeric(args[4]); seed <- as.integer(args[5])
mode <- if (length(args) >= 6) args[6] else "all"
ids <- intersect(colnames(counts), rownames(meta))
counts <- counts[, ids, drop = FALSE]; meta <- meta[ids, , drop = FALSE]
if ("Q" %in% names(meta)) meta$Q <- factor(meta$Q, levels = c("Q1", "Q2", "Q3", "Q4"))
if ("HL" %in% names(meta)) meta$HL <- factor(meta$HL, levels = c("Low", "High"))
mk <- function(vars) {
  keep <- complete.cases(meta[, vars, drop = FALSE])
  TreeSummarizedExperiment(assays = list(counts = counts[, keep, drop = FALSE]),
                           colData = DataFrame(meta[keep, vars, drop = FALSE]))
}
run <- function(name, formula, vars, group = NULL, global = FALSE, dunnet = FALSE, pairwise = FALSE) {
  set.seed(seed)
  fit <- ancombc2(data = mk(vars), assay_name = "counts", tax_level = NULL,
                  fix_formula = formula, rand_formula = NULL, p_adj_method = "BH",
                  pseudo_sens = TRUE, prv_cut = prv, lib_cut = 0, s0_perc = 0.05,
                  group = group, struc_zero = FALSE, neg_lb = FALSE, alpha = 0.05,
                  n_cl = 1, verbose = FALSE, global = global, pairwise = pairwise,
                  dunnet = dunnet, trend = FALSE,
                  iter_control = list(tol = 1e-2, max_iter = 20, verbose = FALSE),
                  em_control = list(tol = 1e-5, max_iter = 100),
                  mdfdr_control = list(fwer_ctrl_method = "holm", B = 100))
  write.csv(fit$res, paste0(prefix, "_", name, ".csv"), row.names = FALSE)
  if (!is.null(fit$res_global)) write.csv(fit$res_global, paste0(prefix, "_", name, "_global.csv"), row.names = FALSE)
  if (!is.null(fit$res_dunn)) write.csv(fit$res_dunn, paste0(prefix, "_", name, "_dunnett.csv"), row.names = FALSE)
  if (!is.null(fit$res_pair)) write.csv(fit$res_pair, paste0(prefix, "_", name, "_pairwise.csv"), row.names = FALSE)
}
if (mode == "all") {
  run("continuous", "upf10 + age + female", c("upf10", "age", "female"))
  run("continuous_bmi", "upf10 + age + female + BMI", c("upf10", "age", "female", "BMI"))
  run("quartile", "Q + age + female", c("Q", "age", "female"), group = "Q", global = TRUE, dunnet = TRUE, pairwise = TRUE)
  run("highlow", "HL + age + female", c("HL", "age", "female"))
}
for (z in grep("_z$", names(meta), value = TRUE))
  run(paste0("nutrient_", z), paste(z, "+ age + female"), c(z, "age", "female"))
