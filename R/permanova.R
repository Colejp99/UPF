# PERMANOVA (vegan::adonis2) for a list of model specifications on one distance matrix.
# Usage: Rscript permanova.R dist.csv meta.csv models.json permutations seed out.csv
# models.json: [{"name": "...", "formula": "~ age + female + upf10", "by": "margin" | "terms",
#                "subset": ["UPF001", ...] or null}]
suppressPackageStartupMessages({library(vegan); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
D <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
meta <- read.csv(args[2], row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
models <- fromJSON(args[3], simplifyVector = FALSE)
perm <- as.integer(args[4]); seed <- as.integer(args[5])
for (v in c("Q", "HL", "run", "sex", "WHO_tertile")) if (v %in% names(meta)) meta[[v]] <- factor(meta[[v]])
if ("Q" %in% names(meta)) meta$Q <- factor(meta$Q, levels = c("Q1", "Q2", "Q3", "Q4"))
if ("HL" %in% names(meta)) meta$HL <- factor(meta$HL, levels = c("Low", "High"))
res <- list()
for (m in models) {
  ids <- intersect(rownames(D), rownames(meta))
  if (!is.null(m$subset)) ids <- intersect(ids, unlist(m$subset))
  f <- as.formula(m$formula)
  vars <- all.vars(f)
  mm <- meta[ids, vars, drop = FALSE]
  ok <- complete.cases(mm)
  ids <- ids[ok]; mm <- droplevels(mm[ok, , drop = FALSE])
  d <- as.dist(D[ids, ids])
  f <- update(f, d ~ .)
  environment(f) <- environment()
  set.seed(seed)
  a <- adonis2(f, data = mm, permutations = perm, by = m$by)
  tab <- as.data.frame(a)
  tab$term <- rownames(tab)
  tab$model <- m$name
  tab$n <- length(ids)
  res[[length(res) + 1]] <- tab
}
out <- do.call(rbind, res)
names(out) <- sub("Pr\\(>F\\)", "p", names(out))
write.csv(out[, c("model", "term", "n", "Df", "SumOfSqs", "R2", "F", "p")], args[6], row.names = FALSE)
