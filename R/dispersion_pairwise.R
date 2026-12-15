# PERMDISP (betadisper + permutest) and Holm-adjusted pairwise PERMANOVA between groups.
# Usage: Rscript dispersion_pairwise.R dist.csv meta.csv group permutations seed disp.csv pairs.csv
suppressPackageStartupMessages(library(vegan))
args <- commandArgs(trailingOnly = TRUE)
D <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
meta <- read.csv(args[2], row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
grp <- args[3]; perm <- as.integer(args[4]); seed <- as.integer(args[5])
ids <- intersect(rownames(D), rownames(meta)[!is.na(meta[[grp]])])
g <- factor(meta[ids, grp])
d <- as.dist(D[ids, ids])
set.seed(seed)
bd <- betadisper(d, g)
pt <- permutest(bd, permutations = perm)
write.csv(data.frame(group = grp, n = length(ids), F = pt$tab[1, "F"], p = pt$tab[1, "Pr(>F)"]),
          args[6], row.names = FALSE)
lv <- levels(g); rows <- list()
if (length(lv) > 2) {
  for (i in 1:(length(lv) - 1)) for (j in (i + 1):length(lv)) {
    s <- ids[g %in% c(lv[i], lv[j])]
    gg <- droplevels(factor(meta[s, grp]))
    set.seed(seed)
    a <- adonis2(as.dist(D[s, s]) ~ gg, permutations = perm)
    rows[[length(rows) + 1]] <- data.frame(a = lv[i], b = lv[j], R2 = a$R2[1], F = a$F[1], p = a[1, "Pr(>F)"])
  }
  pr <- do.call(rbind, rows); pr$p_holm <- p.adjust(pr$p, "holm")
} else pr <- data.frame(a = character(), b = character(), R2 = numeric(), F = numeric(), p = numeric(), p_holm = numeric())
write.csv(pr, args[7], row.names = FALSE)
