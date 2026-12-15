# Oral-to-gut source tracking with FEAST (Shenhav et al. 2019; FEAST 0.1.0).
# Usage: Rscript feast.R gut_counts.csv oral_counts.csv out.csv em_iterations coverage null_runs seed
#   *_counts.csv: samples (participant IDs) x ASVs; gut and oral denoised identically so a shared
#   ASV is an identical V4 sequence.
# For each participant: sink = own gut sample, single source = own oral sample (plus "Unknown").
# Null: the same sink with a randomly chosen other participant's oral sample (null_runs times).
suppressPackageStartupMessages(library(FEAST))
args <- commandArgs(trailingOnly = TRUE)
gut <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
oral <- as.matrix(read.csv(args[2], row.names = 1, check.names = FALSE))
em <- as.integer(args[4]); cov <- as.integer(args[5]); nnull <- as.integer(args[6]); seed <- as.integer(args[7])
asv <- union(colnames(gut), colnames(oral))
pad <- function(m) { out <- matrix(0, nrow(m), length(asv), dimnames = list(rownames(m), asv)); out[, colnames(m)] <- m; out }
gut <- pad(gut); oral <- pad(oral)
ids <- intersect(rownames(gut), rownames(oral))
one <- function(sink_id, source_id) {
  C <- rbind(oral[source_id, , drop = FALSE], gut[sink_id, , drop = FALSE])
  rownames(C) <- c("source_oral", "sink_gut")
  storage.mode(C) <- "integer"
  md <- data.frame(Env = c("oral", "gut"), SourceSink = c("Source", "Sink"), id = c(1, 1),
                   row.names = rownames(C))
  td <- tempfile(); dir.create(td)
  res <- FEAST(C = C, metadata = md, different_sources_flag = 0, dir_path = td,
               outfile = "feast", EM_iterations = em, COVERAGE = cov)
  dp <- res$data_prop                       # rows: "<env>_<source name>" and "unknown"
  as.numeric(dp[grep("oral", rownames(dp))[1], "pred_emnoise_all"])
}
set.seed(seed)
rows <- lapply(ids, function(i) {
  own <- one(i, i)
  others <- sample(setdiff(ids, i), nnull)
  nulls <- sapply(others, function(o) one(i, o))
  data.frame(id = i, feast_oral = own, feast_null = mean(nulls), feast_null_sd = sd(nulls))
})
write.csv(do.call(rbind, rows), args[3], row.names = FALSE)
