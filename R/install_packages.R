# Install the R packages used in the analysis (R 4.3.3, Bioconductor 3.18).
# A conda alternative is given in environment.yml.
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes")
remotes::install_version("vegan", version = "2.7-1", upgrade = "never")
install.packages(c("coin", "jsonlite", "ape"))
BiocManager::install(version = "3.18")
BiocManager::install(c("ANCOMBC", "Maaslin2", "TreeSummarizedExperiment", "dada2"), update = FALSE)
remotes::install_github("cozygene/FEAST", upgrade = "never")
