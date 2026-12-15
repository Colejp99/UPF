# Input data

No participant-level or raw data are stored in this repository. Place the inputs below in this folder (or change
`paths` in `config/config.yaml`), then run `bash run_all.sh`.

| File | Source |
|---|---|
| `UPF_Dataset_FINAL.xlsx` | de-identified participant file (one row per completer, n = 51); from the corresponding author, subject to approval by the FSU Institutional Review Board |
| `corrections.csv` | documented corrections to the participant file, supplied with it; same columns as `corrections_template.csv` (participant, column, original, corrected, reason). A correction is applied only if the file still holds the original value, and every applied correction is logged in `data/processed/corrections_log.csv` |
| `qiime2_runs/{site}_run{k}_table.qza`, `_rep_seqs.qza`, `_dada2_stats.qza` | DADA2 output of each sequencing run k for `gut16S`, `oral16S`, `gutITS`, `oralITS`, made with `qiime2/run_qiime2.sh` from the reads in NCBI SRA (BioProject PRJNA1572539), or downloaded from the processed-data archive given in the article |
| `qiime2_runs/{site}_taxonomy.qza`, `{site}_rooted_tree.qza` | 16S taxonomy (SILVA 138.2) and midpoint-rooted trees, made by the same script |
| `metabolomics/UPF_Young_FecalMetabolomics.xlsx` | MetaboScape feature export; see the article's Data availability statement |

Step 00 merges the per-run tables into `qiime2_exports/` and writes `sequencing_runs.csv`. Steps 01–15 write
intermediate files to `processed/`.
