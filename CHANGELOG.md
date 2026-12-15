# Changelog

## 3.0.0

Complete restructure of release UPF_V2, which could not run as released.

- One script per analysis step (`python/scripts/00`–`15`) on a shared package (`python/upf/`), driven by
  `config/config.yaml`; `run_all.sh` runs every step in order.
- Step 00 merges the two sequencing runs per site, writes the run assignments and screens ITS ASVs for untrimmed
  primer or adapter sequence; `config/config_adapter_removed.yaml` repeats every analysis without those ASVs.
- `qiime2/run_qiime2.sh` matches the recorded provenance (QIIME 2 2023.5.1, q2-dada2 2023.5.0, cutadapt ITS1
  forward-primer trim), denoises each run separately and can discard untrimmed ITS reads.
- Levene's test is median-centred (Brown–Forsythe), as used for the published test selection.
- Code for Figs. 1b–6 and Supplementary Figs. 2–11 (vector PDF and 600-dpi PNG).
- Documented corrections to the participant file are applied from `data/corrections.csv` and logged.
- `tests/` (unit tests and synthetic end-to-end data) and `verify/` (comparison with 150 values printed in the article).
