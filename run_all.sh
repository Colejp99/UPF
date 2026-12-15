#!/usr/bin/env bash
# Run every analysis step in order.  Usage: bash run_all.sh [config.yaml]
# Set UPF_RSCRIPT to the Rscript executable if it is not on the PATH, and UPF_N_JOBS to the number of
# cores for the permutation tests in step 8.
set -euo pipefail
CONFIG=${1:-config/config.yaml}
HERE=$(cd "$(dirname "$0")" && pwd)
STEPS="00_merge_sequencing_runs 01_participants_table1 02_host_outcomes 03_microbiome_prepare 04_alpha_diversity 05_beta_diversity
       06_differential_abundance 06b_extreme_quartiles 07_metabolome 08_prediction 09_source_tracking
       10_who_oral_health 11_heatmaps 12_sensitivity 13_compile_workbook 14_main_figures 15_supplementary_figures"
for s in $STEPS; do
  echo "=================== $s"
  python "$HERE/python/scripts/$s.py" "$CONFIG"
done
