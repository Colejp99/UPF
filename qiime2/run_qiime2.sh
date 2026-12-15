#!/usr/bin/env bash
# Amplicon processing in QIIME 2 2023.5 (Methods, "Bioinformatics"). The parameters below are those recorded
# in the provenance of the published feature tables (q2-dada2 2023.5.0, QIIME 2 framework 2023.5.1).
# Run inside the QIIME 2 2023.5 conda environment:  bash qiime2/run_qiime2.sh
#
# Inputs (edit the paths or set the variables):
#   $MANIFESTS/{site}_run{k}_manifest.tsv  PairedEndFastqManifestPhred33V2, one per site and sequencing run k;
#                                          sample-id = UPFxxx-F (stool) or UPFxxx-O (oral)
#   $CLASSIFIER                            naive Bayes classifier trained on SILVA 138.2 (99% OTUs), trimmed to 515F/806R
#   $UNITE_CLASSIFIER (optional)           classifier trained on UNITE 10.0 for ITS taxonomy
# DADA2 learns an error model per sequencing run, so each run is denoised separately with identical
# parameters; gut and oral samples are also denoised separately. QIIME 2 names ASVs by the MD5 hash of their
# sequence, so identical ASVs share an ID across runs and sites (runs are merged in step 00; shared gut-oral
# sequences are used in step 9). Taxonomy and trees are built on the union of representative sequences.
#
# Outputs go to data/qiime2_runs/ in the layout read by python/scripts/00_merge_sequencing_runs.py.
#
# ITS primer trimming. The published ITS tables used an anchored front_f trim without discarding untrimmed
# reads (ITS_DISCARD_UNTRIMMED=false reproduces them). Reads that start with adapter or with the upstream
# ITS1F primer then pass into DADA2 untrimmed; step 00 flags the resulting ASVs. For new processing set
# ITS_DISCARD_UNTRIMMED=true and ITS_FRONT_F=GTAGGTGAACCTGCGG (non-anchored) so that the primer is found
# wherever it starts and reads without it are dropped.
set -euo pipefail

MANIFESTS=${MANIFESTS:-data/manifests}
CLASSIFIER=${CLASSIFIER:-data/reference/silva-138.2-ssu-nr99-515f-806r-classifier.qza}
UNITE_CLASSIFIER=${UNITE_CLASSIFIER:-}
WORK=${WORK:-data/qiime2}
OUT=${OUT:-data/qiime2_runs}
THREADS=${THREADS:-8}
ITS_FRONT_F=${ITS_FRONT_F:-^GTAGGTGAACCTGCGG}
ITS_DISCARD_UNTRIMMED=${ITS_DISCARD_UNTRIMMED:-false}
mkdir -p "$WORK" "$OUT"

for site in gut16S oral16S gutITS oralITS; do
  shopt -s nullglob
  manifests=("$MANIFESTS/${site}"_run*_manifest.tsv)
  shopt -u nullglob
  if [[ ${#manifests[@]} -eq 0 ]]; then echo "== $site: no manifests, skipped"; continue; fi
  for m in "${manifests[@]}"; do
    run=$(basename "$m" | sed -E 's/.*_run([0-9]+)_manifest\.tsv/\1/')
    tag="${site}_run${run}"
    echo "== $tag"
    qiime tools import --type 'SampleData[PairedEndSequencesWithQuality]' \
      --input-format PairedEndFastqManifestPhred33V2 --input-path "$m" --output-path "$WORK/${tag}_demux.qza"
    IN="$WORK/${tag}_demux.qza"
    if [[ $site == *16S ]]; then
      TRUNC_F=210; TRUNC_R=190; EE_F=2; EE_R=2; NT=4
    else
      DISCARD=()
      [[ $ITS_DISCARD_UNTRIMMED == true ]] && DISCARD=(--p-discard-untrimmed)
      qiime cutadapt trim-paired --i-demultiplexed-sequences "$IN" \
        --p-front-f "$ITS_FRONT_F" --p-error-rate 0.1 --p-overlap 12 --p-minimum-length 1 "${DISCARD[@]}" \
        --p-cores 4 --o-trimmed-sequences "$WORK/${tag}_trimmed.qza"
      IN="$WORK/${tag}_trimmed.qza"
      # no fixed-length truncation because ITS1 length varies among fungi
      TRUNC_F=0; TRUNC_R=0; EE_F=2; EE_R=4; NT=8
    fi
    qiime dada2 denoise-paired --i-demultiplexed-seqs "$IN" \
      --p-trunc-len-f $TRUNC_F --p-trunc-len-r $TRUNC_R --p-trim-left-f 0 --p-trim-left-r 0 \
      --p-max-ee-f $EE_F --p-max-ee-r $EE_R --p-trunc-q 2 --p-min-overlap 12 \
      --p-pooling-method independent --p-chimera-method consensus --p-min-fold-parent-over-abundance 1.0 \
      --p-n-reads-learn 1000000 --p-n-threads $NT \
      --o-table "$OUT/${tag}_table.qza" --o-representative-sequences "$OUT/${tag}_rep_seqs.qza" \
      --o-denoising-stats "$OUT/${tag}_dada2_stats.qza"
  done

  # union of representative sequences across runs for taxonomy and trees
  seqs=()
  for f in "$OUT/${site}"_run*_rep_seqs.qza; do seqs+=(--i-data "$f"); done
  qiime feature-table merge-seqs "${seqs[@]}" --o-merged-data "$WORK/${site}_rep_seqs_merged.qza"
  if [[ $site == *16S ]]; then
    qiime feature-classifier classify-sklearn --i-classifier "$CLASSIFIER" \
      --i-reads "$WORK/${site}_rep_seqs_merged.qza" --p-n-jobs $THREADS --o-classification "$OUT/${site}_taxonomy.qza"
    # chloroplast and mitochondrial ASVs are removed in python/scripts/03_microbiome_prepare.py
    # Faith's PD: MAFFT 7.505 alignment, FastTree 2.1.11, midpoint rooting
    qiime phylogeny align-to-tree-mafft-fasttree --i-sequences "$WORK/${site}_rep_seqs_merged.qza" \
      --p-n-threads $THREADS --o-alignment "$WORK/${site}_aligned.qza" \
      --o-masked-alignment "$WORK/${site}_masked.qza" --o-tree "$WORK/${site}_unrooted.qza" \
      --o-rooted-tree "$OUT/${site}_rooted_tree.qza"
  elif [[ -n "$UNITE_CLASSIFIER" ]]; then
    qiime feature-classifier classify-sklearn --i-classifier "$UNITE_CLASSIFIER" \
      --i-reads "$WORK/${site}_rep_seqs_merged.qza" --p-n-jobs $THREADS --o-classification "$OUT/${site}_taxonomy.qza"
  fi
done
echo "artifacts written to $OUT; run python/scripts/00_merge_sequencing_runs.py next"
