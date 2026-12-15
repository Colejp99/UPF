"""Step 3: microbiome tables, rarefied alpha diversity and distance matrices for each site.

Inputs (data/qiime2_exports/, merged across sequencing runs by step 00; .qza artifacts can be used directly):
  {site}_table.(qza|biom|tsv)         feature table; sample IDs are mapped to participant IDs with
                                      columns.sample_id_pattern (e.g. UPF001-F -> UPF001)
  {site}_taxonomy.(qza|tsv)           16S taxonomy (SILVA 138.2); not required for ITS
  {site}_rooted_tree.(qza|nwk)        16S midpoint-rooted tree (Faith's PD)
  {site}_rep_seqs.(qza|fasta)         representative sequences (exact-sequence sharing, step 9)
Sites: gut16S, oral16S, gutITS, oralITS.

Outputs (data/processed/):
  {site}_counts.csv            ASV counts (organelles removed for 16S), all completers with data
  {site}_genus_counts.csv      16S genus-level counts (lowest assigned rank for unassigned genera)
  {site}_genus_lineage.csv     phylum to family for each genus label
  {site}_alpha.csv             mean of 100 rarefactions (Shannon in bits, Chao1, observed, Faith's PD) + depth
  {site}_alpha_depth{N}.csv    fungal alpha at alternative depths (sensitivity)
  {site}_braycurtis.csv        Bray-Curtis averaged over 100 rarefactions
  {site}_aitchison.csv         robust Aitchison distance on unrarefied counts
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf.config import load_config, processed, rng  # noqa: E402
from upf.data import participant_id, read_participants  # noqa: E402
from upf.rbridge import robust_aitchison  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
part = read_participants(cfg)
qdir = cfg["paths"]["qiime_exports"]
n_iter = cfg["rarefaction_iterations"]

summ = []
for i, site in enumerate(cfg["sites"]):
    try:
        tab = mb.load_table(qdir, site, id_map=lambda x: participant_id(x, cfg))
    except FileNotFoundError as e:
        print(f"{site}: {e}; skipped")
        continue
    tab = tab.loc[tab.index.intersection(part.index)]
    seqs = mb.load_sequences(qdir, site)
    if seqs is not None:
        seqs.reindex(tab.columns).dropna().to_csv(processed(cfg, f"{site}_sequences.csv"), header=["sequence"])
    tax = mb.load_taxonomy(qdir, site)
    if site.endswith("16S") and tax is not None:
        tab = mb.remove_organelles(tab, tax)
        g = mb.aggregate_genus(tab, tax)
        g.to_csv(processed(cfg, f"{site}_genus_counts.csv"))
        mb.genus_lineage(tax.reindex(tab.columns).dropna()).to_csv(processed(cfg, f"{site}_genus_lineage.csv"))
    elif site.endswith("16S"):
        print(f"  {site}: no taxonomy found; genus-level analyses will be skipped")
    tab = tab.loc[:, tab.sum(axis=0) > 0]
    zero = tab.index[tab.sum(axis=1) == 0]
    if len(zero):
        print(f"  {site}: dropped {len(zero)} sample(s) with no reads after denoising: {', '.join(zero)}")
        tab = tab.loc[tab.sum(axis=1) > 0]
    tab.to_csv(processed(cfg, f"{site}_counts.csv"))
    depth = tab.sum(axis=1)
    summ.append(dict(site=site, samples=len(tab), features=tab.shape[1], median_depth=depth.median(),
                     q1_depth=depth.quantile(.25), q3_depth=depth.quantile(.75),
                     n_primary=int(tab.index.isin(part.index[part.s_primary]).sum()),
                     n_primary_at_depth=int((depth.reindex(part.index[part.s_primary]) >=
                                             cfg["rarefaction_depth"][site]).sum())))

    tree = mb.load_tree(qdir, site) if site.endswith("16S") else None
    depth = cfg["rarefaction_depth"][site]
    a = mb.alpha_rarefied(tab, depth, n_iter, rng(cfg, 10 + i), tree=tree)
    a["depth"] = tab.sum(axis=1).reindex(a.index)
    a.to_csv(processed(cfg, f"{site}_alpha.csv"))
    if site.endswith("ITS"):
        for dep in cfg["fungal_depth_sensitivity"]:
            ad = mb.alpha_rarefied(tab, dep, n_iter, rng(cfg, 100 + dep + i))
            ad.to_csv(processed(cfg, f"{site}_alpha_depth{dep}.csv"))

    bc = mb.braycurtis_rarefied(tab, depth, n_iter, rng(cfg, 20 + i))
    bc.to_csv(processed(cfg, f"{site}_braycurtis.csv"))
    robust_aitchison(tab, cfg.get("rclr_impute", False)).to_csv(processed(cfg, f"{site}_aitchison.csv"))
    print(f"{site}: {tab.shape[0]} samples, {tab.shape[1]} features; "
          f"median depth {tab.sum(axis=1).median():.0f}; {len(a)} samples >= {depth} reads")
pd.DataFrame(summ).to_csv(processed(cfg, "03_table_summary.csv"), index=False)
print(pd.DataFrame(summ).to_string(index=False))
