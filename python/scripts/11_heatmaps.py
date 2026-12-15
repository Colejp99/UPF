"""Step 11: Spearman correlations of features with UPF intake and other host variables
(Fig. 5c, Fig. 6e and Supplementary Fig. 9).

Blocks
  Gut genera     CLR gut bacterial genera, prevalence >= 20% (multiplicative zero replacement)
  Oral genera    CLR oral bacterial genera, prevalence >= 20%
  Mycobiome      CLR genera of the earlier dominant-genus fungal profile, prevalence >= 10% at each site
                 (gut and oral pooled into one block of up to 40 genera)
  Metabolites    uniquely annotated metabolome features (step 7), autoscaled
Spearman rho with each of the 17 host variables (config heatmap_host_variables); BH q within each
block and variable.
Fig. 5c: for each block, the five features with the smallest P for UPF %.
Fig. 6e: the 30 annotated features with the smallest P across the 17 columns.
Supplementary Fig. 9: the 25 gut and 20 oral genera with the highest mean relative abundance, plus any
genus with q < 0.10 for any column.

Outputs: results/11_heatmap_corr.csv, 11_heatmap_features.csv, 11_top_features_fig5c.csv,
         11_metabolite_rows_fig6e.csv, 11_genus_rows_sfig9.csv
"""
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf.config import config_arg, load_config, out, processed  # noqa: E402
from upf.data import analytic, fungal_profile, read_participants  # noqa: E402
from upf.stats import bh  # noqa: E402

cfg = load_config(config_arg(sys.argv))
d0 = analytic(read_participants(cfg), "primary")
host = cfg["heatmap_host_variables"]

blocks, feats = {}, []
for site, block in [("gut16S", "Gut genera"), ("oral16S", "Oral genera")]:
    f = processed(cfg, f"{site}_genus_counts.csv")
    if not f.exists():
        print(f"{site}: genus table not found; block skipped")
        continue
    c = pd.read_csv(f, index_col=0)
    c = c.loc[c.index.intersection(d0.index)]
    c = c.loc[c.sum(axis=1) > 0]
    keep = (c > 0).mean() >= cfg["pred_prevalence_bacteria"]
    blocks[block] = mb.clr(c.loc[:, keep])
    lin = pd.read_csv(processed(cfg, f"{site}_genus_lineage.csv"), index_col=0)
    ra = mb.relative_abundance(c)
    for g in blocks[block].columns:
        feats.append(dict(feature=g, block=block, phylum=lin["Phylum"].get(g, "") if "Phylum" in lin else "",
                          meanRA=ra[g].mean(), prev=(c[g] > 0).mean()))

myco = []
for site in ("gut", "oral"):
    try:
        prof = fungal_profile(cfg, site)
    except KeyError:
        continue
    prof = prof.loc[prof.index.intersection(d0.index)]
    keep = (prof > 0).mean() >= cfg["pred_prevalence_fungi"]
    x = mb.clr(prof.loc[:, keep])
    x.columns = [f"{g} ({site})" for g in x.columns]
    myco.append(x)
    feats += [dict(feature=g, block="Mycobiome", prev=float((prof[g.rsplit(' (', 1)[0]] > 0).mean()))
              for g in x.columns]
if myco:
    blocks["Mycobiome"] = pd.concat(myco, axis=1)

met = processed(cfg, "metabolome_autoscaled.csv")
featf = out(cfg, "07_metab_features_UPF.csv")
if met.exists() and featf.exists():
    X = pd.read_csv(met, index_col=0)
    fm = pd.read_csv(featf, index_col=0)
    uniq = fm.loc[fm["unique_annotation"].astype(bool)]
    labels = {f: f"{n} ({mz:.2f})" for f, n, mz in zip(uniq.index, uniq["name"], uniq["mz"])}
    blocks["Metabolites"] = X[list(labels)].rename(columns=labels)
    feats += [dict(feature=lab, block="Metabolites", feature_id=f) for f, lab in labels.items()]

rows = []
for block, B in blocks.items():
    for v in host:
        res = []
        for f in B.columns:
            dd = pd.concat([B[f], d0[v]], axis=1, join="inner").dropna()
            if len(dd) < 5:
                continue
            rho, p = stats.spearmanr(dd.iloc[:, 0], dd.iloc[:, 1])
            res.append(dict(feature=f, rho=rho, p=p, n=len(dd)))
        res = pd.DataFrame(res)
        res["q"] = bh(res["p"])
        rows.append(res.assign(var=v, block=block, family_size=len(res)))
corr = pd.concat(rows)
corr.to_csv(out(cfg, "11_heatmap_corr.csv"), index=False)
feats = pd.DataFrame(feats)
feats.to_csv(out(cfg, "11_heatmap_features.csv"), index=False)

# Fig. 5c: top five per block by P for UPF%
top = (corr[corr["var"] == "UPF%"].sort_values("p").groupby("block", sort=False).head(5))
show = ["UPF%"] + cfg["top_feature_dietary"] + cfg["top_feature_host"]
fig5c = corr[corr["feature"].isin(top["feature"]) & corr["var"].isin(show)].merge(
    top[["block", "feature"]], on=["block", "feature"])
fig5c.to_csv(out(cfg, "11_top_features_fig5c.csv"), index=False)

# Fig. 6e: 30 annotated features with the smallest P across columns
if "Metabolites" in blocks:
    m = corr[corr["block"] == "Metabolites"]
    best = m.groupby("feature")["p"].min().nsmallest(30).index
    m[m["feature"].isin(best)].to_csv(out(cfg, "11_metabolite_rows_fig6e.csv"), index=False)

# Supplementary Fig. 9 rows
sel = []
for block, k in [("Gut genera", 25), ("Oral genera", 20)]:
    if block not in blocks:
        continue
    f = feats[feats.block == block].nlargest(k, "meanRA")["feature"].tolist()
    f += corr[(corr.block == block) & (corr.q < 0.10)]["feature"].unique().tolist()
    sel.append(corr[(corr.block == block) & corr.feature.isin(set(f))])
if sel:
    pd.concat(sel).to_csv(out(cfg, "11_genus_rows_sfig9.csv"), index=False)
print(top[["block", "feature", "rho", "p", "q", "family_size"]].round(4).to_string(index=False))
print(corr[corr.q < 0.05][["block", "var", "feature", "rho", "q"]].round(4).to_string(index=False))
