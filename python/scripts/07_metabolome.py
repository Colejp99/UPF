"""Step 7: untargeted fecal metabolome.

Input (paths.metabolome): the MetaboScape feature export, one row per feature with m/z, 1/K0, CCS, Name,
  the matrix-blank and solvent-blank columns, one column per sample (UFPxxx) and Formula / Ion Notation.

Preprocessing (Methods, "Untargeted fecal metabolomics")
  1. blank filter: median intensity in the completers' samples >= blank_fold (3; 5 in sensitivity) x the
     larger of the matrix-blank and solvent-blank signals
  2. detection in >= 50% of the completers' samples
  3. total-ion-current normalization, then probabilistic quotient normalization (median reference)
  4. half-minimum imputation per feature, log2 transformation, autoscaling (unit variance)

Analyses (n = participants in the primary sample with a fecal metabolome)
  * PCA: variance explained, PC1-PC3 vs UPF %
  * per-feature Spearman with UPF %, and OLS (HC3) per 10 pp adjusted for age and sex;
    BH across all retained features and across annotated features only
  * marginal PERMANOVA (Euclidean, 4,999 permutations): each factor adjusted for age and sex
    (age and sex themselves unadjusted), and each gut alpha index adjusted for age and sex
  * Mantel (Spearman) and PROTEST (5 PCoA axes) between the metabolome and each microbial
    distance matrix
  * sensitivity: 5x blank filter

Outputs: data/processed/metabolome_autoscaled.csv, results/07_metab_features_UPF.csv,
         07_metab_permanova.csv, 07_metab_microbiome.csv, 07_metab_pca.csv, 07_metab_blank5x.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.metabolome import feature_filter, normalize, read_feature_export  # noqa: E402
from upf.rbridge import mantel_protest, run_permanova  # noqa: E402
from upf.stats import bh, ols_hc3  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
mcfg = cfg["metabolome"]
part = read_participants(cfg)
d0 = analytic(part, "primary")

X_raw, blanks, ann = read_feature_export(cfg)
completers = [i for i in X_raw.index if i in part.index]
filter_ids = completers if mcfg.get("filter_samples", "completers") == "completers" else \
    [i for i in completers if i in d0.index]
keep = feature_filter(X_raw, blanks, filter_ids, mcfg["blank_fold"], mcfg["min_detection"])
ids = [i for i in X_raw.index if i in d0.index]
X = normalize(X_raw.loc[ids, keep[keep].index])
X.to_csv(processed(cfg, "metabolome_autoscaled.csv"))
ann.loc[X.columns].to_csv(processed(cfg, "metabolome_annotation.csv"))
d = d0.loc[X.index]
print(f"metabolome: {len(X_raw)} samples in export, {len(filter_ids)} used for filtering; "
      f"{X.shape[1]} of {X_raw.shape[1]} features retained; {X.shape[0]} participants analysed")

# ---------------------------------------------------------------- PCA
U, S, Vt = np.linalg.svd(X.values - X.values.mean(0), full_matrices=False)
ve = S ** 2 / np.sum(S ** 2)
scores = pd.DataFrame(U[:, :5] * S[:5], index=X.index, columns=[f"PC{i}" for i in range(1, 6)])
pca = []
for i in range(3):
    rho, p = stats.spearmanr(scores.iloc[:, i], d["upf"])
    pca.append(dict(pc=f"PC{i + 1}", var_explained=ve[i], rho_upf=rho, p=p))
pd.DataFrame(pca).to_csv(out(cfg, "07_metab_pca.csv"), index=False)
scores.to_csv(out(cfg, "07_metab_pca_scores.csv"))

# ---------------------------------------------------------------- per-feature associations
rows = []
dd = d[["upf10", "age", "female"]].copy()
for f in X.columns:
    rho, p = stats.spearmanr(X[f], d["upf"])
    dd["y"] = X[f]
    m = ols_hc3(dd, "y", ["upf10", "age", "female"], "upf10")
    rows.append(dict(feature=f, rho=rho, p=p, b_adj=m["b"], p_adj=m["p"]))
feat = pd.DataFrame(rows).set_index("feature").join(ann, how="left")
feat["q"] = bh(feat["p"])
feat["q_adj"] = bh(feat["p_adj"])
annotated = feat["name"].notna()
feat.loc[annotated, "q_annotated"] = bh(feat.loc[annotated, "p"])
# uniquely annotated subset (one feature per putative name: the most abundant), used in Figs. 5c and 6e
mean_int = X_raw.loc[X.index, X.columns].mean()
uniq = (feat.loc[annotated].assign(mean_intensity=mean_int).sort_values("mean_intensity", ascending=False)
        .drop_duplicates("name").index)
feat["unique_annotation"] = feat.index.isin(uniq)
feat.loc[uniq, "q_unique_annotated"] = bh(feat.loc[uniq, "p"])
feat.sort_values("p").to_csv(out(cfg, "07_metab_features_UPF.csv"))
print(f"  P < 0.05: {(feat['p'] < 0.05).sum()} of {len(feat)} (expected {0.05 * len(feat):.0f}); "
      f"min q {feat['q'].min():.2f}; adjusted P < 0.05: {(feat['p_adj'] < 0.05).sum()}; "
      f"annotated {annotated.sum()} ({len(uniq)} unique names)")

# ---------------------------------------------------------------- fiber density and added sugars (Supplementary Fig. 10c,d)
from upf.stats import zscore  # noqa: E402
nut = []
dn = d[["age", "female"]].copy()
dn["fiber_z"], dn["addsug_z"] = zscore(d["Fiber"]), zscore(d["Added sugars (%E)"])
for f in X.columns:
    dn["y"] = X[f]
    for z in ("fiber_z", "addsug_z"):
        m = ols_hc3(dn, "y", [z, "age", "female"], z)
        nut.append(dict(feature=f, nutrient=z, b=m["b"], p=m["p"]))
nut = pd.DataFrame(nut)
nut["q"] = nut.groupby("nutrient")["p"].transform(lambda p: bh(p))
nut.join(ann, on="feature").to_csv(out(cfg, "07_metab_features_nutrients.csv"), index=False)

# ---------------------------------------------------------------- PERMANOVA (Euclidean)
D = pd.DataFrame(squareform(pdist(X.values)), index=X.index, columns=X.index)
fa = processed(cfg, "gut16S_alpha.csv")
alpha = pd.read_csv(fa, index_col=0) if fa.exists() else pd.DataFrame(columns=["shannon"])
meta = d[["age", "female", "BMI", "upf", "upf10", "Q", "HL", "Added sugars (%E)", "Fiber", "HEI-2020",
          "energy"]].copy()
meta.columns = ["age", "female", "BMI", "upf", "upf10", "Q", "HL", "added_sugars", "fiber", "hei", "energy"]
meta["gut_shannon"] = alpha["shannon"].reindex(meta.index)
labels = {"age": "Age", "female": "Sex", "BMI": "BMI", "gut_shannon": "Gut bacterial Shannon",
          "upf": "UPF%", "Q": "UPF quartile (3 df)", "HL": "High vs Low", "added_sugars": "Added sugars",
          "fiber": "Fiber", "hei": "HEI-2020", "energy": "Energy"}
perm = cfg["permutations_metabolome"]
models = [dict(name=k, formula=f"~ {k}" if k in ("age", "female") else f"~ age + female + {k}",
               by="margin", subset=None) for k in labels]
res = run_permanova(models, D, meta, perm, cfg["seed"])
res = res[res["term"] == res["model"]].copy()
res["factor"] = res["model"].map(labels)
res["adjustment"] = np.where(res["model"].isin(["age", "female"]), "unadjusted", "age, sex")
res[["factor", "adjustment", "R2", "F", "p", "n"]].to_csv(out(cfg, "07_metab_permanova.csv"), index=False)

# ---------------------------------------------------------------- metabolome vs microbiome
mm = []
for site in cfg["sites"]:
    if not processed(cfg, f"{site}_alpha.csv").exists():
        continue
    a = pd.read_csv(processed(cfg, f"{site}_alpha.csv"), index_col=0)
    idx = [i for i in ["shannon", "chao1", "faith_pd"] if i in a]
    if site.startswith("gut"):
        m2 = meta.join(a[idx], how="left")
        r = run_permanova([dict(name=i, formula=f"~ age + female + {i}", by="margin", subset=None) for i in idx],
                          D, m2, perm, cfg["seed"])
        for _, row in r[r["term"] == r["model"]].iterrows():
            mm.append(dict(test="PERMANOVA metabolome ~ alpha | age, sex", site=site, measure=row["model"],
                           n=row["n"], stat=row["R2"], p=row["p"]))
    for dist in ["Aitchison", "BrayCurtis"]:
        f = processed(cfg, f"{site}_{dist.lower()}.csv")
        M = pd.read_csv(f, index_col=0)
        r = mantel_protest(D, M, perm, cfg["seed"])
        mm.append(dict(test="Mantel (Spearman)", site=site, measure=dist, n=r["n"], stat=r["mantel_r"], p=r["mantel_p"]))
        mm.append(dict(test="Procrustes (PROTEST, 5 PCoA axes)", site=site, measure=dist, n=r["n"],
                       stat=r["protest_r"], p=r["protest_p"]))
pd.DataFrame(mm).to_csv(out(cfg, "07_metab_microbiome.csv"), index=False)

# ---------------------------------------------------------------- sensitivity: 5x blank filter
keep5 = feature_filter(X_raw, blanks, filter_ids, mcfg["blank_fold_sensitivity"], mcfg["min_detection"])
X5 = normalize(X_raw.loc[ids, keep5[keep5].index])
p5 = [stats.spearmanr(X5[f], d0.loc[X5.index, "upf"]).pvalue for f in X5.columns]
pd.DataFrame([dict(blank_fold=mcfg["blank_fold_sensitivity"], n=len(X5), features=X5.shape[1],
                   n_p05=int((np.array(p5) < 0.05).sum()), min_q=float(np.nanmin(bh(p5))))]).to_csv(
    out(cfg, "07_metab_blank5x.csv"), index=False)
print("metabolome complete")
