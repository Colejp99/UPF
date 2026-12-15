"""Step 6b (post hoc, exploratory): gut genera at the extremes of UPF intake (Fig. 5a,b; Supplementary Data 1).

Each extreme quartile is compared with all other participants with a gut sample:
  Q1 (< 34% of energy) vs Q2-Q4, and Q4 (>= 65%) vs Q1-Q3.
Features: gut bacterial genera present in >= 10% of samples, centred log-ratio transformed after
multiplicative zero replacement, with less prevalent genera pooled into one residual category.
Model: CLR abundance ~ focal quartile (0/1) + age + sex, OLS with HC3 standard errors;
BH q within each contrast. Sensitivity models add BMI, fiber density (per SD) or HEI-2020 (per SD).
Detection (count > 0) is tabulated in the focal quartile and in the other participants.

Outputs: results/SD1_extreme_quartiles.csv (Supplementary Data 1), results/06b_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf.config import config_arg, load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.stats import bh, ols_hc3, zscore  # noqa: E402

cfg = load_config(config_arg(sys.argv))
f = processed(cfg, "gut16S_genus_counts.csv")
if not f.exists():
    sys.exit("gut16S_genus_counts.csv not found (step 3 needs the 16S taxonomy); step 6b skipped")
d0 = analytic(read_participants(cfg), "primary")
counts = pd.read_csv(f, index_col=0)
counts = counts.loc[counts.index.intersection(d0.index)]
counts = counts.loc[counts.sum(axis=1) > 0]
filt = mb.prevalence_filter(counts, cfg["da_prevalence"], other=True)
clr = mb.clr(filt).drop(columns="Other")
d = d0.loc[clr.index].copy()
d["fiber_z"] = zscore(d["Fiber"])
d["hei_z"] = zscore(d["HEI-2020"])

rows = []
for focal in ["Q1", "Q4"]:
    d["focal"] = (d["Q"] == focal).astype(float)
    res = []
    for g in clr.columns:
        dd = d.assign(y=clr[g])
        m = ols_hc3(dd, "y", ["focal", "age", "female"], "focal")
        row = dict(contrast=f"{focal} vs rest", genus=g, n_focal=int(d.focal.sum()), n_rest=int((1 - d.focal).sum()),
                   clr_diff=m["b"], lo=m["lo"], hi=m["hi"], p=m["p"],
                   detected_focal=int((counts.loc[d.index[d.focal == 1], g] > 0).sum()),
                   detected_rest=int((counts.loc[d.index[d.focal == 0], g] > 0).sum()))
        for lab, extra in [("BMI", "BMI"), ("fiber", "fiber_z"), ("HEI", "hei_z")]:
            ms = ols_hc3(dd, "y", ["focal", "age", "female", extra], "focal")
            row[f"diff_adj_{lab}"], row[f"p_adj_{lab}"] = ms["b"], ms["p"]
        res.append(row)
    res = pd.DataFrame(res)
    res["q"] = bh(res["p"])
    rows.append(res)
allres = pd.concat(rows).sort_values(["contrast", "p"])
allres.to_csv(out(cfg, "SD1_extreme_quartiles.csv"), index=False)
summ = allres.groupby("contrast").agg(n_genera=("genus", "size"), n_p05=("p", lambda p: int((p < 0.05).sum())),
                                      expected=("p", lambda p: 0.05 * len(p)), min_q=("q", "min"))
summ.to_csv(out(cfg, "06b_summary.csv"))
print(summ.to_string())
print(allres.loc[allres.p < 0.05, ["contrast", "genus", "clr_diff", "p", "q", "detected_focal",
                                   "detected_rest"]].round(4).to_string(index=False))
