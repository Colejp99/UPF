"""Step 4: alpha diversity and fungal richness vs UPF intake.

Alpha-diversity family (10 indices; BH within family): Shannon, Chao1 and Faith's PD for gut and oral
bacteria; Shannon and Chao1 for gut and oral fungi (mean of 100 rarefactions, step 3).
For each index: correlation with UPF % (95% CI), quartile test, high (>= 50%) vs low test, OLS per 10 pp
adjusted for age and sex (M1), + BMI (M3), + log read depth, + sequencing run, first run only,
excluding BMI > 40 kg m-2.

Fungal richness (unrarefied):
  * negative-binomial regression of observed ASVs (samples >= 100 reads) on UPF per 10 pp with log read
    depth, age and sex; + sequencing run; first run only; + per-SD fiber density; + per-SD HEI-2020
  * Fisher's exact test of whether samples lost at the rarefaction depth differ by high vs low intake
  * rarefied Chao1 at alternative depths
  * earlier dominant-genus profile: Poisson regression of the number of the 20 dominant genera detected,
    adjusted for age and sex, in all completers with a profile

Outputs: results/S3_alpha.csv (Supplementary Table 3), S3_fungal_richness.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import config_arg, load_config, out, processed  # noqa: E402
from upf.data import QUARTILES, analytic, read_participants  # noqa: E402
from upf.stats import (bh, correlate, describe, group_test, nb_rate_ratio, ols_hc3,  # noqa: E402
                       poisson_rate_ratio, two_group_test, zscore)

cfg = load_config(config_arg(sys.argv))
part = read_participants(cfg)
d0 = analytic(part, "primary")
d0["fiber_z"] = zscore(d0["Fiber"])
d0["hei_z"] = zscore(d0["HEI-2020"])
INDICES = {"gut16S": ["shannon", "chao1", "faith_pd"], "oral16S": ["shannon", "chao1", "faith_pd"],
           "gutITS": ["shannon", "chao1"], "oralITS": ["shannon", "chao1"]}

rows, fung = [], []
for site, idx in INDICES.items():
    f = processed(cfg, f"{site}_alpha.csv")
    if not f.exists():
        continue
    a = pd.read_csv(f, index_col=0)
    run_col = f"run_{site}"
    d = d0.join(a, how="inner")
    d["log_depth"] = np.log(d["depth"])
    has_run = run_col in d and d[run_col].nunique() > 1
    d["run2"] = (d[run_col] == d[run_col].max()).astype(float) if has_run else np.nan
    for ix in [i for i in idx if i in d]:
        r = correlate(d["upf"], d[ix])
        gt = group_test(d[ix], d["Q"], order=QUARTILES)
        normal = gt["test"] in ("ANOVA", "Welch ANOVA")
        hl = two_group_test(d[ix], d["HL"], ["High", "Low"])
        m1 = ols_hc3(d, ix, ["upf10", "age", "female"], "upf10")
        m3 = ols_hc3(d, ix, ["upf10", "age", "female", "BMI"], "upf10")
        md = ols_hc3(d, ix, ["upf10", "age", "female", "log_depth"], "upf10")
        mr = ols_hc3(d, ix, ["upf10", "age", "female", "run2"], "upf10") if has_run else {}
        r1 = d.loc[d["run2"] == 0] if has_run else d.iloc[0:0]
        r1c = correlate(r1["upf"], r1[ix]) if len(r1) > 4 else {}
        nf = d.loc[~d["bmi_gt40"].astype(bool)]
        mnf = ols_hc3(nf, ix, ["upf10", "age", "female"], "upf10")
        rows.append(dict(
            site=site, index=ix, n=r["n"], Q_n="/".join(str(int((d.Q == q).sum())) for q in QUARTILES),
            **{q: describe(d.loc[d.Q == q, ix], normal, 2) for q in QUARTILES},
            Q_test=gt["test"], Q_stat=gt["stat"], Q_df1=gt["df1"], Q_df2=gt["df2"], Q_p=gt["p"],
            method=r["method"], r=r["r"], r_lo=r["lo"], r_hi=r["hi"], p=r["p"],
            M1_b=m1["b"], M1_lo=m1["lo"], M1_hi=m1["hi"], M1_p=m1["p"], M3_b=m3["b"], M3_p=m3["p"],
            Mdepth_b=md["b"], Mdepth_p=md["p"], Mrun_b=mr.get("b"), Mrun_p=mr.get("p"),
            run1_n=r1c.get("n"), run1_r=r1c.get("r"), run1_p=r1c.get("p"), run1_method=r1c.get("method"),
            noBMI40_b=mnf["b"], noBMI40_p=mnf["p"],
            HL_test=hl.get("test"), HL_stat=hl.get("stat"), HL_p=hl.get("p"),
            HL_median_high=d.loc[d.HL == "High", ix].median(), HL_median_low=d.loc[d.HL == "Low", ix].median()))

    if site.endswith("ITS"):
        counts = pd.read_csv(processed(cfg, f"{site}_counts.csv"), index_col=0)
        nb = d0.copy()
        nb["obs"] = (counts > 0).sum(axis=1).reindex(nb.index)
        nb["depth_raw"] = counts.sum(axis=1).reindex(nb.index)
        nb = nb.loc[nb["depth_raw"] >= cfg["fungal_min_reads_nb"]].copy()
        nb["log_depth"] = np.log(nb["depth_raw"])
        base = "obs ~ upf10 + log_depth + age + female"
        models = [("NB | log depth", "obs ~ upf10 + log_depth", nb),
                  ("NB | log depth, age, sex", base, nb),
                  ("NB | log depth, age, sex, fiber density (per SD)", base + " + fiber_z", nb),
                  ("NB | log depth, age, sex, HEI-2020 (per SD)", base + " + hei_z", nb),
                  ("NB | log depth, age, sex; BMI <= 40", base, nb.loc[~nb["bmi_gt40"].astype(bool)])]
        if has_run:
            nb["run2"] = (nb[run_col] == nb[run_col].max()).astype(float)
            models += [("NB | log depth, age, sex, run", base + " + run2", nb),
                       ("NB | log depth, age, sex; run 1 only", base, nb.loc[nb["run2"] == 0])]
        for name, form, dd in models:
            fung.append(dict(site=site, model=name, **nb_rate_ratio(dd, form)))
        have = d0.index.intersection(counts.index)
        lost = counts.loc[have].sum(axis=1) < cfg["rarefaction_depth"][site]
        tab = pd.crosstab(lost, d0.loc[have, "HL"]).reindex(index=[False, True], columns=["Low", "High"],
                                                             fill_value=0)
        fung.append(dict(site=site, model="Fisher exact: lost at rarefaction depth, High vs Low",
                         n=int(tab.values.sum()), p=stats.fisher_exact(tab.values)[1],
                         lost_high=int(tab.loc[True, "High"]), lost_low=int(tab.loc[True, "Low"])))
        for dep in cfg["fungal_depth_sensitivity"]:
            fa = processed(cfg, f"{site}_alpha_depth{dep}.csv")
            if fa.exists():
                dd = d0.join(pd.read_csv(fa, index_col=0), how="inner")
                c = correlate(dd["upf"], dd["chao1"], method="Spearman")
                fung.append(dict(site=site, model=f"rarefied Chao1 at {dep} reads (Spearman)", n=c["n"],
                                 RR=c["r"], p=c["p"]))

res = pd.DataFrame(rows)
res["q"] = bh(res["p"])
res.to_csv(out(cfg, "S3_alpha.csv"), index=False)

# ---------------------------------------------------------------- earlier dominant-genus profile
for site in ("gut", "oral"):
    col = f"fungal_genera_detected_{site}"
    if col in part:
        for sample in ("all51", "primary"):
            dd = analytic(part, sample).dropna(subset=[col])[["upf10", "age", "female", col]]
            dd = dd.rename(columns={col: "n_genera"})
            fung.append(dict(site=f"{site} dominant-genus profile ({sample})",
                             model="Poisson: genera detected ~ UPF + age + sex",
                             **poisson_rate_ratio(dd, "n_genera ~ upf10 + age + female")))
pd.DataFrame(fung).to_csv(out(cfg, "S3_fungal_richness.csv"), index=False)
print(res[["site", "index", "n", "method", "r", "p", "q", "Q_test", "Q_p"]].round(3).to_string(index=False))
print(pd.DataFrame(fung).round(4).to_string(index=False))
