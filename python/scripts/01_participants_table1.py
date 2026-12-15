"""Step 1: analytic samples, participant characteristics (Table 1) and lifestyle correlates of UPF intake.

Outputs
  data/processed/participants.pkl|csv  participant-level analysis file (all completers, with flags)
  data/processed/corrections_log.csv   corrections applied from data/corrections.csv
  results/01_analytic_samples.csv      n per analytic sample and excluded IDs
  results/Table1.csv                   characteristics by UPF quartile (primary sample)
  results/Table1_tests.csv             omnibus tests (continuous and Fisher-Freeman-Halton)
  results/01_lifestyle.csv             Spearman correlations of UPF intake with fast-food and cooking
                                       frequency and Pearson/Spearman with energy intake
  results/01_cohort_summary.csv        sex, age, BMI and UPF summaries quoted in the Results
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import config_arg, load_config, out  # noqa: E402
from upf.data import QUARTILES, SAMPLES, analytic, load_participants, save_participants  # noqa: E402
from upf.stats import correlate, describe, fisher_rxc, group_test, holm, letters  # noqa: E402

cfg = load_config(config_arg(sys.argv))
df = load_participants(cfg)
save_participants(cfg, df)

rows = [dict(sample=name, n=int(df[col].sum()), excluded=";".join(df.index[~df[col].astype(bool)]))
        for name, col in SAMPLES.items()]
pd.DataFrame(rows).to_csv(out(cfg, "01_analytic_samples.csv"), index=False)
print(pd.DataFrame(rows)[["sample", "n"]].to_string(index=False))

d = analytic(df, "primary")
summary = dict(n=len(d), female=int(d.female.sum()), female_pct=100 * d.female.mean(),
               age_mean=d.age.mean(), age_sd=d.age.std(), bmi_mean=d.BMI.mean(), bmi_sd=d.BMI.std(),
               upf_median=d.upf.median(), upf_min=d.upf.min(), upf_max=d.upf.max(),
               n_bmi_gt40=int(d.bmi_gt40.sum()), **{f"n_{q}": int((d.Q == q).sum()) for q in QUARTILES},
               n_high=int((d.HL == "High").sum()), n_low=int((d.HL == "Low").sum()))
pd.DataFrame([summary]).to_csv(out(cfg, "01_cohort_summary.csv"), index=False)

# ------------------------------------------------------------------ continuous rows
t1, tests = [], []
cont = {"UPF, % of energy": "upf", "Age, years": "age", "BMI, kg m-2": "BMI",
        "Energy intake, kcal per day": "energy", "Physical activity, MET-min per week": "MET-min/wk"}
for label, col in cont.items():
    gt = group_test(d[col], d["Q"], order=QUARTILES)
    normal = gt["test"] in ("ANOVA", "Welch ANOVA")
    let = letters(gt["posthoc"], QUARTILES) if gt["p"] < 0.05 else {q: "" for q in QUARTILES}
    row = {"Characteristic": label, "All": describe(d[col], normal)}
    for q in QUARTILES:
        row[q] = describe(d.loc[d.Q == q, col], normal) + (f" [{let[q].upper()}]" if let[q] else "")
    row["P"] = gt["p"]
    t1.append(row)
    tests.append(dict(variable=label, test=gt["test"], stat=gt["stat"], df1=gt["df1"], df2=gt["df2"],
                      p=gt["p"], n=gt["n"]))

# ------------------------------------------------------------------ categorical rows
for label, spec in cfg["table1_categorical"].items():
    raw = d[f"cat:{label}"]
    tab = pd.crosstab(raw, d["Q"]).reindex(columns=QUARTILES, fill_value=0)
    p = fisher_rxc(tab)                                   # original questionnaire codes
    disp_map = {code: lab for lab, codes in spec["display"].items() for code in codes}
    disp = raw.map(disp_map)
    tab_disp = pd.crosstab(disp, d["Q"]).reindex(index=list(spec["display"]), columns=QUARTILES, fill_value=0)
    p_disp = fisher_rxc(tab_disp)                         # displayed categories (reported for transparency)
    let = {q: "" for q in QUARTILES}
    if p < 0.05:
        pr = pd.DataFrame([dict(g1=a, g2=b, p=fisher_rxc(tab[[a, b]])) for a, b in combinations(QUARTILES, 2)])
        pr["p_adj"] = holm(pr["p"])
        pr.to_csv(out(cfg, f"Table1_pairs_{spec['column']}.csv"), index=False)
        let = letters(pr, QUARTILES)
    t1.append({"Characteristic": label, **{q: let[q].upper() for q in QUARTILES}, "P": p})
    tests.append(dict(variable=label, test="Fisher-Freeman-Halton (original codes)", p=p, n=len(raw.dropna()),
                      p_displayed_categories=p_disp, unmapped_codes=";".join(map(str, sorted(
                          set(raw.dropna().unique()) - set(disp_map))))))
    for lev, r in tab_disp.iterrows():
        row = {"Characteristic": f"   {lev}", "All": f"{r.sum()} ({100 * r.sum() / len(d):.0f})"}
        for q in QUARTILES:
            nq = int((d.Q == q).sum())
            row[q] = f"{r[q]} ({100 * r[q] / nq:.0f})"
        t1.append(row)
t1.append({"Characteristic": "Female, n (%)", "All": f"{int(d.female.sum())} ({100 * d.female.mean():.0f})",
           **{q: f"{int(d.loc[d.Q == q, 'female'].sum())} ({100 * d.loc[d.Q == q, 'female'].mean():.0f})"
              for q in QUARTILES},
           "P": fisher_rxc(pd.crosstab(d["female"], d["Q"]))})
pd.DataFrame(t1).to_csv(out(cfg, "Table1.csv"), index=False)
pd.DataFrame(tests).to_csv(out(cfg, "Table1_tests.csv"), index=False)

# ------------------------------------------------------------------ lifestyle correlates
life = []
for label, _ in cfg["ordinal_lifestyle"].items():
    c = correlate(d["upf"], d[f"ord:{label}"], method="Spearman")
    life.append(dict(variable=label, **c))
c = correlate(d["upf"], d["energy"])
life.append(dict(variable="Energy intake", **c))
pd.DataFrame(life).to_csv(out(cfg, "01_lifestyle.csv"), index=False)
print(pd.DataFrame(tests)[["variable", "test", "p"]].to_string(index=False))
print(pd.DataFrame(life)[["variable", "method", "r", "p"]].to_string(index=False))
