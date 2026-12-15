"""Step 2: UPF intake vs diet, body composition, cardiometabolic, symptom and behavior outcomes.

For each family (diet 30, body composition 15, cardiometabolic 4, symptoms and behavior 12; BH within family):
  * correlation with continuous UPF % (Pearson if both variables pass Shapiro-Wilk, else Spearman; 95% CI)
  * OLS (HC3) per 10 percentage points: model 1 age + sex; model 2 + energy; model 3 + BMI
  * quartile omnibus test (ANOVA / Welch ANOVA / Kruskal-Wallis by the selection rule) with post hoc
    contrasts and compact letters; high (>= 50%) vs low test
Additional models quoted in the Results:
  * BMI per 10 pp in all completers and excluding BMI > 40 kg m-2
  * HbA1c: Jonckheere-Terpstra trend across quartiles, adjustment models, leave-one-out P range
    (correlation, and the age- and sex-adjusted slope)
  * GSRS constipation adjusted for BMI or fiber density

Outputs: results/S1_diet.csv, S2_body_composition.csv, S2_cardiometabolic.csv, S2_behavior.csv,
         S6_group_omnibus.csv (Supplementary Table 6), S6_group_posthoc.csv, 02_selected_models.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import config_arg, load_config, out, rng  # noqa: E402
from upf.data import QUARTILES, analytic, read_participants  # noqa: E402
from upf.stats import (bh, correlate, describe, group_test, jonckheere, leave_one_out_p, letters,  # noqa: E402
                       ols_hc3, two_group_test, zscore)

cfg = load_config(config_arg(sys.argv))
part = read_participants(cfg)
d = analytic(part, "primary")
FILES = {"diet": "S1_diet.csv", "body_composition": "S2_body_composition.csv",
         "cardiometabolic": "S2_cardiometabolic.csv", "behavior": "S2_behavior.csv"}

omni_rows, ph_rows = [], []
for fam, fname in FILES.items():
    rows = []
    for var in cfg[fam]:
        if d[var].notna().sum() < 5:
            continue
        r = correlate(d["upf"], d[var])
        m1 = ols_hc3(d, var, ["upf10", "age", "female"], "upf10")
        m2 = ols_hc3(d, var, ["upf10", "age", "female", "energy"], "upf10")
        m3 = ols_hc3(d, var, ["upf10", "age", "female", "BMI"], "upf10")
        hl = two_group_test(d[var], d["HL"], ["High", "Low"])
        gt = group_test(d[var], d["Q"], order=QUARTILES)
        normal = gt["test"] in ("ANOVA", "Welch ANOVA")
        let = letters(gt["posthoc"], QUARTILES) if gt["p"] < 0.05 else {q: "" for q in QUARTILES}
        row = dict(var=var, n=r["n"], All=describe(d[var], normal, 2))
        for q in QUARTILES:
            row[q] = describe(d.loc[d.Q == q, var], normal, 2) + (f" {let[q]}" if let[q] else "")
        row.update(Q_test=gt["test"], Q_p=gt["p"], method=r["method"], r=r["r"], r_lo=r["lo"], r_hi=r["hi"],
                   p=r["p"], M1_b=m1["b"], M1_lo=m1["lo"], M1_hi=m1["hi"], M1_p=m1["p"],
                   M2_b=m2["b"], M2_lo=m2["lo"], M2_hi=m2["hi"], M2_p=m2["p"], M3_b=m3["b"], M3_p=m3["p"],
                   HL_test=hl.get("test"), HL_p=hl.get("p"))
        rows.append(row)
        posthoc = gt.pop("posthoc")
        omni_rows.append(dict(family=fam, var=var, **{k: v for k, v in gt.items() if not k.startswith("Q")}))
        for prow in posthoc.itertuples():
            ph_rows.append(dict(family=fam, var=var, g1=prow.g1, g2=prow.g2, p_adj=prow.p_adj,
                                posthoc=gt["posthoc_name"], omnibus_p=gt["p"]))
    res = pd.DataFrame(rows)
    res["q"] = bh(res["p"])
    res.to_csv(out(cfg, fname), index=False)
    print(f"{fam}: {int((res.q < 0.05).sum())} of {len(res)} at q < 0.05")

omni = pd.DataFrame(omni_rows)
omni["statistic"] = [f"{s} = {v:.2f}" for s, v in zip(omni.stat_name, omni.stat)]
omni["df"] = [f"{a:.0f}, {b:.1f}" if t == "Welch ANOVA" else f"{a:.0f}, {b:.0f}" if t == "ANOVA" else f"{a:.0f}"
              for a, b, t in zip(omni.df1, omni.df2, omni.test)]
omni[["family", "var", "n", "test", "statistic", "df", "p", "levene_p", "es_type", "es"]].to_csv(
    out(cfg, "S6_group_omnibus.csv"), index=False)
pd.DataFrame(ph_rows).to_csv(out(cfg, "S6_group_posthoc.csv"), index=False)

# ------------------------------------------------------------------ models quoted in the Results
sel = []


def add(label, res, **kw):
    sel.append(dict(model=label, **{k: res.get(k) for k in ("b", "lo", "hi", "p", "n")}, **kw))


for s, lab in [("primary", "primary"), ("all51", "all completers"), ("no_bmi40", "BMI <= 40")]:
    dd = analytic(part, s)
    add(f"BMI per 10 pp | age, sex ({lab})", ols_hc3(dd, "BMI", ["upf10", "age", "female"], "upf10"))
add("BMI per 10 pp | age, sex, energy", ols_hc3(d, "BMI", ["upf10", "age", "female", "energy"], "upf10"))
add("Added sugars per 10 pp | age, sex, energy",
    ols_hc3(d, "Added sugars (%E)", ["upf10", "age", "female", "energy"], "upf10"))
d["fiber_z"] = zscore(d["Fiber"])
for lab, extra in [("", []), (", BMI", ["BMI"]), (", fiber density", ["fiber_z"])]:
    add(f"GSRS constipation per 10 pp | age, sex{lab}",
        ols_hc3(d, "GSRS constipation", ["upf10", "age", "female"] + extra, "upf10"))

h = d.dropna(subset=["HbA1c"])
jt = jonckheere(h["HbA1c"], h["Q"], QUARTILES, n_perm=20000, rng=rng(cfg, 2))
lo_p, hi_p = leave_one_out_p(h["upf"], h["HbA1c"])
hh = h.reset_index()
loo_m1 = [ols_hc3(hh.drop(i), "HbA1c", ["upf10", "age", "female"], "upf10")["p"] for i in hh.index]
for lab, terms in [("unadjusted", ["upf10"]), ("age, sex", ["upf10", "age", "female"]),
                   ("age, sex, BMI", ["upf10", "age", "female", "BMI"])]:
    add(f"HbA1c per 10 pp | {lab}", ols_hc3(h, "HbA1c", terms, "upf10"))
sel.append(dict(model="HbA1c Jonckheere-Terpstra (two-sided, 20,000 permutations)", p=jt["p"], n=jt["n"]))
sel.append(dict(model="HbA1c leave-one-out correlation P range", lo=lo_p, hi=hi_p, n=len(h)))
sel.append(dict(model="HbA1c leave-one-out P range, slope | age, sex", lo=min(loo_m1), hi=max(loo_m1), n=len(h)))
for q in QUARTILES:
    sel.append(dict(model=f"HbA1c mean {q}", b=h.loc[h.Q == q, "HbA1c"].mean(), n=int((h.Q == q).sum())))
pd.DataFrame(sel).to_csv(out(cfg, "02_selected_models.csv"), index=False)
print(pd.DataFrame(sel).round(4).to_string(index=False))
