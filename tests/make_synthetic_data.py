"""Write a synthetic data set with the structure of the study inputs, plus a test configuration with
reduced iteration and permutation counts. No participant data are used.

Usage: python tests/make_synthetic_data.py OUTDIR
Then:  bash run_all.sh OUTDIR/config_test.yaml
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic").resolve()
(out / "qiime2_exports").mkdir(parents=True, exist_ok=True)
(out / "metabolomics").mkdir(exist_ok=True)
rng = np.random.default_rng(7)
cfg = yaml.safe_load(open(REPO / "config" / "config.yaml"))
N = 51
ids = [f"UPF{i:03d}" for i in range(1, N + 1)]
upf = rng.uniform(13, 85, N)
female = rng.binomial(1, 0.66, N)
age = rng.integers(18, 31, N)
energy = rng.normal(2300, 600, N).clip(900, 4000)
energy[:3] = [450, 5200, 700]                                  # three implausible reports
female[:3] = [1, 0, 0]
height = np.where(female == 1, rng.normal(163, 6, N), rng.normal(177, 7, N))
bmi = (22 + 0.08 * (upf - 50) + rng.normal(0, 3.5, N)).clip(17, 45)
weight = bmi * (height / 100) ** 2
m = pd.DataFrame({"Subject ID": ids, "%UPF_3DAY": upf, "Age": age, "Gender (M=0, F=1)": female,
                  "KCAL_3DAY": energy, "Height": height, "Weight (kg)": weight, "BMI": bmi})
k = energy / 1000
dens = {"PROT_3DAY": 45, "TFAT_3DAY": 43, "CARB_3DAY": 108, "SFAT_3DAY": 14, "ADD_SUGARS_3DAY": 6,
        "SUGR_3DAY": 44, "FIBE_3DAY": 9, "CALC_3DAY": 420, "IRON_3DAY": 6.4, "MAGN_3DAY": 155, "PHOS_3DAY": 680,
        "POTA_3DAY": 1220, "SODI_3DAY": 1600, "ZINC_3DAY": 5.2, "VC_3DAY": 36, "FOLA_3DAY": 166, "FDFE_3DAY": 210,
        "VB12_3DAY": 2.2, "VITD_3DAY": 2.1, "CHOLN_3DAY": 188, "F_TOTAL_3DAY": 0.3, "V_TOTAL_3DAY": 0.76,
        "V_LEGUMES_3DAY": 0.05, "G_WHOLE_3DAY": 0.4, "G_REFINED_3DAY": 2.3, "D_TOTAL_3DAY": 0.73,
        "PF_TOTAL_3DAY": 3.3, "PF_CUREDMEAT_3DAY": 0.3, "OILS_3DAY": 14}
for col, mu in dens.items():
    slope = -0.006 if col in ("POTA_3DAY", "MAGN_3DAY", "FIBE_3DAY", "V_TOTAL_3DAY") else 0.0
    m[col] = mu * k * np.exp(slope * (upf - 50) + rng.normal(0, 0.25, N))
m["HEI"] = (57 - 0.15 * (upf - 50) + rng.normal(0, 11, N)).clip(20, 95)
bf = (20 + 0.1 * (upf - 50) + rng.normal(0, 8, N)).clip(4, 45)
m["BF%"] = bf
m["FFM (kg)"] = weight * (1 - bf / 100)
m["FFM%"] = 100 - bf
m["ECF (L)"] = 0.3 * m["FFM (kg)"]
m["ICF (L)"] = 0.43 * m["FFM (kg)"]
m["TBW (L)"] = m["ECF (L)"] + m["ICF (L)"]
m["TBW%"] = m["TBW (L)"] / weight * 100
m["ECF %"] = m["ECF (L)"] / m["TBW (L)"] * 100
m["ICF %"] = m["ICF (L)"] / m["TBW (L)"] * 100
m["WaistAVG"] = 60 + 0.6 * bmi + rng.normal(0, 4, N)
m["HipAVG"] = 75 + 1.0 * bmi + rng.normal(0, 4, N)
for i in (1, 2, 3):
    m[f"SBP{i}"] = rng.normal(118, 11, N).round()
    m[f"DBP{i}" if i < 3 else "DB3"] = rng.normal(72, 9, N).round()
    m[f"HR{i}"] = rng.normal(72, 12, N).round()
m["A1C"] = (5.2 + 0.004 * (upf - 50) + rng.normal(0, 0.25, N)).round(1)
for col in ["GSRS_Reflux", "GSRS_AbdPain", "GSRS_Indigestion", "GSRS_Diarrhea", "GSRS_Constipation"]:
    m[col] = (1 + rng.gamma(1.0, 0.5, N)).round(2).clip(1, 7)
m["GSRS Avg Score"] = m[["GSRS_Reflux", "GSRS_AbdPain", "GSRS_Indigestion", "GSRS_Diarrhea",
                         "GSRS_Constipation"]].mean(axis=1)
m["GDST Score"] = rng.normal(49, 11, N).round()
m["GAD Score"] = rng.poisson(3, N)
m["PSS Score"] = rng.poisson(13, N)
m["PSQI Score"] = rng.poisson(5, N)
m["MET_Min"] = rng.gamma(2, 1700, N).round()
m["WHO_ORAL"] = rng.normal(180, 14, N).round()
m["Race"] = rng.choice([1, 2, 4, 5, 10, 15], N)
m["Education"] = rng.choice([1, 2, 3, 4, 5], N, p=[0.03, 0.65, 0.12, 0.15, 0.05])
m["FoodSecurity"] = rng.choice([1, 2, 3, 4], N, p=[0.85, 0.07, 0.05, 0.03])
m["CookHome"] = rng.choice([1, 2, 3, 4], N)
m["FastFood"] = rng.choice([1, 2, 3, 4], N)
for site in ("gut", "oral"):
    for g in cfg["fungal_genus_profile"][site]:
        m[g] = rng.binomial(1, 0.35, N) * rng.uniform(0, 0.2, N)
miss = rng.choice(N, 5, replace=False)
m.loc[miss, ["A1C"] + [c for c in m if c.startswith("GSRS") or c in ("GDST Score", "GAD Score", "PSS Score",
                                                                     "PSQI Score", "MET_Min", "WHO_ORAL")]] = 999
m.to_csv(out / "metadata.csv", index=False)
pd.DataFrame(columns=["participant", "column", "original", "corrected", "reason"]).to_csv(
    out / "corrections.csv", index=False)

# ------------------------------------------------------------------ amplicon tables
PHYLA = ["Bacillota", "Bacteroidota", "Actinomycetota", "Pseudomonadota", "Fusobacteriota"]
bases = np.array(list("ACGT"))
shared = ["".join(rng.choice(bases, 253)) for _ in range(40)]


def write_site(site, n_asv, depth_mu, n_samples_missing, fungal=False):
    ids_s = [i for i in ids if i not in ids[3:3 + n_samples_missing]]
    seqs = shared[:20] + ["".join(rng.choice(bases, 253)) for _ in range(n_asv - 20)] if not fungal else \
        ["".join(rng.choice(bases, int(rng.integers(180, 320)))) for _ in range(n_asv)]
    import hashlib
    asv = [hashlib.md5(s.encode()).hexdigest() for s in seqs]
    ab = rng.lognormal(0, 2, n_asv)
    up = pd.Series(upf, index=ids)
    counts = []
    for sid in ids_s:
        p = ab * rng.lognormal(0, 1, n_asv) * (rng.random(n_asv) < (0.6 if not fungal else 0.15))
        if fungal:
            p = p * (rng.random(n_asv) < np.clip(1.2 - up[sid] / 80, 0.2, 1))
        p = p / p.sum()
        depth = int(rng.lognormal(np.log(depth_mu), 0.4 if not fungal else 1.3))
        counts.append(rng.multinomial(depth, p))
    suffix = cfg["site_suffix"][site]
    t = pd.DataFrame(np.array(counts).T, index=asv, columns=[f"{s}{suffix}" for s in ids_s])
    with open(out / "qiime2_exports" / f"{site}_table.tsv", "w") as fh:
        fh.write("# Constructed from biom file\n#OTU ID\t" + "\t".join(t.columns) + "\n")
        t.to_csv(fh, sep="\t", header=False)
    with open(out / "qiime2_exports" / f"{site}_rep_seqs.fasta", "w") as fh:
        for a, s in zip(asv, seqs):
            fh.write(f">{a}\n{s}\n")
    if not fungal:
        n_gen = 60
        gen = [f"Genus{j:02d}" for j in range(n_gen)]
        tax = []
        for j, a in enumerate(asv):
            g = j % n_gen
            ph = PHYLA[g % len(PHYLA)]
            name = f"g__{gen[g]}" if g % 9 else "g__"
            tax.append(f"d__Bacteria; p__{ph}; c__Class{g % 7}; o__Order{g % 11}; f__Family{g % 13}; {name}")
        tax[-1] = "d__Bacteria; p__Cyanobacteria; c__Cyanobacteriia; o__Chloroplast; f__x; g__x"
        pd.DataFrame({"Feature ID": asv, "Taxon": tax, "Confidence": 0.95}).to_csv(
            out / "qiime2_exports" / f"{site}_taxonomy.tsv", sep="\t", index=False)
        # random rooted binary tree
        nodes = [f"{a}:{rng.uniform(0.01, 0.2):.4f}" for a in asv]
        while len(nodes) > 1:
            i, j = sorted(rng.choice(len(nodes), 2, replace=False))
            b, a_ = nodes.pop(j), nodes.pop(i)
            nodes.append(f"({a_},{b}):{rng.uniform(0.01, 0.2):.4f}")
        (out / "qiime2_exports" / f"{site}_rooted_tree.nwk").write_text(nodes[0].rsplit(":", 1)[0] + ";\n")
    return ids_s


write_site("gut16S", 400, 52000, 4)
write_site("oral16S", 300, 45000, 1)
write_site("gutITS", 150, 8000, 4, fungal=True)
write_site("oralITS", 150, 5000, 1, fungal=True)
pd.DataFrame([dict(participant=i, site=s, run=1 + int(rng.random() < 0.3)) for i in ids
              for s in ("gutITS", "oralITS")]).to_csv(out / "sequencing_runs.csv", index=False)

# ------------------------------------------------------------------ metabolome export
F = 600
mz = np.sort(rng.uniform(100, 800, F)).round(4)
names = np.where(rng.random(F) < 0.25, [f"Compound {i}" for i in range(F)], None)
met = pd.DataFrame({"m/z": mz, "1/K0 [V·s/cm²]": rng.uniform(0.6, 1.4, F), "CCS [Å²]": rng.uniform(140, 260, F),
                    "Name": names, "DHB MATRIX": rng.exponential(0.2, F), "METHANOL SOLVENT CONTROL": rng.exponential(0.1, F)})
for i in ids[3:48]:
    met[i.replace("UPF", "UFP")] = rng.lognormal(1, 1, F) * (rng.random(F) < 0.8)
met["Formula"] = np.where(names == None, None, "C10H12O4")  # noqa: E711
met["Ion Notation"] = np.where(names == None, None, "[M+H]+")  # noqa: E711
met.to_csv(out / "metabolomics" / "export.csv", index=False)

# ------------------------------------------------------------------ test configuration
cfg["root"] = str(out)
cfg["paths"].update(metadata=str(out / "metadata.csv"), corrections=str(out / "corrections.csv"),
                    sequencing_runs=str(out / "sequencing_runs.csv"), qiime_exports=str(out / "qiime2_exports"),
                    metabolome=str(out / "metabolomics" / "export.csv"), processed=str(out / "processed"),
                    results=str(out / "results"), figures=str(out / "figures"))
cfg["rarefaction_iterations"] = 5
cfg["permutations_permanova"] = 99
cfg["permutations_metabolome"] = 99
cfg["permutations_screen"] = 99
cfg["prediction"].update(repeats=2, permutations=9, permutations_rf=4)
cfg["feast"].update(em_iterations=50, null_runs=2)
cfg["oral_apriori_genera"] = {"caries": ["Genus01", "Genus02"], "periodontal": ["Genus03", "Genus04"],
                              "health": ["Genus05", "Genus06"]}
yaml.safe_dump(cfg, open(out / "config_test.yaml", "w"), sort_keys=False, allow_unicode=True)
print(f"synthetic data and config written to {out}")
