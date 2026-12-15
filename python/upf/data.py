"""Participant data: loading, corrections, derived variables and analytic samples."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import processed

FAMILIES = ["diet", "body_composition", "cardiometabolic", "behavior"]
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]


def schofield_bmr_kcal(weight_kg, female) -> np.ndarray:
    """Schofield (1985) weight-only equations for adults aged 18-30 years (kcal/day)."""
    w = np.asarray(weight_kg, dtype=float)
    f = np.asarray(female, dtype=float)
    return np.where(f == 1, 14.818 * w + 486.6, 15.057 * w + 692.2)


def read_raw(cfg: dict) -> pd.DataFrame:
    f = Path(cfg["paths"]["metadata"])
    raw = pd.read_excel(f) if f.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(f)
    raw.columns = [str(c).strip() for c in raw.columns]
    code = cfg["missing_code"]
    raw = raw.replace([code, str(code)], np.nan)
    return raw.set_index(cfg["columns"]["id"].strip())


def apply_corrections(raw: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply data/corrections.csv. A row is applied only if its 'original' value (when given) matches."""
    f = Path(cfg["paths"]["corrections"])
    log = []
    if not f.exists():
        warnings.warn(f"{f} not found: no data corrections applied (see data/README.md)")
        return raw, pd.DataFrame(log)
    cor = pd.read_csv(f, dtype=str).fillna("")
    raw = raw.copy()
    for _, r in cor.iterrows():
        pid, col = r["participant"], r["column"].strip()
        if pid not in raw.index or col not in raw.columns:
            log.append(dict(participant=pid, column=col, status="not found"))
            continue
        cur = raw.at[pid, col]
        if r["original"] != "" and not np.isclose(float(cur), float(r["original"]), atol=0.01):
            warnings.warn(f"correction for {pid}/{col} skipped: file has {cur}, expected {r['original']}")
            log.append(dict(participant=pid, column=col, status="original mismatch", value=cur))
            continue
        new = np.nan if r["corrected"] == "" else float(r["corrected"])
        raw.at[pid, col] = new
        log.append(dict(participant=pid, column=col, status="applied", original=cur, corrected=new,
                        reason=r["reason"]))
    return raw, pd.DataFrame(log)


def mean_valid(raw: pd.DataFrame, cols: list[str], minimum: float | None) -> pd.Series:
    x = raw[cols].astype(float)
    if minimum is not None:
        x = x.where(x >= minimum)
    return x.mean(axis=1)


def derive(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Derived diet densities, body-composition indices and averaged blood pressure."""
    s = cfg["diet_source"]
    k = raw[s["energy"]].astype(float)
    per1000 = lambda col: raw[col].astype(float) / k * 1000          # noqa: E731
    d = pd.DataFrame(index=raw.index)
    d["energy_kcal"] = k
    d["protein_pctE"] = raw[s["protein_g"]] * 4 / k * 100
    d["fat_pctE"] = raw[s["fat_g"]] * 9 / k * 100
    d["carb_pctE"] = raw[s["carb_g"]] * 4 / k * 100
    d["satfat_pctE"] = raw[s["satfat_g"]] * 9 / k * 100
    d["added_sugars_pctE"] = raw[s["added_sugars_tsp"]] * cfg["added_sugar_g_per_tsp"] * 4 / k * 100
    d["total_sugars_d"] = per1000(s["total_sugars_g"])
    for name, key in [("fiber_d", "fiber_g"), ("calcium_d", "calcium_mg"), ("iron_d", "iron_mg"),
                      ("magnesium_d", "magnesium_mg"), ("phosphorus_d", "phosphorus_mg"),
                      ("potassium_d", "potassium_mg"), ("sodium_d", "sodium_mg"), ("zinc_d", "zinc_mg"),
                      ("vitamin_c_d", "vitamin_c_mg"), ("folate_d", "folate_ug"),
                      ("vitamin_b12_d", "vitamin_b12_ug"), ("vitamin_d_d", "vitamin_d_ug"),
                      ("choline_d", "choline_mg"), ("fruits_d", "fruits_cup"), ("vegetables_d", "vegetables_cup"),
                      ("legumes_d", "legumes_cup"), ("whole_grains_d", "whole_grains_oz"),
                      ("refined_grains_d", "refined_grains_oz"), ("dairy_d", "dairy_cup"),
                      ("protein_foods_d", "protein_foods_oz"), ("cured_meat_d", "cured_meat_oz"),
                      ("oils_d", "oils_g")]:
        d[name] = per1000(s[key])
    d["hei"] = raw[s["hei"]].astype(float)

    c = cfg["columns"]
    ht_m = raw[c["height_cm"]].astype(float) / 100
    w = raw[c["weight_kg"]].astype(float)
    bf = raw["BF%"].astype(float)
    d["fmi"] = bf / 100 * w / ht_m ** 2
    d["ffm_pct"] = 100 - bf
    d["ffmi"] = raw["FFM (kg)"].astype(float) / ht_m ** 2
    wh = cfg["waist_hip"]
    d["whr"] = raw[wh["waist"]].astype(float) / raw[wh["hip"]].astype(float)
    d["whtr"] = raw[wh["waist"]].astype(float) / raw[c["height_cm"]].astype(float)

    lim = cfg["reading_limits"]
    bp = cfg["bp_readings"]
    d["sbp"] = mean_valid(raw, bp["sbp"], lim["sbp_min"])
    d["dbp"] = mean_valid(raw, bp["dbp"], None)
    d["hr"] = mean_valid(raw, bp["hr"], lim["hr_min"])
    return d


def load_participants(cfg: dict) -> pd.DataFrame:
    """All completers with corrections applied, derived variables, analytic-sample flags and
    display-name columns for every variable family."""
    c = cfg["columns"]
    raw = read_raw(cfg)
    raw, log = apply_corrections(raw, cfg)
    if len(log):
        log.to_csv(processed(cfg, "corrections_log.csv"), index=False)
    der = derive(raw, cfg)
    src = pd.concat([raw, der.drop(columns=[x for x in der if x in raw])], axis=1)

    df = pd.DataFrame(index=raw.index)
    df.index.name = "id"
    df["upf"] = raw[c["upf_pct"]].astype(float)
    df["upf10"] = df["upf"] / 10
    df["age"] = raw[c["age"].strip()].astype(float) if c["age"].strip() in raw else raw[c["age"]].astype(float)
    df["female"] = raw[c["female"]].astype(float)
    df["energy"] = raw[c["energy"]].astype(float)
    df["weight"] = raw[c["weight_kg"]].astype(float)
    df["height"] = raw[c["height_cm"]].astype(float)

    q1, q2, q3 = cfg["quartile_cutpoints"]
    df["Q"] = pd.cut(df["upf"], [-np.inf, q1, q2, q3, np.inf], right=False, labels=QUARTILES).astype("object")
    df["HL"] = np.where(df["upf"] >= cfg["high_low_cut"], "High", "Low")

    lo_f, hi_f = cfg["implausible_energy"]["female"]
    lo_m, hi_m = cfg["implausible_energy"]["male"]
    e = df["energy"]
    df["implausible_energy"] = np.where(df["female"] == 1, (e < lo_f) | (e > hi_f), (e < lo_m) | (e > hi_m)) | e.isna()

    df["EI_BMR"] = df["energy"] / schofield_bmr_kcal(df["weight"], df["female"])
    g = cfg["goldberg"]
    df["goldberg_plausible"] = df["EI_BMR"].between(g["lower"], g["upper"])

    for fam in FAMILIES:
        for name, col in cfg[fam].items():
            df[name] = pd.to_numeric(src[col], errors="coerce")
    df["bmi_gt40"] = df["BMI"] > cfg["bmi_flag"]
    df["UPF%"] = df["upf"]
    df["Age"] = df["age"]

    df["s_all"] = True
    df["s_primary"] = ~df["implausible_energy"]
    df["s_goldberg"] = df["goldberg_plausible"]
    df["s_no_bmi40"] = df["s_primary"] & ~df["bmi_gt40"]

    for label, spec in cfg["table1_categorical"].items():
        df[f"cat:{label}"] = raw[spec["column"]]
    for label, col in cfg["ordinal_lifestyle"].items():
        df[f"ord:{label}"] = raw[col].astype(float)

    runs = Path(cfg["paths"]["sequencing_runs"])
    if runs.exists():
        r = pd.read_csv(runs).pivot(index="participant", columns="site", values="run")
        for site in r.columns:
            df[f"run_{site}"] = r[site].reindex(df.index)

    prof = cfg.get("fungal_genus_profile", {})
    for site in ("gut", "oral"):
        cols = [x for x in prof.get(site, []) if x in raw.columns]
        if cols:
            ra = raw[cols].astype(float)
            n = (ra > 0).sum(axis=1).astype(float)
            if prof.get("zero_sum_is_missing", True):
                n[ra.sum(axis=1) <= 0] = np.nan
            df[f"fungal_genera_detected_{site}"] = n
    return df


def fungal_profile(cfg: dict, site: str) -> pd.DataFrame:
    """Relative abundances of the earlier dominant-genus fungal profile (participants with a profile)."""
    raw = read_raw(cfg)
    cols = [x for x in cfg["fungal_genus_profile"][site] if x in raw.columns]
    ra = raw[cols].astype(float)
    ra = ra.loc[ra.sum(axis=1) > 0]
    ra.columns = [re.sub(r"_Oral$", "", x).replace("_gen_Incertae_sedis", " (incertae sedis)") for x in cols]
    return ra


SAMPLES = {"primary": "s_primary", "all51": "s_all", "goldberg": "s_goldberg", "no_bmi40": "s_no_bmi40"}


def analytic(df: pd.DataFrame, sample: str = "primary") -> pd.DataFrame:
    return df.loc[df[SAMPLES[sample]].astype(bool)].copy()


def save_participants(cfg: dict, df: pd.DataFrame) -> None:
    df.to_pickle(processed(cfg, "participants.pkl"))
    df.to_csv(processed(cfg, "participants.csv"))


def read_participants(cfg: dict) -> pd.DataFrame:
    return pd.read_pickle(processed(cfg, "participants.pkl"))


def group_column(df: pd.DataFrame, ids, cfg: dict) -> str:
    """Prespecified rule: quartiles unless any quartile has fewer than min_quartile_n participants."""
    counts = df.loc[df.index.intersection(ids), "Q"].value_counts()
    small = any(counts.get(q, 0) < cfg["min_quartile_n"] for q in QUARTILES)
    return "HL" if small else "Q"


def participant_id(sample_id: str, cfg: dict) -> str | None:
    m = re.match(cfg["columns"]["sample_id_pattern"], str(sample_id).replace("UFP", "UPF"))
    return m.group(1) if m else None
