"""Untargeted fecal metabolome: reading the feature export and preprocessing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_feature_export(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the MetaboScape/SCiLS feature export (one row per feature).

    Returns (intensities: samples x features, blanks: features x blank columns, annotation: features x fields).
    Sample columns start with metabolome.sample_prefix and are mapped to participant IDs (UFP001 -> UPF001).
    """
    m = cfg["metabolome"]
    f = Path(cfg["paths"]["metabolome"])
    raw = pd.read_excel(f) if f.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(f)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw.index = [f"F{i + 1:05d}" for i in range(len(raw))]
    raw.index.name = "feature"
    scols = [c for c in raw.columns if c.startswith(m["sample_prefix"])]
    X = raw[scols].apply(pd.to_numeric, errors="coerce").fillna(0).T
    X.index = [c.replace(m["sample_prefix"], "UPF") for c in scols]
    blanks = raw[m["blank_columns"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    ann_cols = [m["mz_column"], m["name_column"], m["formula_column"], m["ion_column"]]
    ann = raw[[c for c in ann_cols if c in raw.columns]].rename(columns={
        m["mz_column"]: "mz", m["name_column"]: "name", m["formula_column"]: "formula", m["ion_column"]: "ion"})
    extra = [c for c in raw.columns if c not in scols and c not in m["blank_columns"] and c not in ann_cols]
    return X, blanks, ann.join(raw[extra])


def feature_filter(X: pd.DataFrame, blanks: pd.DataFrame, samples: list[str], blank_fold: float,
                   min_detection: float) -> pd.Series:
    """Keep features detected in >= min_detection of `samples` whose median intensity in those samples is
    >= blank_fold x the larger of the blank signals."""
    S = X.loc[samples]
    blank_max = blanks.max(axis=1)
    return (S.median() >= blank_fold * blank_max) & ((S > 0).mean() >= min_detection)


def normalize(X: pd.DataFrame) -> pd.DataFrame:
    """Total-ion-current normalization, probabilistic quotient normalization (median reference spectrum),
    half-minimum imputation per feature, log2 transformation and autoscaling (unit variance)."""
    x = X.div(X.sum(axis=1), axis=0) * X.sum(axis=1).median()
    ref = x.replace(0, np.nan).median()
    quot = x.replace(0, np.nan).div(ref, axis=1).median(axis=1)
    x = x.div(quot, axis=0)
    half_min = x.replace(0, np.nan).min() / 2
    x = x.mask(x <= 0).fillna(half_min)
    x = np.log2(x)
    return (x - x.mean()) / x.std(ddof=1)
