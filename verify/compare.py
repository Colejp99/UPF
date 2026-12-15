"""Compare reproduced results with the values printed in the manuscript and Supplementary Information.

Usage: python verify/compare.py [config.yaml]
Writes results/verification.csv and prints one line per value. 'deterministic' values should agree to
rounding; 'monte_carlo' values (rarefaction, permutation P values, cross-validation) agree within
Monte Carlo error, so a wider tolerance applies.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from upf.config import config_arg, load_config, out  # noqa: E402

cfg = load_config(config_arg(sys.argv))
pub = pd.read_csv(Path(__file__).with_name("published_values.csv"))
rows = []
for r in pub.itertuples():
    f = out(cfg, r.file)
    status, val = "not run", np.nan
    if f.exists():
        t = pd.read_csv(f).reset_index()
        try:
            hit = t.query(r.query, engine="python")
            val = float(hit[r.column].iloc[0]) if len(hit) else np.nan
            status = "missing row" if not len(hit) else ("match" if abs(val - r.published) <= r.tolerance else "DIFFERS")
        except Exception as e:                    # noqa: BLE001
            status = f"error: {e}"
    rows.append(dict(id=r.id, description=r.description, published=r.published, reproduced=val,
                     difference=val - r.published, status=status, kind=r.kind))
res = pd.DataFrame(rows)
res.to_csv(out(cfg, "verification.csv"), index=False)
pd.set_option("display.width", 200)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
print(res.status.value_counts().to_string())
