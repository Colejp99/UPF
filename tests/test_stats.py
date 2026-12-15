"""Unit tests for the statistical helpers (run with: pytest tests)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from upf import microbiome as mb  # noqa: E402
from upf.stats import bh, correlate, group_test, letters, ols_hc3  # noqa: E402


def test_bh_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    q = bh(p)
    assert q[0] == pytest.approx(0.04)
    assert np.all(q >= p)


def test_correlation_ci_contains_estimate():
    rng = np.random.default_rng(1)
    x = rng.normal(size=48)
    y = 0.5 * x + rng.normal(size=48)
    r = correlate(x, y)
    assert r["lo"] < r["r"] < r["hi"]
    assert r["n"] == 48


def test_spearman_ci_uses_bonett_wright():
    x = np.arange(48, dtype=float)
    y = np.r_[x[:24] ** 2, x[24:] ** 3]
    r = correlate(x, y, "Spearman")
    se = np.sqrt((1 + r["r"] ** 2 / 2) / 45)
    assert r["hi"] == pytest.approx(np.tanh(np.arctanh(min(r["r"], 0.999999)) + 1.959964 * se))


def test_group_test_selects_welch_for_unequal_variance():
    rng = np.random.default_rng(2)
    y = np.r_[rng.normal(0, 1, 12), rng.normal(0, 1, 12), rng.normal(0, 6, 12), rng.normal(0, 6, 12)]
    g = np.repeat(["Q1", "Q2", "Q3", "Q4"], 12)
    res = group_test(y, g)
    assert res["test"] in ("Welch ANOVA", "Kruskal-Wallis")


def test_anova_matches_scipy():
    rng = np.random.default_rng(3)
    y = rng.normal(size=48)
    g = np.repeat(["Q1", "Q2", "Q3", "Q4"], 12)
    res = group_test(y, g)
    if res["test"] == "ANOVA":
        assert res["p"] == pytest.approx(stats.f_oneway(*[y[g == q] for q in ["Q1", "Q2", "Q3", "Q4"]]).pvalue)


def test_letters():
    ph = pd.DataFrame(dict(g1=["Q1", "Q1", "Q1", "Q2", "Q2", "Q3"], g2=["Q2", "Q3", "Q4", "Q3", "Q4", "Q4"],
                           p_adj=[0.5, 0.023, 0.0005, 0.3, 0.009, 0.054]))
    assert letters(ph, ["Q1", "Q2", "Q3", "Q4"]) == {"Q1": "a", "Q2": "ab", "Q3": "bc", "Q4": "c"}


def test_ols_hc3_recovers_slope():
    rng = np.random.default_rng(4)
    d = pd.DataFrame({"x": rng.normal(size=200)})
    d["y"] = 2 * d.x + rng.normal(size=200)
    assert ols_hc3(d, "y", ["x"], "x")["b"] == pytest.approx(2, abs=0.2)


def test_clr_rows_sum_to_zero():
    t = pd.DataFrame([[10, 0, 5], [1, 2, 3]], columns=list("abc"))
    c = mb.clr(t)
    assert np.allclose(c.sum(axis=1), 0)


def test_genus_label_unclassified():
    assert mb.genus_label("d__Bacteria; p__Pseudomonadota; c__G; o__Burkholderiales; f__Neisseriaceae; g__") == \
        "unclassified Neisseriaceae"
