"""Step 15: Supplementary Figs. 2-11 (vector PDF and 600-dpi PNG in figures/).

Supplementary Fig. 1 (participant flow) and Supplementary Fig. 12 (overview, BioRender) are drawn by hand.
Figures whose inputs are missing are skipped with a message.
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import leaves_list, linkage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf import plotting as pl  # noqa: E402
from upf.config import config_arg, fig_path, load_config, out, processed  # noqa: E402
from upf.data import QUARTILES, analytic, fungal_profile, read_participants  # noqa: E402

warnings.filterwarnings("ignore")
cfg = load_config(config_arg(sys.argv))
pl.setup()
part = read_participants(cfg)
d = analytic(part, "primary")
SITE_LAB = {"gut16S": "Gut bacteria", "oral16S": "Oral bacteria", "gutITS": "Gut fungi", "oralITS": "Oral fungi"}


def res(name):
    f = out(cfg, name)
    return pd.read_csv(f) if f.exists() else None


def need(*names):
    missing = [n for n in names if not (out(cfg, n).exists() or processed(cfg, n).exists())]
    if missing:
        print(f"  skipped: missing {', '.join(missing)}")
    return not missing


# ============================================================== Supplementary Fig. 2
def sfig2():
    if not need("12_robustness.csv", "12_robustness_permanova.csv"):
        return
    r = res("12_robustness.csv")
    pm = res("12_robustness_permanova.csv")
    scen = list(r.scenario.unique())
    cols = dict(zip(scen, ["#222222", "#E07A5F", "#3C78B4", "#8C8C8C"]))
    fig, axes = plt.subplots(1, 4, figsize=(pl.FULL_WIDTH, 75 * pl.MM), gridspec_kw=dict(width_ratios=[2.2, 1, 1, 1]))
    corr = r[r.method.isin(["r", "ρ"])]
    outs = list(corr.outcome.unique())
    for k, s in enumerate(scen):
        c = corr[corr.scenario == s].set_index("outcome").reindex(outs)
        y = np.arange(len(outs))[::-1] + (1.5 - k) * 0.17
        axes[0].errorbar(c.est, y, xerr=[c.est - c.lo, c.hi - c.est], fmt="o", ms=2.5, color=cols[s], lw=0.6,
                         label=s)
    axes[0].set_yticks(np.arange(len(outs))[::-1])
    axes[0].set_yticklabels(outs)
    axes[0].axvline(0, color="#888888", lw=0.5)
    axes[0].set_xlabel("Correlation with UPF% (95% CI)")
    axes[0].legend(frameon=False, fontsize=4.5, loc="lower left")
    for ax, outc, lab, ref, log in [(axes[1], "BMI, β per 10 pp (age, sex)", "BMI β per 10 pp", 0, False),
                                    (axes[2], "Gut fungal ASVs, NB rate ratio per 10 pp", "Rate ratio per 10 pp", 1, True)]:
        t = r[r.outcome == outc].set_index("scenario").reindex(scen)
        pl.forest(ax, scen, t.est, t.lo, t.hi, colors=[cols[s] for s in scen], ref=ref, log=log)
        ax.set_xlabel(lab)
        ax.set_yticklabels([])
    t = pm[(pm.site == "gut16S") & (pm.distance == "BrayCurtis")].set_index("scenario").reindex(scen)
    y = np.arange(len(scen))[::-1]
    axes[3].hlines(y, 0, 100 * t.R2, color="#AAAAAA")
    axes[3].scatter(100 * t.R2, y, color=[cols[s] if p < 0.05 else "white" for s, p in zip(scen, t.p)],
                    ec=[cols[s] for s in scen], s=16)
    axes[3].set_yticks(y)
    axes[3].set_yticklabels([])
    axes[3].set_xlabel("Gut bacterial R² (%)")
    for ax, l_ in zip(axes, "abcd"):
        pl.panel_label(ax, l_, x=-0.08 if l_ != "a" else -0.45, y=1.02)
    fig.tight_layout()
    pl.save(fig, fig_path(cfg, "SupplementaryFig2"))


# ============================================================== Supplementary Fig. 3
def sfig3():
    col = "fungal_genera_detected_gut"
    if col not in part:
        print("  skipped: no dominant-genus fungal profile")
        return
    a = analytic(part, "all51").dropna(subset=[col])
    prof = fungal_profile(cfg, "gut")
    fig, axes = plt.subplots(1, 4, figsize=(pl.FULL_WIDTH, 60 * pl.MM), gridspec_kw=dict(width_ratios=[0.8, 1, 1, 2]))
    pl.raincloud(axes[0], a[col], a["HL"], order=["Low", "High"], colors=pl.HL_COLORS)
    axes[0].set_ylabel("Dominant fungal genera detected")
    fit = smf.poisson(f"{col} ~ upf10 + age + female", data=a).fit(disp=False)
    grid = pd.DataFrame({"upf10": np.linspace(a.upf10.min(), a.upf10.max(), 50), "age": a.age.mean(),
                         "female": a.female.mean()})
    axes[1].scatter(a.upf, a[col], s=6, color=[pl.Q_COLORS[q] for q in a.Q], ec="#333333", lw=0.25)
    axes[1].plot(grid.upf10 * 10, fit.predict(grid), color="black")
    ci = np.exp(fit.conf_int().loc["upf10"])
    axes[1].set_title(f"RR per 10 pp = {np.exp(fit.params.upf10):.2f} ({ci[0]:.2f}–{ci[1]:.2f})", fontsize=5.5)
    axes[1].set_xlabel("UPF (% energy)")
    raw = pd.read_excel(cfg["paths"]["metadata"]) if str(cfg["paths"]["metadata"]).endswith("xlsx") else \
        pd.read_csv(cfg["paths"]["metadata"])
    raw.columns = [str(c).strip() for c in raw.columns]
    chao = cfg.get("fungal_profile_chao1_column")
    if chao and chao in raw:
        cc = raw.set_index(cfg["columns"]["id"])[chao].reindex(a.index)
        axes[2].scatter(cc, a[col], s=6, color="#555555")
        axes[2].set_xlabel("ASV Chao1 (earlier run)")
    else:
        axes[2].axis("off")
    pa = (prof.loc[prof.index.intersection(a.index)] > 0).astype(int)
    pa = pa.loc[a.loc[pa.index].sort_values("upf").index]
    axes[3].imshow(pa.T.values, aspect="auto", cmap="Greys", interpolation="none")
    axes[3].set_yticks(range(pa.shape[1]))
    axes[3].set_yticklabels(pa.columns, fontsize=4.5, style="italic")
    axes[3].set_xticks([])
    axes[3].set_xlabel("Participants ordered by UPF%")
    for ax, l_ in zip(axes, "ABCD"):
        pl.panel_label(ax, l_, y=1.02)
    fig.tight_layout()
    pl.save(fig, fig_path(cfg, "SupplementaryFig3"))


# ============================================================== Supplementary Fig. 4
def sfig4():
    if not need("S4_beta.csv"):
        return
    beta = res("S4_beta.csv")
    disp = res("S4_permdisp.csv")
    fig, axes = plt.subplots(1, 4, figsize=(pl.FULL_WIDTH, 55 * pl.MM))
    for ax, (site, lab), l_ in zip(axes, SITE_LAB.items(), "abcd"):
        f = processed(cfg, f"{site}_aitchison_pcoa.csv")
        if not f.exists():
            ax.axis("off")
            continue
        c = pd.read_csv(f, index_col=0)
        for q in QUARTILES:
            cc = c[c.Q == q]
            ax.scatter(cc.PC1, cc.PC2, s=6, color=pl.Q_COLORS[q], ec="#333333", lw=0.25)
            pl.confidence_ellipse(ax, cc.PC1.values, cc.PC2.values, pl.Q_COLORS[q])
        b = beta[(beta.site == site) & (beta.distance == "aitchison")]
        bq = b[(b.model == "Quartile (unadjusted)") & (b.term == "Q")].iloc[0]
        bu = b[(b.model == "UPF% | age, sex (M1)") & (b.term == "upf10")].iloc[0]
        dq = disp[(disp.site == site) & (disp.distance == "aitchison") & (disp.group == "Q")].iloc[0]
        pl.header(ax, lab, [f"Quartile R² = {100 * bq.R2:.1f}%, {pl.fmt_p(bq.p)}",
                            f"PERMDISP {pl.fmt_p(dq.p)}", f"UPF% | age, sex R² = {100 * bu.R2:.1f}%, {pl.fmt_p(bu.p)}"])
        ax.set_xlabel(f"PCo1 ({c.PC1_pct.iloc[0]:.1f}%)")
        ax.set_ylabel(f"PCo2 ({c.PC2_pct.iloc[0]:.1f}%)")
        ax.set_xticks([])
        ax.set_yticks([])
        pl.panel_label(ax, l_)
    pl.q_legend(axes[1], bbox=(1.1, -0.35))
    pl.save(fig, fig_path(cfg, "SupplementaryFig4"))


# ============================================================== Supplementary Fig. 5
def sfig5():
    lef = res("06_lefse.csv")
    if lef is None or lef.empty:
        print("  skipped: no LEfSe results (LEfSe 1.1.2 not installed or no genus passed)")
        return
    lef = lef.sort_values("lda")
    fig, ax = plt.subplots(figsize=(pl.FULL_WIDTH * 0.5, max(40, 6 * len(lef)) * pl.MM))
    y = np.arange(len(lef))
    ax.barh(y, lef.lda.astype(float), color=[pl.Q_COLORS.get(c, "#999999") for c in lef["class"]])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{f} ({s})" for f, s in zip(lef.feature, lef.site)], style="italic")
    for yi, q, p in zip(y, lef.q, lef.p):
        ax.text(ax.get_xlim()[1], yi, f" q = {q:.2f}, P = {float(p):.3f}", va="center", fontsize=4.5)
    ax.set_xlabel("LDA score (log10)")
    pl.panel_label(ax, "a")
    pl.save(fig, fig_path(cfg, "SupplementaryFig5"))


# ============================================================== Supplementary Fig. 6
def sfig6():
    if not need("SD1_extreme_quartiles.csv"):
        return
    sd1 = res("SD1_extreme_quartiles.csv")
    counts = pd.read_csv(processed(cfg, "gut16S_genus_counts.csv"), index_col=0)
    counts = counts.loc[counts.index.intersection(d.index)]
    counts = counts.loc[counts.sum(axis=1) > 0]
    clr = mb.clr(mb.prevalence_filter(counts, cfg["da_prevalence"], other=True))
    dd = d.loc[clr.index]
    for con, tag in [("Q1 vs rest", "a"), ("Q4 vs rest", "b")]:
        t = sd1[(sd1.contrast == con) & (sd1.p < 0.05)].sort_values("p")
        if t.empty:
            continue
        ncol = 5
        nrow = int(np.ceil(len(t) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(pl.FULL_WIDTH, 38 * nrow * pl.MM), squeeze=False)
        for ax, r in zip(axes.flat, t.itertuples()):
            pl.raincloud(ax, clr[r.genus], dd["Q"])
            ax.set_title(f"{r.genus}\nq = {r.q:.2f}, P = {r.p:.3f}; detected {r.detected_focal}/{r.n_focal} vs "
                         f"{r.detected_rest}/{r.n_rest}", fontsize=4.5, style="italic")
            ax.set_ylabel("CLR abundance", fontsize=5)
        for ax in list(axes.flat)[len(t):]:
            ax.axis("off")
        pl.panel_label(axes[0, 0], tag, y=1.25)
        fig.tight_layout()
        pl.save(fig, fig_path(cfg, f"SupplementaryFig6{tag}"))


# ============================================================== Supplementary Fig. 7
def sfig7():
    st = res("09_source_tracking.csv")
    who = res("10_who_oral_health.csv")
    wp = res("10_who_permanova.csv")
    fig = plt.figure(figsize=(pl.FULL_WIDTH, 120 * pl.MM))
    gs = GridSpec(2, 3, figure=fig, hspace=0.7, wspace=0.6)
    if st is not None and "feast_oral" in st:
        ax = fig.add_subplot(gs[0, 0])
        for _, r in st.iterrows():
            ax.plot([0, 1], np.arcsinh(100 * np.array([r.feast_oral, r.feast_null])), color="#CCCCCC", lw=0.4)
        ax.scatter(np.zeros(len(st)), np.arcsinh(100 * st.feast_oral), s=6, color="#8C2541")
        ax.scatter(np.ones(len(st)), np.arcsinh(100 * st.feast_null), s=6, color="#777777")
        for x, v in [(0, st.feast_oral.median()), (1, st.feast_null.median())]:
            ax.plot([x - 0.15, x + 0.15], [np.arcsinh(100 * v)] * 2, color="black", lw=1.2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Own oral", "Other oral\n(null)"])
        ax.set_ylabel("Oral contribution, % (asinh scale)")
        tests = res("09_source_tracking_tests.csv")
        w = tests[(tests.measure == "feast_oral") & tests.test.str.startswith("Wilcoxon")].iloc[0]
        pl.header(ax, "FEAST source tracking", [f"Wilcoxon W = {w.stat:.0f}, {pl.fmt_p(w.p)}; n = {int(w.n)}"])
        pl.panel_label(ax, "a")
        ax = fig.add_subplot(gs[0, 1])
        ax.scatter(st.upf, 100 * st.feast_oral, s=6, color=[pl.Q_COLORS[q] for q in d.loc[st.id, "Q"]] if "id" in st
                   else "#555555", ec="#333333", lw=0.25)
        ax.set_xlabel("UPF (% energy)")
        ax.set_ylabel("Own oral contribution (%)")
        sp = tests[(tests.measure == "feast_oral") & (tests.test == "Spearman with UPF%")].iloc[0]
        pl.header(ax, "", [f"ρ = {sp.stat:.2f}, {pl.fmt_p(sp.p)}"])
        pl.panel_label(ax, "b")
    sh = processed(cfg, "09_shared_asvs.csv")
    if sh.exists():
        s = pd.read_csv(sh).head(12)
        ax = fig.add_subplot(gs[0, 2])
        y = np.arange(len(s))[::-1]
        ax.barh(y + 0.2, s.prev_gut, height=0.4, color="#8C2541", label="gut")
        ax.barh(y - 0.2, s.prev_oral, height=0.4, color="#E8A08A", label="oral")
        ax.set_yticks(y)
        ax.set_yticklabels(s.label, fontsize=4.5)
        ax.set_xlabel("Prevalence")
        ax.legend(frameon=False)
        pl.panel_label(ax, "c")
    if who is not None:
        for k, fams in enumerate([["Diet", "Host"], ["Alpha", "Oral genera"]]):
            ax = fig.add_subplot(gs[1, k])
            t = who[who.family.isin(fams)].iloc[::-1]
            y = np.arange(len(t))
            col = np.where(t.q_BH_within_family < 0.05, "#8C2541", np.where(t.p < 0.05, "#E8A08A", "white"))
            ax.scatter(t.rho_or_r, y, s=10, c=col, ec="#8C2541", lw=0.5)
            ax.axvline(0, color="#888888", lw=0.5)
            ax.set_yticks(y)
            ax.set_yticklabels(t.variable, fontsize=4.5)
            ax.set_xlabel("Correlation with WHO oral-health score")
            pl.panel_label(ax, "de"[k])
    if wp is not None and len(wp):
        ax = fig.add_subplot(gs[1, 2])
        t = wp[wp.model == "age + female + who_z"].iloc[::-1]
        y = np.arange(len(t))
        ax.hlines(y, 0, 100 * t.R2, color="#AAAAAA")
        ax.scatter(100 * t.R2, y, s=12, c=["#8C2541" if p < 0.05 else "white" for p in t.p], ec="#8C2541")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{b} ({dd_})" for b, dd_ in zip(t.block, t.distance)], fontsize=4.5)
        ax.set_xlabel("Marginal R² (%)")
        pl.panel_label(ax, "f")
    pl.save(fig, fig_path(cfg, "SupplementaryFig7"))


# ============================================================== Supplementary Fig. 8
def sfig8():
    who = res("10_who_oral_health.csv")
    if who is None:
        print("  skipped: no WHO results")
        return
    w = d.dropna(subset=["WHO oral health"])
    a = processed(cfg, "oral16S_alpha.csv")
    if a.exists():
        w = w.join(pd.read_csv(a, index_col=0)["shannon"].rename("Oral bacteria Shannon"))
    panels = [("Added sugars (%E)", "Added sugars (% energy)"), ("HEI-2020", "HEI-2020"), ("GSRS total", "GSRS total"),
              ("Oral bacteria Shannon", "Oral bacterial Shannon")]
    fig, axes = plt.subplots(1, 4, figsize=(pl.FULL_WIDTH, 50 * pl.MM))
    for ax, (v, lab), l_ in zip(axes, panels, "abcd"):
        if v not in w:
            ax.axis("off")
            continue
        dd = w[["WHO oral health", v]].dropna()
        ax.scatter(dd[v], dd["WHO oral health"], s=6, color="#555555")
        b = np.polyfit(dd[v], dd["WHO oral health"], 1)
        xs = np.linspace(dd[v].min(), dd[v].max(), 20)
        ax.plot(xs, np.polyval(b, xs), color="#8C2541")
        r = who[who.variable == v]
        if len(r):
            r = r.iloc[0]
            pl.header(ax, "", [f"ρ = {r.rho_or_r:.2f}, {pl.fmt_p(r.q_BH_within_family, 'q')}, {pl.fmt_p(r.p)}"])
        ax.set_xlabel(lab)
        ax.set_ylabel("WHO oral-health score")
        pl.panel_label(ax, l_)
    fig.tight_layout()
    pl.save(fig, fig_path(cfg, "SupplementaryFig8"))


# ============================================================== Supplementary Fig. 9
def sfig9():
    if not need("11_genus_rows_sfig9.csv"):
        return
    rows = res("11_genus_rows_sfig9.csv")
    hv = cfg["heatmap_host_variables"]
    blocks = list(rows.block.unique())
    fig, axes = plt.subplots(len(blocks), 1, figsize=(pl.FULL_WIDTH * 0.7, 200 * pl.MM),
                             gridspec_kw=dict(height_ratios=[rows[rows.block == b].feature.nunique() for b in blocks]))
    axes = np.atleast_1d(axes)
    for ax, b in zip(axes, blocks):
        r = rows[rows.block == b]
        mat = r.pivot_table(index="feature", columns="var", values="rho").reindex(columns=hv)
        pm = r.pivot_table(index="feature", columns="var", values="p").reindex_like(mat)
        qm = r.pivot_table(index="feature", columns="var", values="q").reindex_like(mat)
        o = leaves_list(linkage(mat.fillna(0).values, "ward")) if len(mat) > 2 else range(len(mat))
        im = pl.heatmap(ax, mat.iloc[o], pm.iloc[o], qm.iloc[o], vmax=0.6, q_cut=0.10)
        ax.set_title(b, loc="left", fontweight="bold")
        if ax is not axes[-1]:
            ax.set_xticklabels([])
    fig.colorbar(im, ax=list(axes), fraction=0.03, label="Spearman ρ")
    pl.save(fig, fig_path(cfg, "SupplementaryFig9"))


# ============================================================== Supplementary Fig. 10
def sfig10():
    scr = res("12_diet_screen.csv")
    gen = res("06_fiber_addsugars_genera.csv")
    nut = res("07_metab_features_nutrients.csv")
    pn = res("08_prediction_nutrients.csv")
    fig = plt.figure(figsize=(pl.FULL_WIDTH, 120 * pl.MM))
    gs = GridSpec(2, 3, figure=fig, hspace=0.65, wspace=0.55)
    if scr is not None:
        ax = fig.add_subplot(gs[0, 0])
        terms = {"UPF%": "UPF%", "Added sugars (%E)": "Added sugars", "Fiber": "Fiber density"}
        t = scr[scr.term.isin(terms)]
        blocks = list(t.block.unique())
        for k, (term, lab) in enumerate(terms.items()):
            tt = t[t.term == term].set_index("block").reindex(blocks)
            y = np.arange(len(blocks))[::-1] + (1 - k) * 0.22
            ax.scatter(100 * tt.R2, y, s=12, c=["C%d" % k if p < 0.05 else "white" for p in tt.p], ec="C%d" % k,
                       label=lab)
        ax.set_yticks(np.arange(len(blocks))[::-1])
        ax.set_yticklabels(blocks)
        ax.set_xlabel("Marginal R² | age, sex (%)")
        ax.legend(frameon=False, fontsize=4.5)
        pl.panel_label(ax, "a", x=-0.8)
    if gen is not None and len(gen):
        ax = fig.add_subplot(gs[0, 1:])
        g = gen.sort_values(["nutrient", "lfc"])
        lab = [f"{t} ({s.replace('16S', '')}, {n})" for t, s, n in zip(g.taxon, g.site, g.nutrient)]
        pl.forest(ax, lab[::-1], g.lfc[::-1], (g.lfc - 1.96 * g.se)[::-1], (g.lfc + 1.96 * g.se)[::-1],
                  colors=[pl.POS if v > 0 else pl.NEG for v in g.lfc[::-1]])
        ax.set_xlabel("ANCOM-BC2 LFC per SD (95% CI)")
        pl.panel_label(ax, "b")
    if nut is not None:
        for k, (z, lab) in enumerate([("fiber_z", "Fiber density"), ("addsug_z", "Added sugars")]):
            ax = fig.add_subplot(gs[1, k])
            t = nut[nut.nutrient == z]
            ax.scatter(t.mz, t.b, s=2, c=np.where(t.p < 0.05, np.where(t.b > 0, pl.POS, pl.NEG), "#CCCCCC"))
            ax.axhline(0, color="black", lw=0.4)
            ax.set_xlabel("m/z")
            ax.set_ylabel("β (log2 intensity per SD)")
            pl.header(ax, lab, [f"{(t.p < 0.05).sum()} features P < 0.05; min q = {t.q.min():.2f}"])
            pl.panel_label(ax, "cd"[k])
    if pn is not None:
        ax = fig.add_subplot(gs[1, 2])
        lab = [f"{b} → {t}" for b, t in zip(pn.block, pn.target.replace({"upf": "UPF%"}))]
        y = np.arange(len(pn))[::-1]
        ax.scatter(pn.Q2, y, s=12, c=["#6A1B3A" if p < 0.05 else "#E07A5F" for p in pn.p_Q2])
        ax.scatter(pn.null95_Q2, y, marker="|", s=40, color="black")
        ax.axvline(0, color="#777777", lw=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(lab, fontsize=4.5)
        ax.set_xlabel("Cross-validated Q²")
        pl.panel_label(ax, "e", x=-1.0)
    pl.save(fig, fig_path(cfg, "SupplementaryFig10"))


# ============================================================== Supplementary Fig. 11
def sfig11():
    scr = res("12_diet_screen.csv")
    adj = res("12_dietquality_permanova.csv")
    al = res("12_dietquality_alpha.csv")
    if scr is None:
        print("  skipped: no diet screen")
        return
    fig = plt.figure(figsize=(pl.FULL_WIDTH, 140 * pl.MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.6, 1, 1], wspace=0.6)
    ax = fig.add_subplot(gs[0])
    mat = scr.pivot_table(index="term", columns="block", values="R2") * 100
    qm = scr.pivot_table(index="term", columns="block", values="q").reindex_like(mat)
    pm = scr.pivot_table(index="term", columns="block", values="p").reindex_like(mat)
    order = ["UPF%"] + [t for t in cfg["diet"] if t in mat.index]
    mat, qm, pm = mat.reindex(order), qm.reindex(order), pm.reindex(order)
    im = ax.imshow(mat.values, cmap="Reds", aspect="auto")
    r, c = np.where(pm.values < 0.05)
    ax.scatter(c, r, s=3, color="black")
    for ri, ci in zip(*np.where(qm.values < 0.05)):
        ax.add_patch(plt.Rectangle((ci - 0.5, ri - 0.5), 1, 1, fill=False, ec="black", lw=0.8))
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=90)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index, fontsize=4.5)
    fig.colorbar(im, ax=ax, fraction=0.05, label="Marginal R² (%)")
    pl.panel_label(ax, "a", x=-0.5, y=1.01)
    if adj is not None:
        ax = fig.add_subplot(gs[1])
        base = scr[scr.term == "UPF%"].set_index("block")
        blocks = list(base.index)
        for k, (lab, vals) in enumerate([("age, sex", base[["R2", "p"]])] +
                                        [(f"+ {a}", adj[adj.adjusted_for == a].set_index("block")[["R2_upf", "p_upf"]]
                                          .rename(columns={"R2_upf": "R2", "p_upf": "p"})) for a in ["Fiber", "HEI-2020"]]):
            vals = vals.reindex(blocks)
            y = np.arange(len(blocks))[::-1] + (1 - k) * 0.22
            ax.scatter(100 * vals.R2, y, s=12, c=["C%d" % k if p < 0.05 else "white" for p in vals.p], ec="C%d" % k,
                       label=lab)
        ax.set_yticks(np.arange(len(blocks))[::-1])
        ax.set_yticklabels(blocks, fontsize=5)
        ax.set_xlabel("UPF% marginal R² (%)")
        ax.legend(frameon=False, fontsize=4.5)
        pl.panel_label(ax, "b", x=-0.9)
    if al is not None:
        ax = fig.add_subplot(gs[2])
        eps = list(al.endpoint.unique())
        eps = [e for e in eps if not e.startswith("Gut fungal ASVs")]
        for k, m in enumerate(["Age + sex", "+ fiber density", "+ HEI-2020"]):
            t = al[al.model == m].set_index("endpoint").reindex(eps)
            sd_scale = t.b_upf_sd / t.b_upf
            y = np.arange(len(eps))[::-1] + (1 - k) * 0.22
            ax.errorbar(t.b_upf_sd, y, xerr=[(t.b_upf - t.lo) * sd_scale, (t.hi - t.b_upf) * sd_scale], fmt="o",
                        ms=2.5, color="C%d" % k, lw=0.6, label=m)
        ax.axvline(0, color="#888888", lw=0.5)
        ax.set_yticks(np.arange(len(eps))[::-1])
        ax.set_yticklabels(eps, fontsize=4.5)
        ax.set_xlabel("UPF% coefficient (SD per 10 pp)")
        ax.legend(frameon=False, fontsize=4.5)
        pl.panel_label(ax, "c", x=-0.9)
    pl.save(fig, fig_path(cfg, "SupplementaryFig11"))


for name, fn in [("Supplementary Fig. 2", sfig2), ("Supplementary Fig. 3", sfig3), ("Supplementary Fig. 4", sfig4),
                 ("Supplementary Fig. 5", sfig5), ("Supplementary Fig. 6", sfig6), ("Supplementary Fig. 7", sfig7),
                 ("Supplementary Fig. 8", sfig8), ("Supplementary Fig. 9", sfig9), ("Supplementary Fig. 10", sfig10),
                 ("Supplementary Fig. 11", sfig11)]:
    print(name)
    try:
        fn()
    except Exception as e:                       # one figure failing should not stop the others
        print(f"  failed: {type(e).__name__}: {e}")
print(f"figures written to {cfg['paths']['figures']}")
