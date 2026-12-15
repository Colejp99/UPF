"""Step 14: main figures (Figs. 1b-6). Each figure is written as vector PDF and 600-dpi PNG to figures/.

Fig. 1a (study design) and the graphical abstract were drawn in BioRender and are not generated here.
Figures whose inputs are missing (for example genus-level panels without 16S taxonomy) are skipped
with a message.
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.cluster.hierarchy import leaves_list, linkage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import plotting as pl  # noqa: E402
from upf.config import config_arg, fig_path, load_config, out, processed  # noqa: E402
from upf.data import QUARTILES, analytic, read_participants  # noqa: E402

warnings.filterwarnings("ignore")
cfg = load_config(config_arg(sys.argv))
pl.setup()
part = read_participants(cfg)
d = analytic(part, "primary")


def res(name):
    f = out(cfg, name)
    return pd.read_csv(f) if f.exists() else None


def need(*names):
    missing = [n for n in names if not (out(cfg, n).exists() or processed(cfg, n).exists())]
    if missing:
        print(f"  skipped: missing {', '.join(missing)}")
    return not missing


# ============================================================== Fig. 1b
def fig1():
    fig, ax = plt.subplots(figsize=(pl.FULL_WIDTH, 55 * pl.MM))
    s = d.sort_values("upf")
    ax.bar(range(len(s)), s["upf"], color=[pl.Q_COLORS[q] for q in s["Q"]], width=0.85)
    for c in cfg["quartile_cutpoints"]:
        ax.axhline(c, ls=(0, (3, 2)), color="#777777", lw=0.5)
    ax.set_xticks([])
    ax.set_xlim(-0.8, len(s) - 0.2)
    ax.set_ylabel("UPF (% of energy)")
    ax.set_xlabel(f"Participants ranked by UPF intake (n = {len(s)})")
    ax.text(0, 1.02, f"Median {s.upf.median():.1f}% of energy (range {s.upf.min():.0f}–{s.upf.max():.0f}%); "
            "dashed lines, quartile cut-points", transform=ax.transAxes, fontsize=5.5, color="#555555")
    pl.q_legend(ax, loc="center left", ncol=1, bbox=(1.0, 0.5))
    pl.panel_label(ax, "b", x=-0.06)
    pl.save(fig, fig_path(cfg, "Fig1b"))


# ============================================================== Fig. 2
def fig2():
    if not need("S1_diet.csv", "S6_group_posthoc.csv", "S6_group_omnibus.csv", "02_selected_models.csv"):
        return
    diet = res("S1_diet.csv")
    fam = pd.concat([res("S1_diet.csv"), res("S2_body_composition.csv"), res("S2_cardiometabolic.csv"),
                     res("S2_behavior.csv")]).set_index("var")
    omni = res("S6_group_omnibus.csv").set_index("var")
    ph = res("S6_group_posthoc.csv")
    sel = res("02_selected_models.csv").set_index("model")

    fig = plt.figure(figsize=(pl.FULL_WIDTH, 240 * pl.MM))
    gs = GridSpec(4, 3, figure=fig, hspace=0.75, wspace=0.45, height_ratios=[1, 1, 1, 1])
    # a: forest of 30 diet correlations
    ax = fig.add_subplot(gs[0:2, 0])
    t = diet.sort_values("r", ascending=True)
    band = np.select([t.q < 0.01, t.q < 0.05, t.q < 0.10], ["#B2182B", "#EF8A62", "#FDDBC7"], "#BBBBBB")
    labels = [f"{v} ({pl.corr_symbol(m)})" for v, m in zip(t["var"], t["method"])]
    pl.forest(ax, labels[::-1], t["r"][::-1], t["r_lo"][::-1], t["r_hi"][::-1], colors=list(band[::-1]))
    ax.set_xlabel("Correlation with UPF% (95% CI)")
    ax.set_xlim(-0.85, 0.65)
    for c, lab in [("#B2182B", "q < 0.01"), ("#EF8A62", "q < 0.05"), ("#FDDBC7", "q < 0.10"), ("#BBBBBB", "q ≥ 0.10")]:
        ax.scatter([], [], color=c, s=12, label=lab)
    ax.legend(title="FDR (30 tests)", loc="lower right", frameon=False, title_fontsize=5.5)
    ax.set_title("Diet composition vs UPF%", fontweight="bold")
    pl.panel_label(ax, "a", x=-0.65, y=1.02)

    def qpanel(spec, var, title, ylabel, letter):
        ax = fig.add_subplot(spec)
        pl.raincloud(ax, d[var], d["Q"])
        ax.set_ylabel(ylabel)
        f, o = fam.loc[var], omni.loc[var]
        pl.header(ax, title, [f"{pl.corr_symbol(f['method'])} = {f['r']:.2f}, {pl.fmt_p(f['q'], 'q')}",
                              f"{o['test']} {pl.fmt_p(o['p'])}"])
        if o["p"] < 0.10:
            pl.brackets(ax, ph[(ph["var"] == var)])
        pl.panel_label(ax, letter)
        return ax

    qpanel(gs[0, 1], "Fiber", "Fiber", "Fiber (g per 1,000 kcal)", "b")
    qpanel(gs[0, 2], "Added sugars (%E)", "Added sugars", "Added sugars (% energy)", "c")
    qpanel(gs[1, 1], "Potassium", "Potassium", "Potassium (mg per 1,000 kcal)", "d")
    qpanel(gs[1, 2], "Magnesium", "Magnesium", "Magnesium (mg per 1,000 kcal)", "e")
    qpanel(gs[2, 0], "BMI", "BMI", "BMI (kg m$^{-2}$)", "f")
    qpanel(gs[2, 1], "FMI", "Fat-mass index", "Fat-mass index (kg m$^{-2}$)", "g")
    qpanel(gs[2, 2], "Waist", "Waist", "Waist circumference (cm)", "h")

    # i: HbA1c bar chart (mean +/- s.e.m.)
    ax = fig.add_subplot(gs[3, 0])
    h = d.dropna(subset=["HbA1c"])
    rng = np.random.default_rng(3)
    for i, q in enumerate(QUARTILES):
        y = h.loc[h.Q == q, "HbA1c"]
        ax.bar(i, y.mean() - 4, bottom=4, color=pl.Q_COLORS[q], width=0.65, ec="#333333", lw=0.4)
        ax.errorbar(i, y.mean(), yerr=y.std(ddof=1) / np.sqrt(len(y)), color="black", capsize=2, lw=0.6)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y, s=5, facecolor="white", ec="#333333", lw=0.4, zorder=4)
        ax.text(i, 3.92, f"n = {len(y)}", ha="center", va="top", fontsize=5)
    ax.set_ylim(4, max(6.2, h.HbA1c.max() + 0.45))
    ax.set_xticks(range(4))
    ax.set_xticklabels(QUARTILES)
    ax.tick_params(axis="x", pad=8)
    ax.set_ylabel("HbA1c (%)")
    f, o = fam.loc["HbA1c"], omni.loc["HbA1c"]
    jt = sel.loc["HbA1c Jonckheere-Terpstra (two-sided, 20,000 permutations)", "p"]
    pl.header(ax, "HbA1c", [f"{pl.corr_symbol(f['method'])} = {f['r']:.2f}, q = {f['q']:.2f}",
                            f"{o['test']} {pl.fmt_p(o['p'])}"])
    top = ax.get_ylim()[1] - 0.2
    ax.plot([0, 0, 3, 3], [top - 0.05, top, top, top - 0.05], color="black", lw=0.5)
    ax.text(1.5, top + 0.01, f"{pl.fmt_p(jt, 'P-trend')}", ha="center", va="bottom", fontsize=5)
    pl.panel_label(ax, "i")
    qpanel(gs[3, 1], "GSRS constipation", "GSRS constipation", "GSRS constipation score", "j")
    qpanel(gs[3, 2], "GDST-25", "GDST-25", "GDST-25 (higher = better)", "k")
    pl.save(fig, fig_path(cfg, "Fig2"))


# ============================================================== Fig. 3
SITES = [("gut16S", "Gut microbiome"), ("oral16S", "Oral microbiome"), ("gutITS", "Gut mycobiome"),
         ("oralITS", "Oral mycobiome")]


def fig3():
    if not need("S3_alpha.csv", "S4_beta.csv"):
        return
    alpha = res("S3_alpha.csv").set_index(["site", "index"])
    beta = res("S4_beta.csv")
    disp = res("S4_permdisp.csv")
    pairs = res("S4_beta_pairwise.csv")
    fung = res("S3_fungal_richness.csv")
    fig = plt.figure(figsize=(pl.FULL_WIDTH, 235 * pl.MM))
    gs = GridSpec(4, 4, figure=fig, hspace=0.85, wspace=0.5)
    letters = iter("abcdefghijklmnop")
    for row, (site, title) in enumerate(SITES):
        fa = processed(cfg, f"{site}_alpha.csv")
        if not fa.exists():
            continue
        a = d.join(pd.read_csv(fa, index_col=0), how="inner")
        for col, ix, lab in [(0, "shannon", "Shannon index (bits)"), (1, "chao1", "Chao1 richness")]:
            ax = fig.add_subplot(gs[row, col])
            pl.raincloud(ax, a[ix], a["Q"])
            ax.set_ylabel(lab)
            st = alpha.loc[(site, ix)]
            pl.header(ax, title if col == 0 else "", [f"{pl.corr_symbol(st['method'])} = {st['r']:.2f}, {pl.fmt_p(st['q'], 'q')}",
                                                      f"{st['Q_test']} {pl.fmt_p(st['Q_p'])}"])
            pl.panel_label(ax, next(letters))
        ax = fig.add_subplot(gs[row, 2])
        if site.endswith("16S") and "faith_pd" in a:
            pl.raincloud(ax, a["faith_pd"], a["Q"])
            ax.set_ylabel("Faith's PD")
            st = alpha.loc[(site, "faith_pd")]
            pl.header(ax, "", [f"{pl.corr_symbol(st['method'])} = {st['r']:.2f}, {pl.fmt_p(st['q'], 'q')}",
                               f"{st['Q_test']} {pl.fmt_p(st['Q_p'])}"])
        elif site.endswith("ITS"):
            counts = pd.read_csv(processed(cfg, f"{site}_counts.csv"), index_col=0)
            nb = d.copy()
            nb["obs"] = (counts > 0).sum(axis=1).reindex(nb.index)
            nb["depth"] = counts.sum(axis=1).reindex(nb.index)
            nb = nb[nb.depth >= cfg["fungal_min_reads_nb"]].copy()
            nb["log_depth"] = np.log(nb.depth)
            try:     # fitted curve at mean log depth, age and sex, with 95% confidence band
                fit = smf.negativebinomial("obs ~ upf10 + log_depth + age + female", data=nb).fit(disp=False,
                                                                                                    maxiter=500)
                grid = pd.DataFrame({"upf10": np.linspace(nb.upf10.min(), nb.upf10.max(), 60),
                                     "log_depth": nb.log_depth.mean(), "age": nb.age.mean(),
                                     "female": nb.female.mean()})
                X = np.column_stack([np.ones(len(grid)), grid.upf10, grid.log_depth, grid.age, grid.female])
                eta = X @ fit.params.values[:5]
                se = np.sqrt(np.einsum("ij,jk,ik->i", X, fit.cov_params().values[:5, :5], X))
                ax.fill_between(grid.upf10 * 10, np.exp(eta - 1.96 * se), np.exp(eta + 1.96 * se), color="#DDDDDD",
                                lw=0)
                ax.plot(grid.upf10 * 10, np.exp(eta), color="black", lw=0.8)
            except (ValueError, np.linalg.LinAlgError) as e:
                print(f"  {site}: negative-binomial curve not drawn ({e})")
            ax.scatter(nb.upf, nb.obs, s=6, c=[pl.Q_COLORS[q] for q in nb.Q], ec="#333333", lw=0.25)
            ax.set_xlabel("UPF (% energy)")
            ax.set_ylabel("Observed ASVs (unrarefied)")
            r = fung[(fung.site == site) & (fung.model == "NB | log depth, age, sex")].iloc[0]
            pl.header(ax, "", [f"NB rate ratio per 10 pp = {r.RR:.2f} ({r.RR_lo:.2f}–{r.RR_hi:.2f})",
                               f"{pl.fmt_p(r.p)}; adj. log depth, age, sex; n = {int(r.n)}"])
        else:
            ax.axis("off")
        pl.panel_label(ax, next(letters))
        ax = fig.add_subplot(gs[row, 3])
        fc = processed(cfg, f"{site}_braycurtis_pcoa.csv")
        if fc.exists():
            c = pd.read_csv(fc, index_col=0)
            for q in QUARTILES:
                cc = c[c.Q == q]
                ax.scatter(cc.PC1, cc.PC2, s=6, color=pl.Q_COLORS[q], ec="#333333", lw=0.25)
                pl.confidence_ellipse(ax, cc.PC1.values, cc.PC2.values, pl.Q_COLORS[q])
            ax.set_xlabel(f"PCo1 ({c.PC1_pct.iloc[0]:.1f}%)")
            ax.set_ylabel(f"PCo2 ({c.PC2_pct.iloc[0]:.1f}%)")
            ax.set_xticks([])
            ax.set_yticks([])
            b = beta[(beta.site == site) & (beta.distance == "braycurtis")]
            bq = b[(b.model == "Quartile (unadjusted)") & (b.term == "Q")].iloc[0]
            bu = b[(b.model == "UPF% | age, sex (M1)") & (b.term == "upf10")].iloc[0]
            dq = disp[(disp.site == site) & (disp.distance == "braycurtis") & (disp.group == "Q")].iloc[0]
            pp = pairs[(pairs.site == site) & (pairs.distance == "braycurtis")]
            pw = "all P ≥ 0.05" if (pp.p_holm >= 0.05).all() else f"min P = {pp.p_holm.min():.3f}"
            pl.header(ax, "Bray–Curtis", [f"PERMANOVA quartile R² = {100 * bq.R2:.1f}%, {pl.fmt_p(bq.p)}",
                                              f"pairwise (Holm): {pw}; PERMDISP {pl.fmt_p(dq.p)}",
                                              f"UPF% | age, sex: R² = {100 * bu.R2:.1f}%, {pl.fmt_p(bu.p)}"])
        pl.panel_label(ax, next(letters))
    pl.q_legend(fig.axes[-1], bbox=(-1.4, -0.62))
    pl.save(fig, fig_path(cfg, "Fig3"))


# ============================================================== Fig. 4
def ring(ax, t, title, lfc_full=1.8, rho_full=0.5):
    """Circular display of every genus: LFC bars, rho bars, prevalence and abundance rings, phylum band."""
    t = t.sort_values(["Phylum", "label"]).reset_index()
    n = len(t)
    theta = np.linspace(0, 2 * np.pi * 0.97, n, endpoint=False) + 2 * np.pi * 0.015   # small gap at the top
    w = 2 * np.pi * 0.97 / n * 0.8
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_axis_off()
    r_rho, r_lfc, r_prev, r_ab, r_ph = 3.0, 5.0, 6.6, 7.2, 7.8
    for th, row in zip(theta, t.itertuples()):
        rho = getattr(row, "rho", np.nan)
        if np.isfinite(rho):
            h = rho / rho_full * 0.9
            ax.bar(th, abs(h), width=w, bottom=r_rho if h > 0 else r_rho - abs(h),
                   color="#E08214" if h > 0 else "#1B9E77", lw=0)
        lfc = getattr(row, "lfc", np.nan)
        if np.isfinite(lfc):
            h = np.clip(lfc / lfc_full, -1, 1) * 1.2
            ax.bar(th, abs(h), width=w, bottom=r_lfc if h > 0 else r_lfc - abs(h), color=pl.POS if h > 0 else pl.NEG, lw=0)
            if getattr(row, "p_ancom", 1) < 0.05:
                ax.scatter(th, r_lfc + 1.35, s=3, color="black")
        ax.bar(th, 0.5, width=w * 1.2, bottom=r_prev, color=plt.cm.Greys(row.prev), lw=0)
        ax.bar(th, 0.5, width=w * 1.2, bottom=r_ab, color=plt.cm.copper_r(np.clip((np.log10(row.meanRA + 1e-6) + 5) / 4, 0, 1)), lw=0)
        ax.bar(th, 0.35, width=w * 1.25, bottom=r_ph, color=pl.PHYLUM_COLORS.get(row.Phylum, "#CCCCCC"), lw=0)
        sig = min(getattr(row, "p_ancom", 1), row.p_rho) < 0.05
        rot = (90 - np.degrees(th)) % 360          # radial text, read from the centre outwards
        flip = 90 < rot < 270
        ax.text(th, r_ph + 0.55, row.label, rotation=rot + (180 if flip else 0), rotation_mode="anchor",
                ha="right" if flip else "left", va="center", fontsize=5,
                color="black" if sig else "#888888", fontweight="bold" if getattr(row, "robust", False) else "normal",
                style="normal" if str(row.label).startswith("unclassified") else "italic")
    circ = np.linspace(0, 2 * np.pi, 200)
    ax.plot(circ, np.full_like(circ, r_rho), color="#AAAAAA", lw=0.4)
    ax.plot(circ, np.full_like(circ, r_lfc), color="#AAAAAA", lw=0.4)
    ax.set_ylim(0, 13.5)
    ax.text(0, 0, f"{title}\n{n} genera", ha="center", va="center", fontsize=6, fontweight="bold")


def fig4():
    if not need("Fig4_genus_ring_gut16S.csv", "Fig4_genus_ring_oral16S.csv", "S5_ancombc2_significant.csv"):
        return
    sig = res("S5_ancombc2_significant.csv")
    sig["passed_ss"] = sig["passed_ss"].astype(str).str.upper().eq("TRUE")
    robust_any = sig[(sig.q < 0.05) & sig.passed_ss & sig.site.str.endswith("16S")]
    robust = robust_any[robust_any.run.isin(["quartile_dunnett", "quartile_pairwise", "highlow"])].copy()

    def contrast_label(run, term):
        if run == "highlow":
            return "High vs low"
        parts = [t.replace("Q", "", 1) for t in str(term).split("_")]
        a, b = (parts + ["Q1"])[:2]
        return f"{a} vs {b} ({'Dunnett' if run == 'quartile_dunnett' else 'pairwise'})"
    fig = plt.figure(figsize=(pl.FULL_WIDTH, 245 * pl.MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.7, 1], height_ratios=[1.25, 1], hspace=0.08, wspace=0.15)
    for k, (site, title) in enumerate([("gut16S", "Gut microbiome"), ("oral16S", "Oral microbiome")]):
        t = res(f"Fig4_genus_ring_{site}.csv").rename(columns={"Unnamed: 0": "label"})
        t["label"] = t["label"].astype(str)
        t["robust"] = t["label"].isin(robust_any[robust_any.site == site].taxon)
        t["Phylum"] = t["Phylum"].fillna("")
        ax = fig.add_subplot(gs[k, 0], projection="polar")
        ring(ax, t, title)
        pl.panel_label(ax, "ab"[k], x=-0.05, y=0.98)
    ax = fig.add_subplot(gs[1, 1])
    if len(robust):
        rb = robust.sort_values(["site", "taxon"], ascending=[False, True])
        rb["label"] = [f"{t} ({'oral' if s_.startswith('oral') else 'gut'})\n{contrast_label(r_, tm)}"
                       for t, s_, r_, tm in zip(rb.taxon, rb.site, rb.run, rb.term)]
        pl.forest(ax, list(rb.label), rb.lfc, rb.lfc - rb.se, rb.lfc + rb.se,
                  colors=[pl.POS if v > 0 else pl.NEG for v in rb.lfc])
        for yi, q in zip(np.arange(len(rb))[::-1], rb.q):
            ax.text(1.02, yi, f"q = {q:.3f}", transform=ax.get_yaxis_transform(), fontsize=5, va="center")
    ax.set_xlabel("ANCOM-BC2 log fold change (± SE)")
    ax.set_title("Contrasts that survive correction", loc="left", fontweight="bold")
    pl.panel_label(ax, "c")
    pl.save(fig, fig_path(cfg, "Fig4"))


# ============================================================== Fig. 5
def fig5():
    if not need("SD1_extreme_quartiles.csv"):
        return
    sd1 = res("SD1_extreme_quartiles.csv")
    lin = pd.read_csv(processed(cfg, "gut16S_genus_lineage.csv"), index_col=0)
    fig = plt.figure(figsize=(pl.FULL_WIDTH, 230 * pl.MM))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.5], hspace=0.35)
    for k, (con, title, lab_p) in enumerate([("Q1 vs rest", "Q1 (<34% of energy) vs Q2–Q4", 0.01),
                                             ("Q4 vs rest", "Q4 (≥65% of energy) vs Q1–Q3", 0.05)]):
        ax = fig.add_subplot(gs[0, k])
        t = sd1[sd1.contrast == con].copy()
        t["phylum"] = lin["Phylum"].reindex(t.genus).values
        col = [pl.PHYLUM_COLORS.get(p, "#AAAAAA") for p in t.phylum]
        ax.scatter(t.clr_diff, -np.log10(t.p), s=[12 if p < 0.05 else 5 for p in t.p], c=col,
                   ec=["#333333" if p < 0.05 else "none" for p in t.p], lw=0.4)
        ax.axhline(-np.log10(0.05), ls="--", color="#777777", lw=0.5)
        ok = t[t.q <= 0.10]
        if len(ok):
            ax.axhline(-np.log10(ok.p.max()), ls=":", color="#777777", lw=0.5)
        ax.axvline(0, ls=":", color="#999999", lw=0.5)
        for r in t[t.p < lab_p].itertuples():
            ax.annotate(r.genus, (r.clr_diff, -np.log10(r.p)), fontsize=4.5, style="italic",
                        xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel(f"CLR difference, {con.replace(' vs rest', '')} vs rest")
        ax.set_ylabel("−log$_{10}$ P")
        n1, n0 = int(t.n_focal.iloc[0]), int(t.n_rest.iloc[0])
        pl.header(ax, title, [f"n = {n1} vs {n0}; {len(t)} genera; min q = {t.q.min():.2f}; "
                              f"{(t.p < 0.05).sum()} with P < 0.05"])
        pl.panel_label(ax, "ab"[k])
    f5c = res("11_top_features_fig5c.csv")
    if f5c is not None:
        ax = fig.add_subplot(gs[1, :])
        ax.axis("off")
        inner = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], width_ratios=[1, 1.3, 1], wspace=0.6)
        top = f5c[f5c["var"] == "UPF%"].copy()
        order = list(top.block.unique())
        top["block"] = pd.Categorical(top.block, order)
        top = top.sort_values(["block", "p"])
        yl = [f"{f}" for f in top.feature]   # feature names; block names are added on the left
        y = np.arange(len(top))[::-1]
        a1 = fig.add_subplot(inner[0])
        for yi, r in zip(y, top.itertuples()):
            a1.plot([0, r.rho], [yi, yi], color="#8C2541", lw=0.8)
            a1.scatter(r.rho, yi, s=18, color="#8C2541" if r.p < 0.05 else "white", ec="#8C2541", lw=0.8)
        a1.axvline(0, color="#666666", lw=0.5)
        a1.set_yticks(y)
        a1.set_yticklabels(yl, fontsize=5)
        a1.set_xlabel("ρ with UPF intake")
        a2 = fig.add_subplot(inner[1], sharey=a1)
        dcols = cfg["top_feature_dietary"]
        dcol = dict(zip(dcols, ["#D95F02", "#E6AB02", "#1B9E77", "#386CB0"]))
        for yi, f in zip(y, top.feature):
            rr = f5c[(f5c.feature == f) & f5c["var"].isin(dcols)]
            a2.plot([rr.rho.min(), rr.rho.max()], [yi, yi], color="#BBBBBB", lw=0.6)
            for r in rr.itertuples():
                a2.scatter(r.rho, yi, s=12, color=dcol[r.var] if r.p < 0.05 else "white", ec=dcol[r.var], lw=0.7)
                if r.q < 0.05:
                    a2.scatter(r.rho, yi, s=40, marker="s", facecolor="none", ec="black", lw=0.6)
        a2.axvline(0, color="#666666", lw=0.5)
        a2.tick_params(labelleft=False)
        a2.set_xlabel("ρ with other dietary exposures")
        for k_, c_ in dcol.items():
            a2.scatter([], [], color=c_, s=10, label=k_)
        a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=4, fontsize=4.5)
        for yi, r in zip(y, top.itertuples()):
            a2.text(1.02, yi, f"q = {r.q:.2f}  P = {r.p:.3f}", transform=a2.get_yaxis_transform(), fontsize=4.5,
                    va="center")
        a3 = fig.add_subplot(inner[2], sharey=a1)
        hv = cfg["top_feature_host"]
        key = f5c[f5c["var"].isin(hv)]
        mat = key.pivot_table(index="feature", columns="var", values="rho").reindex(index=list(top.feature), columns=hv)
        pm = key.pivot_table(index="feature", columns="var", values="p").reindex_like(mat)
        qm = key.pivot_table(index="feature", columns="var", values="q").reindex_like(mat)
        n_ = len(mat)
        im = a3.imshow(mat.values[::-1], cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto", origin="lower",
                       extent=(-0.5, len(hv) - 0.5, -0.5, n_ - 0.5))
        for (i, j) in zip(*np.where(pm.values < 0.05)):
            a3.scatter(j, n_ - 1 - i, s=3, color="black")
        for (i, j) in zip(*np.where(qm.values < 0.05)):
            a3.add_patch(plt.Rectangle((j - 0.5, n_ - 1 - i - 0.5), 1, 1, fill=False, ec="black", lw=0.8))
        a3.set_xticks(range(len(hv)))
        a3.set_xticklabels(hv, rotation=90)
        a3.tick_params(labelleft=False, length=0)
        fig.colorbar(im, ax=a3, fraction=0.05, pad=0.02, label="\u03c1 with host measure")
        # block separators and names
        sizes = top.groupby("block", observed=True).size().reindex(order)
        edge = n_ - 0.5
        for b, k_ in sizes.items():
            for a_ in (a1, a2, a3):
                a_.axhline(edge - k_, color="#BBBBBB", lw=0.5)
            fam_n = int(f5c[f5c.block == b].family_size.iloc[0]) if "family_size" in f5c else None
            a1.text(-1.25, edge - k_ / 2, f"{b}" + (f"\n(top 5 of {fam_n})" if fam_n else ""),
                    transform=a1.get_yaxis_transform(), ha="center", va="center", fontsize=5.5, fontweight="bold",
                    rotation=90)
            edge -= k_
        a1.set_ylim(-0.5, n_ - 0.5)
        pl.panel_label(a1, "c", x=-1.35, y=1.02)
    pl.save(fig, fig_path(cfg, "Fig5"))


# ============================================================== Fig. 6
def fig6():
    if not need("07_metab_permanova.csv", "07_metab_features_UPF.csv"):
        return
    X = pd.read_csv(processed(cfg, "metabolome_autoscaled.csv"), index_col=0)
    dd = d.loc[X.index]
    fig = plt.figure(figsize=(pl.FULL_WIDTH, 245 * pl.MM))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 2.2], hspace=0.55, wspace=0.45)
    ax = fig.add_subplot(gs[0, 0])
    U, S, _ = np.linalg.svd(X.values - X.values.mean(0), full_matrices=False)
    ve = S ** 2 / (S ** 2).sum()
    sc = ax.scatter(U[:, 0] * S[0], U[:, 1] * S[1], c=dd.upf, cmap="Reds", s=12, ec="#333333", lw=0.3)
    ax.set_xlabel(f"PC1 ({100 * ve[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * ve[1]:.1f}%)")
    fig.colorbar(sc, ax=ax, label="UPF (% energy)", fraction=0.05)
    pl.header(ax, "Metabolome PCA", [f"{X.shape[1]:,} features, n = {X.shape[0]}"])
    pl.panel_label(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    pm = res("07_metab_permanova.csv").sort_values("R2")
    upfterms = {"UPF%", "UPF quartile (3 df)", "High vs Low"}
    y = np.arange(len(pm))
    ax.hlines(y, 0, 100 * pm.R2, color="#888888", lw=0.8)
    ax.scatter(100 * pm.R2, y, s=18, color=["#C0392B" if f in upfterms else "#444444" for f in pm.factor])
    ax.set_yticks(y)
    ax.set_yticklabels(pm.factor)
    for yi, p in zip(y, pm.p):
        ax.text(1.02, yi, pl.fmt_p(p), transform=ax.get_yaxis_transform(), fontsize=5, va="center")
    ax.set_xlabel("Metabolome variance explained (R², %)")
    pl.header(ax, "Metabolome PERMANOVA", ["Marginal | age, sex (age, sex unadjusted)"])
    pl.panel_label(ax, "b", x=-0.45)

    feat = res("07_metab_features_UPF.csv")
    ax = fig.add_subplot(gs[1, 0])
    s = np.sign(feat.rho) * -np.log10(feat.p)
    col = np.where(feat.p >= 0.05, "#C8C8C8", np.where(feat.rho > 0, pl.POS, pl.NEG))
    ax.scatter(feat.mz, s, s=3, c=col, lw=0)
    for v in (-np.log10(0.05), np.log10(0.05)):
        ax.axhline(v, ls=":", color="#777777", lw=0.5)
    ax.axhline(0, color="black", lw=0.4)
    ax.set_xlabel("m/z")
    ax.set_ylabel("Signed −log$_{10}$ P (Spearman, UPF%)")
    pl.header(ax, "Features vs UPF%", [f"minimum q = {feat.q.min():.2f}; {(feat.p < 0.05).sum()} of {len(feat):,} "
                                       f"features P < 0.05"])
    pl.panel_label(ax, "c")

    ax = fig.add_subplot(gs[1, 1])
    pr = res("08_prediction.csv")
    if pr is not None:
        pr = pr.iloc[::-1]
        y = np.arange(len(pr))
        ax.scatter(pr.Q2, y, s=18, color=["#6A1B3A" if p < 0.05 else "#E07A5F" for p in pr.p_Q2], zorder=3)
        ax.hlines(y, 0, pr.Q2, color="#999999", lw=0.6)
        ax.scatter(pr.null95_Q2, y, marker="|", s=60, color="black")
        ax.axvline(0, color="#666666", lw=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{b} (n = {n})" for b, n in zip(pr.block, pr.n)])
        for yi, p in zip(y, pr.p_Q2):
            ax.text(1.02, yi, pl.fmt_p(p), transform=ax.get_yaxis_transform(), fontsize=5, va="center")
        ax.set_xlabel("Cross-validated Q² (ridge)")
        pl.header(ax, "Prediction of continuous UPF%", ["points, observed; ticks, 95th percentile of the permutation null"])
    pl.panel_label(ax, "d", x=-0.6)

    rows = res("11_metabolite_rows_fig6e.csv")
    if rows is not None:
        ax = fig.add_subplot(gs[2, :])
        hv = cfg["heatmap_host_variables"]
        mat = rows.pivot_table(index="feature", columns="var", values="rho").reindex(columns=hv)
        pm = rows.pivot_table(index="feature", columns="var", values="p").reindex_like(mat)
        qm = rows.pivot_table(index="feature", columns="var", values="q").reindex_like(mat)
        order = leaves_list(linkage(mat.fillna(0).values, "ward"))
        mat, pm, qm = mat.iloc[order], pm.iloc[order], qm.iloc[order]
        im = pl.heatmap(ax, mat, pm, qm, vmax=0.6, q_cut=0.10)
        ax.yaxis.tick_right()
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.25, label="Spearman ρ", location="left")
        ax.set_title(f"Fecal metabolome: {len(mat)} annotated features vs host variables", loc="left",
                     fontweight="bold")
        pl.panel_label(ax, "e", x=-0.12, y=1.01)
    pl.save(fig, fig_path(cfg, "Fig6"))


for name, fn in [("Fig. 1b", fig1), ("Fig. 2", fig2), ("Fig. 3", fig3), ("Fig. 4", fig4), ("Fig. 5", fig5),
                 ("Fig. 6", fig6)]:
    print(name)
    try:
        fn()
    except Exception as e:                       # one figure failing should not stop the others
        print(f"  failed: {type(e).__name__}: {e}")
print(f"figures written to {cfg['paths']['figures']}")
