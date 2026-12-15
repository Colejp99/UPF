"""Step 0: merge per-run QIIME 2 outputs into one table per site and screen for adapter-derived ASVs.

Samples were sequenced in two runs. Each run was denoised separately with DADA2 (q2-dada2 2023.5.0,
hashed feature IDs = MD5 of the ASV sequence), so identical ASVs share an ID across runs and the tables
can be merged by feature ID.

Inputs (paths.qiime_runs):
  {site}_run{k}_table.qza            DADA2 feature table of run k
  {site}_run{k}_rep_seqs.qza         DADA2 representative sequences of run k (optional)
  {site}_run{k}_dada2_stats.qza      DADA2 denoising statistics of run k (optional, summarised only)
  {site}_taxonomy.(qza|tsv), {site}_rooted_tree.(qza|nwk)   copied unchanged if present

Untrimmed-read screen: after primer removal an ITS1 ASV should begin immediately downstream of the ITS1
primer. An ASV whose first `adapter_screen.window` bases still contain any of `adapter_screen.motifs`
(the ITS1 primer itself, the upstream ITS1F primer, or the 3' end of the Illumina P5 adapter) comes from
reads whose primer was not removed. These arise when the anchored primer trim (cutadapt
--p-front-f ^PRIMER) is run without --p-discard-untrimmed: reads that start with adapter or another
primer instead of the target primer pass untrimmed into DADA2 and form separate ASVs. Such ASVs are
flagged; when adapter_screen.remove is true they are dropped before the merged table is written. ASVs of
a run without representative sequences cannot be screened and are reported as unscreened. The motifs do
not occur in the 16S V4 amplicons.

Outputs
  paths.qiime_exports/{site}_table.biom      merged feature table (input to step 3)
  paths.qiime_exports/{site}_rep_seqs.fasta  merged representative sequences (where available)
  paths.sequencing_runs                      participant, site, run
  results/00_run_summary.csv                 samples, reads, ASVs and adapter-derived share per site/run
  results/00_adapter_screen_samples.csv      per-sample read share of adapter-derived ASVs
  results/00_dada2_stats.csv                 DADA2 read tracking for runs that supplied statistics
"""
import io
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out  # noqa: E402
from upf.data import participant_id  # noqa: E402


def qza_member(path: Path, suffix: str) -> bytes:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("/data/" + suffix))
        return z.read(name)


def read_table(path: Path) -> pd.DataFrame:
    import biom
    with tempfile.NamedTemporaryFile(suffix=".biom") as tmp:
        tmp.write(qza_member(path, "feature-table.biom"))
        tmp.flush()
        t = biom.load_table(tmp.name).to_dataframe(dense=True)
    return t.astype(float)  # features x samples


def read_fasta(path: Path) -> pd.Series:
    text = qza_member(path, "dna-sequences.fasta").decode()
    recs = re.findall(r">(\S+)[^\n]*\n([^>]+)", text)
    return pd.Series({k: s.replace("\n", "").strip() for k, s in recs})


cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
rdir = Path(cfg["paths"]["qiime_runs"])
xdir = Path(cfg["paths"]["qiime_exports"])
scr = cfg["adapter_screen"]
if not rdir.exists() or not any(rdir.glob("*_run*_table.qza")):
    print(f"no per-run tables in {rdir}; step 3 reads {xdir} directly")
    sys.exit(0)
xdir.mkdir(parents=True, exist_ok=True)

summary, per_sample, stats, runs = [], [], [], []
for site in cfg["sites"]:
    files = sorted(rdir.glob(f"{site}_run*_table.qza"), key=lambda p: int(re.search(r"_run(\d+)_", p.name)[1]))
    if not files:
        continue
    tables, seqs = [], []
    for f in files:
        k = int(re.search(r"_run(\d+)_", f.name)[1])
        t = read_table(f)
        sf = rdir / f"{site}_run{k}_rep_seqs.qza"
        s = read_fasta(sf) if sf.exists() else None
        if s is not None:
            seqs.append(s)
            adapter = [i for i in t.index if any(m in s.get(i, "")[: scr["window"]] for m in scr["motifs"])]
            share = t.loc[adapter].sum() / t.sum().replace(0, np.nan)
        else:
            adapter, share = None, pd.Series(np.nan, index=t.columns)
        for sid in t.columns:
            pid = participant_id(sid, cfg)
            runs.append(dict(participant=pid, site=site, run=k))
            per_sample.append(dict(site=site, run=k, sample=sid, reads=t[sid].sum(),
                                   untrimmed_read_share=share.get(sid),
                                   reads_after_removal=t[sid].sum() - (t.loc[adapter, sid].sum() if adapter else 0)))
        summary.append(dict(site=site, run=k, samples=t.shape[1], reads=t.values.sum(), asvs=t.shape[0],
                            rep_seqs=s is not None,
                            untrimmed_asvs=len(adapter) if adapter is not None else np.nan,
                            untrimmed_read_share=(t.loc[adapter].values.sum() / t.values.sum()) if adapter is not None else np.nan))
        if adapter and scr.get("remove", False):
            t = t.drop(index=adapter)
        tables.append(t)
        stf = rdir / f"{site}_run{k}_dada2_stats.qza"
        if stf.exists():
            st = pd.read_csv(io.BytesIO(qza_member(stf, "stats.tsv")), sep="\t", skiprows=[1])
            st.insert(0, "run", k)
            st.insert(0, "site", site)
            stats.append(st)
    dup = set.intersection(*[set(t.columns) for t in tables]) if len(tables) > 1 else set()
    if dup:
        raise ValueError(f"{site}: samples present in more than one run: {sorted(dup)}")
    merged = pd.concat(tables, axis=1).fillna(0)
    merged = merged.loc[merged.sum(axis=1) > 0]
    import biom
    b = biom.Table(merged.values, observation_ids=list(merged.index), sample_ids=list(merged.columns))
    for old in xdir.glob(f"{site}_table.*"):
        old.unlink()
    with biom.util.biom_open(str(xdir / f"{site}_table.biom"), "w") as fh:
        b.to_hdf5(fh, "merged runs")
    if seqs:
        allseq = pd.concat(seqs)
        allseq = allseq[~allseq.index.duplicated()].reindex(merged.index).dropna()
        for old in xdir.glob(f"{site}_rep_seqs.*"):
            old.unlink()
        (xdir / f"{site}_rep_seqs.fasta").write_text("".join(f">{i}\n{s}\n" for i, s in allseq.items()))
    for extra in list(rdir.glob(f"{site}_taxonomy.*")) + list(rdir.glob(f"{site}_rooted_tree.*")):
        shutil.copy(extra, xdir / extra.name)
    print(f"{site}: {merged.shape[1]} samples, {merged.shape[0]} ASVs from {len(tables)} run(s)")

pd.DataFrame(runs).drop_duplicates(["participant", "site"]).to_csv(cfg["paths"]["sequencing_runs"], index=False)
pd.DataFrame(summary).to_csv(out(cfg, "00_run_summary.csv"), index=False)
pd.DataFrame(per_sample).to_csv(out(cfg, "00_adapter_screen_samples.csv"), index=False)
if stats:
    pd.concat(stats).to_csv(out(cfg, "00_dada2_stats.csv"), index=False)
print(pd.DataFrame(summary).to_string(index=False))
