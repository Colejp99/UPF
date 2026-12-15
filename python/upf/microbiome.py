"""Microbiome data handling: QIIME 2 exports, rarefaction, alpha/beta diversity, CLR."""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from skbio import TreeNode
from skbio.diversity import alpha as skalpha
from skbio.diversity import beta_diversity

RANKS = ["d", "p", "c", "o", "f", "g", "s"]
RANK_NAMES = dict(d="Domain", p="Phylum", c="Class", o="Order", f="Family", g="Genus", s="Species")


# ----------------------------------------------------------------------------- loading
def _qza_member(path: Path, suffix: str) -> bytes:
    """Read the data file of a QIIME 2 artifact (.qza is a zip archive) without QIIME 2 installed."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if "/data/" in n and n.endswith(suffix)]
        if not names:
            raise FileNotFoundError(f"{path}: no data/*{suffix}")
        return z.read(names[0])


def _find(qdir: Path, stem: str, exts: list[str]) -> Path | None:
    for e in exts:
        f = Path(qdir) / f"{stem}{e}"
        if f.exists():
            return f
    return None


def load_table(qdir: Path, site: str, id_map=None) -> pd.DataFrame:
    """Feature table as samples x features. Accepts {site}_table.qza, .biom or .tsv (biom convert --to-tsv).
    `id_map` converts sample IDs (e.g. 'UPF001-F') to participant IDs."""
    f = _find(qdir, f"{site}_table", [".qza", ".biom", ".tsv"])
    if f is None:
        raise FileNotFoundError(f"no feature table for {site} in {qdir}")
    if f.suffix == ".tsv":
        t = pd.read_csv(f, sep="\t", skiprows=1, index_col=0).T
    else:
        import biom
        if f.suffix == ".qza":
            with tempfile.NamedTemporaryFile(suffix=".biom") as tmp:
                tmp.write(_qza_member(f, "feature-table.biom"))
                tmp.flush()
                b = biom.load_table(tmp.name)
        else:
            b = biom.load_table(str(f))
        t = b.to_dataframe(dense=True).T
    t = t.astype(float)
    t.columns = t.columns.astype(str)
    t.columns.name = "feature"
    if id_map is not None:
        t.index = [id_map(i) for i in t.index]
        t = t.loc[[i is not None for i in t.index]]
    t.index.name = "id"
    return t


def load_taxonomy(qdir: Path, site: str) -> pd.Series | None:
    f = _find(qdir, f"{site}_taxonomy", [".qza", ".tsv"])
    if f is None:
        return None
    if f.suffix == ".qza":
        tx = pd.read_csv(io.BytesIO(_qza_member(f, "taxonomy.tsv")), sep="\t", index_col=0)
    else:
        tx = pd.read_csv(f, sep="\t", index_col=0)
    tx.index = tx.index.astype(str)
    return tx["Taxon"]


def load_tree(qdir: Path, site: str) -> TreeNode | None:
    f = _find(qdir, f"{site}_rooted_tree", [".qza", ".nwk"])
    if f is None:
        return None
    text = _qza_member(f, "tree.nwk").decode() if f.suffix == ".qza" else f.read_text()
    return TreeNode.read(io.StringIO(text), format="newick", convert_underscores=False)


def load_sequences(qdir: Path, site: str) -> pd.Series | None:
    f = _find(qdir, f"{site}_rep_seqs", [".qza", ".fasta"])
    if f is None:
        return None
    text = _qza_member(f, "dna-sequences.fasta").decode() if f.suffix == ".qza" else f.read_text()
    seqs, name = {}, None
    for line in text.splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = ""
        elif name:
            seqs[name] += line.strip()
    return pd.Series(seqs)


def parse_taxon(s: str) -> dict:
    out = {}
    for part in str(s).split(";"):
        part = part.strip()
        if "__" in part:
            r, name = part.split("__", 1)
            name = name.strip()
            if name and not name.lower().startswith(("uncultured", "unknown", "unidentified")):
                out[r] = name
    return out


def genus_label(s: str) -> str:
    """Genus name, or 'unclassified <lowest assigned rank>' when the genus is not assigned."""
    p = parse_taxon(s)
    if "g" in p:
        return p["g"]
    for r in reversed(RANKS[:5]):
        if r in p:
            return f"unclassified {p[r]}"
    return "unclassified"


def remove_organelles(table: pd.DataFrame, taxonomy: pd.Series) -> pd.DataFrame:
    tx = taxonomy.reindex(table.columns).fillna("")
    bad = tx.str.contains("Chloroplast|Mitochondria", case=False)
    return table.loc[:, ~bad.values]


def aggregate_genus(table: pd.DataFrame, taxonomy: pd.Series) -> pd.DataFrame:
    labels = taxonomy.reindex(table.columns).fillna("").map(genus_label)
    return table.T.groupby(labels.values).sum().T


def genus_lineage(taxonomy: pd.Series) -> pd.DataFrame:
    rows = {}
    for s in taxonomy:
        p = parse_taxon(s)
        rows.setdefault(genus_label(s), {RANK_NAMES[r]: p.get(r, "") for r in "pcof"})
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- rarefaction
def rarefy_once(counts: pd.DataFrame, depth: int, rng: np.random.Generator) -> pd.DataFrame:
    keep = counts.sum(axis=1) >= depth
    c = counts.loc[keep].astype(np.int64)
    out = np.vstack([rng.multivariate_hypergeometric(row, depth) for row in c.values])
    return pd.DataFrame(out, index=c.index, columns=c.columns)


def alpha_rarefied(counts: pd.DataFrame, depth: int, n_iter: int, rng: np.random.Generator,
                   tree: TreeNode | None = None) -> pd.DataFrame:
    """Mean Shannon (bits), Chao1, observed ASVs and Faith's PD over `n_iter` rarefactions."""
    acc = []
    for _ in range(n_iter):
        r = rarefy_once(counts, depth, rng)
        d = pd.DataFrame(index=r.index)
        d["shannon"] = [skalpha.shannon(x, base=2) for x in r.values]
        d["chao1"] = [skalpha.chao1(x) for x in r.values]
        d["observed"] = (r > 0).sum(axis=1)
        if tree is not None:
            tips = {t.name for t in tree.tips()}
            cols = [c for c in r.columns if c in tips]
            d["faith_pd"] = [skalpha.faith_pd(x, taxa=cols, tree=tree) for x in r[cols].values]
        acc.append(d)
    return sum(acc) / len(acc)


def braycurtis_rarefied(counts: pd.DataFrame, depth: int, n_iter: int,
                        rng: np.random.Generator) -> pd.DataFrame:
    acc = None
    for _ in range(n_iter):
        r = rarefy_once(counts, depth, rng)
        dm = beta_diversity("braycurtis", r.values, ids=list(r.index)).to_data_frame()
        acc = dm if acc is None else acc + dm
    return acc / n_iter


# ----------------------------------------------------------------------------- compositional
def multiplicative_replacement(x: np.ndarray, delta: float | None = None) -> np.ndarray:
    """Martin-Fernandez multiplicative zero replacement on closed rows."""
    x = np.asarray(x, dtype=float)
    x = x / x.sum(axis=1, keepdims=True)
    D = x.shape[1]
    delta = (1 / D) ** 2 if delta is None else delta
    z = x == 0
    nz = z.sum(axis=1, keepdims=True)
    return np.where(z, delta, x * (1 - nz * delta))


def clr(table: pd.DataFrame) -> pd.DataFrame:
    x = multiplicative_replacement(table.values)
    lx = np.log(x)
    return pd.DataFrame(lx - lx.mean(axis=1, keepdims=True), index=table.index, columns=table.columns)


def prevalence_filter(table: pd.DataFrame, min_prev: float, other: bool = False) -> pd.DataFrame:
    prev = (table > 0).mean(axis=0)
    keep = table.loc[:, prev >= min_prev]
    if other:
        keep = keep.copy()
        keep["Other"] = table.loc[:, prev < min_prev].sum(axis=1)
    return keep


def relative_abundance(table: pd.DataFrame) -> pd.DataFrame:
    return table.div(table.sum(axis=1), axis=0)
