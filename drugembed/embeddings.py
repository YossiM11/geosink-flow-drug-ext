"""Drug embeddings: builders that return {drug: vector}, and the DrugEmbedder module
that the flow model calls to get the condition vector c for a batch.
A drug missing from a table (e.g. no L1000 signature) gets the zero vector, like DMSO."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

from drugembed.constants import DMSO, LINCS_COMPOUNDS_URL, L1000_FIGSHARE_ARTICLE, MOLECULESTM_REPO, MOLECULESTM_CKPT


class DrugEmbedder(nn.Module):
    """Condition embedding for LitFMCond.

    forward(labels) -> one vector of size emb_dim for the batch (all labels are the
    same drug). DMSO, and any drug missing from the table, get a zero vector.
    """

    def __init__(self, table: dict):
        super().__init__()
        self.names = sorted(table)
        self.index = {n: i for i, n in enumerate(self.names)}
        mat = np.stack([np.asarray(table[n], dtype=np.float32) for n in self.names])
        self.register_buffer("table", torch.from_numpy(mat))   # moves to GPU with the model
        self.emb_dim = int(mat.shape[1])

    def forward(self, labels):
        drug = labels[0]
        if drug == DMSO or drug not in self.index:
            return torch.zeros(self.emb_dim, device=self.table.device)
        return self.table[self.index[drug]]


def _reduce(table, dim, seed=0):
    """Standardize, then PCA to `dim` over all drugs (no labels used), so methods are comparable."""
    names = sorted(table)
    mat = StandardScaler().fit_transform(np.stack([table[n] for n in names]))
    k = min(dim, mat.shape[0] - 1, mat.shape[1])
    red = PCA(n_components=k, random_state=seed).fit_transform(mat)
    red = np.hstack([red, np.zeros((len(names), dim - k))])     # pad if fewer drugs than dim
    return {n: red[i] for i, n in enumerate(names)}


def random_emb(all_drugs, dim, seed=0):
    """No-information control: same size as the others, but carries nothing about the drug."""
    rng = np.random.default_rng(seed)
    return {d: rng.normal(size=dim) for d in sorted(all_drugs)}


def moa(all_drugs, moa_csv):
    """One-hot over mechanism-of-action classes: a held-out drug gets its siblings' vector."""
    m = pd.read_csv(moa_csv).drop_duplicates("sm_name").set_index("sm_name")["moa"]
    labels = {d: str(m.get(d, "unknown")) for d in all_drugs}
    classes = sorted(set(labels.values()))
    eye = np.eye(len(classes))
    return {d: eye[classes.index(l)] for d, l in labels.items()}


def chemberta(smiles: dict, dim, model_name="seyonec/ChemBERTa-zinc-base-v1"):
    """Mean-pooled ChemBERTa embedding of each SMILES (model downloaded from Hugging Face)."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out = {}
    with torch.no_grad():
        for d, s in smiles.items():
            h = model(**tok(s, return_tensors="pt", truncation=True, max_length=512)).last_hidden_state[0]
            out[d] = h.mean(0).numpy()
    return _reduce(out, dim)


def l1000(smiles: dict, dim, cache_dir):
    """LINCS L1000 consensus signatures (Himmelstein et al., figshare 3085426): one z-score vector
    per compound over 7,467 genes (978 measured + inferred). Drugs are matched to Broad pert_ids
    with CLUE's compoundinfo table, by name first, then by InChIKey (first block) from the SMILES.
    Unmatched drugs are left out of the table, so they get the zero vector. Cached on Drive."""
    import json, urllib.request
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    cache_dir = Path(cache_dir)
    info = pd.read_csv(LINCS_COMPOUNDS_URL, sep="\t", usecols=["pert_id", "cmap_name", "inchi_key"]).dropna()
    by_name = {str(n).lower(): p[:13] for n, p in zip(info["cmap_name"], info["pert_id"])}
    by_key = {str(k)[:14]: p[:13] for k, p in zip(info["inchi_key"], info["pert_id"])}
    pert = {}
    for d, s in smiles.items():
        names = [d, d.split(" (")[0], d[d.find("(") + 1:-1] if "(" in d else ""]
        p = next((by_name[n.lower()] for n in names if n.lower() in by_name), None)
        mol = Chem.MolFromSmiles(s) if p is None else None
        if mol is not None:
            p = by_key.get(Chem.MolToInchiKey(mol)[:14])
        if p:
            pert[d] = p

    sig_file = cache_dir / "l1000_consensus_subset.csv"
    if not sig_file.exists():
        raw = cache_dir / "consensi-pert_id.tsv.bz2"
        if not raw.exists():
            files = json.load(urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{L1000_FIGSHARE_ARTICLE}/files"))
            f = next(f for f in files if f["name"] == "consensi-pert_id.tsv.bz2")
            print(f"  [l1000] downloading {f['name']} ({f['size'] / 1e9:.2f} GB, once)")
            urllib.request.urlretrieve(f["download_url"], raw)
        want = set(pert.values())
        parts = [ch[ch.iloc[:, 0].str[:13].isin(want)] for ch in pd.read_csv(raw, sep="\t", chunksize=2000)]
        pd.concat(parts).to_csv(sig_file, index=False)
    sig = pd.read_csv(sig_file)
    sig = sig.set_index(sig.columns[0]).groupby(lambda p: p[:13]).mean()
    table = {d: sig.loc[p].to_numpy(float) for d, p in pert.items() if p in sig.index}
    print(f"  [l1000] coverage: {len(table)}/{len(smiles)} drugs have a signature")
    return _reduce(table, dim)


## MoleculeSTM embeddings

class _GINConv(nn.Module):
    """OGB-style GIN layer (the one MoleculeSTM's graph encoder uses)."""

    def __init__(self, d, bond_sizes):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.BatchNorm1d(2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.eps = nn.Parameter(torch.zeros(1))
        self.bond_encoder = BondEncoder(d)

    def forward(self, h, edge_index, edge_attr):
        msg = torch.relu(h[edge_index[0]] + self.bond_encoder(edge_attr))
        return self.mlp((1 + self.eps) * h + torch.zeros_like(h).index_add_(0, edge_index[1], msg))


class _GIN(nn.Module):
    def __init__(self, n_layers, d, atom_sizes, bond_sizes):
        super().__init__()
        self.atom_encoder = AtomEncoder(d)
        self.gnns = nn.ModuleList([_GINConv(d, bond_sizes) for _ in range(n_layers)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(d) for _ in range(n_layers)])

    def forward(self, x, edge_index, edge_attr):
        h = self.atom_encoder(x)
        for i, (gnn, bn) in enumerate(zip(self.gnns, self.batch_norms)):
            h = bn(gnn(h, edge_index, edge_attr))
            if i < len(self.gnns) - 1:
                h = torch.relu(h)
        return h


def moleculestm(smiles: dict, dim):
    """MoleculeSTM graph encoder (Liu et al. 2023; OGB-style GIN, checkpoint from Hugging Face),
    mean-pooled over atoms. Molecules are featurized with OGB's smiles2graph (9 atom, 3 bond features).
    Layer count, width and table sizes are read from the checkpoint itself."""
    from huggingface_hub import hf_hub_download
    from ogb.utils import smiles2graph
    sd = torch.load(hf_hub_download(MOLECULESTM_REPO, MOLECULESTM_CKPT), map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd))
    raw_keys = list(sd)[:8]
    # drop any wrapper prefix (e.g. "molecule_node_model." or "module."): keep the part the GIN knows
    sd = {k[k.find(t):]: v for k, v in sd.items() for t in ("atom_encoder.", "gnns.", "batch_norms.") if t in k}
    try:
        n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("gnns."))
        n_tables = lambda pre: len({k for k in sd if k.startswith(pre)})
        atom = [sd[f"atom_encoder.atom_embedding_list.{i}.weight"].shape[0] for i in range(n_tables("atom_encoder.atom_embedding_list."))]
        bond = [sd[f"gnns.0.bond_encoder.bond_embedding_list.{i}.weight"].shape[0]
                for i in range(n_tables("gnns.0.bond_encoder.bond_embedding_list."))]
        gin = _GIN(n_layers, sd["batch_norms.0.weight"].shape[0], atom, bond)
    except (KeyError, ValueError) as e:
        raise RuntimeError(f"Unexpected MoleculeSTM checkpoint layout ({e!r}). checkpoint keys start: {raw_keys}")
    missing = [k for k in gin.state_dict() if k not in sd and "num_batches" not in k and not k.endswith("eps")]
    if missing:
        raise RuntimeError(f"MoleculeSTM checkpoint does not match the GIN: missing {missing[:5]}. Checkpoint keys start: {raw_keys}")
    gin.load_state_dict(sd, strict=False)
    gin.eval()
    out = {}
    with torch.no_grad():
        for d, s in smiles.items():
            try:
                g = smiles2graph(s)
            except Exception:
                print(f"  [moleculestm] could not parse SMILES for {d}; left out (zero vector)")
                continue
            x, ei, ea = (torch.as_tensor(g[k], dtype=torch.long) for k in ("node_feat", "edge_index", "edge_feat"))
            out[d] = gin(x, ei, ea).mean(0).numpy()
    return _reduce(out, dim)


def genewalk(all_drugs, targets_csv, vectors_csv):
    """Drug = mean GeneWalk vector (8-d) of its target genes, as the paper does for Perturb-seq genes.
    Drugs with no covered target are left out, so DrugEmbedder gives them a zero vector."""
    vec = pd.read_csv(vectors_csv, index_col=0)
    vec.index = vec.index.str.upper()
    tg = pd.read_csv(targets_csv, keep_default_na=False).set_index("sm_name")["targets"]
    table, missing = {}, []
    for d in all_drugs:
        genes = [g.upper() for g in tg.get(d, "").split("|") if g.upper() in vec.index]
        if genes:
            table[d] = vec.loc[genes].to_numpy().mean(0)
        else:
            missing.append(d)
    print(f"[genewalk] {len(table)}/{len(all_drugs)} drugs embedded; zero vector for: {', '.join(missing) or 'none'}")
    return table


def build_embedding(name, adata, heldout, moa_csv, dim, cache_dir, genewalk_files=None):
    drugs = sorted(set(adata.obs["drug"]) - {DMSO})
    train_drugs = [d for d in drugs if d not in heldout]
    smiles = adata.obs.drop_duplicates("drug").set_index("drug")["SMILES"].to_dict()
    smiles = {d: smiles[d] for d in drugs}
    if name == "random":
        return random_emb(drugs, dim)
    if name == "moa":
        return moa(drugs, moa_csv)
    if name == "chemberta":
        return chemberta(smiles, dim)
    if name == "l1000":
        return l1000(smiles, dim, cache_dir)
    if name == "moleculestm":
        return moleculestm(smiles, dim)
    if name == "genewalk":                      # 8-d, not reduced to dim
        return genewalk(drugs, *genewalk_files)
    raise ValueError(name)


def nearest_training_drugs(table, heldout, k=3):
    """Cosine-nearest training drugs for each held-out drug (a quick sanity check)."""
    train = [d for d in table if d not in heldout]
    T = np.stack([table[d] for d in train]); T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
    rows = {}
    for h in heldout:
        if h not in table:
            rows[h] = "not in table (zero vector)"
            continue
        v = table[h] / (np.linalg.norm(table[h]) + 1e-12)
        sims = T @ v
        rows[h] = ", ".join(f"{train[j]} ({sims[j]:.2f})" for j in np.argsort(-sims)[:k])
    return rows
