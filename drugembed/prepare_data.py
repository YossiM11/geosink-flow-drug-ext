"""3.5 GB h5ad -> small dense h5ad for one donor, all cell types.

Opens the file in backed mode (nothing loaded yet), picks rows using `obs` only,
then loads just those rows. Peak RAM stays a few GB.
"""
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
import scipy.sparse as sp

from drugembed.constants import DMSO


def prepare_data(raw_path, out_path, heldout, donor=None, max_per_drug=500, max_control=6000,
                 min_cells=64, n_hvg=1000, seed=0, min_held=30):
    rng = np.random.default_rng(seed)
    full = ad.read_h5ad(raw_path, backed="r")
    obs = full.obs
    donors = obs["donor_id"].astype(str)
    drugs = obs["sm_name"].astype(str).to_numpy()
    per_donor = pd.crosstab(pd.Series(drugs, name="drug"), donors.to_numpy())
    print("Held-out drug cells per donor:"); print(per_donor.reindex(list(heldout)).fillna(0).astype(int).to_string())
    if donor is None:   # the donor with the most cells among those that have >= min_held cells of every held-out drug
        ok = [d for d in per_donor.columns if (per_donor.reindex(list(heldout)).fillna(0)[d] >= min_held).all()]
        if not ok:
            raise ValueError(f"No donor has >= {min_held} cells of every held-out drug (table above): swap the missing drugs")
        donor = max(ok, key=lambda d: per_donor[d].sum())
    in_donor = (donors == donor).to_numpy()
    counts = pd.Series(drugs[in_donor]).value_counts()
    missing = [d for d in heldout if counts.get(d, 0) < min_held]
    if missing:
        raise ValueError(f"Held-out drugs with < {min_held} cells for donor {donor}: {missing} (table above)")

    # 1. Choose rows: every drug with enough cells, capped.
    keep, dropped = [], []
    for drug, n in counts.items():
        if drug != DMSO and drug not in heldout and n < min_cells:
            dropped.append(f"{drug} ({n})")
            continue
        rows = np.flatnonzero(in_donor & (drugs == drug))
        cap = max_control if drug == DMSO else max_per_drug
        if cap and len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        keep.append(rows)
    keep = np.sort(np.concatenate(keep))
    print(f"Donor {donor}: keeping {len(keep):,} cells, {len(counts) - len(dropped)} conditions. "
          f"Dropped {len(dropped)} drugs with < {min_cells} cells: {dropped}")

    # 2. Load only those rows. X is already log-normalized.
    X = full.X[keep]
    X = sp.csr_matrix(X) if sp.issparse(X) else np.asarray(X)
    cols = [c for c in ["sm_name", "SMILES", "donor_id", "plate_name", "cell_type"] if c in obs.columns]
    sub = ad.AnnData(X=X, obs=obs.iloc[keep][cols].copy(), var=pd.DataFrame(index=full.var_names.astype(str)))
    full.file.close()

    # 3. Highly variable genes, picked on training cells only.
    train = sub[~sub.obs["sm_name"].isin(heldout)].copy()
    sc.pp.highly_variable_genes(train, n_top_genes=n_hvg, flavor="seurat")
    sub = sub[:, train.var["highly_variable"].to_numpy()].copy()

    # 4. Dense float32, simple string columns, 0..n-1 index.
    sub.X = (sub.X.toarray() if sp.issparse(sub.X) else sub.X).astype(np.float32)
    for c in sub.obs.columns:
        sub.obs[c] = sub.obs[c].astype(str)
    sub.obs["drug"] = sub.obs["sm_name"]
    sub.obs.index = [str(i) for i in range(sub.n_obs)]
    sub.uns["settings"] = dict(donor=donor, heldout=list(heldout), max_per_drug=max_per_drug or 0,
                               max_control=max_control, min_cells=min_cells, n_hvg=n_hvg, seed=seed)
    sub.write_h5ad(out_path)
    print(f"Wrote {out_path}: {sub.n_obs:,} cells x {sub.n_vars} genes")
    return sub
