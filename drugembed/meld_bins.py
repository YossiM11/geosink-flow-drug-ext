"""MELD pseudotime bins (Burkhardt et al. 2021), run per cell type and per drug.

For each (cell type, drug): MELD on that drug's cells + DMSO cells of the same type, in a PCA of
that cell type, gives each drug cell a likelihood of "looks treated". Running it per cell type
stops MELD from confusing "different cell type" with "treated". Bins are quantiles WITHIN each
(drug, cell type), so every cell type is spread evenly over bins 1..n_bins-1. DMSO = bin 0.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from tqdm.auto import tqdm

from drugembed.constants import DMSO


def meld_bins(adata, n_bins=5, n_pca=50, max_ctrl=1500, knn=5, seed=0):
    import meld
    rng = np.random.default_rng(seed)
    X = adata.X
    drug = adata.obs["drug"].to_numpy(); ct = adata.obs["cell_type"].to_numpy()
    bins = np.full(adata.n_obs, -1); lik = np.full(adata.n_obs, np.nan)
    bins[drug == DMSO] = 0; lik[drug == DMSO] = 0.0
    for c in np.unique(ct):
        in_c = np.flatnonzero(ct == c)
        Z = np.zeros((adata.n_obs, n_pca), np.float32)
        Z[in_c] = PCA(min(n_pca, len(in_c) - 1), random_state=seed).fit_transform(X[in_c]) if len(in_c) > n_pca else 0
        ctrl = np.flatnonzero((ct == c) & (drug == DMSO))
        ctrl = rng.choice(ctrl, min(max_ctrl, len(ctrl)), replace=False)
        for d in tqdm(np.unique(drug[in_c]), desc=f"MELD {c}"):
            if d == DMSO:
                continue
            di = np.flatnonzero((ct == c) & (drug == d))
            if len(di) < 2 * knn or len(ctrl) < 2 * knn:   # too few cells for a MELD graph: spread evenly over bins
                bins[di] = 1 + (np.arange(len(di)) * (n_bins - 1)) // len(di)
                continue
            lab = np.array(["ctrl"] * len(ctrl) + ["drug"] * len(di))
            dens = meld.MELD(knn=knn, verbose=False).fit_transform(Z[np.r_[ctrl, di]], sample_labels=lab)
            p = meld.utils.normalize_densities(dens)["drug"].to_numpy()[len(ctrl):]
            lik[di] = p
            q = (rankdata(p, method="ordinal") - 1) / len(p)          # 0..1 within (drug, cell type)
            bins[di] = 1 + np.minimum((q * (n_bins - 1)).astype(int), n_bins - 2)
    return bins, lik
