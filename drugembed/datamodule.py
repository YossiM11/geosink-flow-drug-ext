"""Data loaders for the two stages."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split

from drugembed.constants import DMSO


class BinnedDrugBatches(Dataset):
    """Each item is a whole batch for one drug and one pseudotime step k-1 -> k, in the tuple
    format LitFMCond expects: (cells in bin k-1, cells in bin k, [drug]*n, k-1, k).
    Bin 0 is DMSO, so step 1 starts from DMSO cells. Same as Geosinkhorn Flow's PDODataset with bins
    (source = bin k-1, target = bin k). The source cells are redrawn every time a batch is used.
    Without MELD there are 2 bins (0 = DMSO, 1 = all drug cells): one step from t=0 to t=1.
    cell_types (optional): one batch = one drug, one step AND one cell type, with DMSO sources of the
    same cell type, so the OT coupling can never pair cells across cell types."""

    def __init__(self, X, drug_labels, bins, pool, drugs, n_bins, batch_size, drop_last, seed=0, cell_types=None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        labels, bins = np.asarray(drug_labels), np.asarray(bins)
        in_pool = np.zeros(len(labels), bool); in_pool[pool] = True
        cts = np.zeros(len(labels), int) if cell_types is None else np.asarray(cell_types)
        self.rng = np.random.default_rng(seed)
        self.sources, self.batches = {}, []
        for c in np.unique(cts):
            in_c = in_pool & (cts == c)
            ctrl = np.flatnonzero(in_c & (labels == DMSO))
            for d in drugs:
                for k in range(1, n_bins):
                    tgt = np.flatnonzero(in_c & (labels == d) & (bins == k))
                    src = ctrl if k == 1 else np.flatnonzero(in_c & (labels == d) & (bins == k - 1))
                    if len(tgt) == 0 or len(src) == 0:
                        continue
                    self.sources[(d, k, c)] = src
                    tgt = self.rng.permutation(tgt)
                    for i in range(0, len(tgt), batch_size):
                        if drop_last and i > 0 and len(tgt) - i < batch_size:
                            continue      # drop a short last chunk, but keep a bin smaller than one batch
                        self.batches.append((d, k, c, tgt[i:i + batch_size]))
        self.batches = [self.batches[i] for i in self.rng.permutation(len(self.batches))]

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        d, k, c, idx = self.batches[i]
        src_pool = self.sources[(d, k, c)]
        src = self.rng.choice(src_pool, len(idx), replace=len(idx) > len(src_pool))
        return self.X[src], self.X[idx], [d] * len(idx), float(k - 1), float(k)


def flow_loaders(adata, heldout, n_bins, batch_size, val_frac=0.1, seed=0, per_cell_type=True):
    """Train and validation both use TRAINING drugs only: a random val_frac of cells is held back
    for validation (picking checkpoints). Held-out drugs are used only in the final evaluation.
    per_cell_type=True: batches (and so OT couplings) stay within one cell type."""
    labels, bins = adata.obs["drug"].to_numpy(), adata.obs["bin"].to_numpy()
    cts = adata.obs["cell_type"].to_numpy() if per_cell_type else None
    train_drugs = sorted(set(labels) - {DMSO} - set(heldout))
    cand = np.flatnonzero(~np.isin(labels, heldout))
    is_val = np.random.default_rng(seed).random(len(cand)) < val_frac
    train = BinnedDrugBatches(adata.X, labels, bins, cand[~is_val], train_drugs, n_bins, batch_size, True, seed, cts)
    val = BinnedDrugBatches(adata.X, labels, bins, cand[is_val], train_drugs, n_bins, batch_size, False, seed + 1, cts)
    # batch_size=None: each dataset item is already a full batch.
    return DataLoader(train, batch_size=None, shuffle=True), DataLoader(val, batch_size=None, shuffle=False)


def ae_loaders(adata, heldout, batch_size, train_val_split=0.8, seed=0):
    """AE sees training drugs + DMSO only (held-out drugs left out, as in Geosinkhorn Flow's PDO AE).
    batch_size is also the number of cells in each heat-geodesic kNN graph."""
    mask = ~adata.obs["drug"].isin(heldout).to_numpy()
    ds = TensorDataset(torch.as_tensor(adata.X[mask], dtype=torch.float32))
    n_train = int(train_val_split * len(ds))
    tr, va = random_split(ds, [n_train, len(ds) - n_train], generator=torch.Generator().manual_seed(seed))
    return (DataLoader(tr, batch_size=batch_size, shuffle=True, drop_last=True),
            DataLoader(va, batch_size=batch_size, shuffle=False, drop_last=True))
