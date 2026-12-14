"""Score every method on the held-out drugs.

Distances are computed in a fixed PCA-50 space (fitted on training cells), at equal n:
  w2_pred_real / mmd_pred_real   predicted vs real treated cells    main score, lower is better
  w2_dmso_real / mmd_dmso_real   DMSO vs real treated               size of the real effect (= the no-change score)
  w2_real_real / mmd_real_real   two disjoint samples of real cells noise floor (what a perfect model would score)
MMD: unbiased MMD^2 with a sum of RBF kernels at 0.5x, 1x and 2x the median DMSO-real distance
(one bandwidth per drug, group and rep, shared by all methods).
Correlations, on the drug's top-n DE genes (Welch t, real drug vs DMSO, all cells of the group):
  pearson / spearman of delta_pred = mean(pred) - mean(DMSO) vs delta_real = mean(real) - mean(DMSO)
  (Pearson: direction and size of the changes; Spearman: ranking of the most-changed genes)
Each drug is scored on all cells ("all") and on each cell type separately.
"""
import numpy as np
import ot
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from tqdm.auto import tqdm

from drugembed.constants import DMSO


def _w2(x, y):
    M = ot.dist(x, y)  # squared euclidean
    return float(np.sqrt(ot.emd2(ot.unif(len(x)), ot.unif(len(y)), M, numItermax=1_000_000)))


def _mmd(x, y, scales):
    """Unbiased MMD^2 with a sum of RBF kernels exp(-|a-b|^2 / (2 s^2)), s in scales."""
    def k(a, b):
        d2 = ot.dist(a, b)
        return sum(np.exp(-d2 / (2 * s ** 2)) for s in scales)
    n, m = len(x), len(y)
    kxx, kyy = k(x, x), k(y, y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                 - 2 * k(x, y).mean())


def predict_flow(flow, x_ctrl, drug, t_end, steps_per_unit=10):
    """Push DMSO cells through the flow from t=0 to t_end and decode. With MELD bins (t_end > 1),
    equal numbers of cells are read out at t = 1, 2, ..., t_end, so the prediction covers the whole
    treated population (all bins), not only the most-affected bin."""
    flow.eval()
    with torch.no_grad():
        traj, _ = flow.generate_trajectories(torch.as_tensor(x_ctrl).to(flow.device), [drug], float(t_end),
                                             n_steps=steps_per_unit * t_end + 1)
    t_idx = steps_per_unit * (1 + np.arange(len(x_ctrl)) % t_end)
    return traj.cpu().numpy()[t_idx, np.arange(len(x_ctrl))]


def evaluate(methods, adata, heldout, metrics=("w2", "mmd", "corr"), reps=3, max_cells=300,
             min_cells=20, n_de=50, n_pca=50, seed=0):
    """methods: list of (info dict, predict(x_ctrl, drug) -> predicted cells in gene space)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(adata.X, dtype=np.float32)
    labels, ct = adata.obs["drug"].to_numpy(), adata.obs["cell_type"].to_numpy()
    pca = PCA(n_components=n_pca, random_state=0).fit(X[~np.isin(labels, heldout)])
    rows = []
    for d in tqdm(heldout, desc="evaluating"):
        for g in ["all"] + sorted(set(ct)):
            sel = np.ones(len(ct), bool) if g == "all" else ct == g
            real, ctrl = np.flatnonzero(sel & (labels == d)), np.flatnonzero(sel & (labels == DMSO))
            m = min(len(real) // 2, len(ctrl) // 2, max_cells)   # two disjoint samples of real cells and of DMSO
            if m < min_cells:
                continue
            mu_ctrl = X[ctrl].mean(0)
            if "corr" in metrics:
                a, b = X[real], X[ctrl]
                t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)
                de = np.argsort(-np.abs(t))[:n_de]
                d_real = a.mean(0)[de] - mu_ctrl[de]
            for r in range(reps):
                pr = rng.permutation(real); R, R2 = pr[:m], pr[m:2 * m]       # R = target, R2 = noise-floor sample
                pc = rng.permutation(ctrl); C, D = pc[:m], pc[m:2 * m]        # C = input, D = DMSO reference
                Rp, R2p, Dp = pca.transform(X[R]), pca.transform(X[R2]), pca.transform(X[D])
                ref = {}
                if "w2" in metrics:
                    ref.update(w2_dmso_real=_w2(Dp, Rp), w2_real_real=_w2(R2p, Rp))
                if "mmd" in metrics:
                    scales = np.median(np.sqrt(ot.dist(Dp, Rp))) * np.array([0.5, 1.0, 2.0])
                    ref.update(mmd_dmso_real=_mmd(Dp, Rp, scales), mmd_real_real=_mmd(R2p, Rp, scales))
                for info, predict in methods:
                    P = predict(X[C], d)
                    Pp = pca.transform(P)
                    row = dict(drug=d, group=g, rep=r, n_cells=m, **info, **ref)
                    if "w2" in metrics:
                        row["w2_pred_real"] = _w2(Pp, Rp)
                    if "mmd" in metrics:
                        row["mmd_pred_real"] = _mmd(Pp, Rp, scales)
                    if "corr" in metrics:
                        d_pred = P.mean(0)[de] - mu_ctrl[de]
                        row.update(pearson=pearsonr(d_pred, d_real)[0], spearman=spearmanr(d_pred, d_real)[0])
                    rows.append(row)
    return pd.DataFrame(rows)
