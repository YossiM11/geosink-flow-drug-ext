"""Simple baselines. Each predicts treated cells from a set of DMSO cells.

no_change        the DMSO cells themselves (the drug does nothing)
train_mean       DMSO cells + the average expression shift over all training drugs (ignores which drug)
latent_additive  decode(encode(DMSO cells) + delta(c)), where delta is a ridge regression from the drug
                 embedding c to that drug's mean latent shift, fitted on training drugs (one per embedding)
"""
import numpy as np
import torch
from sklearn.linear_model import Ridge

from drugembed.constants import DMSO


class Baselines:
    def __init__(self, adata, heldout, ae, tables, alpha=1.0):
        X, labels = np.asarray(adata.X, np.float32), adata.obs["drug"].to_numpy()
        self.train_drugs = sorted(set(labels) - {DMSO} - set(heldout))
        ctrl = labels == DMSO
        self.train_shift = np.mean([X[labels == d].mean(0) for d in self.train_drugs], 0) - X[ctrl].mean(0)
        self.ae, self.tables = ae, tables
        Z = self._encode(X)
        dz = np.stack([Z[labels == d].mean(0) - Z[ctrl].mean(0) for d in self.train_drugs])
        self.ridge = {e: Ridge(alpha=alpha).fit(np.stack([self._c(e, d) for d in self.train_drugs]), dz)
                      for e in tables}

    def _c(self, emb, drug):
        t = self.tables[emb]
        return np.asarray(t[drug], float) if drug in t else np.zeros(len(next(iter(t.values()))))

    def _encode(self, X):
        dev = next(self.ae.parameters()).device
        with torch.no_grad():
            return self.ae.encode(torch.as_tensor(X, device=dev)).cpu().numpy()

    def predict(self, name, x_ctrl, drug, emb=None):
        if name == "no_change":
            return x_ctrl
        if name == "train_mean":
            return x_ctrl + self.train_shift
        if name == "latent_additive":
            z = self._encode(x_ctrl) + self.ridge[emb].predict(self._c(emb, drug)[None])[0]
            dev = next(self.ae.parameters()).device
            with torch.no_grad():
                return self.ae.decode(torch.as_tensor(z, dtype=torch.float32, device=dev)).cpu().numpy()
        raise ValueError(name)
