"""Metric flow matching (Kapusniak et al. 2024, "Metric Flow Matching"), RBF metric version.

Straight-line flow matching moves each cell along x_t = (1-t) x0 + t x1. Metric flow matching
bends that path toward the data:  x_t = (1-t) x0 + t x1 + t(1-t) phi(x0, x1, t),
with velocity u_t = x1 - x0 + (1-2t) phi + t(1-t) dphi/dt.
phi is trained once, before the flows, to make paths short under a metric that is cheap on the
data and expensive off it: G(z) = I / (h(z) + eps), with h ~ 1 near training cells, ~ 0 elsewhere.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from tqdm.auto import tqdm
from torchcfm.optimal_transport import OTPlanSampler

from geosink.models.cond_sampler import UOTConditionalFlowMatcher


class RBFMetric(nn.Module):
    """h(z) = sum_k w_k exp(-lam_k ||z - c_k||^2 / 2), centers c_k from k-means on latent cells."""

    def __init__(self, Z, n_centers=100, kappa=1.0, eps=1e-3, seed=0):
        super().__init__()
        km = KMeans(n_centers, n_init=3, random_state=seed).fit(Z)
        sig = np.array([np.linalg.norm(Z[km.labels_ == k] - c, axis=1).mean() + 1e-6
                        for k, c in enumerate(km.cluster_centers_)])
        self.register_buffer("centers", torch.tensor(km.cluster_centers_, dtype=torch.float32))
        self.register_buffer("lam", torch.tensor(0.5 / (kappa * sig) ** 2, dtype=torch.float32))
        self.w = nn.Parameter(torch.zeros(n_centers))
        self.eps = eps

    def h(self, z):
        return (F.softplus(self.w) * torch.exp(-0.5 * self.lam * torch.cdist(z, self.centers) ** 2)).sum(-1)

    def velocity_cost(self, z, u):
        """||u||^2 under G(z)."""
        return (u ** 2).sum(-1) / (self.h(z) + self.eps)


class GeodesicCorrection(nn.Module):
    """phi(x0, x1, t). path() returns x_t and its exact time derivative u_t (forward-mode autodiff)."""

    def __init__(self, dim, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * dim + 1, width), nn.SELU(), nn.Linear(width, width), nn.SELU(),
                                 nn.Linear(width, dim))

    def forward(self, x0, x1, t):
        return self.net(torch.cat([x0, x1, t], -1))

    def path(self, x0, x1, t):          # t: (n, 1)
        phi, dphi = torch.func.jvp(lambda tt: self(x0, x1, tt), (t,), (torch.ones_like(t),))
        x_t = (1 - t) * x0 + t * x1 + t * (1 - t) * phi
        u_t = x1 - x0 + (1 - 2 * t) * phi + t * (1 - t) * dphi
        return x_t, u_t


class MetricUOTCFM(UOTConditionalFlowMatcher):
    """The lab's UOT flow matcher (same pairing and growth model), with the metric path."""

    def __init__(self, phi, **kwargs):
        super().__init__(**kwargs)
        self.phi = phi

    def interpolate(self, x0, x1, t):
        self.phi.to(x0.device)
        with torch.no_grad():
            return self.phi.path(x0, x1, t)


def fit_metric_flow(ae, Z_train, pair_loader, cfg, seed=0):
    """1) fit h to ~1 on latent training cells, 2) train phi on OT-paired (bin k-1, bin k) latent
    cells to minimise the metric length of the path. Everything on CPU (small)."""
    torch.manual_seed(seed)
    Z = torch.as_tensor(Z_train, dtype=torch.float32)
    metric = RBFMetric(Z_train, cfg["n_centers"], cfg["kappa"], cfg["eps"], seed)
    opt = torch.optim.Adam([metric.w], lr=1e-2)
    for _ in range(cfg["metric_steps"]):
        loss = ((1 - metric.h(Z[torch.randint(len(Z), (cfg["batch_size"],))])) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    metric.requires_grad_(False)
    print(f"  metric: mean h on data = {metric.h(Z[:2000]).mean():.2f} (target 1)")

    phi = GeodesicCorrection(Z.shape[1], cfg["phi_width"])
    opt = torch.optim.Adam(phi.parameters(), lr=cfg["lr"])
    ot_exact, step, log = OTPlanSampler(method="exact"), 0, []
    ae = ae.cpu()
    bar = tqdm(total=cfg["phi_steps"], desc="phi (metric path)")
    while step < cfg["phi_steps"]:
        for x0, x1, *_ in pair_loader:
            with torch.no_grad():
                z0, z1 = ot_exact.sample_plan(ae.encode(x0), ae.encode(x1))
            t = torch.rand(len(z0), 1)
            x_t, u_t = phi.path(z0, z1, t)
            loss = metric.velocity_cost(x_t, u_t).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            log.append(loss.item()); step += 1
            bar.update(1); bar.set_postfix(cost=f"{np.mean(log[-50:]):.3f}")
            if step >= cfg["phi_steps"]:
                break
    bar.close()
    print(f"  phi: metric path cost {np.mean(log[:50]):.3f} (start) -> {np.mean(log[-50:]):.3f} (end)")
    return metric, phi.requires_grad_(False).eval()
