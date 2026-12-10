# -----------------------------------------------------------------------------
# Copied from reference/geosink-drug-ot/src/models/models.py (lab code, a694614).
# Changes (drug-ext), each marked "MODIFIED (drug-ext)" below:
#   1. imports renamed `src.` -> `geosink.`
#   2. removed two unused imports (losses.py, torchheat.py) so those files
#      don't need to be copied. No class or function was changed.
# -----------------------------------------------------------------------------
import torch
from torch.utils.data import Sampler
import numpy as np
from typing import Iterator
# MODIFIED (drug-ext): unused import removed (nothing in this file uses it;
# avoids copying src/models/losses.py and src/torchheat.py).
# from src.models.losses import compute_corr, HeatKernelLoss
from torch.nn import TransformerEncoderLayer
from torch import nn
# MODIFIED (drug-ext): unused import removed (see above).
# from src.torchheat import HeatKernelGaussian
from torch.nn import KLDivLoss, MSELoss
from math import sqrt
import lightning as L
import os

DATA_DIR = os.getenv("DATA_DIR", default=None)


class WrapperCondV(torch.nn.Module):
    """Wraps model to torchdyn compatible format."""

    def __init__(self, model, treat_emb):
        super().__init__()
        self.model = model
        self.treat_emb = treat_emb

    def forward(self, t, x, *args, **kwargs):
        return self.model(x, self.treat_emb, t.repeat(x.shape[0]))


class GaussianFourierProjection(torch.nn.Module):
    """
    Gaussian random features for encoding time steps.
    """

    def __init__(self, embed_dim, scale=30.0, device="cpu"):
        super().__init__()
        # Randomly sample weights during initialization. These weights are fixed
        # during optimization and are not trainable.
        self.W = torch.nn.Parameter(
            torch.randn(embed_dim // 2, device=device) * scale, requires_grad=False
        )

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * np.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class ProjConcatEmb(torch.nn.Module):
    def __init__(self, pos_dim, cond_dim, time_dim, dim_emb):
        super().__init__()
        self.dim_emb = dim_emb
        layer = lambda x: torch.nn.Sequential(
            torch.nn.Linear(x, dim_emb), torch.nn.LayerNorm(dim_emb)
        )
        self.w_x = layer(pos_dim)
        self.w_cond = layer(cond_dim)
        self.w_time = layer(time_dim)

    @property
    def out_dim(self):
        return 3 * self.dim_emb

    def forward(self, x, cond, time):
        x = self.w_x(x)
        cond = self.w_cond(cond)
        time = self.w_time(time)
        return torch.cat([x, cond, time], dim=-1)


class CondVectorField(torch.nn.Module):
    def __init__(self, dim, dim_emb_time, dim_emb_cond, w=64, device="cpu", n_layers: int = 4):
        super().__init__()
        self.dim = dim
        self.emb_time = torch.nn.Sequential(
            GaussianFourierProjection(embed_dim=dim_emb_time, device=device),
            torch.nn.Linear(dim_emb_time, dim_emb_time),
        )
        self.proj_concat = ProjConcatEmb(dim, dim_emb_cond, dim_emb_time, w)
        layer = lambda x, y : torch.nn.Sequential(
            torch.nn.Linear(x, y), torch.nn.SELU()
        )
        net_modules = [layer(self.proj_concat.out_dim, w)]
        net_modules += [layer(w, w) for _ in range(n_layers-1)]
        net_modules.append(torch.nn.Linear(w, dim))
        self.net = torch.nn.Sequential(*net_modules)
        self.to(device)

    def forward(self, x, treat_emb, t):
        time_emb = self.emb_time(t)
        treat_emb = treat_emb.squeeze(0).expand(x.size(0), -1)
        aug_state = self.proj_concat(x, treat_emb, time_emb)
        return self.net(aug_state)


class MLPVectorField(torch.nn.Module):
    """Time varying MLP to approximate a vector field."""

    def __init__(
        self, dim, out_dim=None, w=64, activation_fn=torch.nn.SELU(), time_emb_dim=32
    ):
        super().__init__()
        if out_dim is None:
            out_dim = dim

        self.emb_time = torch.nn.Sequential(
            GaussianFourierProjection(embed_dim=time_emb_dim),
            torch.nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim + time_emb_dim, w),
            activation_fn,
            torch.nn.Linear(w, w),
            activation_fn,
            torch.nn.Linear(w, out_dim),
        )

    def forward(self, x, t):
        emb_t = self.emb_time(t)
        state = torch.cat([x, emb_t], dim=-1)
        return self.net(state)


class MLP(torch.nn.Module):
    def __init__(self, dim, out_dim=None, w=64, activation_fn=torch.nn.ReLU()):
        super().__init__()
        if out_dim is None:
            out_dim = dim // 2
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, w),
            activation_fn,
            torch.nn.Linear(w, w),
            activation_fn,
            torch.nn.Linear(w, w),
            activation_fn,
            torch.nn.Linear(w, out_dim),
        )

    def forward(self, x):
        x = self.net(x)
        return x


class BaseAE(torch.nn.Module):
    def __init__(self, dim, emb_dim, w=64, activation_fn=torch.nn.ReLU()):
        super().__init__()
        self.dim = dim
        self.emb_dim = emb_dim

        self.encoder = MLP(dim, emb_dim, w=w, activation_fn=activation_fn)
        self.decoder = MLP(emb_dim, dim, w=w, activation_fn=activation_fn)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x):
        return self.decoder(x)


class AEDist(BaseAE):
    def __init__(
        self,
        dim,
        emb_dim,
        w=64,
        activation_fn=torch.nn.ReLU(),
        dist_reg=True,
        dist_reg_weight=1.0,
        norm_dist_type="log",
    ):
        super().__init__(dim, emb_dim, w=w, activation_fn=activation_fn)
        self.dist_reg = dist_reg
        self.dist_reg_weight = dist_reg_weight
        self.norm_dist_type = norm_dist_type

    def normalize_dist(self, dist):
        if self.norm_dist_type == "log":
            return torch.log(dist + 1e-6)
        elif self.norm_dist_type == "z_score":
            return (dist - dist.mean()) / dist.std()
        elif self.norm_dist_type == "min_max":
            return (dist - dist.min()) / (dist.max() - dist.min())
        else:
            raise NotImplementedError

    def forward(self, x):
        x_emb = self.encoder(x)
        return [self.decode(x_emb), x_emb]

    def loss_function(self, input, output):
        """output are the outputs of forward method (decoder)"""
        loss_recon = torch.tensor(0.0)
        loss_dist = torch.tensor(0.0)
        x_hat, z = output
        x, dist_gt = input

        dist_emb = torch.nn.functional.pdist(z)
        if self.norm_dist_type in ["log", "z_score", "min_max"]:
            dist_gt = self.normalize_dist(dist_gt)
        loss_dist = torch.nn.functional.mse_loss(dist_emb, dist_gt)
        loss_recon = torch.nn.functional.mse_loss(x, x_hat)
        loss = loss_recon + self.dist_reg_weight * loss_dist
        logs = {"recon": loss_recon, "dist": loss_dist}
        logs = {k: v.item() for k, v in logs.items()}
        return loss, logs

    @torch.no_grad()
    def generate(self, x):
        return self.decode(self.encode(x))


class LitAE(L.LightningModule):
    def __init__(self, model, dist_fn, optimizer, lr=1e-3, noise=None):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.lr = lr
        self.save_hyperparameters()
        self.dist_fn = dist_fn
        self.noise = noise

    def configure_optimizers(self):
        return self.optimizer

    def step(self, data, noise=None):
        dist_t, _ = self.dist_fn(data)
        device = data.device
        # only get the upper triangular part of the distance matrix
        dist_t = dist_t[np.triu_indices(dist_t.shape[0], k=1)]
        dist_t = dist_t.float().to(device)
        dist_t = torch.sqrt(dist_t)

        if noise is not None: 
            model_input = data + torch.randn_like(data) * noise
        else:
            model_input = data

        model_output = self.model(model_input)
        loss, logs = self.model.loss_function([data, dist_t], model_output)

        return loss, logs

    def training_step(self, batch):
        batch = batch[0] # NOTE: No label for this task.
        batch_size = batch.shape[0]
        loss, logs = self.step(batch, noise=self.noise)
        self.log("train_loss", loss.item(), logger=True, batch_size=batch_size)
        self.log_dict(logs, logger=True, batch_size=batch_size)
        return {"loss": loss}

    def test_val_step(self, batch, prefix):
        batch = batch[0] # NOTE: No label for this task.
        batch_size = batch.shape[0]
        loss, logs = self.step(batch, noise=None)
        self.log(
            f"{prefix}_loss",
            loss.item(),
            logger=True,
            batch_size=batch_size,
            on_step=False,
            on_epoch=True,
        )
        self.log_dict(
            {f"{prefix}_{k}": v for k, v in logs.items()},
            logger=True,
            on_step=False,
            on_epoch=True,
        )

        return {"loss": loss}

    def validation_step(self, batch):
        return self.test_val_step(batch, "val")

    def test_step(self, batch):
        return self.test_val_step(batch, "test")
