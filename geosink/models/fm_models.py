# -----------------------------------------------------------------------------
# Copied from reference/geosink-drug-ot/src/models/fm_models.py (lab code, a694614).
# Changes (drug-ext), each marked "MODIFIED (drug-ext)" below:
#   1. imports renamed `src.` -> `geosink.`; imports only needed by removed
#      dataset-specific code (seaborn, PDO/CSignal constants, csignal_data,
#      perturb_seq_data, sklearn) are removed.
#   2. REMOVED dataset-specific code: CondEmbedder + one-hot helpers (PDO's
#      6-drug one-hot), csignal_plot_function, LitFMCSignal, LitFMPerturb (+fit_grn).
#   3. LitFMPDO -> LitFMCond: same training/validation logic, but the condition
#      embedding module is passed in (`cond_emb=`) instead of being hard-coded
#      to the PDO one-hot. This is the hook for drug embeddings.
#   4. BaseFM.generate_trajectories gets an optional `t0` (start time), and
#      LitFMCond gets an opt-in flag `val_use_source_time` (default False = lab
#      behaviour). Fixes a time mismatch in pseudo-time-bin validation: training
#      uses t in [source_bin, target_bin], the lab's validation integrates [0, 1].
#   GrowthRateModel, compute_ot and BaseFM's training step are unchanged.
# -----------------------------------------------------------------------------
import os
from typing import Tuple, Optional

import lightning as L
# MODIFIED (drug-ext): matplotlib/seaborn were only used by the removed
# csignal_plot_function.
# import matplotlib.pyplot as plt
import numpy as np
import ot
import pandas as pd
# import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdyn.core import NeuralODE

# MODIFIED (drug-ext): PDO/CSignal constants were only used by the removed
# one-hot embedder and CSignal classes.
# from src.data.constants import (CONTROL_PDO, CSIGNAL_CLONE_INDX_INV,
#                                 CSIGNAL_TREAT_INDX_INV, PDO_SYMBOL_TO_NAME)
from geosink.models.models import WrapperCondV

DATA_DIR = os.getenv("DATA_DIR", default=None)
# MODIFIED (drug-ext): only used by the removed LitFMPerturb.fit_grn.
# from sklearn import linear_model

# MODIFIED (drug-ext): dataset-specific condition embedders, not copied.
# from src.data.csignal_data import CSignalCondEmb
# from src.data.perturb_seq_data import GeneEmbedding


class GrowthRateModel(nn.Module):
    """Growth rate model that predicts mass/growth rate for source points"""
    
    def __init__(self, feature_dims, condition_dims, layers=[64], activation='ReLU', use_time=True):
        super().__init__()
        input_dim = feature_dims + condition_dims + (1 if use_time else 0)
        self.use_time = use_time
        
        mlp = [nn.Linear(input_dim, layers[0]), getattr(nn, activation)()]
        for i in range(len(layers) - 1):
            mlp += [nn.Linear(layers[i], layers[i+1]), getattr(nn, activation)()]
        mlp += [nn.Linear(layers[-1], 1), nn.Softplus()]  # ensure positive output
        self.mlp = nn.Sequential(*mlp)
    
    def forward(self, x, cond=None, t=None):
        if cond is not None:
            if cond.dim() == 1:
                cond = cond.unsqueeze(0)
            if cond.shape[0] != x.shape[0]:
                cond = cond.repeat(x.shape[0], 1)
            x = torch.cat([x, cond], dim=-1)
        
        if self.use_time and t is not None:
            # Handle scalar values (int/float)
            if isinstance(t, (int, float)):
                t = torch.tensor([t], dtype=x.dtype, device=x.device).repeat(x.size(0), 1)
            # Handle 0-dimensional tensors (scalars)
            elif t.dim() == 0:
                t = t.unsqueeze(0).repeat(x.size(0), 1)
            # Handle 1-dimensional tensors
            elif t.dim() == 1:
                if t.size(0) == 1:
                    # Single time value, repeat for batch
                    t = t.repeat(x.size(0), 1)
                else:
                    # Multiple time values, just add dimension
                    t = t.unsqueeze(1)
            
            x = torch.cat([x, t], dim=-1)
        
        out = self.mlp(x)
        return out


def compute_ot(x0, x1):
    M = ot.dist(x0, x1, metric="euclidean")
    a = torch.ones((x0.shape[0],), device=x0.device) / x0.shape[0]
    b = torch.ones((x1.shape[0],), device=x0.device) / x1.shape[0]
    cost_w1 = ot.emd2(a, b, M)
    cost_w2 = torch.sqrt(ot.emd2(a, b, M**2))

    return cost_w1, cost_w2



# MODIFIED (drug-ext): REMOVED `CondEmbedder`, `_create_one_hot_emb` and
# `get_embedding_onehot` (lab lines 84-122). They built a one-hot over the 6 PDO
# drugs, with combinations averaged and controls set to zero. The condition
# embedding is now passed in to LitFMCond; the drug embedders will live in
# drugembed/ (see drugembed/ARCHITECTURE.md).


class BaseFM(L.LightningModule):
    def __init__(
        self,
        model,
        flow_matcher,
        optimizer,
        eval_nsteps: int = 30,
        emb_path=None,
        model_ae=None,
        uncond=False,
        plot_every_n_epochs: int = 20,
        use_growth_model: bool = False,
        growth_model_layers: list = [64, 32],
        growth_model_activation: str = 'ReLU',
        growth_model_use_time: bool = True,
        growth_mass_penalty_weight: float = 0.01,
        **kwargs,
    ):
        super().__init__()
        self.model = model
        self.flow_matcher = flow_matcher
        self.optimizer = optimizer
        self.eval_nsteps = eval_nsteps
        self.model_ae = model_ae
        self.emb_path = emb_path
        self.df_emb = None
        self.uncond = uncond
        self.plot_every_n_epochs = plot_every_n_epochs
        self.use_growth_model = use_growth_model
        self.growth_mass_penalty_weight = growth_mass_penalty_weight
        
        if self.emb_path is not None:
            self.df_emb = pd.read_csv(self.emb_path, sep=";")
        if self.model_ae:
            self.model_ae.eval()
        
        # Initialize growth model if needed
        self.growth_model = None
        if self.use_growth_model:
            # Get dimensions from model and datamodule
            # We'll initialize this after we know the dimensions
            self._growth_model_layers = growth_model_layers
            self._growth_model_activation = growth_model_activation
            self._growth_model_use_time = growth_model_use_time
        
        self.save_hyperparameters()

    @property
    def device(self):
        return next(self.model.parameters()).device

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    def _get_cond_emb(self, treat_idx, **kwargs):
        raise NotImplementedError(
            "This method should be implemented in the child class."
        )

    def get_cond_emb(self, treat_idx, **kwargs):
        treat = self._get_cond_emb(treat_idx)
        if self.uncond:
            treat = torch.zeros_like(treat)
        return treat

    def configure_optimizers(self):
        # If using growth model, combine parameters
        if self.use_growth_model and self.growth_model is not None:
            # Combine model and growth_model parameters
            all_params = list(self.model.parameters()) + list(self.growth_model.parameters())
            # Create new optimizer with combined parameters
            # Get optimizer class and defaults from the original optimizer
            optimizer_class = type(self.optimizer)
            optimizer_kwargs = self.optimizer.defaults.copy()
            optimizer = optimizer_class(all_params, **optimizer_kwargs)
        else:
            optimizer = self.optimizer
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, factor=0.1
                ),
                "monitor": "train_loss",
                "frequency": 10,
            },
        }

    def step(self, batch):
        x_control, x_treat, treat_idx, time, pred_time = batch
        if self.model_ae:
            x_control, x_treat = self._encode_from_ae(x_control, x_treat)
        treat_emb = self.get_cond_emb(treat_idx)

        # Prepare time for growth model query
        t_normalized = None
        if self.use_growth_model and self.growth_model is not None:
            if isinstance(time, torch.Tensor):
                t_normalized = time.clone().to(x_control.device, dtype=x_control.dtype)
            else:
                t_normalized = torch.tensor([time] * len(x_control), device=x_control.device, dtype=x_control.dtype)

        # Sample flow matching trajectory (discrete-pair sampling from OT plan)
        if self.use_growth_model and hasattr(self.flow_matcher, 'growth_model'):
            t, xt, ut = self.flow_matcher.sample_location_and_conditional_flow(
                x_control, x_treat, cond_emb=treat_emb, t=t_normalized, return_noise=False
            )
        else:
            t, xt, ut = self.flow_matcher.sample_location_and_conditional_flow(
                x_control, x_treat, return_noise=False
            )

        t = t * (pred_time - time) + time
        vt = self.model(xt, treat_emb, t)
        fm_loss = torch.mean((vt - ut) ** 2)

        if self.use_growth_model and self.growth_model is not None:
            with torch.enable_grad():
                t_for_growth = t_normalized[0] if len(t_normalized) > 1 else t_normalized
                if isinstance(t_for_growth, torch.Tensor) and t_for_growth.dim() == 0:
                    t_for_growth = t_for_growth.unsqueeze(0)

                mu_raw = self.growth_model(x_control, treat_emb, t_for_growth)
                # Mass penalty: prevents mu_raw from collapsing to -inf (numerical stability)
                growth_mass_weight = getattr(self.flow_matcher, 'growth_mass_weight', 1.0)
                mass_penalty = growth_mass_weight * self.growth_mass_penalty_weight * torch.mean(torch.exp(-mu_raw))

            total_loss = fm_loss + mass_penalty
            return total_loss, fm_loss, mass_penalty

        return fm_loss

    def training_step(self, batch, batch_idx):
        batch_size = batch[0].shape[0]
        step_result = self.step(batch)
        if isinstance(step_result, tuple):
            total_loss, fm_loss, mass_penalty = step_result
            self.log("train_loss", total_loss.item(), logger=True, batch_size=batch_size)
            self.log("train_fm_loss", fm_loss.item(), logger=True, batch_size=batch_size)
            if self.use_growth_model and self.growth_model is not None:
                self.log("train_mass_penalty", mass_penalty.item(), logger=True, batch_size=batch_size)
            return {"loss": total_loss}
        else:
            loss = step_result
            self.log("train_loss", loss.item(), logger=True, batch_size=batch_size)
            return {"loss": loss}

    def test_val_step(self, batch, batch_idx, prefix):
        raise NotImplementedError(
            "This method should be implemented in the child class."
        )

    def validation_step(self, batch, batch_idx):
        return self.test_val_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        return self.test_val_step(batch, batch_idx, "test")

    @torch.no_grad()
    def _encode_from_ae(self, x_control, x_treat):
        if x_treat is not None:
            input_data = torch.cat([x_control, x_treat], dim=0)
            split_output = True
        else:
            input_data = x_control
            split_output = False
        emb = self.model_ae.encode(input_data)
        if split_output:
            x_control, x_treat = emb[: x_control.shape[0]], emb[x_control.shape[0] :]
        else:
            x_control = emb
            x_treat = None
        return x_control, x_treat

    def generate_trajectories(
        self, x, treat_label, time, n_steps: int = 30, backward=False, t0=None
    ):
        treat_emb = self.get_cond_emb(treat_label)
        wrap_model = WrapperCondV(self.model, treat_emb)
        node = NeuralODE(wrap_model, solver="rk4", sensitivity="adjoint")
        # MODIFIED (drug-ext): optional start time `t0`. The lab version always
        # integrates over [0, time]. With pseudo-time bins, a batch going from
        # bin k-1 to bin k is trained at t in [k-1, k] (see `step`), so
        # validating it over [0, 1] queries the vector field at the wrong times.
        # t0=None keeps the lab's behaviour exactly.
        if t0 is None:
            t_span = torch.linspace(0, time, n_steps)
        else:
            t0 = float(t0)
            t_span = torch.linspace(t0, t0 + float(time), n_steps)
        if backward:
            t_span = t_span.flip(0)
        if self.model_ae:
            x, _ = self._encode_from_ae(x, None)
        x_traj = node.trajectory(x, t_span)
        if self.model_ae:
            x_traj_latent = x_traj
            x_traj_ambient = self.model_ae.decode(x_traj)
            return x_traj_ambient, x_traj_latent
        return x_traj, None



# MODIFIED (drug-ext): REMOVED `csignal_plot_function` and `LitFMCSignal`
# (lab lines 320-492). They are specific to the CSignal dataset.


# MODIFIED (drug-ext): renamed from `LitFMPDO`. The training/validation logic
# is the same; the differences are marked below.
class LitFMCond(BaseFM):
    """Conditional flow matching where each batch is one condition (e.g. one drug).

    `cond_emb` is any torch.nn.Module with:
      * an `emb_dim` attribute (int): the condition vector size, and
      * `forward(labels) -> Tensor[emb_dim]`, where `labels` is the batch's list
        of condition labels (all identical, as produced by PDODataset).
    In the lab code this was always the PDO one-hot `CondEmbedder`.
    """

    def __init__(
        self,
        model,
        flow_matcher,
        optimizer,
        cond_emb,  # MODIFIED (drug-ext): new required argument.
        eval_nsteps: int = 30,
        emb_path=None,
        model_ae=None,
        val_use_source_time: bool = False,  # MODIFIED (drug-ext): new opt-in flag.
        **kwargs,
    ):
        super().__init__(
            model=model,
            flow_matcher=flow_matcher,
            optimizer=optimizer,
            eval_nsteps=eval_nsteps,
            emb_path=emb_path,
            model_ae=model_ae,
            **kwargs,
        )
        # MODIFIED (drug-ext): was `CondEmbedder(emb_type="one_hot", ...)`, hard-coded
        # to the 6 PDO drugs. The embedding is now injected (e.g. one-hot, Morgan
        # fingerprint or ChemBERTa drug embeddings from drugembed/).
        self.cond_emb = cond_emb
        # MODIFIED (drug-ext): if True, validation integrates from the batch's
        # source time (bin k-1) instead of 0. It only matters with pseudo-time
        # bins; without bins the source time is 0 either way.
        self.val_use_source_time = val_use_source_time
        # Initialize growth model if needed
        if self.use_growth_model:
            # Get dimensions
            feature_dims = model.dim if hasattr(model, 'dim') else next(iter(model.parameters())).shape[-1]
            condition_dims = self.cond_emb.emb_dim
            self.growth_model = GrowthRateModel(
                feature_dims=feature_dims,
                condition_dims=condition_dims,
                layers=self._growth_model_layers,
                activation=self._growth_model_activation,
                use_time=self._growth_model_use_time,
            ).to(self.device)
            
            if hasattr(self.flow_matcher, 'growth_model'):
                self.flow_matcher.growth_model = self.growth_model

    def _get_cond_emb(self, treat_idx, **kwargs):
        return self.cond_emb(treat_idx)

    def test_val_step(self, batch, batch_idx, prefix):
        x_control, x_treat, treat_label, time, pred_time = batch
        batch_size = x_control.shape[0]
        treat_log = "_".join(set(treat_label))
        assert (
            len(set(treat_label)) == 1
        ), "Currently only works for one treat per batch."
        step_result = self.step(batch)
        if isinstance(step_result, tuple):
            loss = step_result[0]  # total_loss
        else:
            loss = step_result
        self.log(
            f"{prefix}_loss_{treat_log}",
            loss.item(),
            logger=True,
            batch_size=batch_size,
        )
        self.log(
            f"{prefix}_loss",
            loss.item(),
            logger=True,
            batch_size=batch_size,
            on_step=False,
            on_epoch=True,
        )

        x_traj, x_traj_latent = self.generate_trajectories(
            x_control, treat_label, pred_time - time, n_steps=self.eval_nsteps,
            # MODIFIED (drug-ext): new argument; None reproduces the lab code.
            t0=time if self.val_use_source_time else None,
        )
        pred_x_treat = x_traj[-1]
        cost_w1, cost_w2 = compute_ot(x_treat, pred_x_treat)
        batch_logs_prefix = f"{prefix}_{treat_log}"
        self.log(f"{batch_logs_prefix}_w1", cost_w1, logger=True, batch_size=batch_size)
        self.log(f"{batch_logs_prefix}_w2", cost_w2, logger=True, batch_size=batch_size)
        self.log(
            f"{prefix}_w1",
            cost_w1,
            logger=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            f"{prefix}_w2",
            cost_w2,
            logger=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )

        return {"loss": loss}


# MODIFIED (drug-ext): REMOVED `LitFMPerturb` (lab lines 590-665). It is a
# LitFMPDO with a Perturb-seq gene embedding (GeneEmbedding) plus `fit_grn`. A
# LitFMCond with a different `cond_emb` now covers that use.
