# -----------------------------------------------------------------------------
# Copied from reference/geosink-drug-ot/src/models/cond_sampler.py (lab code, a694614).
# Changes (drug-ext): none (verbatim copy).
# -----------------------------------------------------------------------------
import numpy as np
import torch
try:
    import ot as pot  # type: ignore
except ImportError:
    pot = None
from torchcfm.conditional_flow_matching import (
    ExactOptimalTransportConditionalFlowMatcher,
)
from torchcfm.optimal_transport import OTPlanSampler


class UOTPlanSamplerWithMass(OTPlanSampler):
    """OTPlanSampler wrapper that supports custom source mass"""
    
    def __init__(self, method="unbalanced", reg=1e-3, reg_m=1.0, n_bins=None, bin_axis=0, bin_penalty=0.0):
        super().__init__(method=method, reg=reg, reg_m=reg_m)
        self.n_bins = n_bins
        self.bin_axis = bin_axis  # Which axis to bin along (0 = first dim, e.g., x-axis)
        self.bin_penalty = bin_penalty  # Penalty for non-progressive bin matches
    
    def _assign_bins_along_axis(self, x, n_bins, axis=0):
        """Bin points along a specific axis with equal-width bins"""
        if n_bins is None or n_bins <= 1:
            return None
        
        # Convert to numpy if needed
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        
        # Extract values along the specified axis
        axis_values = x_np[:, axis] if x_np.ndim > 1 else x_np
        
        # Create equal-width bins
        min_val = np.min(axis_values)
        max_val = np.max(axis_values)
        bin_edges = np.linspace(min_val, max_val, n_bins + 1)
        
        # Assign bins (digitize returns 1-indexed, so subtract 1)
        bins = np.digitize(axis_values, bin_edges) - 1
        # Handle edge case: values at max go to last bin
        bins = np.clip(bins, 0, n_bins - 1)
        
        return bins
    
    def get_map(self, x0, x1, source_mass=None, target_mass=None):
        """Compute unbalanced optimal transport plan with optional custom mass"""
        if pot is None:
            raise ImportError("POT (Python Optimal Transport) library is required for unbalanced OT")
        # Use custom mass if provided, otherwise use uniform
        a = pot.unif(x0.shape[0]) if source_mass is None else source_mass
        b = pot.unif(x1.shape[0]) if target_mass is None else target_mass
        
        # Convert to numpy if needed
        a = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a
        b = b.detach().cpu().numpy() if isinstance(b, torch.Tensor) else b
        
        # Flatten if needed
        if x0.dim() > 2:
            x0 = x0.reshape(x0.shape[0], -1)
        if x1.dim() > 2:
            x1 = x1.reshape(x1.shape[0], -1)
        
        # Compute cost matrix
        M = torch.cdist(x0, x1) ** 2
        M = M.detach().cpu().numpy()

        # Normalize M by its mean so that reg is always meaningful relative to
        # the cost scale. Without this, large embedding distances (e.g. 128-dim AE
        # space) make K = exp(-M/reg) ≈ 0 everywhere, causing Sinkhorn to diverge
        # at iteration 0 with "divide by zero in u = (a/Kv)**fi".
        M = M / (M.mean() + 1e-16)

        # Add progressive bin-based penalty to encourage longer trajectories
        # Penalize matches that don't follow bin progression (e.g., bin 0 → bin 5 is penalized)
        if self.n_bins is not None and self.n_bins > 1 and self.bin_penalty > 0:
            bins_0 = self._assign_bins_along_axis(x0, self.n_bins, axis=self.bin_axis)
            bins_1 = self._assign_bins_along_axis(x1, self.n_bins, axis=self.bin_axis)

            if bins_0 is not None and bins_1 is not None:
                bin_dist = np.abs(bins_0[:, None] - bins_1[None, :])
                # avg_cost is now ~1.0 after normalization, so bin_penalty scale is consistent
                penalty_matrix = self.bin_penalty * bin_dist
                M = M + penalty_matrix

        # Ensure mass is valid
        a = np.clip(a, 1e-8, 1e6)
        b = np.clip(b, 1e-8, 1e6)
        a /= (a.sum() + 1e-16)
        b /= (b.sum() + 1e-16)
        
        try:
            # Use unbalanced OT
            p = pot.unbalanced.sinkhorn_knopp_unbalanced(
                a, b, M, self.reg, self.reg_m, numItermax=1000
            )
            if not np.all(np.isfinite(p)) or np.sum(p) <= 0:
                raise ValueError("Invalid OT plan generated.")
        except Exception as e:
            # Fallback to uniform
            p = np.ones((x0.shape[0], x1.shape[0]), dtype=np.float64)
            p /= p.sum()
        
        return p
    
    def sample_map(self, gamma, batch_size):
        """Sample indices from the transport plan"""
        gamma_flat = gamma.flatten()
        gamma_flat = gamma_flat / gamma_flat.sum()
        
        # Sample indices
        indices = np.random.choice(len(gamma_flat), size=batch_size, p=gamma_flat)
        i = indices // gamma.shape[1]
        j = indices % gamma.shape[1]
        
        return i, j


class UOTConditionalFlowMatcher(ExactOptimalTransportConditionalFlowMatcher):
    """Unbalanced Optimal Transport Conditional Flow Matcher"""

    def __init__(self, sigma=0.01, reg=1e-3, reg_m=1.0, growth_model=None, n_bins=None, bin_axis=0, bin_penalty=0.0, growth_mass_weight=1.0):
        super().__init__(sigma)
        self.reg = reg
        self.reg_m = reg_m
        self.growth_model = growth_model
        self.growth_mass_weight = growth_mass_weight  # 0.0 = uniform, 1.0 = full growth rate
        # Use custom OTPlanSampler that supports source_mass and progressive binning
        self.ot_sampler = UOTPlanSamplerWithMass(
            method="unbalanced", reg=reg, reg_m=reg_m,
            n_bins=n_bins, bin_axis=bin_axis, bin_penalty=bin_penalty
        )
    
    def model_get_mass(self, x, cond_emb=None, t=None):
        """Get mass distribution from growth model"""
        if self.growth_model is None:
            return None
        return self.growth_model(x, cond_emb, t).flatten()

    def get_differentiable_plan(self, x0, x1, source_mass):
        """Compute UOT plan keeping gradients w.r.t. source_mass.

        Uses POT's torch backend so the Sinkhorn iterations are
        autograd-differentiable, giving the growth model a real
        training signal from the flow-matching loss.
        """
        b = torch.ones(x1.shape[0], device=x0.device, dtype=x0.dtype) / x1.shape[0]
        M = torch.cdist(x0, x1) ** 2

        # Apply growth_mass_weight blend while keeping gradients
        if self.growth_mass_weight < 1.0:
            uniform = torch.ones_like(source_mass) / len(source_mass)
            a = self.growth_mass_weight * source_mass + (1 - self.growth_mass_weight) * uniform
        else:
            a = source_mass

        # POT dispatches to the torch backend when given torch tensors,
        # making the plan differentiable w.r.t. a.
        p = pot.unbalanced.sinkhorn_knopp_unbalanced(
            a, b, M, self.reg, self.reg_m, numItermax=50
        )
        # Normalize so weights sum to 1 (UOT plan may not exactly sum to 1)
        p = p / (p.sum() + 1e-16)
        return p  # shape (n, m), differentiable w.r.t. source_mass
    
    def sample_location_and_conditional_flow(self, x0, x1, cond_emb=None, t=None, return_noise=False):
        """Sample trajectory points and compute conditional flow with optional growth model"""
        
        # If growth model is provided, use it to get source mass
        source_mass_np = None
        if self.growth_model is not None and cond_emb is not None:
            # Get source mass from growth model
            source_mass = self.model_get_mass(x0, cond_emb, t)
            
            if source_mass is not None:
                source_mass_np = source_mass.detach().cpu().numpy()
                # Ensure positive and normalize to probabilities
                source_mass_np = np.clip(source_mass_np, 1e-8, 1e6)  # Clip to avoid zeros
                source_mass_np = source_mass_np / (source_mass_np.sum() + 1e-16)
                # Blend with uniform mass: 0.0 = ignore growth model, 1.0 = full growth model
                if self.growth_mass_weight < 1.0:
                    uniform = np.ones_like(source_mass_np) / len(source_mass_np)
                    source_mass_np = self.growth_mass_weight * source_mass_np + (1 - self.growth_mass_weight) * uniform
                source_mass_np = source_mass_np / (source_mass_np.sum() + 1e-16)
        
        # Get the OT plan with optional source mass
        try:
            if source_mass_np is not None:
                # Use custom source mass
                gamma = self.ot_sampler.get_map(x0, x1, source_mass=source_mass_np)
            else:
                # Use default uniform mass
                gamma = self.ot_sampler.get_map(x0, x1)
        except Exception as e:
            # Fallback to parent method if something goes wrong
            return super().sample_location_and_conditional_flow(x0, x1, return_noise=return_noise)
        
        # Clean up the transport plan
        gamma = np.nan_to_num(gamma, nan=0.0)
        gamma[gamma < 0] = 0.0
        if gamma.sum() == 0:
            gamma = np.ones_like(gamma) / gamma.size
        else:
            gamma = gamma / gamma.sum()  # Normalize
        
        # Sample from transport plan
        # Check if ot_sampler has sample_map method
        if hasattr(self.ot_sampler, 'sample_map'):
            i, j = self.ot_sampler.sample_map(gamma, batch_size=x0.shape[0])
        else:
            # Manual sampling from gamma
            gamma_flat = gamma.flatten()
            gamma_flat = gamma_flat / gamma_flat.sum()
            indices = np.random.choice(len(gamma_flat), size=x0.shape[0], p=gamma_flat)
            i = indices // gamma.shape[1]
            j = indices % gamma.shape[1]
        
        # Get sampled points
        xt = x0[i]
        yt = x1[j]
        
        # Random time interpolation
        t_val = torch.rand(x0.shape[0], device=x0.device).unsqueeze(-1)
        
        # Linear interpolation and velocity
        x_t = (1 - t_val) * xt + t_val * yt
        v_t = yt - xt
        
        # Add noise if needed (for compatibility with parent class)
        if self.sigma > 0:
            eps = torch.randn_like(x_t) * self.sigma
            x_t = x_t + eps
        
        if return_noise:
            return t_val.squeeze(-1), x_t, v_t, xt, yt
        else:
            return t_val.squeeze(-1), x_t, v_t


def get_cond_fm(ot_method, sigma, reg, reg_m, n_bins=None, bin_axis=0, bin_penalty=0.0, growth_mass_weight=1.0):
    """Function to load a conditional flow matcher.
    Args:
        ot_method (str): OT method to use. Choose from ["exact", "unbalanced"]
        sigma (float): Sigma for the Gaussian kernel
        reg (float): Entropy regularization parameter
        reg_m (float): Marginal entropy regularization parameter
        n_bins (int, optional): Number of bins along specified axis. If None, no binning.
        bin_axis (int): Which axis to bin along (0 = first dimension, e.g., x-axis of PHATE embedding)
        bin_penalty (float): Penalty weight for non-progressive bin matches. 
                            Penalty increases with bin distance, encouraging progression through bins.
                            0.0 = no penalty. Higher values encourage longer trajectories following bin order.
    """
    _valid_methods = ["exact", "unbalanced"]
    assert (
        ot_method in _valid_methods
    ), f"Invalid OT method. Choose from {_valid_methods}"
    if ot_method == "exact":
        return ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)
    elif ot_method == "unbalanced":
        assert reg is not None, "reg must be provided for unbalanced OT"
        assert reg_m is not None, "reg_m must be provided for unbalanced OT"
        return UOTConditionalFlowMatcher(
            sigma=sigma, reg=reg, reg_m=reg_m,
            n_bins=n_bins, bin_axis=bin_axis, bin_penalty=bin_penalty,
            growth_mass_weight=growth_mass_weight,
        )
    else:
        raise ValueError(f"Invalid OT method: {ot_method}")