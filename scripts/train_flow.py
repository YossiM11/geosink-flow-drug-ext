# -----------------------------------------------------------------------------
# Copied from reference/geosink-drug-ot/runner/pdo_csignal_dyn.py (lab code,
# a694614). Stage 2: the conditional unbalanced-OT flow (+ growth model), run in
# the latent space of the stage-1 AE.
# Changes (drug-ext), each marked "MODIFIED (drug-ext)" below:
#   1. imports renamed `src.` -> `geosink.`; `seed_everything` comes from
#      `lightning.pytorch` (not the unpinned `pytorch_lightning` package);
#      `rootutils.setup_root` moved above the `geosink` imports (no PYTHONPATH needed).
#   2. Hydra config_path/config_name point to ../configs/train_flow.yaml.
#   3. The three dataset branches (`datamodule.name == "pdo" / "csignal" /
#      "perturbseq"` -> LitFMPDO / LitFMCSignal / LitFMPerturb) are replaced by a
#      single LitFMCond that takes the condition embedding from
#      `datamodule.cond_emb`. The branches passed the same arguments; only the
#      hard-coded embedding differed.
#   4. New optional config key `val_use_source_time` (default false = lab
#      behaviour); see LitFMCond in geosink/models/fm_models.py.
#   Data, AE loading, flow matcher, optimizer, trainer: unchanged.
# Usage:  python scripts/train_flow.py ae_model_ckpt=/path/to/ae.ckpt [overrides]
# -----------------------------------------------------------------------------
import logging
import os

import hydra
import rootutils
import torch
from omegaconf import DictConfig, OmegaConf
# MODIFIED (drug-ext): was `from pytorch_lightning.utilities.seed import seed_everything`.
from lightning.pytorch import seed_everything

# MODIFIED (drug-ext): moved up from below the imports, so `geosink` can be
# imported without setting PYTHONPATH.
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

# MODIFIED (drug-ext): `src.` -> `geosink.`; LitFMCSignal/LitFMPDO/LitFMPerturb -> LitFMCond.
from geosink.models.cond_sampler import get_cond_fm
from geosink.models.fm_models import LitFMCond
from geosink.models.models import LitAE
from geosink.utils import instantiate_callbacks, instantiate_loggers, log_hyperparameters
from geosink.utils.get_ckpt import get_paired_checkpoint


# MODIFIED (drug-ext): was config_path="config", config_name="pdo_csignal_dyn".
@hydra.main(version_base=None, config_path="../configs", config_name="train_flow")
def main(cfg: DictConfig):
    """Main function to train the FM model in Euclidean space or in the latent space of
    an autoencoder.
    """
    # seed
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device {device}")
    cfg.saving_cwd = os.getcwd()
    # load the datamodule
    datamodule = hydra.utils.instantiate(cfg.data, device=device)
    # AE model and dimensions
    if cfg.ae_model_ckpt:
        pair_parameters = {}
        if os.path.isdir(cfg.ae_model_ckpt):

            # Retrieve each parameter's value from cfg using the keys from pair_parameters_keys
            for key in cfg.pair_parameters_keys:
                # Use OmegaConf's built-in method to access nested values with dot notation
                value = OmegaConf.select(cfg, key)
                pair_parameters[key] = value
        ae_model_ckpt = get_paired_checkpoint(cfg.ae_model_ckpt, pair_parameters)

        lit_model_ae = LitAE.load_from_checkpoint(
            ae_model_ckpt, dist_fn=None
        )  # NOTE: dist_fn is not used to create the embeddings.
        model_ae = lit_model_ae.model
        model_ae.eval()
        model_ae.requires_grad_(False)
        dim = model_ae.emb_dim
    else:
        model_ae = None
        dim = datamodule.dim
    # model
    assert (
        cfg.ae_model_ckpt is None or cfg.ckpt_path is None
    ), "Can't restart from a pretrained model and provide a new ae_model."
    model = hydra.utils.instantiate(
        cfg.model, dim=dim, dim_emb_cond=datamodule.cond_emb.emb_dim, device=device
    )
    # optimizer
    optimizer = hydra.utils.instantiate(cfg.optimizer, params=model.parameters())
    # flow matcher
    flow_matcher = get_cond_fm(
        ot_method=cfg.flow_matcher.ot_method,
        sigma=cfg.flow_matcher.sigma,
        reg=cfg.flow_matcher.reg,
        reg_m=cfg.flow_matcher.reg_m,
        n_bins=cfg.flow_matcher.get("n_bins", None),
        bin_axis=cfg.flow_matcher.get("bin_axis", 0),
        bin_penalty=cfg.flow_matcher.get("bin_penalty", 0.0),
        growth_mass_weight=cfg.flow_matcher.get("growth_mass_weight", 1.0),
    )
    # logger
    logger = instantiate_loggers(cfg.logger)
    callbacks = instantiate_callbacks(cfg.get("callbacks"))
    # Get growth model config if provided
    growth_model_config = cfg.get("growth_model", {})
    use_growth_model = growth_model_config.get("use_growth_model", False) and cfg.flow_matcher.ot_method == "unbalanced"
    
    # MODIFIED (drug-ext): the lab code branched here on datamodule.name:
    #   "pdo" -> LitFMPDO, "csignal" -> LitFMCSignal (+ uncond, plot_every_n_epochs),
    #   "perturbseq" -> LitFMPerturb.
    # Each of those classes hard-coded its own condition embedding. Now there is
    # one class, and the embedding comes from the datamodule, which already had
    # to expose `cond_emb` (its `emb_dim` sizes the model above). For the drug
    # data, `cond_emb` is a drug embedder from drugembed/.
    pipeline = LitFMCond(
        model=model,
        flow_matcher=flow_matcher,
        optimizer=optimizer,
        cond_emb=datamodule.cond_emb,  # MODIFIED (drug-ext): new argument.
        model_ae=model_ae,
        uncond=cfg.get("uncond", False),  # MODIFIED (drug-ext): the lab passed this only for csignal; default False.
        # MODIFIED (drug-ext): new opt-in flag; false = lab validation behaviour.
        val_use_source_time=cfg.get("val_use_source_time", False),
        use_growth_model=use_growth_model,
        growth_model_layers=growth_model_config.get("layers", [64, 32]),
        growth_model_activation=growth_model_config.get("activation", "ReLU"),
        growth_model_use_time=growth_model_config.get("use_time", True),
        growth_mass_penalty_weight=growth_model_config.get("mass_penalty_weight", 0.01),
    )
    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "data": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
        "path": cfg.get("path"),
        "optimizer": optimizer,
    }

    if logger:
        logging.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    logging.info("Starting training!")
    trainer.fit(
        pipeline,
        train_dataloaders=datamodule.train_dataloader(),
        val_dataloaders=datamodule.val_dataloader(),
        ckpt_path=cfg.get("ckpt_path"),
    )


if __name__ == "__main__":
    main()
