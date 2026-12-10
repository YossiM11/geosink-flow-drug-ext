# -----------------------------------------------------------------------------
# Copied from reference/geosink-drug-ot/runner/train_ae_lightning.py (lab code,
# a694614). Stage 1: the autoencoder whose latent space the flow runs in.
# Changes (drug-ext), each marked "MODIFIED (drug-ext)" below:
#   1. imports renamed `src.` -> `geosink.`
#   2. `seed_everything` is imported from `lightning.pytorch` instead of the
#      separate, unpinned `pytorch_lightning` package.
#   3. `rootutils.setup_root` moved above the `geosink` imports, so the script
#      runs from scripts/ without having to set PYTHONPATH=. by hand.
#   4. Hydra config_path/config_name point to ../configs/train_ae.yaml.
#   The training logic (heat-geodesic distance target, LitAE) is unchanged.
# Usage:  python scripts/train_ae.py [hydra overrides]
# -----------------------------------------------------------------------------
import hydra
import torch
import numpy as np
import logging
import rootutils
# MODIFIED (drug-ext): was `from pytorch_lightning.utilities.seed import seed_everything`.
from lightning.pytorch import seed_everything
from typing import Union
import os

# MODIFIED (drug-ext): moved up from below the imports, so that `geosink` can be
# imported without setting PYTHONPATH (it adds the repo root, marked by
# .project-root, to sys.path).
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

# MODIFIED (drug-ext): `src.` -> `geosink.` (these imports were above setup_root in the lab).
from geosink.utils import (
    instantiate_callbacks,
    log_hyperparameters,
    instantiate_loggers,
)
from geosink.models.models import LitAE
from geosink.heatgeo_dist import HeatGeoDist

os.environ["HYDRA_FULL_ERROR"] = "1"


def dist_heat_geo(
    x: Union[np.array, torch.Tensor],
    knn: int,
    tau: float,
    n_pca=None,
    heat_method: str = "cheb",
    alpha: float = 5.0,
):
    if x_is_torch := isinstance(x, torch.Tensor):
        device = x.device
        x = x.detach().cpu().numpy()
    dist_op = HeatGeoDist(
        knn=knn, tau=tau, order=30, method=heat_method, n_pca=n_pca, alpha=alpha
    )
    dist = dist_op.compute_distance(x)
    if x_is_torch:
        dist = torch.from_numpy(dist).float().to(device)
    return dist, dist_op.graph


# MODIFIED (drug-ext): was config_path="config", config_name="train_ae_lightning".
@hydra.main(version_base=None, config_path="../configs", config_name="train_ae")
def main(cfg):
    # seed
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device {device}")
    cfg.saving_cwd = os.getcwd()

    # load the datamodule
    datamodule = hydra.utils.instantiate(cfg.data, device=device)

    # Setup the datamodule (this will load the data)
    datamodule.setup()

    # Get the input dimension for the AE model
    input_dim = datamodule.dim

    # model
    ae_model = hydra.utils.instantiate(cfg.model, dim=input_dim)
    # optimizer
    optimizer = hydra.utils.instantiate(cfg.optimizer, params=ae_model.parameters())

    logger = instantiate_loggers(cfg.logger)
    callbacks = instantiate_callbacks(cfg.get("callbacks"))

    # definre the distance function
    dist_fn = lambda x: dist_heat_geo(
        x,
        knn=cfg.dist.knn,
        tau=cfg.dist.tau,
        n_pca=cfg.dist.n_pca,
        heat_method=cfg.dist.heat_method,
        alpha=cfg.dist.alpha,
    )
    pipeline = LitAE(ae_model, dist_fn, optimizer, noise=cfg.noise)

    trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "data": datamodule,
        "model": ae_model,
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
