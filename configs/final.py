"""Settings for the final run (run_final.ipynb). Paths are relative to the repo root."""
from pathlib import Path

# ---------------- what to run (on/off switches) ----------------
EMBEDDINGS   = ["moa", "chemberta", "l1000", "moleculestm", "genewalk", "random"]
INTERPOLANTS = ["straight"]               # add "metric" for metric flow matching (doubles training time)
BASELINES    = ["no_change", "train_mean", "latent_additive"]
METRICS      = ["w2", "mmd", "corr"]       # W2 and MMD (pred-real, DMSO-real, real-real floor); Pearson/Spearman on top DE genes
SEEDS        = [42]                        # flow seeds; use [42, 43, 44] for the final table
USE_MELD     = True                        # False = one step, DMSO (t=0) -> treated (t=1)
RETRAIN      = False                       # False = reuse a finished flow checkpoint if it exists (resume after disconnect)

# ---------------- data ----------------
DONOR        = None      # None = the donor with the most cells
HELDOUT_TIER = {"CGM-097": "large", "Vorinostat": "large", "AT13387": "large",
                "Dabrafenib": "medium", "TPCA-1": "medium", "PF-04691502": "medium", "Ruxolitinib": "medium",
                "Prednisolone": "small", "CHIR-99021": "small", "Tamatinib": "small"}
HELDOUT      = list(HELDOUT_TIER)
MAX_PER_DRUG = 500       # cap per drug, all cell types together (None = keep all)
MAX_CONTROL  = 6000      # cap on DMSO cells
MIN_CELLS    = 64        # drop training drugs with fewer cells in this donor (mostly drugs that kill the cells)
N_HVG        = 1000
N_BINS       = 5         # MELD: bin 0 = DMSO, bins 1..4 = drug cells by MELD-likelihood quartile
SEED         = 42        # data split, AE, evaluation
REBUILD_DATA = False     # True after changing anything in this block

# ---------------- embeddings ----------------
EMB_DIM = 32             # ChemBERTa / L1000 / MoleculeSTM / random are reduced to this size

# ---------------- stage 1: autoencoder ----------------
AE = dict(epochs=50, batch_size=512,       # batch_size = cells per heat-geodesic kNN graph
          latent_dim=64, width=64, dist_reg_weight=10.0, noise=0.01,
          lr=1e-3, weight_decay=1e-4, accumulate_grad_batches=4, patience=10,
          knn=5, tau=5.0, alpha=5.0)

# ---------------- stage 2: flow ----------------
FLOW = dict(epochs=40, batch_size=64, val_every=5,
            val_frac=0.1, val_batches=50,  # validation = 10% of TRAINING-drug cells (held-out drugs never used to pick checkpoints)
            lr=1e-3, weight_decay=1e-4, accumulate_grad_batches=4, patience=50,
            width=256, n_layers=4, dim_emb_time=256,
            ot_method="unbalanced", sigma=1.0, reg=0.5, reg_m=1.0,
            n_bins=5, bin_axis=0, bin_penalty=0.01,   # lab's latent-axis bin penalty inside the OT cost (not the MELD bins)
            growth_mass_weight=1.0, growth_layers=[64, 32], mass_penalty_weight=0.01)
FLOW.update(sigma=0.1, reg=0.1, bin_penalty=0.001, epochs=100, val_every=10)   # final setting (was the oracle ablation)
FLOW_TAG  = "_s01"  # suffix for flow folders: flows with these settings are saved (and reused) under ..._ct_s01
FLOW_ONLY = []      # e.g. ["oracle"]: train/evaluate flows only for these embeddings ([] = all)
CT_OT = True        # OT pairs cells only within the same cell type

# ---------------- metric flow (Kapusniak et al. 2024, RBF metric) ----------------
METRIC = dict(n_centers=100, kappa=1.0, eps=1e-3,   # RBF metric G(z) = I / (h(z) + eps)
              metric_steps=500, phi_steps=2000, phi_width=256, lr=1e-3, batch_size=512)

# ---------------- evaluation ----------------
EVAL = dict(reps=3, max_cells=300, min_cells=20,     # equal n per comparison; groups with < min_cells are skipped
            n_de_genes=50, n_pca=50, ode_steps_per_unit=10)

# ---------------- where things are saved ----------------
REPO_DIR   = Path(__file__).resolve().parents[1]
RAW_PATH   = REPO_DIR / "data/sc_counts_reannotated_with_counts.h5ad"   # 3.5 GB, downloaded on the first run
OUTPUT_DIR = REPO_DIR / "data/runs/final_run"                          # processed data, checkpoints, results
GENEWALK_DIR = REPO_DIR / "data/genewalk"
GENEWALK_FILES = (GENEWALK_DIR / "drug_targets.csv",          # drug -> target genes (copy of drugembed/drug_targets.csv)
                  GENEWALK_DIR / "genewalk_vectors_rep2.csv")  # made by the GeneWalk cell
