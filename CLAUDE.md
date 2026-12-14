# CLAUDE.md: GeoSinkhorn Flow drug-embedding extension

This file is context only. It describes the project, the code, the data and what is known so far. It does not ask you to run anything.

## Working with Yossi
- This is a class project (geometric/topological ML) by Yossi. It extends GeoSinkhorn Flow, a method from the Krishnaswamy lab (Yossi's professor).
- **Discuss plans before running code.** Explain the approach and get agreement before training jobs, large data processing, installs, commits or pushes.
- Explain things in plain, student-readable terms.

## Repositories
- **This repo: `YossiM11/geosink-flow-drug-ext`**, a new standalone repo, worked on in VS Code. Planned layout:
  - `geosink/`: a trimmed copy of the lab code. It holds `models/fm_models.py`, `models/cond_sampler.py`, `models/models.py`, `data/pl_data.py` and `heatgeo_dist.py`.
  - `drugembed/`: Yossi's own drug-embedding code, the novel part.
  - `scripts/`, `configs/`.
- **Reference: `YossiM11/geosink-drug-ot`**, Yossi's fork of the full lab code, cloned locally at `reference/geosink-drug-ot/` inside this repo. Treat it as read-only: don't edit it. Copy and adapt the files you need from there into `geosink/`, and put new drug-embedding code in `drugembed/`. All paths in this file that start with `src/` or `runner/` refer to that folder.
- Git ignores `reference/`, `data/` (which holds the h5ad) and `.DS_Store`. Never commit them.

## How the lab code works (from the reference fork)
- The method has two stages. Stage 1 is an autoencoder (`runner/train_ae_lightning.py`). Stage 2 is a conditional flow-matching model in the AE latent space (`runner/pdo_csignal_dyn.py`). It uses Hydra configs (`runner/config/`), PyTorch Lightning and torchcfm.
- The organoid (PDO) pipeline is the closest template for drug data:
  - `src/data/pl_data.py`: `SinglePatientPDOModule` and `load_processed_pdo_dataset`. These split train/test by treatment, pair each treatment with its control, and build MELD/PHATE pseudo-time bins.
  - `src/data/constants.py`: `PERTURB_CONTROL_PDO` (treatment to control), `CONTROL_PDO = ["DMSO","H2O","AH"]`, `PDO_SYMBOL_TO_NAME`.
  - The PDO `obs` layout is `Patient, Culture, Treatment, Concentration, Replicate`. The file name `2m_pdo` is hard-coded.
- **Condition c:** one fixed vector per treatment. `CondVectorField` (`src/models/models.py`) concatenates the latent state, c and a time embedding. The growth model also receives c. The original PDO code uses a one-hot `CondEmbedder` over 6 drugs, with combos averaged and controls as zero.
- Flow matching uses unbalanced OT (`flow_matcher.ot_method: unbalanced`, `reg`, `reg_m`) plus a growth-rate MLP that models mass change (cell death or proliferation).
- Validation logs `val_w1`/`val_w2`, plus a per-treatment `val_<treat>_w2`, between generated and real treated cells. It computes these per batch with exact OT (`compute_ot`). The validation set is the held-out treatments.

## Run gotchas (verified on CPU, Python 3.11, reference fork)
- Install the pinned `requirements.txt` from PyPI with `setuptools<70`. Set `PYTHONPATH=.`.
- Required env vars: `DATA_DIR`, `SCRATCH`, and `LOGS_DIR`. Without `LOGS_DIR`, Hydra fails at startup.
- `'~logger'` disables wandb, but then val metrics are invisible. A CSV logger fixes that: `+logger.csv._target_=lightning.pytorch.loggers.CSVLogger`.
- `AEDataModule` always loads `DATA_DIR/gupta/deepwalk_node_vectors_2.pkl`, even for PDO. A dummy pickle works.
- The checkpoint callback saves every 100 train steps. On small data that can mean no `best.ckpt` is written.
- Small data needs `data.batch_size=32`.
- The PHATE/MELD bin cache under `SCRATCH` is keyed on settings, not file contents. It goes stale silently when the data changes.

## Code vs paper gaps (confirm with the lab before claiming method-level results)
- The loss has no explicit L_OT term. The growth model is trained only through a mass penalty.
- `bin_penalty` exists in the code but not in the paper.
- The phenoscape Sinkhorn returns after 1 iteration.
- The committed CyTOF and Perturb-seq configs differ from the paper's settings.
- Inference time is `n_bins-1` for PDO and `1` for Perturb-seq.
- The paper does not state its training hardware.

## Data: Open Problems NeurIPS 2023 single-cell perturbations (PBMC)
- This is the Kaggle competition `open-problems-single-cell-perturbations`. It is maintained as a benchmark at https://github.com/openproblems-bio/task_perturbation_prediction (Viash/Docker/Nextflow; not needed to train this model, but its file-format docs and metrics are useful).
- **Local file:** `sc_counts_reannotated_with_counts.h5ad` (3.5 GB, being placed in this repo's data folder). Public source: `https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/sc_counts_reannotated_with_counts.h5ad`.
  - 298,087 cells × 21,265 genes. `X` is already log-normalized, and raw counts are in `.raw.X`.
  - `obs`: `cell_type, sm_name, SMILES, sm_lincs_id, donor_id, plate_name, well, row, col, dose_uM, timepoint_hr, split, control, cell_type_orig, ...`. `obsm`: `X_pca, X_umap, HTO_clr, protein_counts`.
  - 4 cell types: T cells 185k (CD4+, CD8+ and Treg merged, plus some cells originally called NK), B 46k, Myeloid 46k, NK 20k.
  - 3 donors and 6 plates, so donor and plate batch effects exist.
  - 144 compounds, all with SMILES. One time point, 24 h. Dose is 1 µM for most drugs; the dose column shows 14.1 for DMSO and 0.1 for Belinostat.
  - Negative control is `Dimethyl Sulfoxide` (DMSO): 16.9k T, 4.4k B, 5.2k Myeloid, 2.0k NK cells. Positive controls are Belinostat (HDAC) and Dabrafenib (RAF), about 15k T cells each.
  - Median cells per drug: T about 980, B 245, Myeloid 240, NK 110.
- Other public files on the same bucket:
  - `sc_counts.h5ad` (14 GB): the original 6 cell types with counts in `layers["counts"]`.
  - `workflow-resources/neurips-2023-kaggle/de_train.h5ad`: pseudobulk limma DE, one row per (cell type, drug), with 6 cell types. Layers include `logFC`, `sign_log10_pval` and `is_de_adj`.
  - `id_map.csv`: the 255 Kaggle test pairs, B and Myeloid cells × drugs held out for them.
  - `moa_annotations.csv`: mechanism of action per drug.
- The model needs **single cells** (distributions). The pseudobulk DE tables can't train a flow, but they help with picking drugs and with evaluation.

### Known properties that shape the experiment
- **Most drugs are weak.** In `de_train`, the median drug has about 1 significant DE gene in CD4+ T and NK cells. Only about 30 to 37 drugs have more than 100.
  - A small test used weak held-out drugs (Lapatinib, Methotrexate, Buspirone; NK cells). Their treated-vs-DMSO W2 (14.8) was at the sampling-noise floor (14.6). One-hot, random, Morgan and MoA embeddings all tied at val_w2 about 11.4 to 11.6.
  - Held-out drugs must have real effects for an embedding comparison to mean anything.
- **The strongest drugs kill cells.** Alvocidib leaves 45 T and 2 NK cells, and several proteasome inhibitors are nearly absent. This fits the unbalanced OT and growth model, but these drugs have too few cells for distribution metrics.
- Strong drugs in CD4+ T include HDAC inhibitors (Belinostat, Scriptaid, Resminostat, Vorinostat), HSP90 inhibitors (Ganetespib, AT13387), GSK3 inhibitors (LY2090314, CHIR-99021), glucocorticoids (Mometasone Furoate, Prednisolone), plus CGM-097, IN1451, BMS-387032, I-BET151 and BAY 61-3606.
- Each drug should be paired with DMSO cells **of the same cell type** (one cell type per model, or cell type in the condition). Otherwise the flow learns cell-type differences instead of drug effects.

## Experiment idea
- **Condition c = a drug embedding.** Train on most of the ~144 drugs in one cell type. Hold out strong drugs that each have a same-mechanism sibling in training. Candidates:
  - Vorinostat, with siblings Belinostat, Scriptaid and Resminostat (HDAC)
  - AT13387, with sibling Ganetespib (HSP90)
  - Prednisolone, with sibling Mometasone (GR agonist)
  - CHIR-99021, with sibling LY2090314 (GSK3)
- **Embeddings to compare** (reduced to the same dimension for fairness):
  - One-hot, the baseline. It can't say anything about an unseen drug.
  - Random vectors, as a control.
  - Morgan/ECFP fingerprints (RDKit).
  - ChemBERTa SMILES embeddings.
  - MoA one-hot from `moa_annotations.csv`.
  - Optionally MACCS keys or RDKit descriptors, or a learned projection from the fingerprint.
- **Evaluation:**
  - W1/W2 per held-out drug, ideally also in a fixed PCA space with more cells, because batch W2 is noisy.
  - Reference lines: DMSO-as-prediction, and the treated-vs-treated noise floor.
  - Pseudobulk logFC correlation against `de_train`.
  - Predicted growth vs. the observed cells-per-well ratio to DMSO.
- **Possible extensions:**
  - Cross-cell-type transfer, which is the Kaggle task (train T/NK, predict B/Myeloid). It needs cell type in the condition.
  - Donor in the condition.
  - Leave-one-mechanism-out splits.

## Compute
- Develop on a laptop CPU with subsampling: one cell type, about 150 to 200 cells per drug, about 1,000 highly variable genes. Open the h5ad with `backed="r"` and load only the selected rows.
- Measured on CPU (reference fork, NK, 15 drugs, 3,100 cells, 1,000 genes):
  - AE, 40 epochs: about 30 s
  - Flow, 20 epochs without validation: about 30 s
  - Flow, 40 epochs with 4 validation passes: about 4 min. Validation (ODE integration plus exact OT) dominates.
- Avoid loading all 185k T cells densely (about 1.5 GB at 2,000 genes). PHATE/MELD on that many cells is slow on CPU.
- Scale up on Google Colab or a Yale YCRC GPU cluster (the reference fork has a `yale_misha` Hydra launcher).

## References
- Paper: "GeoSinkhorn Flow: Geometry-Aware Flow Matching for Perturbation-Conditioned Dynamics in Single cell Data Phenoscapes", plus supplement (PDFs with Yossi).
- Open Problems task repo: https://github.com/openproblems-bio/task_perturbation_prediction
- Benchmark paper (NeurIPS 2024 Datasets and Benchmarks): https://proceedings.neurips.cc/paper_files/paper/2024/hash/24c4d51f3ef48dd2dbab78243ecb26a1-Abstract.html
- Loading tutorial for this dataset: https://saeyslab.github.io/polygloty/book/usecase
