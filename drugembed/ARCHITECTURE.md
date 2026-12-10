# drugembed/: proposed architecture (not implemented yet)

This folder holds the project's own code: drug data preparation, drug embeddings, the
Lightning data modules and the evaluation. `geosink/` (trimmed lab code) and `scripts/`
already expect a few specific interfaces, listed under **Contracts** below. Everything
else is a suggestion.

```
drugembed/
  constants.py      names, held-out sets, sibling drugs
  prepare_data.py   3.5 GB h5ad -> small dense dev h5ad (one cell type)
  embeddings.py     DrugEmbedder + builders (onehot, random, morgan, maccs, moa, chemberta)
  datamodule.py     DrugPerturbModule (flow), DrugAEDataModule (AE)
  evaluate.py       DMSO -> held-out drug metrics, baselines
```

Pipeline: `prepare_data.py` → `scripts/train_ae.py` (uses `DrugAEDataModule`) →
`scripts/train_flow.py ae_model_ckpt=...` (uses `DrugPerturbModule` + its `cond_emb`) →
`evaluate.py`.

---

## Contracts that geosink/ and scripts/ rely on

### 1. Condition embedding (`cond_emb`), used by `geosink.models.fm_models.LitFMCond`
- A `torch.nn.Module` with an int attribute `emb_dim`.
- `forward(labels) -> Tensor[emb_dim]`. `labels` is the batch's list of condition labels.
  They are all the same, because `PDODataset` builds one condition per batch.
- The output is a single vector, not one row per cell. `CondVectorField` and
  `GrowthRateModel` broadcast it over the batch.
- Lab convention: the control (DMSO) gets a **zero vector**.
- It is called for both training and held-out drugs, so it must handle unseen drugs.
  One-hot gives zeros for them (the baseline's limitation); chemistry embeddings give
  real vectors.
- Any tensors it holds should be registered buffers, so they follow the device and are
  saved in checkpoints.

### 2. Flow data module (`configs/data/drug.yaml` → `DrugPerturbModule`)
`scripts/train_flow.py` does `hydra.utils.instantiate(cfg.data, device=device)` and
then uses:
- `datamodule.cond_emb`: the embedder above. Its `.emb_dim` also sizes the model.
- `datamodule.dim`: the number of genes (the AE input size; ignored once an AE is loaded).
- `datamodule.train_dataloader()` and `datamodule.val_dataloader()`.

Each batch must be the tuple `PDODataset` already returns:
`(x_control, x_treat, labels, time, pred_time)`.
- Without bins: `time=0`, `pred_time=1.0`.
- With bins: `time=k-1`, `pred_time=k`.

To get that tuple for free, build the loaders the way the lab's `SinglePatientPDOModule`
did (`reference/geosink-drug-ot/src/data/pl_data.py`, lines 686-1035, the "template"):
```python
from geosink.data.pl_data import PDODataset, SingleTreatmentTimeBatchSampler

ds = PDODataset(X_tensor, adata.obs, emb=self.cond_emb,
                control_values=CONTROL_LABELS,           # e.g. ["Dimethyl Sulfoxide|D1", ...|D2, ...|D3]
                use_pseudo_time_bins=self.use_pseudo_time_bins,
                perturb_key="cond", control_map=control_map)
sampler = SingleTreatmentTimeBatchSampler(adata.obs, self.batch_size, CONTROL_LABELS,
                shuffle=True, drop_last=True, use_pseudo_time_bins=...,
                perturb_key="cond", control_map=control_map)
DataLoader(ds, sampler=sampler, batch_size=None)        # batch_size=None: the sampler yields whole batches
```
`adata.obs` must have a 0..n-1 RangeIndex (the lab calls `reset_index(drop=True)`),
because the sampler's indices are used positionally.

### 3. AE data module (`configs/data/drug_ae.yaml` → `DrugAEDataModule`)
`scripts/train_ae.py` calls `datamodule.setup()` and then uses `datamodule.dim`,
`train_dataloader()` and `val_dataloader()`. `LitAE` reads `batch[0]`, so yield tuples
(e.g. a `TensorDataset`). The lab's `AEDataModule` (`src/data/ae_data.py`, lines 183-342)
is the template: random 80/20 split of the **training** cells. Leave the held-out drugs
out, as the lab's PDO AE did.

---

## Proposed design per file

### constants.py
- `DMSO = "Dimethyl Sulfoxide"`, `POSITIVE_CONTROLS = ["Belinostat", "Dabrafenib"]`.
- Donor short names, e.g. `{"Donor 1": "D1", ...}`.
- Held-out sets, each with same-mechanism siblings kept in training:
  - `Vorinostat` ↔ Belinostat, Scriptaid, Resminostat (HDAC)
  - `AT13387` ↔ `Ganetespib (STA-9090)` (HSP90)
  - `Prednisolone` ↔ `Mometasone Furoate` (GR agonist)
  - `CHIR-99021` ↔ LY2090314 (GSK3)

  These are the exact `sm_name` spellings. Each held-out drug has about 900–1,200 T cells.

### prepare_data.py (CLI)
1. `ad.read_h5ad(path, backed="r")`. Select rows from `obs` only: one `cell_type`
   (start with `"T cells"`). Drop drugs with too few cells (removes Alvocidib with 45 T
   cells and the nearly empty proteasome inhibitors). Subsample to at most N cells per
   (drug, donor), e.g. 60, which gives about 180 per drug. Allow a larger cap for DMSO.
2. Load only those rows (`adata[idx].to_memory()`). `X` is already log1p(CP10k).
3. HVGs: recompute about 1,000 on the subset (`sc.pp.highly_variable_genes`, seurat flavor
   on log data). The stored `var.highly_variable` was computed on all 4 cell types.
4. Add `obs["cond"] = sm_name + "|" + donor_short`, and keep `sm_name`, `donor_id`,
   `plate_name`, `dose_uM`. Make `X` dense float32 and `reset_index`.
5. Fit a fixed PCA (e.g. 50 components) on the subset, for evaluation, in `obsm`/`uns`.
6. Write `data/processed/<tag>.h5ad`, with the selection settings in `uns`.

### embeddings.py
- `class DrugEmbedder(nn.Module)`: built from a `{sm_name: np.ndarray}` table. It registers
  the matrix as a buffer and has `emb_dim`. `forward(labels)`: take `labels[0]`, split off
  `|donor`, return zeros for DMSO, otherwise the drug's row (zeros if missing, for one-hot).
  Extension: also embed the donor (e.g. concatenate a one-hot donor vector).
- Builders, each returning a table:
  - `onehot(train_drugs)`
  - `random(all_drugs, dim, seed)`
  - `morgan(smiles, radius=2, nbits=2048)`
  - `maccs(smiles)`
  - `moa(moa_annotations.csv)`, after downloading it from the Open Problems bucket
  - later `chemberta(smiles)`
- Fairness: standardize, then reduce every embedding to the same `d` with PCA over all
  144 drugs. That uses no labels, only chemistry. One-hot is the exception (a reduced
  one-hot is just a random embedding). `ProjConcatEmb` already maps any `emb_dim` through
  Linear + LayerNorm, so differing dimensions are fine for the model itself.
- Cache the tables under `data/embeddings/<type>_d<d>.csv`.

### datamodule.py
- `DrugPerturbModule(batch_size, data_file, heldout_drugs, embedding, embedding_dim, n_pca_components, use_pseudo_time_bins, n_pseudo_bins, phate_knn, device)`
  - Split by drug: `test` = held-out drugs + all DMSO; `train` = every other drug + all DMSO.
  - Controls matched by donor:
    `control_map = lambda c: f"{DMSO}|{c.split('|')[1]}"`, and
    `control_values` = the 3 `"DMSO|D*"` labels.
  - Bins (Phase B), as the template's `_compute_and_save_phate_embeddings` does:
    `compute_pca_and_phate_embedding`, then
    `define_meld_bins(..., perturb_key="cond", control_labels=control_values, control_map=control_map)`
    on train. For test, transform with the train PCA/PHATE operators, then run
    `define_meld_bins` on test.
  - Bin cache: unlike the lab, key it on a **hash of `data_file`** plus `heldout_drugs` plus
    the bin settings. The lab keyed only on settings, so the cache went stale silently when
    the data changed.
  - Sets `self.cond_emb`, `self.dim` and `self.name = "drug"`.
- `DrugAEDataModule(batch_size, train_val_split, data_file, heldout_drugs, device)`: see contract 3.

### evaluate.py (after the first runs work)
- Load the AE and the flow checkpoints. For each held-out drug × donor, push **all** DMSO
  cells of that donor through `LitFMCond.generate_trajectories`.
  - Time span: 1 without bins, `n_bins-1` with bins.
  - Decode with the AE.
- Score W1/W2 against **all** treated cells, in the fixed PCA space. This avoids the noisy
  per-batch W2 of `val_w2`.
- Reference lines:
  - DMSO used as the prediction (the "no effect" baseline)
  - the noise floor: treated vs treated, from two random halves
- Later:
  - pseudobulk logFC correlation against `de_train.h5ad` (needs downloading)
  - predicted growth vs the observed cells-per-well ratio to DMSO
