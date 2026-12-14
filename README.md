Purpose: Extending Krishnaswamy Lab's Geosinkhorn Flow method to more robustly model drug perturbations & be able to generalize to unseen drugs use drug embeddings that meaningfully capture present biology.

## Repository layout

| Folder | What it holds |
|---|---|
| `geosink/` | GeoSinkhorn Flow lab code, trimmed. Each file's header lists what changed, and changed lines are marked `MODIFIED (drug-ext)`. |
| `drugembed/` | Data prep (one donor, all cell types), MELD pseudotime bins, drug embeddings (MoA, ChemBERTa, L1000, MoleculeSTM, GeneWalk, random), flow/AE data loaders, `drug_targets.csv` for GeneWalk |
| `train/` | Lightning trainer helpers, metric flow matching |
| `evaluate/` | Baselines (no change, training mean, latent additive) and the held-out metrics (W2 in PCA-50, Δ-expression correlation) |
| `configs/final.py` | Every setting used for the report |
| `run_final.ipynb` | Runs the pipeline end to end and produces the tables and figures |

## Reproduce the results

1. Set up the environment (Python 3.12):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `drugembed/drug_targets.csv` to `data/genewalk/drug_targets.csv`. The raw Open Problems file
   (`sc_counts_reannotated_with_counts.h5ad`, 3.5 GB, public) downloads to `data/` on the first run.
3. Open `run_final.ipynb` from the repo root and run all cells. Processed data, checkpoints, result CSVs
   (`table1_overall.csv` … `table5_pearson_by_tier.csv`, `heldout_eval_long.csv`) and `run_info.json` go to
   `data/runs/final_run/`. Finished steps are reused, so a rerun resumes. Set `RETRAIN = True` to retrain.
   - GeneWalk runs once in its own venv (`~/gw_venv`, because it pins gensim). If `snapshot.geneontology.org`
     returns 403, download the GO files by hand into `data/genewalk/`.
   - On a Mac, training runs on the CPU, because MPS has no `torch.pdist`.

Settings used for the report: donor with the most cells (Donor 2), 10 held-out drugs in three effect-size tiers,
1,000 HVGs, 5 MELD bins, AE 50 epochs (batch 512), flows 100 epochs with cell-type-matched unbalanced OT (σ = 0.1, ε = 0.1, bin penalty 0.001; `FLOW_TAG = "_s01"`), seed 42.
Metrics: W2 and MMD² (predicted vs. real, with the real-vs-real noise floor) and Pearson/Spearman of Δ-expression on each drug's top 50 DE genes.
