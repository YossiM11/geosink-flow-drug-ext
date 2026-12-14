"""Names and URLs (exact `sm_name` spellings in the Open Problems data)."""
DMSO = "Dimethyl Sulfoxide"   # negative control; gets the zero condition vector

RAW_URL = "https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/sc_counts_reannotated_with_counts.h5ad"
MOA_URL = "https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/moa_annotations.csv"
LINCS_COMPOUNDS_URL = "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/compoundinfo_beta.txt"  # name/InChIKey -> Broad pert_id
L1000_FIGSHARE_ARTICLE = 3085426      # Himmelstein et al., consensus L1000 signatures per pert_id
MOLECULESTM_REPO, MOLECULESTM_CKPT = "chao1224/MoleculeSTM", "demo/demo_checkpoints_Graph/molecule_model.pth"
