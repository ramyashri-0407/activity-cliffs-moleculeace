# Activity Cliffs & Model Uncertainty in MoleculeACE

**A reproduction and extension** of van Tilborg et al. (2022), *"Exposing the Limitations of Molecular Machine Learning with Activity Cliffs"* (*J. Chem. Inf. Model.*, 62(23), 5938–5951), using the [MoleculeACE](https://github.com/molML/MoleculeACE) benchmark. Completed as an independent pre-application research project.

## Summary

- **Classical fingerprint models (Random Forest, RBF-SVM) beat my untuned graph neural network (GNN)** on all 6 targets tested, in both overall and cliff-only RMSE. This agrees with the direction of the original paper.
- **RF and SVM degrade specifically on activity cliffs**, while the GNN is weak on both cliff and non-cliff molecules.
- **Ensemble uncertainty (RF tree std, 5-seed GNN std) did not reliably flag cliffs.** Scores based on the training neighbourhood did modestly better, but they partly overlap with how cliffs are defined, so they are diagnostics, not independent discoveries.

## Research Questions

1. Do graph neural networks (GNNs) predict **activity-cliff** molecules worse than classical fingerprint-based models (Random Forest and RBF-SVM)?
2. Can ensemble uncertainty (Random Forest tree variance and 5-seed GNN disagreement) flag likely activity-cliff failures, and how does it compare with training-neighbourhood signals?

## Results at a Glance

RMSE is in log10 potency units (`y = -log10(nM)`). Full per-target metrics are saved in [`results/rf_5seed_summary.csv`](results/rf_5seed_summary.csv) and [`results/all_models_summary.csv`](results/all_models_summary.csv).

![ALL MODELS COMPARISION](figures/all_models_comparison.png)

## Experimental Setup

- **Targets (6 of 30 MoleculeACE datasets, chosen before training** to span dataset size, assay type and cliff share): `CHEMBL234_Ki` (3,657 mols), `CHEMBL235_EC50` (2,349), `CHEMBL4792_Ki` (1,471), `CHEMBL238_Ki` (1,052), `CHEMBL2971_Ki` (976), `CHEMBL4616_EC50` (682).
- **Splits:** official stratified 80/20 train/test splits from MoleculeACE. The split is fixed; only model random seeds vary.
- **Metrics:** overall RMSE, cliff RMSE, non-cliff RMSE, and cliff gap (`cliff RMSE − non-cliff RMSE`).
- **Models:**
  - **Random Forest** (`notebooks/03_baseline_rf_svm.ipynb`): 500 trees on 2048-bit ECFP4 (radius 2), 5 seeds (0–4).
  - **RBF-SVM** (`notebooks/03_baseline_rf_svm.ipynb`): `SVR(kernel="rbf", C=10.0)` on the same fingerprints. Deterministic; `C` was fixed and not tuned.
  - **BondGCN** (`notebooks/04_gnn_model.ipynb`): 3-layer PyTorch GCN with 15 atom features and 5 bond-type adjacency channels (self, single, double, triple, aromatic), masked mean pooling, 120 epochs with `CosineAnnealingLR`, 5 seeds (0–4).
- **Uncertainty scores** (`notebooks/05_uncertainty_and_errors.ipynb`):
  - `rf_std`: standard deviation across RF trees.
  - `gnn_std`: standard deviation across the 5 GNN seeds.
  - `local_y_std`: standard deviation of potency among the k=5 most similar *training* molecules (no test labels used).
  - `max_train_sim`: highest Tanimoto similarity of a test molecule to any training molecule.

## Key Findings

### 1. Classical fingerprint models outperform the untuned BondGCN

Across all 6 targets, the 5-seed BondGCN ensemble had higher overall RMSE (0.7287–0.8349) and higher cliff RMSE (0.7318–0.8696) than 5-seed Random Forest (cliff RMSE 0.6315–0.7856, seed std ≤ 0.0060) and RBF-SVM (cliff RMSE 0.6251–0.7667).

RF and SVM were accurate on non-cliffs and degraded specifically on cliffs. The largest cliff gaps were on the two EC50 targets (up to +0.2064 for SVM on `CHEMBL235_EC50`, and +0.1991 ± 0.0034 for RF). BondGCN had high error on both cliff and non-cliff molecules.

In a 160-epoch check on `CHEMBL4792_Ki`, BondGCN's training loss had plateaued by epoch 120 (train RMSE 0.6237 → 0.6108, validation RMSE 0.7555 → 0.7536). The plateau happens at a fairly high error, which may indicate limited capacity or an untuned setup, so this comparison probably favours the classical baselines (see Limitations).

### 2. Ensemble uncertainty does not reliably flag activity cliffs

RF tree disagreement correlated with overall prediction error (r = 0.3466–0.4999). However, for the two ensemble methods tested on these 6 targets, neither `rf_std` nor `gnn_std` reliably separated cliff from non-cliff test molecules.

**How to read AUROC:** 0.5 means the score is no better than chance at separating cliffs from non-cliffs. Below 0.5 means the score tends to be *lower* on cliffs. 95% confidence intervals come from 1,000 bootstrap resamples of the test set.

| Score | AUROC range across 6 targets | Notes |
|---|---|---|
| `gnn_std` | 0.370–0.536 | CI significantly below 0.50 on `CHEMBL234_Ki` and `CHEMBL238_Ki` |
| `rf_std` | 0.429–0.609 | CI above 0.50 only on `CHEMBL235_EC50` and `CHEMBL2971_Ki` |
| `local_y_std` | 0.501–0.658 | Higher point estimate than both ensemble scores on all 6 targets; 95% CI strictly above 0.50 on `CHEMBL235_EC50`, `CHEMBL4792_Ki`, and `CHEMBL2971_Ki`, and overlaps with `rf_std` CIs on 4 targets |
| `max_train_sim` | 0.544–0.691 | CI above 0.50 on 5 of 6 targets |

`local_y_std` and `max_train_sim` partly overlap with how MoleculeACE defines a cliff (a highly similar pair with a large potency gap, whose partner is often in the training set). They are reported as neighbourhood diagnostics, not as independent discoveries.

**Familiar look-alikes.** Cliff test molecules had higher mean maximum similarity to the training set than non-cliff molecules (cliffs 0.7574–0.8201 vs non-cliffs 0.6480–0.7784). This is consistent with cliffs being familiar look-alikes where models can be confidently wrong, though it partly follows from the cliff definition. Values are below 0.90 because the cliff partner is sometimes in the test set rather than `train`, or the pair was flagged by scaffold or SMILES similarity rather than ECFP4 Tanimoto.

![UNCERTAINTY ANALYSIS](figures/uncertainty_analysis.png)

### 3. Illustrative failure case studies

These are the three worst-predicted test cliffs, shown as examples (n = 3) and not as a representative sample:

- A 4- vs 5-carbon flexible linker (`CHEMBL234_Ki`, Tanimoto 0.98, ~1,200× potency drop).
- A *meta* vs *para* positional isomer (`CHEMBL4616_EC50`, Tanimoto 0.85, ~100× shift).
- A carboxylic acid vs methyl ester (`CHEMBL4792_Ki`, Tanimoto 0.82, ~20× shift).

All three involve small changes that could alter how a molecule fits a protein binding pocket, which 2D fingerprints and a 2D graph model cannot represent directly. This is a plausible explanation and was not tested here.

![WORST CLIFF PAIRS](figures/worst_cliff_pairs.png)

## Limitations

- Only 6 of 30 MoleculeACE targets, with one fixed train/test split per target.
- BondGCN was not extensively tuned (no architecture or hyperparameter search, no D-MPNN/Chemprop comparison), and SVM `C = 10.0` was fixed. Both choices may favour the classical baselines.
- `local_y_std` and `max_train_sim` overlap partly with the cliff definition, and `k = 5` was the only neighbourhood size tried.
- Inputs are 2D only (fingerprints and bond-type graphs), with no 3D or protein information.
- The case studies cover three pairs, so they illustrate failure modes without establishing how common each one is.
- The mechanistic explanations (information smoothing by pooling, binding-pocket geometry) are hypotheses and were not tested.

## How to Reproduce

1. Clone the repo and create a virtual environment (Python 3.14).
   ```bash
   git clone [https://github.com/ramyashri-0407/activity-cliffs-moleculeace.git](https://github.com/ramyashri-0407/activity-cliffs-moleculeace.git)
   cd activity-cliffs-moleculeace
   python -m venv .venv
   # Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt