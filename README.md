# Activity Cliffs & Model Uncertainty in MoleculeACE

**Reproduction and extension** of van Tilborg et al. (2022), *"Exposing the Limitations of Molecular Machine Learning with Activity Cliffs"* (*J. Chem. Inf. Model.*, 62(23), 5938–5951), using the [MoleculeACE](https://github.com/molML/MoleculeACE) benchmark.

## Research Question
1. Do graph neural networks (GNNs) predict **activity-cliff** molecules worse than classical fingerprint-based models (Random Forest and RBF-SVM)?
2. Can model uncertainty (Random Forest tree variance and 5-seed GNN disagreement) flag likely activity-cliff failures?

## Core Concepts
- **SMILES:** Simplified Molecular Input Line Entry System represents chemical structures as short text strings using ASCII characters.
- **Morgan Fingerprints (ECFP4):** Converts a molecule's local atomic neighborhoods into a fixed-length binary vector of `0`s and `1`s so a machine learning model can read the structure.
- **Tanimoto Similarity:** Compares two molecular structures by dividing the number of shared `1`s by the total number of `1`s present in either molecule.
- **Activity Cliff:** A pair of structurally similar molecules ($\ge 0.90$ similarity) with a $\ge 10\times$ difference in experimental potency ($K_i$ or $\text{EC}_{50}$).

## Pre-Selected Targets (6 of 30 MoleculeACE Datasets)
Evaluated on official stratified 80/20 `train`/`test` splits across a pre-registered subset spanning dataset size, assay type, and cliff prevalence:
- **Large:** `CHEMBL234_Ki` (3,657 mols), `CHEMBL235_EC50` (2,349 mols)
- **Medium:** `CHEMBL4792_Ki` (1,471 mols), `CHEMBL238_Ki` (1,052 mols)
- **Small:** `CHEMBL2971_Ki` (976 mols), `CHEMBL4616_EC50` (682 mols)

## Models & Current Findings
- **Classical Baselines (`03_baseline_rf_svm.ipynb`):** Random Forest (`n_estimators=500`) and RBF-SVM (`SVR`, `C=10.0`) on 2048-bit ECFP4 fingerprints.
- **Graph Neural Network (`04_gnn_model.ipynb`):** 3-layer bond-aware `BondGCN` (15 atom features, 5 edge-type channels: self, single, double, triple, aromatic), trained across 5 random seeds (`0–4`) per target.
- **Key Result:** Across all 6 targets, the 5-seed `BondGCN` had higher overall RMSE (`0.7287–0.8349`) and higher $\text{RMSE}_{\text{cliff}}$ (`0.7318–0.8696`) than both Random Forest (`0.6292–0.7857`) and RBF-SVM (`0.6251–0.7667`). RF and SVM excelled on non-cliff compounds and showed sharp cliff-specific degradation (especially on $\text{EC}_{50}$ targets), whereas the GNN struggled broadly across both cliff and non-cliff compounds.

[figures/all_models_comparison.png]

## Repository Structure
- `data/` — MoleculeACE benchmark CSVs
- `notebooks/` — Step-by-step experiments (`01_rdkit_basics.ipynb` through `04_gnn_model.ipynb`)
- `results/` — Saved evaluation metrics and 5-seed GNN test predictions
- `figures/` — Generated plots

## Status
- [x] RDKit representations & MoleculeACE audit
- [x] Classical baselines (RF & RBF-SVM) across 6 targets
- [x] 5-seed `BondGCN` across 6 targets
- [ ] Uncertainty quantification (RF tree variance vs. GNN seed disagreement) & chemical failure analysis