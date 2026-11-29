## Day 1: Molecular Representations

- **SMILES:** Simplified Molecular Input Line Entry System represents chemical structures as short text strings using ASCII charecters
- **Morgan Fingerprints:** Converts a molecule's local atomic neighborhoods into a fixed-length binary vector of 0s and 1s so a machine learning model can read the structure.
- **Tanimoto Similarity:** Compares two molecular structures by dividing the number of shared 1s by the total number of 1s present in either molecule.
 ## Day 2: Visualisation of ActivityCliff
 
 - Visualised moleclues having Tanimoto Similarity >=0.9 and potency difference = 10 * difference in experimental potency. 
 - Evaluated the dataset using classical machine learning models, including Random Forest (RF) and Support Vector Regression (SVR) with an RBF kernel.
 - Calculated prediction errors separately for cliff and non-cliff molecules to analyse model performance across both categories.
 - Evaluated and compared the cliff gap across six different training sets.
 - Generated visualisations to compare prediction errors and cliff gaps across the different training configurations.