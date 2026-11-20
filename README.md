# Enveda CASMI 2026 — Molecule ID from mass spectra

Work for the Kaggle competition [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra): predict the 2D structure (SMILES) of a molecule from its MS/MS spectra. Metric: MRR@25 on InChIKey14.

## Layout

| path | content |
|---|---|
| `notebooks/01_problem_and_data.ipynb` | the problem, LC-MS/MS basics, test data, neutral mass |
| `notebooks/02_train_and_validation.ipynb` | training set, source libraries, local validation design, metric |
| `src/metric.py` | local MRR@25 (InChIKey14 after tautomer canonicalization) |
| `src/plot_*.py` | spectrum plotting helpers |
| `tools/make_nb*.py` | scripts that generate the notebooks |
| `data/` | competition data (not versioned) |

## Setup

```bash
pip install pandas pyarrow numpy rdkit matchms matplotlib jupyter kaggle
kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data
```
