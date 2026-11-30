# Enveda CASMI 2026 — Molecule ID from mass spectra

Work for the Kaggle competition [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra): predict the 2D structure (SMILES) of a molecule from its MS/MS spectra. Metric: MRR@25 on InChIKey14.

## Layout

| path | content |
|---|---|
| `notebooks/01_problem_and_data.ipynb` | the problem, LC-MS/MS basics, test data, neutral mass |
| `notebooks/02_train_and_validation.ipynb` | training set, source libraries, local validation design, metric |
| `notebooks/03_spectral_library_search.ipynb` | method 1: mass filter + cosine similarity search (scenario A) |
| `notebooks/04_improving_search.ipynb` | error analysis + fixes: few-peak penalty, mean over spectra (MRR 0.914 → 0.933) |
| `notebooks/05_kaggle_submission.ipynb` | self-contained Kaggle submission of the spectral search (public LB 0.143) |
| `notebooks/06_public_pipeline_explained.ipynb` | how the public 0.495 pipeline works: fingerprints, engines 1-2, PubChem channel, rank fusion, layers |
| `notebooks/07_forward_models_on_panel_kaggle.ipynb` | Kaggle GPU run: do ICEBERG / GLACIER separate the isomers on the 250-molecule natural-product panel? |
| `notebooks/07_forward_models_on_panel_colab.ipynb` | the same run on Google Colab (free T4 GPU): downloads its inputs from Kaggle, then downloads the results |
| `kaggle/07_forward_models_on_panel/` | notebook 07 with its `kernel-metadata.json` (datasets, GPU T4, internet off) |
| `kaggle/public_0511/` | unchanged private copy of the public 0.511 notebook (0.495 pipeline + v80 model, extlib, APRIOR, UNIQ, NPX, E180X, VT), submitted as is |
| `kaggle/public_0511_without_aprior_npx_e180x/` | the same copy with only the APRIOR, NPX and E180X switches off: its score minus the copy's score is those three layers' effect |
| `kaggle/public_0511_without_aprior/`, `kaggle/public_0511_without_npx/`, `kaggle/public_0511_without_e180x/` | the same copy with only one of those three layers switched off: each score minus the copy's score is that layer's own effect |
| `kaggle/public_0511_half_documentation_weight/` | the same copy with the three documentation weights halved (PubChem channel 0.15 → 0.075, base-list re-rank 0.15 → 0.075, final prior 0.12 → 0.06) and the frozen pipeline's hash recomputed: its score minus the copy's score is the effect of trusting documentation half as much |
| `kaggle/public_0511_aprior_stronger/` | the same copy with the APRIOR weight doubled (0.5 → 1.0), rank 1 still frozen: 0.506 on the public board |
| `kaggle/public_0511_aprior_sure_rank1/` | the same copy where APRIOR may swap ranks 1 and 2, only when the observed adduct pattern is at least e⁴ ≈ 55 times more likely for the rank-2 candidate (lock calibrated on the panel: 1 swap, right): 0.504 on the public board |
| `kaggle/public_0511_documentation_x1_5/`, `kaggle/public_0511_documentation_x2/` | the same copy with the three documentation weights multiplied by 1.5 (0.12 → 0.18, 0.15 → 0.225) or 2 (0.24, 0.3); halving them cost 0.027 on the public board, ×1.5 scored 0.492 (−0.019), so ×2 was not submitted |
| `kaggle/public_0511_without_vt/` | the same copy with VT off and its four datasets unmounted (VT tables casmi26-vt0 / casmi26-vtlp have no public generator, an open eligibility question on the forum): the cost of a submission that is safer under the reproducibility rules: 0.505 on the public board (−0.006) |
| `kaggle/public_0511_isomers_glacier2_iceberg1/` | the same copy where the frozen pipeline's final same-formula re-ranking (cell 49) uses ICEBERG at weight 1 and GLACIER at weight 2 (public: no ICEBERG, GLACIER 1); on the panel's isomer bench this sorts isomers better when the answer is not well documented (class-2 mix 0.631 → 0.714), but it scored 0.428 on the public board (−0.083, see `analysis/README.md`) |
| `reference/public_0495/` | the public 0.495 notebook (outputs stripped) and its decoded embedded sources |
| `docs/index.html` | interactive graph of the 0.511 pipeline (pan, zoom, click a step for its details, in French), served by GitHub Pages |
| `src/validation.py` | scenario-A setup and evaluation helpers |
| `src/metric.py` | local MRR@25 (InChIKey14 after tautomer canonicalization) |
| `src/spectra.py` | neutral mass, spectrum cleaning, greedy cosine |
| `src/library_search.py` | structure masses, streaming peak loader, spectral library search |
| `src/plot_*.py` | spectrum plotting helpers |
| `tools/make_nb*.py` | scripts that generate the notebooks |
| `tools/make_0511_variant.py` | builds a kernel folder from `kaggle/public_0511/` with any combination of changes (documentation factor, APRIOR weight, APRIOR certainty lock, final isomer re-ranking weights, layers off including VT); it rebuilds the six variants already submitted with the same code |
| `analysis/` | error analysis of the 0.511 pipeline and its follow-up tests (isomer bench, class-3 bench, DiffMS kernel builder), with the French report `analysis/report/rapport-erreurs.html`; see `analysis/README.md` |
| `data/` | competition data (not versioned) |

## Setup

```bash
pip install pandas pyarrow numpy rdkit matchms matplotlib jupyter kaggle
kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data
```
