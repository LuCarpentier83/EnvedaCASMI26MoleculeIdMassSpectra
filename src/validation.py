"""Scenario-A validation helpers (see notebooks 02 and 03), so each notebook does not repeat them."""
from pathlib import Path

import numpy as np
import pandas as pd

from library_search import SpectralLibrary, load_peaks, structure_masses
from metric import inchikey14, mrr_at_k
from spectra import TEST_ADDUCTS, clean_spectrum, neutral_mass

VAL_LIB = "enveda-np-examples"
META_COLS = ["ingest_lib", "adduct", "ionization_mode", "precursor_mz", "precursor_error_ppm",
             "inchikey14", "normalized_smiles"]


def load_scenario_a(root: Path, ppm: float = 10) -> dict:
    """Unknown spectra = np-examples; library = the rest, cleaned. Loads only the peaks needed.

    Returns a dict with: unknown_spectra, unknown_mol_mass, library_meta, peaks, truth.
    """
    train_path = root / "data" / "train.parquet"
    train = pd.read_parquet(train_path, columns=META_COLS)
    train["mass"] = train.normalized_smiles.map(
        structure_masses(train.normalized_smiles, root / "data" / "structure_mass.parquet"))

    is_validation = train.ingest_lib == VAL_LIB
    is_clean = train.adduct.isin(TEST_ADDUCTS) & (train.precursor_error_ppm.abs() <= 10)
    unknown_spectra = train[is_validation & train.adduct.isin(TEST_ADDUCTS)].copy()
    unknown_spectra["neutral_mass"] = neutral_mass(unknown_spectra.precursor_mz, unknown_spectra.adduct)
    unknown_mol_mass = unknown_spectra.groupby("inchikey14").neutral_mass.median()

    library_sorted = train[is_clean & ~is_validation].sort_values("mass")
    library_mass = library_sorted.mass.to_numpy()
    needed = [library_sorted.index.to_numpy()[slice(*np.searchsorted(
        library_mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)]))] for m in unknown_mol_mass]
    needed = np.unique(np.concatenate(needed))

    peaks = load_peaks(train_path, np.concatenate([needed, unknown_spectra.index.to_numpy()]))
    truth = {k: inchikey14(g.normalized_smiles.iloc[0]) for k, g in unknown_spectra.groupby("inchikey14")}
    return dict(unknown_spectra=unknown_spectra, unknown_mol_mass=unknown_mol_mass,
                library_meta=train.loc[needed], peaks=peaks, truth=truth)


def evaluate(data: dict, clean_kw: dict | None = None, library: SpectralLibrary | None = None,
             ppm: float = 10, **search_kw) -> dict:
    """Run the search on every unknown molecule. Returns MRR, predictions, ranks and top scores."""
    clean_kw = clean_kw or {}
    library = library or SpectralLibrary(data["library_meta"], data["peaks"], **clean_kw)
    peaks, truth = data["peaks"], data["truth"]
    preds, top_scores = {}, {}
    for key, g in data["unknown_spectra"].groupby("inchikey14"):
        cleaned = [(r.ionization_mode, *clean_spectrum(*peaks[i], r.precursor_mz, **clean_kw))
                   for i, r in g.iterrows()]
        ranking = library.search(cleaned, data["unknown_mol_mass"][key], ppm=ppm, **search_kw)
        preds[key] = ranking.smiles.tolist()
        top_scores[key] = ranking.score.iloc[0] if len(ranking) else 0.0
    ranks = pd.Series({k: next((i + 1 for i, s in enumerate(preds[k]) if inchikey14(s) == truth[k]), np.nan)
                       for k in truth})
    return dict(mrr=mrr_at_k(preds, truth), preds=preds, ranks=ranks, top_scores=pd.Series(top_scores))
