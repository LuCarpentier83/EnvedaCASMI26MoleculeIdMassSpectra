"""Spectral library search: rank reference structures by spectrum similarity."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

from spectra import clean_spectrum, cosine_greedy

RDLogger.DisableLog("rdApp.*")
PEAK_COLS = ["ms2_mzs", "ms2_normalized_intensities"]


def structure_masses(smiles: pd.Series, cache: Path | None = None) -> pd.Series:
    """Exact neutral mass of each unique SMILES (cached to parquet: ~1 min to compute)."""
    if cache is not None and cache.exists():
        return pd.read_parquet(cache).set_index("smiles")["mass"]
    uniq = smiles.drop_duplicates()
    masses = [ExactMolWt(m) if (m := Chem.MolFromSmiles(s)) is not None else np.nan for s in uniq]
    out = pd.Series(masses, index=uniq.values, name="mass")
    out.index.name = "smiles"
    if cache is not None:
        out.reset_index().to_parquet(cache)
    return out


def load_peaks(path: Path, rows: np.ndarray, batch_size: int = 200_000) -> dict[int, tuple]:
    """Read the peak arrays of selected rows only, streaming the file in batches.

    `rows` are row positions in the parquet file. Returns {row: (mzs, intensities)}.
    """
    rows = np.sort(np.asarray(rows))
    out, start = {}, 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=PEAK_COLS):
        end = start + batch.num_rows
        lo, hi = np.searchsorted(rows, [start, end])
        if hi > lo:
            local = rows[lo:hi] - start
            taken = batch.take(local)
            cols = []
            for name in PEAK_COLS:
                arr = taken.column(name)
                lens = arr.value_lengths().to_numpy(zero_copy_only=False)
                vals = arr.flatten().to_numpy(zero_copy_only=False)
                cols.append(np.split(vals, np.cumsum(lens)[:-1]))
            for r, mz, it in zip(rows[lo:hi], *cols):
                out[int(r)] = (mz, it)
        start = end
    return out


class SpectralLibrary:
    """Library spectra (known molecules) indexed by the exact mass of their structure."""

    def __init__(self, meta: pd.DataFrame, peaks: dict[int, tuple], **clean_kw):
        # meta: one row per library spectrum, index = file row,
        # columns: inchikey14, normalized_smiles, mass, ionization_mode, precursor_mz
        meta = meta.sort_values("mass")
        self.meta = meta
        self.mass = meta["mass"].to_numpy()
        self.rows = meta.index.to_numpy()
        self.key = meta["inchikey14"].to_numpy()
        self.smiles = meta["normalized_smiles"].to_numpy()
        self.mode = meta["ionization_mode"].to_numpy()
        self.spec = {r: clean_spectrum(*peaks[r], pmz, **clean_kw)
                     for r, pmz in zip(self.rows, meta["precursor_mz"]) if r in peaks}

    def window(self, mass: float, ppm: float) -> slice:
        tol = mass * ppm * 1e-6
        lo, hi = np.searchsorted(self.mass, [mass - tol, mass + tol])
        return slice(lo, hi)

    def search(self, unknown_spectra: list[tuple], mass: float, ppm: float = 10, top_k: int = 25,
               tol: float = 0.01, min_matches: int = 0, agg: str = "max") -> pd.DataFrame:
        """Rank candidate structures for one unknown molecule.

        unknown_spectra: list of (mode, mz, weight) — the unknown molecule's cleaned spectra.
        Every structure within `ppm` of `mass` is a candidate.

        1. Pair score, for one unknown spectrum vs one library spectrum of the same mode:
           cosine, multiplied by min(1, n_matched / min_matches) when min_matches > 0
           (a high cosine resting on 1-2 matched peaks is not trusted).
        2. For each unknown spectrum, keep the candidate's best pair score.
        3. Candidate score = "max" over unknown spectra (notebook 03 behaviour) or
           "mean" over unknown spectra (rewards candidates that match ALL the spectra).

        Returns one row per structure, best first.
        """
        n_unknown = len(unknown_spectra)
        w = self.window(mass, ppm)
        best, smiles = {}, {}
        for k in range(w.start, w.stop):
            key, row = self.key[k], self.rows[k]
            smiles[key] = self.smiles[k]
            per_spectrum = best.setdefault(key, np.zeros(max(n_unknown, 1)))
            if row not in self.spec:
                continue
            lib_mz, lib_w = self.spec[row]
            for u, (mode, u_mz, u_w) in enumerate(unknown_spectra):
                if mode != self.mode[k]:
                    continue
                s, n = cosine_greedy(u_mz, u_w, lib_mz, lib_w, tol, return_matches=True)
                if min_matches > 0:
                    s *= min(1.0, n / min_matches)
                per_spectrum[u] = max(per_spectrum[u], s)
        aggregate = np.max if agg == "max" else np.mean
        res = pd.DataFrame([(k, float(aggregate(v)), smiles[k]) for k, v in best.items()],
                           columns=["inchikey14", "score", "smiles"])
        return res.sort_values("score", ascending=False, kind="stable").head(top_k).reset_index(drop=True)
