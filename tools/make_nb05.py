import nbformat as nbf
import sys

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 05 — Kaggle submission: spectral library search

**Self-contained** notebook to run on Kaggle (no internet, no `src/` folder): every function is defined here.

Method = notebooks 03 + 04:
1. neutral mass of each test molecule (precursor − adduct);
2. candidates = training structures within ±10 ppm;
3. cosine similarity (greedy matching, √intensity, L2-normalized), penalized below 6 matched peaks;
4. candidate score = mean over the molecule's spectra of its best match; top 25 → `submission.csv`.

Differences with the validation notebooks:
- the library is the **whole cleaned training set** (including `enveda-np-examples`, the closest data to the test);
- structure masses come from `molecular_formula` (no RDKit needed, in case it is not installed on Kaggle);
- molecules with no candidate get a wider window, then a placeholder guess, because the file must not contain empty values.

Runs on CPU in a few minutes. Accelerator: **None**. Internet: **off**."""),
code("""import glob, os, re, time
from collections import defaultdict
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Data folder: Kaggle input if present, otherwise the local project's data/ folder
kaggle_hits = glob.glob("/kaggle/input/**/test.parquet", recursive=True)
if kaggle_hits:
    DATA = os.path.dirname(kaggle_hits[0])
else:
    DATA = "data" if os.path.exists("data/test.parquet") else "../data"
TRAIN, TEST = os.path.join(DATA, "train.parquet"), os.path.join(DATA, "test.parquet")
OUT = "/kaggle/working/submission.csv" if kaggle_hits else "submission.csv"
print("data:", DATA, "| output:", OUT)

PPM, MIN_REL, MAX_PEAKS, MIN_MATCHES, TOL, TOP_K = 10, 0.01, 100, 6, 0.01, 25
t0 = time.time()"""),
md("## 1. Masses: adducts and molecular formulas"),
code("""PROTON, H2O = 1.007276, 18.010565
ADDUCT_DELTA = {
    "[M+H]+": +PROTON, "[M+NH4]+": +18.033823, "[M-H2O+H]+": PROTON - H2O, "[M-2H2O+H]+": PROTON - 2 * H2O,
    "[M+Na]+": +22.989218, "[M+K]+": +38.963158, "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - H2O,
    "[M+CH2O2-H]-": +44.998201, "[M+Cl]-": +34.969402,
}
TEST_ADDUCTS = list(ADDUCT_DELTA)

# Monoisotopic masses (most abundant isotope) of the elements found in the training formulas
ELEMENT = {
    "H": 1.00782503207, "D": 2.01410177812, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956,
    "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371,
    "I": 126.904473, "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213, "Na": 22.9897692809,
    "K": 38.96370668, "As": 74.9215965, "Fe": 55.9349375, "Mg": 23.9850417, "Ca": 39.96259098,
    "Zn": 63.9291422, "Cu": 62.9295975, "Co": 58.933195, "Al": 26.98153863, "Sn": 119.9021947,
    "Hg": 201.970643, "Pt": 194.9647911, "Li": 7.01600455, "Mn": 54.9380451, "Ni": 57.9353429,
    "Cr": 51.9405075, "Gd": 157.9241039, "Ge": 73.9211778, "Te": 129.9062244, "Bi": 208.9803987,
    "Sb": 120.9038157, "Ti": 47.9479463, "V": 50.9439595, "Mo": 97.9054082, "W": 183.9509312,
    "Ag": 106.905097, "Au": 196.9665687, "Pd": 105.903486, "Ru": 101.9043493, "Rh": 102.905504,
    "Ir": 192.9629264, "Ba": 137.9052472, "Sr": 87.9056121, "Cs": 132.905451933, "Rb": 84.911789738,
    "Tl": 204.9744275, "Pb": 207.9766521, "Cd": 113.9033585, "Zr": 89.9047044, "Ga": 68.9255736,
    "In": 114.903878, "Y": 88.9058483,
}
FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\\d*)")

def formula_mass(formula):
    \"\"\"Exact neutral mass from a formula like 'C16H14O6'. NaN if unparsable or charged.\"\"\"
    if not isinstance(formula, str) or not formula or formula[-1] in "+-":
        return np.nan
    total, consumed = 0.0, 0
    for el, n in FORMULA_TOKEN.findall(formula):
        if el not in ELEMENT:
            return np.nan
        total += ELEMENT[el] * (int(n) if n else 1)
        consumed += len(el) + len(n)
    return total if consumed == len(formula) else np.nan"""),
md("## 2. Spectrum cleaning and cosine similarity"),
code("""def clean_spectrum(mzs, intensities, precursor_mz):
    \"\"\"Drop peaks > precursor+2, < 1% of base peak; keep top 100; sqrt; L2-normalize; sort by m/z.\"\"\"
    mz, it = np.asarray(mzs, float), np.asarray(intensities, float)
    keep = mz <= precursor_mz + 2.0
    mz, it = mz[keep], it[keep]
    if it.size == 0:
        return mz, it
    keep = it >= MIN_REL * it.max()
    mz, it = mz[keep], it[keep]
    if it.size > MAX_PEAKS:
        top = np.argpartition(-it, MAX_PEAKS)[:MAX_PEAKS]
        mz, it = mz[top], it[top]
    order = np.argsort(mz)
    mz, it = mz[order], np.sqrt(it[order])
    norm = np.linalg.norm(it)
    return mz, (it / norm if norm > 0 else it)

def cosine_greedy(mz_a, w_a, mz_b, w_b):
    \"\"\"Greedy-matched cosine (peaks within TOL Da, each used once). Returns (score, n_matched).\"\"\"
    if mz_a.size == 0 or mz_b.size == 0:
        return 0.0, 0
    i, j = np.nonzero(np.abs(mz_a[:, None] - mz_b[None, :]) <= TOL)
    if i.size == 0:
        return 0.0, 0
    prod = w_a[i] * w_b[j]
    used_a, used_b = np.zeros(mz_a.size, bool), np.zeros(mz_b.size, bool)
    score, n = 0.0, 0
    for k in np.argsort(-prod):
        if not used_a[i[k]] and not used_b[j[k]]:
            used_a[i[k]] = used_b[j[k]] = True
            score += prod[k]; n += 1
    return float(score), n"""),
md("## 3. Load test spectra and training metadata"),
code("""test = pd.read_parquet(TEST)
test["neutral_mass"] = test.precursor_mz - test.adduct.map(ADDUCT_DELTA)
mol_mass = test.groupby("molecule_id").neutral_mass.median()
print(f"test: {len(test)} spectra, {test.molecule_id.nunique()} molecules")

cols = ["adduct", "ionization_mode", "precursor_mz", "precursor_error_ppm", "molecular_formula",
        "inchikey14", "normalized_smiles"]
train = pd.read_parquet(TRAIN, columns=cols)

# Exact mass of each structure: RDKit if installed (exact, handles isotopes and charges),
# otherwise from the molecular formula (identical for >99% of structures).
uniq = train.drop_duplicates("normalized_smiles")[["normalized_smiles", "molecular_formula"]]
try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    def structure_mass(smi, formula):
        mol = Chem.MolFromSmiles(smi)
        return ExactMolWt(mol) if mol is not None else formula_mass(formula)
    print("masses: RDKit")
except ImportError:
    def structure_mass(smi, formula):
        return formula_mass(formula)
    print("masses: molecular formula (RDKit not installed)")
mass_of = dict(zip(uniq.normalized_smiles, map(structure_mass, uniq.normalized_smiles, uniq.molecular_formula)))
train["mass"] = train.normalized_smiles.map(mass_of)
is_clean = (train.adduct.isin(TEST_ADDUCTS) & (train.precursor_error_ppm.abs() <= 10) & train.mass.notna())
library = train[is_clean].sort_values("mass")
del train
lib_mass = library.mass.to_numpy()
print(f"library: {len(library):,} spectra, {library.inchikey14.nunique():,} structures  ({time.time() - t0:.0f} s)")"""),
md("""## 4. Candidate windows and peak loading

Only the library rows inside some test molecule's mass window are needed. The training file is streamed in batches to load just those peaks."""),
code("""def window(mass, ppm):
    lo, hi = np.searchsorted(lib_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
    return lo, hi

windows = {}
for mid, m in mol_mass.items():
    if np.isnan(m):
        windows[mid] = (0, 0); continue
    lo, hi = window(m, PPM)
    if hi == lo:                       # nothing at 10 ppm: try 20 ppm
        lo, hi = window(m, 2 * PPM)
    windows[mid] = (lo, hi)
needed = np.unique(np.concatenate([library.index.to_numpy()[lo:hi] for lo, hi in windows.values()]))
print(f"library spectra to load: {len(needed):,}")

def load_peaks(path, rows, batch_size=200_000):
    rows, out, start = np.sort(rows), {}, 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size,
                                                    columns=["ms2_mzs", "ms2_normalized_intensities"]):
        end = start + batch.num_rows
        lo, hi = np.searchsorted(rows, [start, end])
        if hi > lo:
            taken = batch.take(rows[lo:hi] - start)
            cols = []
            for name in ("ms2_mzs", "ms2_normalized_intensities"):
                arr = taken.column(name)
                lens = arr.value_lengths().to_numpy(zero_copy_only=False)
                vals = arr.flatten().to_numpy(zero_copy_only=False)
                cols.append(np.split(vals, np.cumsum(lens)[:-1]))
            for r, mz, it in zip(rows[lo:hi], *cols):
                out[int(r)] = (mz, it)
        start = end
    return out

peaks = load_peaks(TRAIN, needed)
lib_spec = {r: clean_spectrum(*peaks[r], p) for r, p in zip(needed, library.loc[needed, "precursor_mz"])}
del peaks
print(f"peaks loaded and cleaned ({time.time() - t0:.0f} s)")"""),
md("## 5. Search every test molecule"),
code("""lib_rows = library.index.to_numpy()
lib_key = library.inchikey14.to_numpy()
lib_smiles = library.normalized_smiles.to_numpy()
lib_mode = library.ionization_mode.to_numpy()
FALLBACK = "C"   # placeholder when no candidate at all (the file must not contain empty values)

predictions = {}
for mid, g in test.groupby("molecule_id"):
    unknown = [(r.ionization_mode, *clean_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz))
               for r in g.itertuples()]
    lo, hi = windows[mid]
    best, smiles = {}, {}
    for k in range(lo, hi):
        key, row = lib_key[k], lib_rows[k]
        smiles[key] = lib_smiles[k]
        per_spectrum = best.setdefault(key, np.zeros(len(unknown)))
        lib_mz, lib_w = lib_spec[row]
        for u, (mode, u_mz, u_w) in enumerate(unknown):
            if mode == lib_mode[k]:
                s, n = cosine_greedy(u_mz, u_w, lib_mz, lib_w)
                per_spectrum[u] = max(per_spectrum[u], s * min(1.0, n / MIN_MATCHES))
    ranked = sorted(best, key=lambda key: -best[key].mean())[:TOP_K]
    predictions[mid] = [smiles[key] for key in ranked] or [FALLBACK]

print(f"search done ({time.time() - t0:.0f} s)")
print("molecules with no candidate:", sum(p == [FALLBACK] for p in predictions.values()))"""),
md("## 6. Write and check `submission.csv`"),
code("""sub = pd.DataFrame({"molecule_id": list(predictions),
                    "smiles": [";".join(p) for p in predictions.values()]})
assert sub.molecule_id.is_unique
assert set(sub.molecule_id) == set(test.molecule_id)
assert sub.smiles.notna().all() and (sub.smiles.str.len() > 0).all()
assert sub.smiles.str.count(";").max() < TOP_K
sub.to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(sub)} rows  (total {time.time() - t0:.0f} s)")
sub.head()"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, sys.argv[1])
