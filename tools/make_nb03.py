import nbformat as nbf
import sys

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 03 — Method 1: spectral library search

**Idea**: if the unknown molecule has already been measured (test class 1), one of the 2.5 M training spectra should look like its spectrum. Find the most similar reference spectra and return their structures.

This is **not a trained model**: it is a similarity search, like a reverse image search. We evaluate it on **scenario A** of notebook 02 (the answer is still in the library, via other libraries).

Pipeline for one unknown molecule:
1. compute its **neutral mass** from precursor + adduct (notebook 01);
2. keep only reference structures whose **exact mass** is within ±10 ppm → the **candidates**;
3. compare the unknown spectra with the candidates' spectra (**cosine similarity**);
4. rank candidates by their best similarity → top 25 = our prediction."""),
md("## 1. Load metadata and compute the exact mass of every structure"),
code("""from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
DATA = ROOT / "data"
TRAIN = DATA / "train.parquet"
sys.path.insert(0, str(ROOT / "src"))

from spectra import neutral_mass, clean_spectrum, cosine_greedy, TEST_ADDUCTS
from library_search import structure_masses, load_peaks, SpectralLibrary
from metric import inchikey14, mrr_at_k

cols = ["ingest_lib", "adduct", "ionization_mode", "precursor_mz", "precursor_error_ppm",
        "inchikey14", "normalized_smiles"]
train = pd.read_parquet(TRAIN, columns=cols)

# Exact mass of each structure, computed by RDKit from its SMILES
# (sum of the exact masses of its atoms). ~1 min the first time, then cached in data/.
mass = structure_masses(train.normalized_smiles, DATA / "structure_mass.parquet")
train["mass"] = train.normalized_smiles.map(mass)
train[["normalized_smiles", "mass"]].drop_duplicates().head()"""),
md("""## 2. Queries and reference library (scenario A)

- **Queries** = the `enveda-np-examples` spectra (our validation molecules), restricted to the 10 test adducts.
- **Reference library** = everything else, cleaned as decided in notebook 02: test adducts only, |precursor error| ≤ 10 ppm.

The row index of `train` is the row position in the parquet file; we keep it to fetch the peaks later."""),
code("""is_val = train.ingest_lib == "enveda-np-examples"
clean = train.adduct.isin(TEST_ADDUCTS) & (train.precursor_error_ppm.abs() <= 10)

queries = train[is_val & train.adduct.isin(TEST_ADDUCTS)].copy()
queries["neutral_mass"] = neutral_mass(queries.precursor_mz, queries.adduct)
ref = train[clean & ~is_val]

# One mass per query molecule: the median over its spectra
mol_mass = queries.groupby("inchikey14").neutral_mass.median()
print(f"{len(queries)} query spectra | {len(mol_mass)} query molecules | {len(ref):,} reference spectra")"""),
md("""## 3. The mass filter: how many candidates per molecule?

For each query molecule, we count the reference **structures** whose exact mass is within ±10 ppm. All of them are isomers (or near-isomers) of the answer: same mass, different structure. The spectrum must decide between them."""),
code("""ref_sorted = ref.sort_values("mass")
ref_mass = ref_sorted.mass.to_numpy()
PPM = 10

n_candidates, needed_rows = {}, []
for key, m in mol_mass.items():
    lo, hi = np.searchsorted(ref_mass, [m * (1 - PPM * 1e-6), m * (1 + PPM * 1e-6)])
    window = ref_sorted.iloc[lo:hi]
    n_candidates[key] = window.inchikey14.nunique()
    needed_rows.append(window.index.to_numpy())
needed_rows = np.unique(np.concatenate(needed_rows))
n_candidates = pd.Series(n_candidates)

print(f"out of {ref.inchikey14.nunique():,} reference structures, the mass filter keeps per molecule:")
print(n_candidates.describe().round(1))
print(f"\\nreference spectra to load: {len(needed_rows):,} (instead of {len(ref):,})")"""),
md("""The mass alone already goes from ~270,000 structures to a median of a few dozen candidates. If we picked one of them at random, we would sometimes be right — that is the **baseline** to beat (section 7).

It also means we only need the peaks of ~120,000 reference spectra, not 2.5 M: this is what makes the search fit in 16 GB of RAM.

## 4. Load the peaks — only for the rows we need

`load_peaks` streams the parquet file in batches of 200,000 rows and keeps only the requested rows. Memory stays small even though the file is 3 GB."""),
code("""t = time.time()
peaks = load_peaks(TRAIN, np.concatenate([needed_rows, queries.index.to_numpy()]))
print(f"{len(peaks):,} spectra loaded in {time.time() - t:.0f} s")"""),
md("""## 5. Cleaning a spectrum

Before comparing, each spectrum goes through `clean_spectrum` (`src/spectra.py`):

| step | why |
|---|---|
| drop peaks above precursor + 2 Da | a fragment cannot weigh more than the molecule it comes from: those peaks are contaminants |
| drop peaks below 1 % of the highest | mostly noise |
| keep the 100 highest peaks | some spectra have thousands of peaks; it bounds the cost |
| intensity → √intensity | raw heights span orders of magnitude; without it, the 1–2 largest peaks dominate the comparison. It also reduces the instrument effect (heights differ between machines, positions do not) |
| scale so that $\\sum w_i^2 = 1$ (L2 normalization) | then the cosine is just a sum of products (next section) |"""),
code("""# Example: a positive-mode spectrum of a molecule with at least 10 candidates (used again in section 6)
row = queries[(queries.ionization_mode == "positive")
              & queries.inchikey14.map(n_candidates).ge(10)].index[0]
raw_mz, raw_int = peaks[row]
c_mz, c_w = clean_spectrum(raw_mz, raw_int, queries.loc[row, "precursor_mz"])

fig, axes = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
axes[0].vlines(raw_mz, 0, raw_int, lw=0.7)
axes[0].set_title(f"raw: {len(raw_mz)} peaks", loc="left", fontsize=10)
axes[1].vlines(c_mz, 0, c_w, lw=0.7, color="tab:green")
axes[1].set_title(f"cleaned: {len(c_mz)} peaks, √intensity, L2-normalized", loc="left", fontsize=10)
axes[1].set_xlabel("m/z")
plt.tight_layout(); plt.show()"""),
md("""## 6. Cosine similarity

Two cleaned spectra A and B, with weights $a_i$ and $b_j$ (L2-normalized):

$$\\text{cos}(A, B) = \\sum_{\\text{matched pairs } (i, j)} a_i \\, b_j \\quad\\in [0, 1]$$

- Peaks $i$ of A and $j$ of B **match** when $|mz_i - mz_j| \\le 0.01$ Da.
- Each peak can be used **once**; the pairs with the largest product are taken first (*greedy* matching).
- 1 = identical spectra, 0 = no peak in common.

This is the usual cosine between two vectors, where each vector has one coordinate per peak position. The normalization makes the score independent of how many peaks a spectrum has.

Example: one query spectrum against reference spectra of the right molecule and of another molecule with the same mass (an isomer)."""),
code("""lib = SpectralLibrary(ref.loc[needed_rows], peaks)

q = queries.loc[row]
same = [r for r in lib.rows if lib.meta.loc[r, "inchikey14"] == q.inchikey14
        and lib.meta.loc[r, "ionization_mode"] == q.ionization_mode]
w = lib.window(mol_mass[q.inchikey14], PPM)
other = [r for r in lib.rows[w] if lib.meta.loc[r, "inchikey14"] != q.inchikey14
         and lib.meta.loc[r, "ionization_mode"] == q.ionization_mode]

print("query:", q.normalized_smiles)
for label, rows in [("same molecule", same[:3]), ("isomer", other[:3])]:
    for r in rows:
        s = cosine_greedy(c_mz, c_w, *lib.spec[r])
        print(f"  {label:14s} {lib.meta.loc[r, 'ingest_lib']:12s} cos = {s:.3f}")"""),
md("""## 7. Run the search on all 250 validation molecules

For each molecule, `SpectralLibrary.search`:
- takes every structure in the mass window as a candidate,
- scores it with the **best** cosine over all (query spectrum, reference spectrum) pairs with the same ionization mode,
- returns the 25 best structures.

Taking the **max** over its spectra means a structure with 1,468 spectra does not win just because it has many (notebook 02, section 4).

We also compute a **mass-only baseline**: same candidates, no spectrum (empty query list → all scores 0 → arbitrary order). The gap between the two is what the MS/MS spectrum brings."""),
code("""truth = {k: inchikey14(g.normalized_smiles.iloc[0]) for k, g in queries.groupby("inchikey14")}

t = time.time()
preds, mass_only, top_scores = {}, {}, {}
for key, g in queries.groupby("inchikey14"):
    qs = [(r.ionization_mode, *clean_spectrum(*peaks[i], r.precursor_mz)) for i, r in g.iterrows()]
    res = lib.search(qs, mol_mass[key], ppm=PPM)
    preds[key] = res.smiles.tolist()
    top_scores[key] = res.score.iloc[0] if len(res) else 0.0
    mass_only[key] = lib.search([], mol_mass[key], ppm=PPM).smiles.tolist()
print(f"search done in {time.time() - t:.0f} s\\n")

print(f"MRR@25 mass only      : {mrr_at_k(mass_only, truth):.3f}")
print(f"MRR@25 spectral search: {mrr_at_k(preds, truth):.3f}")"""),
md("### Where does the right answer land?"),
code("""def rank_of(pred, key14):
    for r, s in enumerate(pred, 1):
        if inchikey14(s) == key14:
            return r
    return None

ranks = pd.Series({k: rank_of(preds[k], truth[k]) for k in truth})
summary = pd.Series({
    "rank 1": (ranks == 1).sum(),
    "rank 2-5": ranks.between(2, 5).sum(),
    "rank 6-25": ranks.between(6, 25).sum(),
    "not in top 25": ranks.isna().sum(),
})
summary"""),
md("""## 8. Can we tell when the search found the molecule?

On the real test, class-1 molecules (answer in the library) are mixed with class 2/3 (answer absent). For each molecule we have the **best cosine** found. If it is high, the search probably found the molecule; if it is low, it probably did not, and we should trust another method (later).

Below: the best cosine when the search is right at rank 1, versus when it is not."""),
code("""top = pd.Series(top_scores)
right = ranks == 1
fig, ax = plt.subplots(figsize=(9, 3.2))
bins = np.linspace(0, 1, 41)
ax.hist(top[right], bins=bins, alpha=0.7, label=f"right at rank 1 ({right.sum()})")
ax.hist(top[~right], bins=bins, alpha=0.7, label=f"wrong at rank 1 ({(~right).sum()})")
ax.set(xlabel="best cosine for the molecule", ylabel="molecules")
ax.legend(); plt.show()"""),
md("""This only uses scenario A (the answer is always available). To set a real threshold we will also need scenario B, where the answer is never in the library: the best cosine there tells us how high a **wrong** match can score. That comes with method 2.

## Summary

- Mass filter (±10 ppm) → a few dozen candidates per molecule.
- Cleaning + cosine similarity (greedy matching, 0.01 Da, √intensity) → rank the candidates.
- **Scenario A** MRR@25 is printed in section 7, far above the mass-only baseline.
- Caveat: scenario A is the easy case. The `np-examples` molecules are common natural products, well covered by public libraries. On the real test, class 2/3 molecules will score 0 with this method.

➡️ Next: build a first submission notebook for Kaggle with this method, then attack method 2 (candidates from a structure database + a model)."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, sys.argv[1])
