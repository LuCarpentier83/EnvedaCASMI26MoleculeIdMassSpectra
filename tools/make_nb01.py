import nbformat as nbf
import sys

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 01 — The problem and the data

This notebook assumes **no chemistry background**. Every term is defined before it is used.

## The big picture: how the data is produced (LC-MS/MS)

Start from a plant leaf ground up in a solvent. The result is a liquid containing **thousands of different molecules mixed together**. We want to know which ones are in there.

### 1. LC — liquid chromatography: **separate the mixture**

Analysing the whole mixture at once would give an unreadable mess of signals. The molecules must be separated first.

**Principle:** the liquid is pushed through a thin tube (a "column") packed with a very fine powder. Each molecule "sticks" more or less to the powder depending on its chemistry:
- molecules that stick little go through fast and come out after ~1 minute;
- molecules that stick a lot go through slowly and come out after ~15 minutes.

It is an **obstacle race**: everyone starts together, but each arrives at a different time. At the end of the tube, molecules come out **roughly one at a time**, so they can be analysed separately.

**For us, LC does not matter**: there is no LC column in the data. It just explains why each spectrum corresponds to a single molecule.

### 2. MS — mass spectrometry: **weigh the molecule**

When it leaves the tube, each molecule enters the mass spectrometer. It is **a scale for molecules**, extremely precise (to within a few ppm, see below).

**The catch:** the instrument can only weigh **electrically charged** objects, because it moves them with electric fields and watches how they react. A normal molecule is neutral, so a charge is attached first:
- usually by **adding a proton H⁺** (a positively charged hydrogen atom);
- or by removing one, which makes it negative.

That is an **adduct**: `[M+H]+` means "molecule M with one H⁺ stuck on it". The scale weighs **molecule + H⁺**; subtract the H⁺ mass (1.007) to get the molecule alone (section 3 below).

Strictly, the instrument measures **m/z** = mass / charge. Here the charge is always ±1, so **m/z ≈ mass**, in **Da** (dalton ≈ mass of one hydrogen atom; our molecules weigh ~150–1,200 Da).

**At this point we know the mass of the whole molecule**: the **precursor**. Mass alone is not enough: hundreds of different molecules can have exactly the same mass (**isomers**).

### 3. MS/MS — **break the molecule and weigh the pieces**

The "second MS" (also called MS2 or *tandem* MS). Inside the instrument:
1. Only the molecules of the mass of interest (e.g. 303.087) are **isolated**; the rest is discarded.
2. They are sent to **collide with a gas** (e.g. nitrogen) and **break into pieces** (**fragments**).
3. **Each charged piece is weighed** with the same scale.

**The result is the MS/MS spectrum**: the list of fragment masses, each with how many were counted (the **intensity**).

The **collision energy** is how hard the impact is:
- soft (20 eV) → the molecule breaks little: large pieces plus the intact molecule;
- hard (60 eV) → it breaks a lot: small pieces.

**Why this is useful:** a molecule always breaks **at its weak points**, and those depend on its structure. Two isomers have the same total mass but break differently, so their pieces have different masses. **The MS/MS spectrum is what tells them apart.**

### Summary

| Step | Role | What we get in the data |
|---|---|---|
| **LC** | separate the mixture | nothing (just: one spectrum = one molecule) |
| **MS** | weigh the whole molecule (+ its H⁺) | `precursor_mz`, `adduct` |
| **MS/MS** | break it, then weigh the pieces | `ms2_mzs`, `ms2_normalized_intensities` |

### What we do with it: subtract, don't divide

We have two kinds of information: the mass of the **whole molecule** (precursor, e.g. 303.087) and the mass of **each piece** (e.g. 153.019, 177.055).
1. **Each piece is a sub-part of the molecule.** Its mass tells which atoms it contains (e.g. "7 C, 5 H, 4 O").
2. **Precursor − piece** = what **left** during the break (a **neutral loss**). E.g. 303.087 − 285.076 = **18.011** = exactly the mass of one water molecule (H₂O) → the molecule lost a water, so it probably carries an OH group.

Putting these pieces together reconstructs the puzzle → the structure → written as SMILES.

In practice we will not solve the puzzle by hand. Two broad approaches:
- **compare** the unknown spectrum with known ones (train holds 2.5 M spectra with their answer);
- **train a model** to learn the link between pieces and structure.

### ppm — parts per million

**ppm is exactly like a percentage, on a much finer scale**: 1 % = 1 part per 100; **1 ppm = 1 part per 1,000,000**. It is a **relative** error:

$$\\text{error (ppm)} = \\frac{\\text{measured} - \\text{true}}{\\text{true}} \\times 10^6$$

Example: true mass of hesperetin + H⁺ = **303.0863**, measured **303.0870** → absolute error 0.0007 Da → relative error 0.0007 / 303.0863 × 10⁶ ≈ **2.3 ppm**.

**Why ppm rather than Da?** The instrument error is **proportional to the mass**. "Accurate to 5 ppm" means:

| measured mass | 5 ppm = |
|---|---|
| 100 Da | 0.0005 Da |
| 300 Da | 0.0015 Da |
| 1,000 Da | 0.005 Da |

One number valid at every mass; a fixed tolerance in Da would be too strict for large molecules and too loose for small ones. (Outside chemistry: 1 ppm ≈ 1 mm over 1 km, or 1 second over 11.5 days.)

**Why it matters for us:** within a few ppm, very few molecular formulas match the measured mass → we keep only candidates whose mass is within ± a few ppm.

## Vocabulary

### Molecule and 2D structure
A **molecule** is a set of atoms (C carbon, H hydrogen, O oxygen, N nitrogen, …) linked by chemical **bonds**. Its **2D structure** is the graph *atoms = nodes, bonds = edges* (single, double, …). It says *who is bonded to whom*, without 3D geometry. Identifying a molecule = finding that graph.

Two molecules can have exactly the same atoms (same **molecular formula**, e.g. C₂H₆O) but a different graph: they are **isomers**, and they are different molecules (C₂H₆O is both ethanol and dimethyl ether).

### SMILES — a molecule written as a string
**SMILES** is a text encoding of that graph, the way JSON encodes a tree:
- letters = atoms (`C`, `O`, `N`…); hydrogens are implicit (filled in to complete each atom's valence),
- atoms written next to each other are bonded; `=` is a double bond,
- parentheses `( )` = a branch,
- digits = ring closures (`c1ccccc1` = a 6-atom ring; lowercase = *aromatic* atoms, a special kind of ring),

So `CCO` = C–C–O = ethanol; `COC` = dimethyl ether (same formula, different graph). **This is what we must output**: a SMILES string.

One molecule can be written as several valid SMILES (start from a different atom). To compare two predictions we therefore use a canonical identifier: the **InChIKey**, a 27-character hash of the structure. Its first 14 characters (**InChIKey14**) only encode the graph (connectivity), not 3D details."""),
code("""from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

examples = {"ethanol": "CCO", "dimethyl ether": "COC", "benzene": "c1ccccc1",
            "caffeine": "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"}
mols = [Chem.MolFromSmiles(s) for s in examples.values()]
for name, m in zip(examples, mols):
    print(f"{name:15s} formula {CalcMolFormula(m):10s} InChIKey14 {Chem.MolToInchiKey(m)[:14]}")
Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(220, 180), legends=list(examples))"""),
md("""Ethanol and dimethyl ether share the formula C₂H₆O but have different InChIKey14s: different molecules.

### Exact mass
Each element has a precisely known mass (C = 12.000000, H = 1.007825, O = 15.994915…), so the **exact mass** of a molecule is computed from its formula to the 6th decimal. That is what we compare with the measured mass, within a ppm tolerance.

### The competition in one sentence
**Given the MS/MS spectra of an unknown molecule, output the SMILES of its 2D structure.**"""),
md("""## Competition rules

- **Input**: for each `molecule_id`, 1 to ~16 spectra (different adducts / collision energies).
- **Output**: up to 25 ranked SMILES, separated by `;`.
- **Metric**: MRR@25 = mean of $1/\\text{rank}$ of the first correct candidate (0 if not in the top 25).
- **Correct** = same *InChIKey14* (first 14 characters of the InChIKey) → only connectivity matters; stereochemistry and tautomers are ignored.
- **Kaggle constraints**: submission through a notebook, no internet, ≤ 9 h. Public external data/models are allowed.

This notebook only covers: the minimal physics, the data format, and what we can extract from the precursor mass."""),
md("""## 1. Load the test set

Reminder: **one MS/MS spectrum = a list of (m/z, intensity) pairs**, normalized so the highest peak equals 1. The **ionization mode** (positive/negative) is the sign of the charge given to the molecule."""),
code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# The notebook can be run from notebooks/ or from the project root
ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
DATA = ROOT / "data"

test = pd.read_parquet(DATA / "test.parquet")
print(test.shape, "->", test.molecule_id.nunique(), "molecules")
test.head(3)"""),
md("""One row = one spectrum. Key columns:

| column | meaning |
|---|---|
| `molecule_id` | molecule identifier; **predictions are per molecule**, not per spectrum |
| `ms2_mzs`, `ms2_normalized_intensities` | the two aligned arrays of the spectrum |
| `precursor_mz` | precursor m/z |
| `adduct`, `ionization_mode` | adduct and sign of the charge |
| `collision_energy_ev` | collision energy(ies); a list of several values = merged spectra |
| `base_peak_intensity` | raw intensity of the highest peak (proxy for signal-to-noise) |

⚠️ The visible `test.parquet` is a **sample drawn from train**. The real test set (≈ 400 timsTOF molecules) is hidden and swapped in when the submission notebook is re-run."""),
code("""s = test.iloc[0]
print("molecule_id :", s.molecule_id)
print("adduct      :", s.adduct, "| precursor m/z:", s.precursor_mz)
print("energy      :", s.collision_energy_ev)
print("n peaks     :", len(s.ms2_mzs))
pd.DataFrame({"mz": s.ms2_mzs, "intensity": s.ms2_normalized_intensities}).nlargest(8, "intensity")"""),
md("## 2. Plot the spectra of one molecule"),
code("""def plot_molecule(df, mol_id):
    sp = df[df.molecule_id == mol_id].sort_values(["ionization_mode", "collision_energy_orig"])
    fig, axes = plt.subplots(len(sp), 1, figsize=(11, 2.3 * len(sp)), sharex=True, squeeze=False)
    for ax, (_, r) in zip(axes[:, 0], sp.iterrows()):
        ax.vlines(r.ms2_mzs, 0, r.ms2_normalized_intensities, lw=0.8)
        ax.axvline(r.precursor_mz, color="tab:orange", ls="--", lw=1)  # precursor
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{r.adduct} | precursor {r.precursor_mz:.4f} | {r.collision_energy_orig} eV | {len(r.ms2_mzs)} peaks",
                     fontsize=9, loc="left")
    axes[-1, 0].set_xlabel("m/z")
    plt.tight_layout()
    plt.show()

plot_molecule(test, "m_005e53")"""),
md("""**Observations**:
- As the energy goes up (40 → 60 eV), intensity shifts toward smaller fragments.
- The "20,40,60" spectrum is a merge: the 20 eV component leaves the precursor intact (large peak on the orange line).
- The negative-mode spectrum has almost nothing in common with the positive ones → **never compare spectra across ionization modes**."""),
md("""## 3. Recover the neutral mass M from the adduct

For an adduct `[M + X]` with charge ±1: $\\; m/z = M + \\Delta_{adduct}$ → $\\; M = m/z - \\Delta_{adduct}$.

Exact shifts for the 10 test adducts (proton = 1.007276 Da; electron mass accounted for):"""),
code("""PROTON = 1.007276
H2O = 18.010565
ADDUCT_DELTA = {
    "[M+H]+":        +PROTON,
    "[M+NH4]+":      +18.033823,
    "[M-H2O+H]+":    PROTON - H2O,
    "[M-2H2O+H]+":   PROTON - 2 * H2O,
    "[M+Na]+":       +22.989218,
    "[M+K]+":        +38.963158,
    "[M-H]-":        -PROTON,
    "[M-H2O-H]-":    -PROTON - H2O,
    "[M+CH2O2-H]-":  +44.998201,   # formate adduct
    "[M+Cl]-":       +34.969402,
}

test["neutral_mass"] = test.precursor_mz - test.adduct.map(ADDUCT_DELTA)
test.loc[test.molecule_id == "m_005e53", ["adduct", "precursor_mz", "neutral_mass"]]"""),
md("""All 4 spectra give the same neutral mass within a few ppm, even though the measured m/z differ (375.07 in positive mode, 373.06 in negative). Let's check this across the whole set: for each molecule, the spread (in ppm) between its spectra."""),
code("""g = test.groupby("molecule_id").neutral_mass
spread_ppm = (g.max() - g.min()) / g.mean() * 1e6
print(spread_ppm.describe().round(2))"""),
md("""### 3.1 What `spread_ppm` is

Two levels of computation:

1. **Per molecule** — take the neutral masses of all its spectra and compute $\\;\\text{spread} = \\dfrac{\\max - \\min}{\\text{mean}} \\times 10^6$. The mean here is the mean of *that molecule's* masses; it only turns an absolute gap (Da) into a relative one (ppm).
2. **Across molecules** — `spread_ppm` is therefore a **Series of 400 numbers, one per molecule**. `describe()` summarizes those 400 numbers.

**Why are so many spreads exactly 0?** A molecule has several spectra, but not necessarily several adducts. If all its spectra share the same precursor value (e.g. all `[M+H]+` from the same measurement), max = min and the spread is 0 — there is nothing to compare."""),
code("""per_mol = pd.DataFrame({
    "n_spectra":   test.groupby("molecule_id").size(),
    "n_adducts":   test.groupby("molecule_id").adduct.nunique(),
    "n_precursor_values": test.groupby("molecule_id").precursor_mz.nunique(),
    "spread_ppm":  spread_ppm,
})
print("molecules with a single precursor value (spread = 0):", (per_mol.n_precursor_values == 1).sum(), "/ 400")
print("number of distinct adducts per molecule:", per_mol.n_adducts.value_counts().sort_index().to_dict())
per_mol.sort_values("spread_ppm", ascending=False).head(8)"""),
md("""### 3.2 Reminder: summary statistics

For $n$ values $x_1, \\dots, x_n$:

| statistic | formula / definition | meaning |
|---|---|---|
| **count** | $n$ | number of values |
| **mean** | $\\bar{x} = \\dfrac{1}{n}\\sum_{i=1}^{n} x_i$ | average value |
| **variance** | $\\sigma^2 = \\dfrac{1}{n-1}\\sum_{i=1}^{n} (x_i - \\bar{x})^2$ | average **squared** distance to the mean |
| **std** (standard deviation) | $\\sigma = \\sqrt{\\sigma^2}$ | **typical distance to the mean**, in the same unit as the data (here ppm) |
| **min / max** | smallest / largest value | range |
| **25 % / 50 % / 75 %** (quartiles) | sort the values; the $q$-quantile is the value with a fraction $q$ of the data below it | 50 % = **median** = middle value |

Notes:
- The variance squares the gaps, so its unit is ppm²; the std takes the square root to get back to ppm, which is why we read the std rather than the variance.
- pandas divides by $n-1$ (not $n$) — the "sample" variance, an unbiased estimate when the data is a sample of a larger population.
- The **mean is pulled by extreme values**, the **median is not**. When a distribution is skewed (many zeros, a few large values — exactly our case), the median describes the typical case better.

**Worked example** on 9 sorted values `0 0 0 0 0 0.4 0.8 1.2 5.5`:"""),
code("""x = pd.Series([0, 0, 0, 0, 0, 0.4, 0.8, 1.2, 5.5])
mean = x.sum() / len(x)
var = ((x - mean) ** 2).sum() / (len(x) - 1)
print(f"mean = {mean:.3f}   variance = {var:.3f}   std = {var ** 0.5:.3f}")
print(f"median = {x.median()}   (5th of 9 sorted values)")
x.describe().round(3)"""),
md("""### 3.3 Reading the real result

With 400 sorted spreads, the 25 % quartile is roughly the 100th value, the median the 200th, the 75 % quartile the 300th. Since ~250 molecules have a spread of 0, the first 250 sorted values are 0 → **25 % and 50 % are 0**. The 75 % quartile (~0.34 ppm) and the max (~5.5 ppm) come from molecules measured with several adducts or several precursor values."""),
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].plot(np.sort(spread_ppm.values), marker=".", lw=0)
for q in (0.25, 0.5, 0.75):
    axes[0].axvline(q * len(spread_ppm), color="gray", ls=":", lw=1)
axes[0].set(title="400 spreads, sorted (dotted = 25/50/75 %)", xlabel="rank", ylabel="spread (ppm)")
axes[1].hist(spread_ppm[spread_ppm > 0], bins=30)
axes[1].set(title="Histogram of non-zero spreads", xlabel="spread (ppm)", ylabel="molecules")
plt.tight_layout()
plt.show()"""),
md("""**What this means for what comes next**:

1. For each molecule we have an exact neutral mass, accurate to ~a few ppm.
2. Any candidate whose exact mass (computed from its SMILES with RDKit) falls outside that tolerance can be **discarded without looking at anything else**. This is our first filter — free and very effective.
3. Mass does not separate **isomers** (same formula, different structure). That is where the MS2 fragments become essential, and that is the core of the competition.

➡️ **Next notebook (02)**: the training set, its source libraries, and how to build an honest local validation."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, sys.argv[1])
