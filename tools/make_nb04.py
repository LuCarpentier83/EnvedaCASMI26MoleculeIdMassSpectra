import nbformat as nbf
import sys

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 04 — Improving the spectral search (error analysis → fixes)

Notebook 03 reached **MRR@25 = 0.914** on scenario A. Here we:
1. look at the errors, to understand **why** the search fails;
2. propose fixes that target those causes;
3. measure each fix on the validation and keep only what helps.

This is the standard loop in a competition: **error analysis → hypothesis → experiment → keep or drop**."""),
code("""from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

from library_search import SpectralLibrary
from spectra import clean_spectrum, cosine_greedy
from metric import inchikey14
from validation import load_scenario_a, evaluate

t = time.time()
data = load_scenario_a(ROOT)          # same setup as notebook 03, packaged in src/validation.py
print(f"scenario A ready in {time.time() - t:.0f} s")

baseline = evaluate(data)             # notebook 03 settings
print(f"baseline MRR@25 = {baseline['mrr']:.4f}")"""),
md("""## 1. Error analysis: confident mistakes

We list the molecules where the search is **wrong at rank 1 although its best cosine is ≥ 0.95**, i.e. confident mistakes. For each, we show the true answer, the wrong rank-1 candidate, and **how many peaks** the compared spectra have."""),
code("""unknown, peaks = data["unknown_spectra"], data["peaks"]
library = SpectralLibrary(data["library_meta"], peaks)
meta = data["library_meta"]

rows = []
for key in baseline["ranks"].index:
    if baseline["ranks"][key] == 1 or baseline["top_scores"][key] < 0.95:
        continue
    g = unknown[unknown.inchikey14 == key]
    wrong_smiles = baseline["preds"][key][0]
    wrong_key = meta.loc[meta.normalized_smiles == wrong_smiles, "inchikey14"].iloc[0]
    # find the (unknown spectrum, library spectrum) pair that produced the top score
    best = (0, 0, 0, 0)
    for i, r in g.iterrows():
        u_mz, u_w = clean_spectrum(*peaks[i], r.precursor_mz)
        for lr in meta.index[(meta.inchikey14 == wrong_key) & (meta.ionization_mode == r.ionization_mode)]:
            s, n = cosine_greedy(u_mz, u_w, *library.spec[lr], return_matches=True)
            if s > best[0]:
                best = (s, len(u_mz), len(library.spec[lr][0]), n)
    rows.append(dict(true_answer=g.normalized_smiles.iloc[0], wrong_rank1=wrong_smiles,
                     cosine=round(best[0], 3), peaks_unknown=best[1], peaks_library=best[2],
                     matched_peaks=best[3], true_rank=baseline["ranks"][key]))
errors = pd.DataFrame(rows)
pd.set_option("display.max_colwidth", 60)
errors"""),
md("""Two different causes:

**Cause 1 — positional isomers.** Same atoms, nearly the same assembly; only the position of a group changes (an OH on another carbon of the ring, a sugar attached to another OH…). They lose the same pieces when broken, so their spectra are almost identical. The true answer is right behind (rank 2–3). Hard for the method; we accept it for now.

**Cause 2 — too few peaks.** Look at `peaks_unknown`, `peaks_library` and `matched_peaks`: often 1 to 4. With so few peaks, matching the single biggest peak is enough to get a cosine near 1 — even between unrelated molecules. In arrow terms: in 2–3 dimensions, two random arrows easily point the same way. **A 0.97 cosine on 2 peaks is weak evidence; a 0.97 on 30 peaks is strong.**

Also, notebook 03 scores a candidate with the **max** over the unknown molecule's spectra: a single lucky match on one spectrum is enough, even if the other spectra of the molecule disagree.

## 2. Fixes

**Fix A — penalize scores resting on few matched peaks.** For one pair of spectra:

$$\\text{pair score} = \\cos \\times \\min\\left(1, \\frac{n_{\\text{matched}}}{k}\\right)$$

With $k = 6$: a cosine based on 6+ matched peaks is unchanged; on 3 peaks it is halved; on 1 peak it is divided by 6.

**Fix B — require agreement across all spectra of the molecule.** For each unknown spectrum, take the candidate's best pair score; then the candidate score is the **mean** over the unknown spectra (instead of the max). A candidate must match *every* spectrum (every energy, every adduct) to score high.

**Fix C — keep more small peaks** when cleaning (threshold 0.5 % or 0.1 % instead of 1 %, up to 150–200 peaks), so that fewer spectra end up with only a handful of peaks.

## 3. Experiment

Every combination is evaluated on the same 250 molecules. `min_matches=0` means no penalty."""),
code("""CLEANINGS = {
    "1% / 100 peaks":   dict(min_rel=0.01,  max_peaks=100),
    "0.5% / 150 peaks": dict(min_rel=0.005, max_peaks=150),
    "0.1% / 200 peaks": dict(min_rel=0.001, max_peaks=200),
}
results = []
t = time.time()
for cname, ckw in CLEANINGS.items():
    lib_c = SpectralLibrary(data["library_meta"], peaks, **ckw)     # clean the library once per setting
    for k in (0, 3, 6):
        for agg in ("max", "mean"):
            r = evaluate(data, clean_kw=ckw, library=lib_c, min_matches=k, agg=agg)
            results.append(dict(cleaning=cname, min_matches=k, aggregation=agg, mrr=round(r["mrr"], 4)))
print(f"{len(results)} runs in {time.time() - t:.0f} s")
grid = pd.DataFrame(results).pivot_table(index=["cleaning", "min_matches"], columns="aggregation", values="mrr")
grid"""),
md("""### How to read small differences: the noise level

With 250 molecules, **one** molecule moving from rank 1 to rank 2 changes the MRR by $0.5 / 250 = 0.002$. So differences of 0.002–0.005 between two settings are just one or two molecules: **noise**, not a real improvement. Only consistent gains, seen across settings, are trustworthy.

What is consistent in the grid:
- **penalizing few matched peaks** (`min_matches` 3 or 6) helps in every row;
- **mean** beats **max** in almost every row;
- the cleaning threshold changes little.

We pick **1 % / 100 peaks, `min_matches=6`, `mean`**: the gains of A and B, with the fastest cleaning setting. We do not pick the single best cell of the grid: choosing the maximum of many noisy numbers is a mild form of overfitting to the validation."""),
code("""CHOSEN = dict(min_matches=6, agg="mean")
improved = evaluate(data, library=library, **CHOSEN)
print(f"notebook 03 : {baseline['mrr']:.4f}")
print(f"improved    : {improved['mrr']:.4f}")

def rank_table(ranks):
    return pd.Series({"rank 1": (ranks == 1).sum(), "rank 2-5": ranks.between(2, 5).sum(),
                      "rank 6-25": ranks.between(6, 25).sum(), "not in top 25": ranks.isna().sum()})
pd.DataFrame({"notebook 03": rank_table(baseline["ranks"]), "improved": rank_table(improved["ranks"])})"""),
md("""## 4. Confidence after the fix

Same histogram as notebook 03 section 8: best score when the answer is right at rank 1 vs not. With the penalty, wrong answers based on 1–2 peaks should no longer sit near 1."""),
code("""fig, axes = plt.subplots(1, 2, figsize=(12, 3.2), sharey=True)
bins = np.linspace(0, 1, 41)
for ax, (name, r) in zip(axes, [("notebook 03", baseline), ("improved", improved)]):
    right = r["ranks"] == 1
    ax.hist(r["top_scores"][right], bins=bins, alpha=0.7, label=f"right at rank 1 ({right.sum()})")
    ax.hist(r["top_scores"][~right], bins=bins, alpha=0.7, label=f"wrong at rank 1 ({(~right).sum()})")
    ax.set(title=name, xlabel="best score for the molecule"); ax.legend()
axes[0].set_ylabel("molecules")
plt.tight_layout(); plt.show()"""),
md("""## Summary

- Error analysis found two causes: **positional isomers** (hard, accepted for now) and **spectra with too few peaks** (fixable).
- Fix A (penalty below 6 matched peaks) and Fix B (mean over the molecule's spectra) both help; the cleaning threshold matters little.
- The chosen settings are now available in `SpectralLibrary.search(..., min_matches=6, agg="mean")`.
- Differences below ~0.005 MRR on 250 molecules are noise.

➡️ Next: first Kaggle submission with this method."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, sys.argv[1])
