import nbformat as nbf
import sys

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 06 — The public 0.495 pipeline, explained

Our first submission (spectral search only) scored **0.143** on the public leaderboard: most test molecules have no reference spectrum, so a pure spectral search cannot find them. The public notebooks reach **~0.495**. This notebook explains how, brick by brick.

Source studied: alex chilton's *CASMI26 0.495 | What Moved the Board: 60 Arms* (a byte-identical run of taeyangg4's notebook, itself the end of a long chain of public forks). A copy without outputs is in `reference/public_0495/`; its embedded 0.465 core pipeline and helper modules are decoded in `reference/public_0495/decoded/`.

Plan:
0. The key notion: the **molecular fingerprint**
1. Engine 1 — the main engine
2. Engine 2 — analog propagation (a second opinion)
3. The PubChem channel — searching 105 million structures
4. Fusion — combining opinions that do not speak the same language
5. The correction layers on top (0.465 → 0.495)

The small code cells only illustrate the ideas on toy examples; they do not run the pipeline."""),
md("""## Overview

```
Stage 1 · three engines propose and score candidates
   Engine 1 (train + COCONUT, 710k)   Engine 2 (train, COCONUT, ChEBI, LIPID MAPS, PubChemLite)   PubChem (105M)
                 \\                                   |                                          /
Stage 2 · combine:  reciprocal-rank fusion  →  isomers re-ordered by predicted spectrum (ICEBERG / GLACIER) or fragments
                                                 ≈ 0.465 public
Stage 3 · correction layers: neural scorer, rank-1 rules, neighbour network, external libraries,
          learned fragment re-ranker, extra generated candidates           → 0.495 public
```

How it maps to what we built:

| our notebooks | where it is in the public pipeline |
|---|---|
| mass filter ±10 ppm | everywhere, in all three engines |
| spectral search + cosine (method 1) | one feature inside engine 1, and the external-library layer |
| method 2 (candidates without spectra + a model) | engine 1, engine 2 and the PubChem channel |
| method 3 (generate new structures) | engine 1's generator and the "P5 tail" layer |"""),
md("""## 0. The key notion: the molecular fingerprint

A **fingerprint** is a vector of 0/1 with thousands of positions (**bits**). Each bit answers a question about the structure, e.g. *"is there an aromatic ring carrying an OH?"*, *"is there a sugar?"*. The usual kind (Morgan / ECFP) has one bit per small **circular neighbourhood** of an atom (the atom, its neighbours, their neighbours…).

- For a **candidate**, the structure is known → RDKit computes its exact fingerprint.
- For the **unknown spectrum**, a neural network (**FPNet**) reads the peaks and **predicts a score for each bit** (how likely the molecule has that substructure).

Two fingerprints are compared with the **Tanimoto similarity** = (bits in common) / (bits in either), between 0 and 1.

Example: quercetin (a flavonoid), isoquercitrin (the same quercetin + a glucose: a *cousin*) and caffeine (unrelated)."""),
code("""from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Draw
import numpy as np
import pandas as pd

MOLS = {
    "quercetin": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "isoquercitrin (quercetin + glucose)": "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O",
    "caffeine": "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
}
mols = {k: Chem.MolFromSmiles(s) for k, s in MOLS.items()}
gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
fps = {k: gen.GetFingerprint(m) for k, m in mols.items()}

for k, fp in fps.items():
    print(f"{k:38s} {fp.GetNumOnBits():3d} bits set out of {fp.GetNumBits()}")
q = fps["quercetin"]
print()
for k in list(MOLS)[1:]:
    common = len(set(q.GetOnBits()) & set(fps[k].GetOnBits()))
    print(f"quercetin vs {k}: {common} of quercetin's {q.GetNumOnBits()} bits in common, "
          f"Tanimoto = {DataStructs.TanimotoSimilarity(q, fps[k]):.2f}")
Draw.MolsToGridImage(list(mols.values()), molsPerRow=3, subImgSize=(260, 200), legends=list(MOLS))"""),
md("""The cousin contains almost all of quercetin's bits; its Tanimoto is only moderate because the glucose adds bits of its own. Caffeine shares almost nothing.

### Scoring a candidate against a predicted fingerprint

FPNet outputs one score (a *logit*: positive = "probably present", negative = "probably absent") per bit. A candidate's score is the **sum of the predicted logits over the bits the candidate has** — written `f·z` in the code (f = candidate fingerprint as 0/1, z = predicted logits). Toy example with 6 bits:"""),
code("""bits = ["aromatic ring", "phenol OH", "C=O ketone", "sugar ring", "N-methyl", "long chain"]
z = np.array([2.5, 1.8, 1.2, 1.5, -2.0, -1.5])          # what FPNet predicts for the unknown spectrum
candidates = {                                           # 0/1 fingerprints of three candidates
    "candidate A (flavonoid glycoside)": [1, 1, 1, 1, 0, 0],
    "candidate B (flavonoid, no sugar)": [1, 1, 1, 0, 0, 0],
    "candidate C (alkaloid)":            [1, 0, 1, 0, 1, 0],
}
pd.DataFrame({name: {"f·z score": float(np.dot(f, z))} for name, f in candidates.items()}).T.sort_values("f·z score", ascending=False)"""),
md("""A wins: it has every substructure predicted as present (positive logits) and none predicted as absent (negative logits). C pays for its N-methyl (−2.0).

**This is "method 2"**: comparing a spectrum to a structure through the fingerprint — no reference spectrum of the candidate is needed.

## 1. Engine 1 — the main engine

| | |
|---|---|
| **Where it searches** | a pool of 710,701 structures (training set + COCONUT natural products), ±10 ppm around the molecule's neutral mass (30 ppm if empty) |
| **It also invents** | "cousins": it takes known molecules with similar spectra and applies common chemical edits (+O, +sugar, −CH₂…) whose mass matches the gap → candidates for class 3 |
| **Evidence per candidate** | FPNet fingerprint agreement (`f·z`); spectral library similarity (our method 1); explained fragments; relations to analogs |
| **How it combines** | **LightGBM**: gradient-boosted decision trees trained to *rank* (put the right structure first), on training molecules hidden from the library; 4 models averaged |
| **Last touch** | **popularity re-rank**: `z(score) + 0.15 × (ln(1 + PubChem substance records) + ln(1 + PubMed articles))` — a well-studied molecule is more likely to be the one found in an extract. This alone added **+0.010** public. Generated (new) structures keep their place. |
| **Output** | top 60 |

Code: `reference/public_0495/decoded/frozen_0465_pipeline.ipynb`, cells 35–39 (the engine itself lives in a public dataset, `casmi26-v4b-models`).

The popularity re-rank on a toy list (`z(x)` = standardized score, mean 0 and std 1):"""),
code("""toy = pd.DataFrame({
    "candidate": ["rare isomer", "well-known natural product", "obscure synthetic"],
    "ranker score": [2.10, 1.95, 1.20],
    "substance records": [2, 450, 1],
    "PubMed articles": [0, 120, 0],
})
s = toy["ranker score"]
toy["z(score)"] = (s - s.mean()) / s.std(ddof=0)
toy["pop"] = np.log1p(toy["substance records"]) + np.log1p(toy["PubMed articles"])
toy["final = z + 0.15·pop"] = toy["z(score)"] + 0.15 * toy["pop"]
toy.sort_values("final = z + 0.15·pop", ascending=False).round(2)"""),
md("""The well-known natural product, nearly tied on spectral evidence, overtakes the rare isomer thanks to its documentation.

## 2. Engine 2 — analog propagation (a second opinion)

Candidates from the training set, COCONUT, ChEBI, LIPID MAPS and PubChemLite. Its signature idea is **analog propagation**:

1. Search the library for spectra of **different** molecules that **look like** ours, within ±200 Da. The comparison shifts peaks by the mass difference, so a molecule with one extra O can still match (*modified cosine*).
2. Those analogs have known structures: take their fingerprints, weighted by similarity **cubed** (the best analogs dominate).
3. A candidate scores well if its fingerprint resembles those of the best analogs (Tanimoto).

**Intuition**: if our spectrum looks like quercetin's shifted by +162 Da, the answer is probably *quercetin + a sugar* — a structural cousin. Even when our molecule was never measured, its cousins often were (section 0: the cousin shares most bits).

It also uses: direct library search (an *entropy* similarity, a variant of our cosine), a fingerprint model, and **MetFrag-lite** (break 1–2 bonds of each candidate *in silico*, measure the share of the measured intensity that these fragments explain).

Two gradient-boosted rankers are blended (0.88 / 0.12), several random seeds averaged → top 40.

Code: decoded cell 32 (embedded modules `pv.py`, `pv_fp.py`, `casmi_engine.py`; functions `analog_search`, `rank_features`).

## 3. The PubChem channel — searching 105 million structures

1. **105,875,489 PubChem structures**, sorted by mass; ±10 ppm can still hold thousands of candidates.
2. Scored by **predicted fingerprint** (FPNet models A+B + a "fold-safe" checkpoint), in two passes for speed: an approximate score on part of the bits keeps the best 5,000, then the full score.
3. Keeps only structures **absent from engine 1's pool** (those are already handled), up to 25.
4. Final score = fingerprint score + **enriched popularity prior** (bonus for known natural products, LOTUS citations, spectral-library depositors).

**Cautious insertion into engine 1's list:**
- if the spectral search already has a very good match (best cosine ≥ 0.9) → PubChem stays out;
- otherwise its candidates are **interleaved** at positions 2, 4, 6, 8, 10 (or 4, 8, 12, 16, 20 when less confident);
- it takes rank 1 only when **clearly** better than the pool (fingerprint margin > 150), or both very well scored and well documented.

Code: decoded cells 33–34 (embedded `CORE`, `RUNNER`) and 42–43 (`merge`, `promote`).

## 4. Fusion — combining opinions that do not speak the same language

**Problem**: scores of different engines are **not comparable** (a "3.2" from engine 1 and a "0.8" from engine 2 are on different scales). **Ranks** are comparable.

**Reciprocal-rank fusion (RRF)**:

$$s(c) = \\frac{1}{3 + r_{\\text{engine 1}}(c)} + \\frac{0.6}{3 + r_{\\text{engine 2}}(c)}$$

A candidate absent from a list gets 0 from that list. The +3 keeps rank 1 from crushing everything; 0.6 gives engine 2 a bit less weight."""),
code("""def rrf(lists, weights, k=3.0):
    \"\"\"Reciprocal-rank fusion: lists of candidate names, best first.\"\"\"
    score = {}
    for lst, w in zip(lists, weights):
        for rank, c in enumerate(lst, start=1):
            score[c] = score.get(c, 0.0) + w / (k + rank)
    return sorted(score.items(), key=lambda kv: -kv[1])

engine1 = ["A", "C", "B", "D", "E"]
engine2 = ["B", "F", "G", "H", "C"]
for cand, s in rrf([engine1, engine2], [1.0, 0.6]):
    r1 = engine1.index(cand) + 1 if cand in engine1 else "-"
    r2 = engine2.index(cand) + 1 if cand in engine2 else "-"
    print(f"{cand}: rank engine1 {r1!s:>2}, rank engine2 {r2!s:>2}  ->  {s:.3f}")"""),
md("""**B wins because both engines agree on it**, even though it is first in only one list. A, first in engine 1 only, falls behind.

**Then isomers are separated.** Among candidates with the **same formula**, forward models **ICEBERG** and **GLACIER** **predict the spectrum** of each candidate and compare it with ours (cosine) — the *structure → spectrum* approach. Where they have no score, MetFrag-lite is used. This is exactly the problem we met in notebook 04 (positional isomers).

**Finally**: deduplicate by the metric identity, fill up to 25, and put engine 2's leader at rank 2 if it is not already rank 1.

Code: decoded cells 44–49 (`fuse2`, `metric_fusion`) and 51–53.

## 5. The correction layers on top (0.465 → 0.495)

Added one by one by different authors, each worth +0.001 to +0.01 on the public board:

| layer | idea |
|---|---|
| neural scorer + consensus | a separate spectrum→structure network re-scores ranks 2–25; rank 1 is kept |
| rank-1 rules | mass accuracy, fragment check, documentation prior decide the leader in some cases |
| neighbour network | test molecules with similar spectra share candidate evidence (they are often related compounds of the same extract) |
| external spectral libraries | extra public MS/MS libraries; a strong match (cosine ≥ 0.85, ≥ 4 matched peaks) is promoted to rank 1 |
| FR 3-25 | a learned fragment re-ranker re-orders ranks 3–25 |
| P5 tail | engine 1 rerun with another parent order; only new generated candidates are added to ranks 3–25 |

**Caveats**
- Many of these gains (+0.001 to +0.004) were tuned **on the public board** (~125 molecules, where one molecule ≈ 0.004–0.008): part of them is noise and may not hold on the private board.
- The public authors acknowledge their local validation leaks (pretrained models have seen the validation molecules), so they tune on the leaderboard.

## Takeaways

- The **predicted fingerprint (FPNet)** is the central brick: it appears in all three engines.
- **Popularity** is a strong, cheap prior for natural-product extracts.
- **Several independent engines + rank fusion** beat any single score.
- **Isomers** (same formula) are separated by spectrum prediction (ICEBERG / GLACIER) or fragment explanation."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, sys.argv[1])
