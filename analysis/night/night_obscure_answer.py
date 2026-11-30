"""Counterfactual on the panel: what if the answer were as obscure as a typical class-2 natural product?

PubChem route replay (README rule): score = z(FPNet A+B) + w * pop over the whole 10-ppm window, one guess per
identity, structures of the engine-1 pool excluded unless they are the answer. FPNet A+B never saw the panel.
The answer's documentation pop = ln(1+substances) + ln(1+PubMed) is replaced by a fixed value; every other
candidate keeps its own. Reported: MRR@25 for each documentation weight w and each answer documentation level.

usage: python night_obscure_answer.py <scratch>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

S = Path(sys.argv[1])
cand = pd.read_parquet(S / 'dl/panel/pubchem_candidates.parquet',
                       columns=['molecule', 'fpnet_score', 'scorer_key', 'connectivity', 'is_truth', 'in_pool', 'log_substances', 'log_pubmed'])
cand = cand[np.isfinite(cand.fpnet_score) & (~cand.in_pool | cand.is_truth)].copy()
cand['pop'] = (cand.log_substances + cand.log_pubmed).astype(float)
cand['z'] = cand.groupby('molecule', observed=True).fpnet_score.transform(lambda x: (x - x.mean()) / x.std())
cand['ident'] = np.where(cand.scorer_key != '', cand.scorer_key, cand.connectivity)
groups = [(m, g.reset_index(drop=True)) for m, g in cand.groupby('molecule', observed=True)]
N = 250


def mrr(w, answer_pop=None):
    out = []
    for _, g in groups:
        pop = g['pop'].to_numpy().copy()
        if answer_pop is not None:
            pop[g.is_truth.to_numpy()] = answer_pop
        s = g.z.to_numpy() + w * pop
        order = np.argsort(-s, kind='stable')
        ident = g.ident.to_numpy()[order]
        first = ~pd.Series(ident).duplicated().to_numpy()
        tr = g.is_truth.to_numpy()[order][first]
        r = np.flatnonzero(tr)
        out.append(1 / (r[0] + 1) if len(r) and r[0] < 25 else 0.0)
    return np.sum(out) / N


levels = [('réelle (panel)', None), ('8 (peu étudiée)', 8.0), ('5,9 (médiane classe-1)', 5.9), ('2,6 (médiane classe-2)', 2.6), ('0 (aucune)', 0.0)]
ws = [0.0, 0.075, 0.15, 0.25, 0.5]
rows = []
for name, ap in levels:
    rows.append([name] + [round(mrr(w, ap), 3) for w in ws])
T = pd.DataFrame(rows, columns=['documentation de la réponse'] + [f'w={w}' for w in ws])
print(T.to_string(index=False))
T.to_csv(S / 'night_obscure_answer.csv', index=False)
