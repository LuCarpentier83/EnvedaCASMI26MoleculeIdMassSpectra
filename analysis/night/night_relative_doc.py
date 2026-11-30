"""Would a relative or capped documentation rule hurt obscure answers less, without losing the famous ones?

PubChem route replay on the panel (same as night_obscure_answer.py). Rules:
  current     z + 0.15 * pop
  cap C       z + 0.15 * min(pop, C)
  percentile  z + W * (share of the window's identities that are less documented than this candidate)
Each rule is scored with the answer's documentation as it is (famous), set to 5.9 (typical NP with spectra),
set to 2.6 (typical NP without spectra), and on the mix suggested by the leaderboard (70 % at 5.9, 30 % at 2.6).

usage: python night_relative_doc.py <scratch>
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
G = []
for _, g in cand.groupby('molecule', observed=True):
    G.append((g.z.to_numpy(), g['pop'].to_numpy(), g.is_truth.to_numpy(), g.ident.to_numpy()))


def rr_list(rule, answer_pop):
    out = []
    for z, pop, t, ident in G:
        p = pop.copy()
        if answer_pop is not None:
            p[t] = answer_pop
        s = z + rule(p)
        o = np.argsort(-s, kind='stable')
        first = ~pd.Series(ident[o]).duplicated().to_numpy()
        r = np.flatnonzero(t[o][first])
        out.append(1 / (r[0] + 1) if len(r) and r[0] < 25 else 0.0)
    return np.sum(out) / 250


def pct(p):
    order = np.argsort(p, kind='stable'); ranks = np.empty(len(p)); ranks[order] = np.arange(len(p))
    return ranks / max(len(p) - 1, 1)


RULES = {
    'actuelle: 0,15 x doc': lambda p: 0.15 * p,
    'plafond 6': lambda p: 0.15 * np.minimum(p, 6),
    'plafond 8': lambda p: 0.15 * np.minimum(p, 8),
    'plafond 10': lambda p: 0.15 * np.minimum(p, 10),
    'rang dans la fenêtre x2': lambda p: 2 * pct(p),
    'rang dans la fenêtre x4': lambda p: 4 * pct(p),
    'sans documentation': lambda p: 0 * p,
}
rows = []
for name, rule in RULES.items():
    a, d59, d26 = rr_list(rule, None), rr_list(rule, 5.9), rr_list(rule, 2.6)
    rows.append([name, round(a, 3), round(d59, 3), round(d26, 3), round(0.7 * d59 + 0.3 * d26, 3)])
T = pd.DataFrame(rows, columns=['règle', 'réponse célèbre (panel)', 'réponse à 5,9', 'réponse à 2,6', 'mélange 70/30'])
print(T.to_string(index=False))
T.to_csv(S / 'night_relative_doc.csv', index=False)
