"""Which molecules does the PubChem route (FPNet + documentation + GLACIER) get wrong on the panel, and why?

Per-molecule reciprocal ranks of notebook 07 (shortlist 'spectrum + documentation' and 'spectrum only', GLACIER weight 1)
joined with per-molecule difficulty: documentation of the answer, same-formula decoys in the 10-ppm window, number of
query spectra, ion modes, mass, natural-product pathway, FPNet rank of the answer.

usage: python night_difficulty_factors.py <scratch>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

S = Path(sys.argv[1])
P = S / 'dl/panel'
pm = pd.read_csv(S / 'colab_out/per_molecule_ranks.csv')
doc = pm[(pm.shortlist == 'spectrum + documentation') & (pm.variant == 'GLACIER, weight 1')].set_index('molecule').rr.rename('rr_doc')
spec = pm[(pm.shortlist == 'spectrum only') & (pm.variant == 'GLACIER, weight 1')].set_index('molecule').rr.rename('rr_spec')
diff = pd.read_parquet(P / 'panel_difficulty.parquet').set_index('molecule')
panel = pd.read_parquet(P / 'panel.parquet').set_index('molecule')
cand = pd.read_parquet(P / 'pubchem_candidates.parquet', columns=['molecule', 'is_truth', 'log_substances', 'log_pubmed', 'fpnet_score'])
cand['pop'] = cand.log_substances + cand.log_pubmed
truth = cand[cand.is_truth].groupby('molecule', observed=True)['pop'].max().rename('answer_pop')
# share of window identities better documented than the answer
cand = cand.join(truth, on='molecule')
better = cand.groupby('molecule', observed=True).apply(lambda g: float((g['pop'] > g.answer_pop).mean()) if g.answer_pop.notna().any() else np.nan).rename('share_better_documented')
D = pd.concat([doc, spec, truth, better], axis=1).join(diff[['same_formula_decoy_identities', 'n_query_spectra', 'np_pathway', 'fpnet_score_same_formula_rank_min', 'n_reference_spectra_elsewhere']]).join(panel[['modes', 'measured_neutral_mass']])
D = D[D.rr_doc.notna()]
print('molecules', len(D), '| MRR spectrum+doc+GLACIER', round(D.rr_doc.mean(), 3), '| spectrum only + GLACIER', round(D.rr_spec.mean(), 3))


def table(col, bins=None, labels=None, top=None):
    x = D[col]
    if bins is not None:
        x = pd.cut(x, bins=bins, labels=labels, include_lowest=True)
    g = D.groupby(x, observed=True)
    t = pd.DataFrame({'n': g.size(), 'MRR spectrum+doc': g.rr_doc.mean().round(3), 'top1 %': (g.rr_doc.apply(lambda s: (s == 1).mean()) * 100).round(0),
                      'MRR spectrum only': g.rr_spec.mean().round(3)})
    if top:
        t = t.sort_values('n', ascending=False).head(top)
    print(f'\n== by {col}'); print(t.to_string())


table('answer_pop', bins=[-1, 5, 10, 13, 16, 40], labels=['<5 (presque inconnue)', '5-10', '10-13', '13-16', '>16 (très étudiée)'])
table('share_better_documented', bins=[-0.001, 0.0, 0.001, 0.01, 1], labels=['personne de mieux documenté', '<0,1 %', '0,1-1 %', '>1 %'])
table('same_formula_decoy_identities', bins=[-1, 100, 500, 1500, 1e9], labels=['<100 isomères', '100-500', '500-1500', '>1500'])
table('n_query_spectra', bins=[0, 1, 3, 6, 100], labels=['1 spectre', '2-3', '4-6', '>6'])
table('modes', top=4)
table('measured_neutral_mass', bins=[0, 250, 400, 600, 2000], labels=['<250 Da', '250-400', '400-600', '>600'])
table('np_pathway', top=8)
table('fpnet_score_same_formula_rank_min', bins=[0, 1, 5, 25, 100, 1e9], labels=['FPNet 1er', '2-5', '6-25', '26-100', '>100'])
D.to_csv(S / 'night_difficulty_factors.csv')
