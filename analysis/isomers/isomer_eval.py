"""Isomer bench, step C: how well does each judge, and a learned combination of judges, rank the answer first
among its same-formula rivals? Evaluated with the answer's documentation as it is, set to 5.9 (typical NP with
public spectra) and to 2.6 (typical NP without public spectra).

Metric: isomer MRR = mean of 1/rank of the answer among its isomers (rank > 25 counts 0).
Combination: logistic regression on judge values z-scored within each molecule, 5-fold cross-validation by
molecule (trained on 4/5 of the molecules, scored on the other 1/5).

usage: python isomer_eval.py <scratch>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

S = Path(sys.argv[1])
F = pd.read_parquet(S / 'isomers/isomer_features.parquet')
F = F[F.groupby('molecule').truth.transform('any') & (F.groupby('molecule').smiles.transform('size') > 1)].copy()
bug = F.groupby('molecule').z_fp.transform(lambda s: (s <= -9.99).all())
F.loc[bug, 'z_fp'] = np.nan
full = F.groupby('molecule').apply(lambda g: g.gl.notna().all() and g.ice.notna().all() and g.z_fp.notna().all())
F = F[F.molecule.isin(full[full].index)].copy()
F['tie'] = np.random.default_rng(0).random(len(F)) * 1e-9
JUDGES = ['z_fp', 'pop', 'gl', 'ice', 'mf', 'mf0']


def zcols(D):
    Z = pd.DataFrame(index=D.index)
    for c in JUDGES:
        g = D.groupby('molecule')[c]
        z = (D[c] - g.transform('mean')) / g.transform('std').replace(0, np.nan)
        Z[c] = z.fillna(0.0)
    return Z


def with_doc(D, level):
    D = D.copy()
    if level is not None:
        D.loc[D.truth, 'pop'] = level
    return D


def mrr(D, score):
    out = []
    for _, g in D.assign(s=np.asarray(score, float) + D.tie.to_numpy()).groupby('molecule'):
        o = g.sort_values('s', ascending=False, kind='stable')
        r = np.flatnonzero(o.truth.to_numpy())
        out.append(1 / (r[0] + 1) if len(r) and r[0] < 25 else 0.0)
    return np.mean(out)


LEVELS = [('doc réelle', None), ('doc 5,9', 5.9), ('doc 2,6', 2.6)]
rows = []
print('molecules', F.molecule.nunique(), '| FPNet missing (bug) for', int(F[bug].molecule.nunique()))
for name, lvl in LEVELS:
    D = with_doc(F, lvl); Z = zcols(D)
    row = {'condition': name, 'ordre de la liste (spectre+doc)': mrr(D, -D.pos.astype(float))}
    for c, lab in [('z_fp', 'FPNet seul'), ('gl', 'GLACIER seul'), ('ice', 'ICEBERG seul'), ('mf', 'MetFrag réglé seul'), ('mf0', 'MetFrag de base seul'), ('pop', 'documentation seule')]:
        row[lab] = mrr(D, Z[c])
    row['FPNet + 0,15 doc (règle actuelle)'] = mrr(D, D.z_fp.fillna(0) + 0.15 * D['pop'])
    rows.append(row)
T = pd.DataFrame(rows).set_index('condition').T.round(3)
print('\n== each judge alone (isomer MRR)'); print(T.to_string())

# learned combinations, 5-fold CV by molecule; trained on the real documentation, tested in each condition
mols = F.molecule.unique()
gkf = GroupKFold(n_splits=5)
SETS = {'spectre seul (FPNet + GLACIER + ICEBERG + MetFrag)': ['z_fp', 'gl', 'ice', 'mf', 'mf0'],
        'spectre + documentation': ['z_fp', 'gl', 'ice', 'mf', 'mf0', 'pop'],
        'FPNet + documentation (comme aujourd\'hui)': ['z_fp', 'pop'],
        'FPNet + GLACIER + documentation': ['z_fp', 'gl', 'pop'],
        'FPNet + MetFrag + documentation': ['z_fp', 'mf', 'pop']}
rows, coefs = [], {}
for sname, cols in SETS.items():
    res = {}
    for name, lvl in LEVELS:
        scores = pd.Series(np.nan, index=F.index)
        for tr_i, te_i in gkf.split(F, groups=F.molecule):
            Dtr = F.iloc[tr_i]; Ztr = zcols(Dtr)
            Dte = with_doc(F.iloc[te_i], lvl); Zte = zcols(Dte)
            clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000).fit(Ztr[cols], Dtr.truth)
            scores.iloc[te_i] = clf.decision_function(Zte[cols])
        res[name] = mrr(with_doc(F, lvl), scores)
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000).fit(zcols(F)[cols], F.truth)
    coefs[sname] = dict(zip(cols, clf.coef_[0].round(2)))
    rows.append(dict(combinaison=sname, **{k: round(v, 3) for k, v in res.items()}))
C = pd.DataFrame(rows).set_index('combinaison')
print('\n== learned combinations, 5-fold cross-validation (isomer MRR)'); print(C.to_string())
print('\n== weights learned on all molecules (z-scored judges)')
for k, v in coefs.items():
    print(f'  {k}: {v}')
T.to_csv(S / 'isomers/judges_alone.csv'); C.to_csv(S / 'isomers/combinations_cv.csv')

print('\n== spectrum judges (learned, out-of-fold) + w x documentation, isomer MRR')
cols = ['z_fp', 'gl', 'ice', 'mf', 'mf0']
oof = pd.Series(np.nan, index=F.index)
for tr_i, te_i in gkf.split(F, groups=F.molecule):
    Dtr = F.iloc[tr_i]
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000).fit(zcols(Dtr)[cols], Dtr.truth)
    oof.iloc[te_i] = clf.decision_function(zcols(F.iloc[te_i])[cols])
rows = []
for w in [0, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0]:
    r = {'poids doc': w}
    for name, lvl in LEVELS:
        D = with_doc(F, lvl); r[name] = mrr(D, oof + w * D['pop'])
    r['mélange classe 2 (70 % à 5,9, 30 % à 2,6)'] = 0.7 * r['doc 5,9'] + 0.3 * r['doc 2,6']
    rows.append(r)
cur = {'poids doc': 'règle actuelle (FPNet + 0,15 doc)'}
for name, lvl in LEVELS:
    D = with_doc(F, lvl); cur[name] = mrr(D, D.z_fp + 0.15 * D['pop'])
cur['mélange classe 2 (70 % à 5,9, 30 % à 2,6)'] = 0.7 * cur['doc 5,9'] + 0.3 * cur['doc 2,6']
G = pd.DataFrame(rows + [cur]).set_index('poids doc').round(3)
print(G.to_string()); G.to_csv(S / 'isomers/stage2_grid.csv')
