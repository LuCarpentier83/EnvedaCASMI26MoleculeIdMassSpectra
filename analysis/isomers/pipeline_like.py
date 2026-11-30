"""Compare with what the pipeline really does on isomers: z(FPNet + 0.15 doc) + lam_gl * z(GLACIER) [+ lam_ice * z(ICEBERG)]
inside the same-formula group (gl_fuse.rerank_multi arithmetic), with the answer's documentation real, 5.9 or 2.6.
usage: python pipeline_like.py <scratch>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
S = Path(sys.argv[1])
F = pd.read_parquet(S / 'isomers/isomer_features.parquet')
F = F[F.groupby('molecule').truth.transform('any')]
full = F.groupby('molecule').apply(lambda g: len(g) > 1 and g.gl.notna().all() and g.ice.notna().all() and (g.z_fp > -9.99).any())
F = F[F.molecule.isin(full[full].index)].copy()
F['tie'] = np.random.default_rng(0).random(len(F)) * 1e-9
def z(D, s):
    g = s.groupby(D.molecule); return ((s - g.transform('mean')) / g.transform('std').replace(0, np.nan)).fillna(0)
def mrr(D, sc):
    out = []
    for _, g in D.assign(s=np.asarray(sc) + D.tie.to_numpy()).groupby('molecule'):
        r = np.flatnonzero(g.sort_values('s', ascending=False).truth.to_numpy()); out.append(1 / (r[0] + 1) if len(r) and r[0] < 25 else 0)
    return np.mean(out)
rows = []
for doc_w in (0.15, 0.10, 0.05):
    for lg, li in [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2), (3, 2)]:
        r = {'poids doc': doc_w, 'GLACIER': lg, 'ICEBERG': li}
        for name, lvl in [('doc réelle', None), ('doc 5,9', 5.9), ('doc 2,6', 2.6)]:
            D = F.copy()
            if lvl is not None: D.loc[D.truth, 'pop'] = lvl
            r[name] = mrr(D, z(D, D.z_fp + doc_w * D['pop']) + lg * z(D, D.gl) + li * z(D, D.ice))
        r['mélange classe 2'] = 0.7 * r['doc 5,9'] + 0.3 * r['doc 2,6']
        rows.append(r)
T = pd.DataFrame(rows).round(3)
print('molecules', F.molecule.nunique()); print(T.to_string(index=False)); T.to_csv(S / 'isomers/pipeline_like.csv', index=False)
