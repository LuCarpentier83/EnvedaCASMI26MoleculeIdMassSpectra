"""APRIOR on the 250-molecule panel when it may also change rank 1 (the notebook ships it with rank 1 frozen).

Same base lists as measure_layers.py ('spectrum + documentation' shortlist + GLACIER, cut at 25, molecules without the
-inf FPNet bug). APRIOR's own functions (cell 19) are executed unchanged; only its training set differs:
the panel answers are removed from enveda-180 first, since test answers are not train structures (fair model).
The panel has no library-engine evidence, so the authors' protection of library-confirmed leaders cannot act here:
this is the signal alone at rank 1.

usage: python aprior_certainty_lock_panel.py <scratchpad> <repo>
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

S = Path(sys.argv[1]); ROOT_REPO = Path(sys.argv[2])
TRAIN = str(ROOT_REPO / 'data/train.parquet')
sys.path.insert(0, str(S / 'dl/sim/casmi26-glacier')); sys.path.insert(0, str(ROOT_REPO / 'src'))
import gl_fuse
from metric import inchikey14
T0 = time.time()
log = lambda *a: print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

NS = {}
exec(open(S / 'layers' / 'c19_aprior.py', encoding='utf-8').read(), NS)

# ---- base lists (as in measure_layers.py) ----
O = S / 'colab_out'
sl = pd.read_parquet(O / 'shortlist_spectrum_plus_documentation.parquet')
GL = json.load(open(O / 'gl_scores.json'))
bug = sl.groupby('molecule').z_fp.apply(lambda s: (s == -10).all())
clean = [m for m in sl.molecule.unique() if not bug[m]]
LISTS, TRUTH = {}, {}
for m in clean:
    d = sl[sl.molecule == m].sort_values('pos')
    order = gl_fuse.rerank_multi(list(d.smiles), list(d.ident), list(d.score), list(d.formula), [GL.get(m, {})], [1.0],
                                 top_n=len(d))
    d = d.iloc[order].head(25)
    LISTS[m] = list(d.smiles)
    TRUTH[m] = {s for s, t in zip(d.smiles, d.truth) if t}
log('clean molecules', len(clean))


def score(lists):
    rr = []
    for m in clean:
        pos = [i + 1 for i, s in enumerate(lists[m]) if s in TRUTH[m]]
        rr.append(1 / pos[0] if pos else 0.0)
    return np.array(rr)


BASE = score(LISTS)

# ---- observed adducts of each panel molecule ----
sp = ds.dataset(TRAIN).to_table(columns=['normalized_smiles', 'adduct'],
                                filter=ds.field('ingest_lib') == 'enveda-np-examples').to_pandas()
sp['m'] = sp.normalized_smiles.map(inchikey14)
SEEN = sp.groupby('m').adduct.agg(lambda s: set(map(str, s)))
POS, NEG = {'[M+H]+', '[M+Na]+', '[M+NH4]+', '[M+K]+'}, {'[M-H]-', '[M+CH2O2-H]-', '[M+Cl]-'}
PATTERN = {m: ('both' if SEEN.get(m, set()) & POS and SEEN.get(m, set()) & NEG else
               'positive only' if SEEN.get(m, set()) & POS else
               'negative only' if SEEN.get(m, set()) & NEG else 'none') for m in clean}

# ---- fair training set: enveda-180 without the panel answers ----
answers = {inchikey14(s) for m in clean for s in TRUTH[m]} | set(clean)
e180 = ds.dataset(TRAIN).to_table(columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct'],
                                  filter=ds.field('ingest_lib') == 'enveda-180')
in_e180 = answers & set(e180.column('inchikey14').to_pylist())
log('panel answers present in enveda-180:', len(in_e180), 'of', len(answers))
df = e180.to_pandas()
fair_path = S / 'dl' / 'aprior_fair_train.parquet'
df[~df.inchikey14.isin(answers)].to_parquet(fair_path, index=False)
models, info = NS['ap_train'](str(fair_path))
log('APRIOR trained without the panel answers', info)

feats = NS['_ap_featurizer']()
cache = {}


def cf(s):
    if s not in cache:
        cache[s] = feats(s)
    return cache[s]


LL = {}
for m in clean:
    seen = SEEN.get(m, set())
    if seen & set(NS['_AP_TA']):
        LL[m] = NS['ap_loglik'](models, cf, LISTS[m], {a: (a in seen) for a in NS['_AP_OBS']})
log('log-likelihoods for', len(LL), 'molecules')


import math
base05 = {m: (NS['ap_rerank'](LISTS[m], LL[m], lam=0.5, keep1=True) if m in LL else LISTS[m]) for m in clean}
B05 = score(base05)
ANS_RANK = {m: next((i + 1 for i, s in enumerate(LISTS[m]) if s in TRUTH[m]), 99) for m in clean}
print('panel answers by incoming rank: 1 ->', sum(v == 1 for v in ANS_RANK.values()), '| 2-3 ->', sum(v in (2, 3) for v in ANS_RANK.values()),
      '| 4-25 ->', sum(4 <= v <= 25 for v in ANS_RANK.values()), '| absent ->', sum(v == 99 for v in ANS_RANK.values()))

def sure_swap(m, R, D, L):
    order = base05[m]
    if m not in LL: return order, None
    ll = LL[m]; inc = LISTS[m]
    if ll[0] is None: return order, None
    best, gap = None, -1e9
    for c in range(1, min(R, len(inc))):
        if ll[c] is None: continue
        g = ll[c] - ll[0]
        if g > gap: best, gap = c, g
    if best is None or gap < D or (L is not None and ll[0] > L): return order, None
    lead, ch = inc[0], inc[best]
    return [ch, lead] + [s for s in order if s not in (lead, ch)], best

rows = []
for R in (2, 3):
    for D in (1.0, 2.0, 3.0, 4.0, 5.0):
        for L in (None, math.log(0.05)):
            lists, sw, good, bad = {}, 0, 0, 0
            for m in clean:
                lists[m], c = sure_swap(m, R, D, L)
                if c is not None:
                    sw += 1
                    new_ok = lists[m][0] in TRUTH[m]; old_ok = LISTS[m][0] in TRUTH[m]
                    good += new_ok; bad += old_ok
            r = score(lists)
            rows.append(dict(challenger_max_rank=R, min_loglik_gap=D, leader_pattern_prob_max=('-' if L is None else '5%'),
                             swaps=sw, right=good, wrong=bad, neutral=sw - good - bad, mrr=round(r.mean(), 4), vs_shipped=round(r.mean() - B05.mean(), 4)))
R_ = pd.DataFrame(rows)
print('shipped APRIOR (weight 0.5, rank 1 frozen):', round(B05.mean(), 4))
print(R_.to_string(index=False))
