"""Steps 1 and 2 of the class-3 plan, on engine 1's main list of the 250-molecule panel.

Step 1 - realistic class-3 bench: the 'structure_removed_from_pool' situation (answer absent from the catalogue, only
generated structures can be right), restricted to molecules as far from known chemistry as real class-3 molecules:
nearest known structure (Morgan r2 Tanimoto, the molecule itself excluded) below 0.75.
Step 2 - novelty gate + promotion: flag a molecule as 'probably new' when its leader's ranker score is low; for flagged
molecules move the best generated structures (pool_source 0) up to chosen ranks. Cost measured on the
'structure_in_pool_no_reference' situation (known answers, class-2-like), gain on the removed situation.

usage: python class3_bench_and_gate.py <scratch>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

S = Path(sys.argv[1])
m = pd.read_parquet(S / 'dl/panel/main_candidates.parquet')
pool = pd.read_parquet(S / 'dl/pool/casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles'])
n = pd.read_parquet(S / 'dl/nptab/natural_products.parquet', columns=['ik14', 'smiles'])
smi = dict(zip(n.ik14, n.smiles)); smi.update(dict(zip(pool.key, pool.smiles)))

# ---- nearest known structure for each panel answer (cached) ----
cache = S / 'class3_nearest.csv'
if cache.is_file():
    near = pd.read_csv(cache, index_col=0).nearest
else:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    keys = pool.key.to_numpy()
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s) or Chem.MolFromSmiles('C')) for s in pool.smiles]
    near = {}
    for k in m.molecule.unique():
        mol = Chem.MolFromSmiles(smi.get(k, ''))
        if mol is None:
            continue
        sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), fps)); sims[keys == k] = -1
        near[k] = sims.max()
    near = pd.Series(near, name='nearest'); near.to_frame().to_csv(cache)

lists = {}
for scen, g in m.groupby('scenario'):
    lists[scen] = {mol: d.sort_values('rank') for mol, d in g.groupby('molecule')}
REM, INP = lists['structure_removed_from_pool'], lists['structure_in_pool_no_reference']
hard = [k for k in REM if near.get(k, 1) < 0.75]
print(f'step 1: hard novel bench = {len(hard)} of {len(REM)} panel molecules (nearest known structure < 0.75)')


def rr(d):
    t = np.flatnonzero(d.is_truth.to_numpy())
    return 1 / (t[0] + 1) if len(t) and t[0] < 25 else 0.0


def present(d):
    return bool(d.is_truth.any())


for name, keys in [('all removed', list(REM)), ('hard novel', hard)]:
    r = np.array([rr(REM[k]) for k in keys]); p = np.mean([present(REM[k]) for k in keys])
    print(f'  current main list, {name:12s}: MRR {r.mean():.3f} | answer generated somewhere in the list {p:.0%} | first {np.mean(r == 1):.0%}')


def promote(d, slots, n_gen):
    """Move the best generated structures up to the given ranks, never down."""
    d = d.reset_index(drop=True)
    gen_idx = list(d[d.pool_source == 0].sort_values('ranker_score', ascending=False).head(n_gen).index)
    order = list(d.index)
    for s, idx in zip(slots, gen_idx):
        cur = order.index(idx)
        if cur > s - 1:
            order.pop(cur); order.insert(s - 1, idx)
    return d.loc[order]


top_known = pd.Series({k: d.ranker_score.iloc[0] for k, d in INP.items()})
print('\nstep 2: gate = leader ranker score below the q-quantile of known-answer molecules; promote generated structures')
rows = []
for q in (0.05, 0.10, 0.20):
    th = np.quantile(top_known, q)
    for slots, label in [((2,), 'best invented -> rank 2'), ((1,), 'best invented -> rank 1'), ((2, 3, 4), 'best 3 invented -> ranks 2-4'), ((1, 2, 3), 'best 3 invented -> ranks 1-3')]:
        def run(L, keys):
            out = []
            for k in keys:
                d = L[k]
                if d.ranker_score.iloc[0] < th:
                    d = promote(d, slots, len(slots))
                out.append(rr(d))
            return np.mean(out)
        base_rem, base_hard, base_inp = np.mean([rr(REM[k]) for k in REM]), np.mean([rr(REM[k]) for k in hard]), np.mean([rr(INP[k]) for k in INP])
        g_rem, g_hard, g_inp = run(REM, list(REM)) - base_rem, run(REM, hard) - base_hard, run(INP, list(INP)) - base_inp
        flag_rem = np.mean([REM[k].ranker_score.iloc[0] < th for k in REM]); flag_inp = np.mean([INP[k].ranker_score.iloc[0] < th for k in INP])
        rows.append(dict(gate_quantile=q, rule=label, flagged_new=f'{flag_rem:.0%}', flagged_known=f'{flag_inp:.0%}',
                         gain_new_all=round(g_rem, 3), gain_new_hard=round(g_hard, 3), change_known=round(g_inp, 3),
                         public_estimate=round(0.37 * g_hard + 0.44 * g_inp, 4)))
R = pd.DataFrame(rows)
pd.set_option('display.width', 220)
print(R.to_string(index=False))
R.to_csv(S / 'class3_gate_results.csv', index=False)
