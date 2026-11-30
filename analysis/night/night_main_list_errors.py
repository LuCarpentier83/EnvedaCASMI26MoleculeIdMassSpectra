"""Where does engine 1's main list go wrong on the 250-molecule panel, in its three situations?

For each situation (reference in other libraries ~ class 1, in pool without reference ~ class 2, removed from the
pool ~ class 3 / PubChem-only), and each molecule whose answer is not rank 1:
  - rank of the answer (2-25, beyond, absent)
  - the winner: same formula as the answer? generated or pool structure? better documented?
  - Tanimoto(winner, answer) when the winner's SMILES is known (pool structures), Murcko scaffold equality

usage: python night_main_list_errors.py <scratch>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

S = Path(sys.argv[1])
P = S / 'dl/panel'
m = pd.read_parquet(P / 'main_candidates.parquet')
diff = pd.read_parquet(P / 'panel_difficulty.parquet').set_index('molecule')
pool = pd.read_parquet(S / 'dl/pool/casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula', 'src'])
nptab = pd.read_parquet(S / 'dl/nptab/natural_products.parquet', columns=['ik14', 'smiles'])
smi_of = dict(zip(nptab.ik14, nptab.smiles)); smi_of.update(dict(zip(pool.key, pool.smiles)))
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_fp, _scaf = {}, {}


def fp(s):
    if s not in _fp:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        _fp[s] = gen.GetFingerprint(mol) if mol is not None else None
        try:
            _scaf[s] = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol is not None else None
        except Exception:
            _scaf[s] = None
    return _fp[s]


SRC = {0: 'generated', 1: 'pool src1', 2: 'pool src2', 3: 'pool src3'}
print('pool src counts (pool_meta.src):', pool.src.value_counts().to_dict())
for scen, g in m.groupby('scenario', sort=False):
    rows = []
    for mol, d in g.groupby('molecule'):
        d = d.sort_values('rank')
        truth = d[d.is_truth]
        r = int(truth['rank'].iloc[0]) if len(truth) else None
        top = d.iloc[0]
        tsmi = smi_of.get(mol)
        wsmi = smi_of.get(top.candidate_key) if top.pool_row >= 0 else None
        tan = scaf_same = None
        if r != 1 and tsmi and wsmi and fp(tsmi) is not None and fp(wsmi) is not None:
            tan = DataStructs.TanimotoSimilarity(fp(tsmi), fp(wsmi))
            scaf_same = _scaf.get(tsmi) == _scaf.get(wsmi) and _scaf.get(tsmi) not in (None, '')
        tform = diff.formula.get(mol)
        rows.append(dict(molecule=mol, rank=r, list_len=len(d), winner_src=SRC.get(int(top.pool_source), top.pool_source),
                         winner_same_formula=(top.formula == tform), winner_pop=top.popularity,
                         truth_pop=(truth.popularity.iloc[0] if len(truth) else np.nan), lib_max=top.lib_max,
                         tanimoto=tan, same_scaffold=scaf_same, pathway=diff.np_pathway.get(mol)))
    R = pd.DataFrame(rows)
    rr = R['rank'].map(lambda x: 0 if x is None or np.isnan(x) or x > 25 else 1 / x)
    print(f'\n######## {scen}: MRR@25 {rr.mean():.3f} | rank1 {int((R["rank"] == 1).sum())} | 2-25 {int(((R["rank"] > 1) & (R["rank"] <= 25)).sum())} '
          f'| beyond 25 {int((R["rank"] > 25).sum())} | absent {int(R["rank"].isna().sum())}')
    W = R[R['rank'] != 1]
    if not len(W):
        continue
    print('wrong leader: same formula as the answer', int(W.winner_same_formula.sum()), 'of', len(W))
    print('wrong leader source:', W.winner_src.value_counts().to_dict())
    print('answer in list but not first:', int(W['rank'].notna().sum()), '| answer absent:', int(W['rank'].isna().sum()))
    pres = W[W['rank'].notna()]
    if len(pres):
        print('  when present: leader better documented than the answer', int((pres.winner_pop > pres.truth_pop).sum()), 'of', len(pres))
    t = W.tanimoto.dropna()
    if len(t):
        print(f'Tanimoto(leader, answer) for pool leaders: n={len(t)} median {t.median():.2f} | >=0.7 {int((t >= 0.7).sum())} | 0.4-0.7 {int(((t >= 0.4) & (t < 0.7)).sum())} | <0.4 {int((t < 0.4).sum())}')
        print('same Murcko scaffold:', int(W.same_scaffold.fillna(False).sum()), 'of', int(W.same_scaffold.notna().sum()))
    print('errors by pathway:', W.pathway.fillna('?').value_counts().head(8).to_dict())
    print('all by pathway   :', R.pathway.fillna('?').value_counts().head(8).to_dict())
    R.to_csv(S / f'night_main_{scen}.csv', index=False)
