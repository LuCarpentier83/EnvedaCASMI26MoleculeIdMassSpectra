"""Can a one- or two-step edit of a known structure produce a class-3-like molecule?

Class-3-like: natural products of the NP table (LOTUS / NPAtlas) that have no PubChem CID and are not in the
engine-1 pool (train + COCONUT), i.e. absent from PubChem and COCONUT like a class-3 test molecule.
Contrast: the 250 panel answers, each excluded from the pool it is searched against.

For each target T we undo common edits (T = P + edit) and look for the precursor P in the pool:
  hydroxylation  (C-OH -> C-H), methylation (X-CH3 -> X-H for X = O, N, C), glycosylation (sugar-O-R -> HO-R,
  hexose / pentose / deoxyhexose). One step = one undo; two steps = two undos.
Also: Tanimoto (Morgan r=2, 2048 bits) of T to its nearest pool structure.

usage: python night_class3_reach.py <scratch>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

S = Path(sys.argv[1])
pool = pd.read_parquet(S / 'dl/pool/casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles'])
POOL = set(pool.key)
n = pd.read_parquet(S / 'dl/nptab/natural_products.parquet', columns=['ik14', 'smiles', 'mono_mass', 'in_casmi_pool', 'pubchem_cid', 'np_pathway'])
n = n[n.mono_mass.between(157, 1159)]
c3 = n[((n.pubchem_cid.fillna(0) == 0)) & ~n.in_casmi_pool.astype(bool)]
diff = pd.read_parquet(S / 'dl/panel/panel_difficulty.parquet').set_index('molecule')
smi_of = dict(zip(n.ik14, n.smiles)); smi_of.update(dict(zip(pool.key, pool.smiles)))
panel = [(k, smi_of.get(k)) for k in diff.index if smi_of.get(k)]


def ik14(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


OH = Chem.MolFromSmarts('[#6][OX2H1]')
ME = Chem.MolFromSmarts('[CH3][#6,#7,#8]')


def undo_once(m):
    out = []
    for a, o in m.GetSubstructMatches(OH):                    # C-OH -> C-H
        rw = Chem.RWMol(m); rw.RemoveAtom(o)
        out.append(rw)
    for c, x in m.GetSubstructMatches(ME):                    # X-CH3 -> X-H
        rw = Chem.RWMol(m); rw.RemoveAtom(c)
        out.append(rw)
    ri = m.GetRingInfo()                                      # sugar-O-R -> HO-R (anomeric C in a ring with one ring O)
    for b in m.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        for c, o in ((a1, a2), (a2, a1)):
            if c.GetSymbol() == 'C' and o.GetSymbol() == 'O' and not b.IsInRing() and c.IsInRing():
                ring_o = [nb for nb in c.GetNeighbors() if nb.GetSymbol() == 'O' and nb.IsInRing() and nb.GetIdx() != o.GetIdx()]
                if not ring_o or o.GetDegree() != 2:
                    continue
                frag = Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False)
                parts = Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False)
                if len(parts) != 2:
                    continue
                for p in parts:
                    try:
                        Chem.SanitizeMol(p)
                    except Exception:
                        break
                else:
                    f = [rdMolDescriptors.CalcMolFormula(p) for p in parts]
                    sugar = {'C6H11O5', 'C5H9O4', 'C6H11O4', 'C6H9O6'}
                    for p, fo in zip(parts, f):
                        other = parts[1 - parts.index(p)] if False else None
                    for i, fo in enumerate(f):
                        if fo in sugar:
                            ag = Chem.RWMol(parts[1 - i])
                            out.append(ag)
    res = []
    for rw in out:
        try:
            mm = rw.GetMol(); Chem.SanitizeMol(mm); res.append(mm)
        except Exception:
            pass
    return res


def reach(smi, self_key):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    one = undo_once(m)
    k1 = {ik14(x) for x in one} - {None, self_key}
    if k1 & POOL:
        return 1
    seen = set()
    for x in one[:60]:
        for y in undo_once(x):
            k = ik14(y)
            if k and k != self_key and k not in seen:
                seen.add(k)
                if k in POOL:
                    return 2
    return 0


gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
print('class-3-like molecules:', len(c3), '| panel answers:', len(panel), flush=True)
rows = []
for name, items in [('class-3-like (absent from PubChem and the pool)', list(zip(c3.ik14, c3.smiles))), ('panel answers (removed from the pool)', panel)]:
    r = [reach(s, k) for k, s in items]
    r = [x for x in r if x is not None]
    rows.append((name, len(r), np.mean([x == 1 for x in r]), np.mean([x in (1, 2) for x in r])))
    print(f'{name}: n={len(r)} | one step {np.mean([x == 1 for x in r]):.0%} | within two steps {np.mean([x in (1, 2) for x in r]):.0%}', flush=True)

# nearest pool neighbour (Tanimoto), excluding the molecule itself
print('fingerprinting the pool ...', flush=True)
keys = pool.key.to_numpy()
fps = []
for s in pool.smiles:
    m = Chem.MolFromSmiles(s)
    fps.append(gen.GetFingerprint(m) if m is not None else gen.GetFingerprint(Chem.MolFromSmiles('C')))
for name, items in [('class-3-like', list(zip(c3.ik14, c3.smiles))), ('panel answers', panel)]:
    best = []
    for k, s in items:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), fps))
        sims[keys == k] = -1
        best.append(sims.max())
    best = np.array(best)
    print(f'{name}: nearest known structure Tanimoto median {np.median(best):.2f} | >=0.85 {np.mean(best >= 0.85):.0%} | 0.7-0.85 {np.mean((best >= 0.7) & (best < 0.85)):.0%} | <0.7 {np.mean(best < 0.7):.0%}', flush=True)
