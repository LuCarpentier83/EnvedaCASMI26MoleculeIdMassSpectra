"""Copy the 0.534 notebook and add one cell right after the STRAT cell: the six-source same-formula fusion (rank 1
unlocked) is applied again to the lists that STRAT gave back their pre-overlay version (the weak group).

Why: the six-source fusion runs before STRAT, so STRAT undoes it for the weak group (270 of 400 molecules). The new
cell reuses the scores the fusion left in _C2_E160_STATE (ICEBERG, GLACIER, V10, V9, CP, V11; keyed by SMILES), so no
simulator runs again. Only lists that differ from submission_pre_strat.csv are touched. Fail-closed: any error leaves
submission.csv as it was.

--both-simulators-only   only lists where ICEBERG and GLACIER both scored the candidates
--keep-rank1             rank 1 stays; the fusion only reorders ranks 2-25 of the restored lists

usage: python tools/make_weak_group_fusion_copy.py <base_dir> <out_dir> <slug> "<title>" [--both-simulators-only] [--keep-rank1]
"""
import argparse
import json
from pathlib import Path

CELL = r'''# ===== ours (13 Dec): six-source fusion (rank 1 unlocked) applied again to the lists STRAT restored =====
WGF_BOTH_SIMULATORS_ONLY = False
WGF_KEEP_RANK1 = False
def _wgf_run():
    import sys, json, shutil
    from pathlib import Path
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as rdmd
    aud = {'status': 'init', 'restored': 0, 'eligible': 0, 'reranked': 0, 'r1_moved': 0}
    try:
        st = globals().get('_C2_E160_STATE') or {}
        gf = sys.modules.get('gl_fuse')
        assert gf is not None and st, 'no fusion state'
        root = Path('/kaggle/working')
        sub_p, pre_p = root / 'submission.csv', root / 'submission_pre_strat.csv'
        assert pre_p.is_file(), 'no submission_pre_strat.csv'
        cur = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        pre = pd.read_csv(pre_p, dtype=str, keep_default_na=False)
        col = 'smiles' if 'smiles' in cur.columns else 'predicted_smiles'
        pre_map = dict(zip(pre['molecule_id'].astype(str), pre[col]))
        ice, gl = st.get('_ice_out') or {}, st.get('_gl_out') or {}
        v10, v9, cp, v11 = (st.get(k) or {} for k in ('_v10_out', '_v9_out', '_cp_out', '_v11_out'))
        elig = st.get('_ice_cands_by_mid') or {}
        fcache = {}
        def fm(s):
            if s not in fcache:
                m = Chem.MolFromSmiles(s)
                fcache[s] = rdmd.CalcMolFormula(m) if m is not None else ''
            return fcache[s]
        out = []
        for mid, raw in zip(cur['molecule_id'].astype(str), cur[col]):
            if raw == pre_map.get(mid, raw):
                out.append(raw); continue
            aud['restored'] += 1
            if mid not in elig:
                out.append(raw); continue
            sep = ';' if ';' in raw else ' '
            cands = [s.strip() for s in raw.split(sep) if s.strip()]
            top = cands[:25]
            if len(top) < 3:
                out.append(raw); continue
            aud['eligible'] += 1
            idd, gd = ice.get(mid, {}), gl.get(mid, {})
            hi = any(v is not None for v in idd.values())
            hg = any(v is not None for v in gd.values())
            if WGF_BOTH_SIMULATORS_ONLY and not (hi and hg):
                out.append(raw); continue
            d4 = [v10.get(mid, {}), v9.get(mid, {}), cp.get(mid, {}), v11.get(mid, {})]
            if hi and hg:
                sd, lam = [idd, gd] + d4, [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            elif hi:
                sd, lam = [idd] + d4, [0.34, 0.26, 0.14, 0.14, 0.12]
            elif hg:
                sd, lam = [gd] + d4, [0.34, 0.26, 0.14, 0.14, 0.12]
            else:
                sd, lam = d4, [0.48, 0.22, 0.16, 0.14]
            head, rest = (top[:1], top[1:]) if WGF_KEEP_RANK1 else ([], list(top))
            order = gf.rerank_multi(rest, None, [1.0 / (i + 1) for i in range(len(rest))], [fm(s) for s in rest],
                                    sd, lam, top_n=len(rest), min_covered=2)
            new = head + [rest[i] for i in order]
            assert sorted(new) == sorted(top)
            if new != top:
                aud['reranked'] += 1
                if new[0] != top[0]:
                    aud['r1_moved'] += 1
            out.append(sep.join(new + cands[25:]))
        new_df = cur.copy()
        new_df[col] = out
        assert new_df['molecule_id'].tolist() == cur['molecule_id'].tolist()
        shutil.copyfile(sub_p, root / 'submission_pre_wgf.csv')
        tmp = root / 'submission.wgf_tmp.csv'
        new_df.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(new_df)
        tmp.replace(sub_p)
        aud['status'] = 'applied'
    except Exception as e:
        aud['status'] = 'failed, submission unchanged: ' + repr(e)
    print('[wgf]', json.dumps(aud), flush=True)

_wgf_run()
'''

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--both-simulators-only', action='store_true')
p.add_argument('--keep-rank1', action='store_true')
a = p.parse_args()
if a.both_simulators_only:
    CELL = CELL.replace('WGF_BOTH_SIMULATORS_ONLY = False', 'WGF_BOTH_SIMULATORS_ONLY = True')
if a.keep_rank1:
    CELL = CELL.replace('WGF_KEEP_RANK1 = False', 'WGF_KEEP_RANK1 = True')
base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and '# ===== Ours (STRAT)' in src(c)]
assert len(hits) == 1, hits
nb['cells'].insert(hits[0] + 1, {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                                 'source': CELL.splitlines(keepends=True)})
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out, '| new cell after STRAT cell', hits[0])
