"""Build a kernel folder: a copy of the public 0.526 notebook (jnliang e160: the 0.524 notebook + a six-source isomer
fusion with the leader locked, stored as a zlib+base64 cell) with a few settings changed. Every other cell is kept.

--sim-weights ICE GL   weights of ICEBERG and GLACIER inside the six-source fusion when both scored the molecule
                       (public: 0.25 0.25; the four other sources keep 0.22 0.10 0.10 0.08)
--lib-tau X            weak group threshold of the STRAT cell: a molecule is weak (gets its list from before the late
                       rerankers, so the six-source fusion is undone for it) when its best library cosine is below X
                       (public: 0.825)

usage: python tools/make_six_source_variant_copy.py <base_dir> <out_dir> <slug> "<title>" [--sim-weights 0.4 0.4] [--lib-tau 0.75]
"""
import argparse
import base64
import json
import re
import zlib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--sim-weights', nargs=2, type=float)
p.add_argument('--lib-tau', type=float)
a = p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def cell_with(marker):
    hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and marker in src(c)]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


if a.sim_weights:
    wi, wg = a.sim_weights
    i = cell_with("_E160_CELL35_Z = '")
    s = src(nb['cells'][i])
    blob = re.search(r"_E160_CELL35_Z = '([^']+)'", s).group(1)
    code = zlib.decompress(base64.b64decode(blob)).decode('utf-8')
    old = "_sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]"
    assert code.count(old) == 1
    code = code.replace(old, f"_sdicts, _lams = [_id, _gd, _v10d, _v9d, _cd, _v11d], [{wi}, {wg}, 0.22, 0.10, 0.10, 0.08]")
    old_a = "'pos_lams': [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]"
    assert code.count(old_a) == 1
    code = code.replace(old_a, f"'pos_lams': [{wi}, {wg}, 0.22, 0.10, 0.10, 0.08]")
    new_blob = base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode('ascii')
    nb['cells'][i]['source'] = s.replace(blob, new_blob)
    print('six-source cell', i, '| ICE/GL weights', wi, wg)
if a.lib_tau is not None:
    i = cell_with('# ===== Ours: the weak group (helper)')
    s = src(nb['cells'][i])
    old = "def _weak_group(work='/kaggle/working', lib_tau=0.825):"
    assert s.count(old) == 1
    nb['cells'][i]['source'] = s.replace(old, f"def _weak_group(work='/kaggle/working', lib_tau={a.lib_tau}):")
    print('weak cell', i, '| lib_tau', a.lib_tau)
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out)
