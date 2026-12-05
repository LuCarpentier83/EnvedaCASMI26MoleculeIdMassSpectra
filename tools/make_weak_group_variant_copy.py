"""Build a kernel folder: a copy of the public 0.524 notebook ("Rerank only where it helps": weak molecules get their
list from before the late rerankers) with its isomer fusion and/or its weak-group threshold changed. Only those lines
change; every other cell is kept as it is.

--leader-lock ICE GL   the ICE/GL fusion keeps rank 1 and only re-sorts same-formula groups in ranks 2-25, with these
                       weights (the change that took the public notebooks from 0.521 to 0.522; the 0.524 fusion is
                       unlocked with weights 0.5/0.5)
--lib-tau X            weak group threshold: a molecule is weak when its best library cosine is below X (public: 0.825)

usage: python tools/make_weak_group_variant_copy.py <base_dir> <out_dir> <slug> "<title>" [--leader-lock 0.8 0.8] [--lib-tau 0.9]
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--leader-lock', nargs=2, type=float)
p.add_argument('--lib-tau', type=float)
a = p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def patch(marker, old, new):
    hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and marker in src(c)]
    assert len(hits) == 1, (marker, hits)
    s = src(nb['cells'][hits[0]])
    assert s.count(old) == 1, old
    nb['cells'][hits[0]]['source'] = s.replace(old, new)
    return hits[0]


if a.leader_lock:
    wi, wg = a.leader_lock
    old = ("                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,\n"
           "                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],\n"
           "                                               [0.5, 0.5], top_n=25, min_covered=2)\n"
           "                _reordered = [_top25[i] for i in _order]\n")
    new = ("                _dicts = [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}]\n"
           "                if len(_top25) > 2:   # leader locked: only ranks 2-25 are re-sorted\n"
           "                    _rest = _top25[1:]\n"
           "                    _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:],\n"
           f"                                                   _dicts, [{wi}, {wg}], top_n=len(_rest), min_covered=2)\n"
           "                    _reordered = [_top25[0]] + [_rest[i] for i in _order]\n"
           "                else:\n"
           "                    _reordered = list(_top25)\n")
    print('fusion cell', patch('# ===== Forward MS/MS Isomer Fusion v2 (guarded), run after the overlay', old, new))
if a.lib_tau is not None:
    print('weak cell', patch('# ===== Ours: the weak group (helper)', "def _weak_group(work='/kaggle/working', lib_tau=0.825):",
                             f"def _weak_group(work='/kaggle/working', lib_tau={a.lib_tau}):"))
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out)
