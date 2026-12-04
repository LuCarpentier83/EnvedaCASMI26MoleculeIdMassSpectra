"""Build a kernel folder: a copy of a public 0.522 notebook (ICE/GL isomer fusion with the leader locked) with its fusion
cell tuned. Only the fusion cell changes; every other cell is kept as it is.

--weights ICE GL   new weights of the two simulators inside same-formula groups of ranks 2-25 (public: 0.8 0.8)
--agree-r1         rank 1 may change, but only when the fusion over ranks 1-25 puts a same-formula isomer first AND
                   both simulators (ICEBERG and GLACIER) score that isomer above the current leader; otherwise the
                   leader stays locked as in the public notebook

usage: python tools/make_fusion_tuned_copy.py <base_dir> <out_dir> <slug> "<title>" [--weights 2.0 2.0] [--agree-r1]
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--weights', nargs=2, type=float)
p.add_argument('--agree-r1', action='store_true')
a = p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
hits = [i for i, c in enumerate(nb['cells']) if 'FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = ' in src(c)]
assert len(hits) == 1, hits
cell = src(nb['cells'][hits[0]])


def sub(old, new):
    global cell
    assert cell.count(old) == 1, old
    cell = cell.replace(old, new)


if a.weights:
    line = [l for l in cell.splitlines() if l.startswith('FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = ')][0]
    sub(line, f'FUSE_KEEP1, FUSE_W_ICE, FUSE_W_GL = True, {a.weights[0]}, {a.weights[1]}  # tuned')
if a.agree_r1:
    sub("_FW = dict(policy=ICEGL_GL_POLICY, status='not run')",
        "_FW = dict(policy=ICEGL_GL_POLICY, status='not run', agree_r1=0)\nFUSE_AGREE1 = True")
    sub("                if _reordered != _top25:\n",
        "                if FUSE_AGREE1 and len(_top25) > 2:\n"
        "                    _ice_d = _ice_m if isinstance(_ice_m, dict) else {}\n"
        "                    _gl_d = _gl_m if isinstance(_gl_m, dict) else {}\n"
        "                    _uo = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms, [_ice_d, _gl_d], _wice,\n"
        "                                                top_n=25, min_covered=2)\n"
        "                    _c, _l = _top25[_uo[0]], _top25[0]\n"
        "                    _vals = [_gl_fuse._clean(d.get(x)) for d in (_ice_d, _gl_d) for x in (_c, _l)]\n"
        "                    if (_uo[0] != 0 and _fms[_uo[0]] and _fms[_uo[0]] == _fms[0] and None not in _vals\n"
        "                            and _vals[0] > _vals[1] and _vals[2] > _vals[3]):\n"
        "                        _reordered = [_c] + [x for x in _reordered if x != _c]\n"
        "                        _FW['agree_r1'] += 1\n"
        "                if _reordered != _top25:\n")
nb['cells'][hits[0]]['source'] = cell
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out, '| fusion cell', hits[0], '| weights', a.weights, '| agree_r1', a.agree_r1)
