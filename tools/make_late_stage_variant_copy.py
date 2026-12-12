"""Build a kernel folder: a copy of the public 0.531 notebook (sanpier "Neural Rank-1 Swap") with one of its late stages
changed. Every other cell is kept.

--strat-off           the STRAT cell does nothing: the weak group (no library match, positive mode, 270 of 400 molecules)
                      keeps the late stages (formula-consensus overlay, analog rank-2 insert, six-source fusion) instead
                      of getting its list from before them
--strat-nonweak       the STRAT cell gives the snapshot list to the OTHER group: the late stages are undone for the
                      non-weak molecules and kept for the weak group
--fusion-moves-rank1  the six-source same-formula fusion reorders the whole top 25, rank 1 included (public: rank 1 is
                      locked and only ranks 2-25 are fused)

usage: python tools/make_late_stage_variant_copy.py <base_dir> <out_dir> <slug> "<title>" [--strat-off | --strat-nonweak | --fusion-moves-rank1]
"""
import argparse
import base64
import json
import re
import zlib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--strat-off', action='store_true')
p.add_argument('--strat-nonweak', action='store_true')
p.add_argument('--fusion-moves-rank1', action='store_true')
a = p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def cell_with(marker):
    hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and marker in src(c)]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


def sub(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


if a.strat_off or a.strat_nonweak:
    i = cell_with('# ===== Ours (STRAT)')
    s = src(nb['cells'][i])
    if a.strat_off:
        s = sub(s, "STRAT_ON = True\n", "STRAT_ON = False\n")
    if a.strat_nonweak:
        s = sub(s, "STRAT_GROUP = 'weak' ", "STRAT_GROUP = 'nonweak' ")
    nb['cells'][i]['source'] = s
    print('strat cell', i, '| off' if a.strat_off else '| nonweak')
if a.fusion_moves_rank1:
    i = cell_with("_E160_CELL35_Z = '")
    s = src(nb['cells'][i])
    blob = re.search(r"_E160_CELL35_Z = '([^']+)'", s).group(1)
    code = zlib.decompress(base64.b64decode(blob)).decode('utf-8')
    code = sub(code,
               "                _rest = _top25[1:]\n"
               "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
               "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
               "                assert _reord[0] == _top25[0]\n",
               "                _rest = list(_top25)\n"
               "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 1) for i in range(len(_rest))], _fms, _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
               "                _reord = [_rest[i] for i in _order]\n")
    code = sub(code, "'step6_keep1': True", "'step6_keep1': False")
    nb['cells'][i]['source'] = s.replace(blob, base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode('ascii'))
    print('six-source cell', i, '| rank 1 unlocked')
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out)
