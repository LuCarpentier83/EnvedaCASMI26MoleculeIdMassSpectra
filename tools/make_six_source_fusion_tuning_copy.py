"""Copy a notebook whose six-source same-formula fusion already moves rank 1 (the 0.534 one) and retune that fusion.

The fusion re-sorts each same-formula group by  z(rank prior) + sum_k lam_k * z(score_k)  (gl_fuse.rerank_multi).

--model-scale X        multiply every lam by X (X > 1: the six sources count more against the current order)
--heavier-simulators   ICEBERG and GLACIER weigh more inside the fusion (both: 0.25/0.25 -> 0.35/0.35; one: 0.34 -> 0.45),
                       the four scorer models share what is left
--log-prior            rank prior -log(1+i) instead of 1/(i+1): the current rank 1 no longer stands far above rank 2

usage: python tools/make_six_source_fusion_tuning_copy.py <base_dir> <out_dir> <slug> "<title>" [options]
"""
import argparse
import base64
import json
import re
import zlib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--model-scale', type=float)
p.add_argument('--heavier-simulators', action='store_true')
p.add_argument('--log-prior', action='store_true')
a = p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sub(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and "_E160_CELL35_Z = '" in src(c)]
assert len(hits) == 1, hits
i = hits[0]
s = src(nb['cells'][i])
blob = re.search(r"_E160_CELL35_Z = '([^']+)'", s).group(1)
code = zlib.decompress(base64.b64decode(blob)).decode('utf-8')
assert "_rest = list(_top25)" in code, 'base must already let the fusion move rank 1'

LAMS = {
    'both': ('[0.25, 0.25, 0.22, 0.10, 0.10, 0.08]', '[0.35, 0.35, 0.15, 0.05, 0.05, 0.05]'),
    'one': ('[0.34, 0.26, 0.14, 0.14, 0.12]', '[0.45, 0.20, 0.12, 0.12, 0.11]'),
    'none': ('[0.48, 0.22, 0.16, 0.14]', None),
}
if a.heavier_simulators:
    code = sub(code, '], ' + LAMS['both'][0], '], ' + LAMS['both'][1])
    assert code.count('], ' + LAMS['one'][0]) == 2
    code = code.replace('], ' + LAMS['one'][0], '], ' + LAMS['one'][1])
    print('six-source | heavier simulators')
if a.model_scale is not None:
    n = 0
    def scale(m):
        global n
        n += 1
        vals = [round(float(x) * a.model_scale, 4) for x in m.group(1).split(',')]
        return m.group(0)[:m.start(1) - m.start(0)] + ', '.join(str(v) for v in vals) + ']'
    code = re.sub(r'_sdicts, _lams = \[[^\]]*\], \[([0-9., ]+)\]', scale, code)
    assert n == 4, n
    print(f'six-source | lams x {a.model_scale}')
if a.log_prior:
    code = sub(code, "_gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 1) for i in range(len(_rest))],",
               "_gl_fuse.rerank_multi(_rest, None, [-__import__('math').log1p(i) for i in range(len(_rest))],")
    print('six-source | log rank prior')

nb['cells'][i]['source'] = s.replace(blob, base64.b64encode(zlib.compress(code.encode('utf-8'), 9)).decode('ascii'))
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out)
