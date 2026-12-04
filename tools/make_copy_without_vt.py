"""Build a kernel folder: a copy of a V66AG-based notebook folder (0.517 and later) with the VT tier switched off.

The VT cell (virtual natural-product tier: tables casmi26-vt0 / casmi26-vtlp / casmi26-vtpid, which have no public
generator, an open eligibility question on the forum) is stored packed in these notebooks; the script finds it by
unpacking every packed cell and checking its first line, then replaces it with a two-line cell that only prints that
VT is off. No vt_lists.json is written, so the analog-agreement cell after it skips itself ("[agree] no vt_lists.json:
skipped"). The three VT table datasets are unmounted; the scorer models stay mounted (the pipeline's own scorer search
also looks at them). Every other cell is kept byte for byte.
--analog-off also replaces the analog-channel cell (ANALOG_MODE 'dump': it only records candidates for that agreement
cell, so without VT it changes nothing in submission.csv) with a cell that prints that it is off: the run no longer
spends hours on it, and no longer uses its LightGBM ranker (trained by v66ag's author, training code not public).

usage: python tools/make_copy_without_vt.py <base_dir> <out_dir> <slug> "<title>" [--analog-off]
example: python tools/make_copy_without_vt.py kaggle/public_0520_v66ag_overlay_ice_gl_unchanged \
             kaggle/public_0520_without_vt_analog casmi26-0520-without-vt-analog "CASMI26 0520 without VT analog" \
             --analog-off
"""
import argparse
import base64
import json
import lzma
import re
from pathlib import Path

VT_HEADER = '# ===== VIRTUAL NATURAL-PRODUCT TIER'
VT_DATASETS = ['ishankarnick/casmi26-vt0', 'ishankarnick/casmi26-vtlp', 'ishankarnick/casmi26-vtpid']
STUB = ("# VT tier (casmi26-vt0 / casmi26-vtlp / casmi26-vtpid) switched off in this copy: its tables have no public\n"
        "# generator. No vt_lists.json is written, so the analog-agreement bonus skips itself.\n"
        "print('[vt] switched off in this copy', flush=True)\n")
ANALOG_STUB = ("# Analog channel switched off in this copy: in 'dump' mode it only feeds the VT agreement bonus, and VT is off.\n"
               "print('[analog] switched off in this copy', flush=True)\n")

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--analog-off', action='store_true')
a = p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))


def unpacked(src):
    m = re.search(r"b85decode\('([^']+)'\)", src)
    if not m:
        return src
    try:
        return lzma.decompress(base64.b85decode(m.group(1))).decode('utf-8')
    except Exception:
        return src


hits = [i for i, c in enumerate(nb['cells'])
        if c['cell_type'] == 'code' and unpacked(''.join(c['source'])).lstrip().startswith(VT_HEADER)]
assert len(hits) == 1, f'expected one VT cell, found {hits}'
i = hits[0]
nb['cells'][i]['source'] = STUB.splitlines(keepends=True)
nb['cells'][i]['outputs'] = []
nb['cells'][i]['execution_count'] = None
if a.analog_off:
    an = [j for j, c in enumerate(nb['cells']) if c['cell_type'] == 'code'
          and re.search(r"^ANALOG_MODE = 'dump'", unpacked(''.join(c['source'])), re.M)]
    assert len(an) == 1, f'expected one analog cell in dump mode, found {an}'
    nb['cells'][an[0]]['source'] = ANALOG_STUB.splitlines(keepends=True)
    nb['cells'][an[0]]['outputs'] = []
    nb['cells'][an[0]]['execution_count'] = None
    print('analog cell', an[0], 'replaced')
missing = [d for d in VT_DATASETS if d not in meta['dataset_sources']]
assert not missing, f'VT datasets not mounted by the base: {missing}'
meta['dataset_sources'] = [d for d in meta['dataset_sources'] if d not in VT_DATASETS]
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out, '| VT cell', i, 'replaced | cells', len(nb['cells']), '| datasets', len(meta['dataset_sources']))
