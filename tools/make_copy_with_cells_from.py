"""Build a kernel folder: a copy of a notebook folder with cells taken byte for byte from another notebook appended.

Every cell of the base notebook is kept byte for byte; the donor cells are appended in the order given, unchanged.
The metadata gets the new id, title and code file name, is made private, and gets the donor's dataset sources that the
cells need (only sources the donor mounts, so they are public notebooks' public inputs).

usage: python tools/make_copy_with_cells_from.py <base_dir> <donor_dir> <cell,cell,...> <out_dir> <slug> "<title>"
       [--datasets owner/slug,owner/slug]
example (the 0.517 notebook + the formula consensus and the ICEBERG + GLACIER fusion of the 0.516 exp375 notebook):
    python tools/make_copy_with_cells_from.py kaggle/public_0517_parent_spectrum_reranking_unchanged \
        kaggle/public_0516_exp375_unchanged 54,55 kaggle/public_0517_isomer_simulators_formula_consensus \
        casmi26-0517-isomer-simulators-formula-consensus "CASMI26 0517 isomer simulators formula consensus" \
        --datasets ahmedberatozer/casmi26-glacier,ahmedberatozer/casmi26-iceberg
"""
import argparse
import copy
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('donor_dir'); p.add_argument('cells')
p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--datasets', default='')
a = p.parse_args()


def load(folder):
    meta = json.loads((Path(folder) / 'kernel-metadata.json').read_text(encoding='utf-8'))
    nb = json.loads((Path(folder) / meta['code_file']).read_text(encoding='utf-8'))
    return meta, nb


meta, nb = load(a.base_dir)
donor_meta, donor_nb = load(a.donor_dir)
base_sources = [''.join(c['source']) for c in nb['cells']]
for i in [int(x) for x in a.cells.split(',')]:
    cell = copy.deepcopy(donor_nb['cells'][i])
    assert ''.join(cell['source']) not in base_sources, f'donor cell {i} is already in the base'
    cell['outputs'] = [] if cell['cell_type'] == 'code' else cell.get('outputs')
    if cell['cell_type'] == 'code':
        cell['execution_count'] = None
    else:
        cell.pop('outputs', None)
    cell['id'] = f'donor{i}'
    nb['cells'].append(cell)
for ds in [d for d in a.datasets.split(',') if d]:
    assert ds in donor_meta.get('dataset_sources', []), f'{ds} is not mounted by the donor'
    if ds not in meta['dataset_sources']:
        meta['dataset_sources'].append(ds)
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out, '| cells', len(nb['cells']), '| datasets', len(meta['dataset_sources']))
