"""Build a kernel folder: a copy of a notebook folder with the library counter-evidence cell appended as its last cell.

The cell is tools/library_counter_evidence_cell.py: every top-25 candidate with at least 3 reference spectra of an adduct
the molecule was measured with, whose best cosine with the molecule's spectra is below 0.3, moves to the end of its list.
--rank1 also lets the leader move to rank 2 when its cosine is below 0.2.
Every cell of the base notebook is kept byte for byte; the metadata only gets the new id, title and code file name and
is made private.

usage: python tools/make_counter_evidence_copy.py <base_dir> <out_dir> <slug> "<title>" [--rank1]
example: python tools/make_counter_evidence_copy.py kaggle/public_0515_formula_consensus_unchanged \
             kaggle/public_0515_library_counter_evidence casmi26-0515-library-counter-evidence \
             "CASMI26 0515 library counter evidence"
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--rank1', action='store_true')
p.add_argument('--isomer-swap', action='store_true')
a = p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
cell = (Path(__file__).parent / 'library_counter_evidence_cell.py').read_text(encoding='utf-8').replace('\r\n', '\n')
if a.rank1:
    assert cell.count('CE_RANK1 = False\n') == 1
    cell = cell.replace('CE_RANK1 = False\n', 'CE_RANK1 = True\n')
if a.isomer_swap:  # swap only: the leader and a confirmed same-formula challenger swap; nothing is demoted
    for old, new in [('CE_SWAP = False ', 'CE_SWAP = True  '), ('CE_DEMOTE = True ', 'CE_DEMOTE = False')]:
        assert cell.count(old) == 1
        cell = cell.replace(old, new)
assert not any(c.get('id') == 'counterev' for c in nb['cells']), 'base already has the cell'
nb['cells'].append({'id': 'counterev', 'cell_type': 'code', 'source': cell.rstrip('\n'), 'metadata': {},
                    'outputs': [], 'execution_count': None})
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out, '| cells', len(nb['cells']), '| rank1' if a.rank1 else '| rank 1 kept')
