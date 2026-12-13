"""Copy the 0.534 notebook and add hewulayu's MASS-TOP8 cell (tools/cells/mass_band_top8_cell.py) right before the
final proof cell, so it acts on the final list.

What the cell does: inside positions 2-8 of each list, the candidates whose exact mass is within 7 ppm of the band
centre (-1.5 ppm from the molecule's neutral mass) move ahead of the others, keeping their order; rank 1 and ranks 9-25
never move. Any error keeps submission.csv byte for byte.

usage: python tools/make_mass_band_top8_copy.py <base_dir> <out_dir> <slug> "<title>"
"""
import json
import sys
from pathlib import Path

base, out, slug, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
cell = (Path(__file__).parent / 'cells' / 'mass_band_top8_cell.py').read_text(encoding='utf-8')
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and '000-v66ag-proof.json' in src(c)]
assert len(hits) == 1 and hits[0] == len(nb['cells']) - 1, hits
nb['cells'].insert(hits[0], {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                             'source': cell.splitlines(keepends=True)})
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{slug}', title=title, code_file=f'{slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out, '| MASS-TOP8 cell inserted before the proof cell, at', hits[0])
