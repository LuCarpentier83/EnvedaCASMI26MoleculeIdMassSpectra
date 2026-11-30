"""Build the Kaggle kernel folder of the DiffMS bench: the 53 'hard class-3-like' panel molecules of
class3_bench_and_gate.py (answer removed from the catalogue, nearest known structure < 0.75), each with its
[M+H]+ enveda-np-examples spectra, embedded (gzip + base64) in diffms_bench.tpl.py.

The bench data come from the competition's train.parquet, so the built kernel file is not versioned.

usage: python build_diffms_bench.py <scratch> <repo> <out_dir>
"""
import sys, json, gzip, base64, shutil
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds

S, R, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HERE = Path(__file__).parent
m = pd.read_parquet(S / 'dl/panel/main_candidates.parquet')
near = pd.read_csv(S / 'class3_nearest.csv', index_col=0).nearest          # written by class3_bench_and_gate.py
rem = sorted(m[m.scenario == 'structure_removed_from_pool'].molecule.unique())
hard = [k for k in rem if near.get(k, 1) < 0.75]
t = ds.dataset(str(R / 'data/train.parquet')).to_table(
    filter=(ds.field('ingest_lib') == 'enveda-np-examples') & (ds.field('adduct') == '[M+H]+'),
    columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'precursor_mz', 'collision_energy_ev',
             'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
bench = []
for k in hard:
    g = t[t.inchikey14 == k]
    if not len(g):
        continue
    spectra = []
    for i, r in enumerate(g.itertuples()):
        it = np.asarray(r.ms2_normalized_intensities, float)
        spectra.append(dict(id=f'{k}_{i}', prec=float(r.precursor_mz),
                            ce=None if r.collision_energy_ev is None else [float(x) for x in np.atleast_1d(r.collision_energy_ev)],
                            mz=[round(float(x), 5) for x in r.ms2_mzs], it=[round(float(x), 5) for x in it / max(it.max(), 1e-12)]))
    bench.append(dict(key=k, smiles=g.normalized_smiles.iloc[0], formula=g.molecular_formula.iloc[0],
                      nearest=round(float(near[k]), 3), spectra=spectra))
print('bench molecules', len(bench), 'of', len(hard), 'hard ones')
b64 = base64.b64encode(gzip.compress(json.dumps(bench).encode(), mtime=0)).decode()
code = (HERE / 'diffms_bench.tpl.py').read_text(encoding='utf-8').replace("'__BENCH__'", repr(b64))
compile(code, 'diffms_bench.py', 'exec')
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'diffms_bench.py').write_text(code, encoding='utf-8')
shutil.copy(HERE / 'kernel-metadata.json', OUT / 'kernel-metadata.json')
json.dump(bench, open(OUT / 'class3_bench.json', 'w'))
print('written', OUT)
