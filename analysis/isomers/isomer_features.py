"""Isomer bench, steps A and B: for each panel molecule, the answer and its same-formula rivals from the
'spectrum + documentation' shortlist (60 candidates), each scored by every judge we have:
  z_fp       FPNet A+B fingerprint score (z within the molecule's shortlist)
  pop        documentation, ln(1+PubChem substances) + ln(1+PubMed)
  gl, ice    GLACIER / ICEBERG simulated-spectrum cosine (notebook 07)
  mf, mf0    MetFrag-lite explained intensity, tuned settings (default) and the common baseline settings
Spectra: every enveda-np-examples spectrum of the molecule (all adducts).

usage: python isomer_features.py <scratch> <repo>
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds

S, R = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).parent))  # frag_rescore.py sits next to this script
import frag_rescore as fr

T0 = time.time()
sl = pd.read_parquet(S / 'colab_out/shortlist_spectrum_plus_documentation.parquet')
gl = json.load(open(S / 'colab_out/gl_scores.json')); ice = json.load(open(S / 'colab_out/ice_scores.json'))
t = ds.dataset(str(R / 'data/train.parquet')).to_table(filter=ds.field('ingest_lib') == 'enveda-np-examples',
    columns=['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
spec_of = {}
for k, g in t.groupby('inchikey14'):
    spec_of[k] = [dict(mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float) / max(np.max(r.ms2_normalized_intensities), 1e-9),
                       adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1) for r in g.itertuples()]
rows, cache0, cache1 = [], {}, {}
mols = sl.molecule.unique()
for n, m in enumerate(mols):
    d = sl[sl.molecule == m]
    tr = d[d.truth]
    if not len(tr) or m not in spec_of:
        continue
    form = tr.formula.iloc[0]
    iso = d[d.formula == form].drop_duplicates('ident')
    smis = list(iso.smiles)
    mf = fr.score_molecule(spec_of[m], smis, cache=cache0)
    mf0 = fr.score_molecule(spec_of[m], smis, cfg=fr.BASELINE_CFG, cache=cache1)
    for (_, r), a, b in zip(iso.iterrows(), mf, mf0):
        rows.append(dict(molecule=m, smiles=r.smiles, ident=r.ident, truth=bool(r.truth), pos=int(r.pos), z_fp=r.z_fp, pop=r['pop'],
                         gl=gl.get(m, {}).get(r.smiles, np.nan), ice=ice.get(m, {}).get(r.smiles, np.nan),
                         mf=np.nan if a is None else a, mf0=np.nan if b is None else b, n_iso=len(iso)))
    if n % 25 == 0:
        print(f'[{time.time() - T0:5.0f}s] {n}/{len(mols)} molecules', flush=True)
F = pd.DataFrame(rows)
F.to_parquet(S / 'isomers/isomer_features.parquet', index=False)
print('molecules', F.molecule.nunique(), '| candidates', len(F), '| isomers per molecule median', F.groupby('molecule').size().median(),
      '| answer alone in its formula', int((F.groupby('molecule').size() == 1).sum()), f'| {time.time() - T0:.0f}s')
