"""Generate notebooks/07_forward_models_on_panel_kaggle.ipynb (runs on Kaggle, GPU T4).

The code cells are also kept in CELLS so that tools/test_nb07.py can run the CPU parts locally.
"""
import nbformat as nbf
import sys

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = {}

CELLS['config'] = """import os, sys, glob, json, time, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

T0 = time.time()
N_SHORT = 60          # candidates kept per shortlist (the casmi26-iceberg README recommends 60)
DOC_W = 0.25          # documentation weight of the pipeline's PubChem rule: z(FPNet) + 0.25 * pop
ICE_BUDGET = 7200     # seconds; molecules not reached keep no score (= shortlist order)
GL_BUDGET = 7200
OUT = Path('/kaggle/working')

def find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]

PANEL = Path(find('pubchem_candidates.parquet')).parent
PC_DIR = Path(find('casmi26-pubchem-tier/pc_smiles.npy')).parent
TRAIN = find('train.parquet')
ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
for name, p in [('panel', PANEL), ('PubChem tier', PC_DIR), ('train', TRAIN), ('ICEBERG', ICE_PKG), ('GLACIER', GL_PKG)]:
    print(f'{name:12s} {p}')"""

CELLS['rdkit'] = """# RDKit 2026.03.3 = the version of the competition metric (identity keys, formulas).
# ICEBERG/GLACIER use their own RDKit 2025.03.6 inside their subprocess (installed later).
from importlib.metadata import version, PackageNotFoundError
try:
    have = version('rdkit')
except PackageNotFoundError:
    have = None
if have != '2026.3.3':
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    whl = [w for w in glob.glob('/kaggle/input/**/rdkit-2026.3.3-*.whl', recursive=True) if tag in w]
    assert whl, 'RDKit 2026.3.3 wheel missing: attach the dataset metric/rdkit-2026-3-3-wheel'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], check=True)
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
import rdkit
RDLogger.DisableLog('rdApp.*')
print('rdkit', rdkit.__version__)

_TAUT = rdMolStandardize.TautomerEnumerator()

def scorer_key(smiles):
    \"\"\"InChIKey14 after tautomer canonicalization, as the competition metric does.\"\"\"
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToInchiKey(_TAUT.Canonicalize(mol))[:14]
    except Exception:
        return None"""

CELLS['shortlists'] = """# Every PubChem candidate of the 250 panel molecules (10-ppm mass window), with the public FPNet A+B score
c = pd.read_parquet(PANEL / 'pubchem_candidates.parquet',
                    columns=['molecule', 'tier_row', 'fpnet_score', 'connectivity', 'scorer_key', 'is_truth',
                             'log_substances', 'log_pubmed'])
c['molecule'] = c.molecule.astype(str)
c['ident'] = np.where(c.scorer_key != '', c.scorer_key, c.connectivity)      # one guess per scored identity
c['pop'] = c.log_substances.fillna(0.0) + c.log_pubmed.fillna(0.0)          # documentation prior
g = c.groupby('molecule').fpnet_score
c['z_fp'] = ((c.fpnet_score - g.transform('mean')) / g.transform('std')).fillna(-10.0)
c['s_spec'] = c.z_fp                       # spectrum only
c['s_doc'] = c.z_fp + DOC_W * c['pop']     # spectrum + documentation (pipeline rule)
truth_of = c.groupby(['molecule', 'ident']).is_truth.max()

def shortlist(score_col, n=N_SHORT):
    d = c.sort_values(['molecule', score_col], ascending=[True, False], kind='stable')
    d = d.drop_duplicates(['molecule', 'ident'])            # best row per identity
    d = d.assign(truth=truth_of.reindex(pd.MultiIndex.from_frame(d[['molecule', 'ident']])).values,
                 score=d[score_col])
    d['pos'] = d.groupby('molecule').cumcount() + 1
    full_rank = d[d.truth].groupby('molecule').pos.min()    # rank of the answer in the whole window
    return d[d.pos <= n].reset_index(drop=True), full_rank

SL, FULL_RANK = {}, {}
for name, col in [('spectrum + documentation', 's_doc'), ('spectrum only', 's_spec')]:
    SL[name], FULL_RANK[name] = shortlist(col)
    fr = FULL_RANK[name]
    print(f'{name:26s} rows {len(SL[name]):6d} | answer in shortlist: {int((fr <= N_SHORT).sum())} / 250'
          f' | answer at rank 1: {int((fr == 1).sum())}')"""

CELLS['smiles'] = """# SMILES of the shortlisted rows, read from the PubChem tier (row i = buf[off[i]:off[i+1]])
off = np.load(PC_DIR / 'pc_off.npy', mmap_mode='r')
buf = np.load(PC_DIR / 'pc_smiles.npy', mmap_mode='r')
pmass = np.load(PC_DIR / 'pc_mass.npy', mmap_mode='r')
rows = np.unique(np.concatenate([d.tier_row.values for d in SL.values()]))
SMI, FORM, MASS = {}, {}, {}
for r in rows:
    r = int(r)
    s = bytes(buf[int(off[r]):int(off[r + 1])]).decode()
    SMI[r] = s
    m = Chem.MolFromSmiles(s)
    FORM[r] = CalcMolFormula(m) if m is not None else s
    MASS[r] = ExactMolWt(m) if m is not None else np.nan
print('decoded', len(SMI), 'SMILES', f'{time.time() - T0:.0f}s')

# Checks: the panel's tier rows must point at the same structures in this version of the tier
panel = pd.read_parquet(PANEL / 'panel.parquet')
target = dict(zip(panel.molecule.astype(str), panel.measured_neutral_mass))
d = pd.concat(SL.values()).drop_duplicates(['molecule', 'tier_row'])
ppm = np.array([(MASS[int(r)] - target[m]) / target[m] * 1e6 for m, r in zip(d.molecule, d.tier_row)])
tier_ppm = np.array([(float(pmass[int(r)]) - MASS[int(r)]) / MASS[int(r)] * 1e6 for r in d.tier_row])
print(f'candidates within 15 ppm of the molecule: {np.mean(np.abs(ppm) <= 15):.4f}'
      f' | tier mass = RDKit mass (1 ppm): {np.mean(np.abs(tier_ppm) <= 1):.4f}')
tr = d[d.truth]
ok = np.mean([scorer_key(SMI[int(r)]) == m for m, r in zip(tr.molecule, tr.tier_row)])
print(f'answer rows whose decoded SMILES gives the answer key: {ok:.4f} ({len(tr)} rows)')
assert ok > 0.9 and np.mean(np.abs(ppm) <= 15) > 0.95, 'tier rows do not match this tier version: stop here'"""

CELLS['spectra'] = """# The panel's spectra: library enveda-np-examples of train.parquet, keyed by the scorer key
import pyarrow.dataset as ds
cols = ['normalized_smiles', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode',
        'instrument_type', 'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']
sp = ds.dataset(TRAIN).to_table(columns=cols, filter=ds.field('ingest_lib') == 'enveda-np-examples').to_pandas()
sp['molecule_id'] = sp.normalized_smiles.map(scorer_key)
sp = sp[sp.molecule_id.isin(set(panel.molecule.astype(str)))].reset_index(drop=True)
print('spectra', len(sp), '| molecules', sp.molecule_id.nunique())
print(sp.adduct.value_counts().head(6).to_dict())"""

CELLS['ice_input'] = """sys.path.insert(0, ICE_PKG); sys.path.insert(0, GL_PKG)
import fuse as ice_fuse
import gl_fuse

def lists(d):
    out = {}
    for m, g in d.groupby('molecule', sort=False):
        r = [int(x) for x in g.tier_row]
        out[m] = dict(smis=[SMI[x] for x in r], forms=[FORM[x] for x in r], keys=list(g.ident),
                      scores=[float(x) for x in g.score], truth=[bool(x) for x in g.truth])
    return out

LISTS = {name: lists(d) for name, d in SL.items()}
# Only members of same-formula groups (>= 2 members) can be moved by the re-ranking: score only those
cands = {}
for name, L in LISTS.items():
    for m, l in L.items():
        cands[m] = list(dict.fromkeys(cands.get(m, []) + ice_fuse.ice_candidates(l['smis'], l['forms'], N_SHORT)))
order = [m for m in panel.molecule.astype(str) if cands.get(m)]
items = ice_fuse.build_ice_input(sp, {m: cands[m] for m in order})
items = [it for it in items if it['spectra']]
print('ICEBERG input: molecules', len(items), '| candidates', sum(len(it['cands']) for it in items),
      '| spectra', sum(len(it['spectra']) for it in items))"""

CELLS['run_ice'] = """import torch
assert torch.cuda.is_available(), 'GPU required: Settings > Accelerator > GPU T4'

def simulator_rdkit_wheel(pkg):
    \"\"\"RDKit 2025.3.6 wheel matching this interpreter (bundled .whl.ice or any attached dataset).\"\"\"
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    paths = sorted(glob.glob(os.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*'))) + \\
        sorted(glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl', recursive=True))
    for path in paths:
        _, ver, _, tags = parse_wheel_filename(os.path.basename(path).removesuffix('.ice'))
        if str(ver) == '2025.3.6' and compatible.intersection(tags):
            return path
    raise FileNotFoundError('no RDKit 2025.3.6 wheel for this Python')

def preseed_site(pkg, site):
    \"\"\"Install the simulators' wheels (with an RDKit 2025.3.6 build for this Python) into `site` and write the
    marker the runners check, so they skip their own install (same fix as the public 0.495 pipeline).\"\"\"
    import shutil
    srcs = sorted(glob.glob(os.path.join(pkg, 'wheels', '*.whl.ice')) + glob.glob(os.path.join(pkg, 'wheels', '*.whl')))
    keep = [w for w in srcs if not os.path.basename(w).lower().startswith('rdkit')] + [simulator_rdkit_wheel(pkg)]
    wdir = os.path.join(site, '.wheels'); os.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = os.path.join(wdir, os.path.basename(w).removesuffix('.ice')); shutil.copyfile(w, dst); whl.append(dst)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--no-compile',
                        '--disable-pip-version-check', '--upgrade', '--target', site] + whl,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0, r.stdout[-1500:]
    shutil.rmtree(wdir, ignore_errors=True)
    open(os.path.join(site, '.ice_site_ok'), 'w').write('\\n'.join(os.path.basename(w) for w in srcs))

SITE = '/kaggle/working/ice_site'
preseed_site(ICE_PKG, SITE)
ICE = ice_fuse.run_ice(ICE_PKG, items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                       site=SITE, extra_args=['--any-rdkit'])
json.dump(ICE, open(OUT / 'ice_scores.json', 'w'))
print('ICEBERG molecules with scores:', sum(any(v is not None for v in d.values()) for d in ICE.values()),
      f'{time.time() - T0:.0f}s')"""

CELLS['run_gl'] = """torch.cuda.empty_cache()
gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
gl_items = [it for it in gl_items if it['spectra']]      # GLACIER on [M+H]+ only, as in the pipeline
GL = gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                    site=SITE, wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])
json.dump(GL, open(OUT / 'gl_scores.json', 'w'))
print('GLACIER molecules with scores:', sum(any(v is not None for v in d.values()) for d in GL.values()),
      f'{time.time() - T0:.0f}s')"""

CELLS['evaluate'] = """def truth_rank(l, dicts, lams):
    \"\"\"Rank of the answer after re-ordering same-formula groups by z(score) + sum lam * z(simulator).\"\"\"
    n = len(l['smis'])
    if dicts:
        o = gl_fuse.rerank_multi(l['smis'], l['keys'], l['scores'], l['forms'], dicts, lams, top_n=n)
    else:
        o = list(range(n))
    pos = [i for i, j in enumerate(o) if l['truth'][j]]
    return pos[0] + 1 if pos else np.nan

VARIANTS = [('no simulator', [], []),
            ('ICEBERG, weight 0.5', ['ice'], [0.5]),
            ('ICEBERG, weight 1', ['ice'], [1.0]),
            ('GLACIER, weight 1', ['gl'], [1.0]),
            ('ICEBERG 1 + GLACIER 1', ['ice', 'gl'], [1.0, 1.0]),
            ('ICEBERG alone (weight 100)', ['ice'], [100.0]),
            ('GLACIER alone (weight 100)', ['gl'], [100.0])]
SIM = {'ice': ICE, 'gl': GL}
doc = c[c.is_truth].groupby('molecule')['pop'].max().reindex(panel.molecule.astype(str))
q = doc.quantile([1 / 3, 2 / 3]).values
tertile = pd.cut(doc, [-1, q[0], q[1], 1e9], labels=['least documented', 'middle', 'most documented'])
covered = pd.Series({m: any(v is not None for v in ICE.get(m, {}).values()) for m in panel.molecule.astype(str)})

per_mol, rows = [], []
for sl_name, L in LISTS.items():
    for v_name, which, lams in VARIANTS:
        r = pd.Series({m: truth_rank(L[m], [SIM[w].get(m, {}) for w in which], lams) if m in L else np.nan
                       for m in panel.molecule.astype(str)})
        rr = np.where(r.notna() & (r <= 25), 1 / r, 0.0)
        per_mol.append(pd.DataFrame(dict(shortlist=sl_name, variant=v_name, molecule=r.index, rank=r.values, rr=rr)))
        rec = dict(shortlist=sl_name, variant=v_name, mrr_all=rr.mean(), top1_all=int((r == 1).sum()),
                   mrr_covered=rr[covered.values].mean(), top1_covered=int((r[covered.values] == 1).sum()))
        for t in ['least documented', 'middle', 'most documented']:
            rec['mrr_' + t] = rr[(tertile == t).values].mean()
        rows.append(rec)
RES = pd.DataFrame(rows)
pd.concat(per_mol).to_csv(OUT / 'per_molecule_ranks.csv', index=False)
RES.to_csv(OUT / 'results.csv', index=False)
print('molecules covered by ICEBERG:', int(covered.sum()), '/ 250')
pd.set_option('display.width', 250)
RES.round(3)"""

CELLS['save'] = """# Shortlists with SMILES and formulas, to re-analyse the scores offline without a GPU
for name, d in SL.items():
    d.assign(smiles=d.tier_row.map(lambda r: SMI[int(r)]), formula=d.tier_row.map(lambda r: FORM[int(r)])) \\
        .drop(columns=['connectivity', 'scorer_key']).to_parquet(OUT / f"shortlist_{name.replace(' ', '_').replace('+', 'plus')}.parquet")
print('done', f'{time.time() - T0:.0f}s')"""

cells = [
md("""# 07 — Do the forward models separate the isomers? (panel, Kaggle GPU)

**Question.** On the 250 natural products of the panel benchmark, the right answer is almost always among the PubChem
candidates of the right mass, but it is lost among ~860 same-formula isomers. The spectrum model (FPNet) alone puts it
first for 66 molecules; documentation (how often a structure is cited in PubChem) for 164. This notebook measures what
the two **forward models** of the public pipeline add: ICEBERG and GLACIER predict the spectrum each candidate would
give, and the candidate whose predicted spectrum matches the measured one best moves up.

**Protocol.**
1. Two shortlists of the best 60 candidates per molecule: *spectrum + documentation* (`z(FPNet) + 0.25·pop`, the
   pipeline's rule) and *spectrum only* (`z(FPNet)`, a stand-in for poorly documented test molecules).
2. ICEBERG scores the members of same-formula groups on the molecule's `[M+H]+` / `[M+Na]+` spectra; GLACIER on
   `[M+H]+` only.
3. Inside each same-formula group the candidates are re-sorted by `z(shortlist score) + λ·z(simulator)`, as in the
   pipeline; MRR@25 and top-1 are compared with the order before re-sorting.

**Limits.** The forward models (MassSpecGym checkpoints) may have seen some of these public natural products; the panel
is better documented than the hidden test; 250 molecules: one molecule = 0.004 of MRR.

**Kaggle settings.** Accelerator **GPU T4**, internet **off**. Inputs: the competition data and the datasets
`dmitriigluzdov/casmi26-natural-product-panel-benchmark`, `dmitriigluzdov/casmi26-pubchem-popularity-prior`,
`dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, `metric/rdkit-2026-3-3-wheel`.
Expected run time: 2-4 hours (simulator budgets: 2 h each). Outputs in `/kaggle/working`: `results.csv`,
`per_molecule_ranks.csv`, the raw simulator scores and the shortlists."""),
md("## 1. Settings and paths"), code(CELLS['config']),
md("## 2. RDKit of the metric"), code(CELLS['rdkit']),
md("## 3. Two shortlists of 60 candidates per molecule"), code(CELLS['shortlists']),
md("## 4. Candidate SMILES from the PubChem tier, with consistency checks"), code(CELLS['smiles']),
md("## 5. The panel's spectra"), code(CELLS['spectra']),
md("## 6. Simulator input: members of same-formula groups"), code(CELLS['ice_input']),
md("## 7. ICEBERG (GPU)"), code(CELLS['run_ice']),
md("## 8. GLACIER (GPU, `[M+H]+` spectra only)"), code(CELLS['run_gl']),
md("""## 9. Results

`mrr_all`: MRR@25 over the 250 molecules. `mrr_covered`: only the molecules ICEBERG could score (positive-mode
`[M+H]+` / `[M+Na]+` spectra). The last three columns split the molecules by how documented the answer is."""),
code(CELLS['evaluate']),
md("## 10. Save the shortlists"), code(CELLS['save']),
]

if __name__ == '__main__':
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    out = sys.argv[1] if len(sys.argv) > 1 else 'notebooks/07_forward_models_on_panel_kaggle.ipynb'
    nbf.write(nb, out)
    print('wrote', out)
