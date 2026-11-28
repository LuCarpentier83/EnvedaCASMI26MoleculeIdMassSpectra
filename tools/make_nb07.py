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
INPUT, OUT = @@PATHS@@
OUT.mkdir(parents=True, exist_ok=True)

def find(pattern):
    hits = sorted(glob.glob(f'{INPUT}/**/{pattern}', recursive=True), key=len)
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
    whl = [w for w in glob.glob(f'{INPUT}/**/rdkit-2026.3.3-*.whl', recursive=True) if tag in w]
    # Kaggle (no internet): the wheel of the dataset metric/rdkit-2026-3-3-wheel; Colab: the PyPI release
    src = ['--no-index', whl[0]] if whl else ['rdkit==2026.3.3']
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps'] + src, check=True)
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
# 99 rows hold a PubChem structure RDKit cannot parse: no fingerprint, fpnet_score = -inf (never the answer).
# Drop them first: a single -inf makes the per-molecule mean -inf and erases FPNet for the whole molecule.
c = c[np.isfinite(c.fpnet_score)].copy()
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
assert torch.cuda.is_available(), 'GPU required (Kaggle: Accelerator GPU T4; Colab: Runtime > Change runtime type > T4 GPU)'

def simulator_rdkit_wheel(pkg):
    \"\"\"RDKit 2025.3.6 wheel matching this interpreter (bundled .whl.ice or any attached dataset).\"\"\"
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    paths = sorted(glob.glob(os.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*'))) + \\
        sorted(glob.glob(f'{INPUT}/**/rdkit-2025.3.6-*.whl', recursive=True))
    for path in paths:
        _, ver, _, tags = parse_wheel_filename(os.path.basename(path).removesuffix('.ice'))
        if str(ver) == '2025.3.6' and compatible.intersection(tags):
            return path
    # none bundled for this Python: fetch it from PyPI (needs internet, i.e. Colab)
    dl = OUT / 'rdkit_wheel'
    subprocess.run([sys.executable, '-m', 'pip', 'download', '-q', '--no-deps', '--only-binary=:all:',
                    'rdkit==2025.3.6', '-d', str(dl)], check=True)
    return glob.glob(str(dl / 'rdkit-2025.3.6-*.whl'))[0]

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

SITE = str(OUT / 'ice_site')
preseed_site(ICE_PKG, SITE)
ICE = ice_fuse.run_ice(ICE_PKG, items, workdir=str(OUT / 'ice_work'), device='cuda', budget_s=ICE_BUDGET,
                       site=SITE, extra_args=['--any-rdkit'])
json.dump(ICE, open(OUT / 'ice_scores.json', 'w'))
print('ICEBERG molecules with scores:', sum(any(v is not None for v in d.values()) for d in ICE.values()),
      f'{time.time() - T0:.0f}s')"""

CELLS['run_gl'] = """torch.cuda.empty_cache()
gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
gl_items = [it for it in gl_items if it['spectra']]      # GLACIER on [M+H]+ only, as in the pipeline
GL = gl_fuse.run_gl(GL_PKG, gl_items, workdir=str(OUT / 'gl_work'), device='cuda', budget_s=GL_BUDGET,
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

CELLS['colab_setup'] = """# Colab only: GPU check, Kaggle access, and download of the files this notebook reads (~9.5 GB, mostly the
# PubChem SMILES and the competition's train.parquet). Files land in /content/input/<dataset>/..., the same layout
# as /kaggle/input, so the rest of the notebook is unchanged. Re-running this cell skips the files already there.
import os, sys, json, time, zipfile, hashlib, shutil, subprocess
from pathlib import Path
import torch
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4 GPU, then run again'
print(torch.cuda.get_device_name(0), '| Python', sys.version.split()[0])

# Kaggle API token: Colab secret KAGGLE_API_TOKEN (key icon in the left bar), or typed when asked
try:
    from google.colab import userdata
    os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')
except Exception:
    from getpass import getpass
    os.environ['KAGGLE_API_TOKEN'] = getpass('Kaggle API token: ')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle'], check=True)
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()

INPUT_DIR = Path('/content/input')
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
PANEL_DS = 'dmitriigluzdov/casmi26-natural-product-panel-benchmark'
PC_DS = 'dmitriigluzdov/casmi26-pubchem-popularity-prior'
ASSETS_DS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'

def fetch(ref, name, competition=False):
    \"\"\"Download one file of a dataset (or of the competition) to /content/input/<ref name>/<name>.\"\"\"
    root = INPUT_DIR / ref.split('/')[-1]
    dst = root / name
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(10):                               # Kaggle answers 429 (too many requests) to bursts
        try:
            if competition:
                api.competition_download_file(ref, name, path=str(root), quiet=True)
            else:                                           # keeps the file's sub-folders under `root`
                api.dataset_download_file(ref, name, path=str(root), quiet=True)
            break
        except Exception as e:
            if '429' not in str(e) or attempt == 9:
                raise
            wait = min(120, 10 * 2 ** attempt)
            print(f'429 from Kaggle on {name}: waiting {wait}s')
            time.sleep(wait)
    time.sleep(1.0)                                         # stay under the rate limit
    if not dst.exists():                                    # large files may come zipped
        for z in [dst.parent / (dst.name + '.zip'), root / (dst.name + '.zip')]:
            if z.exists():
                with zipfile.ZipFile(z) as f:
                    f.extractall(dst.parent)
                z.unlink()
                break
    if not dst.exists():
        hit = [q for q in root.rglob(dst.name) if q.is_file()]
        if hit:
            shutil.move(str(hit[0]), dst)
    assert dst.exists(), f'download failed: {ref} / {name}'
    return dst

def list_files(ref):
    names, tok = [], None
    while True:
        r = api.dataset_list_files(ref, page_token=tok, page_size=1000)
        names += [f.name for f in r.files]
        tok = getattr(r, 'next_page_token', None) or getattr(r, 'nextPageToken', None)
        if not tok:
            return names

t = time.time()
fetch(COMP, 'train.parquet', competition=True)
for n in ['panel.parquet', 'pubchem_candidates.parquet']:
    fetch(PANEL_DS, n)
for n in ['pc_off.npy', 'pc_mass.npy', 'pc_smiles.npy']:
    fetch(PC_DS, 'casmi26-pubchem-tier/' + n)
# the two simulator packages (code, checkpoints, wheels), checked against their manifests
asset_names = list_files(ASSETS_DS)
for pkg in ['casmi26-iceberg', 'casmi26-glacier']:
    names = [n for n in asset_names if n.startswith(pkg + '/')]
    for n in names:
        fetch(ASSETS_DS, n)
    root = INPUT_DIR / ASSETS_DS.split('/')[-1] / pkg
    man = json.load(open(root / 'MANIFEST.json'))['files']
    bad = [k for k, v in man.items() if (root / k).exists()
           and hashlib.sha256((root / k).read_bytes()).hexdigest() != v['sha256']]
    print(pkg, len(names), 'files | checksum mismatches:', bad)
    assert not bad
print(f'downloads done in {time.time() - t:.0f}s')
for q in sorted(INPUT_DIR.rglob('*')):
    if q.is_file() and q.stat().st_size > 1e7:
        print(f'{q.stat().st_size / 1e9:6.2f} GB  {q}')"""

CELLS['colab_download'] = """# Colab only: zip the outputs and download them to the computer
import shutil
from google.colab import files
keep = [q for q in OUT.iterdir() if q.is_file()]
zip_dir = Path('/content/nb07_outputs')
zip_dir.mkdir(exist_ok=True)
for q in keep:
    shutil.copy(q, zip_dir / q.name)
shutil.make_archive('/content/nb07_outputs', 'zip', zip_dir)
print([q.name for q in keep])
files.download('/content/nb07_outputs.zip')"""

PATHS = {'kaggle': "Path('/kaggle/input'), Path('/kaggle/working')",
         'colab': "Path('/content/input'), Path('/content/out')"}

INTRO_COLAB = md("""# 07 — Do the forward models separate the isomers? (panel, Google Colab GPU)

Same notebook as `07_forward_models_on_panel_kaggle.ipynb` (same question, protocol and code), adapted to Google
Colab: a first cell downloads the needed files from Kaggle, and the last one downloads the results.

**Before running.**
1. *Runtime > Change runtime type > T4 GPU*.
2. Kaggle access: in the left bar, key icon (*Secrets*) > add `KAGGLE_API_TOKEN` with your Kaggle API token as value,
   and allow notebook access. Without it the first cell asks for the token. The Kaggle account must have accepted the
   competition rules.
3. *Runtime > Run all*, and keep the tab open: free Colab sessions stop when the page is closed or idle too long.

Expected time: ~15 min of downloads (~9.5 GB), then about 1 hour of GPU (2 h per simulator at most). Outputs:
`results.csv`, `per_molecule_ranks.csv`, the raw simulator scores and the shortlists, in `nb07_outputs.zip`.""")

INTRO_KAGGLE = md("""# 07 — Do the forward models separate the isomers? (panel, Kaggle GPU)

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
`per_molecule_ranks.csv`, the raw simulator scores and the shortlists.""")


def build(platform):
    cells = [INTRO_KAGGLE] if platform == 'kaggle' else \
        [INTRO_COLAB, md("## 0. Colab: GPU, Kaggle access and downloads"), code(CELLS['colab_setup'])]
    cells += [
md("## 1. Settings and paths"), code(CELLS['config'].replace('@@PATHS@@', PATHS[platform])),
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
    if platform == 'colab':
        cells += [md("## 11. Download the results"), code(CELLS['colab_download'])]
    return cells


if __name__ == '__main__':
    for platform, out in [('kaggle', 'notebooks/07_forward_models_on_panel_kaggle.ipynb'),
                          ('colab', 'notebooks/07_forward_models_on_panel_colab.ipynb')]:
        nb = nbf.v4.new_notebook()
        nb.cells = build(platform)
        nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
        if platform == 'colab':
            nb.metadata['accelerator'] = 'GPU'
            nb.metadata['colab'] = {'gpuType': 'T4', 'provenance': []}
        nbf.write(nb, out)
        print('wrote', out)
