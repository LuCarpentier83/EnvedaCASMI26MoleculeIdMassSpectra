"""DiffMS feasibility on our hard 'class-3-like' bench (53 panel natural products, nearest known structure < 0.75).

Question: given the spectrum and the true formula, how often does DiffMS (NPLIB1/CANOPUS checkpoint) generate the
exact structure (metric key = InChIKey first block) among K samples, and at which frequency rank?
Setup: DiffMS code (MIT) + released checkpoints (Zenodo 23542112) + the CANOPUS export it was trained on
(Zenodo 8316682), so that the dataset statistics the diffusion uses are exactly the training ones. The bench
molecules replace the CANOPUS test split; one [M+H]+ spectrum per molecule (the one with most peaks).
"""
import os, sys, json, gzip, base64, time, glob, pickle, subprocess, collections

W = '/tmp/work'          # code, checkpoints and data live here: not saved as kernel output (thousands of files)
OUT = '/kaggle/working'  # only the results table is saved
os.makedirs(W, exist_ok=True)
os.chdir(W)
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'  # the 2025 checkpoints store their config objects (torch >= 2.6 refuses by default)
os.environ['WANDB_MODE'] = 'disabled'
T0 = time.time()
K = int(os.environ.get('K_SAMPLES', '32'))
B64 = '__BENCH__'


def sh(cmd, limit=6000, check=False):
    print(f'\n[{time.time() - T0:6.0f}s] $ {cmd}', flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = r.stdout + r.stderr
    print(out[-limit:], flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f'command failed: {cmd}')
    return out


BENCH = json.loads(gzip.decompress(base64.b64decode(B64)).decode())
print('bench molecules', len(BENCH), flush=True)
sh('nvidia-smi -L; python -c "import torch, sys; print(sys.version); print(torch.__version__, torch.cuda.is_available())"')
sh('git clone -q --depth 1 https://github.com/coleygroup/DiffMS.git', check=True)
sh('pip install -q torch_geometric "hydra-core==1.3.2" "omegaconf==2.3.0" overrides tqdm-joblib myopic-mces pytorch_lightning torchmetrics h5py 2>&1 | tail -n 5')
# DiffMS imports both from the repo root (src.x) and from src/ (models.x): both go on the path
PYPATH = f'PYTHONPATH={W}/DiffMS:{W}/DiffMS/src'
sh(f'cd {W}/DiffMS && {PYPATH} python -c "import src.spec2mol_main; print(123)"', limit=8000, check=True)  # import check before the 15-min data download
sh('wget -q -O ck.tar.gz "https://zenodo.org/records/23542112/files/diffms_checkpoints.tar.gz?download=1" && tar -xzf ck.tar.gz -C DiffMS && rm ck.tar.gz && ls -la DiffMS/checkpoints', check=True)
sh('wget -q -O canopus.tar "https://zenodo.org/record/8316682/files/canopus_train_export_v2.tar" && mkdir -p DiffMS/data && '
   'tar -xf canopus.tar -C DiffMS/data canopus_train_export/labels.tsv canopus_train_export/splits canopus_train_export/spec_files canopus_train_export/subformulae && '
   'rm canopus.tar && mv DiffMS/data/canopus_train_export DiffMS/data/canopus && du -sh DiffMS/data/canopus', check=True)

# ---- insert the bench as the test split of the CANOPUS dataset ----
sys.path.insert(0, f'{W}/DiffMS'); sys.path.insert(0, f'{W}/DiffMS/src')
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from mist.utils import parse_utils, spectra_utils

D = f'{W}/DiffMS/data/canopus'
labels = pd.read_csv(f'{D}/labels.tsv', sep='\t')
can_k14 = set(labels.inchikey.astype(str).str[:14])
split_file = f'{D}/splits/canopus_hplus_100_0.tsv'
split = pd.read_csv(split_file, sep='\t')
print('canopus split counts', split.split.value_counts().to_dict(), flush=True)
split.loc[split.split == 'test', 'split'] = 'exclude'
ALLOWED = {'C', 'O', 'P', 'N', 'S', 'Cl', 'F', 'H'}
rows, new_split, info = [], [], []
for mol in BENCH:
    m = Chem.MolFromSmiles(mol['smiles'])
    if m is None or any(a.GetSymbol() not in ALLOWED for a in m.GetAtoms()):
        continue
    sp = max(mol['spectra'], key=lambda s: len(s['mz']))
    name = 'bench_' + mol['key']
    peaks = '\n'.join(f'{a} {b}' for a, b in zip(sp['mz'], sp['it']))
    open(f'{D}/spec_files/{name}.ms', 'w').write(f">compound {name}\n>formula {mol['formula']}\n>parentmass {sp['prec']}\n>ionization [M+H]+\n\n>ms2peaks\n{peaks}\n")
    meta, tuples = parse_utils.parse_spectra(f'{D}/spec_files/{name}.ms')
    spec = spectra_utils.process_spec_file(meta, tuples)
    out = spectra_utils.get_output_dict(name, spec, mol['formula'], 'ppm', 15, '[M+H]+')
    json.dump(out, open(f'{D}/subformulae/subformulae_default/{name}.json', 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    ik = Chem.MolToInchiKey(m)
    rows.append(dict(dataset='bench', spec=name, name='', ionization='[M+H]+', formula=mol['formula'], smiles=mol['smiles'], inchikey=ik, instrument='timsTOF'))
    new_split.append(dict(name=name, split='test'))
    n_assigned = 0 if out['output_tbl'] is None else len(out['output_tbl']['formula'])
    info.append(dict(name=name, key=mol['key'], in_canopus=mol['key'] in can_k14, n_peaks=len(sp['mz']), n_assigned=n_assigned, heavy=m.GetNumHeavyAtoms()))
info = pd.DataFrame(info)
print('bench usable', len(info), '| in CANOPUS (DiffMS training data):', int(info.in_canopus.sum()), '| assigned peaks median', info.n_assigned.median(), flush=True)
pd.concat([labels, pd.DataFrame(rows)]).to_csv(f'{D}/labels.tsv', sep='\t', index=False)
pd.concat([split, pd.DataFrame(new_split)]).to_csv(split_file, sep='\t', index=False)

# ---- run DiffMS test-only with the NPLIB1/CANOPUS end-to-end checkpoint ----
import torch, shutil
ck0 = f'{W}/DiffMS/checkpoints/diffms_canopus.ckpt'
c = torch.load(ck0, map_location='cpu', weights_only=False)
hp = c.get('hyper_parameters')
print('checkpoint keys', list(c.keys())[:20], '| hyper_parameters', list(hp.keys())[:20] if isinstance(hp, dict) else type(hp), flush=True)
# a weights-only test entry: model built from the default configs, weights loaded (general.load_weights), test only
mp = f'{W}/DiffMS/src/spec2mol_main.py'
t = open(mp).read()
old = "    if not cfg.general.test_only:\n        trainer.fit("
assert t.count(old) == 1, 'spec2mol_main layout changed'
open(mp, 'w').write(t.replace(old, "    if cfg.general.get('bench_test_only', False):\n        trainer.test(model, datamodule=datamodule)\n"
                                   "    elif not cfg.general.test_only:\n        trainer.fit("))
routes = []
if isinstance(hp, dict) and 'cfg' in hp:   # full config inside: complete the Lightning fields and keep the test_only path
    c.setdefault('pytorch-lightning_version', '2.0.4'); c.setdefault('epoch', 0); c.setdefault('global_step', 0)
    ck1 = f'{W}/diffms_canopus_pl.ckpt'; torch.save(c, ck1)
    routes.append(('saved config', f'general.test_only={ck1}'))
routes.append(('default config + weights', f'general.load_weights={ck0} +general.bench_test_only=true'))
del c
t_run = time.time()
for route, args in routes:
    shutil.rmtree(f'{W}/DiffMS/outputs', ignore_errors=True)
    print(f'\n== DiffMS route: {route}', flush=True)
    sh(f'cd {W}/DiffMS && WANDB_MODE=disabled {PYPATH} python src/spec2mol_main.py {args} general.wandb=disabled general.name=bench '
       f'general.test_samples_to_generate={K} general.val_samples_to_generate=1 train.eval_batch_size=64 train.num_workers=2 2>&1 | grep -v "it/s]"', limit=12000)
    if glob.glob(f'{W}/DiffMS/outputs/**/preds/*_pred_*.pkl', recursive=True):
        print('route used:', route, flush=True)
        break
print(f'DiffMS run took {time.time() - t_run:.0f}s', flush=True)

# ---- evaluate: exact metric-key match among the K samples, ranked by sample frequency ----
pred_files = sorted(glob.glob(f'{W}/DiffMS/outputs/**/preds/*_pred_*.pkl', recursive=True))
true_files = sorted(glob.glob(f'{W}/DiffMS/outputs/**/preds/*_true_*.pkl', recursive=True))
print('pred files', len(pred_files), flush=True)
if not pred_files:
    raise SystemExit('DiffMS produced no prediction file: see its output above')
from rdkit.Chem.MolStandardize import rdMolStandardize
TE = rdMolStandardize.TautomerEnumerator()


def key(m):
    try:
        if m is None:
            return None
        m = Chem.Mol(m)
        Chem.SanitizeMol(m)
        m = TE.Canonicalize(m)
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


results = []
for pf, tf in zip(pred_files, true_files):
    preds, trues = pickle.load(open(pf, 'rb')), pickle.load(open(tf, 'rb'))
    for samples, true in zip(preds, trues):
        tk = key(true)
        keys = [key(s) for s in samples]
        valid = [k for k in keys if k]
        counts = collections.Counter(valid)
        ranked = [k for k, _ in counts.most_common()]
        rank = ranked.index(tk) + 1 if tk in ranked else None
        results.append(dict(true_key=tk, n_valid=len(valid), n_unique=len(ranked), rank=rank, hits=counts.get(tk, 0)))
R = pd.DataFrame(results)
R = R.merge(info, left_on='true_key', right_on='key', how='left')
rr = R['rank'].map(lambda r: 0 if r is None or pd.isna(r) or r > 25 else 1 / r)
print('\n==== RESULT (K = %d samples per molecule) ====' % K)
print('molecules evaluated', len(R), '| valid samples mean', round(R.n_valid.mean(), 1), '| unique structures mean', round(R.n_unique.mean(), 1))
for name, mask in [('all', R.index == R.index), ('not in DiffMS training (CANOPUS)', ~R.in_canopus.fillna(False)), ('in CANOPUS', R.in_canopus.fillna(False))]:
    sub = R[mask]
    if len(sub):
        print(f'{name:36s} n={len(sub):3d} | exact structure generated {sub["rank"].notna().mean():.0%} | top-1 {(sub["rank"] == 1).mean():.0%} | '
              f'top-10 {(sub["rank"] <= 10).mean():.0%} | MRR@25 {rr[mask].mean():.3f}')
R.to_csv(f'{OUT}/diffms_bench_results.csv', index=False)
print(f'TOTAL {time.time() - T0:.0f}s', flush=True)
