# ===== Forward MS/MS Isomer Fusion: ICEBERG 2.1 + GLACIER on Pure 0.511 Bedrock =====
import os, sys as _sys, time
from pathlib import Path
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as _rdmd
RDLogger.DisableLog("rdApp.*")

_t0_fwd = time.time()
try:
    _sub_path = (Path(ROOT) / 'submission.csv') if 'ROOT' in globals() else Path('/kaggle/working/submission.csv')
    import pandas as pd
    _sub_df = pd.read_csv(_sub_path, dtype=str, keep_default_na=False)
    _col = 'smiles' if 'smiles' in _sub_df.columns else 'predicted_smiles'
    _test_hits = sorted([p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))
    _test_df = pd.read_parquet(_test_hits[0])
    _gl_hits = sorted([p for p in Path('/kaggle/input').rglob('gl_runner.py') if 'glacier' in str(p).lower()], key=lambda p: len(str(p)))
    _ice_hits = sorted([p for p in Path('/kaggle/input').rglob('fuse.py') if 'iceberg' in str(p).lower()], key=lambda p: len(str(p)))
    if _gl_hits and _ice_hits and len(_sub_df) > 0:
        _gl_pkg = str(_gl_hits[0].parent)
        _ice_pkg = str(_ice_hits[0].parent)
        _sys.path.insert(0, _gl_pkg)
        _sys.path.insert(0, _ice_pkg)
        import gl_fuse as _gl_fuse
        import fuse as _ice_fuse

        _cands_by_mid, _formulas_by_mid, _all_cands_by_mid, _seps_by_mid = {}, {}, {}, {}
        for _row in _sub_df.itertuples(index=False):
            _mid = str(_row.molecule_id)
            _raw = str(getattr(_row, _col))
            _sep = ';' if ';' in _raw else ' '
            _seps_by_mid[_mid] = _sep
            _cands = [s for s in _raw.split(_sep) if s]
            _all_cands_by_mid[_mid] = _cands
            _top25 = _cands[:25]
            if len(_top25) < 2:
                continue
            _fms = [_rdmd.CalcMolFormula(Chem.MolFromSmiles(str(_smi))) if Chem.MolFromSmiles(str(_smi)) is not None else '' for _smi in _top25]
            _formulas_by_mid[_mid] = _fms
            _ice_cands = _ice_fuse.ice_candidates(_top25, _fms, top_n=25)
            if _ice_cands:
                _cands_by_mid[_mid] = _ice_cands

        if _cands_by_mid:
            _items = _ice_fuse.build_ice_input(_test_df, _cands_by_mid, covered_only=True)
            _dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir='/kaggle/working/ice_work', device=_dev, budget_s=1500.0, site='/kaggle/working/ice_site')
            _gl_out = _gl_fuse.run_gl(_gl_pkg, _items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=1500.0, site='/kaggle/working/ice_site', wheels=os.path.join(_ice_pkg, 'wheels'))
            print(f"ICE+GL finished in {time.time() - _t0_fwd:.1f}s (ice={len(_ice_out)}, gl={len(_gl_out)})", flush=True)

            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0
            for _row in _sub_df.itertuples(index=False):
                _mid = str(_row.molecule_id)
                _cands = _all_cands_by_mid.get(_mid, [])
                _sep = _seps_by_mid.get(_mid, ';')
                if len(_cands) < 2:
                    _new_preds.append(_sep.join(_cands))
                    continue
                _top25 = _cands[:25]
                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))
                _base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms, [_ice_out.get(_mid, {}), _gl_out.get(_mid, {})], [0.5, 0.5], top_n=25, min_covered=2)
                _reordered = [_top25[i] for i in _order]
                if _reordered != _top25:
                    _n_reranked += 1
                    if _reordered[0] != _top25[0]:
                        _n_r1_moved += 1
                _new_preds.append(_sep.join(_reordered + _cands[25:]))

            _sub_df[_col] = _new_preds
            _sub_df.to_csv(_sub_path, index=False)
            print(f"ICE+GL rerank_multi complete: reranked={_n_reranked}/{len(_sub_df)}, R1_isomer_swaps={_n_r1_moved}", flush=True)
        else:
            print("ICE+GL: no multi-isomer groups (fast commit placeholder), skipping.", flush=True)
except Exception as _e:
    print(f"ICE+GL fallback (non-fatal): {_e}", flush=True)
