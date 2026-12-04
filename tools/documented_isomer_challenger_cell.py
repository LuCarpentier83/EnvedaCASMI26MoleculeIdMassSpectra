# ===== ours: documented isomer challenger, after the formula-consensus overlay =====
# The overlay cell above defines four modes; the public notebooks use only 'formula_consensus'. Its
# 'corroborated_challenger' mode lets a candidate from ranks 2-3 with the leader's own formula (an isomer) take rank 1,
# only when it is independently documented (PubMed citations >= 0.55 and natural-product origin >= 0.45 on the overlay's
# scales) and leads the leader's score by at least 0.15. Here only that rank-1 decision is taken from the mode: the new
# leader moves to rank 1 and every other candidate keeps its current order. Fails closed.
import shutil as _ch_shutil, traceback as _ch_tb
import pandas as _ch_pd
from pathlib import Path as _ch_Path
try:
    _ch_sub = _ch_Path('/kaggle/working/submission.csv')
    _ch_tmp = _ch_Path('/kaggle/working/challenger_probe.csv')
    _ch_shutil.copyfile(_ch_sub, _ch_tmp)
    apply_overlay('corroborated_challenger', _ch_tmp, _ch_Path(COMP), _ch_Path('/kaggle/input'))
    _a = _ch_pd.read_csv(_ch_sub, dtype=str, keep_default_na=False)
    _b = _ch_pd.read_csv(_ch_tmp, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.to_dict()
    _new, _moved = [], 0
    for _mid, _s in zip(_a.molecule_id, _a.smiles):
        _l = _s.split(';'); _lead = (_b.get(_mid) or _s).split(';')[0]
        if _lead != _l[0] and _lead in _l[:3]:
            _l = [_lead] + [x for x in _l if x != _lead]; _moved += 1
        _new.append(';'.join(_l))
    _out = _a.assign(smiles=_new)
    assert all(sorted(x.split(';')) == sorted(y.split(';')) for x, y in zip(_out.smiles, _a.smiles))
    _out.to_csv(str(_ch_sub) + '.ch_tmp', index=False); _ch_Path(str(_ch_sub) + '.ch_tmp').replace(_ch_sub)
    print('[challenger] written', {'leaders_moved': _moved, 'rows': len(_out)}, flush=True)
except Exception:
    _ch_tb.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[challenger] failed in the scoring rerun: submission.csv kept', flush=True)
