# Copied unchanged from the public notebook hewulayu/casmi26-mass-top8-ours (cell 42, MASS-TOP8 v1.0.0),
# except the last call: here it runs on /kaggle/working with the COMP of this notebook and always on the final list.
# ===== Ours: MASS-TOP8 - the timsTOF mass band, re-imposed where MRR actually reads =====
# Every public layer above re-orders the 25 candidates by rank and structure priors once the mass
# penalty (MASS_W = 0.15 on ranks 2-25) has been applied. APRIOR adds up to +-2.5 of log-likelihood,
# UNIQ swaps rank 1 and 2, NPX/E180X move whole tiers -- the 0.15 mass term cannot compete, so a
# candidate whose exact mass is 7+ ppm away from the molecule's neutral mass (timsTOF band
# -1.5 +- 3..8 ppm, i.e. a different formula) can sit above the mass-consistent candidate.
#
# This cell runs last and only re-orders positions 2..8: a stable partition puts the in-band
# candidates first. Rank 1 is never touched (their own ablations: letting a prior move rank 1 cost
# 0.036; five rank-1 arms lost). Nothing is added or dropped, the tail (9..25) is untouched, and
# the rule is idempotent. Offline, with rank 1 pinned exactly as shipped below:
#   cross-library holdout 400 molecules, MRR@25 0.8016 -> +0.0015 (band 7; band 6-10 flat)
#   same-library holdout 750 molecules, 0.9363 -> +0.0018
#   re-ordering the full list instead loses (-0.0013 .. -0.0041): the tail must stay untouched.
#   The rank-1 arm (_MT8_LEAD) is worth more offline (+0.0030 / +0.0067) but stays off: on this board
#   letting any prior move rank 1 is where submissions lose points.
# Fails closed: any error keeps submission.csv byte for byte.
_MT8_ON = True
_MT8_BAND = 7.0        # |ppm - CENTER| beyond this is out of band
_MT8_TOP = 8           # positions 2..TOP are permutable
_MT8_CENTER = -1.5     # MASS_CENTER of the v8 band
_MT8_LEAD = False      # arm B: let a mass-consistent rank 2..4 take rank 1
_MT8_CAP_S = 600.0
_MT8_VERSION = "1.0.0"


def _mt8_add():
    return {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
            '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}


def _mt8_ppm(comp, sub_lists):
    """{molecule_id: {smiles: ppm}} from the molecule's median neutral mass (as the v8 cell does)."""
    import numpy as np
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    eq = pd.read_parquet(comp / 'test.parquet', columns=['molecule_id', 'precursor_mz', 'adduct'])
    eq['nm'] = pd.to_numeric(eq.precursor_mz, errors='coerce') - eq.adduct.map(_mt8_add())
    eq = eq[np.isfinite(eq.nm) & (eq.nm > 50)]
    neutral = {str(k): float(v) for k, v in eq.groupby('molecule_id').nm.median().items()}
    cache, ppm = {}, {}
    for mid, cands in sub_lists.items():
        nm = neutral.get(mid)
        if not nm:
            continue
        row = {}
        for s in cands:
            if s not in cache:
                m = Chem.MolFromSmiles(s)
                cache[s] = float(Descriptors.ExactMolWt(m)) if m is not None else None
            if cache[s] is not None:
                row[s] = (cache[s] - nm) / nm * 1e6
        if row:
            ppm[mid] = row
    return ppm, len(neutral)


def _mt8_rank(cands, row, band=_MT8_BAND, top=_MT8_TOP, center=_MT8_CENTER, lead=_MT8_LEAD):
    """Stable partition of positions 2..top; rank 1 is only touched when lead=True."""
    def dist(s):
        v = row.get(s)
        return None if v is None else abs(float(v) - center)
    out = list(cands)
    lead_swap = 0
    if lead:
        d0 = dist(out[0])
        if d0 is not None and d0 > band:
            for j in range(1, min(4, len(out))):
                dj = dist(out[j])
                if dj is not None and dj <= 3.0:
                    out[0], out[j] = out[j], out[0]
                    lead_swap = 1
                    break
    k = min(len(out), max(top, 1))
    idx = list(range(1, k))
    if idx:
        keep = [i for i in idx if dist(out[i]) is not None and dist(out[i]) <= band]
        drop = [i for i in idx if not (dist(out[i]) is not None and dist(out[i]) <= band)]
        if drop and keep:
            out = [out[i] for i in list(range(1)) + keep + drop + list(range(k, len(out)))]
    return out, lead_swap, sum(1 for s in out[1:k] if dist(s) is not None and dist(s) > band)


def _mt8_self_test():
    """Deterministic checks on synthetic lists; raises on failure."""
    row = {'S1': -1.0, 'S2': -2.0, 'S3': -30.0, 'S4': 0.0, 'S5': 40.0}
    cands = ['S1', 'S3', 'S2', 'S4', 'S5'] + [f'X{i}' for i in range(20)]
    out, lead, drop = _mt8_rank(cands, row)
    assert out[0] == 'S1' and out.index('S3') > out.index('S4'), out[:5]
    assert out[1:3] == ['S2', 'S4'], out[:5]
    assert sorted(out) == sorted(cands) and len(out) == len(cands) and len(set(out)) == len(out)
    again, _, _ = _mt8_rank(out, row)
    assert again == out, 'not idempotent'
    # no ppm values -> list untouched
    assert _mt8_rank(cands, {})[0] == cands
    # rank 1 pinned in the default arm
    out2, _, _ = _mt8_rank(['S3', 'S1', 'S2'], row, lead=False)
    assert out2[0] == 'S3', out2
    out3, lead3, _ = _mt8_rank(['S3', 'S1', 'S2'], row, lead=True)
    assert out3[0] == 'S1' and lead3 == 1, out3
    return True


def mt8_run(root=None, comp=None, pipeline_done=None, enabled=None, band=_MT8_BAND, top=_MT8_TOP,
            lead=_MT8_LEAD, cap_s=_MT8_CAP_S):
    """Read submission.csv, re-order positions 2..top by the mass band, write it back atomically."""
    import csv, io, json, os, time, uuid
    from pathlib import Path
    root = Path(root or globals()['ROOT'])
    comp = Path(comp or globals()['COMP'])
    pipeline_done = globals().get('PIPELINE_DONE', False) if pipeline_done is None else pipeline_done
    enabled = _MT8_ON if enabled is None else enabled
    started, target = time.monotonic(), root / 'submission.csv'
    audit = dict(version=_MT8_VERSION, status='started', band=band, top=top, lead=lead)
    try:
        audit['self_test'] = bool(_mt8_self_test())
        if not enabled:
            audit['status'] = 'disabled'
        elif not pipeline_done:
            audit['status'] = 'fast commit: self-test only, original bytes kept'
        elif not target.is_file():
            audit['status'] = 'no submission.csv in this run'
        else:
            before = target.read_bytes()
            rows = [r for r in csv.reader(io.StringIO(before.decode('utf-8'), newline='')) if r]
            if not rows or rows[0] != ['molecule_id', 'smiles']:
                raise ValueError('invalid submission header')
            lists = {r[0]: [c for c in r[1].split(';') if c] for r in rows[1:] if len(r) > 1}
            order = [r[0] for r in rows[1:]]
            deadline = started + float(cap_s)
            ppm, n_neutral = _mt8_ppm(comp, lists)
            audit.update(molecules=len(lists), with_neutral_mass=n_neutral, candidates=sum(len(v) for v in lists.values()))
            out, stats = {}, dict(lists_changed=0, lead_swaps=0, demoted=0, no_ppm=0)
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError('MASS-TOP8 budget exhausted')
                row = ppm.get(mid)
                if not row:
                    stats['no_ppm'] += 1
                    out[mid] = cands
                    continue
                new, lswap, drop = _mt8_rank(cands, row, band=band, top=top, lead=lead)
                if new != cands:
                    stats['lists_changed'] += 1
                stats['lead_swaps'] += lswap
                stats['demoted'] += drop
                assert len(new) == len(cands) and set(new) == set(cands) and len(set(new)) == len(new)
                out[mid] = new
            audit.update(stats)
            if stats['lists_changed']:
                out_mid = [m for m in order if out[m] != lists[m]]
                payload = io.StringIO()
                w = csv.writer(payload, lineterminator='\n')
                w.writerow(['molecule_id', 'smiles'])
                for mid in order:
                    w.writerow([mid, ';'.join(out[mid])])
                body = payload.getvalue().encode('utf-8')
                assert len(body.splitlines()) == len(rows) and len(out_mid) == stats['lists_changed']
                if target.read_bytes() != before:
                    raise RuntimeError('submission.csv changed under us')
                tmp = root / f'submission.mt8.{uuid.uuid4().hex}.tmp'
                with open(tmp, 'wb') as fh:
                    fh.write(body)
                    fh.flush()
                    os.fsync(fh.fileno())
                shutil_pre = root / 'submission_pre_mass_top8.csv'
                if not shutil_pre.exists():
                    shutil_pre.write_bytes(before)
                os.replace(tmp, target)
                audit['status'] = 'applied'
            else:
                audit['status'] = 'no list changed'
    except Exception as exc:  # noqa: BLE001 - fail closed, keep the previous answers
        import traceback
        traceback.print_exc()
        audit['status'] = 'failed closed: original bytes kept'
        audit['error'] = repr(exc)[:400]
    audit['seconds'] = round(time.monotonic() - started, 1)
    try:
        (root / 'mass_top8_audit.json').write_text(json.dumps(audit, indent=1))
    except Exception:
        pass
    print('MASS-TOP8', json.dumps(audit))
    return audit


mt8_run(root='/kaggle/working', comp=globals().get('COMP'), pipeline_done=True)
