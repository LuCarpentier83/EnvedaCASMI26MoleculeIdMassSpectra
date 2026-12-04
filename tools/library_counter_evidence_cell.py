# ===== ours: library counter-evidence - a candidate contradicted by its own reference spectra moves down =====
# Most wrong answers are same-formula isomers, often better documented than the answer, and a documented compound often
# has reference spectra in train.parquet. If the molecule were that compound, its spectra would look like those references.
# Measured on the 250 enveda-np-examples (timsTOF, the test's campaign) against the other train libraries, same adduct,
# fragments only: the right structure's best cosine is below 0.3 for 3.6 % of molecules when it has 3 references (0.8 %
# with all of them), a same-formula isomer's for 66 % (median 0.83 against 0.19).
# For every top-25 candidate with at least CE_MIN_REFS reference spectra of an adduct the molecule was measured with, this
# cell takes the best cosine between the molecule's spectra and those references (peaks above precursor - 1.5 Da removed,
# peaks under 1 % of the base peak removed, 100 strongest kept, square-root intensities, 0.01 Da greedy one-to-one
# matching) and moves the contradicted candidates (cosine < CE_TAU) to the end of the list, order otherwise kept; nothing
# is added or dropped. CE_RANK1 True: the leader moves to rank 2 when its cosine is below CE_TAU1 and a non-contradicted
# candidate can take its place; False: rank 1 never changes.
# Gate: the same computation on CE_GATE_N enveda-np-examples molecules against their own structure (their own timsTOF
# spectra excluded) must keep at least CE_GATE_MIN of them above CE_TAU, otherwise nothing changes.
# Fails closed: any error, time-out or failed check keeps submission.csv as the earlier cells wrote it.
CE_ON = True
CE_MIN_REFS = 3
CE_TAU = 0.30
CE_RANK1 = False
CE_TAU1 = 0.20
CE_MAX_QUERY = 16          # query spectra per molecule
CE_MAX_REFS = 10           # reference spectra kept per (structure, adduct), reservoir sample with a fixed seed
CE_GATE_N = 40
CE_GATE_MIN = 0.85
CE_GUARD_H = 8.3           # skipped when the session has already run this long
CE_EXCLUDE_LIBS = ()       # train libraries never used as references
CE_DEMOTE = True           # move the contradicted candidates to the end (the 1.0.0 behaviour)
CE_SWAP = False            # isomer swap: rank 1 and a same-formula challenger from ranks 2..CE_SWAP_MAXRANK swap places
CE_SWAP_MAXRANK = 3        # when the leader is contradicted (cosine < CE_TAU) and the challenger confirmed (>= CE_CONFIRM),
CE_CONFIRM = 0.70          # both with at least CE_MIN_REFS references (right structure: median 0.83, isomer: 0.19)
CE_VERSION = '1.1.0' if CE_SWAP or not CE_DEMOTE else '1.0.0'


def _ce_clean(mz, it, prec, min_rel=0.01, max_peaks=100):
    import numpy as np
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    k = mz <= float(prec) - 1.5
    mz, it = mz[k], it[k]
    if it.size == 0 or it.max() <= 0:
        return mz[:0], it[:0]
    k = it >= min_rel * it.max()
    mz, it = mz[k], it[k]
    if it.size > max_peaks:
        t = np.argpartition(-it, max_peaks)[:max_peaks]
        mz, it = mz[t], it[t]
    o = np.argsort(mz)
    mz, it = mz[o], np.sqrt(it[o])
    n = np.linalg.norm(it)
    return mz, (it / n if n > 0 else it)


def _ce_cos(a, b, tol=0.01):
    import numpy as np
    (ma, wa), (mb, wb) = a, b
    if not ma.size or not mb.size:
        return 0.0
    i, j = np.nonzero(np.abs(ma[:, None] - mb[None, :]) <= tol)
    if not i.size:
        return 0.0
    p = wa[i] * wb[j]
    ua = np.zeros(ma.size, bool); ub = np.zeros(mb.size, bool); s = 0.0
    for k in np.argsort(-p):
        if not ua[i[k]] and not ub[j[k]]:
            ua[i[k]] = ub[j[k]] = True
            s += p[k]
    return float(s)


def _ce_main(work, comp):
    import collections, json, time
    from functools import lru_cache
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time()
    rep = dict(version=CE_VERSION, min_refs=CE_MIN_REFS, tau=CE_TAU, rank1=CE_RANK1, tau1=CE_TAU1)
    if (t0 - globals().get('NB_T0', t0)) / 3600 > CE_GUARD_H:
        rep['status'] = 'skipped: session time guard'
        return rep
    sub_path = Path(work) / 'submission.csv'
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'] and sub.molecule_id.is_unique
    lists = [s.split(';') for s in sub.smiles]
    te = pd.read_parquet(Path(comp) / 'test.parquet',
                         columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    queries = {}
    for mid, g in te.groupby('molecule_id', sort=False):
        qs = [(a, _ce_clean(m, i, p)) for a, m, i, p in zip(g.adduct, g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
        queries[str(mid)] = [(a, s) for a, s in qs if s[0].size >= 3][:CE_MAX_QUERY]
    adducts = {a for qs in queries.values() for a, _ in qs}

    @lru_cache(maxsize=None)
    def ik14(smi):
        try:
            m = Chem.MolFromSmiles(smi)
            return Chem.MolToInchiKey(m)[:14] if m is not None else ''
        except Exception:
            return ''

    keys = {ik14(s) for l in lists for s in l[:25]} - {''}
    # gate molecules: enveda-np-examples structures, their own timsTOF spectra as queries
    train = Path(globals().get('CE_TRAIN_PATH') or Path(comp) / 'train.parquet')
    npx = pq.read_table(train, columns=['ingest_lib', 'inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs',
                                        'ms2_normalized_intensities'],
                        filters=[('ingest_lib', '==', 'enveda-np-examples')]).to_pandas()
    gate_keys = sorted(npx.inchikey14.dropna().unique())
    gate_keys = [gate_keys[i] for i in np.random.default_rng(0).permutation(len(gate_keys))[:CE_GATE_N]]
    gate_q = {}
    for k, g in npx[npx.inchikey14.isin(gate_keys)].groupby('inchikey14'):
        qs = [(a, _ce_clean(m, i, p)) for a, m, i, p in zip(g.adduct, g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
        gate_q[k] = [(a, s) for a, s in qs if s[0].size >= 3][:CE_MAX_QUERY]
    adducts |= {a for qs in gate_q.values() for a, _ in qs}
    # one pass over train.parquet: reservoir sample of reference spectra per (structure, adduct), counts of all of them
    need = pa.array(sorted(keys | set(gate_keys)))
    adds = pa.array(sorted(adducts))
    rng = np.random.default_rng(0)
    store, count = collections.defaultdict(list), collections.Counter()
    gstore, gcount = collections.defaultdict(list), collections.Counter()
    pf = pq.ParquetFile(train)
    for rg in range(pf.num_row_groups):
        kt = pf.read_row_group(rg, columns=['ingest_lib', 'inchikey14', 'adduct'])
        mask = pc.and_(pc.is_in(kt.column('inchikey14'), value_set=need), pc.is_in(kt.column('adduct'), value_set=adds))
        idx = np.flatnonzero(np.asarray(mask.fill_null(False), dtype=bool))
        if not len(idx):
            continue
        t = pf.read_row_group(rg, columns=['ingest_lib', 'inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs',
                                           'ms2_normalized_intensities']).take(pa.array(idx))
        cols = [t.column(c).to_pylist() for c in ('ingest_lib', 'inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs',
                                                   'ms2_normalized_intensities')]
        for lib, k, a, p, m, i in zip(*cols):
            if lib in CE_EXCLUDE_LIBS or m is None or i is None or p is None:
                continue
            targets = []
            if k in keys:
                targets.append((store, count))
            if k in gate_q and lib != 'enveda-np-examples':
                targets.append((gstore, gcount))
            spec = None
            for st, ct in targets:
                ct[(k, a)] += 1
                n = ct[(k, a)]
                if len(st[(k, a)]) < CE_MAX_REFS:
                    spec = spec if spec is not None else _ce_clean(m, i, p)
                    st[(k, a)].append(spec)
                else:
                    j = int(rng.integers(0, n))
                    if j < CE_MAX_REFS:
                        spec = spec if spec is not None else _ce_clean(m, i, p)
                        st[(k, a)][j] = spec
    rep['reference_load_s'] = round(time.time() - t0, 1)

    def evidence(qs, k, st, ct):
        """(usable sampled references, best cosine) or (n, None) below CE_MIN_REFS usable references."""
        ads = {a for a, _ in qs}
        usable = {a: [r for r in st.get((k, a), ()) if r[0].size >= 3] for a in ads}
        n = sum(len(v) for v in usable.values())
        if n < CE_MIN_REFS:
            return n, None
        best = 0.0
        for a, s in qs:
            for r in usable[a]:
                best = max(best, _ce_cos(s, r))
        return n, best

    gate = [evidence(gate_q[k], k, gstore, gcount) for k in gate_keys if k in gate_q]
    gate = [e for n, e in gate if e is not None]
    rep['gate'] = dict(molecules=len(gate), above_tau=round(float(np.mean([e >= CE_TAU for e in gate])), 3) if gate else None)
    if len(gate) < 10 or np.mean([e >= CE_TAU for e in gate]) < CE_GATE_MIN:
        rep['status'] = 'gate failed: submission unchanged'
        return rep
    from rdkit.Chem import rdMolDescriptors

    @lru_cache(maxsize=None)
    def formula(smi):
        try:
            m = Chem.MolFromSmiles(smi)
            return rdMolDescriptors.CalcMolFormula(m) if m is not None else ''
        except Exception:
            return ''

    new_lists, n_changed, n_demoted, n_lead, n_scored, n_swap = [], 0, 0, 0, 0, 0
    for mid, l in zip(sub.molecule_id, lists):
        qs = queries.get(str(mid), [])
        if len(l) < 2 or not qs:
            new_lists.append(l)
            continue
        ev = [evidence(qs, ik14(s), store, count) if ik14(s) else (0, None) for s in l]
        n_scored += sum(e is not None for _, e in ev)
        bad = [e is not None and e < CE_TAU for _, e in ev]
        if CE_SWAP and bad[0]:
            f0 = formula(l[0])
            j = next((i for i in range(1, min(CE_SWAP_MAXRANK, len(l))) if ev[i][1] is not None
                      and ev[i][1] >= CE_CONFIRM and f0 and formula(l[i]) == f0), None)
            if j is not None:
                l = [l[j]] + l[1:j] + [l[0]] + l[j + 1:]
                ev = [ev[j]] + ev[1:j] + [ev[0]] + ev[j + 1:]
                bad = [e is not None and e < CE_TAU for _, e in ev]
                n_swap += 1
        if not CE_DEMOTE:
            bad = [False] * len(l)
        rest = [l[i] for i in range(1, len(l)) if not bad[i]] + [l[i] for i in range(1, len(l)) if bad[i]]
        lead_bad = CE_RANK1 and ev[0][1] is not None and ev[0][1] < CE_TAU1
        first_ok = next((i for i in range(1, len(l)) if not bad[i]), None)
        if lead_bad and first_ok is not None:
            new = [rest[0], l[0]] + rest[1:]
            n_lead += 1
        else:
            new = [l[0]] + rest
        n_demoted += sum(bad[1:])
        n_changed += new != l
        new_lists.append(new)
    out = sub.copy()
    out['smiles'] = [';'.join(l) for l in new_lists]
    assert out.molecule_id.tolist() == sub.molecule_id.tolist()
    assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(out.smiles, sub.smiles))
    tmp = sub_path.with_suffix('.ce_tmp.csv')
    out.to_csv(tmp, index=False)
    back = pd.read_csv(tmp, dtype=str, keep_default_na=False)
    assert back.equals(out)
    tmp.replace(sub_path)
    rep.update(status='written', molecules=len(sub), candidates_scored=n_scored, lists_changed=n_changed,
               demoted_below_rank1=n_demoted, leaders_moved=n_lead, isomer_swaps=n_swap, seconds=round(time.time() - t0, 1))
    (Path(work) / 'counter_evidence_report.json').write_text(json.dumps(rep, indent=2))
    return rep


if CE_ON:
    try:
        _CE_REP = _ce_main(globals().get('CE_WORK_DIR', '/kaggle/working'), COMP)
    except Exception as _ce_e:  # fail closed: submission.csv is only replaced at the very end, after its checks
        import traceback as _ce_tb
        _ce_tb.print_exc()
        _CE_REP = dict(status=f'fallback, submission unchanged: {type(_ce_e).__name__}: {str(_ce_e)[:200]}')
    print('[counter-evidence]', 'scoring run' if globals().get('IS_RERUN') else 'commit run', _CE_REP)
