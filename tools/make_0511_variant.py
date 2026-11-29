"""Build a Kaggle kernel folder from our copy of the public 0.511 notebook with a chosen set of changes.

Every change is optional and they combine, so one call builds a single-change test or the final combination:

  --doc-factor F      multiply the three documentation weights by F. A candidate's documentation value is
                      pop = ln(1 + PubChem substance records) + ln(1 + PubMed articles); it enters through
                        notebook cell 0     POP_W 0.12       final documentation prior on ranks 2-25
                        frozen cell 26      POP_LAM 0.15     PubChem channel score z(FPNet) + POP_LAM * pop
                        frozen cell 39      POOLPOP_MU 0.15  engine 1 base-list re-rank z + POOLPOP_MU * pop
                      The frozen pipeline is stored base64-encoded in notebook cell 4 and checked against
                      FROZEN_SHA256, so its bytes are edited and the hash recomputed.
  --aprior-weight W   APRIOR log-likelihood weight (cell 19 _AP_LAM, public value 0.5); rank 1 stays frozen
  --aprior-sure       APRIOR may swap ranks 1 and 2, only when the observed adduct pattern is at least
                      e^GAP times more likely for the rank-2 candidate (--aprior-gap, default 4.0 = 55x);
                      library-backed leaders stay protected (cell 19 _AP_PROTECT)
  --final-isomers ICE,GL  weights of ICEBERG and GLACIER in the frozen pipeline's final same-formula re-ranking
                      (frozen cell 49, metric-identity fusion). Public value: ICEBERG not used ({}), GLACIER 1.0.
                      Example: 1,2 adds ICEBERG at weight 1 and doubles GLACIER, only in that final step.
  --off LAYER ...     switch layers off: aprior (cell 19), npx (cell 21), e180x (cell 22), vt (cell 23).
                      vt also unmounts its four datasets (tables casmi26-vt0 / casmi26-vtlp, which have no public
                      generator, and the two tier scorers casmi-scorer-x1full / casmi26-scorer-v2-model, which no
                      other cell uses: cell 7 explicitly excludes them in favour of the v80 scorer)

usage:
  python tools/make_0511_variant.py --out kaggle/public_0511_documentation_x1_5 \
      --slug casmi26-0511-documentation-x1-5 --title "CASMI26 0511 documentation x1.5" --doc-factor 1.5
"""
import argparse, ast, base64, hashlib, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--source', default='kaggle/public_0511')
p.add_argument('--out', required=True)
p.add_argument('--slug', required=True)
p.add_argument('--title', required=True)
p.add_argument('--doc-factor', type=float, default=None)
p.add_argument('--aprior-weight', type=float, default=None)
p.add_argument('--aprior-sure', action='store_true')
p.add_argument('--aprior-gap', type=float, default=4.0)
p.add_argument('--final-isomers', default=None, help='ICE,GL weights in frozen cell 49, e.g. 1,2')
p.add_argument('--off', nargs='*', default=[], choices=['aprior', 'npx', 'e180x', 'vt'])
a = p.parse_args()

src, dst = Path(a.source), Path(a.out)
meta = json.loads((src / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((src / meta['code_file']).read_text(encoding='utf-8'))
n_cells = len(nb['cells'])
changes = []


def get_text(cell):
    s = nb['cells'][cell]['source']
    return s if isinstance(s, str) else ''.join(s)


def set_text(cell, text):
    nb['cells'][cell]['source'] = text if isinstance(nb['cells'][cell]['source'], str) else text.splitlines(True)


def replace_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def num(x):
    return f'{x:.4f}'.rstrip('0').rstrip('.') if x != int(x) else f'{x:.1f}'


# ---------- frozen pipeline edits (documentation weights, final isomer re-ranking) ----------
frozen_edits = []
if a.doc_factor is not None:
    f = a.doc_factor
    note = f'ours: documentation x{num(f)}'
    set_text(0, replace_once(get_text(0), 'POP_W, SPEC_W, NP_W = 0.12, 0.12, 0.12',
                             f'POP_W, SPEC_W, NP_W = {num(0.12 * f)}, 0.12, 0.12  # {note}: POP_W was 0.12'))
    frozen_edits.append(('POP_LAM, POP_UNION = 0.15, 200            # v17:', f'POP_LAM, POP_UNION = {num(0.15 * f)}, 200  # {note}, was 0.15. v17:'))
    frozen_edits.append(('POOLPOP_MU = 0.15\\n', f'POOLPOP_MU = {num(0.15 * f)}  # {note}, was 0.15\\n'))
    changes.append(f'documentation x{num(f)}: POP_W {num(0.12 * f)}, POP_LAM {num(0.15 * f)}, POOLPOP_MU {num(0.15 * f)}')
if a.final_isomers is not None:
    wi, wg = (float(x) for x in a.final_isomers.split(','))
    frozen_edits.append(('[_form2(s) for s in _candidates], [{}, _gl], [ICE_LAM, GL_LAM], top_n=len(_candidates))',
                         f'[_form2(s) for s in _candidates], [_ice, _gl], [{num(wi)}, {num(wg)}], top_n=len(_candidates))  '
                         f'# ours: final isomer re-ranking with ICEBERG {num(wi)} and GLACIER {num(wg)} (public: no ICEBERG, GLACIER 1)'))
    changes.append(f'final isomer re-ranking: ICEBERG {num(wi)}, GLACIER {num(wg)}')
if frozen_edits:
    cell4 = get_text(4)
    pins = {t.id: ast.literal_eval(n.value) for n in ast.parse(cell4).body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name) and t.id in ('FROZEN_B64', 'FROZEN_SHA256')}
    raw = base64.b64decode(pins['FROZEN_B64'])
    assert hashlib.sha256(raw).hexdigest() == pins['FROZEN_SHA256'], 'source frozen pipeline does not match its pin'
    text = raw.decode('utf-8')
    for old, new in frozen_edits:
        text = replace_once(text, old, new)
    new_raw = text.encode('utf-8')
    fz = json.loads(new_raw)  # still a valid notebook
    for c in fz['cells']:
        if c.get('cell_type') == 'code':
            s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
            if not s.lstrip().startswith(('%', '!')):
                compile(s, 'frozen cell', 'exec')
    cell4 = replace_once(cell4, pins['FROZEN_B64'], base64.b64encode(new_raw).decode('ascii'))
    cell4 = replace_once(cell4, pins['FROZEN_SHA256'], hashlib.sha256(new_raw).hexdigest())
    set_text(4, cell4)

# ---------- APRIOR (cell 19) ----------
c19 = get_text(19)
if a.aprior_weight is not None:
    c19 = replace_once(c19, '_AP_LAM = 0.5            # weight of the pattern log-likelihood',
                       f'_AP_LAM = {num(a.aprior_weight)}            # ours: weight 0.5 -> {num(a.aprior_weight)}')
    changes.append(f'APRIOR weight {num(a.aprior_weight)}')
if a.aprior_sure:
    c19 = replace_once(c19, '_AP_KEEP1 = True        # True: rank 1 never changes (ranks 2-25 re-ordered only)',
                       '_AP_KEEP1 = False       # ours: rank 1 may change, but only through the certainty lock below')
    c19 = replace_once(c19, '_AP_PROTECT_LIB = 0.90   # pipeline library match (frozen_candidate_evidence.library_max) that protects a leader\n',
                       '_AP_PROTECT_LIB = 0.90   # pipeline library match (frozen_candidate_evidence.library_max) that protects a leader\n'
                       '_AP_SURE_RANK = 2        # ours, certainty lock: only the candidate at place 2 may take rank 1 ...\n'
                       f'_AP_SURE_GAP = {num(a.aprior_gap)}       # ... and only if the observed adduct pattern is e^{num(a.aprior_gap)} times more likely for it than for the leader\n')
    c19 = replace_once(c19, '    if keep1:\n        order = [0] + [i for i in order if i != 0]\n',
                       '    rest = [i for i in order if i != 0]\n'
                       '    if not keep1:\n'
                       '        # certainty lock (ours): a swap with the challenger at places 2.._AP_SURE_RANK whose pattern log-likelihood beats\n'
                       "        # the leader's by at least _AP_SURE_GAP; the old leader goes to rank 2. Panel calibration: 1 swap, right; looser\n"
                       '        # locks (gap 2, or places 2-3) swapped more and were wrong more often than right.\n'
                       '        ch = [c for c in range(1, min(_AP_SURE_RANK, len(candidates)))\n'
                       '              if ll[0] is not None and ll[c] is not None and ll[c] - ll[0] >= _AP_SURE_GAP]\n'
                       '        if ch:\n'
                       '            c = max(ch, key=lambda j: ll[j])\n'
                       '            return [candidates[c], candidates[0]] + [candidates[i] for i in rest if i != c]\n'
                       '    order = [0] + rest\n')
    c19 = replace_once(c19, '            assert ap_rerank(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=False) == ["B", "C", "A"]\n',
                       '            assert ap_rerank(["A", "B", "C"], [-6.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=False) == ["B", "A", "C"]\n'
                       '            assert ap_rerank(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=False) == ["A", "B", "C"]\n')
    changes.append(f'APRIOR certainty lock: swap ranks 1-2 when the pattern is e^{num(a.aprior_gap)} times more likely')
if 'aprior' in a.off:
    c19 = replace_once(c19, '_AP_ON = True\n', '_AP_ON = False  # ours: APRIOR off\n')
    changes.append('APRIOR off')
set_text(19, c19)
for layer, cell, line in (('npx', 21, '_NPX_ON = True\n'), ('e180x', 22, '_EX_ON = True\n')):
    if layer in a.off:
        set_text(cell, replace_once(get_text(cell), line, line.replace('True', 'False').rstrip('\n') + f'  # ours: {layer.upper()} off\n'))
        changes.append(f'{layer.upper()} off')
VT_DATASETS = ['ishankarnick/casmi26-vt0', 'ishankarnick/casmi26-vtlp', 'ishankarnick/casmi-scorer-x1full',
               'bgunshui/casmi26-scorer-v2-model']
if 'vt' in a.off:
    set_text(23, replace_once(get_text(23), 'try:\n    _vt_overlay(_vt_rerun)\n',
                              '_VT_ON = False  # ours: VT off (its tables casmi26-vt0 / casmi26-vtlp have no public generator)\n'
                              'try:\n'
                              '    if _VT_ON:\n'
                              '        _vt_overlay(_vt_rerun)\n'
                              '    else:\n'
                              "        print('[vt] off in this copy: the pipeline submission is kept', flush=True)\n"))
    assert all(d in meta['dataset_sources'] for d in VT_DATASETS)
    meta['dataset_sources'] = [d for d in meta['dataset_sources'] if d not in VT_DATASETS]
    changes.append('VT off, its 4 datasets unmounted')

assert changes, 'no change requested'
assert len(nb['cells']) == n_cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code' and not get_text(i).lstrip().startswith(('%', '!')):
        compile(get_text(i), f'cell {i}', 'exec')
meta.update(id='lucarpentier83/' + a.slug, title=a.title, code_file=a.slug + '.ipynb')
dst.mkdir(parents=True, exist_ok=False)
(dst / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
(dst / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
print('written', dst)
for c in changes:
    print('  -', c)
