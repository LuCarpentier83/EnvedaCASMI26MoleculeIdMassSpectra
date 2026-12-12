"""Build a kernel folder: a copy of the public 0.531 notebook (sanpier "Neural Rank-1 Swap": on lists no simulator scored,
a same-formula candidate that the four scorer models all rate above the leader takes rank 1) with the settings of its
swap cell changed. Every other cell is kept.

--cap N         swap on at most N lists, those with the largest agreed margin (public: 15)
--lib-guard X   lists whose best library cosine is X or more are never swapped (public: 0.825)
--no-lib-guard  no library guard: lists with a library match may be swapped too
--three-of-four a challenger needs only three of the four scorer models above the leader (public: all four)
--also-scored-lists N   also swap on at most N lists that ICEBERG or GLACIER scored (the cell's arm b: the four scorer
                models agree and the six-source fused margin is positive); public: not applied

usage: python tools/make_rank1_swap_variant_copy.py <base_dir> <out_dir> <slug> "<title>" [--cap 30] [--lib-guard 0.9] [--also-scored-lists 8]
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('base_dir'); p.add_argument('out_dir'); p.add_argument('slug'); p.add_argument('title')
p.add_argument('--cap', type=int)
p.add_argument('--lib-guard', type=float)
p.add_argument('--also-scored-lists', type=int)
p.add_argument('--no-lib-guard', action='store_true')
p.add_argument('--three-of-four', action='store_true')
a =p.parse_args()

base, out = Path(a.base_dir), Path(a.out_dir)
meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
nb = json.loads((base / meta['code_file']).read_text(encoding='utf-8'))
src = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']
hits = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and 'NEURAL RANK-1 SWAP' in src(c)]
assert len(hits) == 1, hits
cell = src(nb['cells'][hits[0]])


def sub(old, new):
    global cell
    assert cell.count(old) == 1, old
    cell = cell.replace(old, new)


assert "\nC2_ARM = 'a'\n" in cell
if a.cap is not None:
    sub("C2_CAP = {'a': 15, ", f"C2_CAP = {{'a': {a.cap}, ")
if a.lib_guard is not None:
    sub("C2_LIB_GUARD = 0.825 ", f"C2_LIB_GUARD = {a.lib_guard} ")
if a.no_lib_guard:
    sub("C2_LIB_GUARD = 0.825 ", "C2_LIB_GUARD = None ")
if a.three_of_four:
    sub("not all(x > y for x, y in zip(rc, rl)):", "sum(x > y for x, y in zip(rc, rl)) < 3:")
if a.also_scored_lists is not None:
    # the cell computes the same swap for the lists a simulator scored (its arm b) but only applies arm a: apply both.
    # The two sets of lists are disjoint; if arm b fails in the scored run the cell already falls back to arm a alone.
    sub("            fires[arm], stats[arm] = e[:C2_CAP], dict(s, eligible=len(e), fired=min(len(e), C2_CAP))",
        f"            _cap = {a.also_scored_lists} if arm == 'b' else C2_CAP\n"
        "            fires[arm], stats[arm] = e[:_cap], dict(s, eligible=len(e), fired=min(len(e), _cap))")
    sub("        sel = fires[C2_ARM]\n", "        sel = fires['a'] + fires['b']\n")
    sub("            raise _C2Abort(f'arm {C2_ARM}: no molecule fired')", "            raise _C2Abort('arms a+b: no molecule fired')")
nb['cells'][hits[0]]['source'] = cell
meta.pop('id_no', None)
meta.update(id=f'lucarpentier83/{a.slug}', title=a.title, code_file=f'{a.slug}.ipynb', is_private=True)
out.mkdir(parents=True, exist_ok=True)
(out / meta['code_file']).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('written', out, '| swap cell', hits[0], '| cap', a.cap, '| lib guard', a.lib_guard)
