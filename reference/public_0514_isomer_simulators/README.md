# Public 0.514 notebook: final isomer re-ranking by the forward models

Two versions of the last cell of the public 0.514 notebooks, copied verbatim (Apache 2.0):

| file | source | sha256 (first 16 hex) |
|---|---|---|
| `exp355_final_cell.py` | cell 29 of [casmi26 exp355 0511 icegl only](https://www.kaggle.com/code/adityaraj0612/casmi26-exp355-0511-icegl-only) by adityaraj0612, public score 0.514 | `a90e02168f961dfa` |
| `hardened_final_cell.py` | cell 29 of [CASMI26 0.514 exp355 ICE+GL Guarded H1N1](https://www.kaggle.com/code/kozykappa/casmi26-0-514-exp355-ice-gl-guarded-h1n1) by kozykappa, version 12, no public score shown | `204a7bcab1e15c72` |

Pulled on 2026-12-01 with `kaggle kernels pull`.

## The leaderboard evidence

adityaraj0612 publishes each experiment as its own notebook. The public scores below were read on each notebook's page on 2026-12-01:

| notebook | change | public score |
|---|---|---|
| exp353 0511 kmax1 pure bedrock | the base, a 0.511 pipeline (ozertuu) | 0.511 |
| exp355 0511 icegl only | the base plus the final cell | **0.514** |
| exp356 0511 npx038 nlc icegl | exp355 plus two prior settings | 0.514 |
| exp358 0512 npxlam038 nlc | the two prior settings, no final cell | 0.511 |

## What the cell does

After every other cell, the cell runs on each molecule's final top 25:

1. It groups the candidates by molecular formula. Only groups with at least two candidates are re-ordered.
2. It simulates each candidate's MS/MS spectrum with ICEBERG and GLACIER. These forward models from ms-pred (coleygroup) predict the spectrum a structure would give.
3. It compares each simulated spectrum with the measured one.
4. It re-orders every same-formula group by

   `1/(rank+1) + 0.5 z(ICEBERG) + 0.5 z(GLACIER)`

   - `z` is that agreement standardised within the molecule.
   - `rerank_multi` comes from `gl_fuse` and is called with `min_covered=2`.
   - The `1/(rank+1)` term anchors the existing order: a swap needs a clear difference in simulated agreement.

The candidate set never changes, only the order within a formula.

The cell is live in the scoring rerun only. During the commit run of exp355 its log shows `reranked=0/400`, because the simulator site is built by the frozen pipeline only in the rerun.

## What the hardened version adds

The hardened version keeps the ICEBERG input, the weights, the molecule order and the `rerank_multi` call. Its comment states this, and our reading of the code agrees. It adds:

- a session guard on `NB_T0`, which clips the simulator budgets near the 8.75 h limit and never raises them;
- a fail-closed write: the new `submission.csv` is checked (same molecules, same order, same candidate sets) and then swapped in. Any error keeps the file the earlier cells wrote;
- in the commit run, a build of the simulator site when it is missing, so the runners are exercised on the 12 visible molecules;
- a GLACIER input policy, `ICEGL_GL_POLICY`. Its default, `'H1N1'`, uses real [M+H]+ spectra only, with [M+NH4]+ / [M−H2O+H]+ proxies for molecules that have none. This policy has no public score. `'AS355'` keeps exp355's GLACIER input.

## How we use it

`tools/make_0511_variant.py --isomer-simulator-cell`:

- appends `hardened_final_cell.py` as the last cell of our copy, after checking it against the sha256 above;
- sets `ICEGL_GL_POLICY = 'AS355'`, so the scoring matches the 0.514 notebook exactly;
- mounts `ahmedberatozer/casmi26-glacier` and `ahmedberatozer/casmi26-iceberg` as exp355 does. The same simulator files are also in `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, which our copy already mounts (identical file names and sizes).

### How exp355's base differs from our copy

We compared exp355's cells with ours:

- **VT tier:** exp355 uses the default `K` / `NEURAL_K`, ours keeps 100 / 80. Its VT module files are identical to ours.
- **NPF cell:** exp355 has an extra cell, a natural-product family prior on ranks 2-25. Ours does not.
- **Frozen pipeline runner:** exp355's runner fakes the `nvidia-smi` GPU query (`Tesla T4`) when that command fails.

All other cells are identical.
