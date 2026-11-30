# Analysis scripts: where the 0.511 pipeline loses points

The error analysis and its follow-up tests. The findings are in the French report
[`report/rapport-erreurs.html`](report/rapport-erreurs.html) (open it in a browser).

Every script takes a working folder `<scratch>` as its first argument, holding the downloaded inputs below, and writes
its tables there. None of the inputs or outputs is versioned.

## Inputs in `<scratch>`

| path | content |
|---|---|
| `dl/panel/` | Kaggle dataset `dmitriigluzdov/casmi26-natural-product-panel-benchmark`: the public pipeline replayed on 250 natural products of the training file (main lists, PubChem lists, FPNet scores) |
| `dl/nptab/natural_products.parquet` | Kaggle dataset `dmitriigluzdov/casmi26-natural-product-knowledge-table`: LOTUS / NPAtlas natural products with PubChem documentation |
| `dl/pool/casmi26-v2-pool/pool_meta.parquet` | the engine-1 candidate catalogue used by the 0.511 notebook |
| `dl/sim/casmi26-glacier/` | the GLACIER package of the 0.511 notebook (for `gl_fuse.py`) |
| `colab_out/` | outputs of notebook 07 (GLACIER and ICEBERG scores on the panel shortlists) |
| `<repo>/data/train.parquet` | competition training file |

## Scripts

| script | question | result (public leaderboard where submitted) |
|---|---|---|
| `error_analysis/main_list_errors.py` | where does engine 1's main list go wrong on the panel, in its three situations (reference spectra, known structure without spectra, structure removed from the catalogue)? | all errors are same-formula isomers; with the structure removed, a better-documented candidate beats the generated answer 14 times out of 14 |
| `error_analysis/difficulty_factors.py` | which panel molecules does the PubChem route get wrong, and what do they have in common? | errors concentrate on the least-documented answers (25 of 38) |
| `error_analysis/obscure_answer.py` | what if the answer were as obscure as a typical class-2 natural product (documentation 5.9, 2.6, 0)? | the documentation weight that helps famous answers hurts obscure ones (0.15: 0.95 real, 0.53 at 2.6) |
| `error_analysis/relative_doc.py` | would a capped or relative documentation rule hurt obscure answers less? | at most +0.01, each variant trades obscure against famous |
| `error_analysis/class3_reach.py` | can a one- or two-step edit of a known structure reach real class-3-like molecules? | 6% in one step, 9% in two (panel answers: 66% / 71%) |
| `aprior/aprior_certainty_lock_panel.py` | APRIOR allowed to swap ranks 1 and 2 under a certainty lock: calibration on the panel | lock e^4: 1 swap, right; submitted as `kaggle/public_0511_aprior_sure_rank1`: **0.504** on the public board (−0.007), rank 1 stays frozen |
| `class3/class3_bench_and_gate.py` | hard class-3 bench (answer removed, nearest known structure < 0.75) and a novelty gate that promotes generated structures | bench MRR 0.179; the gate adds +0.001 at best (the right generated structure is already first when present) |
| `class3/build_diffms_bench.py` + `diffms_bench.tpl.py` | builds the Kaggle GPU kernel that runs DiffMS on that bench (the bench spectra come from train.parquet, so the built kernel is not versioned) | on the 24 molecules DiffMS never saw in training (CANOPUS) it generates 1 exactly (4%), which the pipeline already ranks first; its 3 extra first places are all on molecules it was trained on; about 80 s of T4 GPU per molecule. Not added |
| `isomers/isomer_features.py` | isomer bench, steps A-B: every judge's score for the answer and its same-formula rivals (FPNet, documentation, GLACIER, ICEBERG, MetFrag-lite from `frag_rescore.py`) | 144 fully scored molecules |
| `isomers/isomer_eval.py` | step C: each judge alone and learned combinations, with real or obscured documentation | GLACIER 0.577, ICEBERG 0.557, FPNet 0.449 alone |
| `isomers/pipeline_like.py` | the pipeline's own arithmetic (`gl_fuse.rerank_multi`) with other GLACIER / ICEBERG weights | GLACIER 2 + ICEBERG 1 looked best (class-2 mix 0.631 → 0.714), but scored **0.428** on the leaderboard (−0.083): the bench's base ranking lacks the library evidence of the real pipeline, the simulators look better on famous molecules, and the authors had already measured ICEBERG hurting at that step |

## Usage

```bash
python analysis/error_analysis/main_list_errors.py <scratch>
python analysis/isomers/isomer_features.py <scratch> .
python analysis/class3/build_diffms_bench.py <scratch> . <kernel_dir>   # then: kaggle kernels push -p <kernel_dir>
```
