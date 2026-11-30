# Public 0.512 notebook: the VT module with parent-spectrum evidence

`vt_channel/` holds the four Python files embedded (base64, `_VT_FILES`) in the last cell of the public notebook
[CASMI26 LB 0.512 | Parent-Spectrum Evidence](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence)
by ishankarnick, released under the Apache 2.0 license. Pulled on 2026-11-30 with
`kaggle kernels pull ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence`; the files are decoded, not modified.

| file | sha256 (first 16 hex) | compared with the VT module of our 0.511 copy (`kaggle/public_0511/`, cell 23) |
|---|---|---|
| `vt_core.py` | `7f1c1b640dd676eb` (ours `689e6af70739e97a`) | adds `ps_consensus`, `ps_modcos`, `ps_evidence`, the parent pid per tier row, and the evidence added to the prior over the whole window before the K cut; 4 existing lines change, each only to carry a `ps` field in the per-molecule output |
| `vt_runner.py` | `0e55f149172fc395` (ours `bef1ac18b3a4c213`) | adds the query's consensus spectrum per adduct, one pass over `train.parquet` for the parents' spectra, smoke-run checks, and with `gate` False the evidence taken out of the final score again; 1 existing line changes, to pass the query spectrum to the worker |
| `vt_kit_features.py` | `a97ad9b3ab371151` | identical |
| `vt_kit_model.py` | `2547418857386d1c` | identical |

Nothing else changes: the window, the K cut (our `K` 100, `NEURAL_K` 80 are read the same way), the neural rerank and the
merge rule are the same code.

What the evidence is: a VT candidate is a known structure (its parent, a pool entry) changed by one step. When the parent has
spectra in the competition's `train.parquet`, the runner builds a consensus spectrum per adduct (`[M+H]+`, `[M-H]-`: up to 6
spectra, square-root intensities, 0.01 Da bins, precursor removed, top 60 peaks) and compares it with the query's own consensus
spectrum by a modified cosine at 0.02 Da (peaks matched unshifted or shifted by the precursor difference). Fewer than 4 matched
peaks counts as 0. The evidence, times `w`, re-orders the tier's own candidates only: with `gate` False it is removed again
before the comparison with the pipeline's answers decides any insertion.

`tools/make_0511_variant.py --parent-spectrum` encodes these four files into the VT cell of our copy (it first checks both
modules against the sha256 pairs above, so the files are the ones whose diff was read), sets `VT_CFG['PS'] = {'w': 1.0, 'minm': 4, 'gate': False}` as in the
0.512 notebook, keeps our `K` 100 / `NEURAL_K` 80, adds the path lines for `vt_pid.npy` and `train.parquet`, and mounts the
dataset `ishankarnick/casmi26-vtpid` (the parent pid of each row of `casmi26-vt0`).
