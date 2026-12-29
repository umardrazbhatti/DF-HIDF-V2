# DF-HIDF-V2

This repository contains the new experiments for the TRACE study of deletion tests.
Package A (E16) is a post hoc robustness study of existing ROAD deletion scores.
It runs on a CPU. No videos, private predictions, model weights or study results are included.

## Package B on Kaggle

The [Package B notebook](notebook/Package_B_Kaggle.ipynb) fetches a fixed revision of this
repository and starts with ten diagnostic cases. Use the authorized private input bundle, Internet
access and a T4 pair. The [run guide](package_b/README.md) covers the separate E11, E12 and E13
stages, input checks, scientific endpoints and checkpoint recovery.

For E11 production with the reviewed checkpoint, use the
[reviewed restart notebook](notebook/Package_B_E11_Reviewed.ipynb).
Set the minimum restored count to the last saved count. Attach the original bundle and the
latest private checkpoint containing the crop review. The notebook verifies earlier record
hashes and checks affected pairs on GPU before scheduling ROAD. Keep both datasets private.
Earlier notebooks remain available to reproduce their original runs.

## E12 and E13 on Colab

The [Colab guide](colab_b/README.md) covers the
[E12](notebook/Package_B_E12_Colab.ipynb) and [E13](notebook/Package_B_E13_Colab.ipynb)
evaluation notebooks. Finish E12 before starting E13. Each stage has its own pilot and private
Drive checkpoints. The launchers request automatic runtime release after verification and Drive sync.

## Package A on CPU

### Quick check

Use Python with NumPy installed. The reference analyses use NumPy 2.5.1. For an exact comparison of
bootstrap endpoints, use the same version. The synthetic tests need no study inputs.

```sh
python -I e16/test_e16.py
```

## Reproduce E16 with authorized records

The input directory holds saved session files. Keep it outside this checkout.
Provide these names directly under the input directory.

| Path | Required content |
|---|---|
| `hidf_test.txt` | HiDF test manifest in loader order with a relative video path and binary label per line |
| `validation.csv` | TRACE validation predictions with `prob` and `label` |
| `test_pairs.json` | Official FaceForensics++ test pairs in the original order, with identifiers preserved as strings |
| `xception.json` | Xception metrics including the validation-selected `threshold` |
| `synthetic/road_{selfblend,paste}_{main,sbi}*.jsonl` | Fake-side HiDF scores |
| `original/pristine_{main,sbi}_shard*.jsonl` | Matching pristine HiDF scores and synthetic control metadata |
| `mask/dfb_*_shard*.jsonl` and `mask/mask_xception_pristine_shard*.jsonl` | Earlier FF++ masks, probabilities and alignment information |
| `road/road_*_shard*.jsonl` | FF++ ROAD records for all seven evaluated detectors |

The adapter validates sample membership, index order, donor identity at the file level, mask
metadata, alignment and unperturbed predictions. Missing records and duplicate clip keys stop the run.
Supply a fresh output path at each step. The examples use sibling directories.

```sh
python -I e16/prepare.py ../inputs ../prepared
python -I e16/analyze.py ../prepared/records.json ../historical --historical-only
python -I e16/analyze.py ../prepared/records.json ../analysis
```

The prepared file contains sensitive experimental records. Keep it and all calculated outputs private.
For Kaggle, attach that file through a private dataset in a private notebook and use the pinned
launcher in the notebook directory. No GitHub credentials are needed while this repository is public.
With no data attached the launcher runs synthetic tests only. It never starts model training.

## Reading the outputs

For each reference, the contrast is the mask score minus the reference score.
A lower deletion score favours the mask. **Ordinary** includes all retained fakes,
**aligned** restricts the ordinary score to eligible pairs and **paired** subtracts
the corresponding original contrast. **Change** is paired minus aligned, evaluated
within each clip. A negative change means the mask's advantage grew.

- `flow.csv` gives the sample sizes, mask and alignment exclusions, reuse and source groups.
- `contrasts.csv` gives means, intervals, strict win proportions and tie counts. For changes,
  the win proportion is the fraction with a strictly smaller contrast after subtraction.
- `selection.csv` records the descriptive mean shift from ordinary to aligned.
- `verdicts.csv` uses `all` for three negative upper endpoints, `spatial` for just the
  two spatial references and `other` otherwise. `sparse` means fewer than 20 groups.
- `variance.csv` separates the variance of the original contrast from the covariance term.
- `run.json` records software versions, settings and digests of the inputs, code and outputs.

Each 95% percentile interval uses 10,000 draws with seed 0. The bootstrap resamples clips,
target videos or connected sets of videos linked by an edit. The graph is formed before filtering.
Repeated groups carry all their clips and the mean weights clips equally. The effective group count
is the squared clip count divided by the sum of squared group sizes. It describes concentration.
It cannot establish independent identities. The reporting floor uses the observed group count.

The historical clip calculation preserves the saved order of the original sessions. The matched
scores share a common order. The full analysis also evaluates thresholds 0.25, 0.50 and 0.75,
all valid fakes without a detection filter, and FF++ manipulation strata at the historical threshold.
These are descriptive sensitivity checks with marginal intervals. Do not sum observations across
detectors or interpret recovery of a known edit as proof of what influenced the model's decision.
