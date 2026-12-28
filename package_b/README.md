# Package B · ROAD evaluation

Use the [Kaggle notebook](../notebook/Package_B_Kaggle.ipynb) with the authorized private dataset
`trace-b-inputs`. Keep the notebook and outputs private. Enable Internet and select a T4 pair.
Run all cells with the default settings for a timing and correctness pilot. A single GPU works as well.
The public repository contains the experiment code and synthetic tests. Study inputs, private detector
modules, weights, crops, masks, saved scores and outputs are excluded.

| Stage | Detector–clip cases | Scope |
|---|---:|---|
| pilot | 10 | Numerical checks and timings on TRACE, SBI and Xception |
| E11 | 1,202 | Rank agreement with edit localization on real explanation maps, excluding pilot cases |
| E12 | 711 | Seeded partial shuffles and cyclic translations, scored against actual mass on the edit |
| E13 | 487 | Correct, random, averaged and appearance-based alternative pristine references on HiDF |

Each stage is a separate run. The populations overlap. Review the pilot before scheduling production.
The two-hour default is a target with a five-minute reserve. In-flight cases can finish later.
Select a single production stage in the first code cell and set its time budget. There is no automatic
transition between stages.

## E11 continuation with a reviewed input

Use [Package_B_E11_Reviewed.ipynb](../notebook/Package_B_E11_Reviewed.ipynb) for the reviewed
cohort. Its engine is pinned to `4edc9960e33f5d9536b3499c1c151d4c47a346b5`. Attach the original
private bundle and only the latest reviewed E11 archive. Set the minimum saved count to the
last verified count. The earlier restart notebook is for the preceding input version.

The archive includes a pinned manifest and a replacement crop. The controller validates the
original bundle, checks the exact earlier record inventory and applies the replacement solely
to a temporary copy. It rejects earlier records that would depend on the replacement. The GPU
must reproduce the original prediction and coverage checks on all affected pairs before ROAD
starts. Pending affected cases run first. The same thresholds, masks, seeds, models and cohort
apply. Each subsequent checkpoint retains the review files. Keep outputs private.

Set `CHECK_ONLY = True` for a CPU restore test. It verifies the inputs and records without
running the GPU prediction checks. Run `python -I -B package_b/test_crop_review.py` for
the synthetic correction and mixed-revision restart tests.

## Computation

The notebook fetches the tested Git revision anonymously and runs the CPU suite. The controller
checks the private bundle digest before unpacking, verifies each file and installs the pinned helper
packages in temporary storage. The Kaggle environment supplies PyTorch, torchvision, OpenCV and NumPy.
The pilot uses three bundled checkpoints. E11 and E12 also require downloads of pinned DeepfakeBench
code and six public weights. Each weight must match its recorded SHA-256 before loading.

For each case the worker checks edit coverage, alignment where applicable, both unperturbed scores
and the validation threshold. ROAD uses nine removal fractions and a shared noise schedule across
orderings and pristine comparisons. This differs from drawing sequential noise across orderings.
All paired scores use the same fake-derived order. In the pilot the first mask curves must agree with
the archived curves and the original deletion and insertion routine. The first case on each worker
also repeats the deletion-only calculation. A mismatch stops further scheduling.

* E11 uses Grad-CAM, input gradients, integrated gradients and occlusion in the primary comparison.
  At least three usable, distinct orderings and nonconstant ranks are required. A positive difference
  in Spearman correlation between paired and ordinary ROAD favours pairing. The reference scores,
  centre prior and model-specific maps are kept separate. Fresh maps are compared to rounded records.
* E12 reports two shuffle repeats and four translation directions. The ordinary and paired ROAD
  comparisons use common valid repeats. Paired blur is a secondary comparison. The saved curves and
  measured mass permit checks for reversals and ties.
* E13 compares mask-minus-reference contrasts. Negative correct-minus-average differences favour the
  true original. Each random mean uses three alternatives. The nearest of five candidates in normalized
  low-resolution luminance is an appearance proxy. The candidate pools are disjoint across blocks.

For complete production stages, summaries use equal clip weights and 10,000 whole-group bootstrap
resamples with seed 0. Intervals are marginal and suppressed below 20 usable groups. Linked sources
are grouped for E11 and E12. E13 uses reference-pool blocks. The pilot has no inferential summary.
Localization agreement alone cannot establish which evidence caused a detector decision.

## Recovery and checks

For the reviewed E11 continuation, use the [reviewed notebook](../notebook/Package_B_E11_Reviewed.ipynb).
Attach both private inputs and set `MIN_RESTORED` to the count saved in the last complete checkpoint
write. The reviewed manifest also enforces the original inventory. Each session uses the newest archive as its
input. Keep the original archive separately. Use `CHECK_ONLY = True` to check restoration on CPU.
The reviewed launcher recognizes earlier E11 revisions
`28126672711e95be3ff9900c041639da517d5bcb`, `f52352dc7ad83c45f142cd29dd377db906108bd5`
and `5a231a6c2b88eb23e4f6681847f70d8a9070e896` subject to the exact record inventory.
It preserves original run IDs and bytes, requires
the same payload and cohort, validates scores and residuals and logs counts by revision.
Other stages retain their own revision checks.

The recovery worker tries the original solver first. For a finite residual above the existing
limit, it retries the affected curve with a double-precision sparse direct solve of the same weighted
eight-neighbour equations. The residual is checked before float conversion and Gaussian noise.
The same seed and full noise tensor layout are reused. A startup comparison exercises both solvers
on a small synthetic example. The record keeps the initial residual, solver and per-fraction
residuals for each retry. Preserve these diagnostics for reporting.

### E11 live operation

Choose **Run All** after enabling Internet and a T4 pair. The display includes the session time
left, a stage estimate at the current pace, device activity and the last archive write. In background
execution, read the timestamped log. Every completed case is validated and committed to the rolling
ZIP before that GPU receives a new assignment. Keep the ZIP and `e11-progress.log` private.
The archive includes `incidents.json` and `e11-events.jsonl` for offline diagnosis.

The live controller retries a failed case once per session with a separate worker process.
It restarts stalled workers after 15 minutes without a progress event. Consecutive failures on
a device pause it after three failed assignments or two consecutive startup failures.
The remaining GPU can continue processing the queue. Persistent failures stay pending for review.
The controller blocks the scientific summary until every case passes. Shared input, storage and
integrity errors can still stop the run. The ten-minute reserve is a scheduling margin.
A hard shutdown can interrupt the active cases. Download the last checkpoint before ending the runtime.

### Original pilot and other stages

Each completed case is saved atomically. A rolling `trace-b-<stage>-resume.zip` in
`/kaggle/working` is refreshed about every two minutes and on exit. Preserve the latest archive
privately before a session expires. To resume, attach the last saved notebook output as an additional
input or attach its resume ZIP as a private dataset. Keep the original bundle attached. Use the same
stage and notebook revision. The controller validates case identifiers, digests and run metadata,
rejects conflicts and skips restored cases. A partial stage has no scientific summary.
Inspect the final checkpoint and error logs before proceeding. A hard runtime shutdown can lose
unarchived work.

Run the offline tests with Python and NumPy.

```sh
python -I -B package_b/test_package.py
```

Check an authorized input bundle without loading models, installing packages or starting CUDA.

```sh
python -I -B package_b/run.py --input /kaggle/input --stage pilot --preflight
```
