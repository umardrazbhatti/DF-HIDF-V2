# Reference stress tests and decision controls

The private Kaggle launchers run one part per notebook with two T4 workers. They supply a frozen sample, expected input digests and the pinned code revision. The earlier study workers are imported without changing their launchers. No data, checkpoint, record or private launcher is included here.

- E17 holds the fake, detector, threshold, pixel orders and imputation schedule fixed. It compares a clean reference with six independent changes to the pristine crops. The pilot covers both models and checks the clean replay. Production retains the original eligibility rule and records all undetected inputs.
- E18 uses a fixed checkerboard decision rule and a separate central self-blend. Each source supplies all four crossed conditions. The workers test swaps, background changes and edit invariance before measuring the role of a shared or fake-only cue. This positive control only establishes dependence for the controlled rule.

Run `python -I -B stress/test_stress.py` for CPU checks. Each private session also checks the input, runs a numerical test and evaluates one full pilot source per GPU. Production waits for both validated pilot records. Pilot data stay separate from the analysis.

Each source is an atomic record. Progress logs include the worker, current condition, completed count, remaining work, estimated time, peak allocation and any solver fallback. A planned cutoff leaves time for export. Hard loss of the virtual machine can still lose unsaved work.

A complete export has status `COMPLETE_PART`. For a verified `PARTIAL`, attach the same input and just that part's additional private resume archive in a fresh session. Use its exact verified count with the original pinned notebook. Retain stopped diagnostics for review. Never combine raw checkpoints by concatenation.
