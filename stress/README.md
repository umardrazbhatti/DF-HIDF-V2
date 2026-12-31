# Reference stress tests and decision controls

The full-queue Kaggle launchers use one private notebook for E17 and another for E18. Each uses two T4 workers. Private launchers supply frozen assignments, expected input digests and the pinned code revision. Earlier A and B launchers remain compatible with their original revisions.

- E17 holds the fake, detector, threshold, pixel orders and imputation schedule fixed. It compares a clean reference with six independent changes to the pristine crops. The pilot covers both models and checks the clean replay. Production retains the original eligibility rule and records all undetected inputs.
- E18 uses a fixed checkerboard decision rule and a separate central self-blend. Each source supplies all four crossed conditions. The workers test swaps, background changes and edit invariance before measuring the role of a shared or fake-only cue. This positive control only establishes dependence for the controlled rule.

Run `python -I -B stress/test_stress.py` for CPU checks. With `part=ALL`, the assignment is the disjoint union of A and B and each case retains its GPU number. Both devices run their original A and B pilots. Production waits for four verified records. Pilot data stay separate from the analysis.

Each source is saved atomically. The log includes the worker, current condition, saved counts, pending work, estimated time, peak allocation and solver retries. On each minute with new records, a verified rolling resume ZIP replaces the prior one. The launcher replaces it with the final export after validation. A hard loss of the VM may prevent accessing files that were only saved there.

Expect `COMPLETE` for a full experiment and `COMPLETE_PART` for an individual part. For a verified `PARTIAL`, attach the original private dataset and the corresponding resume archive in a fresh session. Use the exact saved count with the same pinned notebook. A and B checkpoints are incompatible with ALL. Keep failure diagnostics and do not concatenate checkpoints.
