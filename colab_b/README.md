# Package B on Colab

Use a private notebook and a private Drive folder. These launchers use a separate evaluation archive
and separate output paths from the E11 Kaggle controller. They never create or modify E11 checkpoints.

| Notebook | Pilot | Production cohort | Default targets |
|---|---|---|---|
| [E12](../notebook/Package_B_E12_Colab.ipynb) | Four reviewed HiDF pairs and one case per FF++ detector | 711 cases, 19 orderings per case | 3 h pilot, 8 h production per session |
| [E13](../notebook/Package_B_E13_Colab.ipynb) | Four reviewed HiDF pairs | 487 cases, four orderings with matched and alternate references | 1 h pilot, 8 h production per session |

The notebooks pin [the evaluation code](https://github.com/umardrazbhatti/DF-HIDF-V2/commit/7d8983411d7ae8651cb68b5229911d60b1feb621).
Both stages reuse the existing ROAD implementation and detector checks. The private input contains
precomputed float32 HiDF pairs, the reviewed crop, reference clips, the FF++ evaluation subset,
detector assets and a fixed manifest. The HiDF loader only reads prepared samples. Keep the archive
outside Git. Use the inputs only where the data agreements allow private research processing.

## Launch

1. Place the intact private archive at `My Drive/TRACE_B/inputs/trace-b-evaluation.zip`. Do not attach
   a previous stage's output or the original Kaggle archive. Allow at least 12 GiB free on the VM.
2. Upload one notebook to Colab. Check that sharing is restricted. Select a GPU and run all cells.
   Approve the Drive mount only after reviewing the pinned code. No GitHub credentials are needed.
   Temporary packages are installed on the VM. E12 fetches the public DeepfakeBench code and weights
   and verifies the recorded weight hashes. Internet and hardware availability are required.
3. The default mode is `pilot`. The optional `check` mode verifies inputs and saved records without GPU
   scoring. Check the output for `PILOT_PASS` and inspect the stage log and `pilot.json`. Each pilot
   case repeats the first ROAD ordering on both sides. Investigate historical differences above the
   study tolerance and any reported failures before continuing. No scientific summary is produced here.
4. Once the pilot has been reviewed, change `MODE` to `"production"` and run all cells. The tested
   cases are part of the fixed stage cohort. The same validated records are reused without changing
   any scores. If the code or input fingerprint changes, keep the previous results separate.
5. Confirm files are visible in Drive and disconnect when finished. Use a single active writer per
   stage. Use E12 and E13 concurrently only if resources permit. Respect [Colab resource limits](https://research.google.com/colaboratory/faq.html).

## Recovery and logs

Each stage writes under `My Drive/TRACE_B/runs/<stage>/`. Keep the entire directory. A new session
checks the latest snapshot and all additional case files before scheduling remaining work. The live
output shows case starts, order numbers, UTC heartbeats, retries, measured throughput, a provisional
stage ETA, allocated GPU memory and verified saves. In-flight cases can exceed the scheduling target.
A case interrupted before its save must be recomputed. The local VM and any incomplete transfers can
be lost if a session is disconnected abruptly.

| File | Purpose |
|---|---|
| `*.log` | Session transcript for the scoring cell |
| `cases/` | Individual validated records with digests |
| `status.json` | Saved counts, phase and session |
| `active.json` | Recent writer detection. After a hard stop check the old runtime and wait five minutes |
| `E12-resume.zip` or `E13-resume.zip` | Verified snapshot every ten cases and at normal or handled exit |
| `pilot.json` | Timing, memory, prediction, coverage and repeat checks |
| `summary.json` | Created only after the full stage is verified |

For `PARTIAL`, reconnect in the same mode. For `STOPPED`, preserve the log and snapshot, review the
first error and resolve its cause. Corrupt or mixed records must be investigated. Do not lower a
threshold, delete a record or change a case to force completion.

## Offline checks

Run `python -I -B colab_b/test_colab.py` and `python -I -B package_b/test_package.py` from the
repository root. These use synthetic data to check stage separation, validation, interruption,
restart, duplicate rejection, corruption handling and summary gating. Live GPU pilots remain
necessary for the chosen Colab environment.
