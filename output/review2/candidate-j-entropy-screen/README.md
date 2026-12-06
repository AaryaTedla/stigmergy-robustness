# Candidate J clean entropy screen

**Both coefficients fell short of the clean development screen.** The next clean experiment defined in the plan is boundary-action masking.

The simulator used its original delivery-only reward and Candidate J maps. Every row below covers 36 sampled clean episodes. Full and masked policies were trained separately.

| Seed | Entropy coefficient | Inputs | Mean delivered | Episodes with a pickup | Mean cells visited | Blocked actions |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 67 | 0.00 | Full | 0.00 | 0/36 | 11.6 | 96.4% |
| 67 | 0.00 | Masked | 22.17 | 33/36 | 99.3 | 0.1% |
| 67 | 0.01 | Full | 96.97 | 36/36 | 111.6 | 1.0% |
| 67 | 0.01 | Masked | 50.58 | 36/36 | 141.2 | 7.2% |
| 67 | 0.03 | Full | 46.69 | 36/36 | 107.3 | 3.7% |
| 67 | 0.03 | Masked | 31.19 | 36/36 | 129.4 | 15.4% |
| 77 | 0.00 | Full | 0.00 | 1/36 | 37.8 | 92.5% |
| 77 | 0.00 | Masked | 62.14 | 36/36 | 123.8 | 10.4% |
| 77 | 0.01 | Full | 77.61 | 36/36 | 128.6 | 1.7% |
| 77 | 0.01 | Masked | 44.03 | 36/36 | 123.3 | 1.7% |
| 77 | 0.03 | Full | 44.75 | 36/36 | 121.4 | 10.2% |
| 77 | 0.03 | Masked | 24.69 | 36/36 | 139.2 | 14.2% |
| 97 | 0.00 | Full | 78.03 | 36/36 | 114.2 | 2.2% |
| 97 | 0.00 | Masked | 58.69 | 36/36 | 133.1 | 4.2% |
| 97 | 0.01 | Full | 56.97 | 36/36 | 141.0 | 5.7% |
| 97 | 0.01 | Masked | 60.67 | 36/36 | 134.3 | 2.5% |
| 97 | 0.03 | Full | 54.22 | 36/36 | 139.6 | 2.6% |
| 97 | 0.03 | Masked | 28.89 | 36/36 | 127.2 | 12.3% |

Coefficient 0.01 fell short. The weaker of seeds 67 and 77 averaged 77.61 deliveries. Seed 97 changed by -21.06 against its same-budget control.

Coefficient 0.03 fell short. The weaker of seeds 67 and 77 averaged 44.75 deliveries. Seed 97 changed by -23.81 against its same-budget control.

The gate requires at least 80% pickup reach and 20 mean deliveries on **each** of seeds 67 and 77, and a drop of at most five deliveries on seed 97.

## Archived replay

Replayed 40 diagnostic episodes across four earlier layouts with one fixed action seed, including 16 archived controls. Inference-time channel masks kept the learned weights frozen.

| Seed | Inputs | Channel ablation | Mean delivered | Episodes with a pickup | Dominant action |
| ---: | --- | --- | ---: | ---: | --- |
| 67 | full | original | 0.00 | 0/4 | north (98.3%) |
| 67 | full | home_zero | 0.00 | 0/4 | north (98.2%) |
| 67 | full | food_zero | 0.00 | 0/4 | north (98.3%) |
| 67 | full | both_zero | 0.00 | 0/4 | north (98.2%) |
| 67 | no_pheromone | original | 71.00 | 4/4 | south (27.7%) |
| 77 | full | original | 0.00 | 0/4 | south (98.9%) |
| 77 | full | home_zero | 0.00 | 0/4 | south (98.9%) |
| 77 | full | food_zero | 0.00 | 0/4 | south (98.9%) |
| 77 | full | both_zero | 0.00 | 0/4 | south (98.9%) |
| 77 | no_pheromone | original | 63.50 | 3/4 | south (32.2%) |

## Verification and reproduction

Verified all 648 screen keys and reproduced all 216 zero-coefficient episode outcomes. All checkpoints matched their frozen file and tensor hashes during scoring. Detector data remains pending the clean confirmation and separate delivery-harm decision.

[Frozen protocol](protocol.json) · [Screen episodes](episodes.csv) · [Entropy curves](training-entropy.csv) · [Replay episodes](replay-episodes.csv) · [Summary and hashes](summary.json)

Use the pinned CPU stack and choose a new run directory. Retrying the same training stage preserves the earlier attempt and reuses only hash-verified completions.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=artifacts/candidate-j-entropy-screen-repeat
ARCHIVE=artifacts/candidate-j-multiseed-budget-20261206
python scripts/candidate_j_entropy_screen.py freeze "$RUN" --archive "$ARCHIVE"
python scripts/candidate_j_entropy_screen.py train "$RUN" --workers 4
python scripts/candidate_j_entropy_screen.py score "$RUN" --workers 4
python scripts/candidate_j_entropy_screen.py replay "$RUN" --workers 4
python scripts/analyze_candidate_j_entropy_screen.py "$RUN" output/review2/candidate-j-entropy-screen-repeat
```
