# Candidate J multi-seed training-budget comparison

The results fall short of the preregistered standard for adopting 600k.

## Sampled actions

Full PPO gained **+4.58 deliveries** on average. The paired 95% bootstrap interval was **[-2.57, +15.76]**. **2/5** training seeds improved. Masked PPO changed by **+14.33**, and the full-minus-masked gap changed by **-9.75**.

| Seed | Full 300k | Full 600k | Masked 300k | Masked 600k | Full gain | Masked gain | 600k gap | Gap change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 57 | 97.78 | 94.47 | 49.50 | 55.47 | -3.31 | +5.97 | +39.00 | -9.28 |
| 67 | 0.00 | 0.00 | 22.17 | 39.81 | +0.00 | +17.64 | -39.81 | -17.64 |
| 77 | 0.00 | 0.00 | 62.14 | 51.86 | +0.00 | -10.28 | -51.86 | +10.28 |
| 87 | 94.00 | 98.22 | 35.50 | 81.50 | +4.22 | +46.00 | +16.72 | -41.78 |
| 97 | 78.03 | 100.00 | 58.69 | 71.00 | +21.97 | +12.31 | +29.00 | +9.67 |

Each cell averages 36 episodes. The improvement gate requires a mean gain of at least five deliveries, four or more positive training seeds and an interval wholly above zero. **Improvement gate failed.** **600k all-seed clean gate failed.**

Full-input seed 67 delivered zero at both budgets. First-pickup reach at 300k and 600k was 0/36 and 0/36, respectively.
Full-input seed 77 delivered zero at both budgets. First-pickup reach at 300k and 600k was 1/36 and 0/36, respectively.

## Deterministic actions

| Seed | Full 300k | Full 600k | Masked 300k | Masked 600k |
| ---: | ---: | ---: | ---: | ---: |
| 57 | 41.67 | 33.33 | 66.67 | 66.67 |
| 67 | 0.00 | 0.00 | 0.92 | 8.83 |
| 77 | 0.00 | 0.00 | 0.00 | 62.58 |
| 87 | 6.67 | 83.25 | 0.00 | 66.00 |
| 97 | 46.00 | 66.67 | 0.00 | 66.67 |

Each deterministic cell averages one episode on each of the 12 layouts. The JSON summary includes completion counts, milestone reach and median first-pickup and delivery times among episodes that reached each milestone.

## Verification and scope

Verified 20 checkpoint roundtrips, matching initial policy tensors within each seed, checkpoint hashes during evaluation, layout disjointness and 960 unique episode keys. The paired interval describes uncertainty across this development panel and the five policy seeds. The separate delivery-harm requirement for detector data remains pending. The final layouts stay reserved.

[Frozen protocol](protocol.json) · [Episode scores](episodes.csv) · [Summary and checkpoint hashes](summary.json) · [Decision 0022](../../../docs/decisions/0022-candidate-j-multi-seed-budget-comparison.md)

## Reproduce

The original local run is `artifacts/candidate-j-multiseed-budget-20261206`. Use the pinned CPU stack and choose a fresh run and report directory. If a worker fails, rerun the same stage against its existing run directory. Completed jobs are verified before reuse and a training retry gets a new attempt.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=artifacts/candidate-j-multiseed-budget-repeat
python scripts/candidate_j_multiseed_budget.py freeze "$RUN"
python scripts/candidate_j_multiseed_budget.py train "$RUN" --workers 4
python scripts/candidate_j_multiseed_budget.py score "$RUN" --workers 4
python scripts/analyze_candidate_j_multiseed_budget.py "$RUN" output/review2/candidate-j-multiseed-budget-repeat
```
