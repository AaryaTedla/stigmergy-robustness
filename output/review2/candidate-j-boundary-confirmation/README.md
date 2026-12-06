# Candidate J boundary-action confirmation

**The boundary-action mask fell short of clean confirmation.**

Each sampled policy cell contains 24 episodes. The random reference samples only boundary-legal moves using the same layouts and action seeds.

| Seed | Full control | Full boundary | Masked control | Masked boundary | Full gain | Full boundary pickups |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 107 | 0.00 | 74.83 | 53.08 | 71.92 | +74.83 | 24/24 |
| 117 | 87.67 | 62.25 | 32.38 | 59.00 | -25.42 | 20/24 |
| 127 | 0.00 | 0.00 | 54.58 | 83.38 | +0.00 | 8/24 |
| 137 | 85.29 | 71.21 | 85.04 | 86.58 | -14.08 | 20/24 |
| 147 | 66.50 | 99.96 | 75.96 | 84.54 | +33.46 | 24/24 |

The paired mean delivery gain was **+13.76** with an exploratory 95% interval of **[-21.12, +48.99]**. **2/5** training seeds improved. Boundary-legal random averaged **2.42** deliveries.

- Repeatable delivery gain **fell short**.
- Pickup reach for every seed **fell short**.
- Full above masked for every seed **fell short**.
- Full above random for every seed **fell short**.

## Deterministic diagnostics

| Seed | Full control | Full boundary | Masked control | Masked boundary |
| ---: | ---: | ---: | ---: | ---: |
| 107 | 0.00 | 69.38 | 13.50 | 68.88 |
| 117 | 87.12 | 62.50 | 0.00 | 44.00 |
| 127 | 0.00 | 0.00 | 56.38 | 62.75 |
| 137 | 61.62 | 42.75 | 81.62 | 86.00 |
| 147 | 75.00 | 100.00 | 63.00 | 85.50 |

## Verification and reproduction

Verified all 20 checkpoint roundtrips and identical initialization across each seed, 480 sampled and 160 deterministic policy episodes, and 24 sampled random episodes. The 12 final layouts remain reserved. Dataset collection still requires the separate delivery-harm result and validated exposure labels.

[Frozen protocol](protocol.json) · [Episode scores](episodes.csv) · [Summary and checkpoint hashes](summary.json)

Use the pinned CPU stack with the optional `sb3-contrib==2.7.1` package and a fresh directory.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=artifacts/candidate-j-boundary-confirmation-repeat
SCREEN=artifacts/candidate-j-boundary-screen-20261206
SCREEN_RESULT=output/review2/candidate-j-boundary-screen/summary.json
python scripts/candidate_j_boundary_confirmation.py freeze "$RUN" --screen-run "$SCREEN" --screen-result "$SCREEN_RESULT"
python scripts/candidate_j_boundary_confirmation.py train "$RUN"
python scripts/candidate_j_boundary_confirmation.py score "$RUN"
python scripts/analyze_candidate_j_boundary_confirmation.py "$RUN" output/review2/candidate-j-boundary-confirmation-repeat
```
