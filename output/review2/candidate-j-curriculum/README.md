# Candidate J short-distance curriculum

**The curriculum passed the clean development gates.**

All policies used the same local boundary mask and delivery-only reward. The curriculum started with shorter routes and switched layouts between episodes. The 12 reserved layouts stayed outside the 5-layout distant development panel.

| Seed | Full direct | Full curriculum | Masked direct | Masked curriculum | Curriculum full pickups | Curriculum full return rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 157 | 88.95 | 85.50 | 79.95 | 77.50 | 20/20 | 100% |
| 167 | 88.35 | 99.15 | 87.45 | 64.10 | 20/20 | 100% |
| 177 | 74.85 | 99.15 | 82.55 | 86.70 | 20/20 | 100% |
| 187 | 79.60 | 100.00 | 79.35 | 84.35 | 20/20 | 100% |
| 197 | 91.15 | 99.90 | 88.05 | 73.25 | 20/20 | 100% |

Paired gain **+12.16** deliveries. Exploratory 95% interval **[+0.25, +30.36]**. **4/5** positive seeds. Boundary-legal random averaged **2.55** deliveries. The return rate is the share of pickup episodes with at least one delivery.

- Repeatable gain **passed**.
- Full above masked on every seed **passed**.
- Full above random on every seed **passed**.
- Pickup reach on every seed **passed**.
- Episode return on every seed **passed**.

## Dataset readiness

- **Existing benchmark**. Applied perturbation was present in 120 episodes and in 0 control episodes. On average 87.4% of local food-field observations changed. The earlier paired mean loss was 11.49, with median 1.50. The archived delivery-harm gate fell short.
- **Policy readiness**. Require a passing clean policy first. Verify the separate matched delivery-harm gate for the frozen policy using the existing benchmark protocol.
- **Label readiness**. The audit fixtures reproduced decision-time alignment and residual exposure. Benign food saturation, co-location and depletion left the audit exposure at zero in a scripted fixture. Validate these cases in the future label corpus, then group complete episode families by physical layout before creating windows. Keep the 70 declared local inputs separate from metadata and future outcomes.

Detector dataset readiness remains pending.

[Protocol](protocol.json) · [Evaluation episodes](episodes.csv) · [Training phases](training-episodes.csv) · [Summary](summary.json) · [Archived evidence audit](dataset-readiness.json)

## Reproduce

Use the pinned CPU stack with the optional `sb3-contrib==2.7.1` package.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=artifacts/candidate-j-curriculum-repeat
python scripts/candidate_j_curriculum.py freeze "$RUN"
python scripts/candidate_j_curriculum.py train "$RUN"
python scripts/candidate_j_curriculum.py score "$RUN"
python scripts/analyze_candidate_j_curriculum.py "$RUN" output/review2/candidate-j-curriculum-repeat
```
