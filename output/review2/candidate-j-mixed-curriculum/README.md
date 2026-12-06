# Candidate J mixed late-stage curriculum screen

[Decision 0036](../../../docs/decisions/0036-candidate-j-mixed-curriculum-screen.md)
compares the original and mixed curricula for seeds 207 and 217.
The mixed schedule uses the existing training-only medium panel for
one out of four late-stage episode resets and cycles through the
original training maps on the other three. Every checkpoint uses the
same grid, PPO configuration, local boundary mask and delivery reward.
The score panels are the 20 existing distant cases and 24 shorter
cases. Both are physically disjoint from the training layouts.

## Screen results

| Seed and schedule | Distant pickups and returns | Distant mean deliveries | Shorter pickups and returns | Shorter mean deliveries |
| --- | ---: | ---: | ---: | ---: |
| 207 original | 0/20 | 0.00 | 0/24 | 0.00 |
| 207 mixed | 20/20 | 96.95 | 24/24 | 88.67 |
| 217 original | 20/20 | 98.65 | 24/24 | 98.88 |
| 217 mixed | 17/20 | 53.55 | 22/24 | 73.00 |

Every episode that reached a pickup also reached a delivery. During
training, seed 207 went from 0/67 original target episodes with pickups
to 54/60 with the mixed schedule. Its final pre-pickup nest occupancy
fell to 2.48% on distant layouts and 1.52% on shorter layouts.

Seed 217 met the requested 80% pickup and conditional return
thresholds in both bands. Its delivery cost was 45.10 distant and
25.88 shorter deliveries, exceeding the screen's five-unit safeguard.
The four-job screen therefore fell short of its full advancement
gate. The separately recorded [independent clean comparison](../../../docs/decisions/0037-candidate-j-mixed-clean-confirmation.md)
addresses whether pickup reach and a pheromone benefit hold across
fresh seeds under the user's requested clean criteria.

The early target snapshot for mixed seed 217 averaged 100.00
deliveries across five distant layouts and 94.25 across eight
shorter layouts. The final checkpoint regressed on the full panel.
Snapshot diagnostics use one action seed per layout. The screen
decision uses all final evaluation keys.

Both original final PPO tensor fingerprints matched the archived
policies and 48 overlapping clean episode totals and lengths
reproduced. The four policy jobs reached 500,224 transitions each.
The 16 checkpoint roundtrips passed. A second scoring run reproduced
all 332 clean episode rows and the aggregate files byte for byte.
The pinned suite passed **222 tests**.

## Reproduce

Use the pinned CPU stack and the prior curriculum archives.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CURRICULUM=artifacts/candidate-j-curriculum-20261206
PREVIOUS=artifacts/candidate-j-timeout-confirmation-20261207
WORK=artifacts/candidate-j-mixed-curriculum-20261207
python scripts/candidate_j_mixed_curriculum.py screen "$CURRICULUM" "$PREVIOUS" "$WORK" "$WORK/screen"
```

Choose a new result directory and add `--score-only` to repeat clean
evaluation from the four verified training jobs. The archived
protocol records the realized phase transitions, checkpoint hashes
and both evaluation panels.

[Clean episode results](screen/episodes.csv) · [Per-band results](screen/clean-summary.csv) ·
[Training outcomes by phase](screen/training-phases.csv) ·
[Protocol](screen/protocol.json) · [Screen decision](screen/summary.json)
