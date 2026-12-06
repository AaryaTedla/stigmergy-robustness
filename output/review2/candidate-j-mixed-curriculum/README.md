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
shorter layouts. On those same single-action keys the final snapshot
averaged 60.20 and 66.75 deliveries. The screen decision uses all
final evaluation keys.

Both original final PPO tensor fingerprints matched the archived
policies and 48 overlapping clean episode totals and lengths
reproduced. The four policy jobs reached 500,224 transitions each.
The 16 checkpoint roundtrips passed. A second scoring run reproduced
all 332 clean episode rows and the aggregate files byte for byte.
The pinned suite passed **222 tests**.

## Independent clean comparison

All five independently trained full-input policies passed the clean
gate on both development bands. They reached pickup in **218/220**
episodes and delivered in every episode with a pickup. Each beat its
separately trained masked counterpart on equal-band mean deliveries.

| Training seed | Full PPO | Masked PPO | Full gain |
| ---: | ---: | ---: | ---: |
| 257 | 100.00 | 72.86 | +27.14 |
| 267 | 81.86 | 45.15 | +36.71 |
| 277 | 99.35 | 42.53 | +56.82 |
| 287 | 96.83 | 36.85 | +59.98 |
| 297 | 96.85 | 45.63 | +51.22 |

The ten training jobs used 500,224 transitions each and passed all
40 checkpoint roundtrips. A second clean evaluation reproduced all
440 episode rows and the aggregates byte for byte. The comparison
covers fresh policy seeds on the two existing development bands.
The original two-seed screen's delivery safeguard result is
retained above.
[Independent decision](../../../docs/decisions/0037-candidate-j-mixed-clean-confirmation.md) ·
[Per-seed comparison](confirmation/per-seed.csv) ·
[Per-band metrics](confirmation/clean-summary.csv) ·
[Confirmation decision](confirmation/summary.json)

The clean confirmation advanced to the [persistent initial-search timeout comparison](../candidate-j-persistent-search-loop/README.md).

## Reproduce

Use the pinned CPU stack and the prior curriculum archives.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CURRICULUM=artifacts/candidate-j-curriculum-20261206
PREVIOUS=artifacts/candidate-j-timeout-confirmation-20261207
WORK=artifacts/candidate-j-mixed-curriculum-20261207
python scripts/candidate_j_mixed_curriculum.py screen "$CURRICULUM" "$PREVIOUS" "$WORK" "$WORK/screen"
python scripts/candidate_j_mixed_clean_confirmation.py "$WORK" "$WORK/screen" "$WORK/confirmation"
```

Choose a new result directory and add `--score-only` to repeat clean
evaluation from the four verified training jobs. The archived
protocol records the realized phase transitions, checkpoint hashes
and both evaluation panels.

## Existing label and leakage checks

The 1% residual-exposure fixture reproduced exposure onset at decision
1 and the first below-threshold crop at decision 114. The benign
fixtures reached saturation, congestion and depletion with zero
positive labels across 1,136 crops. Checking the 576 saved pilot
windows found zero train/validation layout or exact-window overlap.
The frozen strength baseline was also replayed on 60 archived clean
episodes at every decision. It alarmed on 110,812 of 177,027 clean
decisions, including all 15,763 legitimate saturation decisions.
The benign alarm counts reproduced for saturation, crowding and
depleted revisits. These checks reuse the existing label and detector
pilots. Full labelled collection remains pending.
[Label sanity results](label-sanity.json) ·
[Existing every-step alarms](../candidate-j-aligned-detector/alarm-strata.csv)

[Clean episode results](screen/episodes.csv) · [Per-band results](screen/clean-summary.csv) ·
[Training outcomes by phase](screen/training-phases.csv) ·
[Protocol](screen/protocol.json) · [Screen decision](screen/summary.json)
