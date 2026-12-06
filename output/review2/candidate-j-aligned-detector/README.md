# Candidate J motion-aligned detector pilot

**Neither new detector cleared the pilot gate.** Aligning successive
crops shows a small amount of information beyond visible strength. At
frozen thresholds the aligned model spent slightly less time in false
alarm but started more separate alarms and missed three exposure periods
that the strength baseline caught.

## What was tested

The comparison reuses 220 full archived episodes from Decision 0031.
Fitting uses 50 clean and 50 perturbed episodes from five curriculum
policies on five layouts. Validation uses 60 clean and 60 perturbed
episodes from five earlier policies on six different layouts. That
validation cohort was previously examined in Decision 0031 and tests
transfer across both layouts and policy training.

The alignment corrects for the agent's own move using its blocked flag
and the simulator's known evaporation rate. It compares only the cells
visible in both crops. The resulting positive residual measures local
reinforcement beyond passive decay. Both legitimate and misleading
deposits can create this residual. The progress model adds time since
pickup or delivery and episode-local revisits. Each model uses the same
regularized logistic fit. Thresholds use held-out predictions from
training-layout folds. The 1% pre-action source label and last-step
deposit visibility serve as audit evidence.
[Protocol decision](../../../docs/decisions/0032-candidate-j-motion-aligned-detector.md)

## Frozen thresholds at every decision

| Model | Exposure decision recall | Periods detected out of 1,585 | Clean alarm steps out of 177,027 | Clean alarm bursts per episode |
| --- | ---: | ---: | ---: | ---: |
| Fitted strength | 94.69% | 1,265 | 110,812 (62.60%) | 41.15 |
| Strength and aligned change | 94.75% | 1,262 | 110,374 (62.35%) | 43.65 |
| Strength, aligned change and progress | 96.02% | 1,298 | 112,132 (63.34%) | 47.93 |

All three met the training calibration targets. Aligned change saved
438 clean alarm steps and added 150 bursts across 60 clean episodes.
The progress model gained 54 periods and lost 21 relative to strength.
The median detection delay among detected periods was zero steps for
each model. The fitted strength model's decision recall ranged from
80.97% to 99.11% across validation policies.
[Comparison](comparison.csv) · [Per-policy scores](per-policy.csv)

At an exploratory 98% matched validation recall, aligned change saved
208 clean alarm steps and added 100 bursts. Both score thresholds
detected 1,403 periods in aggregate. Progress added 3,163 clean alarm
steps relative to strength. These thresholds describe the trade-off.
[Matched recall](matched-recall.csv)

## Equally strong trails and benign controls

Exact visible-strength matches had 18,697 effective decisions per
class after weighting each shared strength by the smaller class count.
Within those matches, the tie-adjusted probability of ranking an
exposed decision higher than a clean one was **50.0%, 53.9%, and 55.7%**
for strength, aligned change, and aligned change with progress. This is
modest ranking signal on the shared support. Every model still alarmed
on all 15,763 legitimate saturation decisions at its frozen threshold.
Among 98,406 exposed decisions with no fresh visible deposit on the
preceding transition, progress raised recall to 93.95% versus 91.93%
for strength. Deposits outside the crop do not enter that audit stratum.
[Exact-strength comparison](matched-strength.csv) · [Alarm strata](alarm-strata.csv)

## Scoring cadence

| Query every | Periods containing a query out of 1,585 | Periods detected by fitted strength | Median fitted-strength delay | Clean time in alarm with hold |
| ---: | ---: | ---: | ---: | ---: |
| 1 step | 1,585 | 1,265 | 0 steps | 62.60% |
| 2 steps | 1,430 | 1,153 | 1 step | 62.55% |
| 4 steps | 1,256 | 1,031 | 2 steps | 62.40% |
| 8 steps | 1,076 | 906 | 4 steps | 62.41% |

The fitted strength threshold stays fixed across cadences. A period
requires a queried alarm inside its true pre-action interval. A clean
alarm is held between queries when calculating duration and bursts.
The CSV also includes the fixed 1% visible-strength reference.
`decision_recall` divides queried true alarms by all exposed decisions,
and `queried_exposure_recall` conditions on the scoring schedule. The
largest cadence gain came from exposing short periods to a query.
[Cadence results](cadence.csv)

## Decision and reproduction

Keep trail strength as the detector comparison baseline and use every
decision to score future archived pilots. Neither candidate qualifies
for fresh confirmation under Decision 0032. Full labelled collection,
closed-loop mitigation and final evaluation remain pending.

Use the pinned CPU environment and choose a fresh output directory.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_aligned_detector.py \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-confirmation-20261206 \
  artifacts/candidate-j-aligned-detector-repeat
```

A second run reproduced all nine generated files and the checksum
manifest byte for byte. The original Decision 0031 numerical outputs
and episode provenance also reproduced. Its protocol recorded the new
runner fingerprint. The pinned suite passed **214 tests**.

[Episode provenance](episode-provenance.csv) · [Archive bindings](protocol.json) ·
[Frozen model parameters](frozen-models.json) · [Artifact checksums](checksums.sha256)
