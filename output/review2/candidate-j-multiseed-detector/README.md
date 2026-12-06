# Candidate J multi-seed detector pilot

**No detector met the false-alarm reduction gate at fixed exposure
coverage.** The simple visible-pheromone baseline had fewer false alarms
than the history models at every measured matched-recall point from
95% to 100%. History with extra weight on benign cases ranked exposures
well overall, but its high-recall operating point still fired frequently
on honest trails. This pilot leaves full dataset collection and learned
mitigation pending.

## What the pilot used

We replayed 220 saved episodes. Fitting used one clean control and one
perturbed episode per family across 50 families from five curriculum PPO
policies and five layouts. Validation used 60 clean and 60 perturbed
episodes from five independently trained, earlier PPO policies on six
different physical layouts. The two families of policies share the
simulator and fixed perturbation. They differ in training and the
curriculum policies use boundary-action masking. Results therefore
measure transfer across both policy cohort and geometry. The validated
injection-disabled twin is represented by its identical clean trajectory.
[Decision 0031](../../../docs/decisions/0031-candidate-j-multiseed-detector-pilot.md) ·
[Episode provenance](episode-provenance.csv)

The same 1% source label applies at decision time. We scored the three
eligible agents once every eight decisions for the full episode. The
validation panel contained 22,038 clean anchors and 18,627 exposed
anchors. Episode identity and simulator source labels served audit
and scoring. The detector itself used current observations and its
own causal history. The 12 reserved final layouts and the reserved
profile stay sealed.

## Fixed thresholds transferred from training

Each fitted threshold targeted at least 98% anchor recall and 95%
of observable periods on out-of-fold training predictions. One
observable period contains at least one scoring anchor. The table
uses different frozen thresholds for different models. The stricter
matched-recall comparison follows below.

| Model | Validation anchor recall | Clean false alarms out of 22,038 | Exposure periods detected out of 1,076 observable | Median delay among detected periods |
| --- | ---: | ---: | ---: | ---: |
| Fixed 1% visible pheromone | 100.00% | 15,384 | 1,076 | 3 steps |
| Fitted visible pheromone | 92.76% | 13,120 | 865 | 5 steps |
| Current observation | 96.09% | 16,537 | 916 | 4 steps |
| Observation and history | 95.72% | 15,322 | 923 | 4 steps |
| History with extra benign training weight | 95.46% | 15,021 | 924 | 4 steps |
| History with two-anchor confirmation | 99.37% | 21,858 | 1,037 | 3 steps |

Two-anchor confirmation fell short of the training period-recall target,
even at its most permissive admissible threshold. At their frozen
thresholds, benign weighting cut **301 false alarms** versus plain
history, from **69.5% to 68.2%** of clean anchors, with a 0.25 percentage
point decrease in exposure-anchor recall. It detected 924 observable
periods versus 923 for plain history. Compared with fitted visible
pheromone, weighted history detected 94 additional periods but missed
35 the strength baseline caught. Its 1,901 additional clean alarms
also failed the pilot gate. Weighted history had the strongest
average precision (90.20%) across thresholds. That ranking did not
translate into lower false alarms at high recall.
[Full comparison](comparison.csv)

The clean archive contained 1,961 saturated-trail anchors, 54
nest-crowding anchors and 192 depleted-patch revisits. Compared with
plain history, weighted history reduced alarm counts from 1,956 to
1,952, 38 to 33 and 186 to 178 respectively. Strong legitimate
pheromone remains difficult for this classifier. The smallest benign
stratum is crowding. Report these as descriptive counts with their
denominators. [Benign strata](benign-strata.csv) · [Per-policy scores](per-policy.csv)

## Matched recall and the sampling limit

The exploratory validation curves answer how many clean alarms each
model would raise at a common anchor recall. These curves describe the
trade-off and do not set deployment thresholds.

| Target anchor recall | Fitted visible pheromone clean alarms | Weighted-history clean alarms | Difference |
| --- | ---: | ---: | ---: |
| 95% | 13,981 | 14,572 | +591 |
| 98% | 15,023 | 17,228 | +2,205 |
| 99% | 15,211 | 18,734 | +3,523 |
| 100% | 15,382 | 22,014 | +6,632 |

There were **1,585** distinct exposure periods. **509** fell entirely
between the eight-step anchors, so even a perfect anchor classifier
could observe only 1,076 periods. This is a limit of the scoring
schedule. Also, recall on the fitted visible-pheromone baseline
varied from 74.36% on policy seed 47 to 98.71% on seed 7. Report both
period detection and per-policy performance when assessing generalization.
[Matched-recall curves](matched-recall.csv)

## Reproduce

Use the pinned CPU environment and the two local archives.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_multiseed_detector.py \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-confirmation-20261206 \
  artifacts/candidate-j-multiseed-detector-repeat
```

The seven generated files and checksum manifest reproduced byte for
byte on a second run of the final implementation. The pinned CPU suite
passed 207 tests. [Artifact checksums](checksums.sha256)
