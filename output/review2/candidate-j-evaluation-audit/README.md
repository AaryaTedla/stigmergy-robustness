# Candidate J detector pilot and retrieval audit

**Keep 12×12 as the primary grid and use the existing fixed perturbation
as the development benchmark.** The evidence supports a measurable
retrieval effect, with substantial variation by layout. The pilot
detectors are still too noisy to select a mitigation rule. The next
decision is whether a small, validation-calibrated detector can reduce
false alarms on legitimate trails while catching exposure periods
quickly enough to intervene.

## 1. Local feature comparison

Train-only two-layout out-of-fold predictions set each logistic threshold.
The final fits use both training layouts. The headline validation results
retain one of each byte-identical clean/disabled pair. This leaves
192 windows across two families, with 88 positive anchors (45.83%).

| Local inputs | Average precision | Precision | Recall | Clean alarms per episode in first 128 decisions |
| --- | ---: | ---: | ---: | ---: |
| Fixed 1% total food-field rule | 91.55% | 57.14% | 100.00% | 31.0 |
| Fitted maximum food-field value | 91.55% | 63.16% | 95.45% | 24.5 |
| Current 58-value observation | 90.77% | 64.12% | 95.45% | 23.0 |
| Observation plus 12 history values | 92.53% | 65.35% | 94.32% | 21.5 |

Average precision ranks the continuous scores, including the raw total
food-field maximum for the fixed rule. Precision and recall use each
model's declared alarm threshold.

History reduced alarms modestly and missed one additional exposed anchor
compared with the fitted strength-only model. The observation-only model
had higher F1 on map 1000. These scores reflect one policy seed and the
class prevalence of this pilot. [Pooled results](detector-comparison.csv) ·
[Map-level results](detector-per-layout.csv) · [Frozen models](models.json)

## 2. Where retrieval changes

The audit replayed 306 archived episodes, including 300 benchmark and six
pilot validation episodes. All trace hashes, pre-action observations,
exposure counts and delivery totals agreed. Those are 102 matched
families and 204 distinct local trajectory hashes. All 100 signed
benchmark differences reproduced.

| Benchmark layout | Mean honest units lost | Harmed out of 20 | Enabled cases reaching 50 team deliveries | Disabled cases reaching 100 | Enabled cases reaching 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1132 | 8.80 | 10 | 19 | 20 | 10 |
| 1187 | 33.70 | 16 | 9 | 12 | 5 |
| 1188 | 36.10 | 14 | 9 | 14 | 7 |
| 1296 | 2.70 | 8 | 20 | 20 | 13 |
| 1329 | 28.85 | 14 | 11 | 16 | 8 |
| All | 22.03 | 62/100 | 68/100 | 82/100 | 43/100 |

All 100 disabled episodes reached 50. Among the 89 pairs with an honest
pickup in both conditions, the median first pickup was one step earlier
with injection enabled. Among the 88 pairs with a first honest delivery
in both conditions, the median first delivery was also one step earlier.
The overall milestone misses matter more than the small differences among
jointly successful episodes. Mean duration among completed honest trips
rose from 17.82 to 19.42 steps. Unfinished honest trips rose from 16 to 35.
The 62 harmed pairs reached 50 in 30 enabled versus 62 disabled episodes.
All 32 tied cases reached 50 in both. These comparisons locate the
observed losses in sustained retrieval and missed milestones. Layout,
policy and trajectory differences remain plausible explanations.

The 297,658 positive benchmark decisions formed 829 distinct exposure
periods. Their mean observed duration was 359.1 steps, and 285 periods
were still positive at the episode boundary. The fraction of honest
pre-action views exposed was 93.2% before a first pickup, 97.5% while
carrying and 97.9% in later search. This coverage supports a fixed stress
test. Future validation needs enough transitions into and out of exposure
to test detection under less persistent local signals. Earlier weak and
negative settings remain part of the research record.
[Stage and outcome summaries](archive-stage-summary.csv) ·
[Matched milestone rows](archive-matched.csv) ·
[Earlier benchmark evidence](../candidate-j-confirmation/README.md)

## 3. False alarms in ordinary clean PPO trajectories

Scoring once every eight steps across the two complete pilot validation
clean episodes yielded 687 honest agent decisions. The history model
improved on the fitted strength-only model in the aggregate. It still
flagged 331 of 687 clean anchors.

| Ordinary validation clean stratum | Anchors | Strength alarms | History alarms |
| --- | ---: | ---: | ---: |
| All eligible clean anchors | 687 | 425 (61.9%) | 331 (48.2%) |
| Legitimate trail saturation | 2 | 2 (100%) | 2 (100%) |
| Nest crowding | 7 | 1 (14.3%) | 1 (14.3%) |
| Revisit to a depleted food patch | 14 | 14 (100%) | 11 (78.6%) |

The strata can overlap. The rare validation strata have small
denominators. In a broader descriptive scan of 100 archived clean
episodes on development maps, the history model flagged 967/1,030
saturated-trail anchors and 378/459 depleted-patch revisits. The pilot
also had 35 exposure periods across the two perturbed validation
episodes. Strength detected 24 and history detected 23, each with a
median delay of six steps among detected periods. Both are too noisy
to justify using an alarm as a direct intervention trigger.
[Benign breakdown](benign-alarms-summary.csv) ·
[Exposure period detection](pilot-exposure-period-detection.csv)

## 4. Clean 16×16 transfer

The five original checkpoints ran on four preselected 16×16 physical
layouts with two sampled action seeds each. All 40 episodes picked up
and returned some food. Mean team deliveries were 74.53, ten finished
all 100 units and 30 reached the deadline. The previously recorded
12×12 clean curriculum panel averaged 96.74 on different layouts.
At 16×16 the two near layouts completed in 10/20 runs and the two
far layouts in 0/20. Grid extent, travel distance and density changed
together, so the comparison describes transfer to the new conditions.
The 12×12 grid remains the primary environment.
[Transfer geometry](size-transfer-protocol.json) ·
[Transfer scores](size-transfer-episodes.csv)

## Paper preparation and reproduction

The protocol fixes the primary comparison, grouped split, reporting
units and proposed evidence for defense. The dataset card records
the pilot's schema and reuse status. Before a full collection, use
the archived development evidence to check a small false-alarm-focused
pilot with broader benign strata and multiple policy seeds. Keep the
current observation and strength baselines as references. Score alarm
delay and missed short periods alongside precision. The final layouts
and reserved profile remain sealed.
[Paper evaluation protocol](../../../docs/CANDIDATE_J_EVALUATION_PROTOCOL.md) ·
[Dataset card and loader](DATASET_CARD.md)

From the repository root in the pinned Python 3.12 CPU environment,
use the original Decision 0027 and Decision 0029 artifacts.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BENCH=artifacts/candidate-j-curriculum-benchmark-20261206
VALIDATION=artifacts/candidate-j-labelled-pilot-20261206
OUT=artifacts/candidate-j-evaluation-audit-repeat
python scripts/candidate_j_pilot_detectors.py output/review2/candidate-j-labelled-pilot "$OUT"
python scripts/candidate_j_archive_audit.py "$BENCH" "$VALIDATION" "$OUT"
python scripts/candidate_j_size_transfer.py "$BENCH" "$OUT"
```

A second complete run reproduced all 14 numerical artifacts byte for byte.
The pinned Python 3.12 test suite passed 205 tests. Run
`sha256sum -c checksums.sha256` from this report directory to verify the
published numerical artifacts.
