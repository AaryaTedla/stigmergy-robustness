# Candidate J labelled exposure pilot

**Decision. Begin full development dataset collection under the frozen
protocol.** The clean and delivery-harm gates passed in the earlier
curriculum and fixed benchmark. This pilot passed the separate label,
control and split checks. It used one frozen policy, one action seed and
four layouts. Detector training and held-out evaluation are later milestones.

## Frozen label and split

An eligible agent's label is positive if at least one cell in its current
3 × 3 food-pheromone view contains an attributed injected component of at
least **1% of the field cap**. Measure it before the current action. A
lingering trail retains a positive label while it stays above the cutoff.
The decay fixture was first exposed at decision 1 and first dropped below
the cutoff at decision 114. This label measures visible exposure. The
separate delivery metric measures harm.

The manifest assigns **48 physical layouts to training, 12 to validation
and 12 to reserved final evaluation**. Seed aliases and each matched
clean, injection-disabled and perturbed family share one assignment.
The pilot used training layouts 1132 and 1187 and validation layouts
1000 and 1001. Both partitions used the same frozen curriculum checkpoint
157 and sampled action seed 801. The six training traces came from the
accepted benchmark. The six validation traces used its unchanged profile.
Checkpoint bytes and parameters were unchanged during execution.
[Decision 0029](../../../docs/decisions/0029-candidate-j-labelled-pilot.md)

| Pilot partition | Physical layouts | Episodes | Windows | Positive | Negative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 2 | 6 | 288 | 78 | 210 |
| Validation | 2 | 6 | 288 | 88 | 200 |
| Total | 4 | 12 | 576 | 166 | 410 |

Each window contains eight consecutive pre-action frames from one of the
three eligible agents. Frames contain 58 observations and 12 history
features computed from observations through the current decision and the
agent's earlier actions. The target is the last frame's label. The pilot
uses the first 128 decisions of each verified complete episode.

## Verification

- All 12 episodes replayed with exact agreement on pre-action observations
  and delivery totals. All four clean/injection-disabled pairs had
  identical local-record hashes. Both controls had zero attributed source.
- The benign fixtures reached 0.98 normalized honest pheromone, maximum
  local occupancy and food depletion on each pilot layout. They produced
  **0 exposure labels across 1,136 crops**. These scripted checks measure
  label specificity. Measure detector false alarms once a detector exists.
- Zero physical layouts and zero exact input windows crossed the train and
  validation partitions. Zero training windows required exclusion. An
  independent check reconstructed all 576 tensors from observations and
  previous actions alone. No provenance, audit or outcome columns entered X.
- The pinned Python 3.12 CPU suite passed **205 tests**. A second complete
  execution reproduced every generated file byte for byte.

Full collection should cover the frozen policy panel and all designated
development layouts, with benign controls and coverage checks across
retrieval stages. Audit label prevalence and duplicate and split checks on
that collection before model fitting. Keep the final 12 layouts and withheld
configuration reserved for final evaluation.

## Files and reproduction

- Load `*-features.npz` with NumPy and `allow_pickle=False`. The only key,
  `X`, has shape `(288, 8, 70)` in each partition. The separate
  `*-labels.npy` is a binary uint8 vector in matching order.
- [Feature schema](feature-schema.json) and [window provenance](windows.csv)
  document feature order and each partition-local array row. Keep
  provenance out of the loader's input tensor.
- [Frozen layout groups](layout-groups.json), [trace audit](trace-audit.csv),
  [benign audit](benign-audit.csv) and [verification summary](summary.json)
  record the evidence separately. [Checksums](checksums.sha256) cover all
  generated files.

From the repository root in the pinned Python 3.12 environment, using the
original benchmark and checkpoint artifacts and fresh output directories:

```bash
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/candidate_j_labelled_pilot.py \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-labelled-pilot-repeat \
  artifacts/candidate-j-labelled-pilot-repeat-report

(cd artifacts/candidate-j-labelled-pilot-repeat-report && sha256sum -c checksums.sha256)
```
