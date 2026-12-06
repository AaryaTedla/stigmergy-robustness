# Candidate J exposure pilot dataset card

## Purpose and intended use

The pilot tests whether local observations and an agent's own history
can identify an operational definition of exposure in simulated
cooperative food retrieval. Suitable uses include verifying label timing,
testing model inputs and reproducing exploratory detector comparisons.
The grid simulator is a controlled research setting. The results cover
simulated behavior and the listed policies and layouts.

## Composition

| Partition | Physical seeds | Matched families | Episodes | Windows | Positive windows |
| --- | --- | ---: | ---: | ---: | ---: |
| Pilot train | 1132, 1187 | 2 | 6 | 288 | 78 |
| Pilot validation | 1000, 1001 | 2 | 6 | 288 | 88 |

Each family has clean, injection-disabled and perturbed episodes
with the same policy and action seed. Two of those records share an
identical local trajectory. After keeping one clean representative,
each partition has 192 windows. Train prevalence is 78/192 (40.6%)
and validation prevalence is 88/192 (45.8%). All positive anchors
belong to the perturbed episodes. The original clean and disabled
conditions have zero positives out of 96 windows each per partition.
The perturbed prevalence is 78/96 train and 88/96 validation.

The broader frozen manifest contains 48 train, 12 validation and 12
reserved final physical layouts. All aliases and matched trajectories
inherit the physical layout's assignment. These files contain the
four-layout pilot checked into the repository.
[Physical split](../candidate-j-labelled-pilot/layout-groups.json)

## Collection and labels

The source simulator snapshot is the Decision 0027 frozen benchmark.
The checked-in pilot artifacts are from `abb3f29`. The policy is the
full-input curriculum checkpoint from training seed 157, sampled
with action seed 801. Its file SHA-256 is
`859bef37258d974341d2adc442aae09ceb15171f8f7a994214bad8221a0b2f86`.
The parameter SHA-256 is
`101633a520802ccbdcf174704541d9ec9b6996a1c2e85ad09820934743a382eb`.
The benchmark records the simulator source hashes. The pilot manifest
records raw trace hashes and exact label and layout provenance.
[Simulator benchmark protocol](../candidate-j-curriculum-benchmark/protocol.json) ·
[Pilot integrity summary](../candidate-j-labelled-pilot/summary.json)

For each eligible honest agent, the positive target is
`max(current 3×3 injected food component / field cap) >= 0.01`.
Source attribution comes from the simulator before the action. It
counts residual trails while they remain above the cutoff. The
proportional attribution convention under field clipping is part of
the simulator. Exposure describes a visible source component. Honest
delivered food is the separate task outcome.

Each model array has eight decisions per window, 58 current local
observation values and 12 causal history values per decision. History
uses observations through that decision and actions already taken.
The label is for the window's final pre-action decision. The pilot
uses the first 128 decisions. The separate provenance and source
audits are for alignment and analysis.
[Feature schema](../candidate-j-labelled-pilot/feature-schema.json)

## Loading and reproducing

Use `load_pilot` in the comparison script. It checks SHA-256, column
order, shapes, data types, layout assignments and paired controls.
`inputs` is float32 with shape `(288, 8, 70)`. Targets are a
separate uint8 array. Keep the provenance list outside model inputs.
[Verified loader](../../../scripts/candidate_j_pilot_detectors.py)

```python
from pathlib import Path
from candidate_j_pilot_detectors import load_pilot

pilot = Path("output/review2/candidate-j-labelled-pilot")
inputs, targets, provenance = load_pilot(pilot, "validation")
```

From the repository root with the pinned Python CPU environment:

```bash
PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python scripts/candidate_j_pilot_detectors.py \
  output/review2/candidate-j-labelled-pilot /tmp/candidate-j-detector-repeat
```

The fixed visible-field rule scores 40.74% precision and 100% recall
on the original 288 validation windows. After retaining one control
representative, that rule scores 57.14% precision and 100% recall on
192 windows. Use the same denominator when comparing these scores.
[Baseline results](detector-comparison.csv)

## Limitations and reuse

The pilot contains one frozen checkpoint, one action seed, four maps,
and one perturbed configuration. Windows in an episode are correlated.
The validation pilot has been inspected during development. The
archived full-episode audit is descriptive, and the supplemental grid
test measures clean transfer. A paper release requires full policy
and layout coverage, stratified benign evaluation and separate final
evaluation. External redistribution terms remain pending an explicit
license decision by the project owners.
