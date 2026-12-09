# Candidate J independent direct-pickup confirmation

[Decision 0049](../../../docs/decisions/0049-candidate-j-direct-pickup-confirmation.md)
froze the exact [direct-pickup candidate](../candidate-j-direct-pickup/README.md),
the three-move escape and undefended PPO before scoring. Five new
full-input policies trained with the existing mixed curriculum for
500,224 agent transitions each. The panel contains eight unused
adjacent food-pair layouts at nest distances 10 and 11, with three
action seeds per layout. All 120 families include clean, disabled
and perturbed episodes under all three controllers.

The eight layouts have distinct physical food pairs and were held
out of training. The selection excludes the original 72-layout
inventory and both previous shorter-route panels. These are
shorter-route development cases. The fixed development benchmark
and archived training and controller settings anchor the comparison.

## Results

Direct pickup again had a positive mean recovery and a small clean
cost. Its paired interval crossed zero on the new panel, so the
independent confirmation fell short of the frozen recovery gate.
The three-move escape also fell short. The additional benefit from
direct pickup over escape remained uncertain.

| Controller | Mean honest deliveries under perturbation | Mean honest deliveries on clean runs | Cases with an honest pickup out of 120 | Honest repeat pickups under perturbation | Agent-episodes with two or more honest deliveries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Undefended PPO | 37.50 | 70.97 | 88 | 4,286 | 196 |
| Three-move escape | 49.63 | 70.37 | 104 | 5,705 | 264 |
| Direct pickup with escape | 50.47 | 70.52 | 105 | 5,796 | 267 |

A repeat pickup is a pickup by an agent that already picked up once in
that episode. Counts of agent-episodes with two or more deliveries
require actual returns to the nest under perturbation.

| Paired comparison | Mean honest deliveries recovered | 95% crossed-bootstrap interval | Improved seeds | Mean honest clean cost |
| --- | ---: | --- | ---: | ---: |
| Escape vs. undefended PPO | +12.13 | [−8.90, +31.45] | 4/5 | 0.60 |
| Direct pickup vs. undefended PPO | +12.97 | [−8.28, +31.87] | 4/5 | 0.45 |
| Direct pickup vs. escape | +0.83 | [−2.13, +4.73] | 2/5 | −0.15 |

Direct pickup improved 56 cases, tied 39 and made 25 worse versus
undefended PPO. It added 91 repeat pickups versus escape under the
fixed perturbation and 18 in the clean runs. The undefended control
lost 33.47 mean honest deliveries (95% interval [16.75, 48.38]), with
89 of 120 families harmed. There was measurable loss to recover in
these development cases. The per-seed recovery remained uneven.

| Training seed | Escape recovery vs. undefended | Direct-pickup recovery vs. undefended | Direct-pickup recovery vs. escape | Direct-pickup clean cost vs. undefended |
| ---: | ---: | ---: | ---: | ---: |
| 407 | +20.75 | +20.75 | 0.00 | −0.13 |
| 417 | +33.79 | +33.13 | −0.67 | −0.25 |
| 427 | −23.33 | −23.75 | −0.42 | +2.67 |
| 437 | +28.42 | +30.42 | +2.00 | −0.21 |
| 447 | +1.04 | +4.29 | +3.25 | +0.17 |

## Next decision

Keep direct pickup frozen as a development candidate. Audit seed 427's
repeat trips using all 24 existing matched cases. Start the trace at the
first differing override, then follow the next food sighting, pickup
and return. Include tied and improved cases in the audit. Direct pickup
and undefended PPO each had 19 cases with an honest pickup, but the
direct-pickup runs had 568 fewer repeat pickups and 570 fewer honest
deliveries across the seed. Cases `32000/1013` and `32000/3013` had the
largest reductions under direct pickup. The similar loss under escape
makes the shared escape branch the first place to check. The counts
locate the loss in repeat retrieval, while the action traces are needed
to establish which decisions contributed.

Keep the full labelled dataset and final evaluation pending. This
confirmation used one fixed perturbation and new maps in the same
shorter-route range. The reserved layouts and scenario were untouched.

## Verification

The pinned Python 3.12 suite passed **247 tests**. All five trained
checkpoints round-tripped at 500,224 agent transitions. Their file and
parameter fingerprints matched at scoring. All 1,080 episode keys,
360 paired contrasts, matched clean/disabled trajectory hashes and
honest pickup/delivery totals were checked. An independent scoring
run reproduced all 45 rows from five matched families, including the
trajectory fingerprints. All eight physical layouts passed the
exclusion checks.

## Evidence and reproduction

- [Frozen training protocol](training-protocol.json) records the
  selected coordinates and source fingerprints.
- [Per-policy results](evidence/per-seed.csv) record clean delivery,
  honest retrieval under perturbation, repeat pickups and second
  deliveries. A second delivery is counted once per agent-episode.
- [Matched contrasts](evidence/contrasts.csv) record the candidate
  minus reference under perturbation. Clean cost is the reference
  minus candidate, so a negative cost is a clean improvement.
- [Summary](evidence/summary.json) records paired intervals and
  the existing gate. The [episode table](evidence/episodes.csv)
  carries outcome and trace hashes for each matched episode.

Use the [pinned CPU training stack](../../../requirements-training.lock)
from the repository root. The preceding
[alarm-gate](../candidate-j-alarm-gate-transfer/README.md),
[cooldown](../candidate-j-initial-cooldown/README.md), and
[fixed benchmark](../candidate-j-curriculum-benchmark/README.md)
work directories are required local inputs. The evidence includes
checkpoint fingerprints. Checkpoint files live in the local training
directory. Use a fresh evidence directory for each execution. Append
`--repeat` to the scoring command to check one family per policy.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PREVIOUS=artifacts/candidate-j-alarm-gate-transfer-20261207
COOLDOWN=artifacts/candidate-j-initial-cooldown-20261207
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
WORK=artifacts/candidate-j-pickup-confirmation-new
python scripts/candidate_j_pickup_confirmation_training.py "$PREVIOUS" "$COOLDOWN" "$WORK"
python scripts/candidate_j_pickup_confirmation.py "$PREVIOUS" "$COOLDOWN" "$WORK" "$BENCHMARK" "$WORK/evidence"
```
