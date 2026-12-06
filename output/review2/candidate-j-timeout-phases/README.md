# Candidate J timeout phases and alarm calibration

The [development protocol](../../../docs/decisions/0040-candidate-j-timeout-phase-and-alarm-calibration.md)
uses the 195 existing matched cases and frozen mixed-curriculum
checkpoints. The first variant can override only before an agent's
own first pickup. The second starts after its own first delivery.
The third requires the frozen local-strength alarm before the full
stricter timeout can override. All three retain carrying protection
and the one-move cooldown.

## Matched timeout results

| Controller | Mean honest recovery | Mean honest clean cost | Honest clean decisions overridden | Positive policy means |
| --- | ---: | ---: | ---: | ---: |
| Full stricter timeout | +4.95 | +0.10 | 1.37% | 4/5 |
| Before first pickup only | +3.71 | +0.55 | 0.22% | 4/5 |
| After first delivery only | +2.19 | +0.73 | 1.13% | 4/5 |
| Frozen strength alarm and full stricter timeout | +5.49 | −0.90 | 1.02% | 4/5 |

A negative clean cost means increased honest clean deliveries.
Before-pickup-only reached a first honest pickup in **164/195**
perturbed episodes, versus **131/195** after-delivery-only. Seed 277
gained **0.56** under after-delivery-only, versus **−3.69** under
before-pickup-only and **−5.28** under the full stricter rule.

The alarm-gated rule met the recovery magnitude, policy-count and
clean-cost targets. Its paired 95% recovery interval was **[−2.42,
+14.07]**, so it fell short of the uncertainty gate. Against the
full stricter timeout it gained **0.53** deliveries, with a paired
interval of **[−1.26, +2.59]**. The full stricter, ungated
reference remains the recorded baseline for this comparison.
[Matched contrasts](recovery/contrasts.csv) · [Recovery intervals](recovery/summary.json)

## Search and carry thresholds

| Every-step validation rule | Exposed decisions caught | Exposure periods caught | Clean alarm decisions | Clean bursts | Legitimate saturation alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen pooled strength | 141,591 | 1,265 | 110,812 | 2,469 | 15,763 |
| Thresholds fitted by search/carry phase | 141,591 | 1,265 | 110,811 | 2,470 | 15,763 |

The fitted search and carry cutoffs were **0.139078** and **0.139091**
on the strength model's probability scale. They were selected on
training-layout folds and then scored unchanged on validation.
The pair retained every exposure period caught by the pooled rule
and the same number of exposed decisions. It saved one clean alarm
decision, added one alarm burst and left saturation alarms unchanged.
The bounded retrospective search on validation selected the pooled
cutoff under the matched-coverage constraints. The phase thresholds
fell short of the gate.
[Coverage](alarm/coverage.csv) · [Benign strata](alarm/benign-strata.csv)

## Next decision

Freeze the alarm-gated rule as a candidate for an independent
development comparison with fresh policy seeds. Retain undefended
PPO and the full stricter rule as references. Focus on whether
benefit repeats across policies and the paired interval clears zero.
The phase-only results also motivate tracking protective costs
on repeated search for seeds that lose pickups.

For exposure detection, test a feature that describes how the
locally observed trail evolves several steps after accounting for
the agent's movement and recent progress. Compare its clean
saturation alarms and bursts at the frozen baseline's exposure
coverage. The two-cutoff experiment leaves the pooled strength
model in use as an audit baseline.

All **1,755** new episodes reconciled with matched controls and
checkpoint fingerprints. An independent **135-episode** phase shard
matched exactly. Both alarm executions reproduced their result
files byte for byte. The pinned suite passed **226 tests**.

## Reproduce

Use the pinned CPU environment and pick fresh report directories.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORK=artifacts/candidate-j-mixed-curriculum-20261207
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
ARCHIVE=artifacts/candidate-j-confirmation-20261206
RUN=artifacts/candidate-j-timeout-phases-repeat
python scripts/candidate_j_timeout_phases.py "$WORK" "$BENCHMARK" "$RUN/recovery"
python scripts/candidate_j_phase_alarm_calibration.py "$BENCHMARK" "$ARCHIVE" "$RUN/alarm"
```

Add `--repeat-seed 257 --repeat-band distant` to the first command
to verify those rows against an existing report. Full labelled
collection remains pending.
