# Candidate J alarm-gate transfer and multi-step trail study

[Decision 0041](../../../docs/decisions/0041-candidate-j-alarm-gate-and-multistep-trails.md)
froze two development checks. The timeout check changes the five PPO
training seeds and repeats the earlier development layouts and action
seeds. The trail check compares local features on the existing detector
archives. Full labelled collection and the reserved final evaluation
remain pending.

## Frozen alarm gate on five fresh PPO seeds

Seeds 307, 317, 327, 337 and 347 each trained for 500,224 agent
transitions under the original mixed curriculum. On undefended clean
episodes, all five policies picked up and returned food in every case.
Clean mean team deliveries ranged from 87.60 to 100 across seed and
layout-band pairs. The [clean summary](recovery/clean.csv) retains the
full breakdown.

Each new policy ran all 13 development layouts with three action seeds
per layout. The 195 matched families each contain clean, disabled and
perturbed episodes under all three controllers, for 1,755 episodes.
Undefended honest-delivery loss averaged 30.85 with a paired 95%
interval of [13.81, 48.58]. There were 118 harmed, 41 tied and 36
improved undefended cases. The median loss was 20.

| Comparison | Mean honest recovery | Paired 95% interval | Mean honest clean cost | Seeds with positive recovery |
| --- | ---: | --- | ---: | ---: |
| Stricter timeout vs. undefended PPO | +1.22 | [−6.49, +8.97] | −0.37 | 2/5 |
| Frozen alarm-gated timeout vs. undefended PPO | +2.65 | [−4.02, +9.69] | −0.03 | 4/5 |
| Frozen alarm-gated timeout vs. stricter timeout | +1.43 | [−0.56, +5.11] | +0.34 | 2/5 |

Recovery measures additional honest deliveries in perturbed episodes.
Positive clean cost measures clean deliveries lost relative to the
comparison controller. The alarm gate overrode 0.70% of honest clean
decisions, compared with 0.81% for stricter timeout. Neither controller
reached five mean deliveries recovered or an interval above zero.

| Training seed | Stricter recovery vs. undefended | Alarm-gated recovery vs. undefended |
| --- | ---: | ---: |
| 307 | −4.26 | +1.79 |
| 317 | −3.79 | −3.79 |
| 327 | −1.15 | +0.74 |
| 337 | +12.41 | +12.33 |
| 347 | +2.90 | +2.18 |

The alarm gate improved the recorded mean on both distance bands
relative to stricter timeout. Its mean recovery versus undefended was
+4.49 on distant layouts and +1.50 on shorter layouts. Seed 337 supplied
481 of the 517 net recovered deliveries. The observed mean is sensitive
to that policy. The earlier +5.49 result on the previous five policies
also had an interval spanning zero. The rule falls short as a defense
to advance on the current evidence.
[Episodes](recovery/episodes.csv) · [Matched contrasts](recovery/contrasts.csv)
· [Crossed-bootstrap results](recovery/summary.json)

## Multi-step changes at matched exposure coverage

At each decision, the agent can align the valid cells in its current
3×3 food-pheromone patch with cells it saw one, two, four or eight steps
earlier. Its own executed moves and blocked flags determine alignment.
The positive change is the current reading minus the older reading
adjusted for passive decay. The candidate score uses these residuals
with current strength and the agent's own progress. Archived simulator
attribution defines the exposure labels for scoring.

The pooled strength model and one-step feature implementation matched
their earlier model artifacts. Thresholds for both feature candidates
were selected on layout-blocked fit folds across 100 archived episodes.
The fixed thresholds were applied to 120 separate validation episodes.
The validation cohort contains 149,536 exposed decisions, 1,585
exposure periods and 177,027 clean decisions.

| Validation rule | Exposed decisions caught | Periods caught | Baseline periods lost | Clean alarm decisions | Clean bursts | Legitimate saturation alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen pooled strength | 141,591 | 1,265 | 0 | 110,812 | 2,469 | 15,763 |
| One-step change and progress | 147,473 | 1,450 | 1 | 127,719 | 2,029 | 15,763 |
| Multi-step change and progress | 148,009 | 1,474 | 5 | 130,032 | 2,137 | 15,763 |
| Multi-step at retrospective matched coverage | 149,317 | 1,573 | 0 | 160,513 | 1,161 | 15,763 |

The fixed multi-step rule caught 98.98% of exposed decisions versus
94.69% for pooled strength. It alarmed on 73.45% of clean decisions
versus 62.60% for strength and missed five of the baseline's specific
exposure periods. Lowering the threshold until it retained every
baseline period produced 49,701 additional clean alarm decisions
and still flagged all 15,763 legitimate saturation decisions. The
retrospective threshold uses the labelled validation cohort and is a
diagnostic. Both candidates missed the frozen validation gate. A burst
is a contiguous run of alarms, so a longer alarm can raise the number
of alarmed decisions while reducing the burst count.
[Coverage](multistep/coverage.csv) · [Benign strata](multistep/benign-strata.csv)

## Verification and remaining work

All 20 checkpoint snapshots passed load and hash checks. All 1,755
episode keys were unique and all 585 contrasts reconciled with both
delivery totals. Clean and disabled trajectories matched within each
controller, each matched family used the same audit subset, and the
five evaluated checkpoint hashes were fixed. An independently replayed
135-episode shard matched exactly. A second execution of the trail
study reproduced all evidence files byte for byte. The pinned Python
3.12 suite passed 229 tests.

The next narrow diagnostic is to inspect seed 317's first and repeated
pickups around the existing overrides, alongside seed 337. For the
alarm, compare local histories from legitimate saturation and exposure
at comparable trail strength before choosing any new features or
thresholds. Full labelled collection remains pending.

## Reproduce

Use the pinned CPU stack and a fresh output root. The commands reuse
the prior local training protocol, the fixed development benchmark
archive and the existing detector archives. The five new checkpoints
are stored in the local experiment work directory. The committed
evidence contains their fingerprints and per-episode summaries.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PREVIOUS=artifacts/candidate-j-mixed-curriculum-20261207
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
ARCHIVE=artifacts/candidate-j-confirmation-20261206
RUN=artifacts/candidate-j-alarm-gate-transfer-repeat
python scripts/candidate_j_alarm_gate_fresh_training.py "$PREVIOUS" "$RUN"
python scripts/candidate_j_alarm_gate_transfer.py "$PREVIOUS" "$RUN" "$BENCHMARK" "$RUN/recovery"
python scripts/candidate_j_multistep_trail_calibration.py "$BENCHMARK" "$ARCHIVE" "$RUN/multistep"
```

Repeat the transfer command with `--repeat-seed 307 --repeat-band distant`
to check the corresponding 135 episode rows against the saved output.
