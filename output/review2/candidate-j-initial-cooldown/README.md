# Candidate J 32-decision initial-search cooldown

[Decision 0043](../../../docs/decisions/0043-candidate-j-initial-search-cooldown.md)
tests the follow-up from the [override audit](../candidate-j-override-audit/README.md).
The first redirect still uses the original strength alarm and persistent
revisit check. If an agent is still searching for its first pickup, the
next 32 decisions go to PPO. An override at decision `t` permits another
at `t+33` or later. After the agent's first observed pickup, the original
cooldown applies. All controller decisions use local information.

## Original cases for seeds 317 and 337

The pause cut honest initial-search overrides on the two seed-317
failure cases without restoring pickups or deliveries on either case.
Both used layout 30001. The first honest pickup was absent in the
1902 cooldown run and occurred at transition 32 in the 2902 run.

| Action seed | Undefended PPO delivered | Original gate delivered | 32-step gate delivered | Honest initial-search overrides, original → 32-step |
| --- | ---: | ---: | ---: | ---: |
| 1902 | 75 | 0 | 0 | 356 → 99 |
| 2902 | 74 | 1 | 1 | 238 → 66 |

| Policy seed | Undefended PPO delivered | Original gate delivered | 32-step gate delivered | 32-step mean recovery vs. PPO | 32-step mean clean cost vs. PPO |
| --- | ---: | ---: | ---: | ---: | ---: |
| 317 | 1,828 | 1,680 | 1,708 | −3.08 | +0.18 |
| 337 | 889 | 1,370 | 1,509 | +15.90 | +0.03 |

Each seed has 39 cases. Seed 317 gained 28 deliveries over the original
gate, all on shorter layouts. Seed 337 gained 139 over the original
gate, with 14 on distant and 125 on shorter layouts. Seed 337 reached
an honest pickup in 33 of 39 cases versus 31 with the original gate.
It recorded 141 additional repeat pickups and two more unfinished
trips. The two selected seed-317 failures persisted even with far
fewer redirects, so intervention spacing alone was insufficient in
those cases.

## Fresh seeds and layouts

Five new full-input PPO policies each trained for 500,224 agent
transitions with the mixed curriculum. Eight explicit adjacent food
pairs gave two layouts in each distance and orientation combination.
All five policies picked up and delivered food in all 24 undefended
clean runs per seed. The 120 matched cases use shorter food routes at
nest distances 10 and 11. This scope limits the transfer conclusion.

| Comparison | Mean honest recovery | Paired 95% interval | Mean honest clean cost | Seeds with positive mean recovery |
| --- | ---: | --- | ---: | ---: |
| Original gate vs. undefended PPO | +0.14 | [−2.68, +3.02] | −0.06 | 2/5 |
| 32-step gate vs. undefended PPO | +3.38 | [−1.14, +9.45] | −0.06 | 3/5 |
| 32-step gate vs. original gate | +3.23 | [−0.04, +8.74] | 0.00 | 5/5 |

| Training seed | Original recovery vs. PPO | 32-step recovery vs. PPO | 32-step clean cost vs. PPO |
| --- | ---: | ---: | ---: |
| 357 | −0.50 | +4.46 | +0.13 |
| 367 | +3.17 | +6.13 | −0.08 |
| 377 | +1.38 | +6.92 | −0.13 |
| 387 | −0.08 | 0.00 | +0.04 |
| 397 | −3.25 | −0.63 | −0.25 |

The cooldown passed the clean-cost limit and fell short of the
five-delivery target, four-seed requirement and interval criterion
against undefended PPO. It raised the mean relative to the original
gate for all five seeds. The paired interval for that difference
included zero. All 120 clean and all 120 injection-disabled
trajectories matched the original gate exactly.

The cooldown lowered honest initial-search overrides from 19,630 to
5,145 in the perturbed episodes. The number of cases with an honest
pickup rose from 78 to 84 and those with an honest delivery rose from
78 to 83. Undefended PPO lost 42.54 honest deliveries on average from
the fixed perturbation, with 98 of 120 cases harmed. The cooldown
remains a development candidate. Full labelled collection and the
reserved final evaluation remain pending.

## Verification

All 1,314 new episodes had unique frozen keys and complete matched
families. All 594 signed contrasts reconciled. Clean and disabled
records matched within each controller, and the actual minimum
initial-search override gap was 33 decisions on both panels.
All 20 new checkpoint snapshots passed reload and fingerprint checks.
The final checkpoint hashes held through scoring. The independent
diagnostic and fresh repeats matched all 12 original rows exactly.
The pinned Python 3.12 suite passed 233 tests.

## Evidence files

- The [diagnostic stage](diagnostic/summary.json) replays the new rule
  on all 78 original cases for seeds 317 and 337. Its
  [retrieval table](diagnostic/retrieval.csv) joins perturbation results
  and pickup counts to the earlier checked replay for each key.
- The [fresh stage](fresh/summary.json) contains the paired recovery
  and clean-cost comparisons on eight unseen physical layouts. The
  [episode table](fresh/episodes.csv) records the trace hash and
  milestones of each clean, injection-disabled and perturbed run.
  [Paired contrasts](fresh/contrasts.csv) record the signed differences
  for each policy, layout and action seed.
- The [frozen training protocol](training-protocol.json) identifies
  the eight food-pair layouts, training seeds, rollout budget and
  source fingerprints. A first pickup counts once per honest agent
  that picked up any food. Repeated pickups count subsequent units
  collected by that agent. Negative clean cost means a delivery gain.

## Reproduce

Use the pinned CPU stack from the repository root. The first command
trains or verifies the five declared policies. Use new directories
for evaluation and append `--repeat` to score just the first family
for an independent check.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PREVIOUS=artifacts/candidate-j-alarm-gate-transfer-20261207
BENCHMARK=artifacts/candidate-j-curriculum-benchmark-20261206
RUN=artifacts/candidate-j-initial-cooldown-new
python scripts/candidate_j_cooldown_training.py "$PREVIOUS" "$RUN"
python scripts/candidate_j_initial_cooldown.py diagnostic "$PREVIOUS" "$RUN" "$BENCHMARK" "$RUN/diagnostic"
python scripts/candidate_j_initial_cooldown.py fresh "$PREVIOUS" "$RUN" "$BENCHMARK" "$RUN/fresh"
```
