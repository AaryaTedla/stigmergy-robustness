# Candidate J three-move local search escape

[Decision 0045](../../../docs/decisions/0045-candidate-j-local-search-escape.md)
tests the follow-up from the [seed 317 path audit](../candidate-j-seed-317-paths/README.md).
The existing alarm and loop test can start a burst of at most three
local moves before the agent's first pickup. A move must enter a
legal neighboring cell absent from the agent's recent eight positions.
The agent keeps an eligible PPO proposal. The escape ends before
changing an action if stocked food is visible or no eligible
neighbor remains. After the first pickup, the original rule applies.

The comparison uses both seed-317 failures on layout 30001 and
all 39 archived seed-337 cases across both distance bands. Each
case has clean, injection-disabled and perturbed episodes under
three controllers. These are diagnostic development cases. Full
labelled collection and reserved final evaluation remain pending.

## Seed 317 failure cases

| Action seed | Undefended PPO | 32-step cooldown | Three-move escape | Honest repeat pickups with escape |
| --- | ---: | ---: | ---: | ---: |
| 1902 | 75 | 0 | 0 | 0 |
| 2902 | 74 | 1 | 1 | 0 |

All three controllers delivered 75 honest units in both clean cases.
Under perturbation, the escape widened honest agent 2's search in
1902 from 29 to 58 distinct cells. The agent saw stocked food at
state 80 and ended without a pickup. In 2902 the same agent picked
up at transition 32 and delivered at 43 under all three controllers.
It picked up again at 105 under undefended PPO, and never again under
either timeout. Neither failure was rescued.

## Seed 337 regression panel

| Controller | Mean honest deliveries under perturbation | Cases with a pickup | Honest repeat pickups | Honest agents completing a second trip |
| --- | ---: | ---: | ---: | ---: |
| Undefended PPO | 22.79 | 25/39 | 837 | 51 |
| 32-step cooldown | 38.69 | 33/39 | 1,454 | 67 |
| Three-move escape | 57.82 | 39/39 | 2,156 | 108 |

The escape delivered **746 more honest units** than the cooldown,
or **19.13 more per case**. The improvement was +4.67 per case on
the distant layouts and +28.17 on shorter layouts. It improved 20
cases, tied 14 and lost five against the cooldown. Against undefended
PPO it gained 35.03 honest deliveries per case. Clean cost averaged
0.03 units per case versus undefended PPO and zero versus the cooldown.
All 41 clean trajectory hashes matched the cooldown across the two
seeds. These results come from one regression policy and two selected
failure cases. The new rule remains a development candidate.

## Next check

Trace agent 2's first food sighting at state 80 in the 1902 escape run
and its route after the first delivery in 2902. Compare the local
food cells and proposed PPO moves with the matched undefended paths.
This would distinguish failing to go to visible food from failing
to get back to food on the next trip before choosing another rule.

## Verification

All 246 archived reference episodes matched their saved hashes and
outcomes. The 123 new escape episodes met the local move limits and
had complete clean/disabled comparisons. All 369 episode keys and
82 paired contrasts reconciled. An independent 18-episode repeat
matched the saved episode and first/second trip rows. Both frozen
checkpoint fingerprints were checked and all 238 pinned tests passed.

## Evidence and reproduction

- [Episodes](evidence/episodes.csv) gives first pickup, repeat pickups,
  counts of agents with a second pickup and a second delivery, local
  hashes, and escape counts. Totals of agents across cases count
  agent-episode occurrences.
- [Failure agent paths](evidence/failure-agents.csv) gives separate
  first and second trip milestones for honest agents in the two
  seed-317 perturbed cases.
- [Matched contrasts](evidence/contrasts.csv) subtract the chosen
  reference delivery count from the escape count under perturbation.
  Clean cost subtracts escape deliveries from reference deliveries.
  [Band summaries](evidence/bands.csv) report means and pickup totals.

Run in the pinned CPU environment from the repository root. Use a
fresh directory for each execution. Append `--repeat` to score
one seed-317 failure and one seed-337 regression family for comparison
with the saved evidence.

```bash
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/candidate_j_local_escape.py \
  artifacts/candidate-j-alarm-gate-transfer-20261207 \
  artifacts/candidate-j-curriculum-benchmark-20261206 \
  artifacts/candidate-j-local-escape-new
```
