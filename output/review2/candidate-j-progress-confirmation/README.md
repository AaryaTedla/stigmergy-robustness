# Candidate J • Progress handoff on five fresh policies

**12 December 2026 · Independent development comparison**

**The recovery gain did not hold.** Against undefended PPO the frozen
handoff recovered **1.83 honest deliveries per case** with a paired 95%
interval of **[−3.94, +8.57]**. It cost **0.08 clean deliveries** on
average. Only two of five policies improved. Keep both defense rules
as development baselines. Full labelled collection remains pending.

The [previous screen](../candidate-j-repeat-trips/README.md) averaged
+17.36 on cases used to design the handoff. This panel changed training
seeds, layouts and action seeds together. The difference between panels
does not isolate which change explains the weaker recovery.

## Results on 120 matched cases

| Candidate versus reference | Mean recovery | Paired 95% interval | Wins / ties / losses | Clean cost |
|---|---:|---:|---:|---:|
| Handoff versus PPO | +1.83 | [−3.94, +8.57] | 33 / 78 / 9 | +0.083 |
| Direct pickup versus PPO | +1.09 | [−4.53, +7.50] | 36 / 72 / 12 | +0.058 |
| Handoff versus direct pickup | +0.74 | [−0.76, +4.03] | 10 / 98 / 12 | +0.025 |

The handoff met the maximum clean cost of five. Its clean-cost interval
was [−0.08, +0.33]. It missed the minimum recovery of five, four positive
seeds and a positive lower interval endpoint. The separate head-to-head
test also fell short. Median recovery versus PPO was zero, ranging from
−73 to +71. The rule changed 211 honest moves on clean runs (0.074%).
An override is a controller action, not evidence of a detector false alarm.

The existing perturbation still produced substantial losses. Without
defense, honest agents delivered 54.92 units on average in disabled runs
and 18.33 under perturbation. Mean loss was 36.59 [13.78, 57.83], with
77 of 120 cases harmed. Seed 497's mean loss was −2.08, so the previous
requirement for a positive loss on every seed also failed.

### Honest deliveries under perturbation

| Seed | PPO | Direct pickup | Handoff | Handoff gain vs PPO | Clean cost vs PPO |
|---|---:|---:|---:|---:|---:|
| 457 | 24.92 | 29.79 | 29.42 | +4.50 | 0.00 |
| 467 | 26.50 | 25.67 | 25.88 | −0.63 | −0.04 |
| 477 | 17.04 | 14.17 | 14.17 | −2.88 | +0.25 |
| 487 | 21.08 | 27.46 | 31.08 | +10.00 | +0.21 |
| 497 | 2.08 | 0.00 | 0.25 | −1.83 | 0.00 |

Means use all 24 cases per seed. Seed 497 delivered **zero food on
all 24 clean cases under all three arms**. Its zero clean cost reflects
a floor. Even the other four seeds averaged only +2.75 recovery versus
PPO. The decision uses all five.

| Nearest food distance | Cases | Handoff gain vs PPO | Direct gain vs PPO | Handoff clean cost |
|---|---:|---:|---:|---:|
| 10 | 60 | −1.42 | −2.10 | +0.07 |
| 11 | 60 | +5.08 | +4.28 | +0.10 |

Each band contains only four physical layouts. Do not infer a causal
distance effect from the difference between these groups.

## Finding food once and finding it again

| Perturbed metric | PPO | Direct pickup | Handoff |
|---|---:|---:|---:|
| Cases with any honest pickup | 57 | 72 | 73 |
| Cases with any honest repeat pickup | 36 | 46 | 44 |
| Total honest repeat pickups | 2,080 | 2,193 | 2,277 |
| Agent-episodes with a second honest return | 105 | 114 | 112 |
| Stocked repeat decisions in searches with no new sighting | 32,308 | 60,053 | 54,663 |
| All stocked repeat decisions | 74,690 | 92,531 | 84,866 |

The handoff helped more cases reach a first pickup. It also produced
more repeat pickups overall, but large losses in a few cases offset
many of the gains. Search totals are sensitive to how many agents
started another trip. Two cases deserve a matched movement audit.

- **467 / 33003 / 3019.** PPO delivered 75, direct pickup four and
  handoff two. Handoff first delivered on transition 31, two steps
  earlier than PPO. It then had zero repeat pickups. All 2,134 stocked
  repeat-search decisions occurred in searches without a new sighting.
- **477 / 33000 / 3019.** All first deliveries were at transition 22.
  PPO delivered 74 with 71 repeat pickups. Both defenses delivered
  four with two repeats. The handoff recorded 2,106 of 2,131 stocked
  repeat decisions in searches with no new sighting.

The logs locate the loss before repeat pickups. They cannot identify
the responsible move or explain why both defenses struggled. Both
share an initial escape and one-step pickup rule.

### Training stability

The number of completed training episodes with any team pickup
varied by seed. Each fraction divides episodes with pickups by
completed episodes in that phase. The schedule interleaves medium
layouts every fourth reset in the late stage. These are training
counts, separate from the 24 scored cases per policy.

| Seed | Near | Medium | Late medium | Target |
|---|---:|---:|---:|---:|
| 457 | 34/34 | 28/32 | 20/21 | 57/62 |
| 467 | 32/34 | 28/31 | 20/21 | 61/62 |
| 477 | 35/35 | 30/34 | 21/21 | 62/63 |
| 487 | 40/40 | 18/27 | 20/20 | 59/60 |
| 497 | 38/38 | 14/26 | 3/17 | 0/51 |

[Seed 497](training/seed-497.json) struggled before the defense was
applied. The target-stage records locate the failure before pickup.
They do not tell us whether the policy failed to see food or failed
to approach it. The other four policies all picked up food in their
last 12 completed target episodes. No seed was removed or retrained.

## Next decision

1. Audit clean search in seed 497 using its four saved checkpoints.
   Compare with a working seed on the same development routes. Measure
   first food sighting, pickup, grid coverage, nest occupancy and
   reversals. This separates loss of exploration from difficulty
   converting a sighting into a pickup.
2. On seeds 467 and 477, compare the first changed move and later
   search paths across all 24 cases per seed. Include wins and ties.
   Use the two failures above to check whether the shared early escape
   is diverting a productive route. Keep this a hypothesis until a
   controlled replay tests it.
3. Freeze one change only after the audit. Require reliable clean
   retrieval across seeds and confirm recovery again before claiming
   robustness. Retain the no-pheromone, timeout and cautionary
   comparisons, small exposure checks, benign controls and leakage
   checks before the full dataset or held-out evaluation.

## How the comparison works

[Decision 0052](../../../docs/decisions/0052-candidate-j-progress-confirmation.md)
fixed the evaluation before training. Five fresh full-input PPO
policies trained from scratch with the same mixed curriculum. Each
completed 500,224 agent transitions. There was no selection based on
clean scores. Three controllers used each frozen policy.

- **Undefended PPO** chooses the move.
- **Direct pickup** keeps the existing initial escape, local loop
  redirects and immediate legal pickup of reachable food.
- **Progress handoff** uses the same rule until an agent makes its
  first delivery. Then PPO controls that agent's route for the rest of
  the episode. Immediate legal pickup remains available. Both rules
  protect carrying agents.

This checks the frozen algorithms on new policies. The seeds are
457, 467, 477, 487 and 497. The action seeds are 1019, 2019 and 3019.
The eight explicit food pairs on the 12 × 12 grid cover distances
10 and 11 with both orientations. The selection excludes three prior
shorter panels, training and warmup placements, legacy food placements
and all 72 original layout identities. Four pairs touch the grid edge.
These are new shorter development layouts outside the original target
generator's support. Results do not establish transfer to distant
layouts, unseen perturbations or physical robots.

Each policy × layout × action combination contributes matched clean,
disabled and perturbed episodes under all three arms. The 120 families
yield 1,080 episodes. We count deliveries by the same three honest
agents in every condition, even on clean runs. The controller never
uses the audit role. The fixed benchmark configuration is unchanged.

Mean recovery is the candidate's honest deliveries minus the reference's
on perturbed runs. Positive clean cost means the candidate lost food
on clean runs. The interval resamples differences in matched cases
with the existing 20,000-draw crossed bootstrap. Five policies and
eight layouts limit how precisely it can describe generalization.

[Reproduction and definitions](reproduce.md) · [Checkpoint fingerprints](evidence/protocol.json)
· [Episode records](evidence/episodes.csv) · [Per-policy counts](evidence/per-seed.csv)
· [Paired differences](evidence/contrasts.csv) · [Intervals and decisions](evidence/summary.json)

## Verification

All 20 checkpoint saves and reloads passed. Each of the 1,080 declared
episode keys appeared once. Clean and disabled trajectory hashes agreed
within each controller and family. The audit subset matched across arms,
weights stayed fixed and no carrying actions were overridden. All 45
records from the separate one-family-per-seed repeat matched exactly.
An extra full scoring command was stopped after five blocks when the
repeat option was found missing. No outputs from it entered these tables.
The pinned CPU suite passed all 255 tests.
